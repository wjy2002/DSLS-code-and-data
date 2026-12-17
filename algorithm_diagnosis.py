"""Paired frozen-policy interventions after the production CPU precision repair."""
import os
os.environ.setdefault('DSLS_V7_REVISION','calibrated')
import copy,json,math,time,random,importlib,concurrent.futures,multiprocessing,hashlib
from pathlib import Path
import numpy as np
import torch
from v7.final_evaluation import path as checkpoint_path
from scene_calibration_v7 import TraceEnvironment,greedy
from scenario_audit.common import signature
from v4_diagnose import summarize
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'runs/algorithm_diagnosis_cpu_fixed'
SEEDS=[11,22,33,44];SCENES=list(range(31001,31007))
torch.set_num_threads(1)
def dump(p,v):
 with p.open('x') as f:json.dump(v,f,indent=2,allow_nan=False,default=lambda x:x.item())
def main_config(c):
 c=copy.deepcopy(c);physical=json.loads((ROOT/'configs/formal_v7/main.json').read_text())
 keys=['vehicles','helpers','apps_per_vehicle','arrival_interval','deadline','grace','budget_horizon','cycles_min','cycles_max','input_bits','edge_bits','output_bits','rpc_catalog','cpu_local','cpu_helper','cpu_bs','blockage','blockage_correlation','mobility','irs','irs_elements','irs_groups','rb','bandwidth']
 c.update({k:physical[k] for k in keys});c['dataset_split']='dev';return c

def mask_observation(o,kind):
 o=copy.deepcopy(o)
 if kind=='no_dependency':
  o['edges']=np.empty((2,0),dtype=np.int64);o['edge_data']=np.empty(0,dtype=np.float32);o['x'][:,2:7]=0
  o['placement'][:,[7,8,9,10,11]]=0
  # Remove candidate-dependent DAG lookahead; retain local service/payment inputs.
  for key in ['extra','plan']:
   if key in o:o[key][:]=o[key].mean(0)
  if 'dag_slack' in o:o['dag_slack'][:]=0
 elif kind=='no_commitment':
  o['placement'][:,[0,1,2,3,4,5,13]]=0;o['candidates'][:,1]=0
  for key,columns in [('extra',[0,1,8,9,10]),('plan',[0,1,2,3,12,13])]:
   if key in o:o[key][:,columns]=o[key][:,columns].mean(0)
  if 'dag_slack' in o:o['dag_slack'][:]=o['dag_slack'].mean()
 return o

def episode(tr,scene,sampled,control='dynamic',schedule=None,price=None):
 module=importlib.import_module(tr.rollout.__func__.__module__);oldenv=module.Environment
 module.Environment=lambda c:TraceEnvironment(c,dict(name='main',overrides={}))
 dec,leader=tr._decide,tr._leader_action
 model=getattr(tr.follower,'model',None);distribution=getattr(model,'distribution',None)
 actions=[];decision={'count':0,'mismatch':0,'log_probability_error':0.,'entropy':[],'max_probability':[],'price':[],'helper_eligible':[],'gain_ratio':[],'phase':[]}
 if control in ['no_dependency','no_commitment'] and distribution:
  model.distribution=lambda o:distribution(mask_observation(o,control))
 old_bonus=model.bonus.detach().clone() if model is not None and hasattr(model,'bonus') else None
 if control=='no_expert' and old_bonus is not None:
  with torch.no_grad():model.bonus.zero_()
 def ld(e,d):
  index=len(actions)
  if schedule is not None:
   leader(e,not sampled) # Preserve the displaced Leader proposal's random draws.
   raw,a=None,np.asarray(schedule[index],dtype=np.float32).copy()
  else:raw,a=leader(e,not sampled)
  if price is not None:a[0]=price
  if control=='zero_phase':a[1:]=0
  if control=='pi_phase':a[1:]=np.pi
  if control=='coherent_phase':
   ep=int((e.time+1e-9)/e.c['dt']);groups=np.arange(e.c['irs_elements'])*e.c['irs_groups']//e.c['irs_elements'];coeff=np.zeros(e.c['irs_groups'],dtype=complex)
   # Current CSI groupwise alignment to TaV-BS direct paths, no future epoch.
   for v in range(e.c['vehicles']):
    n='L'+str(v);h=e.radio.segment(n,'B',ep)[0];uv=e.radio.segment(n,'I',ep)*e.radio.segment('I','B',ep)
    for g in range(e.c['irs_groups']):coeff[g]+=uv[groups==g].sum()*h.conjugate()
   a[1:]=np.mod(-np.angle(coeff),2*np.pi)
  actions.append(a.tolist());decision['price'].append(float(a[0]));decision['phase'].append(a[1:].tolist())
  return raw,a
 def dc(e,d,pending=None):
  fs=dec(e,not sampled,pending)
  for vv in fs:
   for f in vv:
    decision['count']+=1;decision['mismatch']+=int(f['raw']!=f['executed'])
    if 'old_probs' in f:
     probs=f['old_probs'];decision['log_probability_error']=max(decision['log_probability_error'],abs(math.log(max(float(probs[f['raw']]),1e-30))-f['old_log_prob']));decision['entropy'].append(float(-sum(p*math.log(p) for p in probs if p>0)));decision['max_probability'].append(float(probs.max()))
  return fs
 tr._decide=dc;tr._leader_action=ld;interactions=tr.interactions
 try:
  with torch.inference_mode():e,recs,boot,stats=tr.rollout(scene,'evaluate')
  # Pairing fingerprint includes workload and all physical segment realizations.
  physical=[]
  for ep in range(round(e.horizon/e.c['dt'])):
   for v in range(e.c['vehicles']):
    for dst in ['B']+['H'+str(i) for i in range(e.c['helpers'])]:
     src='L'+str(v);direct=e.radio.segment(src,dst,ep);u=e.radio.segment(src,'I',ep);w=e.radio.segment('I',dst,ep)
     physical.append(np.concatenate([direct.real,direct.imag,u.real,u.imag,w.real,w.imag]).tobytes())
  gains=[]
  for i,a in enumerate(actions):
   ep=i*e.c['macro_steps'];e.radio.phases=np.asarray(a[1:]);direct=[];assisted=[]
   for v in range(e.c['vehicles']):
    h=e.radio.segment('L'+str(v),'B',ep)[0];dg=abs(h)**2;ag=e.radio.gain('L'+str(v),'B',ep)
    if dg>0:direct.append(dg);assisted.append(ag)
   if direct:gains.append(sum(assisted)/sum(direct))
  m=summarize(e);apps=m.pop('applications');diag=e.diagnostics()
  outcomes={status:dict(executed_Gcycle=0.,compute_J=0.,wire_J=0.,TaV_payment=0.,BS_service_net=0.,HeV_net=0.) for status in ['success','late','unfinished']}
  for task in e.tasks.values():
   if task.virtual or task.node is None:continue
   row=outcomes[e.apps[task.app].terminal];g=task.executed/1e9;row['executed_Gcycle']+=g;row['compute_J']+=e.c['kappa']*task.executed*e.cpu[task.node].hz**2
   if task.node.startswith('L'):continue
   pay=task.contract['price']*g;row['TaV_payment']+=pay
   if task.node=='B':row['BS_service_net']+=pay-e.c['bs_cost']*g
   else:
    compensation=task.contract['share']*pay if task.contract['share'] is not None else task.contract['fixed']*g;row['BS_service_net']+=pay-compensation;row['HeV_net']+=compensation-(e.c['helper_cost']+e.c['helper_opportunity_cost'])*g
  for flow in e.flows.values():outcomes[e.apps[e.tasks[flow.task].app].terminal]['wire_J']+=flow.active_seconds*(e.c['tx_power']+e.c['rx_power'])
  assert abs(sum(row['BS_service_net'] for row in outcomes.values())-e.ledger.energy['irs']*e.c['irs_cost_per_joule']-m['bs_utility'])<1e-8
  brief={k:(float(np.mean(v)) if v else None) for k,v in decision.items() if k in ['entropy','max_probability','price']}
  brief.update({k:decision[k] for k in ['count','mismatch','log_probability_error']});brief.update(price_min=min(decision['price']),price_max=max(decision['price']),price_saturation_fraction=float(np.mean([p<.01 or p>.99 for p in decision['price']])),mean_direct_clear_irs_gain_ratio=float(np.mean(gains)) if gains else None)
  return dict(scene=scene,sampled=sampled,metrics=m,applications=apps,executed_placements={a['task']:a['executed'] for a in e.actions},decision=brief,economic_outcomes=outcomes,leader_actions=actions,workload_sha256=signature((e.apps,e.tasks)),exogenous_sha256=hashlib.sha256(b''.join(physical)).hexdigest(),failures=e.failures(),resource={k:v for k,v in diag.items() if k not in ['applications','app_references']}),actions
 finally:
  module.Environment=oldenv;tr.__dict__.pop('_decide',None);tr.__dict__.pop('_leader_action',None);tr.interactions=interactions
  if distribution is not None:model.__dict__.pop('distribution',None)
  if old_bonus is not None:
   with torch.no_grad():model.bonus.copy_(old_bonus)

def run(seed):
 target=OUT/f'diagnostic_{seed}.json'
 if target.exists():return target.name
 tr=torch.load(checkpoint_path('DSLS V7',seed,0),weights_only=False,map_location='cpu')['trainer'];tr.c=main_config(tr.c)
 bounds=[tr.c['price_min'],tr.c['price_max']];threshold=(tr.c['helper_cost']+tr.c['helper_opportunity_cost'])/tr.c['sigma'];prices=sorted(set([float(x) for x in np.linspace(*bounds,5)]+[threshold]))
 latepath=ROOT/f'runs/core_optimizer_v7/calibrated/fresh_dsls_L_online_{seed}_6240.pt';late=torch.load(latepath,weights_only=False,map_location='cpu')['trainer']
 rows=[];start=time.perf_counter()
 for scene in SCENES:
  for sampled in [False,True]:
   base,schedule=episode(tr,scene,sampled);base['control']='dynamic';rows.append(base)
   controls=[('fixed_price',p) for p in prices]+[(s,None) for s in ['zero_phase','pi_phase','coherent_phase','no_expert','no_dependency','no_commitment','late_leader','late_follower','late_both']]
   for control,price in controls:
    oldl,oldf=tr.leader,tr.follower
    if control in ['late_leader','late_both']:tr.leader=late.leader
    if control in ['late_follower','late_both']:tr.follower=late.follower
    frozen=schedule if control in ['fixed_price','zero_phase','pi_phase','coherent_phase'] else None
    result,_=episode(tr,scene,sampled,control,frozen,price);result.update(control=control,price=price);rows.append(result);tr.leader,tr.follower=oldl,oldf
  print('DIAG',seed,scene,len(rows),round(time.perf_counter()-start),flush=True)
 dump(target,dict(seed=seed,rows=rows,seconds=time.perf_counter()-start,price_bounds=bounds,prices=prices,test_used=False,checkpoint=str(checkpoint_path('DSLS V7',seed,0)),role='frozen-policy mechanism interventions, not independently trained comparisons'));return target.name
if __name__=='__main__':
 with concurrent.futures.ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
  for r in pool.map(run,SEEDS):print('DONE',r,flush=True)
