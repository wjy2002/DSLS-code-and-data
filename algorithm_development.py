"""Bounded paired, from-scratch fit/dev development; no held-out test access."""
import os
os.environ.setdefault('DSLS_V7_REVISION','calibrated')
import copy,json,time,math,random,types,hashlib,sys,concurrent.futures,multiprocessing
from pathlib import Path
import numpy as np
import torch
from dsls.learning import PPO as PPOBase
from optimize_core import clone
from v7.experiment import build,config
from v7.environment import Environment
from v7.features import observation
from v7.refinement import ContractTrainer,ContractLeader
from algorithm_diagnosis import ROOT,OUT,main_config,episode
from algorithm_diagnosis_summary import aggregate
from v4_diagnose import summarize
SEEDS=[11,22,33,44];SCENES=list(range(31001,31007));TRAIN=OUT/'development'
METHODS=['original','contract','balanced','contract_balanced','ppo_fixedbs','dueling_ddqn','shared_td3_relaxation','random_sac']
torch.set_num_threads(1)
def dump(p,data):
 with p.open('x') as f:json.dump(data,f,indent=2,allow_nan=False,default=lambda x:x.item())
def prepare(seed):
 target=TRAIN/f'common_demonstrations_{seed}.pt'
 if target.exists():return target.name
 c=main_config(config(seed,'G_tailrisk'));c['dataset_split']='fit';data=[]
 for k in range(12):
  cc=copy.deepcopy(c);cc['seed']=seed+30000+k;e=Environment(cc);step=0
  while e.time<e.horizon-1e-9:
   if step%4==0:e.set_leader([c['curriculum_prices'][(k+step//4)%len(c['curriculum_prices'])]]+[0.]*c['irs_groups'])
   while e.placeable():
    priority=int(round(e.time/e.c['dt']))%e.c['vehicles'];t=min(e.placeable(),key=lambda t:((t.owner-priority)%e.c['vehicles'],t.id));o=observation(e,t.owner,t);cost=o['extra'][:,9].copy();cost[~o['mask']]=np.inf;a=int(cost.argmin());data.append((o,a));e.place(t.id,o['nodes'][a])
   e.advance(c['dt']);step+=1
  print('DEMOS',seed,k+1,len(data),flush=True)
 torch.save(dict(data=data,interactions=12*52,episodes=12,config=c,teacher='minimum original observable forecast execution cost; no future CSI or arrivals'),target);return target.name

def make(seed,method):
 recipes={'ppo_fixedbs':('fixed_lookahead','ppo_fixedbs'),'dueling_ddqn':('E_conditioned','dueling_ddqn'),'shared_td3_relaxation':('baseline_online','shared_td3_relaxation'),'random_sac':('E_conditioned','random_sac')}
 recipe,algorithm=recipes.get(method,('L_online','dsls'));tr=build(seed,recipe,warm=False,algorithm=algorithm);tr.c=main_config(tr.c);tr.c.update(dataset_split='fit',seed=seed)
 if tr.c.get('leader_kl')==float('inf'):tr.c.pop('leader_kl')
 public=json.loads((ROOT/'configs/formal_v7/main.json').read_text())
 for key in ['cpu_local','cpu_helper','cpu_bs','kappa','price_min','price_max','sigma','helper_cost','helper_opportunity_cost','bs_cost','irs_cost_per_joule','reward_delay','reward_energy','reward_payment','deadline_penalty','queue_limit','allow_wait','noise_density','coverage','irs_position','irs_power_per_element','irs_controller_power','rb','reuse','bandwidth','tx_power','rx_power','deadline','grace','dt','return_output','output_consumer']:
  assert tr.c[key]==public[key],(method,key,tr.c[key],public[key])
 for agent in [tr.follower,tr.leader]:
  if agent is not None:agent.c=tr.c
 if method in ('contract','contract_balanced','joint','effective','joint_effective'):
  leaderbase=types.SimpleNamespace(actor=tr.leader.actor.base,q1=tr.leader.q1.base,q2=tr.leader.q2.base);tr.leader=ContractLeader(tr.c,leaderbase);tr.__class__=ContractTrainer
 if method in ('joint','joint_effective'):
  from v7.candidate_actor import expose_joint_forecast
  expose_joint_forecast(tr.follower.model);tr.follower.opt=torch.optim.Adam(tr.follower.model.parameters(),lr=tr.c['lr'])
 return tr

def evaluate(tr,scenes=SCENES):
 c=tr.c;times=copy.deepcopy(tr.timings);tr.c=copy.deepcopy(c);tr.c['dataset_split']='dev';rows=[];start=time.perf_counter()
 try:
  for scene in scenes:
   for sampled in [False,True]:
    r,_=episode(tr,scene,sampled);r['seed']=c['seed'];rows.append(r)
 finally:tr.c=c;tr.timings=times
 return dict(summary=aggregate(rows),episodes=rows,seconds=time.perf_counter()-start)

def opt_steps(opt,parameters=None):
 ids=set(parameters) if parameters is not None else None
 return max([int(v.get('step',0)) for p,v in opt.state.items() if ids is None or p in ids] or [0])
def counts(tr,bc,attempted):
 f=tr.follower;l=tr.leader;r=dict(environment_interactions=tr.interactions,BC_samples=bc.get('samples',0),BC_environment_steps=624 if f is not None else 0,BC_optimizer_steps=24*math.ceil(bc.get('samples',0)/64),ppo_rollout_updates=tr.ppo_updates,ppo_optimizer_attempted=attempted,actor_updates=0,critic_updates=0,sac_actor_updates=0,sac_critic_updates=0,alpha_updates=0)
 if f is not None:
  if isinstance(f,PPOBase):r.update(actor_updates=opt_steps(f.opt,f.model.score.parameters()),critic_updates=opt_steps(f.opt,f.model.value.parameters()),ppo_optimizer_retained=opt_steps(f.opt))
  else:r.update(actor_updates=opt_steps(f.opt),critic_updates=opt_steps(f.qopt) if hasattr(f,'qopt') else opt_steps(f.opt),baseline_updates=f.n)
 if l is not None:r.update(sac_actor_updates=opt_steps(l.ao),sac_critic_updates=opt_steps(l.qo),alpha_updates=opt_steps(l.alphao) if hasattr(l,'alphao') else 0,leader_replay_size=len(l.replay),leader_version=l.version)
 return r

def run(job):
 method,seed=job;target=TRAIN/f'{method}_{seed}.json'
 if target.exists():return target.name
 tr=make(seed,method);start=time.perf_counter();bc={};bc_seconds=0.
 if tr.follower is not None:
  ds=torch.load(TRAIN/f'common_demonstrations_{seed}.pt',weights_only=False,map_location='cpu');t=time.perf_counter();bc=clone(tr,ds['data'],24);bc_seconds=time.perf_counter()-t
  if isinstance(tr.follower,PPOBase):
   model=tr.follower.model.base if hasattr(tr.follower.model,'base') else tr.follower.model
   if hasattr(model,'value_encoder'):model.value_encoder.load_state_dict(model.encoder.state_dict())
 if method in ('effective','joint_effective'):
  tr.c['ppo_epochs']=6;tr.c['ppo_optimizer_lr_after_BC']=.0003
  for group in tr.follower.opt.param_groups:group['lr']=.0003
 initial=evaluate(tr,SCENES[:2]);tr.interactions=0;tr.timings={};history=[];evaluations={};attempted=0;phase=0;training_seconds=0.;all_sac=[];leader_update=tr.leader.update if tr.leader else None
 if tr.leader:
  def update():
   result=leader_update()
   if result.get('sac_updates'):all_sac.append(copy.deepcopy(result))
   return result
  tr.leader.update=update
 nf,nl=(4,4) if method in ('balanced','contract_balanced') else (2,6)
 while tr.interactions<6240:
  pos=phase%(nf+nl)
  mode='follower' if method=='ppo_fixedbs' else 'leader' if method=='random_sac' else 'follower' if pos<nf else 'leader'
  if mode=='leader' and pos==nf and tr.leader and tr.follower is not None:tr.version+=1;tr.leader.clear_version(tr.version)
  t=time.perf_counter();e,recs,boot,stats=tr.rollout(seed+700000+phase,mode)
  if mode=='follower' and isinstance(tr.follower,PPOBase):stats.update(tr.follower.update(recs,boot));tr.ppo_updates+=1;attempted+=stats.get('optimizer_updates_attempted',0)
  training_seconds+=time.perf_counter()-t
  factors=[f for rec in recs for vv in rec['factors'] for f in vv];assert all(f['raw']==f['executed'] for f in factors)
  m=summarize(e);m.pop('applications');assert abs(stats['follower_reward']+m['execution_cost'])<1e-7;assert abs(stats['leader_reward']-m['bs_utility'])<1e-7
  history.append(dict(episode=phase,mode=mode,stats=stats,metrics=m,version=tr.version,steps=tr.interactions));phase+=1
  if tr.interactions in [3120,6240]:
   ev=evaluate(tr);evaluations[str(tr.interactions)]=ev
   if tr.leader:tr.leader.__dict__.pop('update',None)
   checkpoint=TRAIN/f'{method}_{seed}_{tr.interactions}.pt';tr.save(checkpoint,dict(config=tr.c,independent_initialization=True,ancestor=None,counts=counts(tr,bc,attempted),demonstration_sha256=hashlib.sha256((TRAIN/f'common_demonstrations_{seed}.pt').read_bytes()).hexdigest(),source_snapshot='runs/algorithm_diagnosis_cpu_fixed/source_round2.zip' if method in ('joint','effective','joint_effective') else 'runs/algorithm_diagnosis_cpu_fixed/source_training.zip',dev_scenes=SCENES,test_used=False,method=method))
   if tr.leader:tr.leader.update=update
   print('DEVELOPMENT_CHECKPOINT',method,seed,tr.interactions,[(m,round(v['success_rate'],4),round(v['execution_cost'],3)) for m,v in ev['summary'].items()],round(time.perf_counter()-start),flush=True)
  elif phase%12==0:print('DEVELOPMENT_PROGRESS',method,seed,tr.interactions,round(time.perf_counter()-start),flush=True)
 if tr.leader:tr.leader.__dict__.pop('update',None)
 result=dict(method=method,seed=seed,counts=counts(tr,bc,attempted),initial=initial,bc=bc,bc_seconds=bc_seconds,training_seconds=training_seconds,total_seconds=time.perf_counter()-start,initialization='independent; no historical model loaded',evaluations=evaluations,history=history,sac_updates=all_sac,config=tr.c,follower_episodes=nf,leader_episodes=nl,checkpoint_rule='global across four seeds, minimum pooled original dev execution cost over both policy modes, endpoints3120/6240; endpoint results also retained',test_used=False)
 dump(target,result);return target.name

def main():
 TRAIN.mkdir(exist_ok=True)
 if sys.argv[1]=='prepare':
  with concurrent.futures.ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
   for r in pool.map(prepare,SEEDS):print('PREPARED',r,flush=True)
 elif sys.argv[1] in ('train','round2'):
  assert (OUT/'diagnostic_summary.json').exists(),'Finish diagnosis before training.'
  methods=['joint','effective','joint_effective'] if sys.argv[1]=='round2' else METHODS
  if sys.argv[1]=='round2':assert (OUT/'development_summary.json').exists(),'Complete first-round joint analysis before second-round training.'
  jobs=[(m,s) for m in methods for s in SEEDS]
  with concurrent.futures.ProcessPoolExecutor(max_workers=12,mp_context=multiprocessing.get_context('spawn')) as pool:
   for r in pool.map(run,jobs):print('TRAINED',r,flush=True)
if __name__=='__main__':main()
