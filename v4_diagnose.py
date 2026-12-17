import copy,json,time,types
from pathlib import Path
import numpy as np
import torch
from dsls.training import Trainer
from dsls.learning import PPO
from dsls.networks import observation
from dsls.metrics import metrics
ROOT=Path(__file__).parent;OUT=ROOT/'runs/core_optimizer_v4';OLD=ROOT/'runs/core_optimizer_v3';SEEDS=[11,22,33];torch.set_num_threads(1)
def summarize(e):
 m=metrics(e);apps=m['applications'];m.update(delay_cost=sum(a['observed_response'] for a in apps),energy_cost=.1*m['tav_j'],payment_cost=m['tav_payment'],failure_cost=5*len(apps)*m['deadline_violation_rate'])
 m['execution_cost']=m['delay_cost']+m['energy_cost']+m['payment_cost']+m['failure_cost']
 m['success_energy']=m['system_j']/max(1,len(apps)*m['success_rate'])
 m['executed_gcycles']=sum(t.executed for t in e.tasks.values())/1e9
 m['successful_gcycles']=sum(t.executed for t in e.tasks.values() if e.apps[t.app].terminal=='success')/1e9
 m['energy_per_effective_gcycle']=m['system_j']/max(1e-9,m['successful_gcycles'])
 m['cycles_by_node']={n:sum(t.executed for t in e.tasks.values() if t.node==n)/1e9 for n in e.cpu}
 return m
def evaluate(tr,split='dev',seeds=list(range(7101,7113)),sample=False,leader_sample=None,follower_sample=None):
 old=tr.c;tr.c=copy.deepcopy(old);tr.c.update(rpc_catalog=str(ROOT/'configs/rpc_splits_v4.json'),dataset_split=split)
 base=tr._leader_action;dec=tr._decide;prices=[];phases=[];ent=[];maxp=[]
 def leader(env,deterministic):
  raw,a=base(env,not (sample if leader_sample is None else leader_sample));prices.append(float(a[0]));phases.append(np.asarray(a[1:]).tolist());return raw,a
 def decide(env,deterministic,pending=None):
  fs=dec(env,not (sample if follower_sample is None else follower_sample),pending)
  if isinstance(tr.follower,PPO):
   with torch.no_grad():
    for vv in fs:
     for f in vv:
      d=tr.follower.model.distribution(f['obs']);ent.append(float(d.entropy()));maxp.append(float(d.probs.max()))
  return fs
 tr._leader_action=leader;tr._decide=decide;rows=[]
 try:
  for seed in seeds:rows.append(dict(seed=seed,**summarize(tr.rollout(seed,'evaluate')[0])))
 finally:tr._leader_action=base;tr._decide=dec;tr.c=old
 scalars=[k for k,v in rows[0].items() if isinstance(v,(int,float)) and k!='seed'];summary={k:float(np.mean([x[k] for x in rows if x[k] is not None])) for k in scalars}
 for key in ['mode_ratio','cpu_utilization','cycles_by_node']:
  summary[key]={n:float(np.mean([x[key][n] for x in rows])) for n in rows[0][key]}
 return dict(summary=summary,runs=rows,prices=dict(mean=float(np.mean(prices)),min=min(prices),max=max(prices),std=float(np.std(prices))),irs_phases=phases,entropy=float(np.mean(ent)) if ent else None,max_probability=float(np.mean(maxp)) if maxp else None)
def load(name):return torch.load(OLD/(name+'.pt'),map_location='cpu',weights_only=False)['trainer']
def main():
 result={}
 for seed in SEEDS:
  names=dict(A=f'followerA_{seed}',B=f'leaderB_{seed}',C=f'stagedC_{seed}',conservative=f'conservativeC_{seed}',final=f'fair12480_dsls_{seed}')
  models={k:load(v) for k,v in names.items()};rows={}
  for k,tr in models.items():rows[k]=evaluate(tr,'validation',[4101,4102,4103]);print('STAGE',seed,k,rows[k]['summary']['success_rate'],flush=True)
  # Reconstruct end-BC from original initialization and deterministic training demonstrations.
  from optimize_core import cfg,demos,clone
  bc=Trainer(cfg(seed),'ppo_fixedbs',fixed=[.5]+[0.]*4);info=clone(bc,demos(bc.c));rows['BC']=evaluate(bc,'validation',[4101,4102,4103])
  cross={}
  for fstage in ['A','B','C','final']:
   for lstage in ['B','C','final']:
    tr=copy.deepcopy(models[lstage]);tr.__dict__.pop('_leader_action',None);tr.__dict__.pop('_decide',None);tr.follower=copy.deepcopy(models[fstage].follower)
    cross[fstage+'Follower_'+lstage+'Leader']=evaluate(tr,'validation',[4101,4102,4103])
  result[str(seed)]=dict(stages=rows,cross=cross,bc=info)
 (OUT/'historical_validation_cross_diagnosis.json').write_text(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()
