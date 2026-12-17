"""Bounded frozen-checkpoint development scan. No optimizer or training entry."""
import os
os.environ.setdefault('DSLS_V7_REVISION','calibrated')
import copy,json,math,time,random,importlib,concurrent.futures,multiprocessing
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import torch
from scenario_audit.engine import MeasuredEnvironment
from scenario_audit.common import ROOT,workload,cpu_capacity_bound
from dsls.assessment import application_statistics
from v4_diagnose import summarize
from v7.final_evaluation import path as checkpoint_path
OUT=ROOT/'runs/main_scene_calibration_v7'/os.environ.get('DSLS_CALIBRATION_PHASE','')
torch.set_num_threads(1)

def write(path,value):
 with path.open('x') as f:json.dump(value,f,indent=2,allow_nan=False,default=lambda x:x.item())

class TraceEnvironment(MeasuredEnvironment):
 def __init__(self,c,case):
  super().__init__(c,case);self.flow_times=defaultdict(lambda:dict(active=0.,blocked=0.,resource=0.));self.flow_stamp=0.;self.flow_previous={};self.deadline_states={};old=self.radio.rates
  def rates(flows,epoch):
   self.flush(self.time);out=old(flows,epoch);self.flow_previous={f.id:('active' if out.get(f.id,0)>0 else 'blocked' if self.radio.gain(f.src,f.dst,epoch)<=0 else 'resource') for f in flows};return out
  self.radio.rates=rates
 def flush(self,t):
  dt=t-self.flow_stamp
  for fid,kind in self.flow_previous.items():self.flow_times[fid][kind]+=dt
  self.flow_stamp=t
 def advance(self,duration):
  result=super().advance(duration);self.flush(self.time)
  for a in self.apps.values():
   if a.id not in self.deadline_states and self.time>=a.deadline-1e-8 and (a.finish is None or a.finish>a.deadline+1e-8):
    ts=[self.tasks[u] for u in a.tasks];fs=[f for f in self.flows.values() if self.tasks[f.task].app==a.id and f.finished is None];ep=int((self.time+1e-8)/self.c['dt']);self.deadline_states[a.id]=dict(states=dict(Counter(t.status for t in ts if not t.virtual)),remaining_Gcycle=sum(max(0,t.cycles-t.executed) for t in ts)/1e9,pending_flows=len(fs),currently_unavailable_flows=sum(self.radio.gain(f.src,f.dst,ep)<=0 for f in fs),pending_Mbit=sum(f.remaining for f in fs)/1e6)
  return result
 def critical_parts(self,a):
  if a.finish is None:return None
  memo={}
  def trace(uid):
   if uid in memo:return copy.deepcopy(memo[uid])
   t=self.tasks[uid];inputs=[]
   f=self.flows.get(uid+'<-external')
   inputs.append((f.finished if f else a.arrival,'external'))
   for pred in t.preds:
    f=self.flows.get(uid+'<-'+pred);inputs.append((f.finished if f else self.tasks[pred].finish,pred))
   arrival,token=max(inputs,key=lambda z:(z[0],z[1]));parts=trace(token) if token!='external' else dict(cpu_service=0.,cpu_queue=0.,radio_active=0.,radio_blocked=0.,radio_resource=0.,dispatch=0.)
   f=self.flows.get(uid+'<-'+token)
   if f:
    for key,v in self.flow_times[f.id].items():parts['radio_'+key]+=v
    release=a.arrival if token=='external' else self.tasks[token].finish;parts['dispatch']+=max(0.,f.created-release)
   parts['dispatch']+=max(0.,t.queued-arrival);parts['cpu_queue']+=t.start-t.queued;parts['cpu_service']+=t.finish-t.start;memo[uid]=copy.deepcopy(parts);return parts
  last=max(a.tasks,key=lambda uid:self.tasks[uid].finish);parts=trace(last);assert abs(sum(parts.values())-(a.finish-a.arrival))<1e-6,(a.id,parts,a.finish-a.arrival);return parts
 def failures(self):
  out=[]
  for a in self.apps.values():
   if a.finish is not None and a.finish<=a.deadline+1e-8:continue
   parts=self.critical_parts(a);d=self.deadline_states.get(a.id,{})
   if parts:
    category=max(parts,key=parts.get);removable={k:bool(a.finish-a.arrival-v<=self.c['deadline']+1e-8) for k,v in parts.items()}
   else:
    category='unfinished_link_unavailable' if d.get('currently_unavailable_flows') else 'unfinished_communication' if d.get('pending_flows') else 'unfinished_cpu' if d.get('states',{}).get('queued',0)+d.get('states',{}).get('running',0) else 'unfinished_dispatch_or_dependency';removable={}
   out.append(dict(app=a.id,status=a.terminal,arrival=a.arrival,deadline=a.deadline,finish=a.finish,critical_parts=parts,dominant_component=category,component_subtraction_would_meet_deadline=removable,deadline_state=d))
  return out

def greedy(e,d,pending=None):
 from v5.features import observation
 while True:
  choices=e.placeable()
  if not choices:break
  t=choices[0];o=observation(e,t.owner,t);cost=o['extra'][:,9].copy();cost[~o['mask']]=np.inf;e.place(t.id,o['nodes'][int(cost.argmin())])
 return [[] for _ in range(e.c['vehicles'])]

def run_one(job):
 name,seed=job;target=OUT/(name.replace(' ','_')+'_'+str(seed)+'.json')
 if target.exists():return target.name
 spec=json.loads((OUT/'protocol.json').read_text())
 if name=='Greedy':
  from dsls.training import Trainer
  c=json.loads((ROOT/'configs/main.json').read_text());c['seed']=seed;tr=Trainer(c,'random_sac');tr.follower=None;tr.leader=None;tr.fixed=[.15,0,0,0,0];tr._decide=greedy
 else:tr=torch.load(checkpoint_path(name,seed,0),weights_only=False,map_location='cpu')['trainer']
 original=copy.deepcopy(tr.c);module=importlib.import_module(tr.rollout.__func__.__module__);oldenv=module.Environment;dec=tr._decide;ld=tr._leader_action;rows=[];start=time.perf_counter()
 try:
  for case in spec['cases']:
   tr.c=copy.deepcopy(original);tr.c.update(rpc_catalog=str(ROOT/'configs/rpc_splits_v7.json'),dataset_split='dev',**case['overrides']);module.Environment=lambda c,case=case:TraceEnvironment(c,case)
   for scene in spec['scenes']:
    for sampled in ([False] if name=='Greedy' else [False,True]):
     tr._decide=lambda e,d,pending=None,s=sampled:dec(e,not s,pending);tr._leader_action=lambda e,d,s=sampled:ld(e,not s)
     with torch.inference_mode():e,_,_,_=tr.rollout(scene,'evaluate')
     metrics=summarize(e);detail=e.diagnostics();apps=metrics.pop('applications');ind=application_statistics(apps,e.time,e.c['grace']);assert ind['deadline_outcomes_final'] and abs(ind['success_rate']-metrics['success_rate'])<1e-12
     rows.append(dict(case=case['name'],scene=scene,sampled=sampled,metrics=metrics,applications=apps,diagnostics={k:v for k,v in detail.items() if k!='applications'},failures=e.failures()))
   print('SCAN_CASE',name,seed,case['name'],round(time.perf_counter()-start),flush=True)
 finally:module.Environment=oldenv
 write(target,dict(algorithm=name,training_seed=seed,checkpoint=str(checkpoint_path(name,seed,0)) if name!='Greedy' else None,episodes=rows,seconds=time.perf_counter()-start,trained=False,test_used=False));return target.name

def main():
 spec=json.loads((OUT/'protocol.json').read_text());jobs=[(a,s) for a in spec['algorithms'] for s in ([55] if a=='Greedy' else spec['training_seeds'])]
 with concurrent.futures.ProcessPoolExecutor(max_workers=6,mp_context=multiprocessing.get_context('spawn')) as pool:
  for result in pool.map(run_one,jobs):print('SCAN_FILE',result,flush=True)
if __name__=='__main__':main()
