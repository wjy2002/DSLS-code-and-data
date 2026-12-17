"""Periodic central-controller evaluation with real resource progress during decisions."""
import os
os.environ.setdefault('DSLS_V7_REVISION','calibrated')
import copy,json,random,time,math,sys,concurrent.futures,multiprocessing
from pathlib import Path
import numpy as np,torch
from scene_calibration_v7 import TraceEnvironment
from v4_diagnose import summarize
from v7.standard_baselines import build_standard,GreedyTrainer
from algorithm_diagnosis_summary import aggregate
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'runs/final_algorithm_study';RESOURCE=ROOT/'runs/follower_resource_study';SEEDS=[11,22,33,44]
METHODS=['joint','aligned','final_candidate','fixed_original','ddqn_standard','shared_td3','random_standard','greedy','fixed_opt']
torch.set_num_threads(1)
def dump(p,j):
 with p.open('x') as f:json.dump(j,f,indent=2,allow_nan=False,default=lambda x:x.item())
def selected(method):
 if method=='joint':return 6240
 if method=='random_standard':return 6240
 if method=='greedy':return 0
 folder=OUT if method=='final_candidate' else RESOURCE
 return min([3120,6240],key=lambda step:np.mean([json.loads((folder/f'{method}_{s}.json').read_text())['evaluations'][str(step)]['summary'][mode]['execution_cost'] for s in SEEDS for mode in ['deterministic','sampled']]))
def load(method,seed):
 if method=='greedy':
  tr=build_standard(seed,'fixed_original');tr.__class__=GreedyTrainer;tr.follower=None;return tr
 folder=ROOT/'runs/algorithm_diagnosis_cpu_fixed/development' if method=='joint' else ROOT/'runs/leader_response_study' if method=='random_standard' else OUT if method=='final_candidate' else RESOURCE
 return torch.load(folder/f'{method}_{seed}_{selected(method)}.pt',weights_only=False,map_location='cpu')['trainer']
def expected(method,seed,scene,sampled):
 if method=='greedy':j=json.loads((ROOT/'runs/leader_response_study/greedy_latency.json').read_text());return next(r for r in j['rows'] if r['seed']==seed and r['scene']==scene and r['sampled']==sampled)
 folder=ROOT/'runs/algorithm_diagnosis_cpu_fixed/development' if method=='joint' else ROOT/'runs/leader_response_study' if method=='random_standard' else OUT if method=='final_candidate' else RESOURCE
 j=json.loads((folder/f'{method}_{seed}.json').read_text());return next(r for r in j['evaluations'][str(selected(method))]['episodes'] if r['scene']==scene and r['sampled']==sampled)
def run(tr,scene,sampled,cost=None,vehicles=3,helpers=2):
 random.seed(scene);np.random.seed(scene);torch.manual_seed(scene);tr.last_entropy=0.;tr.training_mode='evaluate';oldconfig=tr.c;c=copy.deepcopy(tr.c);c.update(seed=scene,dataset_split='dev',vehicles=vehicles,helpers=helpers);tr.c=c;e=TraceEnvironment(c,{'overrides':{}});tr.timings={};action_times=[];leader_times=[];cycle_times=[];stage=dict(gnn=0.,sample=0.);busy=[False];stacks={};handles=[];app_overhead={a:0. for a in e.apps};events=[];skipped=0;n=0;macro=-1
 model=getattr(tr.follower,'model',None) if tr.follower is not None else None
 if model is None and tr.follower is not None:model=getattr(tr.follower,'actor',None)
 if model is not None:
  for m in model.modules():
   if m.__class__.__name__ in ('SparseEncoder','ReZeroBiDirEncoderV8','ReZeroBiDirEncoderV6'):
    def pre(mod,args):stacks[id(mod)]=time.perf_counter() if busy[0] else None
    def post(mod,args,out):
     if stacks[id(mod)] is not None:stage['gnn']+=time.perf_counter()-stacks[id(mod)]
    handles.extend([m.register_forward_pre_hook(pre),m.register_forward_hook(post)])
 sample=getattr(tr.follower,'sample',None) if tr.follower is not None else None
 if sample:
  def sm(*args,**kw):
   busy[0]=True;stamp=time.perf_counter();result=sample(*args,**kw);stage['sample']+=time.perf_counter()-stamp;busy[0]=False;return result
  tr.follower.sample=sm
 def advance(duration):
  if duration>0:e.advance(min(duration,max(0.,e.horizon-e.time)))
 try:
  with torch.inference_mode():
   while e.time<e.horizon-1e-9:
    tick=n*c['dt'];advance(max(0.,tick-e.time));cycle_clock=time.perf_counter();runtime_in_executor=0.;action_begin=len(action_times);leader_begin=len(leader_times)
    if n//c['macro_steps']>macro:
     stamp=time.perf_counter();raw,a=tr._leader_action(e,not sampled);elapsed=time.perf_counter()-stamp;leader_times.append(elapsed);applied_delay=elapsed if cost=='live' else cost['leader_seconds'] if cost else 0.;start=e.time;stamp=time.perf_counter();advance(applied_delay);runtime_in_executor+=time.perf_counter()-stamp;e.set_leader(a);macro=n//c['macro_steps']
     active=[aid for aid,app in e.apps.items() if app.arrival<=start and app.terminal is None]
     for aid in active:app_overhead[aid]+=applied_delay/max(1,len(active))
     events.append(dict(kind='leader',observed=start,applied=e.time,delay=applied_delay))
    original_place=e.place;original_placeable=e.placeable
    allowed={t.id for t in original_placeable() if all(e.tasks[p].status=='done' or (e.tasks[p].status=='running' and (e.tasks[p].cycles-e.tasks[p].executed)/e.cpu[e.tasks[p].node].hz<=e.c['dt']) for p in t.preds)}
    e.placeable=lambda:[t for t in original_placeable() if t.id in allowed]
    clock=[time.perf_counter()]
    def place(uid,node):
     nonlocal runtime_in_executor
     elapsed=time.perf_counter()-clock[0];action_times.append(elapsed);duration=elapsed if cost=='live' else cost['task_seconds'] if cost else 0.;start=e.time;stamp=time.perf_counter();advance(duration);runtime_in_executor+=time.perf_counter()-stamp;app_overhead[e.tasks[uid].app]+=duration
     if e.time>=e.horizon-1e-9 or e.tasks[uid] not in e.placeable():
      result=(node,'controller_expired');events.append(dict(kind='task',task=uid,observed=start,applied=e.time,delay=duration,accepted=False))
     else:
      result=original_place(uid,node);events.append(dict(kind='task',task=uid,observed=start,applied=e.time,delay=duration,accepted=True,raw=node,executed=result[0],reason=result[1]))
     clock[0]=time.perf_counter();return result
    e.place=place
    try:tr._decide(e,not sampled)
    finally:e.place=original_place;e.placeable=original_placeable
    cycle_elapsed=max(0.,time.perf_counter()-cycle_clock-runtime_in_executor);cycle_times.append(cycle_elapsed)
    if cost=='live':advance(max(0.,cycle_elapsed-sum(action_times[action_begin:])-sum(leader_times[leader_begin:])))
    next_n=max(n+1,int(math.ceil((e.time-1e-10)/c['dt'])));skipped+=next_n-n-1;n=next_n
    advance(max(0.,min(e.horizon,n*c['dt'])-e.time))
  m=summarize(e);apps=m.pop('applications');assert len(apps)==vehicles*c['apps_per_vehicle']
  observed={a['task']:a['executed'] for a in e.actions}
  return dict(scene=scene,sampled=sampled,metrics=m,applications=apps,executed_placements=observed,timing=dict(action_seconds=action_times,leader_seconds=leader_times,cycle_seconds=cycle_times,feature_total_seconds=tr.timings.get('candidate_and_graph',0.),gnn_total_seconds=stage['gnn'],Actor_probability_seconds=max(0.,stage['sample']-stage['gnn']),app_decision_overhead=app_overhead,controller_expired=sum(not x['accepted'] for x in events if x['kind']=='task'),skipped_nominal_ticks=skipped),controller_events=events)
 finally:
  tr.c=oldconfig
  if sample:tr.follower.__dict__.pop('sample',None)
  for handle in handles:handle.remove()
def profile_method(method):
 target=OUT/f'timing_{method}.json'
 if target.exists():return
 tr=load(method,11);rows=[]
 for vehicles,helpers in [(3,2),(6,4)]:
  for repeat in range(3):
   r=run(tr,31001,False,vehicles=vehicles,helpers=helpers)
   if vehicles==3:
    ref=expected(method,11,31001,False);assert r['executed_placements']==ref['executed_placements'],method
    for key in ['success_rate','execution_cost','bs_utility','system_j']:assert abs(r['metrics'][key]-ref['metrics'][key])<1e-8,(method,key,r['metrics'][key],ref['metrics'][key])
   rows.append(dict(method=method,vehicles=vehicles,helpers=helpers,repeat=repeat,**r));print('CLOCK_PROFILE',method,vehicles,repeat,flush=True)
 models={}
 for vehicles in [3,6]:
  rr=[r for r in rows if r['vehicles']==vehicles and r['repeat']>0];actions=[x for r in rr for x in r['timing']['action_seconds']];leaders=[x for r in rr for x in r['timing']['leader_seconds']];cycles=[x for r in rr for x in r['timing']['cycle_seconds']];count=len(actions)
  complete=max(float(np.mean(actions)),(sum(cycles)-sum(leaders))/count);factor=complete/max(float(np.mean(actions)),1e-12)
  models[str(vehicles)]=dict(task_seconds=complete,task_pre_dispatch_seconds=float(np.mean(actions)),bookkeeping_scale=factor,task_p95_seconds=float(np.quantile(actions,.95))*factor,leader_seconds=float(np.mean(leaders)),leader_p95_seconds=float(np.quantile(leaders,.95)),task_samples=count,Leader_samples=len(leaders),feature_ms=sum(r['timing']['feature_total_seconds'] for r in rr)/count*1000,GNN_ms=sum(r['timing']['gnn_total_seconds'] for r in rr)/count*1000,Actor_probability_ms=sum(r['timing']['Actor_probability_seconds'] for r in rr)/count*1000,cycle_ms=float(np.mean(cycles))*1000,DAG_amortized_ms=sum(sum(r['timing']['cycle_seconds']) for r in rr)/(len(rr)*vehicles*10)*1000)
 dump(target,dict(method=method,rows=rows,cost_model=models,thread_count=1,CPU='INTEL XEON GOLD6530',scope='First repeat discarded as warm-up. Frozen mean per-method,size costs allow deterministic replay; p95 sensitivity is separate. Measured task wall includes features,Actor and actual decision bookkeeping before dispatch; executor time excluded. Zero-cost main behavior asserted equal archived actions and metrics.',test_used=False))
def evaluate_job(job):
 method,seed=job;target=OUT/f'clock_evaluation_{method}_{seed}.json'
 if target.exists():return
 tr=load(method,seed);model=json.loads((OUT/f'timing_{method}.json').read_text())['cost_model']['3'];rows=[]
 for scene in range(31001,31007):
  for sampled in [False,True]:
   r=run(tr,scene,sampled,cost=model);r.update(seed=seed,method=method);rows.append(r)
 # Conservative sensitivity on a predeclared two-scene subset, not model selection.
 high=dict(task_seconds=model['task_p95_seconds'],leader_seconds=model['leader_p95_seconds']);sensitivity=[]
 if method in ['joint','aligned','final_candidate','fixed_original']:
  for scene in [31001,31002]:
   for sampled in [False,True]:
    r=run(tr,scene,sampled,cost=high);r.update(seed=seed,method=method);sensitivity.append(r)
 dump(target,dict(method=method,seed=seed,cost_model=model,rows=rows,summary=aggregate(rows),p95_sensitivity=sensitivity,scope='Same physical definitions,all arrivals remain in denominator. Serial periodic controller advances CPU/radio/arrivals while computing. Initial ready set fixed each period, skipped ticks discarded. No posthoc addition to successful-only latency. Development evaluation, no training.',test_used=False));print('CLOCK_EVALUATED',method,seed,flush=True)
def live_method(method):
 target=OUT/f'live_clock_{method}.json'
 if target.exists():return
 tr=load(method,11);rows=[]
 for scene in [31001,31002]:
  for sampled in [False,True]:
   r=run(tr,scene,sampled,cost='live');r.update(seed=11,method=method);rows.append(r)
 dump(target,dict(method=method,seed=11,rows=rows,summary=aggregate(rows),scope='Actual per-decision perf_counter elapsed time injected into executor on this CPU host,including controller bookkeeping remainder. Two scenes,both modes; timing varies with host scheduling,not an independent model-selection sample. Main reproducible evaluation uses frozen measured mean costs,reported separately.',test_used=False))
 print('LIVE_CLOCK',method,flush=True)
if __name__=='__main__':
 if sys.argv[1]=='profile':
  methods=sys.argv[2:] or METHODS
  with concurrent.futures.ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:list(pool.map(profile_method,methods))
 elif sys.argv[1]=='live':
  for method in (sys.argv[2:] or METHODS):live_method(method)
 else:
  jobs=[(m,s) for m in (sys.argv[2:] or METHODS) for s in (SEEDS if m!='greedy' else [11])]
  with concurrent.futures.ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:list(pool.map(evaluate_job,jobs))
