import copy,json,hashlib,math
from pathlib import Path
import numpy as np
from dsls.workload import generated
from dsls.domain import Task,Application
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'runs/scenario_ceiling_audit';CAT=ROOT/'configs/rpc_splits_v7.json'
def dump(path,data):path.write_text(json.dumps(data,indent=2,allow_nan=False,default=lambda x:x.item()))
def base(seed=11):
 c=json.loads((ROOT/'configs/formal_v7/main.json').read_text());c.update(seed=seed,rpc_catalog=str(CAT),dataset_split='dev');return c
SPARSE=[[0,2],[1,3],[0,4],[2,5],[3,6],[4,6],[5,7],[6,7]]
DENSE=[[a,b] for left,right in [([0,1],[2,3,4]),([2,3,4],[5,6]),([5,6],[7])] for a in left for b in right]
def workload(c,scenario):
 if scenario.get('topology'):
  cc=copy.deepcopy(c);cc.pop('rpc_catalog',None);cc.update(nodes=8,edge_probability=0.);apps,tasks=generated(cc);edges=DENSE if scenario['topology']=='dense' else SPARSE
  for app in apps.values():
   real=[u for u in app.tasks if not tasks[u].virtual];owner=app.owner
   for i,u in enumerate(real):tasks[u].cycles=.25e9;tasks[u].external_bits=1e6 if i in [0,1] else 0.;tasks[u].preds={real[j]:2.4e6/len(edges) for j,k in edges if k==i};tasks[u].output_bits=.1e6
   exit_task=tasks[app.id+':exit'];exit_task.preds={real[7]:.1e6}
 else:apps,tasks=generated(c)
 return apps,tasks

def signature(work,include_times=True):
 apps,tasks=work;rows=[(u,t.app,t.owner,t.cycles,t.external_bits,sorted(t.preds.items()),t.output_bits,t.virtual) for u,t in sorted(tasks.items())]
 if include_times:rows+=[(a.id,a.arrival,a.deadline) for a in apps.values()]
 return hashlib.sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest()
def mean_gain(c,a,b,t):
 if a==b:return float('inf')
 from dsls.channel import Radio
 radio=Radio(c)
 def pl(x,y):return 1e-3*(1+float(np.linalg.norm(radio.position(x,t)-radio.position(y,t))))**-2.2
 if np.linalg.norm(radio.position(a,t)-radio.position(b,t))>c['coverage']:return 0.
 d=pl(a,b);mu2=c['rician_k']/(c['rician_k']+1) if c['fading']=='rician' else 0.;N=c['irs_elements'] if c['irs'] else 0;uv=pl(a,'I')*pl('I',b)
 return (math.sqrt(d*mu2)+N*math.sqrt(uv)*mu2)**2+d*(1-mu2)+N*uv*(1-mu2**2)
def app_reference(c,app,tasks):
 ts={u:tasks[u] for u in app.tasks};nodes=['L'+str(app.owner),'B']+['H'+str(i) for i in range(c['helpers'])];hz={n:c['cpu_local'] if n.startswith('L') else c['cpu_bs'] if n=='B' else c['cpu_helper'] for n in nodes};rates={}
 for a in nodes:
  for b in nodes:
   if a==b:rates[a,b]=float('inf')
   else:
    bw=c['bandwidth']/c['rb'];rates[a,b]=bw*math.log2(1+c['tx_power']*mean_gain(c,a,b,app.arrival)/(c['noise_density']*bw))
 def transfer(a,b,bits):return 0. if a==b or bits<=0 else bits/max(rates[a,b],1e-20)
 pending=set(ts);dp={};cp={};colocated={};owner='L'+str(app.owner)
 while pending:
  ready=sorted(u for u in pending if all(p in dp for p in ts[u].preds))
  for u in ready:
   t=ts[u];options=[owner] if t.virtual else nodes;dp[u]={};cp[u]=max([cp[p] for p in t.preds] or [0.])+t.cycles/max(hz.values())
   for n in options:dp[u][n]=t.cycles/hz[n]+max([transfer(owner,n,t.external_bits)]+[min(dp[p][m]+transfer(m,n,b) for m in dp[p]) for p,b in t.preds.items()])
   pending.remove(u)
 W=sum(t.cycles for t in ts.values());end=app.id+':exit';lb=min(dp[end].values());cpu_lb=max(cp.values());all_local=W/c['cpu_local']
 # Serial reference explicitly serializes all external inputs, all CPU work, and all sink outputs.
 # This is feasible under an isolated clear-mean fixed channel, not an oracle future realization.
 roots_bits=sum(t.external_bits for t in ts.values());outputs=sum(ts[p].output_bits for p in ts[end].preds);refs={}
 for n in nodes:refs[n]=W/hz[n]+transfer(owner,n,roots_bits)+transfer(n,owner,outputs)
 return dict(id=app.id,owner=app.owner,arrival=app.arrival,nodes=sum(not t.virtual for t in ts.values()),edges=sum(len(t.preds) for t in ts.values() if not t.virtual),roots=sum(not t.preds for t in ts.values() if not t.virtual),gcycles=W/1e9,input_mbit=roots_bits/1e6,edge_mbit=sum(sum(t.preds.values()) for t in ts.values() if not t.virtual)/1e6,output_mbit=outputs/1e6,cpu_critical_path_lower=cpu_lb,no_contention_compute_radio_lower=lb,isolated_serial_reference=min(refs.values()),all_local_isolated=all_local,deadline=app.deadline-app.arrival,deadline_to_local=(app.deadline-app.arrival)/all_local,deadline_to_critical=(app.deadline-app.arrival)/max(cpu_lb,1e-20),deadline_to_feasible_reference=(app.deadline-app.arrival)/min(refs.values()),co_location_references=refs)

def cpu_capacity_bound(c,apps,tasks):
 F=c['cpu_bs']+c['vehicles']*c['cpu_local']+c['helpers']*c['cpu_helper'];worst=0;prefixes=[]
 for deadline in sorted({a.deadline for a in apps.values()}):
  batch=[a for a in apps.values() if a.deadline<=deadline+1e-9];jobs=sorted([sum(tasks[u].cycles for u in a.tasks) for a in batch],reverse=True);required=sum(jobs);capacity=F*deadline;remaining=required;k=0
  while remaining>capacity+1e-5 and k<len(jobs):remaining-=jobs[k];k+=1
  worst=max(worst,k);prefixes.append(dict(deadline=deadline,apps=len(batch),required_gcycles=required/1e9,maximum_cpu_supply_gcycles=capacity/1e9,minimum_late_apps=k))
 return dict(minimum_late_applications=worst,success_upper_bound=1-worst/len(apps),prefixes=prefixes,definition='Optimistic aggregate CPU necessary condition; ignores dependency, release, communication and ownership constraints, so this is an upper bound on on-time success, not achievable scheduling.')
