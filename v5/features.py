"""Current-CSI DAG suffix reservation forecast; never reads a future channel epoch."""
import math
import numpy as np
from dsls.networks import observation as base_observation
N_EXTRA=12

def transfer(env,src,dst,bits,release):
 if bits<=0 or src==dst:return 0.,0.,0.,0.
 epoch=int((env.time+1e-9)/env.c['dt']);bw=env.c['bandwidth']/env.c['rb'];gain=env.radio.gain(src,dst,epoch)
 d=float(np.linalg.norm(env.radio.position(src,env.time)-env.radio.position(dst,env.time)))
 p=min(.99,env.c['blockage']*(1+d/1000));rho=env.c['blockage_correlation']
 pair=tuple(sorted((src,dst)));blocked=env.radio.override.get(pair,env.radio.block_cache.get((pair,epoch),False))
 # Conditional expected recovery from observed blockage, not simulator future RNG.
 dt=max(0.,release-env.time);future_p=p+(float(blocked)-p)*rho**(dt/env.c['dt'])
 wait=future_p*env.c['dt']/max(.01,(1-rho)*(1-p))
 nominal=1e-3*(1+d)**-2.2
 # Current measured usable path; geometry-only mean if currently unavailable.
 used=max(gain,nominal*.25) if blocked else max(gain,1e-20)
 rate=bw*np.log2(1+env.c['tx_power']*used/(env.c['noise_density']*bw))
 active=bits/max(rate,1.);tx=env.c['tx_power']*active;rx=env.c['rx_power']*active
 # A working reflected path competes with waiting for recovery; select quicker estimate.
 if gain>0:
  actual_rate=bw*np.log2(1+env.c['tx_power']*gain/(env.c['noise_density']*bw));direct_active=bits/max(actual_rate,1.)
  if direct_active<=wait+active:wait=0.;active=direct_active;tx=env.c['tx_power']*active;rx=env.c['rx_power']*active
 tav=(tx if src.startswith('L') else 0.)+(rx if dst.startswith('L') else 0.)
 return wait+active,tx+rx,tav,wait

def forecast(env,task,node):
 app=env.apps[task.app];ts=[env.tasks[u] for u in app.tasks];assignment={t.id:(t.node if t.node is not None else node) for t in ts};assignment[task.id]=node
 available={n:env.time+sum(max(0,t.cycles-t.executed) for t in env.tasks.values() if t.app!=app.id and t.node==n and t.status not in ('done','cancelled'))/cpu.hz for n,cpu in env.cpu.items()}
 finish={};compute=wire=tav=payment=cut=0.;pending=set(t.id for t in ts)
 for t in ts:
  if t.status=='done':finish[t.id]=t.finish if t.finish is not None else env.time;pending.remove(t.id)
  elif t.status=='running':
   finish[t.id]=env.time+max(0,t.cycles-t.executed)/env.cpu[t.node].hz;available[t.node]+=max(0,t.cycles-t.executed)/env.cpu[t.node].hz;pending.remove(t.id)
 # Remaining work energy/payment, including active jobs, is accounted exactly at fixed Hz.
 for t in ts:
  n=assignment[t.id];rem=max(0,t.cycles-t.executed);e=env.c['kappa']*rem*env.cpu[n].hz**2;compute+=e
  if n.startswith('L'):tav+=e
  else:payment+=(t.contract['price'] if t.contract else env.price)*rem/1e9
 while pending:
  ready=[env.tasks[u] for u in pending if all(p in finish for p in env.tasks[u].preds)]
  if not ready:raise ValueError('Non-DAG or missing predecessor in forecast')
  # Critical/arrival order for the app, reservations from all other arrived commitments.
  t=min(ready,key=lambda t:(max([finish[p] for p in t.preds] or [env.time]),t.id));n=assignment[t.id];arr=env.time
  inputs=[]
  if t.external_bits and 'external' not in t.inputs:inputs.append((env.time,'L'+str(t.owner),t.external_bits,'external'))
  for p,b in t.preds.items():
   if p not in t.inputs:inputs.append((max(env.time,finish[p]),assignment[p],b,p))
  for release,src,b,token in sorted(inputs):
   existing=next((f for f in env.flows.values() if f.task==t.id and f.token==token and f.finished is None),None)
   if existing is not None:b=existing.remaining
   delay,energy,te,wait=transfer(env,src,n,b,max(arr,release));arr=max(arr,release)+delay;wire+=energy;tav+=te
   if src!=n:cut+=b/1e6
  start=max(arr,available[n]) if not t.virtual else arr;duration=max(0,t.cycles-t.executed)/env.cpu[n].hz
  finish[t.id]=start+duration
  if not t.virtual:available[n]=finish[t.id]
  pending.remove(t.id)
 end=max(finish.values());response=max(0,end-app.arrival);slack=app.deadline-end
 risk=1/(1+math.exp(max(-60,min(60,slack/.2))))
 cost=min(response,env.c['deadline']+env.c['grace'])+env.c['reward_energy']*tav+env.c['reward_payment']*payment+env.c['deadline_penalty']*risk
 # All these predictions use only current arrivals, committed locations and CSI.
 successors={t.id:[u.id for u in ts if t.id in u.preds] for t in ts};cp={}
 def longest(tid):
  if tid not in cp:cp[tid]=max(0,env.tasks[tid].cycles-env.tasks[tid].executed)/max(c.hz for c in env.cpu.values())+max([longest(u) for u in successors[tid]] or [0.])
  return cp[tid]
 workload=sum(max(0,t.cycles-t.executed) for t in ts if not t.virtual)/1e9
 extra=[min(response,20.),np.clip(slack,-20,20),compute,wire,tav,payment,cut,longest(task.id),max(0,available[node]-env.time),cost,risk,workload]
 return np.asarray(extra,dtype=np.float32)

def observation(env,owner,task=None):
 o=base_observation(env,owner,task)
 if task is not None:
  o['extra']=np.stack([forecast(env,task,n) for n in o['nodes']])
  if env.c.get('virtual_queue_forecast',False):correct_output_queue(o,env.c)
 return o

def teacher(o):
 valid=np.flatnonzero(o['mask']);c=o['extra'];return int(min(valid,key=lambda j:(round(float(c[j,9]),6),float(c[j,2]+c[j,3]))))

def correct_output_queue(o,c):
 """Observable current-queue correction, also valid on recorded BC observations."""
 if not (c['return_output'] or c['output_consumer']=='local'):return o
 # Candidate 0 is the task owner's local CPU, with actual running and queued work.
 elapsed=c['deadline']-float(o['placement'][0,12]);frontier=elapsed+float(o['placement'][0,0]+o['placement'][0,1])
 x=o['extra'];old_response=x[:,0].copy();old_risk=x[:,10].copy();new_response=np.maximum(old_response,frontier)
 slack=c['deadline']-new_response;risk=1/(1+np.exp(np.clip(slack/.2,-60,60)))
 x[:,0]=np.minimum(new_response,20.);x[:,1]=np.clip(slack,-20,20);x[:,10]=risk
 x[:,9]+=c['reward_delay']*(np.minimum(new_response,c['deadline']+c['grace'])-np.minimum(old_response,c['deadline']+c['grace']))+c['deadline_penalty']*(risk-old_risk)
 return o
