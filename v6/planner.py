"""Current-observation list-scheduling rollouts with joint successor placement."""
import math
import numpy as np
from dsls.networks import observation as base_observation

class Planner:
 def __init__(self,env):
  self.e=env;self.now=env.time;self.c=env.c;self.ep=int((env.time+1e-9)/self.c['dt']);self.links={};self.count=0
  self.ts={t.id:t for t in env.tasks.values() if env.apps[t.app].arrival<=self.now and env.apps[t.app].terminal is None}
  self.children={u:[] for u in self.ts}
  for t in self.ts.values():
   for p,b in t.preds.items():self.children[p].append((t.id,b))
  self.options={u:([t.node] if t.node else ['L'+str(t.owner),'B']+[n for n in env.cpu if n.startswith('H') and env.participates(n)]) for u,t in self.ts.items()}
  self.tail={};self.rank={}
 def link(self,a,b,bits,release):
  if a==b or bits<=0:return 0.,0.,0.,0.
  key=(a,b)
  if key not in self.links:
   e=self.e;bw=self.c['bandwidth']/self.c['rb'];gain=e.radio.gain(a,b,self.ep);d=float(np.linalg.norm(e.radio.position(a,self.now)-e.radio.position(b,self.now)));p=min(.99,self.c['blockage']*(1+d/1000));pair=tuple(sorted((a,b)));blocked=e.radio.override.get(pair,e.radio.block_cache.get((pair,self.ep),False))
   nominal=1e-3*(1+d)**-2.2;clear=max(gain,nominal*.5);clear_rate=bw*np.log2(1+self.c['tx_power']*clear/(self.c['noise_density']*bw));actual_rate=bw*np.log2(1+self.c['tx_power']*gain/(self.c['noise_density']*bw))
   self.links[key]=(p,float(blocked),float(clear_rate),float(actual_rate))
  p,blocked,clear,actual=self.links[key];rho=self.c['blockage_correlation'];future_p=p+(blocked-p)*rho**(max(0,release-self.now)/self.c['dt']);recover=max(.001,(1-rho)*(1-p));q=self.c.get('risk_quantile',.8)
  # Unconditional quantile of geometric recovery, plus a mean-risk floor.
  quantile=0. if future_p<=1-q else self.c['dt']*math.ceil(math.log((1-q)/max(future_p,1e-9))/math.log(1-recover))
  wait=max(quantile,future_p*self.c['dt']/recover*self.c.get('risk_mean_weight',.3));active=bits/max(clear,1.)
  if actual>0 and release-self.now<self.c['dt'] and bits/actual<=wait+active:wait=0.;active=bits/actual
  energy=active*(self.c['tx_power']+self.c['rx_power']);tav=active*((self.c['tx_power'] if a.startswith('L') else 0)+(self.c['rx_power'] if b.startswith('L') else 0))
  return active+wait,energy,tav,wait
 def suffix(self,u,n):
  key=(u,n)
  if key not in self.tail:
   self.tail[key]=max([min(self.link(n,m,b,self.now)[0]+max(0,self.ts[v].cycles-self.ts[v].executed)/self.e.cpu[m].hz+self.suffix(v,m) for m in self.options[v]) for v,b in self.children[u]] or [0.])
  return self.tail[key]
 def priority(self,u):
  if u not in self.rank:self.rank[u]=max(0,self.ts[u].cycles-self.ts[u].executed)/max(c.hz for c in self.e.cpu.values())+max([self.priority(v) for v,b in self.children[u]] or [0.])
  return self.rank[u]
 def simulate(self,task,forced):
  e=self.e;now=self.now;finish={};assign={};available={n:now for n in e.cpu};pending=set(self.ts);slots={n:[] for n in e.cpu};wire_available={n:now for n in e.cpu};compute=wire=tav=pay=cut=0.;own_compute=own_wire=own_tav=own_pay=0.;first_finish=now;peak_wait=0.;blocked_count=0
  for t in self.ts.values():
   if t.status=='done':finish[t.id]=t.finish if t.finish is not None else now;assign[t.id]=t.node;pending.remove(t.id)
   elif t.status=='running':
    finish[t.id]=now+max(0,t.cycles-t.executed)/e.cpu[t.node].hz;assign[t.id]=t.node;available[t.node]=finish[t.id];slots[t.node].append((now,finish[t.id]));pending.remove(t.id)
    en=self.c['kappa']*max(0,t.cycles-t.executed)*e.cpu[t.node].hz**2;compute+=en;tav+=en if t.node.startswith('L') else 0.;pay+=0. if t.node.startswith('L') else t.contract['price']*max(0,t.cycles-t.executed)/1e9
  # Preserve actual FCFS order for already queued work, including virtual output joins.
  for n,cpu in e.cpu.items():
   for uid in sorted(cpu.queue,key=lambda u:(e.tasks[u].ready,u)):
    if uid not in pending:continue
    t=self.ts[uid];start_actual=available[n];finish[uid]=start_actual+max(0,t.cycles-t.executed)/cpu.hz;available[n]=finish[uid];slots[n].append((start_actual,finish[uid]));assign[uid]=n;pending.remove(uid)
    en=self.c['kappa']*max(0,t.cycles-t.executed)*cpu.hz**2;compute+=en;tav+=en if n.startswith('L') else 0.;pay+=0. if n.startswith('L') else t.contract['price']*max(0,t.cycles-t.executed)/1e9
  while pending:
   ready=[u for u in pending if all(p in finish for p in self.ts[u].preds)]
   u=min(ready,key=lambda u:(e.apps[self.ts[u].app].deadline-self.priority(u),-self.priority(u),u));t=self.ts[u];app=e.apps[t.app];choices=[forced] if u==task.id else self.options[u];plans=[]
   for n in choices:
    arrival=now;te=ce=tb=0.;bcount=0.;mbytes=0.;wire_trial=dict(wire_available)
    inputs=[]
    if t.external_bits and 'external' not in t.inputs:inputs.append((now,'L'+str(t.owner),t.external_bits,'external'))
    for p,b in t.preds.items():
     if p not in t.inputs:inputs.append((max(now,finish[p]),assign[p],b,p))
    for release,src,b,token in sorted(inputs):
     f=e.flows.get(u+'<-'+token)
     if f is not None and f.finished is None:b=f.remaining
     release=max(release,arrival,wire_trial[src],wire_trial[n]) if src!=n and b>0 else max(release,arrival)
     dt,en,et,wait=self.link(src,n,b,release);arrival=release+dt
     if src!=n and b>0:wire_trial[src]=wire_trial[n]=arrival
     ce+=en;te+=et;tb+=wait;bcount+=wait>self.c['dt'];mbytes+=b/1e6 if src!=n else 0.
    duration=max(0,t.cycles-t.executed)/e.cpu[n].hz;start=arrival
    if self.c.get('insertion_schedule',False):
     for lo,hi in sorted(slots[n]):
      if start+duration<=lo+1e-9:break
      if start<hi-1e-9:start=hi
    else:start=max(arrival,available[n])
    end=start+duration;en=self.c['kappa']*max(0,t.cycles-t.executed)*e.cpu[n].hz**2;te+=en if n.startswith('L') else 0.;payment=0. if n.startswith('L') else (t.contract['price'] if t.contract else e.price)*max(0,t.cycles-t.executed)/1e9
    bound=end+self.suffix(u,n);risk=1/(1+math.exp(np.clip((app.deadline-bound)/.15,-60,60)))
    score=bound+payment+self.c['reward_energy']*te+self.c['deadline_penalty']*risk+self.c.get('battery_bias',0.)*te
    plans.append((score,en+ce,te,n,end,en,ce,payment,mbytes,start-arrival,bcount,wire_trial))
   _,_,te,n,end,en,ce,payment,mbytes,wait,bcount,wire_available=min(plans,key=lambda z:(z[0],z[1]));finish[u]=end;assign[u]=n;slots[n].append((end-max(0,t.cycles-t.executed)/e.cpu[n].hz,end));available[n]=max(available[n],end);pending.remove(u);compute+=en;wire+=ce;tav+=te;pay+=payment;cut+=mbytes;peak_wait=max(peak_wait,wait);blocked_count+=bcount
   if t.app==task.app:own_compute+=en;own_wire+=ce;own_tav+=te;own_pay+=payment
   if u==task.id:first_finish=end
  apps={self.ts[u].app for u in self.ts};response={a:max(finish[u] for u in e.apps[a].tasks)-e.apps[a].arrival for a in apps};risk={a:1/(1+math.exp(np.clip((self.c['deadline']-r)/.15,-60,60))) for a,r in response.items()};cost=sum(min(r,self.c['deadline']+self.c['grace']) for r in response.values())+self.c['reward_energy']*tav+self.c['reward_payment']*pay+self.c['deadline_penalty']*sum(risk.values())+self.c.get('battery_bias',0.)*tav;own=response[task.app];slack=self.c['deadline']-own
  return np.array([cost,own,slack,risk[task.app],compute+wire,tav,pay,own_compute,own_wire,own_tav,own_pay,cut,peak_wait,first_finish-now,self.suffix(task.id,forced),blocked_count,len(apps),e.cpu[forced].hz/1e9],dtype=np.float32)

def observation(env,owner,task=None):
 o=base_observation(env,owner,task)
 if task is not None:
  planner=Planner(env);o['plan']=np.stack([planner.simulate(task,n) if o['mask'][i] else np.zeros(18,dtype=np.float32) for i,n in enumerate(o['nodes'])]);best=float(o['plan'][o['mask'],0].min());o['regret']=o['plan'][:,0]-best
  if env.c.get('hybrid_actor',False):
   from v5.features import forecast,correct_output_queue
   o['extra']=np.stack([forecast(env,task,n) for n in o['nodes']]);correct_output_queue(o,env.c)
  # A comparable current TaV cost-to-go; this is a prediction, never a changed reward.
 return o
