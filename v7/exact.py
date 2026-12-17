"""Current-observation list-scheduling rollouts with joint successor placement."""
import math,heapq,bisect
import numpy as np
from dsls.networks import observation as base_observation

class FastPlanner:
 def __init__(self,env):
  self.e=env;self.now=env.time;self.c=env.c;self.ep=int((env.time+1e-9)/self.c['dt']);self.links=env._v7_links if hasattr(env,'_v7_links_key') and env._v7_links_key==(env.time,env.radio.phases.tobytes()) else {};env._v7_links_key=(env.time,env.radio.phases.tobytes());env._v7_links=self.links;self.count=0
  self.ts={t.id:t for t in env.tasks.values() if env.apps[t.app].arrival<=self.now and env.apps[t.app].terminal is None}
  self.children={u:[] for u in self.ts}
  for t in self.ts.values():
   for p,b in t.preds.items():self.children[p].append((t.id,b))
  # Participation is pure at one observation: compute each helper once,not once/task.
  helpers=[n for n in env.cpu if n.startswith('H') and env.participates(n)]
  self.options={u:([t.node] if t.node else ['L'+str(t.owner),'B']+helpers) for u,t in self.ts.items()}
  self.remaining={u:max(0,t.cycles-t.executed) for u,t in self.ts.items()}
  self.fast_hz=max(cpu.hz for cpu in env.cpu.values())
  self.tail={};self.rank={};self.initial=None;self.initial_ready=None;self.prefix={}
  self.cpu_terms={}
  for u,t in self.ts.items():
   rem=self.remaining[u]
   for n in self.options[u]:
    cpu=env.cpu[n]
    self.cpu_terms[u,n]=(rem/cpu.hz,self.c['kappa']*rem*cpu.hz**2,0. if n.startswith('L') else (t.contract['price'] if t.contract else env.price)*rem/1e9)
 def link(self,a,b,bits,release):
  if a==b or bits<=0:return 0.,0.,0.,0.
  key=(a,b)
  if key not in self.links:
   e=self.e;bw=self.c['bandwidth']/self.c['rb'];gain=e.radio.gain(a,b,self.ep);d=float(np.linalg.norm(e.radio.position(a,self.now)-e.radio.position(b,self.now)));p=min(.99,(self.c.get('irs_blockage',self.c['blockage']) if ('I' in (a,b)) else self.c['blockage'])*(1+d/1000));pair=tuple(sorted((a,b)));blocked=e.radio.override.get(pair,e.radio.block_cache.get((pair,self.ep),False))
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
   self.tail[key]=max([min(self.link(n,m,b,self.now)[0]+self.remaining[v]/self.e.cpu[m].hz+self.suffix(v,m) for m in self.options[v]) for v,b in self.children[u]] or [0.])
  return self.tail[key]
 def priority(self,u):
  if u not in self.rank:self.rank[u]=self.remaining[u]/self.fast_hz+max([self.priority(v) for v,b in self.children[u]] or [0.])
  return self.rank[u]
 def initial_state(self):
  if self.initial is None:
   e=self.e;now=self.now;finish={};assign={};available={n:now for n in e.cpu};pending=set(self.ts);slots={n:[] for n in e.cpu};compute=tav=pay=0.
   for t in self.ts.values():
    if t.status=='done':finish[t.id]=t.finish if t.finish is not None else now;assign[t.id]=t.node;pending.remove(t.id)
    elif t.status=='running':
     finish[t.id]=now+self.remaining[t.id]/e.cpu[t.node].hz;assign[t.id]=t.node;available[t.node]=finish[t.id];slots[t.node].append((now,finish[t.id]));pending.remove(t.id)
     en=self.c['kappa']*self.remaining[t.id]*e.cpu[t.node].hz**2;compute+=en;tav+=en if t.node.startswith('L') else 0.;pay+=0. if t.node.startswith('L') else t.contract['price']*self.remaining[t.id]/1e9
   # Preserve actual FCFS order for already queued work, including virtual output joins.
   for n,cpu in e.cpu.items():
    for uid in sorted(cpu.queue,key=lambda u:(e.tasks[u].ready,u)):
     if uid not in pending:continue
     t=self.ts[uid];start_actual=available[n];finish[uid]=start_actual+self.remaining[t.id]/cpu.hz;available[n]=finish[uid];slots[n].append((start_actual,finish[uid]));assign[uid]=n;pending.remove(uid)
     en=self.c['kappa']*self.remaining[t.id]*cpu.hz**2;compute+=en;tav+=en if n.startswith('L') else 0.;pay+=0. if n.startswith('L') else t.contract['price']*self.remaining[t.id]/1e9
   # Initial FCFS intervals are monotone; sort once to include equal-time ties.
   slots={n:tuple(sorted(values)) for n,values in slots.items()}
   self.initial=(finish,assign,available,pending,slots,compute,tav,pay)
   degree={u:sum(p not in finish for p in self.ts[u].preds) for u in pending}
   heap=[(e.apps[self.ts[u].app].deadline-self.priority(u),-self.priority(u),u) for u in pending if degree[u]==0]
   heapq.heapify(heap);self.initial_ready=(degree,heap)
  return self.initial
 def simulate(self,task,forced):
  e=self.e;now=self.now
  f0,a0,av0,p0,s0,compute,tav,pay=self.initial_state()
  finish=f0.copy();assign=a0.copy();available=av0.copy();pending=p0.copy()
  slots={n:list(values) for n,values in s0.items()};wire_available={n:now for n in e.cpu}
  wire=cut=0.;own_compute=own_wire=own_tav=own_pay=0.;first_finish=now;peak_wait=0.;blocked_count=0
  d0,h0=self.initial_ready;degree=d0.copy();heap=h0.copy()
  saved=self.prefix.get(task.id)
  if saved is not None:
   pf,pa,pav,pp,ps,pw,compute,wire,tav,pay,cut,own_compute,own_wire,own_tav,own_pay,first_finish,peak_wait,blocked_count,pd,ph=saved
   finish=pf.copy();assign=pa.copy();available=pav.copy();pending=pp.copy()
   slots={n:list(values) for n,values in ps.items()};wire_available=pw.copy();degree=pd.copy();heap=ph.copy()
  while pending:
   # Until this exact heap item is selected,no candidate-specific choice has occurred.
   # Save a private prefix once; every forced projection resumes from independent copies.
   if heap[0][2]==task.id and task.id not in self.prefix:
    self.prefix[task.id]=(finish.copy(),assign.copy(),available.copy(),pending.copy(),
     {n:tuple(values) for n,values in slots.items()},wire_available.copy(),
     compute,wire,tav,pay,cut,own_compute,own_wire,own_tav,own_pay,first_finish,peak_wait,blocked_count,degree.copy(),heap.copy())
   _,_,u=heapq.heappop(heap);t=self.ts[u];app=e.apps[t.app];choices=[forced] if u==task.id else self.options[u];plans=[]
   # Input order and remaining bits are independent of candidate destination.
   inputs=[]
   if t.external_bits and 'external' not in t.inputs:inputs.append((now,'L'+str(t.owner),t.external_bits,'external'))
   for p,b in t.preds.items():
    if p not in t.inputs:inputs.append((max(now,finish[p]),assign[p],b,p))
   inputs.sort()
   for n in choices:
    arrival=now;te=ce=tb=0.;bcount=0.;mbytes=0.;wire_trial={}
    for release,src,b,token in inputs:
     f=e.flows.get(u+'<-'+token)
     if f is not None and f.finished is None:b=f.remaining
     release=max(release,arrival,wire_trial.get(src,wire_available[src]),wire_trial.get(n,wire_available[n])) if src!=n and b>0 else max(release,arrival)
     dt,en,et,wait=self.link(src,n,b,release);arrival=release+dt
     if src!=n and b>0:wire_trial[src]=wire_trial[n]=arrival
     ce+=en;te+=et;tb+=wait;bcount+=wait>self.c['dt'];mbytes+=b/1e6 if src!=n else 0.
    duration,en,payment=self.cpu_terms[u,n];start=arrival
    if self.c.get('insertion_schedule',False):
     for lo,hi in slots[n]:
      if start+duration<=lo+1e-9:break
      if start<hi-1e-9:start=hi
    else:start=max(arrival,available[n])
    end=start+duration;te+=en if n.startswith('L') else 0.
    bound=end+self.suffix(u,n);risk=1/(1+math.exp(max(-60,min(60,(app.deadline-bound)/.15))))
    score=bound+payment+self.c['reward_energy']*te+self.c['deadline_penalty']*risk+self.c.get('battery_bias',0.)*te
    plans.append((score,en+ce,te,n,end,en,ce,payment,mbytes,start-arrival,bcount,wire_trial))
   _,_,te,n,end,en,ce,payment,mbytes,wait,bcount,wire_chosen=min(plans,key=lambda z:(z[0],z[1]));wire_available.update(wire_chosen);finish[u]=end;assign[u]=n;bisect.insort_right(slots[n],(end-self.remaining[u]/e.cpu[n].hz,end));available[n]=max(available[n],end);pending.remove(u);compute+=en;wire+=ce;tav+=te;pay+=payment;cut+=mbytes;peak_wait=max(peak_wait,wait);blocked_count+=bcount
   for v,_ in self.children[u]:
    if v in pending:
     degree[v]-=1
     if degree[v]==0:heapq.heappush(heap,(e.apps[self.ts[v].app].deadline-self.priority(v),-self.priority(v),v))
   if t.app==task.app:own_compute+=en;own_wire+=ce;own_tav+=te;own_pay+=payment
   if u==task.id:first_finish=end
  apps={self.ts[u].app for u in self.ts};response={a:max(finish[u] for u in e.apps[a].tasks)-e.apps[a].arrival for a in apps};risk={a:1/(1+math.exp(max(-60,min(60,(self.c['deadline']-r)/.15)))) for a,r in response.items()};cost=sum(min(r,self.c['deadline']+self.c['grace']) for r in response.values())+self.c['reward_energy']*tav+self.c['reward_payment']*pay+self.c['deadline_penalty']*sum(risk.values())+self.c.get('battery_bias',0.)*tav;own=response[task.app];slack=self.c['deadline']-own
  return np.array([cost,own,slack,risk[task.app],compute+wire,tav,pay,own_compute,own_wire,own_tav,own_pay,cut,peak_wait,first_finish-now,self.suffix(task.id,forced),blocked_count,len(apps),e.cpu[forced].hz/1e9],dtype=np.float32)
