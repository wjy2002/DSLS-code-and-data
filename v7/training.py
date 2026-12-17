import copy,random,time
import numpy as np
import torch
from dsls.training import Trainer
from dsls.learning import PPO as PPOBase
from .learning import PPO
from .baselines import Baseline
from .environment import Environment
from .features import observation
from .networks import Policy as V7Policy
from dsls.networks import observation as base_observation
from v5.features import observation as legacy_observation
from .leader import state as leader_state
class TrainerV7(Trainer):
 def _leader_state(self,env):return leader_state(env,getattr(self,'last_entropy',0.))
 def _leader_action(self,env,deterministic):
  if getattr(self,'fixed_leader_action',None) is not None:return None,np.asarray(self.fixed_leader_action,dtype=np.float32)
  if self.c.get('conditioned',False) and getattr(self,'training_mode','evaluate')=='follower' and random.random()<.25:
   price=random.choice([0.,.1,.15,.3,.5,.75,1.]);phases=np.random.uniform(0,2*np.pi,self.c['irs_groups']);return None,np.r_[price,phases].astype(np.float32)
  if self.leader:return self.leader.action(self._leader_state(env),deterministic)
  return None,np.asarray(self.fixed,dtype=np.float32)
 def _decide(self,env,deterministic,pending=None):
  factors=[[] for _ in range(self.c['vehicles'])];ent=[]
  while True:
   choices=env.placeable()
   if self.c.get('just_in_time',False):choices=[t for t in choices if all(env.tasks[p].status=='done' or (self.c.get('release_lookahead',False) and env.tasks[p].status=='running' and (env.tasks[p].cycles-env.tasks[p].executed)/env.cpu[env.tasks[p].node].hz<=env.c['dt']) for p in t.preds)]
   if not choices:break
   priority=int(round(env.time/env.c['dt']))%env.c['vehicles'];t=min(choices,key=lambda t:((t.owner-priority)%env.c['vehicles'],t.id));start=time.perf_counter();o=observation(env,t.owner,t) if isinstance(getattr(self.follower,'model',None),V7Policy) else legacy_observation(env,t.owner,t) if self.follower is not None else base_observation(env,t.owner,t);self.timings['candidate_and_graph']=self.timings.get('candidate_and_graph',0)+time.perf_counter()-start;agent=self.follower;start=time.perf_counter()
   if agent is None:a=int(random.choice(np.flatnonzero(o['mask'])));lp=0.
   elif isinstance(agent,PPOBase):a,lp=agent.sample(o,deterministic);ent.append(agent.last_entropy)
   else:a=agent.sample(o,deterministic);lp=0.
   self.timings['follower_inference']=self.timings.get('follower_inference',0)+time.perf_counter()-start;executed,reason=env.place(t.id,o['nodes'][a]);value=float(agent.model.v(o).detach()) if isinstance(agent,PPOBase) and getattr(self,'training_mode','evaluate')=='follower' else 0.;f=dict(obs=o,raw=a,old_log_prob=lp,value=value,executed=o['nodes'].index(executed),reason=reason)
   if isinstance(agent,PPOBase):f['old_probs']=agent.last_probs.copy()
   factors[t.owner].append(f)
   if pending is not None:
    if pending[t.owner] is not None:
     old,oa,reward,steps=pending[t.owner];self.follower.push(old,oa,reward,o,False,steps)
    pending[t.owner]=(o,a,0.,0)
  if ent:self.last_entropy=float(np.mean(ent))
  return factors
 def rollout(self,seed,mode='evaluate',limit=None):
     self.last_entropy=0.;self.training_mode=mode
     random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
     c=copy.deepcopy(self.c);c['seed']=seed;env=Environment(c);records=[];macro=None;mr=0.;steps=0;macro_elapsed=0.;total_bs=0.;total_fr=0.;stats={}
     pending=[None]*c['vehicles'] if isinstance(self.follower,Baseline) and mode=='follower' else None
     while (env.time < env.horizon-1e-9 if mode!='evaluate' or c.get('budget_horizon') else not env.done):
         if steps%c['macro_steps']==0:
             if macro is not None and mode=='leader':
                 s,raw=macro;self.leader.push(s,raw,mr,self._leader_state(env),False,macro_elapsed);stats.update(self.leader.update());self.leader_updates+=stats.get('sac_updates',0)
             state=self._leader_state(env);start=time.perf_counter();raw,action=self._leader_action(env,mode=='evaluate')
             self.timings['sac_inference']=self.timings.get('sac_inference',0)+time.perf_counter()-start
             env.set_leader(action);macro=(state,raw);mr=0.;macro_elapsed=0.
         states=[observation(env,v) for v in range(c['vehicles'])]
         if isinstance(self.follower,PPO) and mode=='follower':
             with torch.no_grad():values=np.asarray([float(self.follower.model.v(o)) for o in states])
         else:values=np.zeros(c['vehicles'])
         factors=self._decide(env,mode=='evaluate',pending)
         old_time=env.time;reward,bs=env.advance(c['dt']);mr+=c['gamma']**macro_elapsed*bs;macro_elapsed+=(env.time-old_time)/c['dt'];total_bs+=bs;total_fr+=float(sum(reward));steps+=1;self.interactions+=1
         if pending is not None:
             for v,p in enumerate(pending):
                 if p is not None:
                     o,a,r,n=p;pending[v]=(o,a,r+c['gamma']**n*reward[v],n+1)
             stats.update(self.follower.update())
         records.append(dict(states=states,factors=factors,values=values,rewards=reward,done=np.asarray([all(a.terminal is not None for a in env.apps.values() if a.owner==v) for v in range(c['vehicles'])])))
         if limit and steps>=limit:break
     if mode=='leader' and macro is not None:
         s,raw=macro;span=macro_elapsed;self.leader.push(s,raw,mr,self._leader_state(env),env.done,span);stats.update(self.leader.update());self.leader_updates+=stats.get('sac_updates',0)
     if pending is not None:
         for p in pending:
             if p:
                 o,a,r,n=p;self.follower.push(o,a,r,o,True,n)
         stats.update(self.follower.update())
     boot=np.zeros(c['vehicles'])
     if not env.done and isinstance(self.follower,PPO):
         with torch.no_grad():boot=np.asarray([float(self.follower.model.v(observation(env,v))) for v in range(c['vehicles'])])
     return env,records,boot,dict(follower_reward=total_fr,leader_reward=total_bs,steps=steps,**stats)

class OriginalOnlineTrainer(Trainer):
 """Offer the same observable rolling-release opportunities to original baselines."""
 def _decide(self,env,deterministic,pending=None):
  placeable=env.placeable
  env.placeable=lambda:[t for t in placeable() if all(env.tasks[p].status=='done' or (env.tasks[p].status=='running' and (env.tasks[p].cycles-env.tasks[p].executed)/env.cpu[env.tasks[p].node].hz<=env.c['dt']) for p in t.preds)]
  try:return super()._decide(env,deterministic,pending)
  finally:env.placeable=placeable
