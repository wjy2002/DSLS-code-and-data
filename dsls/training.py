import copy,random,time
import numpy as np
import torch
from .env import Environment
from .learning import PPO,SAC
from .baselines import Baseline
from .networks import observation
from .metrics import metrics

class Trainer:
    def __init__(self,cfg,algorithm='dsls',device='cpu',fixed=None):
        self.c=cfg;self.algorithm=algorithm;random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed'])
        self.follower=PPO(cfg,device) if algorithm in ('dsls','ppo_fixedbs') else Baseline(cfg,algorithm,device) if algorithm!='random_sac' else None
        self.leader=SAC(cfg,device) if algorithm!='ppo_fixedbs' else None;self.fixed=fixed
        if algorithm=='ppo_fixedbs' and fixed is None:raise ValueError('FixedBS requires independent validation selection, use tune-fixed')
        self.history=[];self.ppo_updates=0;self.leader_updates=0;self.version=0;self.timings={};self.interactions=0
    def _leader_action(self,env,deterministic):
        if getattr(self,'price_curriculum',False):
            # Seeded rollout RNG; current legal control only, no future information.
            levels=self.c.get('curriculum_prices',[0.,.1,.15,.3,.5,.75,1.])
            p=float(random.choice(levels))
            phases=np.random.uniform(0,2*np.pi,self.c['irs_groups']) if getattr(self,'curriculum_irs',False) else np.zeros(self.c['irs_groups'])
            return None,np.r_[p,phases].astype(np.float32)
        if getattr(self,'fixed_leader_action',None) is not None:return None,np.asarray(self.fixed_leader_action,dtype=np.float32)
        if self.leader:return self.leader.action(env.leader_state(),deterministic)
        return None,np.asarray(self.fixed,dtype=np.float32)
    def _decide(self,env,deterministic,pending=None):
        factors=[[] for _ in range(self.c['vehicles'])]
        while env.placeable():
            choices=env.placeable();priority=int(round(env.time/env.c['dt']))%env.c['vehicles']
            t=min(choices,key=lambda t:((t.owner-priority)%env.c['vehicles'],t.id));v=t.owner
            start=time.perf_counter();o=observation(env,v,t);self.timings['candidate_and_graph']=self.timings.get('candidate_and_graph',0)+time.perf_counter()-start
            start=time.perf_counter()
            agent=self.follower
            if getattr(self,'deviation',None) and v==self.deviation[0]:agent=self.deviation[1]
            if agent is None:a=int(random.choice(np.flatnonzero(o['mask'])));lp=0.
            elif isinstance(agent,PPO):a,lp=agent.sample(o,deterministic)
            else:a=agent.sample(o,deterministic);lp=0.
            self.timings['follower_inference']=self.timings.get('follower_inference',0)+time.perf_counter()-start
            start=time.perf_counter();executed,reason=env.place(t.id,o['nodes'][a]);self.timings['projection']=self.timings.get('projection',0)+time.perf_counter()-start
            value=float(agent.model.v(o).detach()) if isinstance(agent,PPO) else 0.
            f=dict(value=value,time=env.time,obs=o,raw=a,old_log_prob=lp,executed=o['nodes'].index(executed),reason=reason)
            if isinstance(agent,PPO):
                f['old_probs']=agent.last_probs.copy()
            factors[v].append(f)
            if pending is not None:
                if pending[v] is not None:
                    old,oa,reward,steps=pending[v];self.follower.push(old,oa,reward,o,False,steps)
                pending[v]=(o,a,0.,0)
        return factors
    def rollout(self,seed,mode='evaluate',limit=None):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        c=copy.deepcopy(self.c);c['seed']=seed;env=Environment(c);records=[];macro=None;mr=0.;steps=0;macro_elapsed=0.;total_bs=0.;total_fr=0.;stats={}
        pending=[None]*c['vehicles'] if isinstance(self.follower,Baseline) and mode=='follower' else None
        while (env.time < env.horizon-1e-9 if mode!='evaluate' or c.get('budget_horizon') else not env.done):
            if steps%c['macro_steps']==0:
                if macro is not None and mode=='leader':
                    s,raw=macro;self.leader.push(s,raw,mr,env.leader_state(),False,macro_elapsed);stats.update(self.leader.update());self.leader_updates+=stats.get('sac_updates',0)
                state=env.leader_state();start=time.perf_counter();raw,action=self._leader_action(env,mode=='evaluate')
                self.timings['sac_inference']=self.timings.get('sac_inference',0)+time.perf_counter()-start
                env.set_leader(action);macro=(state,raw);mr=0.;macro_elapsed=0.
            states=[observation(env,v) for v in range(c['vehicles'])]
            if isinstance(self.follower,PPO):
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
            s,raw=macro;span=macro_elapsed;self.leader.push(s,raw,mr,env.leader_state(),env.done,span);stats.update(self.leader.update());self.leader_updates+=stats.get('sac_updates',0)
        if pending is not None:
            for p in pending:
                if p:
                    o,a,r,n=p;self.follower.push(o,a,r,o,True,n)
            stats.update(self.follower.update())
        boot=np.zeros(c['vehicles'])
        if not env.done and isinstance(self.follower,PPO):
            with torch.no_grad():boot=np.asarray([float(self.follower.model.v(observation(env,v))) for v in range(c['vehicles'])])
        return env,records,boot,dict(follower_reward=total_fr,leader_reward=total_bs,steps=steps,**stats)
    def train(self,blocks):
        for b in range(blocks):
            before=self.parameters();leader_before=self.leader.actor.state_dict() if self.leader else None
            leader_vector=torch.cat([p.detach().cpu().flatten() for p in self.leader.actor.parameters()]).clone() if self.leader else None
            inner=[]
            # Leader weights frozen throughout all fresh inner rollouts/updates.
            for k in range(self.c['inner_updates']):
                env,records,boot,s=self.rollout(self.c['seed']+1000+b*100+k,'follower',None)
                if isinstance(self.follower,PPO):s.update(self.follower.update(records,boot));self.ppo_updates+=1
                inner.append(s)
            if self.follower is not None and not torch.equal(self.parameters(),before):self.version+=1
            if self.leader:
                if self.leader.version!=self.version:self.leader.clear_version(self.version)
                # Follower weights frozen; only leader replay/update in this stage.
                leader_runs=[]
                for j in range(self.c.get('leader_rollouts_per_block',1)):
                    env,_,_,s=self.rollout(self.c['seed']+2000+b*100+j,'leader');leader_runs.append(s)
            else:env,_,_,s=self.rollout(self.c['seed']+2000+b,'fixed_budget')
            after=self.parameters();row=dict(block=b,inner_updates=len(inner),macro_steps=self.c['macro_steps'],follower_version=self.version,
                       budget='K_in full fixed physical horizons for every algorithm; no early training stop',ppo_updates=self.ppo_updates,leader_updates=self.leader_updates,lr=self.c['lr'],inner=inner,
                       parameter_change=float(torch.norm(after-before)),follower_parameter_change=float(torch.norm(after-before)) if self.follower else 0.,
                       leader_parameter_change=float(torch.norm(torch.cat([p.detach().cpu().flatten() for p in self.leader.actor.parameters()])-leader_vector)) if self.leader else 0.,**s)
            row['environment_interactions']=self.interactions;row['metrics']=metrics(env)
            if self.leader:
                row['leader_learning_skipped']=not any(z.get('sac_updates',0) for z in leader_runs)
                if self.c.get('require_leader_updates',False) and row['leader_learning_skipped']:raise RuntimeError('Frozen-follower block too short for Replay warmup; increase leader rollouts or explicitly lower warmup')
            if isinstance(self.follower,Baseline):row['follower_updates']=self.follower.n
            self.history.append(row)
        return self.history
    def parameters(self):
        model=self.follower.model if isinstance(self.follower,PPO) else self.follower.actor if self.follower else self.leader.actor
        return torch.cat([p.detach().cpu().flatten() for p in model.parameters()]).clone()
    def evaluate(self,seeds):
        return [dict(seed=s,**metrics(self.rollout(s)[0])) for s in seeds]
    def save(self,path,manifest):
        # Full object checkpoint includes optimizers, targets, encoder, RNG and replay.
        torch.save(dict(trainer=self,manifest=manifest,rng_python=random.getstate(),rng_numpy=np.random.get_state(),rng_torch=torch.get_rng_state()),path)
