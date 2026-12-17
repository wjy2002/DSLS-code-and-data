import copy,random,math
import numpy as np
import torch
from dsls.learning import PPO,SAC,categorical_kl
class AnchoredPPO(PPO):
    def __init__(self,cfg,model,anchors):
        self.c=cfg;self.model=model;self.opt=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=cfg['lr']);self.version=0;self.anchors=anchors
    @torch.no_grad()
    def sample(self,o,deterministic=False):
        dist=self.model.distribution(o);a=dist.probs.argmax() if deterministic else dist.sample()
        self.last_probs=dist.probs.cpu().numpy().copy()
        return int(a),float(dist.log_prob(a))
    def update(self,records,bootstrap):
        # Expand instantaneous autoregressive decisions, then the physical-time transition.
        samples=[];raw_rewards=[]
        for v in range(len(bootstrap)):
            sequence=[]
            for rec in records:
                fs=rec['factors'][v]
                if fs:
                    for j,f in enumerate(fs):
                        last=j==len(fs)-1
                        sequence.append(dict(obs=f['obs'],factor=f,value=f['value'],reward=float(rec['rewards'][v]) if last else 0.,
                                             discount=self.c['gamma'] if last else 1.,trace=self.c['gae_lambda'] if last else 1.,done=bool(rec['done'][v]) if last else False))
                else:
                    sequence.append(dict(obs=rec['states'][v],factor=None,value=float(rec['values'][v]),reward=float(rec['rewards'][v]),discount=self.c['gamma'],trace=self.c['gae_lambda'],done=bool(rec['done'][v])))
            nxt=float(bootstrap[v]);adv=0.
            for x in reversed(sequence):
                mask=1-float(x['done']);delta=x['reward']+x['discount']*mask*nxt-x['value']
                adv=delta+x['discount']*x['trace']*mask*adv
                x['adv']=adv;x['return']=adv+x['value'];nxt=x['value']
            samples.extend(sequence)
        if self.c.get('ppo_target_kl') and any(x['factor'] is not None and 'old_probs' not in x['factor'] for x in samples):
            raise ValueError('Exact KL guard requires behavior probabilities for every action')
        active=[x['adv'] for x in samples if x['factor'] is not None]
        mean=float(np.mean(active)) if active else 0.;std=float(np.std(active))+1e-8 if active else 1.
        scale=float(self.c.get('value_scale',10.));device=next(self.model.parameters()).device
        stats=[];all_ratios=[];batchsize=int(self.c.get('ppo_minibatch',64));epochs=self.c['ppo_epochs'];maxgrad=0.;gnngrad=0.
        rejected=0;accepted=0;exact_kl=0.;anchor_kl=0.;attempted=0
        for epoch in range(epochs):
            guarded=bool(self.c.get('ppo_target_kl') or self.c.get('anchor_kl_limit'))
            before=copy.deepcopy(self.model.state_dict()) if guarded else None
            optbefore=copy.deepcopy(self.opt.state_dict()) if guarded else None
            order=np.random.permutation(len(samples))
            for begin in range(0,len(order),batchsize):
                actor=[];critic=[];entropy=[];ratios=[];kls=[];probs=[]
                for ix in order[begin:begin+batchsize]:
                    x=samples[ix];pred=self.model.v(x['obs']);critic.append(((pred-x['return'])/scale).square())
                    f=x['factor']
                    if f is None:continue
                    d=self.model.distribution(f['obs']);a=torch.as_tensor(f['raw'],device=device);log=d.log_prob(a)
                    ratio=(log-f['old_log_prob']).exp();advantage=(x['adv']-mean)/std
                    actor.append(-torch.minimum(ratio*advantage,ratio.clamp(1-self.c['clip'],1+self.c['clip'])*advantage))
                    entropy.append(d.entropy());ratios.append(float(ratio.detach()));kls.append(float((f['old_log_prob']-log).detach()));probs.append(float(d.probs.max().detach()))
                loss=self.c.get('value_coef',.5)*torch.stack(critic).mean()
                if actor:loss=loss+torch.stack(actor).mean()-self.c['entropy']*torch.stack(entropy).mean()
                # BC reference is fixed for the entire experiment, never refreshed after PPO.
                anchor_loss=loss.new_tensor(0.)
                if self.anchors and self.c.get('anchor_beta',0):
                    subset=random.sample(self.anchors,min(16,len(self.anchors)))
                    anchor_loss=torch.stack([categorical_kl(torch.as_tensor(p,device=device),self.model.distribution(o).probs) for o,p in subset]).mean()
                    loss=loss+self.c['anchor_beta']*anchor_loss
                self.opt.zero_grad();loss.backward()
                gnngrad=max(gnngrad,sum(float(p.grad.norm()) for p in self.model.encoder.parameters() if p.grad is not None))
                actor_grad=sum(float(p.grad.norm()) for p in self.model.score.parameters() if p.grad is not None);critic_grad=sum(float(p.grad.norm()) for p in self.model.value.parameters() if p.grad is not None)
                grad=float(torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.));maxgrad=max(maxgrad,grad);self.opt.step()
                attempted+=1
                all_ratios.extend(ratios)
                stats.append(dict(bc_anchor_loss=float(anchor_loss.detach()),actor_grad=actor_grad,critic_grad=critic_grad,loss=float(loss.detach()),value_loss=float(torch.stack(critic).mean().detach()),actor_loss=float(torch.stack(actor).mean().detach()) if actor else 0.,policy_entropy=float(torch.stack(entropy).mean().detach()) if entropy else 0.,ratio_min=min(ratios or [1.]),ratio_max=max(ratios or [1.]),clip_fraction=float(np.mean(np.abs(np.array(ratios)-1)>self.c['clip'])) if ratios else 0.,approx_kl=float(np.mean(kls)) if kls else 0.,max_action_probability=float(np.mean(probs)) if probs else 0.))
            if guarded:
                with torch.no_grad():
                    checks=[categorical_kl(torch.as_tensor(x['factor']['old_probs'],device=device),self.model.distribution(x['obs']).probs) for x in samples if x['factor'] is not None and 'old_probs' in x['factor']]
                    exact_kl=float(torch.stack(checks).mean()) if checks else 0.
                    anchors=getattr(self,'anchors',[])
                    checks=[categorical_kl(torch.as_tensor(p,device=device),self.model.distribution(o).probs) for o,p in anchors]
                    anchor_kl=float(torch.stack(checks).mean()) if checks else 0.
                if (self.c.get('ppo_target_kl') and exact_kl>self.c['ppo_target_kl']) or (self.c.get('anchor_kl_limit') and anchor_kl>self.c['anchor_kl_limit']):
                    self.model.load_state_dict(before);self.opt.load_state_dict(optbefore);rejected+=1;break
            accepted+=1
        self.version+=1
        result={k:float(np.mean([x[k] for x in stats])) for k in stats[0]};result['ppo_loss']=result.pop('loss')
        returns=np.array([x['return'] for x in samples]);values=np.array([x['value'] for x in samples]);var=np.var(returns)
        result.update(exact_kl_proposed=exact_kl,anchor_kl_proposed=anchor_kl,rejected_epochs=rejected,accepted_epochs=accepted,optimizer_updates_attempted=attempted,optimizer_updates_retained=attempted-(len(order)+batchsize-1)//batchsize if rejected else attempted,ratio_p05=float(np.quantile(all_ratios,.05)) if all_ratios else 1.,ratio_p50=float(np.quantile(all_ratios,.5)) if all_ratios else 1.,ratio_p95=float(np.quantile(all_ratios,.95)) if all_ratios else 1.,gnn_grad=gnngrad,raw_grad=maxgrad,gae_min=min(x['adv'] for x in samples),gae_max=max(x['adv'] for x in samples),adv_mean=mean,adv_std=std,return_min=float(returns.min()),return_max=float(returns.max()),explained_variance=float(1-np.var(returns-values)/var) if var>1e-8 else 0.,actor_samples=len(active),optimizer_updates=len(stats))
        with torch.no_grad():
            checks=[categorical_kl(torch.as_tensor(x['factor']['old_probs'],device=device),self.model.distribution(x['obs']).probs) for x in samples if x['factor'] is not None and 'old_probs' in x['factor']]
            retained_kl=float(torch.stack(checks).mean()) if checks else 0.
            checks=[categorical_kl(torch.as_tensor(p,device=device),self.model.distribution(o).probs) for o,p in getattr(self,'anchors',[])]
            retained_anchor=float(torch.stack(checks).mean()) if checks else 0.
        result.update(exact_kl_retained=retained_kl,anchor_kl_retained=retained_anchor,kl_guard_enabled=int(guarded))
        if not all(np.isfinite(x) for x in result.values()):raise FloatingPointError('Nonfinite PPO diagnostic')
        self.last_trajectory=[dict(reward=x['reward'],value=x['value'],adv=x['adv'],ret=x['return'],done=x['done'],has_action=x['factor'] is not None,discount=x['discount']) for x in samples]
        return result


class CompatibleSAC(SAC):
    """Macro-transition reuse corrected by Follower action-sequence importance ratios.
    Ratios concern sampled Follower actions only. Incompatible entries are rejected;
    this is a finite-sample correction, not a Markov/convergence guarantee.
    """
    def __init__(self,cfg,base,policy):
        super().__init__(cfg)
        for name in ['actor','q1','q2','t1','t2']:getattr(self,name).load_state_dict(getattr(base,name).state_dict())
        self.policy=policy;self.context=[];self.collect=False;self.weights=[];self.reuse_stats={};self.version=0
    def push(self,s,a,r,ns,done,steps):
        trajectory=self.context;self.context=[]
        self.replay.append((s,a,r,ns,done,steps,self.version,trajectory));self.weights.append(1.)
        self.replay=self.replay[-1024:];self.weights=self.weights[-1024:]
    def clear_version(self,version):
        self.version=version;kept=[];weights=[];discarded=0;ratios=[]
        if not self.c.get('reuse_replay',True):
            self.reuse_stats=dict(reused=0,incompatible=len(self.replay),ess=0.);self.replay=[];self.weights=[];return
        for row in self.replay[-self.c.get('replay_refresh',128):]:
            traj=row[7]
            if not traj:logw=0.;kl=0.
            else:
                with torch.no_grad():
                    dd=[self.policy.distribution(f['obs']) for f in traj]
                    logw=sum(float(d.log_prob(torch.tensor(f['raw'])))-f['old_log_prob'] for d,f in zip(dd,traj))
                    kl=float(np.mean([float(categorical_kl(torch.as_tensor(f['old_probs']),d.probs)) for d,f in zip(dd,traj)]))
            if kl<=self.c['replay_kl'] and abs(logw)<=math.log(self.c['replay_ratio_max']):kept.append(row);weights.append(math.exp(logw));ratios.append(math.exp(logw))
            else:discarded+=1
        self.replay=kept;self.weights=weights
        self.reuse_stats=dict(reused=len(kept),incompatible=discarded,ratio_min=min(ratios or [1.]),ratio_max=max(ratios or [1.]),ess=sum(weights)**2/max(1e-12,sum(w*w for w in weights)))
    def update(self):
        if len(self.replay)<max(self.c['batch_size'],self.c.get('replay_warmup',0)):return dict(sac_updates=0,**self.reuse_stats)
        ids=random.sample(range(len(self.replay)),self.c['batch_size']);batch=[self.replay[i] for i in ids];cols=list(zip(*batch))
        s,a,r,ns,done,steps=[torch.as_tensor(np.array(x),dtype=torch.float32) for x in cols[:6]]
        w=torch.tensor([self.weights[i] for i in ids])[:,None];w=w/w.mean();r=r[:,None];done=done[:,None]
        y=self.target(r,ns,done,self.c['gamma']**steps[:,None]);loss=(w*((self.q1(s,a)-y).square()+(self.q2(s,a)-y).square())).mean()
        self.qo.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(list(self.q1.parameters())+list(self.q2.parameters()),10.);self.qo.step()
        for p in list(self.q1.parameters())+list(self.q2.parameters()):p.requires_grad_(False)
        aa,lp=self.actor(s);al=(w*(self.c['alpha']*lp-torch.minimum(self.q1(s,aa),self.q2(s,aa)))).mean()
        self.ao.zero_grad();al.backward();torch.nn.utils.clip_grad_norm_(self.actor.parameters(),10.);self.ao.step()
        for p in list(self.q1.parameters())+list(self.q2.parameters()):p.requires_grad_(True)
        with torch.no_grad():
            for src,tgt in [(self.q1,self.t1),(self.q2,self.t2)]:
                for p,q in zip(src.parameters(),tgt.parameters()):q.lerp_(p,self.c['tau'])
        result=dict(sac_updates=1,sac_critic_loss=float(loss.detach()),sac_actor_loss=float(al.detach()),q1_mean=float(self.q1(s,a).mean().detach()),bellman_min=float(y.min()),bellman_max=float(y.max()),replay_size=len(self.replay),replay_versions=sorted(set(x[6] for x in self.replay)),**self.reuse_stats)
        if not all(np.isfinite(v) for k,v in result.items() if isinstance(v,(int,float))):raise FloatingPointError('Nonfinite compatible SAC')
        return result
