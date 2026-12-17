import copy
import random
import numpy as np
import torch
from torch import nn
from .networks import Policy,GaussianActor,Q

def gae(rewards,values,dones,bootstrap,gamma,lam):
    # All arrays [time,vehicle]; reverse time only, no cross-vehicle concatenation.
    rewards=np.asarray(rewards);values=np.asarray(values);dones=np.asarray(dones)
    adv=np.zeros_like(rewards,dtype=np.float32);last=np.zeros(rewards.shape[1]);nxt=np.asarray(bootstrap)
    for t in reversed(range(len(rewards))):
        delta=rewards[t]+gamma*(1-dones[t])*nxt-values[t]
        last=delta+gamma*lam*(1-dones[t])*last;adv[t]=last;nxt=values[t]
    return adv,adv+values

def categorical_kl(old,new):
    # Masks can contain exact zeros. Only old positive support contributes.
    keep=old>0
    return (old[keep]*(old[keep].log()-new[keep].clamp_min(1e-12).log())).sum()

class PPO:
    def __init__(self,cfg,device='cpu'):
        self.c=cfg;self.model=Policy(cfg['gnn']).to(device);self.opt=torch.optim.Adam(self.model.parameters(),lr=cfg['lr']);self.version=0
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
                self.opt.zero_grad();loss.backward()
                gnngrad=max(gnngrad,sum(float(p.grad.norm()) for p in self.model.encoder.parameters() if p.grad is not None))
                actor_grad=sum(float(p.grad.norm()) for p in self.model.score.parameters() if p.grad is not None);critic_grad=sum(float(p.grad.norm()) for p in self.model.value.parameters() if p.grad is not None)
                grad=float(torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.));maxgrad=max(maxgrad,grad);self.opt.step()
                attempted+=1
                all_ratios.extend(ratios)
                stats.append(dict(actor_grad=actor_grad,critic_grad=critic_grad,loss=float(loss.detach()),value_loss=float(torch.stack(critic).mean().detach()),actor_loss=float(torch.stack(actor).mean().detach()) if actor else 0.,policy_entropy=float(torch.stack(entropy).mean().detach()) if entropy else 0.,ratio_min=min(ratios or [1.]),ratio_max=max(ratios or [1.]),clip_fraction=float(np.mean(np.abs(np.array(ratios)-1)>self.c['clip'])) if ratios else 0.,approx_kl=float(np.mean(kls)) if kls else 0.,max_action_probability=float(np.mean(probs)) if probs else 0.))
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

class SAC:
    def __init__(self,cfg,device='cpu'):
        self.c=cfg;self.device=device;ad=1+cfg['irs_groups'];self.actor=GaussianActor(8,ad).to(device)
        self.q1=Q(8,ad).to(device);self.q2=Q(8,ad).to(device);self.t1=copy.deepcopy(self.q1);self.t2=copy.deepcopy(self.q2)
        for p in list(self.t1.parameters())+list(self.t2.parameters()):p.requires_grad_(False)
        self.ao=torch.optim.Adam(self.actor.parameters(),lr=cfg.get('sac_actor_lr',cfg['lr']));self.qo=torch.optim.Adam(list(self.q1.parameters())+list(self.q2.parameters()),lr=cfg.get('sac_critic_lr',cfg['lr']))
        self.replay=[];self.version=0
    def action(self,s,deterministic=False):
        with torch.no_grad():a,_=self.actor(torch.as_tensor(s,device=self.device).unsqueeze(0),deterministic)
        raw=a[0].cpu().numpy();out=raw.copy();out[0]=self.c['price_min']+(raw[0]+1)/2*(self.c['price_max']-self.c['price_min']);out[1:]=(raw[1:]+1)*np.pi
        return raw,out
    def clear_version(self,version):self.replay.clear();self.version=version
    def push(self,s,a,r,ns,done,steps):
        self.replay.append((s,a,r,ns,done,steps,self.version));self.replay=self.replay[-20000:]
    def target(self,r,ns,done,discount):
        with torch.no_grad():
            na,lp=self.actor(ns);q=torch.minimum(self.t1(ns,na),self.t2(ns,na))-self.c['alpha']*lp
            return r+discount*(1-done)*q
    def update(self):
        if len(self.replay)<max(self.c['batch_size'],self.c.get('replay_warmup',0)):return dict(sac_updates=0)
        batch=random.sample(self.replay,self.c['batch_size']);cols=list(zip(*batch))
        s,a,r,ns,done,steps=[torch.as_tensor(np.array(x),device=self.device,dtype=torch.float32) for x in cols[:6]]
        r=r[:,None]*self.c.get('leader_reward_scale',1.);done=done[:,None];discount=self.c['gamma']**steps[:,None]
        y=self.target(r,ns,done,discount);loss=(self.q1(s,a)-y).square().mean()+(self.q2(s,a)-y).square().mean()
        self.qo.zero_grad();loss.backward();self.qo.step()
        for p in list(self.q1.parameters())+list(self.q2.parameters()):p.requires_grad_(False)
        aa,lp=self.actor(s);al=(self.c['alpha']*lp-torch.minimum(self.q1(s,aa),self.q2(s,aa))).mean()
        self.ao.zero_grad();al.backward();self.ao.step()
        for p in list(self.q1.parameters())+list(self.q2.parameters()):p.requires_grad_(True)
        with torch.no_grad():
            for src,tgt in [(self.q1,self.t1),(self.q2,self.t2)]:
                for p,q in zip(src.parameters(),tgt.parameters()):q.lerp_(p,self.c['tau'])
        return dict(sac_updates=1,sac_critic_loss=float(loss.detach()),sac_actor_loss=float(al.detach()),q1_mean=float(self.q1(s,a).mean().detach()),q2_mean=float(self.q2(s,a).mean().detach()),bellman_min=float(y.min()),bellman_max=float(y.max()),replay_size=len(self.replay),replay_versions=sorted(set(x[-1] for x in self.replay)))
