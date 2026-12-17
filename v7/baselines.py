import copy,random
import numpy as np
import torch
from torch import nn
from dsls.networks import SparseEncoder,D

class CandidateNetwork(nn.Module):
    """Shared node policy. TD3 uses continuous simplex weights over dynamic candidates.
    Execution uses argmax; actor gradients optimize a continuous critic relaxation,
    not an asserted exact gradient through discrete argmax.
    """
    def __init__(self,dueling=False):
        super().__init__();self.encoder=SparseEncoder();self.dueling=dueling
        self.score=nn.Sequential(nn.Linear(D+36,64),nn.ReLU(),nn.Linear(64,1));self.value=nn.Linear(D,1)
    def state(self,o):
        dev=next(self.parameters()).device
        h=self.encoder(torch.as_tensor(o['x'],device=dev),torch.as_tensor(o['edges'],device=dev),torch.as_tensor(o.get('edge_data',np.ones(o['edges'].shape[1])),device=dev))
        return h[o['index']],torch.as_tensor(np.concatenate([o['candidates'],o['placement'],o['extra']],axis=1),device=dev),torch.as_tensor(o['mask'],device=dev)
    def forward(self,o):
        h,c,m=self.state(o);a=self.score(torch.cat([h.expand(len(c),-1),c],-1)).squeeze(-1)
        if self.dueling:a=self.value(h).squeeze()+a-a[m].mean()
        return a.masked_fill(~m,-torch.inf)
class ContinuousCritic(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(D+44,64),nn.ReLU(),nn.Linear(64,1))
    def forward(self,h,c,weights,resource):return self.net(torch.cat([h,torch.as_tensor(resource,device=h.device),(c*weights[:,None]).sum(0)])).squeeze()
class Baseline:
    def __init__(self,cfg,kind,device='cpu'):
        self.c=cfg;self.kind=kind;self.n=0;self.buffer=[]
        self.actor=CandidateNetwork(kind=='dueling_ddqn').to(device);self.target=copy.deepcopy(self.actor)
        self.opt=torch.optim.Adam(self.actor.parameters(),lr=cfg.get('baseline_actor_lr',cfg['lr']))
        if kind in ('ma_td3','shared_td3_relaxation'):
            self.q1=ContinuousCritic().to(device);self.q2=ContinuousCritic().to(device)
            self.t1=copy.deepcopy(self.q1);self.t2=copy.deepcopy(self.q2)
            self.qopt=torch.optim.Adam(list(self.q1.parameters())+list(self.q2.parameters()),lr=cfg.get('baseline_critic_lr',cfg['lr']))
    @torch.no_grad()
    def sample(self,o,deterministic=False):
        logits=self.actor(o)
        if self.kind=='dueling_ddqn':
            if not deterministic and random.random()<max(.05,.5*.995**self.n):return int(random.choice(np.flatnonzero(o['mask'])))
            return int(logits.argmax())
        if not deterministic:logits=logits+torch.randn_like(logits)*.1
        return int(logits.argmax())
    def push(self,o,a,r,no,done,steps):self.buffer.append((o,a,r,no,done,steps));self.buffer=self.buffer[-20000:]
    def update(self):
        if len(self.buffer)<self.c['batch_size']:return {}
        losses=[]
        batch=random.sample(self.buffer,self.c['batch_size'])
        if self.kind=='dueling_ddqn':
            for o,a,r,no,done,steps in batch:
                q=self.actor(o)[a]
                with torch.no_grad():target=q.new_tensor(r)+(0 if done else self.c['gamma']**steps*self.target(no)[self.actor(no).argmax()])
                losses.append((q-target).square())
            loss=torch.stack(losses).mean();self.opt.zero_grad();loss.backward();self.opt.step()
            if self.n%20==0:self.target.load_state_dict(self.actor.state_dict())
        else:
            for o,a,r,no,done,steps in batch:
                h,c,m=self.actor.state(o);h=h.detach();w=torch.zeros(len(c),device=h.device);w[a]=1
                with torch.no_grad():
                    if done:y=h.new_tensor(r)
                    else:
                        nh,nc,nm=self.target.state(no);scores=self.target(no);noise=(torch.randn_like(scores)*.2).clamp(-.5,.5)
                        nw=(scores+noise).softmax(0);y=h.new_tensor(r)+self.c['gamma']**steps*torch.minimum(self.t1(nh,nc,nw,no['resource']),self.t2(nh,nc,nw,no['resource']))
                losses.append((self.q1(h,c,w,o['resource'])-y).square()+(self.q2(h,c,w,o['resource'])-y).square())
            loss=torch.stack(losses).mean();self.qopt.zero_grad();loss.backward();self.qopt.step()
            if self.n%2==0:
                for p in list(self.q1.parameters())+list(self.q2.parameters()):p.requires_grad_(False)
                al=[]
                for o,*_ in batch:
                    h,c,m=self.actor.state(o);w=self.actor(o).softmax(0);al.append(-self.q1(h,c,w,o['resource']))
                self.opt.zero_grad();torch.stack(al).mean().backward();self.opt.step()
                for p in list(self.q1.parameters())+list(self.q2.parameters()):p.requires_grad_(True)
                with torch.no_grad():
                    for src,tgt in [(self.actor,self.target),(self.q1,self.t1),(self.q2,self.t2)]:
                        for p,q in zip(src.parameters(),tgt.parameters()):q.lerp_(p,self.c['tau'])
        self.n+=1;return dict(baseline_loss=float(loss.detach()))
