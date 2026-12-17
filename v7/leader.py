import copy,random,math
import numpy as np
import torch
from v6.networks import LeaderActor,LeaderQ
from v6.leader import DIM,state
class Leader:
 def __init__(self,c,base,state_dim=DIM):
  self.c=c;self.actor=LeaderActor(base.actor,state_dim);self.actor.price_logstd_offset=c.get('price_logstd_offset',0.);self.q1=LeaderQ(base.q1,state_dim);self.q2=LeaderQ(base.q2,state_dim);self.t1=copy.deepcopy(self.q1);self.t2=copy.deepcopy(self.q2)
  for p in list(self.t1.parameters())+list(self.t2.parameters()):p.requires_grad_(False)
  self.ao=torch.optim.Adam(self.actor.parameters(),lr=c['leader_lr']);self.qo=torch.optim.Adam(list(self.q1.parameters())+list(self.q2.parameters()),lr=c['critic_lr']);self.log_alpha=torch.tensor([math.log(.02),math.log(.02)],requires_grad=True);self.alphao=torch.optim.Adam([self.log_alpha],lr=.0001);self.replay=[];self.version=0;self.n=0
 def action(self,s,deterministic=False):
  with torch.no_grad():a,_=self.actor(torch.tensor(s)[None],deterministic)
  raw=a[0].numpy();out=raw.copy();out[0]=(raw[0]+1)/2*(self.c['price_max']-self.c['price_min'])+self.c['price_min'];out[1:]=(raw[1:]+1)*np.pi;return raw,out
 def push(self,s,a,r,ns,done,steps):
  self.replay.append((s,a,r,ns,done,steps,self.version));self.replay=self.replay[-4000:]
 def clear_version(self,version):
  self.version=version
  if self.c.get('replay_mode','recent')=='fresh':self.replay=[]
  else:self.replay=self.replay[-256:] # Short recent reservoir, version-conditioned enriched state and age weights.
 def entropy_term(self,lp):
  if self.c.get('learn_temperature',True):alpha=self.log_alpha.detach().exp()
  else:alpha=lp.new_tensor([.02,.02])
  return alpha[0]*lp[:,:1]+alpha[1]*lp[:,1:].sum(-1,keepdim=True)
 def update(self):
  if len(self.replay)<self.c['replay_warmup']:return dict(sac_updates=0)
  # Half current-version samples, half from the recent reservoir, with equal allocation.
  cur=[r for r in self.replay if r[-1]==self.version];old=[r for r in self.replay if r[-1]!=self.version];size=32
  batch=random.choices(cur or self.replay,k=size//2)+random.choices(old or cur or self.replay,k=size//2);cols=list(zip(*batch));s,a,r,ns,done,span=[torch.tensor(np.array(x),dtype=torch.float32) for x in cols[:6]];w=torch.tensor([.7**(self.version-v) for v in cols[6]])[:,None];w=w/w.mean()
  with torch.no_grad():na,lp=self.actor(ns);y=r[:,None]+self.c['gamma']**span[:,None]*(1-done[:,None])*(torch.minimum(self.t1(ns,na),self.t2(ns,na))-self.entropy_term(lp))
  loss=(w*(torch.nn.functional.smooth_l1_loss(self.q1(s,a),y,reduction='none')+torch.nn.functional.smooth_l1_loss(self.q2(s,a),y,reduction='none'))).mean();self.qo.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(list(self.q1.parameters())+list(self.q2.parameters()),5.);self.qo.step()
  with torch.no_grad():old_mu,old_ls=self.actor.parameters_of_distribution(s)
  old_parameters=[p.detach().clone() for p in self.actor.parameters()]
  aa,lp=self.actor(s)
  for p in list(self.q1.parameters())+list(self.q2.parameters()):p.requires_grad_(False)
  al=(self.entropy_term(lp)-torch.minimum(self.q1(s,aa),self.q2(s,aa))).mean();self.ao.zero_grad();al.backward();torch.nn.utils.clip_grad_norm_(self.actor.parameters(),1.);self.ao.step()
  with torch.no_grad():
   proposed=[p.detach().clone() for p in self.actor.parameters()];kl=0.;fraction=1.
   while True:
    mu,ls=self.actor.parameters_of_distribution(s);kl=float((ls-old_ls+((old_ls*2).exp()+(old_mu-mu).square())/(2*(ls*2).exp())-.5).sum(-1).mean())
    if kl<=self.c.get('leader_kl',float('inf')):break
    fraction*=.5
    for p,old,new in zip(self.actor.parameters(),old_parameters,proposed):p.copy_(old+fraction*(new-old))
  for p in list(self.q1.parameters())+list(self.q2.parameters()):p.requires_grad_(True)
  if self.c.get('learn_temperature',True):
   grouped=torch.cat([lp[:,:1],lp[:,1:].sum(-1,keepdim=True)],-1);target=lp.new_tensor([-.5,-2.]);alpha_loss=-(self.log_alpha*(grouped.detach()+target)).mean();self.alphao.zero_grad();alpha_loss.backward();self.alphao.step()
   with torch.no_grad():self.log_alpha.clamp_(math.log(.001),math.log(.2))
  with torch.no_grad():
   for q,t in [(self.q1,self.t1),(self.q2,self.t2)]:
    for p,z in zip(q.parameters(),t.parameters()):z.lerp_(p,self.c['tau'])
  self.n+=1
  return dict(sac_updates=1,sac_critic_loss=float(loss.detach()),sac_actor_loss=float(al.detach()),alpha_price=float(self.log_alpha[0].detach().exp()),alpha_phase=float(self.log_alpha[1].detach().exp()),target_mean=float(y.mean()),q_mean=float(self.q1(s,a).mean().detach()),replay_size=len(self.replay),current_share=sum(r[-1]==self.version for r in batch)/size,leader_policy_kl=kl,leader_step_fraction=fraction,leader_actor_grad=float(sum(p.grad.norm() for p in self.actor.parameters() if p.grad is not None)))
