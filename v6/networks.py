import copy
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical,Normal
from dsls.networks import SparseEncoder,D
class Policy(nn.Module):
 def __init__(self,base,c):
  super().__init__();self.encoder=copy.deepcopy(base.encoder) if c.get('warm_encoder',True) else SparseEncoder();self.value_encoder=copy.deepcopy(base.value_encoder);self.value=copy.deepcopy(base.value);self.temperature=c['planner_temperature'];self.prior=c.get('planner_prior',True)
  self.residual=nn.Sequential(nn.Linear(D+26,64),nn.SiLU(),nn.Linear(64,1));nn.init.zeros_(self.residual[-1].weight);nn.init.zeros_(self.residual[-1].bias)
 @property
 def score(self):return self.residual
 def embed(self,o,encoder):
  return encoder(torch.as_tensor(o['x']),torch.as_tensor(o['edges']),torch.as_tensor(o['edge_data']))
 def distribution(self,o):
  h=self.embed(o,self.encoder)[o['index']];p=torch.as_tensor(o['plan']);c=torch.as_tensor(o['candidates']);scale=p.new_tensor([50,5,5,1,50,5,30,20,2,5,20,10,5,5,5,10,10,4]);f=torch.cat([p/scale,c],-1)
  z=.5*torch.tanh(self.residual(torch.cat([h.expand(len(p),-1),f],-1))).squeeze(-1)
  if self.prior:z=z-torch.as_tensor(o['regret'])/self.temperature
  return Categorical(logits=z.masked_fill(~torch.as_tensor(o['mask']),-torch.inf))
 def v(self,o):
  h=self.embed(o,self.value_encoder).mean(0);r=torch.as_tensor(np.r_[o['resource']/np.array([10,10,10,100,1,10,1,1],dtype=np.float32),o['global_summary']]);return self.value(torch.cat([h,r])).squeeze()

class LeaderActor(nn.Module):
 def __init__(self,base,state_dim):
  super().__init__();self.price_logstd_offset=0.;self.base=copy.deepcopy(base);self.context=nn.Sequential(nn.Linear(state_dim,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,10));nn.init.zeros_(self.context[-1].weight);nn.init.zeros_(self.context[-1].bias)
 def parameters_of_distribution(self,s):
  h=self.base.net(s[...,:8]);mu=self.base.mu(h);ls=self.base.logstd(h);delta=self.context(s);dm,dl=delta.chunk(2,-1)
  offset=ls.new_tensor([getattr(self,'price_logstd_offset',0.),0,0,0,0]);return mu+dm,(ls+dl+offset).clamp(-5,1.)
 def forward(self,s,deterministic=False):
  mu,ls=self.parameters_of_distribution(s);d=Normal(mu,ls.exp());z=mu if deterministic else d.rsample();a=z.tanh();lp=d.log_prob(z)-torch.log(1-a.square()+1e-6);return a,lp
class LeaderQ(nn.Module):
 def __init__(self,base,state_dim):
  super().__init__();self.base=copy.deepcopy(base);self.context=nn.Sequential(nn.Linear(state_dim+5,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,1));nn.init.zeros_(self.context[-1].weight);nn.init.zeros_(self.context[-1].bias)
 def forward(self,s,a):
  raw=s[...,:8]*s.new_tensor([10,10,10,100,1,10,1,1]);return self.base(raw,a)+self.context(torch.cat([s,a],-1))
