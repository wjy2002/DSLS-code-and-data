import copy
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from v5.networks import PolicyV5
from dsls.networks import Policy as PlainPolicy
class Policy(nn.Module):
 def __init__(self,c,base=None):
  super().__init__();self.base=copy.deepcopy(base.base) if base is not None else PolicyV5(PlainPolicy(c['gnn']),separate=True,extended=True,prior=12.)
  self.base.temperature=.5;self.bonus=nn.Parameter(base.bonus.detach().clone() if base is not None else torch.tensor(.5));self.risk_weight=nn.Parameter(torch.tensor(.5));self.variant=c['v7_variant']
 @property
 def encoder(self):return self.base.encoder
 @property
 def score(self):return self.base.score
 @property
 def value(self):return self.base.value
 def v(self,o):return self.base.v(o)
 def distribution(self,o):
  base=self.base.distribution(o);p=torch.as_tensor(o['placement']);cand=torch.as_tensor(o['candidates']);f=torch.as_tensor(o['plan']);old=torch.as_tensor(o['extra']);g=float(o['x'][o['index'],0]);energy=.1*g*cand[:,0].square()+.4*p[:,7];safe=(cand[:,7]>.5)&(p[:,10]==0)&(f[:,2]>.15)&(old[:,1]>.15)&(p[:,13]<=p[1,13]+.15)&(p[:,15]<=p[1,15]+.01);z=base.logits+self.bonus.clamp(0,2)*((energy[1]-energy)/.1).clamp(0,3)*safe
  if self.variant=='I_jointenergy':
   # Marginal system work+wire energy under joint scheduling, while preserving
   # application latency, original execution-cost and TaV-energy predictions.
   safe=(cand[:,7]>.5)&(f[:,2]>.2)&(f[:,1]<=f[1,1]+.1)&(f[:,9]<=f[1,9]+.01)&(f[:,0]<=f[1,0]+.25)&(p[:,10]==0)
   z=base.logits+self.bonus.clamp(0,2)*((f[1,4]-f[:,4])/.5).clamp(0,3)*safe
  if self.variant=='B_critical':risk=torch.sigmoid(-torch.as_tensor(o['dag_slack'])/.2)
  elif self.variant not in ('A_exactV6',):
   # Joint successor completion risk, with deadline lower bound as a second signal.
   risk=torch.maximum(torch.sigmoid(-f[:,2]/.2),torch.sigmoid(-torch.as_tensor(o['dag_slack'])/.2))
  else:risk=torch.zeros_like(z)
  if self.variant=='H_tailcost':
   # Replace the forecast's deadline-risk prior with the joint tail-risk estimate.
   z=z+12./self.base.temperature*5.*(old[:,10]-f[:,3])
  elif self.variant not in ('A_exactV6',):z=z-2*self.risk_weight.clamp(0,1)*risk
  return Categorical(logits=z.masked_fill(~torch.as_tensor(o['mask']),-torch.inf))
