"""Expose existing joint forecasts to the existing Actor MLP, without new layers."""
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from v5.networks import PolicyV5

class JointCandidatePolicy(PolicyV5):
 def distribution(self,o):
  h=self.encode(o)[o['index']];c=torch.as_tensor(np.concatenate([o['candidates'],o['placement']],axis=1),device=h.device);plan=torch.as_tensor(o['plan'],device=h.device)/self.plan_scale
  z=self.score(torch.cat([h.expand(len(c),-1),c,plan],-1)).squeeze(-1)
  if self.extended:z=z+self.extra_head(torch.as_tensor(o['extra'],device=h.device)).squeeze(-1)
  mask=torch.as_tensor(o['mask'],device=h.device)
  return Categorical(logits=(z/getattr(self,'temperature',1.)).masked_fill(~mask,-torch.inf))

def expose_joint_forecast(policy):
 base=policy.base;old=base.score[0];layer=nn.Linear(old.in_features+18,old.out_features,device=old.weight.device,dtype=old.weight.dtype)
 with torch.no_grad():
  layer.weight.zero_();layer.weight[:,:old.in_features].copy_(old.weight);layer.bias.copy_(old.bias)
 base.score[0]=layer;base.__class__=JointCandidatePolicy
 base.register_buffer('plan_scale',torch.tensor([50,5,5,1,50,5,30,20,2,5,20,10,5,5,5,10,10,4],device=old.weight.device,dtype=old.weight.dtype))
