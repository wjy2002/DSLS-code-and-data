import copy
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from dsls.networks import Policy,D
from .features import N_EXTRA
class PolicyV5(Policy):
 def __init__(self,base,separate=True,extended=True,prior=4.,freeze=False):
  super().__init__(base.encoder.enabled);self.load_state_dict(base.state_dict());self.separate=separate;self.extended=extended
  self.extra_head=nn.Linear(N_EXTRA,1,bias=False);nn.init.zeros_(self.extra_head.weight)
  if extended:self.extra_head.weight.data[0,9]=-prior
  if separate:self.value_encoder=copy.deepcopy(self.encoder)
  if freeze:
   for p in self.encoder.parameters():p.requires_grad_(False)
 def distribution(self,o):
  h=self.encode(o)[o['index']];c=torch.as_tensor(np.concatenate([o['candidates'],o['placement']],axis=1),device=h.device)
  z=self.score(torch.cat([h.expand(len(c),-1),c],-1)).squeeze(-1)
  if self.extended:z=z+self.extra_head(torch.as_tensor(o['extra'],device=h.device)).squeeze(-1)
  mask=torch.as_tensor(o['mask'],device=h.device);return Categorical(logits=(z/getattr(self,'temperature',1.)).masked_fill(~mask,-torch.inf))
 def v(self,o):
  if not self.separate:return super().v(o)
  dev=next(self.parameters()).device;h=self.value_encoder(torch.as_tensor(o['x'],device=dev),torch.as_tensor(o['edges'],device=dev),torch.as_tensor(o['edge_data'],device=dev)).mean(0)
  r=torch.as_tensor(np.concatenate([o['resource']/np.asarray([10,10,10,100,1,10,1,1],dtype=np.float32),o['global_summary']]),device=dev)
  return self.value(torch.cat([h,r])).squeeze()
