"""Unaugmented baseline adapters for the common multi-node execution interface."""
import math,random
import numpy as np
import torch
from torch import nn
from dsls.networks import Policy,D,observation
from v7.training import OriginalOnlineTrainer
from algorithm_development import make

class OriginalControlPPO(Policy):
 def __init__(self,gnn=True):
  super().__init__(gnn)
  # Legacy PPO uses two128-unit actor/value hidden layers. Categorical candidate
  # output is the declared adapter from binary legacy actions to common nodes.
  self.score=nn.Sequential(nn.Linear(D+24,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,1))
  self.value=nn.Sequential(nn.Linear(D+12,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,1))

def build_standard(seed,kind):
 c=make(seed,'joint').c.copy();c.update(conditioned=False,extended_features=False,hybrid_actor=False,prior_beta=0.,anchor_kl_limit=0.,replay_warmup=32)
 if kind=='fixed_original':
  c.update(lr=.00015,ppo_epochs=3,entropy=.02,ppo_minibatch=64,ppo_target_kl=.01)
  tr=OriginalOnlineTrainer(c,'ppo_fixedbs',fixed=[.5]+[math.pi]*c['irs_groups']);tr.follower.model=OriginalControlPPO(c['gnn']);tr.follower.opt=torch.optim.Adam(tr.follower.model.parameters(),lr=c['lr'])
 elif kind=='ddqn_standard':
  c.update(baseline_actor_lr=.0001,batch_size=8);tr=OriginalOnlineTrainer(c,'dueling_ddqn')
 elif kind=='random_standard':tr=OriginalOnlineTrainer(c,'random_sac')
 else:raise ValueError(kind)
 tr.history_ancestor=None;return tr

def greedy_latency(env,deterministic,pending=None):
 while True:
  choices=[t for t in env.placeable() if all(env.tasks[p].status=='done' or (env.tasks[p].status=='running' and (env.tasks[p].cycles-env.tasks[p].executed)/env.cpu[env.tasks[p].node].hz<=env.c['dt']) for p in t.preds)]
  if not choices:break
  priority=int(round(env.time/env.c['dt']))%env.c['vehicles'];t=min(choices,key=lambda t:((t.owner-priority)%env.c['vehicles'],t.id));nodes,_,mask=env.candidates(t);f=env.placement_features(t,nodes);score=f[:,13].copy();score[~mask]=np.inf;env.place(t.id,nodes[int(score.argmin())])
 return [[] for _ in range(env.c['vehicles'])]

class GreedyTrainer(OriginalOnlineTrainer):
 def _decide(self,env,deterministic,pending=None):return greedy_latency(env,deterministic,pending)
