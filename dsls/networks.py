import time
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical,Normal

D=32
class SparseEncoder(nn.Module):
    def __init__(self,enabled=True):
        super().__init__();self.enabled=enabled;self.input=nn.Linear(10,D)
        self.layers=nn.ModuleList([nn.Linear(3*D,D) for _ in range(2)])
    def forward(self,x,edges,edge_data=None):
        h=torch.tanh(self.input(x))
        if self.enabled:
            for layer in self.layers:
                pre=torch.zeros_like(h);suc=torch.zeros_like(h)
                degp=torch.zeros(len(h),1,device=h.device);degs=torch.zeros_like(degp)
                if edges.numel():
                    u,v=edges;w=torch.ones(len(u),1,device=h.device) if edge_data is None else (1+torch.log1p(edge_data[:,None]))
                    pre.index_add_(0,v,h[u]*w);suc.index_add_(0,u,h[v]*w)
                    degp.index_add_(0,v,torch.ones(len(u),1,device=h.device));degs.index_add_(0,u,torch.ones(len(u),1,device=h.device))
                h=torch.tanh(layer(torch.cat([h,pre/degp.clamp_min(1),suc/degs.clamp_min(1)],-1)))
        return h

def graph(env,owner):
    from .accel_index import graph as indexed_graph
    return indexed_graph(env,owner)

def observation(env,owner,task=None):
    g=graph(env,owner);g['resource']=env.leader_state()
    r=env._accel_resources();g['global_load']=np.asarray([r['remaining_cycles'][n]/env.cpu[n].hz for n in env.cpu],dtype=np.float32)
    g['global_summary']=np.asarray([g['global_load'].mean(),g['global_load'].max(),r['waiting_count']/10.,sum(f.remaining for f in r['unfinished_flows'])/1e7],dtype=np.float32)
    if task is not None:
        nodes,c,mask=env.candidates(task);g.update(index=g['ids'][task.id],candidates=c,mask=mask,nodes=nodes,placement=env.placement_features(task,nodes))
        if not env.c.get('dependency_features',True):g['placement'][:,[7,8,9,10,11]]=0
        if not env.c.get('commitment_features',True):g['placement'][:,[2,3,4,5,13]]=0
    return g

class Policy(nn.Module):
    def __init__(self,gnn=True):
        super().__init__();self.encoder=SparseEncoder(gnn)
        self.score=nn.Sequential(nn.Linear(D+24,D),nn.Tanh(),nn.Linear(D,1))
        self.value=nn.Sequential(nn.Linear(D+12,D),nn.Tanh(),nn.Linear(D,1))
    def encode(self,o):
        device=next(self.parameters()).device
        return self.encoder(torch.as_tensor(o['x'],device=device),torch.as_tensor(o['edges'],device=device),torch.as_tensor(o.get('edge_data',np.ones(o['edges'].shape[1])),device=device))
    def distribution(self,o):
        h=self.encode(o)[o['index']];c=torch.as_tensor(np.concatenate([o['candidates'],o['placement']],axis=1),device=h.device)
        logits=self.score(torch.cat([h.expand(len(c),-1),c],-1)).squeeze(-1)
        mask=torch.as_tensor(o['mask'],device=h.device);return Categorical(logits=logits.masked_fill(~mask,-torch.inf))
    def v(self,o):
        h=self.encode(o).mean(0);r=torch.as_tensor(np.concatenate([o['resource']/np.asarray([10,10,10,100,1,10,1,1],dtype=np.float32),o.get('global_summary',np.zeros(4))]),device=h.device)
        return self.value(torch.cat([h,r])).squeeze()

class GaussianActor(nn.Module):
    def __init__(self,state,action):
        super().__init__();self.net=nn.Sequential(nn.Linear(state,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU());self.mu=nn.Linear(64,action);self.logstd=nn.Linear(64,action)
    def forward(self,s,deterministic=False):
        s=s/s.new_tensor([10,10,10,100,1,10,1,1]);h=self.net(s);mu=self.mu(h);d=Normal(mu,self.logstd(h).clamp(-5,2).exp());z=mu if deterministic else d.rsample();a=z.tanh()
        logp=(d.log_prob(z)-torch.log(1-a.square()+1e-6)).sum(-1,keepdim=True)
        return a,logp
class Q(nn.Module):
    def __init__(self,state,action):
        super().__init__();self.net=nn.Sequential(nn.Linear(state+action,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,1))
    def forward(self,s,a):return self.net(torch.cat([s/s.new_tensor([10,10,10,100,1,10,1,1]),a],-1))
