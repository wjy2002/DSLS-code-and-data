import math,itertools
import numpy as np
from .exact import FastPlanner
from .risk_native import risk as native_risk
class RobustPlanner(FastPlanner):
 def __init__(self,env):
  super().__init__(env);key=(env.time,env.radio.phases.tobytes(),tuple(sorted(env.radio.override.items())))
  if getattr(env,'_v7_risk_key',None)!=key:env._v7_risk_key=key;env._v7_recovery={};env._v7_wait_memo={}
  self.recovery=env._v7_recovery;self.wait_memo=env._v7_wait_memo;self.result_memo={}
 def outage_wait(self,a,b,release):
  memo=(a,b,release)
  if memo in self.wait_memo:return self.wait_memo[memo]
  key=(a,b)
  if key not in self.recovery:
   pairs=[(a,b)]+([(a,'I'),('I',b)] if self.c['irs'] else []);ps=[];bs=[]
   for x,y in pairs:
    distance=float(np.linalg.norm(self.e.radio.position(x,self.now)-self.e.radio.position(y,self.now)));ps.append(min(.99,(self.c.get('irs_blockage',self.c['blockage']) if ('I' in (x,y)) else self.c['blockage'])*(1+distance/1000)));pair=tuple(sorted((x,y)));self.e.radio.segment(x,y,self.ep);bs.append(float(self.e.radio.override.get(pair,self.e.radio.block_cache[(pair,self.ep)])))
   states=np.asarray(list(itertools.product([0,1],repeat=len(ps))));blocked=states[:,0].astype(bool)
   if len(ps)>1:blocked&=np.logical_or(states[:,1],states[:,2])
   rho=self.c['blockage_correlation'];trans=np.ones((len(states),len(states)))
   for j,p in enumerate(ps):
    q=rho*states[:,j]+(1-rho)*p;trans*=np.where(states[None,:,j],q[:,None],1-q[:,None])
   idx=np.flatnonzero(blocked);Q=trans[np.ix_(idx,idx)];stationary=np.prod(np.where(states[idx],ps,1-np.asarray(ps)),axis=1)
   survival=np.zeros((80,len(states)))
   if np.all(stationary>0):
    roots=np.sqrt(stationary);symmetric=roots[:,None]*Q/roots[None,:];eigen,vectors=np.linalg.eigh((symmetric+symmetric.T)/2)
    survival[:,idx]=((eigen[None,:]**np.arange(80)[:,None])*(vectors.T@roots)[None,:])@vectors.T/roots[None,:]
   else:
    # Degenerate zero-blockage references have zero stationary blocked mass.
    values=np.ones(len(idx))
    for k in range(80):survival[k,idx]=values;values=Q@values
   self.recovery[key]=(np.asarray(ps),np.asarray(bs),states,blocked,survival)
  ps,bs,states,blocked,survival=self.recovery[key];h=max(0.,release-self.now)/self.c['dt']
  result=native_risk(survival,ps,bs,states,blocked,self.c['blockage_correlation']**h,self.c['dt'],self.c.get('tail_quantile',.8));self.wait_memo[memo]=result;return result
 def link(self,a,b,bits,release):
  key=(a,b,bits,release)
  if key not in self.result_memo:self.result_memo[key]=self._link_uncached(a,b,bits,release)
  return self.result_memo[key]
 def _link_uncached(self,a,b,bits,release):
  result=super().link(a,b,bits,release)
  if a==b or bits<=0:return result
  _,_,_,actual=self.links[(a,b)]
  if actual>0 and release-self.now<self.c['dt'] and bits/actual<self.c['dt']:return result
  wait=self.outage_wait(a,b,release);active=max(0.,result[0]-result[3]);return active+wait,result[1],result[2],wait
