"""Targeted current-contract observation; public rewards and execution unchanged."""
import numpy as np
from .leader import Leader
from .training import TrainerV7
from v6.leader import state as original_state,DIM

def contract_state(env,entropy=0.):
 r=env._accel_resources();pending=r['contract_pending']
 bs=helper=comp=active_bs=active_helper=0.
 span=env.c['dt']*env.c['macro_steps']
 for t in pending:
  if t.node.startswith('L'):continue
  g=max(0.,t.cycles-t.executed)/1e9;p=t.contract['price']
  if t.node=='B':
   bs+=(p-env.c['bs_cost'])*g
   if t.status=='running':active_bs+=(p-env.c['bs_cost'])*min(g,env.cpu[t.node].hz*span/1e9)
  else:
   compensation=t.contract['share']*p if t.contract['share'] is not None else t.contract['fixed']
   helper+=(p-compensation)*g;comp+=compensation*g
   if t.status=='running':active_helper+=(p-compensation)*min(g,env.cpu[t.node].hz*span/1e9)
 unplaced=sum(t.cycles for t in r['unplaced_arrived'])/1e9
 ready=sum(t.cycles for t in env.placeable())/1e9
 bits=sum(f.remaining for f in r['live_flows'])
 # Groupwise current CSI retains the complex phase information lost by power averages.
 ep=int((env.time+1e-9)/env.c['dt']);groups=np.arange(env.c['irs_elements'])*env.c['irs_groups']//max(1,env.c['irs_elements']);coefficient=np.zeros(env.c['irs_groups'],dtype=complex)
 pairs=[('L'+str(v),'B') for v in range(env.c['vehicles'])]+[('L'+str(v),'H'+str(h)) for v in range(env.c['vehicles']) for h in range(env.c['helpers'])]+[('H'+str(h),'B') for h in range(env.c['helpers'])]
 if env.c['irs'] and env.c['irs_elements']:
  for a,b in pairs:
   direct=env.radio.segment(a,b,ep)[0];uv=env.radio.segment(a,'I',ep)*env.radio.segment('I',b,ep);reference=direct/abs(direct) if abs(direct)>0 else 1.+0j;scale=max(abs(direct),float(np.abs(uv).sum()),1e-30)
   for g in range(env.c['irs_groups']):coefficient[g]+=uv[groups==g].sum()*reference.conjugate()/scale
 coefficient/=max(float(np.abs(coefficient).max(initial=0.)),1e-30)
 return np.r_[original_state(env,entropy),np.asarray([bs/10,helper/10,comp/10,active_bs/10,active_helper/10,unplaced/10,ready/10,bits/1e7],dtype=np.float32),coefficient.real,coefficient.imag].astype(np.float32)

class ContractLeader(Leader):
 def __init__(self,c,base):super().__init__(c,base,state_dim=DIM+8+2*c['irs_groups'])

class ContractTrainer(TrainerV7):
 def _leader_state(self,env):return contract_state(env,getattr(self,'last_entropy',0.))
