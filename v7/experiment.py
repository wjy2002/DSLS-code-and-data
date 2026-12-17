import copy,json,random,time,sys,math,os
from pathlib import Path
import numpy as np
import torch
from dsls.learning import SAC
from dsls.learning import PPO as PPOBase
from dsls.networks import Policy as PlainPolicy
from v5.networks import PolicyV5
from v5.evaluation import evaluate,combined
from v4_diagnose import summarize
from optimize_core import clone
from .training import TrainerV7
from .learning import PPO
from .leader import Leader
from .networks import Policy
from .baselines import Baseline
from .features import observation
from .environment import Environment
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'runs/core_optimizer_v7'/os.environ.get('DSLS_V7_REVISION','');torch.set_num_threads(1)
SELECT=list(range(10201,10207));AUDIT=list(range(10301,10313))
def dump(path,data):
 path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data,indent=2,allow_nan=False,default=lambda x:x.item()))
def config(seed,variant):
 c=json.loads((ROOT/'configs/core_training_v7.json').read_text());c.update(seed=seed,v7_variant=variant,hybrid_actor=True,helper_bonus=.5,predict_recovery=True,risk_quantile=.55,risk_mean_weight=.1,insertion_schedule=True,recovery_fraction=.1,conditioned=variant in ('E_conditioned','F_adaptive','G_tailrisk','H_tailcost','I_jointenergy','J_online','L_online'),replay_mode='fresh' if variant in ('E_conditioned','F_adaptive','G_tailrisk','H_tailcost','I_jointenergy','J_online','L_online') else 'recent',leader_kl=.01 if variant in ('E_conditioned','F_adaptive','G_tailrisk','H_tailcost','I_jointenergy','J_online','L_online') else float('inf'));return c
def build(seed,variant,warm=False,algorithm='dsls'):
 c=config(seed,'G_tailrisk' if variant in ('fixed_shared','fixed_jit','J_online','L_online','fixed_lookahead') else variant)
 if variant in ('J_online','fixed_jit','L_online','fixed_lookahead'):c['just_in_time']=True
 if variant in ('L_online','fixed_lookahead'):c['release_lookahead']=True
 if variant in ('baseline_original','baseline_online'):
  from dsls.training import Trainer as OriginalTrainer
  c.update(lr=.0003,ppo_epochs=4,entropy=.01,ppo_target_kl=.003 if algorithm=='ppo_fixedbs' else .01,anchor_kl_limit=.05 if algorithm=='ppo_fixedbs' else 0.,baseline_actor_lr=.0001 if algorithm=='dueling_ddqn' else .00003,baseline_critic_lr=.0003)
  if variant=='baseline_online':
   from .training import OriginalOnlineTrainer
   OriginalTrainer=OriginalOnlineTrainer
  tr=OriginalTrainer(c,algorithm,fixed=[1.]+[0.]*c['irs_groups'] if algorithm=='ppo_fixedbs' else None);tr.history_ancestor=None;return tr
 if algorithm=='ppo_fixedbs':c['conditioned']=False
 tr=TrainerV7(c,algorithm,fixed=[1.]+[0.]*c['irs_groups'] if algorithm=='ppo_fixedbs' else None)
 if warm:
  old=torch.load(ROOT/f'runs/core_optimizer_v6/energy05_6240_{seed}.pt',weights_only=False,map_location='cpu')['trainer'];tr.follower=PPO(c);tr.follower.model=Policy(c,old.follower.model);tr.follower.opt=torch.optim.Adam(tr.follower.model.parameters(),lr=c['lr']);tr.leader=copy.deepcopy(old.leader);tr.leader.c=c
  if variant in ('E_conditioned','F_adaptive','G_tailrisk','H_tailcost','I_jointenergy','J_online','L_online'):
   tr.leader.__class__=Leader
  tr.leader.replay=[];tr.leader.version=0;tr.leader.n=0;tr.history_ancestor='V6 energy05_6240 <- V5 D_sharp12480 <- V4 B12480';return tr
 if algorithm in ('dsls','ppo_fixedbs'):
  tr.follower=PPO(c);tr.follower.model=Policy(c) if algorithm=='dsls' or variant in ('fixed_shared','fixed_jit','fixed_lookahead') else PolicyV5(PlainPolicy(c['gnn']),separate=True,extended=True,prior=0.);tr.follower.opt=torch.optim.Adam(tr.follower.model.parameters(),lr=c['lr'])
 elif algorithm!='random_sac':tr.follower=Baseline(c,algorithm)
 tr.leader=Leader(c,SAC(c)) if algorithm!='ppo_fixedbs' else None
 if algorithm in ('dueling_ddqn','shared_td3_relaxation'):
  lr=.0001 if algorithm=='dueling_ddqn' else .00003;tr.c['baseline_actor_lr']=lr;tr.follower.opt=torch.optim.Adam(tr.follower.actor.parameters(),lr=lr)
 tr.history_ancestor=None;return tr
def demonstrations(seed,count=8):
 path=OUT/f'demos_{seed}_{count}.pt'
 if path.exists():return torch.load(path,weights_only=False,map_location='cpu')
 c=config(seed,'D_light');data=[];episodes=[]
 for k in range(count):
  cc=copy.deepcopy(c);cc['seed']=seed+30000+k;e=Environment(cc);step=0
  while e.time<e.horizon-1e-9:
   if step%4==0:
    e.set_leader([c['curriculum_prices'][(k+step//4)%7]]+[0.]*c['irs_groups'])
   while e.placeable():
    priority=int(round(e.time/e.c['dt']))%e.c['vehicles'];t=min(e.placeable(),key=lambda t:((t.owner-priority)%e.c['vehicles'],t.id));o=observation(e,t.owner,t)
    # Shared finite-information teacher: original execution cost estimate only.
    cost=o['extra'][:,9].copy();cost[~o['mask']]=np.inf;a=int(cost.argmin());data.append((o,a));e.place(t.id,o['nodes'][a])
   e.advance(c['dt']);step+=1
  episodes.append(summarize(e))
 result=dict(data=data,episodes=episodes,interactions=count*52,teacher='minimum original TaV cost under present-information forecast; no true future inputs');torch.save(result,path);return result
def evaluate_small(tr,scenes=SELECT,split='dev'):
 interactions=tr.interactions;timings=copy.deepcopy(tr.timings)
 out=evaluate(tr,scenes,split);tr.interactions=interactions;tr.timings=timings;return out
def train(seed,variant,budget=1560,warm=True,algorithm='dsls'):
 label=('pilot' if warm else 'fresh')+'_'+algorithm+'_'+variant+'_'+str(seed);path=OUT/(label+f'_{budget}.json')
 if path.exists():return json.loads(path.read_text())
 start=time.perf_counter();prior=OUT/(label+'_3120.json');resumed=not warm and budget>3120 and prior.exists()
 if resumed:
  previous=json.loads(prior.read_text());payload=torch.load(OUT/(label+'_3120.pt'),weights_only=False,map_location='cpu');tr=payload['trainer'];bc=previous['bc'];bcsteps=previous['bc_interactions']
 else:tr=build(seed,variant,warm,algorithm);bc={};bcsteps=0
 if not resumed and not warm and tr.follower is not None:
  ds=demonstrations(seed,12);bc=clone(tr,ds['data'],24);bcsteps=ds['interactions']
  if isinstance(tr.follower,PPOBase):
   model=tr.follower.model.base if hasattr(tr.follower.model,'base') else tr.follower.model
   if hasattr(model,'value_encoder'):model.value_encoder.load_state_dict(model.encoder.state_dict())
   if tr.c.get('anchor_kl_limit',0):
    with torch.no_grad():tr.follower.anchors=[(o,model.distribution(o).probs.numpy().copy()) for o,a in ds['data'][::max(1,len(ds['data'])//128)]]
 initial=previous['initial'] if resumed else evaluate_small(tr,SELECT[:2]);tr.interactions=3120 if resumed else 0;tr.timings={};rows=previous['history'] if resumed else [];nf=2;nl=6 if variant in ('E_conditioned','F_adaptive','G_tailrisk','H_tailcost','I_jointenergy','J_online','L_online') else 4;phase=len(rows);phase_in=phase%(nf+nl);previous_kl=0.;updates=previous['ppo_optimizer_updates'] if resumed else 0;last_eval=previous['evaluation'] if resumed else initial
 while tr.interactions<budget:
  block=phase//(nf+nl);pos=phase_in
  if algorithm=='ppo_fixedbs':mode='follower'
  elif algorithm=='random_sac':mode='leader'
  else:mode='follower' if pos<nf else 'leader'
  if mode=='leader' and pos==nf and tr.leader and tr.follower is not None:
   tr.version+=1;tr.leader.clear_version(tr.version)
  e,recs,boot,s=tr.rollout(seed+700000+phase,mode)
  if mode=='follower' and isinstance(tr.follower,PPOBase):
   s.update(tr.follower.update(recs,boot));tr.ppo_updates+=1;updates+=s.get('optimizer_updates_attempted',0);previous_kl=s.get('exact_kl_retained',0.)
  row=dict(episode=phase,mode=mode,environment_steps=tr.interactions,stats=s,metrics=summarize(e),replay_version=tr.version,cycle_follower_episodes=nf,cycle_leader_episodes=nl);rows.append(row);phase+=1;phase_in+=1
  if phase_in==nf+nl:
   phase_in=0
   if variant=='F_adaptive':
    # Exact retained policy KL controls accommodation interval, not seed/performance.
    nf=4 if previous_kl>.005 else 2;nl=6 if previous_kl>.005 else 8
  if tr.interactions in (3120,6240,12480,budget):
   last_eval=evaluate_small(tr);tr.__dict__.pop('_decide',None);tr.__dict__.pop('_leader_action',None);actual=phase*52
   ck=OUT/(label+f'_{actual}.pt');tr.save(ck,dict(config=tr.c,independent_initialization=not warm,ancestor=tr.history_ancestor,additional_learning_steps=actual,bc_interactions=bcsteps,test_used=False,development_scenes=SELECT))
   print('CHECKPOINT',label,actual,'det',last_eval['deterministic']['summary']['success_rate'],'sample',last_eval['sampled']['summary']['success_rate'],'cost',combined(last_eval,'execution_cost'),'seconds',round(time.perf_counter()-start),flush=True)
  if phase%6==0:print('PROGRESS',label,tr.interactions,round(time.perf_counter()-start),flush=True)
 result=dict(seed=seed,variant=variant,algorithm=algorithm,warm=warm,ancestor=tr.history_ancestor,learning_steps=tr.interactions,bc_interactions=bcsteps,bc=bc,initial=initial,evaluation=last_eval,history=rows,ppo_updates=tr.ppo_updates,ppo_optimizer_updates=updates,leader_updates=tr.leader_updates,baseline_updates=getattr(tr.follower,'n',0),seconds=time.perf_counter()-start+(previous['seconds'] if resumed else 0),config=tr.c,test_used=False,resumed_from_steps=3120 if resumed else 0)
 # Infinity appears only as an inactive trust-region configuration; serialize explicit null.
 if not math.isfinite(result['config']['leader_kl']):result['config']['leader_kl']=None
 dump(path,result);return result
if __name__=='__main__':
 seed=int(sys.argv[1]);variant=sys.argv[2];budget=int(sys.argv[3]);warm=sys.argv[4]=='warm';algorithm=sys.argv[5] if len(sys.argv)>5 else 'dsls';train(seed,variant,budget,warm,algorithm)
