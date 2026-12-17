"""Bounded training/validation protocol. Physical main.json and held-out test split unchanged."""
import copy,json,time,random,hashlib,io
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from dsls.env import Environment
from dsls.networks import observation
from dsls.learning import PPO
from dsls.training import Trainer
from dsls.metrics import metrics,execution_record
from calibrate import choose,summarize
from run import source_hashes
ROOT=Path(__file__).parent;OUT=ROOT/'runs/core_optimizer_v3'
SEEDS=[11,22,33];VALID=[4101,4102,4103];torch.set_num_threads(1)
BASE=json.loads((ROOT/'configs/formal_v7/main.json').read_text())
PHYSICAL_HASH=hashlib.sha256((ROOT/'configs/formal_v7/main.json').read_bytes()).hexdigest()

def dump(name,data):
    p=OUT/(name+'.json')
    if p.exists():raise FileExistsError(p)
    p.write_text(json.dumps(data,indent=2,allow_nan=False))
def cfg(seed=11,**kw):
    c=copy.deepcopy(BASE);c.update(seed=seed,ppo_epochs=4,ppo_minibatch=64,value_scale=10.,value_coef=.5,entropy=.01,lr=3e-4,replay_warmup=32,sac_actor_lr=3e-4,sac_critic_lr=1e-3,alpha=.05)
    c.update(kw);return c

def evaluate(tr,stochastic=False,seeds=VALID):
    old=tr.c['dataset_split'];tr.c['dataset_split']='validation';rows=[]
    fn=tr._decide;leader=tr._leader_action
    # Only policy sampling changes; horizon, data and metrics unchanged.
    if stochastic:
        tr._decide=lambda env,deterministic,pending=None:fn(env,False,pending)
        tr._leader_action=lambda env,deterministic:leader(env,False)
    try:
        for seed in seeds:
            e,_,_,stats=tr.rollout(seed,'evaluate');m=metrics(e)
            m['execution_cost']=sum(a['observed_response'] for a in m['applications'])+tr.c['reward_energy']*m['tav_j']+m['tav_payment']+tr.c['deadline_penalty']*len(m['applications'])*m['deadline_violation_rate']
            rows.append(dict(seed=seed,**m))
    finally:tr.c['dataset_split']=old;tr._decide=fn;tr._leader_action=leader
    s=summarize(rows);s['execution_cost']=float(np.mean([x['execution_cost'] for x in rows]));s['unfinished_fraction']=s['unfinished']/15
    return dict(summary=s,runs=rows)

def demos(c,count=12):
    data=[]
    for k in range(count):
        cc=copy.deepcopy(c);cc['seed']=c['seed']+30000+k;env=Environment(cc)
        env.set_leader([ [.15,.3,.6,1.][k%4] ]+[0.]*c['irs_groups'])
        while env.time<env.horizon-1e-9:
            while env.placeable():
                t=env.placeable()[0];o=observation(env,t.owner,t);target=choose(env,t,'greedy');a=o['nodes'].index(target)
                data.append((o,a));env.place(t.id,target)
            env.advance(c['dt'])
    return data

def clone(tr,data,epochs=6):
    if tr.follower is None:return {}
    model=tr.follower.model if isinstance(tr.follower,PPO) else tr.follower.actor
    opt=torch.optim.Adam(model.parameters(),lr=tr.c['lr']);losses=[]
    for epoch in range(epochs):
        order=np.random.permutation(len(data));correct=0
        for begin in range(0,len(data),64):
            losses_batch=[]
            for i in order[begin:begin+64]:
                o,a=data[i]
                if isinstance(tr.follower,PPO):dist=model.distribution(o);logits=dist.logits
                else:logits=model(o)
                correct+=int(int(logits.argmax())==a);losses_batch.append(F.cross_entropy(logits[None,:],torch.tensor([a])))
            opt.zero_grad();torch.stack(losses_batch).mean().backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        losses.append(dict(epoch=epoch,accuracy=correct/len(data),loss=float(torch.stack(losses_batch).mean().detach())))
    if not isinstance(tr.follower,PPO):tr.follower.target.load_state_dict(model.state_dict())
    return dict(samples=len(data),epochs=epochs,history=losses,role='separate supervised imitation; not inserted into PPO rollout')

def follower_stage(tr,rollouts,seed_offset=0):
    tr.fixed_leader_action=[.5]+[0.]*tr.c['irs_groups'];rows=[]
    for k in range(rollouts):
        env,recs,boot,s=tr.rollout(tr.c['seed']+1000+seed_offset+k,'follower')
        if isinstance(tr.follower,PPO):s.update(tr.follower.update(recs,boot));tr.ppo_updates+=1
        rows.append(s)
    tr.fixed_leader_action=None;return rows

def leader_stage(tr,rollouts,seed_offset=0):
    if tr.leader is None:return []
    if tr.follower is not None:tr.version+=1
    if tr.leader.version!=tr.version:tr.leader.clear_version(tr.version)
    rows=[]
    for k in range(rollouts):
        env,_,_,s=tr.rollout(tr.c['seed']+6000+seed_offset+k,'leader');rows.append(s)
    return rows

def joint(tr,blocks,k=2,leader_rollouts=4,offset=0):
    rows=[]
    for b in range(blocks):
        inner=[]
        for i in range(k):
            env,recs,boot,s=tr.rollout(tr.c['seed']+100000+offset+b*100+i,'follower')
            if isinstance(tr.follower,PPO):s.update(tr.follower.update(recs,boot));tr.ppo_updates+=1
            inner.append(s)
        outer=leader_stage(tr,leader_rollouts,10000+offset+b*100)
        if not outer:
            for j in range(leader_rollouts):tr.rollout(tr.c['seed']+6000+offset+b*100+j,'fixed_budget')
        rows.append(dict(block=b,k=k,inner=inner,outer=outer,interactions=tr.interactions,leader_updates=tr.leader_updates,ppo_updates=tr.ppo_updates))
    return rows

def checkpoint(tr,name,record):
    # Remove instance lambdas restored by evaluation; no foreign checkpoints loaded.
    tr.__dict__.pop('_decide',None);tr.__dict__.pop('_leader_action',None)
    tr.save(OUT/(name+'.pt'),dict(algorithm=tr.algorithm,config=tr.c,training_blocks=0,physical_main_sha256=PHYSICAL_HASH,source_hashes=source_hashes(),role='development; test split sealed'))
    dump(name,record)

def diagnostics(tr):
    e,recs,boot,s=tr.rollout(tr.c['seed']+75000,'follower',limit=16)
    delta={k:[] for k in ['delay','energy','payment','failure']}
    # Reconstruct exact reward increments with an independent scripted rollout.
    ee=Environment(tr.c);ee.set_leader([.5]+[0.]*4)
    while ee.time<ee.horizon-1e-9:
        while ee.placeable():
            t=ee.placeable()[0];ee.place(t.id,choose(ee,t,'greedy'))
        before=ee.snapshot();reward,bs=ee.advance(ee.c['dt']);after=ee.snapshot()
        for key,idx,w in [('delay',3,1.),('energy',0,.1),('payment',1,1.),('failure',4,5.)]:delta[key].extend((np.asarray(after[idx])-np.asarray(before[idx]))*w)
    return dict(reward_ranges={k:dict(min=float(min(v)),max=float(max(v)),total=float(sum(v))) for k,v in delta.items()},sample_trajectory=s,repair_rate=e.repair_count/max(1,e.action_count))

if __name__=='__main__':
    protocol=dict(physical_main_sha256=PHYSICAL_HASH,training_seeds=SEEDS,validation_seeds=VALID,test_used=False,
      selection='validation execution cost minimum; report success, BS utility and Pareto tradeoffs, retain every seed; select hyperparameters across seeds',
      budgets=[3120,12480,49920],initial_cap=12480,extension='49920 only if simple learnability tests pass and earlier tier is improving; do not run indefinitely',
      algorithms=['dsls','dueling_ddqn','shared_td3_relaxation','ppo_fixedbs','random_sac'],
      imitation='same greedy demonstrations and supervised epochs offered to every learning follower; separate BC ablation; random has no follower training',
      fixedbs='validation chosen price 1.0, zero phases, unchanged',search=[dict(lr=3e-4,ppo_epochs=4),dict(lr=1e-3,ppo_epochs=4)])
    dump('protocol',protocol)
    for seed in SEEDS:
        c=cfg(seed);data=demos(c);tr=Trainer(c,'ppo_fixedbs',fixed=[.5]+[0.]*4)
        start=time.perf_counter();bc=clone(tr,data);initial=evaluate(tr);rows=follower_stage(tr,12)
        record=dict(config=c,bc=bc,initial=initial,post_ppo=evaluate(tr),sampled=evaluate(tr,True),history=rows,elapsed=time.perf_counter()-start,diagnostics=diagnostics(tr),train_steps=tr.interactions,demonstration_steps=12*52)
        checkpoint(tr,'followerA_'+str(seed),record);print('A',seed,record['initial']['summary']['success_rate'],record['post_ppo']['summary']['success_rate'],'sec',record['elapsed'],flush=True)
