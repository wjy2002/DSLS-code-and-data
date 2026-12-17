import copy,json,sys,concurrent.futures,multiprocessing
import numpy as np
import torch
from .experiment import ROOT,OUT,dump,AUDIT
from v5.evaluation import evaluate,KEYS
from v4_diagnose import summarize
torch.set_num_threads(1)
def path(algorithm,seed,steps=6240):
 selection=json.loads((OUT/'model_selection.json').read_text())['selected']
 if algorithm=='DSLS V7 success':
  item=json.loads((OUT/'model_selection.json').read_text())['success_selected'];actual=item['steps'] if steps==0 else steps;return OUT/f"fresh_dsls_{item['variant']}_{seed}_{actual}.pt"
 if algorithm in selection:
  item=selection[algorithm];actual=item['steps'] if steps==0 else steps;p=OUT/f"fresh_{item['algorithm']}_{item['variant']}_{seed}_{actual}.pt";return p if p.exists() else ROOT/'runs/core_optimizer_v7'/p.name
 names={'Dueling DDQN':'dueling_ddqn','Shared TD3':'shared_td3_relaxation','PPO-FixedBS':'ppo_fixedbs','Random-SAC':'random_sac'}
 if algorithm in names:return OUT/f'fresh_{names[algorithm]}_E_conditioned_{seed}_{steps}.pt'
 if algorithm=='DDQN historical':return ROOT/f'runs/core_optimizer_v4/baseline_low_lr/dueling_ddqn_A_24960_{seed}.pt'
 if algorithm=='Shared TD3 historical':return ROOT/f'runs/core_optimizer_v4/baseline_low_lr/shared_td3_relaxation_A_24960_{seed}.pt'
 if algorithm=='DSLS V6':return ROOT/f'runs/core_optimizer_v6/energy05_6240_{seed}.pt'
 if algorithm=='DSLS V5':return ROOT/f'runs/core_optimizer_v5/refined/D_sharp_12480_{seed}.pt'
 if algorithm=='FixedBS strong success':return ROOT/f'runs/core_optimizer_v4/fixedbs_distinct_stream/ppo_fixedbs_C_12480_{seed}.pt'
 if algorithm=='FixedBS strong revenue':return ROOT/f'runs/core_optimizer_v4/fixedbs_distinct_stream/ppo_fixedbs_C_24960_{seed}.pt'
 raise KeyError(algorithm)
def one(args):
 algorithm,seed,steps=args
 if algorithm=='Greedy':
  from .experiment import build
  tr=build(seed,'D_light',algorithm='random_sac');tr.leader=None;greedy_config=json.loads((OUT/'greedy_online_selection.json').read_text());greedy_price=greedy_config['price'];tr.fixed=[greedy_price]+[0.]*4;fn=tr._decide
  def dec(e,d,pending=None):
   from v5.features import observation
   while True:
    choices=e.placeable()
    if greedy_config['rolling_release']:choices=[t for t in choices if all(e.tasks[p].status=='done' or (e.tasks[p].status=='running' and (e.tasks[p].cycles-e.tasks[p].executed)/e.cpu[e.tasks[p].node].hz<=e.c['dt']) for p in t.preds)]
    if not choices:break
    t=choices[0];o=observation(e,t.owner,t);cost=o['extra'][:,9].copy();cost[~o['mask']]=np.inf;a=int(cost.argmin());e.place(t.id,o['nodes'][a])
   return [[] for _ in range(e.c['vehicles'])]
  tr._decide=dec
 else:tr=torch.load(path(algorithm,seed,steps),weights_only=False,map_location='cpu')['trainer']
 tr.c=copy.deepcopy(tr.c);tr.c['rpc_catalog']=str(ROOT/'configs/rpc_splits_v7.json');tr.c['dataset_split']='audit';ev=evaluate(tr,AUDIT,split='audit')
 return dict(algorithm=algorithm,seed=seed,steps=steps,evaluation=ev)
def aggregate(rows):
 output={}
 for algorithm in sorted(set(r['algorithm'] for r in rows)):
  rr=[r for r in rows if r['algorithm']==algorithm];output[algorithm]={}
  for mode in ['deterministic','sampled']:
   out={}
   for key in KEYS:
    values=[r['evaluation'][mode]['summary'][key] for r in rr];out[key]=dict(mean=float(np.mean(values)),std=float(np.std(values,ddof=1)),seeds={str(r['seed']):v for r,v in zip(rr,values)})
   for key in ['mode_ratio','cycles_by_node','cpu_utilization']:
    out[key]={n:float(np.mean([r['evaluation'][mode]['summary'][key][n] for r in rr])) for n in rr[0]['evaluation'][mode]['summary'][key]}
   output[algorithm][mode]=out
 return output
if __name__=='__main__':
 steps=int(sys.argv[1]);algorithms=['DSLS V7','DSLS V7 success','Dueling DDQN','Shared TD3','PPO-FixedBS','Random-SAC','DSLS V5','DSLS V6','DDQN historical','Shared TD3 historical','FixedBS strong success','FixedBS strong revenue','Greedy'];jobs=[(a,s,steps) for a in algorithms for s in [11,22,33,44]]
 with concurrent.futures.ProcessPoolExecutor(max_workers=6,mp_context=multiprocessing.get_context('spawn')) as pool:
  rows=[]
  for r in pool.map(one,jobs):rows.append(r);print('EVALUATED',r['algorithm'],r['seed'],flush=True)
 dump(OUT/f'common_audit_{steps}.json',dict(per_seed=rows,aggregate=aggregate(rows),audit_scenes=AUDIT,role='fresh learners are independent from audit topologies; historical models trained on original fit including audit classes and carry different accumulated budgets; historical references are not fresh fair competitors',test_used=False))
