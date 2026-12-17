"""Aggregate paired interventions without changing observations or statistical rules."""
import json,collections
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'runs/algorithm_diagnosis_cpu_fixed'
KEYS=['success_rate','execution_cost','bs_utility','helper_utility','tav_j','system_j','cpu_wait_mean','mean_completed_latency','observed_response_mean','local_compute_j','bs_compute_j','helper_compute_j','tx_j','rx_j','irs_j','delay_cost','energy_cost','payment_cost','failure_cost','executed_gcycles','successful_gcycles','helper_participation','repair_rate']
def aggregate(rows):
 out={}
 for mode in [False,True]:
  rr=[r for r in rows if r['sampled']==mode]
  if not rr:continue
  stats={k:float(np.mean([r['metrics'][k] for r in rr if r['metrics'].get(k) is not None])) for k in KEYS}
  for k in ['mode_ratio','cpu_utilization']:stats[k]={n:float(np.mean([r['metrics'][k][n] for r in rr])) for n in rr[0]['metrics'][k]}
  stats['episodes']=len(rr);stats['per_seed']={str(s):{k:float(np.mean([r['metrics'][k] for r in rr if r['seed']==s and r['metrics'].get(k) is not None])) for k in KEYS} for s in sorted(set(r['seed'] for r in rr))}
  stats['seed_sd']={k:float(np.std([x[k] for x in stats['per_seed'].values()],ddof=1)) if len(stats['per_seed'])>1 else None for k in KEYS}
  out['sampled' if mode else 'deterministic']=stats
 return out

def main():
 rows=[]
 for seed in [11,22,33,44]:
  j=json.loads((OUT/f'diagnostic_{seed}.json').read_text())
  correction=json.loads((OUT/f'isolated_{seed}.json').read_text())['rows']
  replaced={(r['scene'],r['sampled'],r['control'],r.get('price')) for r in correction}
  merged=[r for r in j['rows'] if (r['scene'],r['sampled'],r['control'],r.get('price')) not in replaced]+correction
  for r in merged:r['seed']=seed;rows.append(r)
 references={}
 for r in rows:
  key=r['scene'];finger=(r['workload_sha256'],r['exogenous_sha256'])
  if key in references:assert references[key]==finger,(key,r['seed'],r['control'])
  references[key]=finger
  apps=r['applications'];success=sum(a['finish'] is not None and a['finish']<=a['deadline']+1e-8 for a in apps)/len(apps);assert abs(success-r['metrics']['success_rate'])<1e-12
  assert r['decision']['mismatch']==0
 controls={}
 for r in rows:
  key=r['control']+((':'+str(r['price'])) if r['control']=='fixed_price' else '')
  controls.setdefault(key,[]).append(r)
 summaries={k:aggregate(rr) for k,rr in controls.items()}
 prices=[(k,.5*(v['deterministic']['bs_utility']+v['sampled']['bs_utility'])) for k,v in summaries.items() if k.startswith('fixed_price:')];selected=max(prices,key=lambda x:(x[1],-float(x[0].split(':')[1])))[0]
 historical={}
 directory=ROOT/'runs/cpu_completion_precision_fix/scans'
 for alg in ['DSLS V7','DSLS V6','Dueling DDQN','Shared TD3','PPO-FixedBS','Random-SAC','Greedy']:
  rr=[]
  for f in directory.glob(alg.replace(' ','_')+'_*.json'):
   j=json.loads(f.read_text())
   for r in j['episodes']:
    if r['case']=='payload_x2':r['seed']=j['training_seed'];rr.append(r)
  historical[alg]=aggregate(rr)
 decision={k:{mode:{n:float(np.mean([r['decision'][n] for r in rr if r['sampled']==mode and r['decision'].get(n) is not None])) for n in ['mismatch','log_probability_error','entropy','max_probability','price','price_saturation_fraction','mean_direct_clear_irs_gain_ratio']} for mode in [False,True]} for k,rr in controls.items()}
 result=dict(controls=summaries,decision=decision,selected_fixed_price=selected,selection_rule='maximum pooled BS net utility over all four seeds, six development scenes, both sampling modes; no per-scene or per-seed selection',historical_main=historical,episodes=len(rows),paired_exogenous_sha256=references,test_used=False)
 with (OUT/'diagnostic_summary.json').open('x') as f:json.dump(result,f,indent=2)
 for name,ev in summaries.items():print(name,[(m,round(v['success_rate']*100,3),round(v['execution_cost'],3),round(v['bs_utility'],3)) for m,v in ev.items()])
 print('SELECTED_FIXED_PRICE',selected)
if __name__=='__main__':main()
