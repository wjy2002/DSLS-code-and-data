import copy
import numpy as np
from v4_diagnose import summarize
KEYS=['success_rate','mean_completed_latency','observed_response_mean','execution_cost','bs_utility','helper_utility','tav_j','system_j','unfinished','deadline_violation_rate','cpu_wait_mean','communication_wait','local_compute_j','bs_compute_j','helper_compute_j','tx_j','rx_j','irs_j','executed_gcycles','successful_gcycles','helper_participation','delay_cost','energy_cost','payment_cost','failure_cost','tav_payment','bs_revenue','success_energy','energy_per_effective_gcycle']
def evaluate(tr,seeds,split='dev',both=True):
    original=tr.c;tr.c=copy.deepcopy(original);tr.c['dataset_split']=split
    base_dec=tr._decide;base_leader=tr._leader_action;result={}
    try:
        for sample in ([False,True] if both else [False]):
            tr._decide=lambda e,d,pending=None:base_dec(e,not sample,pending)
            tr._leader_action=lambda e,d:base_leader(e,not sample)
            rows=[]
            for seed in seeds:
                e,_,_,_=tr.rollout(seed,'evaluate');rows.append(dict(seed=seed,**summarize(e)))
            avg={k:float(np.mean([x[k] for x in rows if x[k] is not None])) for k in KEYS}
            for k in ['mode_ratio','cycles_by_node','cpu_utilization']:avg[k]={n:float(np.mean([x[k][n] for x in rows])) for n in rows[0][k]}
            result['sampled' if sample else 'deterministic']=dict(summary=avg,runs=rows)
    finally:
        tr.c=original;tr.__dict__.pop('_decide',None);tr.__dict__.pop('_leader_action',None)
    return result
def combined(e,key):return .5*(e['deterministic']['summary'][key]+e['sampled']['summary'][key])
def accept(before,after,role):
    safety=all(after[m]['summary']['success_rate']>=before[m]['summary']['success_rate']-1/30-1e-8 for m in ['deterministic','sampled'])
    if role=='follower':return safety and combined(after,'execution_cost')<=combined(before,'execution_cost')*1.01 and combined(after,'observed_response_mean')<=combined(before,'observed_response_mean')+.1
    return safety and combined(after,'bs_utility')>=combined(before,'bs_utility')-.05 and combined(after,'execution_cost')<=combined(before,'execution_cost')*1.03
