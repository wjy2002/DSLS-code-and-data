"""Executable experiment specifications; launcher deliberately requires explicit selection."""
import copy
from .registry import ALGORITHMS,ABLATIONS

def specs(base):
    out=[]
    for a in ALGORITHMS:out.append(dict(name=a,algorithm=a,config=copy.deepcopy(base)))
    for key in ABLATIONS:out.append(dict(name=key,algorithm='dsls',ablation=key,config=copy.deepcopy(base)))
    axes=dict(vehicles=[2,5,10],helpers=[0,5,10],nodes=[5,10,20],edge_probability=[.1,.3,.6],irs_elements=[16,32,64],
              blockage=[0.,.3,.6],blockage_correlation=[0.,.5,.95],cpu_bs=[2e9,4e9,8e9],inner_updates=[1,2,5])
    for key,values in axes.items():
        for val in values:
            c=copy.deepcopy(base);c[key]=val;out.append(dict(name=f'{key}_{val}',algorithm='dsls',config=c))
    for k in [1,2,3]:
        c=copy.deepcopy(base);c['dag_template']=f'configs/DAG{k}.json';out.append(dict(name=f'DAG{k}',algorithm='dsls',config=c))
    return out

def deviation_probe(trainer,seeds,alternative,owner=0):
    """Finite empirical unilateral deviation only. Caller supplies a candidate policy;
    this is not a best-response oracle or a convergence proof.
    """
    baseline=trainer.evaluate(seeds);old=getattr(trainer,'deviation',None)
    try:trainer.deviation=(owner,alternative);deviated=trainer.evaluate(seeds)
    finally:trainer.deviation=old
    def cost(results):return [sum(a['observed_response']+trainer.c['deadline_penalty']*(a['status']!='success') for a in x['applications'] if a['owner']==owner)+trainer.c['reward_energy']*x['tav_energy_by_owner'].get(owner,0.)+x['tav_payment_by_owner'].get(owner,0.) for x in results]
    return dict(baseline_cost=cost(baseline),deviation_cost=cost(deviated),claim='finite candidate deviation, no equilibrium guarantee')
