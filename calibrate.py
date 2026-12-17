import copy,json,math,random,time
from pathlib import Path
import numpy as np
from dsls.env import Environment
from dsls.metrics import metrics
from dsls.workload import generated

ROOT=Path(__file__).parent
OUT=ROOT/'runs/calibration_v2_stage2_strict'
def config(load='normal',split='train',seed=11):
    c=json.loads((ROOT/'configs/base.json').read_text())
    c.update(seed=seed,vehicles=3,helpers=2,apps_per_vehicle={'light':3,'normal':5,'heavy':8}[load],nodes=8,arrival_interval={'light':4.,'normal':1.,'heavy':.4}[load],deadline=3.,grace=2.,dt=.25,macro_steps=4,rb=4,reuse=1,bandwidth=12e6,
        noise_density=4e-21*10**(.7),irs_elements=48,irs_groups=4,cycles_min=1.5e8,cycles_max=3.5e8,input_bits=1e6,edge_bits=3e5,output_bits=1e5,
        cpu_local=1e9,cpu_bs=4e9,cpu_helper=2e9,blockage=.25,blockage_correlation=.85,rpc_catalog=str(ROOT/'configs/rpc_splits_strict.json'),dataset_split=split,
        batch_size=8,ppo_epochs=2,inner_updates=2,macro_duration_note='one second macro action',budget_horizon=13.)
    return c

def choose(env,t,policy):
    nodes,_,mask=env.candidates(t);available=[n for n,m in zip(nodes,mask) if m]
    if policy=='local':return 'L'+str(t.owner)
    if policy=='random':return random.choice(available)
    def estimate(n):
        cpu=env.cpu[n];back=sum(env.tasks[x].cycles for x in cpu.queue)
        if cpu.active:back+=max(0,env.tasks[cpu.active].cycles-env.tasks[cpu.active].executed)
        # Include admitted tasks still awaiting inputs; this is observable reserved work.
        back+=sum(x.cycles for x in env.tasks.values() if x.node==n and x.status=='waiting')
        tx=0.;sources=[('L'+str(t.owner),t.external_bits)]+[(env.tasks[p].node,b) for p,b in t.preds.items()]
        for src,bits in sources:
            if src==n or bits==0:continue
            g=env.radio.gain(src,n,int((env.time+1e-8)/env.c['dt']));bw=env.c['bandwidth']/env.c['rb']
            rate=bw*np.log2(1+env.c['tx_power']*g/(env.c['noise_density']*bw))
            tx+=bits/rate if rate>0 else 1e6
        return (back+t.cycles)/cpu.hz+tx,n
    return min(available,key=estimate)

def run(c,policy):
    random.seed(c['seed']);e=Environment(c);e.set_leader([.5]+[0.]*c['irs_groups'])
    while not e.done:
        while e.placeable():
            t=e.placeable()[0];e.place(t.id,choose(e,t,policy))
        e.advance(c['dt'])
    return metrics(e)

def summarize(rs):
    keys=['success_rate','mean_completed_latency','observed_response_mean','deadline_violation_rate','unfinished','tav_j','system_j','bs_utility','helper_utility','helper_participation','cpu_wait_mean','communication_wait','rb_utilization','repair_rate']
    out={k:float(np.mean([x[k] for x in rs if x[k] is not None])) if any(x[k] is not None for x in rs) else None for k in keys}
    out['mode_ratio']={k:float(np.mean([x['mode_ratio'][k] for x in rs])) for k in ['L','B','H']}
    out['cpu_utilization']={n:float(np.mean([x['cpu_utilization'][n] for x in rs])) for n in rs[0]['cpu_utilization']}
    return out

def main():
    result={}
    for load in ['light','normal','heavy']:
        c=config(load);(ROOT/'configs'/f'{load}.json').write_text(json.dumps(c,indent=2))
        apps,tasks=generated(c);total=sum(t.cycles for t in tasks.values());capacity=c['vehicles']*c['cpu_local']+c['cpu_bs']+c['helpers']*c['cpu_helper']
        expected_nodes=np.mean([sum(not tasks[x].virtual for x in a.tasks) for a in apps.values()])
        rate=c['vehicles']*expected_nodes*(c['cycles_min']+c['cycles_max'])/2/c['arrival_interval']
        result[load]=dict(total_cycles=total,cpu_capacity=capacity,steady_offered_cycles_per_s=rate,offered_load=rate/capacity,policies={})
        for policy in ['local','random','greedy']:
            rs=[run(config(load,seed=s),policy) for s in [101,202,303]]
            result[load]['policies'][policy]=dict(summary=summarize(rs),runs=rs)
        print(load,{p:x['summary']['success_rate'] for p,x in result[load]['policies'].items()},flush=True)
    e=Environment(config());g=[]
    for epoch in range(40):
        e.radio.c['irs']=False;direct=e.radio.gain('L0','B',epoch)
        e.radio.c['irs']=True;full=e.radio.gain('L0','B',epoch)
        g.append(dict(epoch=epoch,direct=direct,irs=full))
    result['channel_check']=g
    result['selection_rule']='normal chosen by offered load plus local/random/greedy behavior only; algorithm ranking unused'
    (OUT/'calibration.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
