import numpy as np
from .assessment import application_statistics

def metrics(env):
    apps=[a for a in env.apps.values() if a.arrival<=env.time+1e-8];ener=dict(env.ledger.energy)
    local=sum(v for k,v in ener.items() if k.startswith('compute:L'))
    bs=ener.get('compute:B',0.);helper=sum(v for k,v in ener.items() if k.startswith('compute:H'))
    tx=sum(v for k,v in ener.items() if k.startswith('tx:'));rx=sum(v for k,v in ener.items() if k.startswith('rx:'))
    tasks=[t for t in env.tasks.values() if not t.virtual];placed=[t for t in tasks if t.node is not None]
    waits=[t.start-t.queued for t in tasks if t.start is not None]
    finished=[a.finish-a.arrival for a in apps if a.finish is not None]
    application_rows=[dict(id=a.id,owner=a.owner,arrival=a.arrival,deadline=a.deadline,finish=a.finish,status=a.terminal,
                                  latency=a.finish-a.arrival if a.finish is not None else None,
                                  observed_response=min(env.time,a.deadline+env.c['grace'])-a.arrival if a.finish is None else a.finish-a.arrival) for a in apps]
    accounting=application_statistics(application_rows,env.time,env.c['grace'])
    return dict(cpu_utilization={n:seconds/max(env.time,1e-12) for n,seconds in env.busy_seconds.items()},rb_utilization=env.rb_seconds/max(env.time*env.c['rb'],1e-12),observed_response_mean=accounting['observed_response_mean'],applications=application_rows,
                mean_completed_latency=float(np.mean(finished)) if finished else None,
                success_rate=accounting['success_rate'],deadline_violation_rate=accounting['deadline_violation_rate'],
                arrived_applications=accounting['arrived'],not_yet_arrived=len(env.apps)-accounting['arrived'],pending_before_deadline=accounting['pending_before_deadline'],violated_running=accounting['violated_running'],success_upper_bound=accounting['success_upper_bound'],deadline_outcomes_final=accounting['deadline_outcomes_final'],
                unfinished=sum(a.terminal=='unfinished' for a in apps),local_compute_j=local,bs_compute_j=bs,helper_compute_j=helper,tx_j=tx,rx_j=rx,irs_j=ener.get('irs',0.),
                tav_j=sum(env.snapshot()[0]),system_j=sum(ener.values()),tav_payment_by_owner=dict(env.ledger.pay),tav_energy_by_owner={v:float(x) for v,x in enumerate(env.snapshot()[0])},tav_payment=sum(env.ledger.pay.values()),bs_revenue=env.ledger.revenue['B'],bs_utility=env.ledger.net('B'),
                helper_utility=sum(env.ledger.net(n) for n in env.cpu if n.startswith('H')),
                helper_participation=env.helper_available_seconds/max(1e-12,env.helper_total_seconds),
                mode_ratio={p:sum(t.node.startswith(p) for t in placed)/max(1,len(placed)) for p in ['L','B','H']},
                cpu_wait_mean=float(np.mean(waits)) if waits else 0.,communication_wait=sum(f.waiting_seconds for f in env.flows.values()),
                transmission_seconds=sum(f.active_seconds for f in env.flows.values()),repair_rate=env.repair_count/max(1,env.action_count),ledger_residual=env.ledger.balance())


def execution_record(env):
    from dataclasses import asdict
    tasks=[]
    for t in env.tasks.values():
        row=asdict(t);row['inputs']=sorted(t.inputs);tasks.append(row)
    return dict(time=env.time,config=env.c,tasks=tasks,flows=[asdict(f) for f in env.flows.values()],
                applications=[asdict(a) for a in env.apps.values()],events=env.events,
                ledger=dict(pay=dict(env.ledger.pay),revenue=dict(env.ledger.revenue),cost=dict(env.ledger.cost),energy=dict(env.ledger.energy)))

def independently_recompute(record):
    c=record['config'];tasks=record['tasks'];flows=record['flows']
    hz=lambda n:c['cpu_bs'] if n=='B' else c['cpu_helper'] if n.startswith('H') else c['cpu_local']
    compute=sum(c['kappa']*t['executed']*hz(t['node'])**2 for t in tasks if t['node'] and not t['virtual'])
    wireless=sum((c['tx_power']+c['rx_power'])*f['active_seconds'] for f in flows)
    irs=(c['irs_elements']*c['irs_power_per_element']+c['irs_controller_power'])*record['time'] if c['irs'] else 0.
    payment=sum(t['executed']/1e9*t['contract']['price'] for t in tasks if t['node'] and not t['virtual'] and not t['node'].startswith('L'))
    arrived=[a for a in record['applications'] if a['arrival']<=record['time']+1e-8]
    on_time=sum(a['finish'] is not None and a['finish']<=a['deadline']+1e-8 for a in arrived)
    return dict(system_j=compute+wireless+irs,tav_payment=payment,success_rate=on_time/len(arrived) if arrived else None)
