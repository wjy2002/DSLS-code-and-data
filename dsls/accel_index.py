"""Equivalent observable-state indexes. Task/flow order is never changed."""
import numpy as np
STATUS={'unplaced':0,'waiting':1,'queued':2,'running':3,'done':4,'cancelled':5}
def static(env):
    result=getattr(env,'_accel_static_state',None)
    if result is None:
        ordered=sorted(env.tasks.values(),key=lambda t:t.id)
        owners={v:[] for v in range(env.c['vehicles'])};children={t.id:[] for t in env.tasks.values()}
        owner_apps={v:[] for v in range(env.c['vehicles'])}
        for t in ordered:
            owners[t.owner].append(t)
            if t.app not in owner_apps[t.owner]:owner_apps[t.owner].append(t.app)
        for t in env.tasks.values():
            for p in t.preds:children[p].append(t)
        result=dict(ordered=ordered,owners=owners,owner_apps=owner_apps,children=children,layouts={})
        env._accel_static_state=result
    return result
def resources(env):
    result=getattr(env,'_accel_resource_state',None)
    if result is not None:return result
    nodes=list(env.cpu);by={n:[] for n in nodes};working={n:[] for n in nodes}
    running={n:0 for n in nodes};queued={n:0 for n in nodes};waiting={n:0 for n in nodes}
    remaining={n:0 for n in nodes};reserved={n:0 for n in nodes}
    arrived=[];active=[];unplaced=[];assigned_arrived=[];contract_pending=[];waiting_count=0
    for t in env.tasks.values():
        app=env.apps[t.app];is_arrived=app.arrival<=env.time
        if is_arrived and t.status not in ('done','cancelled'):arrived.append(max(0,t.cycles-t.executed)/1e9)
        if is_arrived and app.terminal is None:active.append(t)
        if t.status=='waiting':waiting_count+=1
        if not t.virtual and t.node is None and is_arrived and app.terminal is None:unplaced.append(t)
        if t.node is not None:
            by[t.node].append(t)
            if t.status not in ('done','cancelled'):
                working[t.node].append(t);reserved[t.node]+=1;remaining[t.node]+=max(0,t.cycles-t.executed)
            if t.status=='running':running[t.node]+=max(0,t.cycles-t.executed)
            if t.status=='queued':queued[t.node]+=t.cycles
            if t.status=='waiting' and not t.virtual:waiting[t.node]+=t.cycles
            if is_arrived and not t.virtual:
                assigned_arrived.append(t)
                if t.status not in ('done','cancelled'):contract_pending.append(t)
    endpoints={n:[] for n in nodes};unfinished=[];live=[]
    for f in env.flows.values():
        if f.finished is None:
            unfinished.append(f)
            if env.apps[env.tasks[f.task].app].terminal is None:
                live.append(f);endpoints[f.src].append(f)
                if f.dst!=f.src:endpoints[f.dst].append(f)
    result=dict(tasks_by_node=by,working_by_node=working,running_cycles=running,queued_cycles=queued,waiting_cycles=waiting,
                remaining_cycles=remaining,reserved_count=reserved,endpoint_flows=endpoints,
                arrived_remaining=arrived,active_tasks=active,unplaced_arrived=unplaced,
                assigned_arrived=assigned_arrived,contract_pending=contract_pending,
                waiting_count=waiting_count,unfinished_flows=unfinished,live_flows=live)
    env._accel_resource_state=result
    return result
def graph(env,owner):
    st=static(env);key=(owner,tuple(a for a in st['owner_apps'][owner] if env.apps[a].arrival<=env.time))
    if key not in st['layouts']:
        tasks=[t for t in st['owners'][owner] if env.apps[t.app].arrival<=env.time]
        ids={t.id:i for i,t in enumerate(tasks)}
        edges=[(ids[p],ids[t.id]) for t in tasks for p in t.preds]
        outgoing={t.id:[] for t in tasks}
        for t in tasks:
            for p in t.preds:outgoing[p].append(t.id)
        critical={}
        def cp(uid):
            if uid not in critical:critical[uid]=env.tasks[uid].cycles/1e9+max([cp(u) for u in outgoing[uid]] or [0.])
            return critical[uid]
        rows=[]
        for t in tasks:
            rows.append([t.cycles/1e9,t.external_bits/1e6,sum(t.preds.values())/1e6,
                         sum(env.tasks[u].preds[t.id] for u in outgoing[t.id])/1e6,
                         len(t.preds)/10,len(outgoing[t.id])/10,cp(t.id),0.,0.,0.])
        if not rows:rows=[[0.]*10]
        edge_array=np.asarray(edges,dtype=np.int64).reshape(-1,2).T
        edge_data=np.asarray([env.tasks[tasks[v].id].preds[tasks[u].id]/1e6 for u,v in edges],dtype=np.float32)
        st['layouts'][key]=(tasks,ids,np.asarray(rows,dtype=np.float32),edge_array,edge_data)
    tasks,ids,constant,edges,edge_data=st['layouts'][key];x=constant.copy()
    for i,t in enumerate(tasks):
        x[i,7]=max(-10,env.apps[t.app].deadline-env.time)/10
        x[i,8]=STATUS[t.status]/5;x[i,9]=float(t.node is not None)
    return dict(x=x,edges=edges.copy(),ids=ids.copy(),edge_data=edge_data.copy())
