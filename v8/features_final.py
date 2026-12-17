import time
import numpy as np
from dsls.accel_index import resources as accel_resources, static as accel_static, STATUS
from v7.features import simulate_batch_c_cached, lightweight
from .features import leader_state

def enriched_graph_local(env, owner):
    """DAG topology with strictly node-local self features (14 dims); neighbor info via GNN."""
    st = accel_static(env)
    key = (owner, tuple(a for a in st['owner_apps'][owner] if env.apps[a].arrival <= env.time))
    if key not in st['layouts']:
        tasks = [t for t in st['owners'][owner] if env.apps[t.app].arrival <= env.time]
        ids = {t.id: i for i, t in enumerate(tasks)}
        edges = [(ids[p], ids[t.id]) for t in tasks for p in t.preds]
        outgoing = {t.id: [] for t in tasks}
        for t in tasks:
            for p in t.preds:
                outgoing[p].append(t.id)
        critical = {}
        def cp(uid):
            if uid not in critical:
                critical[uid] = env.tasks[uid].cycles / 1e9 + max([cp(u) for u in outgoing[uid]] or [0.])
            return critical[uid]
        rows = []
        for t in tasks:
            rows.append([
                t.cycles / 1e9,
                t.external_bits / 1e6,
                sum(t.preds.values()) / 1e6,
                sum(env.tasks[u].preds[t.id] for u in outgoing[t.id]) / 1e6,
                len(t.preds) / 10.,
                len(outgoing[t.id]) / 10.,
                cp(t.id),
                0., 0., 0.,
                0., 0., 0., 0.,
            ])
        if not rows:
            rows = [[0.] * 14]
        edge_array = np.asarray(edges, dtype=np.int64).reshape(-1, 2).T
        edge_data = np.asarray([env.tasks[tasks[v].id].preds[tasks[u].id] / 1e6 for u, v in edges], dtype=np.float32)
        st['layouts'][key] = (tasks, ids, np.asarray(rows, dtype=np.float32), edge_array, edge_data)
    tasks, ids, constant, edges, edge_data = st['layouts'][key]
    x = constant.copy()
    dl_cfg = max(env.c['deadline'], 1e-6)
    for i, t in enumerate(tasks):
        x[i, 7] = max(-10., env.apps[t.app].deadline - env.time) / dl_cfg
        x[i, 8] = STATUS[t.status] / 5.
        x[i, 9] = float(t.node is not None)
        if t.node is not None:
            if t.node.startswith('L'):
                x[i, 10] = 1.0
            elif t.node == 'B':
                x[i, 11] = 1.0
            elif t.node.startswith('H'):
                x[i, 12] = 1.0
        x[i, 13] = max(0.0, t.cycles - t.executed) / max(t.cycles, 1.0)
    return dict(x=x, edges=edges.copy(), ids=ids.copy(), edge_data=edge_data.copy())

def observation(env, owner, task=None):
    t0 = time.perf_counter()
    g = enriched_graph_local(env, owner)
    g['resource'] = env.leader_state()
    r = accel_resources(env)
    g['global_load'] = np.asarray([r['remaining_cycles'][n] / env.cpu[n].hz for n in env.cpu], dtype=np.float32)
    g['global_summary'] = np.asarray([
        g['global_load'].mean(),
        g['global_load'].max(),
        r['waiting_count'] / 10.,
        sum(f.remaining for f in r['unfinished_flows']) / 1e7,
    ], dtype=np.float32)
    if task is not None:
        nodes, c, mask = env.candidates(task)
        p = env.placement_features(task, nodes)
        if not env.c.get('dependency_features', True):
            p[:, [7, 8, 9, 10, 11]] = 0
        if not env.c.get('commitment_features', True):
            p[:, [2, 3, 4, 5, 13]] = 0
        plan = simulate_batch_c_cached(env, task, nodes, mask)
        dag = lightweight(env, task, nodes)
        horizon = env.apps[task.app].deadline - env.time
        dag_finish = p[:, 5] + p[:, 6] + dag[:, 2] + dag[:, 0]
        dag_slack = horizon - dag_finish
        g.update(
            index=g['ids'][task.id],
            candidates=c,
            mask=mask,
            nodes=nodes,
            placement=p,
            plan=plan,
            dag=dag,
            dag_finish=dag_finish,
            dag_slack=dag_slack,
        )
    env._v7_feature_seconds = getattr(env, '_v7_feature_seconds', 0.) + time.perf_counter() - t0
    return g
