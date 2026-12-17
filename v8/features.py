import time
import numpy as np
from dsls.accel_index import resources as accel_resources, static as accel_static, STATUS
from dsls.networks import observation as orig_observation
from v7.features import simulate_batch_c_cached, lightweight

def enriched_graph(env, owner):
    """Cached DAG topology + dynamic predecessor placement context (14 dims)."""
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
        n_preds = len(t.preds)
        if n_preds > 0:
            unfin = 0; n_loc = 0; n_bs = 0; n_hev = 0
            for pid in t.preds:
                pt = env.tasks[pid]
                if pt.status != 'done':
                    unfin += 1
                if pt.node is not None:
                    if pt.node.startswith('L'):
                        n_loc += 1
                    elif pt.node == 'B':
                        n_bs += 1
                    elif pt.node.startswith('H'):
                        n_hev += 1
            x[i, 10] = unfin / n_preds
            x[i, 11] = n_loc / n_preds
            x[i, 12] = n_bs / n_preds
            x[i, 13] = n_hev / n_preds
    return dict(x=x, edges=edges.copy(), ids=ids.copy(), edge_data=edge_data.copy())

def observation(env, owner, task=None):
    t0 = time.perf_counter()
    g = enriched_graph(env, owner)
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

def leader_state(env, entropy=0.):
    from v7.refinement import contract_state
    base = contract_state(env, entropy)
    r = accel_resources(env)
    loc_loads = [r['remaining_cycles'][n] / env.cpu[n].hz for n in env.cpu if n.startswith('L')]
    bs_load = r['remaining_cycles']['B'] / env.cpu['B'].hz
    hev_loads = [r['remaining_cycles'][n] / env.cpu[n].hz for n in env.cpu if n.startswith('H')]
    slacks = [a.deadline - env.time for a in env.apps.values() if a.arrival <= env.time and a.terminal is None]
    min_slack = (min(slacks) / max(env.c['deadline'], 1e-6)) if slacks else 1.0
    ep = int((env.time + 1e-9) / env.c['dt'])
    live = r['live_flows']
    blk_frac = (sum(1 for f in live if env.radio.gain(f.src, f.dst, ep) <= 0) / max(1, len(live)))
    active_apps = sum(1 for a in env.apps.values() if a.arrival <= env.time and a.terminal is None) / 30.0
    # Explicit coherent IRS angle ratio [-1, 1] per group from already-computed coefficients
    g = env.c['irs_groups']
    re = base[-2*g:-g]; im = base[-g:]
    angles = np.arctan2(-im, re) / np.pi
    extra = np.asarray([
        max(loc_loads) / 5.0 if loc_loads else 0.,
        bs_load / 5.0,
        min(hev_loads) / 5.0 if hev_loads else 0.,
        np.clip(min_slack, -2., 2.),
        blk_frac,
        active_apps,
    ], dtype=np.float32)
    return np.r_[base, extra, angles.astype(np.float32)].astype(np.float32)
