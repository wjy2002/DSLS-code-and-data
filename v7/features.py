import math, time
import numpy as np
from dsls.networks import observation as base_observation
from v6.planner import Planner
from .exact import FastPlanner
from .robust import RobustPlanner
from .forecast import forecast, transfer as orig_transfer, forecast_state
from .risk_native import simulate_batch
from v5.features import correct_output_queue

def fast_transfer(env, src, dst, bits, release):
    if bits <= 0 or src == dst:
        return 0., 0., 0., 0.
    key_t = (env.time, env.radio.phases.tobytes())
    if getattr(env, '_fx_k', None) != key_t:
        env._fx_k = key_t
        env._fx_c = {}
    ck = (src, dst)
    cached = env._fx_c.get(ck)
    dt_cfg = env.c['dt']
    rho = env.c['blockage_correlation']
    bw = env.c['bandwidth'] / env.c['rb']
    if cached is None:
        epoch = int((env.time + 1e-9) / dt_cfg)
        gain = env.radio.gain(src, dst, epoch)
        p1 = env.radio.position(src, env.time)
        p2 = env.radio.position(dst, env.time)
        d = math.hypot(float(p1[0] - p2[0]), float(p1[1] - p2[1]))
        p = min(.99, (env.c.get('irs_blockage', env.c['blockage']) if ('I' in (src, dst)) else env.c['blockage']) * (1. + d / 1000.))
        pair = (src, dst) if src <= dst else (dst, src)
        blocked = env.radio.override.get(pair, env.radio.block_cache.get((pair, epoch), False))
        nominal = 1e-3 * (1. + d) ** -2.2
        used = max(gain, nominal * .25) if blocked else max(gain, 1e-20)
        rate = bw * math.log2(1. + env.c['tx_power'] * used / (env.c['noise_density'] * bw))
        actual_rate = bw * math.log2(1. + env.c['tx_power'] * gain / (env.c['noise_density'] * bw)) if gain > 0 else 0.
        cached = (p, float(blocked), rate, actual_rate, gain > 0, 1. / max(.01, (1. - rho) * (1. - p)))
        env._fx_c[ck] = cached
    p, fblk, rate, actual_rate, has_gain, inv_rec = cached
    future_p = p + (fblk - p) * (rho ** (max(0., release - env.time) / dt_cfg))
    wait = future_p * dt_cfg * inv_rec
    active = bits / max(rate, 1.)
    tx = env.c['tx_power'] * active
    rx = env.c['rx_power'] * active
    if has_gain:
        da = bits / max(actual_rate, 1.)
        if da <= wait + active:
            wait = 0.
            active = da
            tx = env.c['tx_power'] * active
            rx = env.c['rx_power'] * active
    tav = (tx if src.startswith('L') else 0.) + (rx if dst.startswith('L') else 0.)
    return wait + active, tx + rx, tav, wait

def simulate_batch_c_cached(env, task, nodes, mask):
    now = env.time
    key_t = (now, env.radio.phases.tobytes(), tuple(sorted(env.radio.override.items())))
    if getattr(env, '_c_rp_key', None) != key_t:
        pl = RobustPlanner(env)
        node_list = list(env.cpu.keys())
        node_idx = {n: i for i, n in enumerate(node_list)}
        M = len(node_list)
        tid_list = sorted(pl.ts.keys())
        tid_idx = {tid: i for i, tid in enumerate(tid_list)}
        T = len(tid_list)
        app_list = sorted({pl.ts[u].app for u in tid_list})
        app_idx = {aid: i for i, aid in enumerate(app_list)}
        A = len(app_list)
        segs = 3 if pl.c['irs'] else 1
        n_states = 1 << segs
        surv_rows = 80
        link_p = np.zeros(M * M, dtype=np.float64)
        link_blk = np.zeros(M * M, dtype=np.float64)
        link_clr = np.ones(M * M, dtype=np.float64)
        link_act = np.zeros(M * M, dtype=np.float64)
        ps_seg = np.zeros(M * M * 3, dtype=np.float64)
        bs_seg = np.zeros(M * M * 3, dtype=np.float64)
        surv_all = np.zeros(M * M * surv_rows * n_states, dtype=np.float64)
        st_all = np.zeros(M * M * n_states * segs, dtype=np.int64)
        mk_all = np.zeros(M * M * n_states, dtype=np.bool_)
        for i, a in enumerate(node_list):
            for j, b in enumerate(node_list):
                if i == j: continue
                idx = i * M + j
                pl.link(a, b, 1e6, now)
                if (a, b) not in pl.recovery:
                    pl.outage_wait(a, b, now)
                lp, lb, lc, la = pl.links[(a, b)]
                link_p[idx] = lp; link_blk[idx] = lb; link_clr[idx] = lc; link_act[idx] = la
                ps, bs, states, blocked, survival = pl.recovery[(a, b)]
                ps_seg[idx*3 : idx*3 + segs] = ps
                bs_seg[idx*3 : idx*3 + segs] = bs
                surv_all[idx*surv_rows*n_states : (idx+1)*surv_rows*n_states] = survival.ravel()
                st_all[idx*n_states*segs : (idx+1)*n_states*segs] = states.ravel()
                mk_all[idx*n_states : (idx+1)*n_states] = blocked.ravel()
        hz_arr = np.asarray([env.cpu[n].hz for n in node_list], dtype=np.float64)
        is_loc = np.asarray([1 if n.startswith('L') else 0 for n in node_list], dtype=np.int32)
        t_app = np.asarray([app_idx[pl.ts[u].app] for u in tid_list], dtype=np.int32)
        t_owner = np.asarray([node_idx['L' + str(pl.ts[u].owner)] for u in tid_list], dtype=np.int32)
        t_is_virt = np.asarray([1 if pl.ts[u].virtual else 0 for u in tid_list], dtype=np.int32)
        t_rem = np.asarray([pl.remaining[u] for u in tid_list], dtype=np.float64)
        t_ext_bits = np.asarray([pl.ts[u].external_bits for u in tid_list], dtype=np.float64)
        prio = np.asarray([pl.priority(u) for u in tid_list], dtype=np.float64)
        app_dl = np.asarray([env.apps[a].deadline for a in app_list], dtype=np.float64)
        app_arr = np.asarray([env.apps[a].arrival for a in app_list], dtype=np.float64)
        helpers = [n for n in env.cpu if n.startswith('H') and env.participates(n)]
        cpu_dur = np.zeros(T * M, dtype=np.float64)
        cpu_en = np.zeros(T * M, dtype=np.float64)
        cpu_pay = np.zeros(T * M, dtype=np.float64)
        suffix = np.zeros(T * M, dtype=np.float64)
        for i, u in enumerate(tid_list):
            t_u = pl.ts[u]; rem = pl.remaining[u]
            opts_u = [t_u.node] if t_u.node else ['L' + str(t_u.owner), 'B'] + helpers
            for n in opts_u:
                j = node_idx[n]; un = i * M + j; cpu = env.cpu[n]
                cpu_dur[un] = rem / cpu.hz
                cpu_en[un] = pl.c['kappa'] * rem * cpu.hz**2
                cpu_pay[un] = 0. if n.startswith('L') else (t_u.contract['price'] if t_u.contract else env.price) * rem / 1e9
                suffix[un] = pl.suffix(u, n)
        env._c_rp_key = key_t
        env._c_rp_static = (pl, node_list, node_idx, M, tid_list, tid_idx, T, A, segs, n_states, surv_rows,
                            link_p, link_blk, link_clr, link_act, ps_seg, bs_seg, surv_all, st_all, mk_all,
                            hz_arr, is_loc, t_app, t_owner, t_is_virt, t_rem, t_ext_bits, prio, app_dl, app_arr,
                            cpu_dur, cpu_en, cpu_pay, suffix, helpers)

    (pl, node_list, node_idx, M, tid_list, tid_idx, T, A, segs, n_states, surv_rows,
     link_p, link_blk, link_clr, link_act, ps_seg, bs_seg, surv_all, st_all, mk_all,
     hz_arr, is_loc, t_app, t_owner, t_is_virt, t_rem, t_ext_bits, prio, app_dl, app_arr,
     cpu_dur, cpu_en, cpu_pay, suffix, helpers) = env._c_rp_static

    pl.initial = None; pl.initial_ready = None
    f0_d, a0_d, av0_d, p0_d, s0_d, b_comp, b_tav, b_pay = pl.initial_state()
    d0_d, _ = pl.initial_ready
    f0 = np.zeros(T, dtype=np.float64); a0 = np.full(T, -1, dtype=np.int32); deg0 = np.full(T, -1, dtype=np.int32)
    for i, uid in enumerate(tid_list):
        if uid in f0_d: f0[i] = f0_d[uid]
        if uid in a0_d: a0[i] = node_idx[a0_d[uid]]
        if uid in d0_d: deg0[i] = d0_d[uid]
    av0 = np.asarray([av0_d[n] for n in node_list], dtype=np.float64)
    s_ptr = [0]; s_lo = []; s_hi = []
    for n in node_list:
        for lo, hi in s0_d[n]:
            s_lo.append(lo); s_hi.append(hi)
        s_ptr.append(len(s_lo))

    t_ext_rem = np.zeros(T, dtype=np.float64)
    pred_ptr = [0]; pred_idx = []; pred_bits = []; pred_rem = []
    child_ptr = [0]; child_idx = []; opt_ptr = [0]; opt_idx = []
    for i, u in enumerate(tid_list):
        t = pl.ts[u]
        if 'external' in t.inputs:
            t_ext_rem[i] = -1.0
        else:
            f = env.flows.get(u + '<-external')
            if f is not None and f.finished is None: t_ext_rem[i] = f.remaining
        for p, b in t.preds.items():
            pred_idx.append(tid_idx[p]); pred_bits.append(b)
            if p in t.inputs:
                pred_rem.append(-1.0)
            else:
                f = env.flows.get(u + '<-' + p)
                pred_rem.append(f.remaining if (f is not None and f.finished is None) else 0.0)
        pred_ptr.append(len(pred_idx))
        for v, _ in pl.children[u]:
            if v in p0_d: child_idx.append(tid_idx[v])
        child_ptr.append(len(child_idx))
        opts_u = [t.node] if t.node else ['L' + str(t.owner), 'B'] + helpers
        for n in opts_u:
            opt_idx.append(node_idx[n])
        opt_ptr.append(len(opt_idx))

    cand_nodes = np.asarray([node_idx[n] for n in nodes], dtype=np.int32)
    mask_arr = np.asarray(mask, dtype=np.bool_)
    return simulate_batch(
        cand_nodes, mask_arr,
        tid_idx[task.id], T, M, A, 1 if pl.c.get('insertion_schedule', False) else 0, segs, n_states, surv_rows,
        float(now), float(pl.c['dt']), float(pl.c['blockage_correlation']),
        float(pl.c.get('risk_quantile', .8)), float(pl.c.get('risk_mean_weight', .3)), float(pl.c.get('tail_quantile', .8)),
        float(pl.c['tx_power']), float(pl.c['rx_power']), float(pl.c['kappa']),
        float(pl.c['reward_energy']), float(pl.c['reward_payment']), float(pl.c['deadline_penalty']),
        float(pl.c['deadline']), float(pl.c['grace']), float(pl.c.get('battery_bias', 0.)),
        f0, a0, av0, deg0, np.asarray(s_ptr, dtype=np.int32), np.asarray(s_lo, dtype=np.float64), np.asarray(s_hi, dtype=np.float64), float(b_comp), float(b_tav), float(b_pay),
        t_app, t_owner, t_is_virt, t_rem, t_ext_bits, t_ext_rem,
        np.asarray(pred_ptr, dtype=np.int32), np.asarray(pred_idx, dtype=np.int32), np.asarray(pred_bits, dtype=np.float64), np.asarray(pred_rem, dtype=np.float64),
        np.asarray(child_ptr, dtype=np.int32), np.asarray(child_idx, dtype=np.int32),
        np.asarray(opt_ptr, dtype=np.int32), np.asarray(opt_idx, dtype=np.int32),
        cpu_dur, cpu_en, cpu_pay, suffix, prio, app_dl, app_arr, hz_arr, is_loc,
        link_p, link_blk, link_clr, link_act, ps_seg, bs_seg, surv_all, st_all, mk_all, tid_list
    )

def lightweight(env, t, nodes):
    ts = [env.tasks[u] for u in env.apps[t.app].tasks]
    by = {x.id: x for x in ts}
    children = {u: [] for u in by}
    for u, x in by.items():
        for p, b in x.preds.items(): children[p].append((u, b))
    fast = max(cpu.hz for cpu in env.cpu.values())
    cp = {}
    def tail(u):
        if u not in cp: cp[u] = max([max(0, by[v].cycles - by[v].executed) / fast + tail(v) for v, b in children[u]] or [0.])
        return cp[u]
    arrivals = []
    for n in nodes:
        inputs = []
        if t.external_bits: inputs.append(('L' + str(t.owner), t.external_bits))
        inputs.extend((by[p].node, b) for p, b in t.preds.items())
        ds = [fast_transfer(env, src, n, b, env.time)[0] for src, b in inputs if src is not None and b > 0]
        arrivals.append(max(ds or [0.]))
    return np.asarray([[tail(t.id), max(-10., env.apps[t.app].deadline - env.time - tail(t.id)), arrivals[i], sum(t.preds.values()) / 1e6] for i, n in enumerate(nodes)], dtype=np.float32)

def observation(env, owner, task=None):
    start = time.perf_counter()
    o = base_observation(env, owner, task)
    if task is not None:
        nodes = o['nodes']
        shared = forecast_state(env, task)
        o['extra'] = np.stack([forecast(env, task, n, shared) for n in nodes])
        correct_output_queue(o, env.c)
        kind = env.c.get('v7_variant')
        if kind in ('G_tailrisk', 'H_tailcost', 'I_jointenergy'):
            o['plan'] = simulate_batch_c_cached(env, task, nodes, o['mask'])
        else:
            planner = (Planner if kind in ('A_exactV6', 'C_gather') else FastPlanner)(env)
            o['plan'] = np.stack([planner.simulate(task, n) if o['mask'][i] else np.zeros(18, dtype=np.float32) for i, n in enumerate(nodes)])
        o['dag'] = lightweight(env, task, nodes)
        horizon = env.apps[task.app].deadline - env.time
        o['dag_finish'] = o['placement'][:, 5] + o['placement'][:, 6] + o['dag'][:, 2] + o['dag'][:, 0]
        o['dag_slack'] = horizon - o['dag_finish']
    env._v7_feature_seconds = getattr(env, '_v7_feature_seconds', 0.) + time.perf_counter() - start
    return o

