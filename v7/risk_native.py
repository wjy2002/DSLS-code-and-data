"""Stage3 native C arithmetic kernel with exact pure-Python fallback for Windows/no-compiler hosts."""
from __future__ import annotations

import heapq
import math
import sys
from pathlib import Path
import numpy as np

_NATIVE = Path(__file__).resolve().parents[1] / "native"
if str(_NATIVE) not in sys.path:
    sys.path.insert(0, str(_NATIVE))

try:
    from _dsls_risk_core import risk, simulate_batch  # type: ignore[import-not-found]
    USING_NATIVE_C = True
except ImportError:
    USING_NATIVE_C = False

    def risk(surv, ps, bs, states, blocked, factor, dt, quantile):
        """Exact NumPy equivalent of native risk_core.c:risk."""
        q = ps + (bs - ps) * factor
        prob = np.prod(np.where(states, q, 1.0 - q), axis=1) * blocked
        m = surv @ prob
        rows = m.shape[0]
        end = rows
        for i in range(rows):
            if m[i] < 1e-7:
                end = i + 1
                break
        cut = m[:end]
        expectation = float(np.sum(cut)) * dt
        high = int(np.sum(cut > (1.0 - quantile)))
        qv = float(high) * dt
        v = 0.3 * expectation
        return qv if qv > v else v

    def _outage_wait_py(surv_slice, ps_seg_slice, bs_seg_slice, st_slice, mk_slice, segs, factor, dt, quantile):
        q = ps_seg_slice[:segs] + (bs_seg_slice[:segs] - ps_seg_slice[:segs]) * factor
        st_2d = st_slice.reshape(-1, segs)
        prob = np.prod(np.where(st_2d, q[None, :], 1.0 - q[None, :]), axis=1) * mk_slice
        m = surv_slice @ prob
        expectation = 0.0
        high = 0
        threshold = 1.0 - quantile
        for val in m:
            expectation += float(val)
            if val > threshold:
                high += 1
            if val < 1e-7:
                break
        qv = float(high) * dt
        v = 0.3 * expectation * dt
        return qv if qv > v else v

    def simulate_batch(
        cand_nodes, mask,
        target_u, T, M, A, ins_sched, segs, n_states, surv_rows,
        now, dt_cfg, rho, risk_q, risk_mw, tail_q,
        tx_pow, rx_pow, kappa, rew_e, rew_p, dl_pen, dl_cfg, grace_cfg, bat_bias,
        f0, a0, av0, deg0, s_ptr, s_lo0, s_hi0, b_comp, b_tav, b_pay,
        t_app, t_owner, t_is_virt, t_rem, t_ext_bits, t_ext_rem,
        pred_ptr, pred_idx, pred_bits, pred_rem,
        child_ptr, child_idx,
        opt_ptr, opt_idx,
        cpu_dur, cpu_en, cpu_pay, suffix, prio, app_dl, app_arr, hz, is_local,
        link_p, link_blk, link_clr, link_act, ps_seg, bs_seg, surv_all, st_all, mk_all, tids_list,
    ):
        """Exact Python/NumPy translation of native/risk_core.c:simulate_batch."""
        n_cands = int(cand_nodes.shape[0])
        out = np.zeros((n_cands, 18), dtype=np.float32)
        target_app = int(t_app[target_u])

        for ci in range(n_cands):
            if not bool(mask[ci]):
                continue
            forced = int(cand_nodes[ci])
            finish = f0.copy()
            assign = a0.copy()
            degree = deg0.copy()
            avail = av0.copy()
            wire_avail = np.full(M, now, dtype=np.float64)
            slots = [
                list(zip(s_lo0[s_ptr[m] : s_ptr[m + 1]].tolist(), s_hi0[s_ptr[m] : s_ptr[m + 1]].tolist()))
                for m in range(M)
            ]

            heap = []
            for u in range(T):
                if deg0[u] == 0:
                    heapq.heappush(heap, (float(app_dl[t_app[u]] - prio[u]), float(-prio[u]), tids_list[u], u))

            compute = float(b_comp)
            wire = 0.0
            tav = float(b_tav)
            pay = float(b_pay)
            cut = 0.0
            own_comp = own_wire = own_tav = own_pay = 0.0
            first_finish = now
            peak_wait = 0.0
            blocked_count = 0

            while heap:
                _, _, _, u = heapq.heappop(heap)
                opts = [forced] if u == target_u else opt_idx[opt_ptr[u] : opt_ptr[u + 1]].tolist()
                inps = []
                if t_ext_bits[u] > 0.0 and t_ext_rem[u] >= 0.0:
                    inps.append((now, int(t_owner[u]), float(t_ext_rem[u] if t_ext_rem[u] > 0.0 else t_ext_bits[u])))
                for pi in range(int(pred_ptr[u]), int(pred_ptr[u + 1])):
                    if pred_rem[pi] < 0.0:
                        continue
                    p = int(pred_idx[pi])
                    rel = float(finish[p]) if finish[p] > now else now
                    b = float(pred_rem[pi] if pred_rem[pi] > 0.0 else pred_bits[pi])
                    inps.append((rel, int(assign[p]), b))
                inps.sort(key=lambda item: (item[0], item[1]))

                best_sc = 1e300
                best_sec = 1e300
                best_te = best_end = best_en = best_ce = best_pay = best_cut = best_wait = best_dur = 0.0
                best_n = -1
                best_bc = 0
                best_wt = None

                for n in opts:
                    arrival = now
                    te = 0.0
                    ce = 0.0
                    mbytes = 0.0
                    bcount = 0
                    wire_trial = wire_avail.copy()
                    for rel, src, b in inps:
                        if src != n and b > 0.0:
                            wa = float(wire_trial[src])
                            wb = float(wire_trial[n])
                            if arrival > rel:
                                rel = arrival
                            if wa > rel:
                                rel = wa
                            if wb > rel:
                                rel = wb
                            idx = src * M + n
                            p = float(link_p[idx])
                            blk = float(link_blk[idx])
                            clr = float(link_clr[idx])
                            act = float(link_act[idx])
                            h_rel = (rel - now if rel > now else 0.0) / dt_cfg
                            factor = rho ** h_rel
                            fp = p + (blk - p) * factor
                            rec = max(0.001, (1.0 - rho) * (1.0 - p))
                            qv = 0.0 if fp <= 1.0 - risk_q else dt_cfg * math.ceil(math.log((1.0 - risk_q) / max(fp, 1e-9)) / math.log(1.0 - rec))
                            wait = max(qv, fp * dt_cfg / rec * risk_mw)
                            active = b / max(clr, 1.0)
                            if act > 0.0 and rel - now < dt_cfg and b / act <= wait + active:
                                wait = 0.0
                                active = b / act
                            en_l = active * (tx_pow + rx_pow)
                            et_l = active * ((tx_pow if is_local[src] else 0.0) + (rx_pow if is_local[n] else 0.0))
                            if not (act > 0.0 and rel - now < dt_cfg and b / act < dt_cfg):
                                s_off = idx * surv_rows * n_states
                                st_off = idx * n_states * segs
                                mk_off = idx * n_states
                                wait = _outage_wait_py(
                                    surv_all[s_off : s_off + surv_rows * n_states].reshape(surv_rows, n_states),
                                    ps_seg[idx * 3 : idx * 3 + 3],
                                    bs_seg[idx * 3 : idx * 3 + 3],
                                    st_all[st_off : st_off + n_states * segs],
                                    mk_all[mk_off : mk_off + n_states],
                                    segs,
                                    factor,
                                    dt_cfg,
                                    tail_q,
                                )
                            arrival = rel + active + wait
                            wire_trial[src] = arrival
                            wire_trial[n] = arrival
                            ce += en_l
                            te += et_l
                            if wait > dt_cfg:
                                bcount += 1
                            mbytes += b / 1e6
                        else:
                            if rel > arrival:
                                arrival = rel

                    un_idx = u * M + n
                    dur = float(cpu_dur[un_idx])
                    en = float(cpu_en[un_idx])
                    payment = float(cpu_pay[un_idx])
                    start = arrival
                    if ins_sched:
                        for slo, shi in slots[n]:
                            if start + dur <= slo + 1e-9:
                                break
                            if start < shi - 1e-9:
                                start = shi
                    else:
                        if avail[n] > start:
                            start = float(avail[n])
                    end = start + dur
                    if is_local[n]:
                        te += en
                    bound = end + float(suffix[un_idx])
                    x = max(-60.0, min(60.0, (float(app_dl[t_app[u]]) - bound) / 0.15))
                    rk = 1.0 / (1.0 + math.exp(x))
                    sc = bound + payment + rew_e * te + dl_pen * rk + bat_bias * te
                    sec = en + ce
                    if best_n < 0 or sc < best_sc or (sc == best_sc and sec < best_sec):
                        best_sc = sc
                        best_sec = sec
                        best_te = te
                        best_n = n
                        best_end = end
                        best_dur = dur
                        best_en = en
                        best_ce = ce
                        best_pay = payment
                        best_cut = mbytes
                        best_wait = start - arrival
                        best_bc = bcount
                        best_wt = wire_trial

                wire_avail = best_wt
                finish[u] = best_end
                assign[u] = best_n
                if ins_sched:
                    new_slot = (best_end - best_dur, best_end)
                    sl = slots[best_n]
                    pos = len(sl)
                    while pos > 0 and sl[pos - 1] > new_slot:
                        pos -= 1
                    sl.insert(pos, new_slot)
                if best_end > avail[best_n]:
                    avail[best_n] = best_end
                compute += best_en
                wire += best_ce
                tav += best_te
                pay += best_pay
                cut += best_cut
                if best_wait > peak_wait:
                    peak_wait = best_wait
                blocked_count += best_bc

                for ci2 in range(int(child_ptr[u]), int(child_ptr[u + 1])):
                    v = int(child_idx[ci2])
                    degree[v] -= 1
                    if degree[v] == 0:
                        heapq.heappush(heap, (float(app_dl[t_app[v]] - prio[v]), float(-prio[v]), tids_list[v], v))

                if t_app[u] == target_app:
                    own_comp += best_en
                    own_wire += best_ce
                    own_tav += best_te
                    own_pay += best_pay
                if u == target_u:
                    first_finish = best_end

            app_max_fin = np.full(A, -1e300, dtype=np.float64)
            for u in range(T):
                a = int(t_app[u])
                if finish[u] > app_max_fin[a]:
                    app_max_fin[a] = finish[u]

            cost = rew_e * tav + rew_p * pay + bat_bias * tav
            own_resp = 0.0
            for a in range(A):
                r = float(app_max_fin[a] - app_arr[a])
                r_cap = min(r, dl_cfg + grace_cfg)
                x = max(-60.0, min(60.0, (dl_cfg - r) / 0.15))
                rk = 1.0 / (1.0 + math.exp(x))
                cost += r_cap + dl_pen * rk
                if a == target_app:
                    own_resp = r
            slack = dl_cfg - own_resp
            x_own = max(-60.0, min(60.0, slack / 0.15))
            own_risk = 1.0 / (1.0 + math.exp(x_own))

            out[ci, 0] = np.float32(cost)
            out[ci, 1] = np.float32(own_resp)
            out[ci, 2] = np.float32(slack)
            out[ci, 3] = np.float32(own_risk)
            out[ci, 4] = np.float32(compute + wire)
            out[ci, 5] = np.float32(tav)
            out[ci, 6] = np.float32(pay)
            out[ci, 7] = np.float32(own_comp)
            out[ci, 8] = np.float32(own_wire)
            out[ci, 9] = np.float32(own_tav)
            out[ci, 10] = np.float32(own_pay)
            out[ci, 11] = np.float32(cut)
            out[ci, 12] = np.float32(peak_wait)
            out[ci, 13] = np.float32(first_finish - now)
            out[ci, 14] = np.float32(suffix[target_u * M + forced])
            out[ci, 15] = np.float32(blocked_count)
            out[ci, 16] = np.float32(A)
            out[ci, 17] = np.float32(hz[forced] / 1e9)
        return out
