#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>

static PyObject *risk(PyObject *self, PyObject *args) {
    PyArrayObject *surv, *ps, *bs, *states, *blocked;
    double factor, dt, quantile;
    if (!PyArg_ParseTuple(args, "O!O!O!O!O!ddd", &PyArray_Type, &surv, &PyArray_Type, &ps, &PyArray_Type, &bs, &PyArray_Type, &states, &PyArray_Type, &blocked, &factor, &dt, &quantile)) return NULL;
    npy_intp count = PyArray_DIM(states, 0), segments = PyArray_DIM(states, 1), shape[1] = {count};
    PyArrayObject *prob = (PyArrayObject*)PyArray_SimpleNew(1, shape, NPY_DOUBLE);
    if (!prob) return NULL;
    double *out = PyArray_DATA(prob), *p = PyArray_DATA(ps), *b = PyArray_DATA(bs), q[3];
    npy_int64 *st = PyArray_DATA(states); npy_bool *mask = PyArray_DATA(blocked);
    for (npy_intp j = 0; j < segments; j++) q[j] = p[j] + (b[j] - p[j]) * factor;
    for (npy_intp i = 0; i < count; i++) {
        double v = 1.;
        for (npy_intp j = 0; j < segments; j++) v *= st[i * segments + j] ? q[j] : 1. - q[j];
        out[i] = v * mask[i];
    }
    PyArrayObject *m = (PyArrayObject*)PyNumber_MatrixMultiply((PyObject*)surv, (PyObject*)prob);
    Py_DECREF(prob); if (!m) return NULL;
    npy_intp rows = PyArray_DIM(m, 0), end = rows; double *a = PyArray_DATA(m);
    for (npy_intp i = 0; i < rows; i++) { if (a[i] < 1e-7) { end = i + 1; break; } }
    PyObject *stop = PyLong_FromSsize_t(end); PyObject *slice = PySlice_New(Py_None, stop, Py_None); Py_DECREF(stop);
    if (!slice) { Py_DECREF(m); return NULL; }
    PyArrayObject *cut = (PyArrayObject*)PyObject_GetItem((PyObject*)m, slice); Py_DECREF(slice);
    if (!cut) { Py_DECREF(m); return NULL; }
    PyObject *sum = PyArray_Sum(cut, 0, NPY_DOUBLE, NULL);
    Py_DECREF(cut); if (!sum) { Py_DECREF(m); return NULL; }
    double expectation = PyFloat_AsDouble(sum) * dt; Py_DECREF(sum);
    npy_intp high = 0; double threshold = 1. - quantile;
    for (npy_intp i = 0; i < end; i++) high += a[i] > threshold;
    double qv = (double)high * dt, v = .3 * expectation;
    Py_DECREF(m); return PyFloat_FromDouble(qv > v ? qv : v);
}

static double outage_wait_c(
    const double *surv, npy_intp rows, npy_intp count,
    const double *p, const double *b, const npy_int64 *st, const npy_bool *mask, npy_intp segments,
    double factor, double dt, double quantile
) {
    double q[3];
    for (npy_intp j = 0; j < segments; j++) q[j] = p[j] + (b[j] - p[j]) * factor;
    double prob[8];
    for (npy_intp i = 0; i < count; i++) {
        double v = 1.;
        for (npy_intp j = 0; j < segments; j++) v *= st[i * segments + j] ? q[j] : 1. - q[j];
        prob[i] = v * mask[i];
    }
    double expectation = 0.;
    npy_intp high = 0;
    double threshold = 1. - quantile;
    for (npy_intp r = 0; r < rows; r++) {
        double val = 0.;
        const double *srow = surv + r * count;
        for (npy_intp i = 0; i < count; i++) val += srow[i] * prob[i];
        expectation += val;
        if (val > threshold) high++;
        if (val < 1e-7) break;
    }
    double qv = (double)high * dt;
    double v = 0.3 * expectation * dt;
    return qv > v ? qv : v;
}

typedef struct {
    double k1, k2;
    int u;
} HeapItem;

static inline int heap_less(HeapItem a, HeapItem b, const char *const *tids) {
    if (a.k1 != b.k1) return a.k1 < b.k1;
    if (a.k2 != b.k2) return a.k2 < b.k2;
    return strcmp(tids[a.u], tids[b.u]) < 0;
}

static PyObject *simulate_batch(PyObject *self, PyObject *args) {
    PyArrayObject *cand_nodes_arr, *mask_arr;
    int target_u, T, M, A, ins_sched, segs, n_states, surv_rows;
    double now, dt_cfg, rho, risk_q, risk_mw, tail_q, tx_pow, rx_pow, kappa, rew_e, rew_p, dl_pen, dl_cfg, grace_cfg, bat_bias;
    PyArrayObject *f0_arr, *a0_arr, *av0_arr, *deg0_arr, *s_ptr_arr, *s_lo_arr, *s_hi_arr;
    double b_comp, b_tav, b_pay;
    PyArrayObject *t_app_arr, *t_owner_arr, *t_is_virt_arr, *t_rem_arr, *t_ext_bits_arr, *t_ext_rem_arr;
    PyArrayObject *pred_ptr_arr, *pred_idx_arr, *pred_bits_arr, *pred_rem_arr;
    PyArrayObject *child_ptr_arr, *child_idx_arr;
    PyArrayObject *opt_ptr_arr, *opt_idx_arr;
    PyArrayObject *cpu_dur_arr, *cpu_en_arr, *cpu_pay_arr, *suffix_arr, *prio_arr, *app_dl_arr, *app_arr_arr;
    PyArrayObject *hz_arr, *is_local_arr;
    PyArrayObject *link_p_arr, *link_blk_arr, *link_clr_arr, *link_act_arr;
    PyArrayObject *ps_seg_arr, *bs_seg_arr, *surv_arr, *st_arr, *mk_arr;
    PyObject *tids_list;

    if (!PyArg_ParseTuple(
        args,
        "O!O!iiiiiiiidddddddddddddddO!O!O!O!O!O!O!dddO!O!O!O!O!O!O!O!O!O!O!O!O!O!O!O!O!O!O!O!O!O!O!O!O!O!O!O!O!O!O!O!O",
        &PyArray_Type, &cand_nodes_arr, &PyArray_Type, &mask_arr,
        &target_u, &T, &M, &A, &ins_sched, &segs, &n_states, &surv_rows,
        &now, &dt_cfg, &rho, &risk_q, &risk_mw, &tail_q, &tx_pow, &rx_pow, &kappa, &rew_e, &rew_p, &dl_pen, &dl_cfg, &grace_cfg, &bat_bias,
        &PyArray_Type, &f0_arr, &PyArray_Type, &a0_arr, &PyArray_Type, &av0_arr, &PyArray_Type, &deg0_arr,
        &PyArray_Type, &s_ptr_arr, &PyArray_Type, &s_lo_arr, &PyArray_Type, &s_hi_arr,
        &b_comp, &b_tav, &b_pay,
        &PyArray_Type, &t_app_arr, &PyArray_Type, &t_owner_arr, &PyArray_Type, &t_is_virt_arr, &PyArray_Type, &t_rem_arr, &PyArray_Type, &t_ext_bits_arr, &PyArray_Type, &t_ext_rem_arr,
        &PyArray_Type, &pred_ptr_arr, &PyArray_Type, &pred_idx_arr, &PyArray_Type, &pred_bits_arr, &PyArray_Type, &pred_rem_arr,
        &PyArray_Type, &child_ptr_arr, &PyArray_Type, &child_idx_arr,
        &PyArray_Type, &opt_ptr_arr, &PyArray_Type, &opt_idx_arr,
        &PyArray_Type, &cpu_dur_arr, &PyArray_Type, &cpu_en_arr, &PyArray_Type, &cpu_pay_arr, &PyArray_Type, &suffix_arr,
        &PyArray_Type, &prio_arr, &PyArray_Type, &app_dl_arr, &PyArray_Type, &app_arr_arr,
        &PyArray_Type, &hz_arr, &PyArray_Type, &is_local_arr,
        &PyArray_Type, &link_p_arr, &PyArray_Type, &link_blk_arr, &PyArray_Type, &link_clr_arr, &PyArray_Type, &link_act_arr,
        &PyArray_Type, &ps_seg_arr, &PyArray_Type, &bs_seg_arr, &PyArray_Type, &surv_arr, &PyArray_Type, &st_arr, &PyArray_Type, &mk_arr,
        &tids_list
    )) return NULL;

    npy_intp n_cands = PyArray_DIM(cand_nodes_arr, 0);
    npy_intp out_shape[2] = {n_cands, 18};
    PyArrayObject *out_arr = (PyArrayObject*)PyArray_ZEROS(2, out_shape, NPY_FLOAT32, 0);
    if (!out_arr) return NULL;
    float *out = PyArray_DATA(out_arr);

    const int *cand_nodes = PyArray_DATA(cand_nodes_arr);
    const npy_bool *mask = PyArray_DATA(mask_arr);
    const double *f0 = PyArray_DATA(f0_arr), *av0 = PyArray_DATA(av0_arr);
    const int *a0 = PyArray_DATA(a0_arr), *deg0 = PyArray_DATA(deg0_arr);
    const int *s_ptr = PyArray_DATA(s_ptr_arr);
    const double *s_lo0 = PyArray_DATA(s_lo_arr), *s_hi0 = PyArray_DATA(s_hi_arr);
    const int *t_app = PyArray_DATA(t_app_arr), *t_owner = PyArray_DATA(t_owner_arr);
    const double *t_rem = PyArray_DATA(t_rem_arr), *t_ext_bits = PyArray_DATA(t_ext_bits_arr), *t_ext_rem = PyArray_DATA(t_ext_rem_arr);
    const int *pred_ptr = PyArray_DATA(pred_ptr_arr), *pred_idx = PyArray_DATA(pred_idx_arr);
    const double *pred_bits = PyArray_DATA(pred_bits_arr), *pred_rem = PyArray_DATA(pred_rem_arr);
    const int *child_ptr = PyArray_DATA(child_ptr_arr), *child_idx = PyArray_DATA(child_idx_arr);
    const int *opt_ptr = PyArray_DATA(opt_ptr_arr), *opt_idx = PyArray_DATA(opt_idx_arr);
    const double *cpu_dur = PyArray_DATA(cpu_dur_arr), *cpu_en = PyArray_DATA(cpu_en_arr), *cpu_pay = PyArray_DATA(cpu_pay_arr);
    const double *suffix = PyArray_DATA(suffix_arr), *prio = PyArray_DATA(prio_arr);
    const double *app_dl = PyArray_DATA(app_dl_arr), *app_arr = PyArray_DATA(app_arr_arr);
    const double *hz = PyArray_DATA(hz_arr);
    const int *is_local = PyArray_DATA(is_local_arr);
    const double *link_p = PyArray_DATA(link_p_arr), *link_blk = PyArray_DATA(link_blk_arr), *link_clr = PyArray_DATA(link_clr_arr), *link_act = PyArray_DATA(link_act_arr);
    const double *ps_seg = PyArray_DATA(ps_seg_arr), *bs_seg = PyArray_DATA(bs_seg_arr), *surv_all = PyArray_DATA(surv_arr);
    const npy_int64 *st_all = PyArray_DATA(st_arr);
    const npy_bool *mk_all = PyArray_DATA(mk_arr);

    const char **tids = (const char**)malloc(sizeof(char*) * T);
    for (int i = 0; i < T; i++) tids[i] = PyUnicode_AsUTF8(PyList_GetItem(tids_list, i));

    double *finish = (double*)malloc(sizeof(double) * T);
    int *assign = (int*)malloc(sizeof(int) * T);
    int *degree = (int*)malloc(sizeof(int) * T);
    double *avail = (double*)malloc(sizeof(double) * M);
    double *wire_avail = (double*)malloc(sizeof(double) * M);
    double *wire_trial = (double*)malloc(sizeof(double) * M);
    double *app_max_fin = (double*)malloc(sizeof(double) * A);
    HeapItem *heap = (HeapItem*)malloc(sizeof(HeapItem) * (T + 4));

    int max_slots = T + 16;
    int *slot_cnt = (int*)malloc(sizeof(int) * M);
    double *slot_lo = (double*)malloc(sizeof(double) * M * max_slots);
    double *slot_hi = (double*)malloc(sizeof(double) * M * max_slots);

    int target_app = t_app[target_u];

    for (npy_intp ci = 0; ci < n_cands; ci++) {
        if (!mask[ci]) continue;
        int forced = cand_nodes[ci];
        memcpy(finish, f0, sizeof(double) * T);
        memcpy(assign, a0, sizeof(int) * T);
        memcpy(degree, deg0, sizeof(int) * T);
        memcpy(avail, av0, sizeof(double) * M);
        for (int m = 0; m < M; m++) {
            wire_avail[m] = now;
            int cnt = s_ptr[m + 1] - s_ptr[m];
            slot_cnt[m] = cnt;
            if (cnt > 0) {
                memcpy(slot_lo + m * max_slots, s_lo0 + s_ptr[m], sizeof(double) * cnt);
                memcpy(slot_hi + m * max_slots, s_hi0 + s_ptr[m], sizeof(double) * cnt);
            }
        }

        int hsz = 0;
        for (int u = 0; u < T; u++) {
            if (deg0[u] == 0) {
                HeapItem it = {app_dl[t_app[u]] - prio[u], -prio[u], u};
                int idx = hsz++;
                while (idx > 0) {
                    int par = (idx - 1) >> 1;
                    if (heap_less(it, heap[par], tids)) { heap[idx] = heap[par]; idx = par; } else break;
                }
                heap[idx] = it;
            }
        }

        double compute = b_comp, wire = 0., tav = b_tav, pay = b_pay, cut = 0.;
        double own_comp = 0., own_wire = 0., own_tav = 0., own_pay = 0.;
        double first_finish = now, peak_wait = 0.;
        int blocked_count = 0;

        while (hsz > 0) {
            HeapItem top = heap[0];
            HeapItem last = heap[--hsz];
            if (hsz > 0) {
                int idx = 0;
                while (1) {
                    int l = 2 * idx + 1, r = l + 1, sm = idx;
                    if (l < hsz && heap_less(heap[l], last, tids)) sm = l;
                    if (r < hsz && heap_less(heap[r], (sm == idx ? last : heap[sm]), tids)) sm = r;
                    if (sm == idx) break;
                    heap[idx] = heap[sm]; idx = sm;
                }
                heap[idx] = last;
            }
            int u = top.u;
            int n_opts = (u == target_u) ? 1 : (opt_ptr[u + 1] - opt_ptr[u]);
            typedef struct { double rel; int src; double b; } Inp;
            Inp inps[32]; int n_inp = 0;
            if (t_ext_bits[u] > 0. && t_ext_rem[u] >= 0.) {
                inps[n_inp++] = (Inp){now, t_owner[u], t_ext_rem[u] > 0. ? t_ext_rem[u] : t_ext_bits[u]};
            }
            for (int pi = pred_ptr[u]; pi < pred_ptr[u + 1]; pi++) {
                if (pred_rem[pi] < 0.) continue;
                int p = pred_idx[pi];
                double rel = finish[p] > now ? finish[p] : now;
                double b = pred_rem[pi] > 0. ? pred_rem[pi] : pred_bits[pi];
                inps[n_inp++] = (Inp){rel, assign[p], b};
            }
            for (int i = 1; i < n_inp; i++) {
                Inp key = inps[i]; int j = i - 1;
                while (j >= 0 && (inps[j].rel > key.rel || (inps[j].rel == key.rel && inps[j].src > key.src))) {
                    inps[j + 1] = inps[j]; j--;
                }
                inps[j + 1] = key;
            }

            double best_sc = 1e300, best_sec = 1e300, best_te = 0., best_end = 0., best_en = 0., best_ce = 0., best_pay = 0., best_cut = 0., best_wait = 0., best_dur = 0.;
            int best_n = -1, best_bc = 0;
            double best_wt[32];

            for (int oi = 0; oi < n_opts; oi++) {
                int n = (u == target_u) ? forced : opt_idx[opt_ptr[u] + oi];
                double arrival = now, te = 0., ce = 0., mbytes = 0.;
                int bcount = 0;
                memcpy(wire_trial, wire_avail, sizeof(double) * M);
                for (int ii = 0; ii < n_inp; ii++) {
                    double rel = inps[ii].rel; int src = inps[ii].src; double b = inps[ii].b;
                    if (src != n && b > 0.) {
                        double wa = wire_trial[src], wb = wire_trial[n];
                        if (arrival > rel) rel = arrival;
                        if (wa > rel) rel = wa;
                        if (wb > rel) rel = wb;
                        int idx = src * M + n;
                        double p = link_p[idx], blk = link_blk[idx], clr = link_clr[idx], act = link_act[idx];
                        double h_rel = (rel > now ? rel - now : 0.) / dt_cfg;
                        double factor = pow(rho, h_rel);
                        double fp = p + (blk - p) * factor;
                        double rec = (1. - rho) * (1. - p); if (rec < 0.001) rec = 0.001;
                        double qv = (fp <= 1. - risk_q) ? 0. : dt_cfg * ceil(log((1. - risk_q) / (fp > 1e-9 ? fp : 1e-9)) / log(1. - rec));
                        double wait = fp * dt_cfg / rec * risk_mw; if (qv > wait) wait = qv;
                        double active = b / (clr > 1. ? clr : 1.);
                        if (act > 0. && rel - now < dt_cfg && b / act <= wait + active) { wait = 0.; active = b / act; }
                        double en_l = active * (tx_pow + rx_pow);
                        double et_l = active * ((is_local[src] ? tx_pow : 0.) + (is_local[n] ? rx_pow : 0.));
                        if (!(act > 0. && rel - now < dt_cfg && b / act < dt_cfg)) {
                            wait = outage_wait_c(surv_all + idx * surv_rows * n_states, surv_rows, n_states,
                                                 ps_seg + idx * 3, bs_seg + idx * 3, st_all + idx * n_states * segs, mk_all + idx * n_states, segs,
                                                 factor, dt_cfg, tail_q);
                        }
                        arrival = rel + active + wait;
                        wire_trial[src] = arrival; wire_trial[n] = arrival;
                        ce += en_l; te += et_l;
                        if (wait > dt_cfg) bcount++;
                        mbytes += b / 1e6;
                    } else {
                        if (rel > arrival) arrival = rel;
                    }
                }
                int un_idx = u * M + n;
                double dur = cpu_dur[un_idx], en = cpu_en[un_idx], payment = cpu_pay[un_idx];
                double start = arrival;
                if (ins_sched) {
                    const double *slo = slot_lo + n * max_slots, *shi = slot_hi + n * max_slots;
                    int scnt = slot_cnt[n];
                    for (int si = 0; si < scnt; si++) {
                        if (start + dur <= slo[si] + 1e-9) break;
                        if (start < shi[si] - 1e-9) start = shi[si];
                    }
                } else {
                    if (avail[n] > start) start = avail[n];
                }
                double end = start + dur;
                if (is_local[n]) te += en;
                double bound = end + suffix[un_idx];
                double x = (app_dl[t_app[u]] - bound) / 0.15;
                if (x > 60.) x = 60.; else if (x < -60.) x = -60.;
                double rk = 1. / (1. + exp(x));
                double sc = bound + payment + rew_e * te + dl_pen * rk + bat_bias * te;
                double sec = en + ce;
                if (best_n < 0 || sc < best_sc || (sc == best_sc && sec < best_sec)) {
                    best_sc = sc; best_sec = sec; best_te = te; best_n = n; best_end = end; best_dur = dur;
                    best_en = en; best_ce = ce; best_pay = payment; best_cut = mbytes;
                    best_wait = start - arrival; best_bc = bcount;
                    memcpy(best_wt, wire_trial, sizeof(double) * M);
                }
            }
            memcpy(wire_avail, best_wt, sizeof(double) * M);
            finish[u] = best_end; assign[u] = best_n;
            // Insert slot (best_end - best_dur, best_end) sorted by (lo, hi)
            if (ins_sched) {
                double nlo = best_end - best_dur, nhi = best_end;
                double *slo = slot_lo + best_n * max_slots, *shi = slot_hi + best_n * max_slots;
                int pos = slot_cnt[best_n];
                while (pos > 0 && (slo[pos - 1] > nlo || (slo[pos - 1] == nlo && shi[pos - 1] > nhi))) {
                    slo[pos] = slo[pos - 1]; shi[pos] = shi[pos - 1]; pos--;
                }
                slo[pos] = nlo; shi[pos] = nhi; slot_cnt[best_n]++;
            }
            if (best_end > avail[best_n]) avail[best_n] = best_end;
            compute += best_en; wire += best_ce; tav += best_te; pay += best_pay; cut += best_cut;
            if (best_wait > peak_wait) peak_wait = best_wait;
            blocked_count += best_bc;
            for (int ci2 = child_ptr[u]; ci2 < child_ptr[u + 1]; ci2++) {
                int v = child_idx[ci2];
                degree[v]--;
                if (degree[v] == 0) {
                    HeapItem it = {app_dl[t_app[v]] - prio[v], -prio[v], v};
                    int idx = hsz++;
                    while (idx > 0) {
                        int par = (idx - 1) >> 1;
                        if (heap_less(it, heap[par], tids)) { heap[idx] = heap[par]; idx = par; } else break;
                    }
                    heap[idx] = it;
                }
            }
            if (t_app[u] == target_app) { own_comp += best_en; own_wire += best_ce; own_tav += best_te; own_pay += best_pay; }
            if (u == target_u) first_finish = best_end;
        }

        for (int a = 0; a < A; a++) app_max_fin[a] = -1e300;
        for (int u = 0; u < T; u++) {
            int a = t_app[u];
            if (finish[u] > app_max_fin[a]) app_max_fin[a] = finish[u];
        }
        double cost = rew_e * tav + rew_p * pay + bat_bias * tav;
        double own_resp = 0.;
        for (int a = 0; a < A; a++) {
            double r = app_max_fin[a] - app_arr[a];
            double r_cap = r < (dl_cfg + grace_cfg) ? r : (dl_cfg + grace_cfg);
            double x = (dl_cfg - r) / 0.15;
            if (x > 60.) x = 60.; else if (x < -60.) x = -60.;
            double rk = 1. / (1. + exp(x));
            cost += r_cap + dl_pen * rk;
            if (a == target_app) own_resp = r;
        }
        double slack = dl_cfg - own_resp;
        double x_own = slack / 0.15;
        if (x_own > 60.) x_own = 60.; else if (x_own < -60.) x_own = -60.;
        double own_risk = 1. / (1. + exp(x_own));

        float *row = out + ci * 18;
        row[0] = (float)cost; row[1] = (float)own_resp; row[2] = (float)slack; row[3] = (float)own_risk;
        row[4] = (float)(compute + wire); row[5] = (float)tav; row[6] = (float)pay;
        row[7] = (float)own_comp; row[8] = (float)own_wire; row[9] = (float)own_tav; row[10] = (float)own_pay;
        row[11] = (float)cut; row[12] = (float)peak_wait; row[13] = (float)(first_finish - now);
        row[14] = (float)suffix[target_u * M + forced]; row[15] = (float)blocked_count;
        row[16] = (float)A; row[17] = (float)(hz[forced] / 1e9);
    }

    free(tids); free(finish); free(assign); free(degree); free(avail); free(wire_avail); free(wire_trial); free(app_max_fin); free(heap);
    free(slot_cnt); free(slot_lo); free(slot_hi);
    return (PyObject*)out_arr;
}

static PyMethodDef methods[] = {
    {"risk", risk, METH_VARARGS, "Exact NumPy matmul/sum with fused fixed-state probability and threshold handling."},
    {"simulate_batch", simulate_batch, METH_VARARGS, "Native C batch RobustPlanner simulation."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_dsls_risk_core", NULL, -1, methods};
PyMODINIT_FUNC PyInit__dsls_risk_core(void) { import_array(); return PyModule_Create(&module); }

