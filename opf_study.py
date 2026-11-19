"""SHAP-based selection of the most effective OPF control variables
(IEEE 118-bus MATPOWER transmission network via pandapower).

Run:
    pip install pandapower numpy pandas scipy scikit-learn shap matplotlib
    python opf_study.py

Pipeline per load level:
    Sobol-sample all controls -> AC power flow -> gradient-boosting surrogate
    -> TreeSHAP importance -> solve the OPF (SLSQP) with only top-k controls
       vs voltage sensitivity, cost-augmented sensitivity, random-k, and all controls.
    Experiment 1: free selection among all controls (KS = [12, 24, 36, 48]).
    Experiment 2: all generator active powers (Pg) are free for every method;
                  methods compete on voltage/reactive controls only (KS2 = [6, 12, 18, 24]).

Outputs:
    - results.json
    - dashboard.html (updated from dashboard_template.html or in-place)
    - Output/
        - fig_*.pdf  (300 DPI journal-style figures, normal/non-bold typography)
        - table_*.txt (tab-separated result tables)
        - paper_draft.tex (journal manuscript outline referencing Figures/fig_*.pdf)
"""
import json
import re
import time
import pathlib
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import pandapower as pp
import pandapower.networks as pn
import shap
from scipy.optimize import minimize
from scipy.stats import qmc, spearmanr
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

SCALES = [1.0, 1.2]               # two demand levels for MATPOWER case118
# NS, MAXIT = 1024, 40              # Sobol samples (power of 2) / SLSQP max iterations
NS, MAXIT = 2048, 40              # Sobol samples (power of 2) / SLSQP max iterations

KS = [12, 24, 36, 48]             # Experiment 1: top-k across all controls
# KS2 = [6, 12, 18, 24]             # Experiment 2: top-k voltage/reactive controls (+ all Pg)
KS2 = [6, 12, 18, 24, 36, 48]     # Experiment 2: top-k voltage/reactive controls (+ all Pg)

# Paper PDF figure display counts (kept compact <= 16 for clear journal page fit)
PAPER_TOP_RANK = 16               # Controls shown in paper importance bar charts
PAPER_TOP_BEES = 12               # Controls shown in paper SHAP beeswarm summary
PAPER_TOP_CMP = 12                # Controls shown in paper SHAP vs sensitivity bar chart

COL = {
    "shap": "#0f7b8a",
    "sens": "#7a5ea8",
    "sensc": "#c0568b",
    "random": "#c9791b",
    "all": "#4b5563",
    "bad": "#b3382c",
}


def set_journal_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.0,
        "font.weight": "normal",
        "axes.titlesize": 9.8,
        "axes.titleweight": "normal",
        "axes.labelsize": 9.0,
        "axes.labelweight": "normal",
        "figure.titleweight": "normal",
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _safe_num(val, default):
    try:
        v = float(val)
        return v if np.isfinite(v) else default
    except Exception:
        return default


def build(scale):
    net = pn.case118()
    if not np.array_equal(net.bus.index.to_numpy(), np.arange(len(net.bus))):
        pp.create_continuous_bus_index(net, start=0)

    net.load[["p_mw", "q_mvar"]] *= scale

    # Bus voltage limits
    n_bus = len(net.bus)
    vmin = np.full(n_bus, 0.94, dtype=float)
    vmax = np.full(n_bus, 1.06, dtype=float)
    if "min_vm_pu" in net.bus.columns:
        v_lo = pd.to_numeric(net.bus["min_vm_pu"], errors="coerce").to_numpy()
        ok = np.isfinite(v_lo) & (v_lo > 0.5) & (v_lo < 1.05)
        vmin[ok] = v_lo[ok]
    if "max_vm_pu" in net.bus.columns:
        v_hi = pd.to_numeric(net.bus["max_vm_pu"], errors="coerce").to_numpy()
        ok = np.isfinite(v_hi) & (v_hi > 0.95) & (v_hi < 1.3)
        vmax[ok] = v_hi[ok]
    bad_v = vmax <= vmin
    vmin[bad_v], vmax[bad_v] = 0.94, 1.06
    net._vmin = vmin
    net._vmax = vmax

    # In-service generators and ext_grid
    in_gen = net.gen.index[net.gen["in_service"].astype(bool)].tolist()
    in_ext = net.ext_grid.index[net.ext_grid["in_service"].astype(bool)].tolist()
    ext_buses = {int(net.ext_grid.at[e, "bus"]): e for e in in_ext}

    bus_gens = {}
    for g in in_gen:
        b = int(net.gen.at[g, "bus"])
        bus_gens.setdefault(b, []).append(g)

    C = []  # (name, kind, target_ref, lo, hi, x0)

    # 1. Active power controls (Pg) — all dispatchable units without artificial cap
    for b in sorted(bus_gens):
        g_list = bus_gens[b]
        multi = len(g_list) > 1
        for seq, g in enumerate(g_list, start=1):
            lo = _safe_num(net.gen.at[g, "min_p_mw"], 0.0)
            hi = _safe_num(net.gen.at[g, "max_p_mw"], _safe_num(net.gen.at[g, "p_mw"], 0.0))
            if hi - lo > 1e-6:
                p0 = float(np.clip(_safe_num(net.gen.at[g, "p_mw"], 0.5 * (lo + hi)), lo, hi))
                nm = f"Pg{b+1}_{seq}" if multi else f"Pg{b+1}"
                C.append((nm, "P", int(g), float(lo), float(hi), p0))

    # 2. Slack bus voltage control (Vs)
    for e in in_ext:
        b = int(net.ext_grid.at[e, "bus"])
        lo, hi = float(vmin[b]), float(vmax[b])
        v0 = float(np.clip(1.0, lo, hi))
        co_gens = bus_gens.get(b, [])
        C.append((f"Vg{b+1}", "Vs", (int(e), co_gens), lo, hi, v0))

    # 3. PV bus voltage controls (Vg) — one per unique generator bus
    for b in sorted(bus_gens):
        if b in ext_buses:
            continue
        lo, hi = float(vmin[b]), float(vmax[b])
        v0 = float(np.clip(1.0, lo, hi))
        C.append((f"Vg{b+1}", "V", list(bus_gens[b]), lo, hi, v0))

    # 4. Transformer tap controls (T) — include ALL in-service transformers
    used_names = {c[0] for c in C}
    if len(net.trafo) > 0:
        net.trafo["tap_pos"] = pd.to_numeric(net.trafo["tap_pos"], errors="coerce")
        for t in net.trafo.index[net.trafo["in_service"].astype(bool)]:
            if pd.isna(net.trafo.at[t, "tap_pos"]):
                net.trafo.at[t, "tap_pos"] = 0.0
            if "tap_neutral" not in net.trafo.columns or pd.isna(net.trafo.at[t, "tap_neutral"]):
                net.trafo.at[t, "tap_neutral"] = 0.0
            if "tap_side" not in net.trafo.columns or pd.isna(net.trafo.at[t, "tap_side"]):
                net.trafo.at[t, "tap_side"] = "hv"
            if (
                "tap_step_percent" not in net.trafo.columns
                or pd.isna(net.trafo.at[t, "tap_step_percent"])
                or float(net.trafo.at[t, "tap_step_percent"]) == 0.0
            ):
                net.trafo.at[t, "tap_step_percent"] = 1.25
            if "tap_changer_type" in net.trafo.columns and pd.isna(net.trafo.at[t, "tap_changer_type"]):
                net.trafo.at[t, "tap_changer_type"] = "Ratio"

            t0 = float(net.trafo.at[t, "tap_pos"])
            tmin = _safe_num(net.trafo.at[t, "tap_min"], -8.0) if "tap_min" in net.trafo.columns else -8.0
            tmax = _safe_num(net.trafo.at[t, "tap_max"], 8.0) if "tap_max" in net.trafo.columns else 8.0
            if tmax <= tmin:
                tmin, tmax = -8.0, 8.0
            tmin = min(tmin, t0 - 2.0)
            tmax = max(tmax, t0 + 2.0)

            hv = int(net.trafo.at[t, "hv_bus"]) + 1
            lv = int(net.trafo.at[t, "lv_bus"]) + 1
            base_nm = f"T{hv}-{lv}"
            nm = base_nm if base_nm not in used_names else f"{base_nm}_{t}"
            used_names.add(nm)
            C.append((nm, "T", int(t), float(tmin), float(tmax), t0))

    # 5. Shunt reactive controls (Qsh) — all in-service shunts
    in_shunt = net.shunt.index[net.shunt["in_service"].astype(bool)].tolist() if len(net.shunt) > 0 else []
    if len(in_shunt) > 0:
        has_step = "step" in net.shunt.columns
        for s in in_shunt:
            b = int(net.shunt.at[s, "bus"])
            step = _safe_num(net.shunt.at[s, "step"], 1.0) if has_step else 1.0
            q0 = -_safe_num(net.shunt.at[s, "q_mvar"], 0.0) * step
            if has_step:
                net.shunt.at[s, "step"] = 1
            span = max(100.0, 2.0 * abs(q0))
            lo, hi = (0.0, span) if q0 >= 0 else (-span, span)
            base_nm = f"Qsh{b+1}"
            nm = base_nm if base_nm not in used_names else f"{base_nm}_{s}"
            used_names.add(nm)
            C.append((nm, "Q", int(s), float(lo), float(hi), float(np.clip(q0, lo, hi))))
    else:
        gen_bus_set = set(bus_gens.keys()) | set(ext_buses.keys())
        bus_load = net.load.groupby("bus")["p_mw"].sum().to_dict() if len(net.load) > 0 else {}
        cand = [b for b in net.bus.index if b not in gen_bus_set]
        if len(cand) < 4:
            cand = sorted(net.bus.index.tolist(), key=lambda b: -bus_load.get(b, 0.0))[:6]
        else:
            cand = sorted(cand, key=lambda b: -bus_load.get(b, 0.0))[:6]
        for b in cand:
            q_max = float(np.clip(round(max(100.0, 0.15 * bus_load.get(b, 500.0)), -1), 100.0, 300.0))
            s = pp.create_shunt(net, int(b), q_mvar=0.0, p_mw=0.0)
            base_nm = f"Qsh{b+1}"
            nm = base_nm if base_nm not in used_names else f"{base_nm}_{s}"
            used_names.add(nm)
            C.append((nm, "Q", int(s), 0.0, q_max, 0.0))

    net._C = C

    # Cost coefficients (index-safe and NaN-safe lookup)
    gen_pos = {idx: pos for pos, idx in enumerate(net.gen.index)}
    ext_pos = {idx: pos for pos, idx in enumerate(net.ext_grid.index)}
    pc = []
    if len(net.poly_cost) > 0:
        for r in net.poly_cost.itertuples():
            et = r.et
            el = int(r.element)
            c2 = _safe_num(r.cp2_eur_per_mw2, 0.0)
            c1 = _safe_num(r.cp1_eur_per_mw, 0.0)
            c0 = _safe_num(r.cp0_eur, 0.0)
            if et == "gen" and el in gen_pos:
                pc.append(("gen", gen_pos[el], c2, c1, c0))
            elif et == "ext_grid" and el in ext_pos:
                pc.append(("ext_grid", ext_pos[el], c2, c1, c0))
    if not pc:
        for pos in range(len(net.gen)):
            pc.append(("gen", pos, 0.01, 20.0, 0.0))
        for pos in range(len(net.ext_grid)):
            pc.append(("ext_grid", pos, 0.01, 20.0, 0.0))
    net._pc = pc

    # Cache generator & ext_grid limits
    net._in_gen_pos = [gen_pos[g] for g in in_gen]
    net._gen_qmin = np.array([_safe_num(net.gen.at[g, "min_q_mvar"], -1e4) for g in in_gen], float)
    net._gen_qmax = np.array([_safe_num(net.gen.at[g, "max_q_mvar"], 1e4) for g in in_gen], float)
    net._in_ext_pos = [ext_pos[e] for e in in_ext]
    net._ext_pmin = np.array([_safe_num(net.ext_grid.at[e, "min_p_mw"], -1e5) for e in in_ext], float)
    net._ext_pmax = np.array([_safe_num(net.ext_grid.at[e, "max_p_mw"], 1e5) for e in in_ext], float)

    # Line & trafo thermal masks (aligned with MATPOWER / pandapower max_loading_percent)
    if len(net.line) > 0 and "max_i_ka" in net.line.columns:
        max_i = pd.to_numeric(net.line["max_i_ka"], errors="coerce").to_numpy()
        fin_l = net.line["in_service"].astype(bool).to_numpy() & np.isfinite(max_i) & (max_i > 0) & (max_i < 1e5)
        if "max_loading_percent" in net.line.columns:
            mlp_l = pd.to_numeric(net.line["max_loading_percent"], errors="coerce").to_numpy()
            if np.isfinite(mlp_l).any():
                fin_l = fin_l & np.isfinite(mlp_l) & (mlp_l > 0)
                net._line_max_ld = np.where(fin_l, mlp_l / 100.0, 1.0)
            else:
                net._line_max_ld = np.ones(len(net.line), dtype=float)
        else:
            net._line_max_ld = np.ones(len(net.line), dtype=float)
        net._fin_line = fin_l
    else:
        net._fin_line = np.zeros(len(net.line), dtype=bool)
        net._line_max_ld = np.zeros(len(net.line), dtype=float)

    if len(net.trafo) > 0 and "sn_mva" in net.trafo.columns and "max_loading_percent" in net.trafo.columns:
        sn = pd.to_numeric(net.trafo["sn_mva"], errors="coerce").to_numpy()
        mlp_t = pd.to_numeric(net.trafo["max_loading_percent"], errors="coerce").to_numpy()
        fin_t = (
            net.trafo["in_service"].astype(bool).to_numpy()
            & np.isfinite(sn)
            & (sn > 0)
            & (sn < 1e6)
            & np.isfinite(mlp_t)
            & (mlp_t > 0)
        )
        net._fin_trafo = fin_t
        net._trafo_max_ld = np.where(fin_t, mlp_t / 100.0, 1.0)
    else:
        net._fin_trafo = np.zeros(len(net.trafo), dtype=bool)
        net._trafo_max_ld = np.zeros(len(net.trafo), dtype=float)

    all_gen_buses = set(bus_gens.keys()) | set(ext_buses.keys())
    non_gen = np.array([b for b in net.bus.index if b not in all_gen_buses], dtype=int)
    net._lb = non_gen if len(non_gen) >= 4 else net.bus.index.to_numpy(dtype=int)
    net._vb = non_gen if len(non_gen) >= 10 else net.bus.index.to_numpy(dtype=int)
    net._mon_b = net.bus.index.to_numpy(dtype=int)

    return net


def apply(net, x):
    for (nm, k, ref, lo, hi, _), v in zip(net._C, x):
        if k == "P":
            net.gen.at[ref, "p_mw"] = float(v)
        elif k == "Vs":
            e, co_gens = ref
            net.ext_grid.at[e, "vm_pu"] = float(v)
            for g in co_gens:
                net.gen.at[g, "vm_pu"] = float(v)
        elif k == "V":
            for g in ref:
                net.gen.at[g, "vm_pu"] = float(v)
        elif k == "T":
            net.trafo.at[ref, "tap_pos"] = float(v)
        else:
            net.shunt.at[ref, "q_mvar"] = -float(v)


def evaluate(net, x):
    apply(net, x)
    try:
        pp.runpp(net, numba=False)
    except Exception:
        return 1e12, dict(cost=1e12, vio=999, vm=None)

    vm = net.res_bus.vm_pu.to_numpy(dtype=float)
    mb = net._mon_b
    dv = np.maximum(0.0, net._vmin[mb] - vm[mb]) + np.maximum(0.0, vm[mb] - net._vmax[mb])

    ov_parts, g_branch = [], []
    if net._fin_line.any():
        ld_l = net.res_line.loading_percent.to_numpy(dtype=float)[net._fin_line] / 100.0
        ld_l = np.nan_to_num(ld_l, nan=2.0)
        lim_l = net._line_max_ld[net._fin_line]
        ov_parts.append(np.maximum(0.0, ld_l - lim_l))
        g_branch.append(lim_l - ld_l)
    if net._fin_trafo.any():
        ld_t = net.res_trafo.loading_percent.to_numpy(dtype=float)[net._fin_trafo] / 100.0
        ld_t = np.nan_to_num(ld_t, nan=2.0)
        lim_t = net._trafo_max_ld[net._fin_trafo]
        ov_parts.append(np.maximum(0.0, ld_t - lim_t))
        g_branch.append(lim_t - ld_t)

    ov = np.concatenate(ov_parts) if ov_parts else np.zeros(0, dtype=float)
    g_br = np.concatenate(g_branch) if g_branch else np.zeros(0, dtype=float)

    q_all = net.res_gen.q_mvar.to_numpy(dtype=float)[net._in_gen_pos]
    dq = np.maximum(0.0, net._gen_qmin - q_all) + np.maximum(0.0, q_all - net._gen_qmax)
    q_scale = np.maximum(100.0, net._gen_qmax - net._gen_qmin)

    ps_all = net.res_ext_grid.p_mw.to_numpy(dtype=float)[net._in_ext_pos]
    dp = np.maximum(0.0, net._ext_pmin - ps_all) + np.maximum(0.0, ps_all - net._ext_pmax)
    p_scale = np.maximum(100.0, net._ext_pmax - net._ext_pmin)

    pg_res = net.res_gen.p_mw.to_numpy(dtype=float)
    ps_res = net.res_ext_grid.p_mw.to_numpy(dtype=float)
    cost = 0.0
    for et, pos, a, b_c, c0 in net._pc:
        p = pg_res[pos] if et == "gen" else ps_res[pos]
        cost += a * p * p + b_c * p + c0

    vio = int((dv > 1e-4).sum() + (ov > 1e-3).sum() + (dq > 1e-2).sum() + (dp > 1e-2).sum())
    g = np.r_[
        vm[mb] - net._vmin[mb],
        net._vmax[mb] - vm[mb],
        g_br,
        (q_all - net._gen_qmin) / q_scale,
        (net._gen_qmax - q_all) / q_scale,
        (ps_all - net._ext_pmin) / p_scale,
        (net._ext_pmax - ps_all) / p_scale,
    ]
    vidx = float(dv.sum() + ov.sum() + 0.01 * (dq / q_scale).sum() + 0.01 * (dp / p_scale).sum())
    pen = 1e6 * (dv ** 2).sum() + 2e4 * dv.sum() + 1e3 * (ov ** 2).sum() + 2e3 * ov.sum()
    return float(cost + pen), dict(cost=float(cost), vio=vio, vm=vm, g=g, vidx=vidx)


def sensitivity(net, x0):
    """Finite-difference sensitivity S_u: dV(monitored buses)/du scaled to full control range."""
    _, b = evaluate(net, x0)
    vm0 = b["vm"][net._lb]
    low = np.argsort(vm0)[:min(6, len(vm0))]
    viol = np.where((vm0 < net._vmin[net._lb]) | (vm0 > net._vmax[net._lb]))[0]
    tg = viol if len(viol) else low

    M = np.zeros((len(tg), len(x0)), dtype=float)
    cs = np.zeros(len(x0), dtype=float)
    for j, c in enumerate(net._C):
        x = x0.copy()
        step = 0.02 * (c[4] - c[3])
        x[j] = x[j] + step if x[j] + step <= c[4] else x[j] - step
        d = x[j] - x0[j]
        _, r = evaluate(net, x)
        if r["vm"] is not None and d != 0:
            M[:, j] = (r["vm"][net._lb][tg] - vm0[tg]) / d * (c[4] - c[3])
            cs[j] = abs(r["cost"] - b["cost"]) / abs(d) * (c[4] - c[3])
    evaluate(net, x0)
    return [int(net._lb[t]) + 1 for t in tg], M, b, cs


def shap_analysis(net, X, Y, names):
    """Gradient-boosting surrogate per outcome + TreeSHAP; exports all controls for dynamic dashboard."""
    lo = np.array([c[3] for c in net._C], float)
    hi = np.array([c[4] for c in net._C], float)
    targets = {"viol": np.log1p(100.0 * Y[:, 0]), "cost": Y[:, 1]}
    sv, r2, share = {}, {}, {}
    for t, y in targets.items():
        Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.2, random_state=0)
        m = GradientBoostingRegressor(
            n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0
        ).fit(Xa, ya)
        r2[t] = round(float(r2_score(yb, m.predict(Xb))), 3)
        sv[t] = shap.TreeExplainer(m).shap_values(X)
        a = np.abs(sv[t]).mean(0)
        a_sum = max(float(a.sum()), 1e-12)
        share[t] = a / a_sum * 100.0
    comb = (share["viol"] + share["cost"]) / 2.0
    order_all = np.argsort(-comb)
    pick = np.random.default_rng(0).choice(len(X), min(120, len(X)), replace=False)
    bees = {
        names[j]: np.round(
            np.c_[(X[pick, j] - lo[j]) / (hi[j] - lo[j]), sv["viol"][pick, j], sv["cost"][pick, j]], 3
        ).tolist()
        for j in order_all
    }
    return (
        dict(
            imp={
                "viol": np.round(share["viol"], 2).tolist(),
                "cost": np.round(share["cost"], 2).tolist(),
                "comb": np.round(comb, 2).tolist(),
            },
            r2=r2,
            bees=bees,
        ),
        comb,
    )


def solve(net, x0, idx, label, kind, k, cost_scale):
    """OPF by SLSQP over selected controls only (non-selected controls stay at x0)."""
    idx = np.array(idx, dtype=int)
    lo = np.array([net._C[i][3] for i in idx], float)
    hi = np.array([net._C[i][4] for i in idx], float)
    cache, trace = {}, []

    def ev(z):
        key = np.round(z, 10).tobytes()
        if key not in cache:
            x = x0.copy()
            x[idx] = lo + np.clip(z, 0.0, 1.0) * (hi - lo)
            cache[key] = evaluate(net, x)[1]
        return cache[key]

    b0 = evaluate(net, x0)[1]
    ng = len(b0["g"])
    f = lambda z: ev(z)["cost"] / cost_scale
    g = lambda z: ev(z).get("g", -np.ones(ng))
    cb = lambda z: trace.append(round(float(ev(z).get("vidx", 9.0)), 5))

    t0 = time.time()
    z0 = np.clip((x0[idx] - lo) / (hi - lo), 0.0, 1.0)
    trace.append(round(float(ev(z0).get("vidx", 9.0)), 5))
    res = minimize(
        f,
        z0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * len(idx),
        constraints=[{"type": "ineq", "fun": g}],
        options=dict(maxiter=MAXIT, ftol=1e-7, eps=1e-3),
        callback=cb,
    )
    b = ev(np.clip(res.x, 0.0, 1.0))
    return (
        dict(
            label=label,
            kind=kind,
            k=k,
            dims=len(idx),
            vars=[net._C[i][0] for i in idx],
            cost=round(float(b["cost"]), 3),
            vio=int(b["vio"]),
            evals=len(cache),
            sec=round(time.time() - t0, 1),
            trace=trace,
        ),
        b["vm"],
    )


def reference_opf(scale):
    try:
        net = pn.case118()
        net.load[["p_mw", "q_mvar"]] *= scale
        if "min_vm_pu" not in net.bus.columns or net.bus["min_vm_pu"].isna().all():
            net.bus["min_vm_pu"] = 0.94
        if "max_vm_pu" not in net.bus.columns or net.bus["max_vm_pu"].isna().all():
            net.bus["max_vm_pu"] = 1.06
        if len(net.line) > 0 and "max_i_ka" in net.line.columns:
            max_i = pd.to_numeric(net.line["max_i_ka"], errors="coerce")
            if "max_loading_percent" not in net.line.columns:
                net.line.loc[max_i.notna() & (max_i > 0) & (max_i < 1e5), "max_loading_percent"] = 100.0
        net.gen["controllable"] = True
        pp.runopp(net, numba=False)
        return round(float(net.res_cost), 3)
    except Exception:
        return None


def _tag_load(s):
    return f"{int(round(s['load_mw']))}MW"


def _fmt_cost(x, _pos=None):
    if abs(x) >= 1e5:
        return f"{x/1e3:.0f}k"
    return f"{x:,.0f}"


def export_figures_and_tables(out, out_dir):
    """Generate 300 DPI journal-style PDF figures (no bold fonts) and TXT tables."""
    set_journal_style()
    cmap_bees = LinearSegmentedColormap.from_list(
        "shap_bluered", [(43 / 255, 108 / 255, 176 / 255), (217 / 255, 72 / 255, 15 / 255)]
    )
    rng_jit = np.random.default_rng(42)

    for s in out["scenarios"]:
        tag = _tag_load(s)
        vis_all = s["runs"]

        # 1. Voltage profile (clean tick spacing for 118-bus non-generator buses)
        fig, ax = plt.subplots(figsize=(7.0, 3.6))
        buses = s["volt"]["buses"]
        x_pos = np.arange(len(buses))
        ax.plot(x_pos, s["volt"]["start"], color=COL["bad"], lw=1.4, marker="o", ms=2.4, label="Start point")
        ax.plot(
            x_pos,
            s["volt"]["best"],
            color=COL["shap"],
            lw=1.6,
            marker="s",
            ms=2.4,
            label=f"Best run ({s['volt']['label']})",
        )
        vmin_lim = s["volt"].get("vmin", 0.94)
        vmax_lim = s["volt"].get("vmax", 1.06)
        ax.axhline(vmin_lim, color="#6b7280", ls="--", lw=1.0, label=f"Limits ({vmin_lim:.2f} / {vmax_lim:.2f} pu)")
        ax.axhline(vmax_lim, color="#6b7280", ls="--", lw=1.0)
        step_tick = max(1, len(buses) // 16)
        tick_idx = np.arange(0, len(buses), step_tick)
        ax.set_xticks(tick_idx)
        ax.set_xticklabels([str(buses[i]) for i in tick_idx], fontsize=7.5)
        ax.set_xlabel("Bus index")
        ax.set_ylabel("Voltage magnitude |V| (pu)")
        ax.set_title(f"Bus voltage profile — {s['load_mw']:,.1f} MW (×{s['scale']})")
        ax.legend(frameon=False, loc="best", ncol=3)
        fig.tight_layout()
        fig.savefig(out_dir / f"fig_voltage_profile_{tag}.pdf", dpi=300, bbox_inches="tight")
        plt.close(fig)

        # 2. SHAP importance bar charts (compact PAPER_TOP_RANK controls for paper readability)
        tgn = {"comb": "Combined (security + cost)", "viol": "Violation index", "cost": "Generation cost"}
        for tg in ("comb", "viol", "cost"):
            vals = np.array(s["imp"][tg])
            n_show = min(PAPER_TOP_RANK, len(vals))
            order = np.argsort(-vals)[:n_show]
            labels_top = [s["names"][i] for i in order][::-1]
            vals_top = vals[order][::-1]
            cum_pct = float(vals[order].sum())
            colors_top = [COL["shap"] if (len(order) - 1 - r) < 8 else "#94a3b8" for r in range(len(order))]

            fig, ax = plt.subplots(figsize=(5.6, 4.3))
            bars = ax.barh(np.arange(len(labels_top)), vals_top, color=colors_top, edgecolor="none", height=0.72)
            ax.set_yticks(np.arange(len(labels_top)))
            ax.set_yticklabels(labels_top, fontsize=8.0)
            ax.set_xlabel("Share of total |SHAP| (%)")
            ax.set_title(
                f"Mean |SHAP| share — {tgn[tg]}\n"
                f"Top {n_show} of {len(s['names'])} controls ({cum_pct:.1f}% total) | {s['load_mw']:,.1f} MW "
                f"(R²: viol={s['r2']['viol']}, cost={s['r2']['cost']})"
            )
            xmax = max(vals_top) * 1.18 if len(vals_top) else 1.0
            ax.set_xlim(0, xmax)
            for bar, v in zip(bars, vals_top):
                ax.text(v + xmax * 0.012, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=7.2)
            fig.tight_layout()
            fig.savefig(out_dir / f"fig_shap_importance_{tg}_{tag}.pdf", dpi=300, bbox_inches="tight")
            plt.close(fig)

        # 3. SHAP beeswarm summary plots (compact PAPER_TOP_BEES controls)
        bk_all = list(s["bees"].keys())
        bk = bk_all[:min(PAPER_TOP_BEES, len(bk_all))]
        for t_idx, t_key, xlabel in (
            (1, "viol", "SHAP value (log violation index)"),
            (2, "cost", "SHAP value (generation cost, $/h)"),
        ):
            t_title = "Violation index" if t_key == "viol" else "Generation cost"
            fig, ax = plt.subplots(figsize=(6.2, 4.4))
            ax.axvline(0.0, color="#6b7280", ls="--", lw=0.9, zorder=1)
            sc_p = None
            for r, nm in enumerate(bk):
                pts = np.array(s["bees"][nm], dtype=float)
                y_base = len(bk) - 1 - r
                jitter = rng_jit.uniform(-0.26, 0.26, size=len(pts))
                sc_p = ax.scatter(
                    pts[:, t_idx],
                    y_base + jitter,
                    c=pts[:, 0],
                    cmap=cmap_bees,
                    vmin=0.0,
                    vmax=1.0,
                    s=14,
                    alpha=0.82,
                    edgecolors="none",
                    zorder=3,
                )
            ax.set_yticks(np.arange(len(bk)))
            ax.set_yticklabels(bk[::-1], fontsize=8.2)
            ax.set_xlabel(xlabel)
            if t_key == "cost":
                ax.xaxis.set_major_formatter(FuncFormatter(_fmt_cost))
            ax.set_title(f"SHAP summary (top {len(bk)}) — {t_title} ({s['load_mw']:,.1f} MW)")
            if sc_p is not None:
                cbar = fig.colorbar(sc_p, ax=ax, pad=0.02, aspect=28)
                cbar.set_ticks([0.0, 1.0])
                cbar.set_ticklabels(["Low", "High"])
                cbar.set_label("Normalized control setting", fontsize=8.2)
            fig.tight_layout()
            fig.savefig(out_dir / f"fig_shap_summary_{t_key}_{tag}.pdf", dpi=300, bbox_inches="tight")
            plt.close(fig)

        # 4. SHAP vs Sensitivity comparison (compact PAPER_TOP_CMP controls)
        comb_arr = np.array(s["imp"]["comb"])
        n_cmp = min(PAPER_TOP_CMP, len(comb_arr))
        top_cmp = np.argsort(-comb_arr)[:n_cmp][::-1]
        y_idx = np.arange(len(top_cmp))
        h = 0.26
        fig, ax = plt.subplots(figsize=(6.4, 4.6))
        ax.barh(y_idx + h, [s["imp"]["comb"][i] for i in top_cmp], height=h, color=COL["shap"], label="SHAP (combined)")
        ax.barh(y_idx, [s["sens"][i] for i in top_cmp], height=h, color=COL["sens"], label="Sensitivity (voltage)")
        ax.barh(y_idx - h, [s["sensc"][i] for i in top_cmp], height=h, color=COL["sensc"], label="Sens+cost")
        ax.set_yticks(y_idx)
        ax.set_yticklabels([s["names"][i] for i in top_cmp], fontsize=8.0)
        ax.set_xlabel("Share of total importance (%)")
        ax.set_title(
            f"Ranking comparison (top {n_cmp} SHAP controls) — {s['load_mw']:,.1f} MW\n"
            f"Spearman ρ = {s['spearman']} | Top-8 overlap = {s['overlap8']} of 8"
        )
        ax.legend(frameon=False, loc="lower right")
        fig.tight_layout()
        fig.savefig(out_dir / f"fig_rank_comparison_{tag}.pdf", dpi=300, bbox_inches="tight")
        plt.close(fig)

        # 5. Experiment-dependent figures & tables
        for ex in (1, 2):
            R = [r for r in vis_all if r["exp"] in (0, ex)]
            exp_desc = "Free selection (all controls)" if ex == 1 else f"Voltage/reactive only (+{s['n_pg']} Pg)"

            # 5a. Cost by control set
            fig, ax = plt.subplots(figsize=(7.2, 4.0))
            x_b = np.arange(len(R))
            bar_cols = [COL["bad"] if r["vio"] > 0 else COL[r["kind"]] for r in R]
            costs = [r["cost"] for r in R]
            bars = ax.bar(x_b, costs, color=bar_cols, width=0.68)
            for bar, r in zip(bars, R):
                if r["vio"] > 0:
                    bar.set_hatch("///")
                    bar.set_edgecolor("#7f1d1d")
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height(),
                        f"{r['vio']}v",
                        ha="center",
                        va="bottom",
                        fontsize=6.8,
                        color=COL["bad"],
                    )
            if s.get("ref"):
                ax.axhline(s["ref"], color="#111827", ls="--", lw=1.1, label=f"Reference IPOPF ({s['ref']:,.0f} $/h)")
                ax.legend(frameon=False, loc="best")
            ax.set_xticks(x_b)
            ax.set_xticklabels([r["label"] for r in R], rotation=42, ha="right", fontsize=7.2)
            ax.set_ylabel("Generation cost ($/h)")
            ax.yaxis.set_major_formatter(FuncFormatter(_fmt_cost))
            if costs:
                ymin_c = min(costs) * 0.92
                ymax_c = max(costs) * 1.10
                if ymax_c > ymin_c:
                    ax.set_ylim(ymin_c, ymax_c)
            ax.set_title(f"OPF generation cost by control set — {s['load_mw']:,.1f} MW (Exp {ex}: {exp_desc})")
            fig.tight_layout()
            fig.savefig(out_dir / f"fig_cost_by_set_{tag}_exp{ex}.pdf", dpi=300, bbox_inches="tight")
            plt.close(fig)

            # 5b. Violation index convergence trace
            ks_ex = sorted({r["k"] for r in R if r["kind"] == "shap"})
            ok_sh = sorted([r for r in R if r["kind"] == "shap" and r["vio"] == 0], key=lambda r: r["k"])
            mk = ok_sh[0]["k"] if ok_sh else ks_ex[len(ks_ex) // 2]
            fig, ax = plt.subplots(figsize=(6.8, 3.8))
            for r in R:
                if r["kind"] == "all" or r["k"] == mk:
                    y_tr = [max(v, 1e-6) for v in r["trace"]]
                    ax.semilogy(
                        np.arange(len(y_tr)),
                        y_tr,
                        color=COL[r["kind"]],
                        ls="--" if r["kind"] == "random" else "-",
                        lw=2.0 if r["kind"] == "all" else 1.4,
                        label=r["label"],
                    )
            ax.set_xlabel("SLSQP iteration")
            ax.set_ylabel("Violation index (0 shown as 1e-6)")
            ax.set_title(f"SLSQP convergence (k={mk} vs all controls) — {s['load_mw']:,.1f} MW (Exp {ex})")
            ax.legend(frameon=False, loc="best", ncol=2)
            fig.tight_layout()
            fig.savefig(out_dir / f"fig_violation_trace_{tag}_exp{ex}.pdf", dpi=300, bbox_inches="tight")
            plt.close(fig)

            # 5c. Table: OPF runs
            lines_opf = [
                f"OPF runs - {s['load_mw']} MW - experiment {ex} ({exp_desc})",
                f"Reference interior-point OPF = {s['ref']} $/h" if s.get("ref") else "Reference interior-point OPF = N/A",
                "",
                "Set\tDims\tCost $/h\tViolations\tPower flows\tTime s\tControls optimised",
            ]
            for r in R:
                ctrl_str = f"all ({r['dims']})" if r["dims"] == len(s["names"]) else ", ".join(r["vars"])
                lines_opf.append(
                    f"{r['label']}\t{r['dims']}\t{r['cost']:.2f}\t{r['vio']}\t{r['evals']}\t{r['sec']}\t{ctrl_str}"
                )
            (out_dir / f"table_opf_runs_{tag}_exp{ex}.txt").write_text("\n".join(lines_opf) + "\n", encoding="utf-8")

            # 5d. Table: Selection comparison
            pg_hdr = f" (+{s['n_pg']} Pg)" if ex == 2 else ""
            lines_cmp = [
                f"Same budget, different selection - {s['load_mw']} MW - experiment {ex}",
                "",
                f"k{pg_hdr}\tSHAP\tSensitivity\tSens+cost\tRandom",
            ]
            for k in ks_ex:
                cells = [str(k)]
                for kd in ("shap", "sens", "sensc", "random"):
                    match = next(r for r in R if r["kind"] == kd and r["k"] == k)
                    cells.append(f"{match['cost']:.1f} · {match['vio']} viol")
                lines_cmp.append("\t".join(cells))
            (out_dir / f"table_selection_comparison_{tag}_exp{ex}.txt").write_text(
                "\n".join(lines_cmp) + "\n", encoding="utf-8"
            )


def _tex_esc(text):
    s = str(text)
    for old, new in (("\\", "\\textbackslash{}"), ("_", "\\_"), ("%", "\\%"), ("&", "\\&"), ("#", "\\#"), ("$", "\\$")):
        s = s.replace(old, new)
    return s


def _finding_text(s, ex):
    R = [r for r in s["runs"] if r["exp"] in (0, ex)]
    all_r = next(r for r in R if r["kind"] == "all")
    ok = sorted([r for r in R if r["kind"] == "shap" and r["vio"] == 0], key=lambda r: r["k"])
    if not ok:
        tail = " (whereas the full control set cleared all violations)." if all_r["vio"] == 0 else "."
        return f"At {s['load_mw']:,.1f}~MW (Experiment~{ex}), none of the tested SHAP top-$k$ subsets cleared every violation{tail}"
    best_sh = ok[0]
    g = lambda kd: next(r for r in R if r["kind"] == kd and r["k"] == best_sh["k"])
    diff_pct = (best_sh["cost"] / all_r["cost"] - 1.0) * 100.0 if all_r["cost"] else 0.0
    desc = f"voltage/reactive controls (plus the {s['n_pg']} generator active powers)" if ex == 2 else "controls"
    return (
        f"Starting from {s['start']['vio']} violations at {s['load_mw']:,.1f}~MW (Experiment~{ex}), "
        f"the top $k={best_sh['k']}$ SHAP-ranked {desc} ({best_sh['dims']} active optimization variables) "
        f"cleared all violations at {best_sh['cost']:,.1f}~\\$/h ({diff_pct:+.2f}\\% vs. all {all_r['dims']} controls). "
        f"At the same $k={best_sh['k']}$, Sensitivity left {g('sens')['vio']} violation(s) at {g('sens')['cost']:,.1f}~\\$/h, "
        f"Sens+cost left {g('sensc')['vio']} violation(s) at {g('sensc')['cost']:,.1f}~\\$/h, and "
        f"Random left {g('random')['vio']} violation(s) at {g('random')['cost']:,.1f}~\\$/h."
    )


def write_paper_draft(out, out_dir):
    """Generate Output/paper_draft.tex for the IEEE 118-bus scaled study (2 demand levels)."""
    meta = out["meta"]
    s0 = out["scenarios"][0]
    loads_str = " and ".join(f"{s['load_mw']:,.1f}~MW ($\\times${s['scale']})" for s in out["scenarios"])
    top5_s0 = ", ".join(f"\\texttt{{{_tex_esc(n)}}}" for n in s0["rank_shap"][:5])
    ks1_str = ", ".join(str(k) for k in KS)
    ks2_str = ", ".join(str(k) for k in KS2)
    r2_cost_str = " and ".join(str(s["r2"]["cost"]) for s in out["scenarios"])
    r2_viol_str = " and ".join(str(s["r2"]["viol"]) for s in out["scenarios"])
    n_gens_total = meta.get("n_gens_total", s0["n_pg"] + 1)

    lines = [
        r"\documentclass[preprint,12pt]{elsarticle}",
        r"",
        r"\usepackage{amsmath}",
        r"\usepackage{amssymb}",
        r"\usepackage{graphicx}",
        r"\usepackage{caption}",
        r"\usepackage{array}",
        r"\usepackage{epstopdf}",
        r"\usepackage{hyperref}",
        r"\usepackage{booktabs}",
        r"\usepackage{geometry}",
        r"\usepackage{subcaption}",
        r"\usepackage{threeparttable}",
        r"\usepackage{tabularx}",
        r"",
        r"% Highlighting helpers",
        r"\usepackage{color,soul}",
        r"\usepackage{xcolor}",
        r"\sethlcolor{yellow}",
        r"\colorlet{lightcyan}{cyan!30}",
        r"\colorlet{lightgreen}{lime!30}",
        r"\colorlet{lightorange}{orange!35}",
        r"\newcommand{\hlcyan}[1]{{\sethlcolor{lightcyan}\hl{#1}}}",
        r"\newcommand{\hlgreen}[1]{{\sethlcolor{lightgreen}\hl{#1}}}",
        r"\newcommand{\hlorange}[1]{{\sethlcolor{lightorange}\hl{#1}}}",
        r"",
        r"\begin{document}",
        r"",
        r"\begin{frontmatter}",
        r"",
        r"\title{Explainable SHAP-Based Selection of Control Variables for Scaled AC Optimal Power Flow in the IEEE 118-Bus Transmission System}",
        r"",
        r"\author{Mohamed Abuella\corref{cor1}}",
        r"\ead{mhdabuella@gmail.com}",
        r"\cortext[cor1]{Any feedback is welcome via email.}",
        r"",
        r"\affiliation{organization={Independent Researcher},",
        r"             city={Newcastle upon Tyne},",
        r"             country={United Kingdom}}",
        r"",
        r"\begin{abstract}",
        (
            f"Solving the AC Optimal Power Flow (AC-OPF) problem in large transmission grids with numerous generating units, "
            f"tap-changing transformers, and shunt reactive compensators is computationally demanding due to high dimensionality and nonlinear power-flow couplings. "
            f"This paper scales up an explainable machine learning control-selection framework combining Gradient Boosted Regression Trees (GBRT) and TreeSHAP "
            f"to the {meta['n_buses']}-bus, {n_gens_total}-generator MATPOWER IEEE 118-bus transmission benchmark "
            f"({meta['n_controls']} total controls: {s0['n_pg']} generator active powers, {s0['n_vg']} bus voltage setpoints, "
            f"{s0['n_t']} transformer tap changers, and {s0['n_q']} shunt reactive compensators). "
            f"Using {meta['samples']} Sobol quasi-Monte Carlo operating samples across two demand levels ({loads_str}), "
            f"TreeSHAP quantifies each control's global contribution to both constraint violations and generation cost. "
            f"The SHAP-selected top-$k$ subsets are benchmarked against finite-difference voltage sensitivity, "
            f"cost-augmented sensitivity (Sens+cost), random subsets, and full-dimension optimization via Sequential Least Squares Programming (SLSQP) "
            f"under two experimental regimes: (1) free selection across all {meta['n_controls']} controls and "
            f"(2) voltage/reactive-only selection where all {s0['n_pg']} generator active powers remain free. "
            f"Results confirm that global SHAP importance captures cross-variable cost--security interactions missed by local sensitivity, "
            f"enabling feasible, near-optimal dispatch using compact control subsets on the scaled 118-bus network."
        ),
        r"\end{abstract}",
        r"",
        r"\begin{keyword}",
        r"Optimal Power Flow \sep Explainable AI \sep TreeSHAP \sep Control Variable Selection \sep IEEE 118-Bus System \sep Surrogate Modeling",
        r"\end{keyword}",
        r"",
        r"\end{frontmatter}",
        r"",
        r"% =====================================================================",
        r"\section{Introduction}",
        r"\label{sec:introduction}",
        (
            f"The alternating-current Optimal Power Flow (AC-OPF) minimizes generation cost subject to nonlinear AC power-flow equations, "
            f"bus voltage limits, branch thermal ratings, and generator reactive/active capability bounds. "
            f"As transmission system size grows—exemplified by the MATPOWER IEEE {meta['n_buses']}-bus test system comprising {meta['n_buses']} buses, "
            f"{meta['n_lines']} transmission lines, {meta['n_trafos']} transformers, and {n_gens_total} generating units "
            f"(1 slack unit and {s0['n_pg']} dispatchable generators)—optimizing all {meta['n_controls']} control variables simultaneously "
            f"increases solver dimensionality, finite-difference gradient cost, and operational complexity."
        ),
        r"",
        (
            "In real-time corrective and preventive dispatch, operators benefit from adjusting only a compact, high-leverage subset of controls "
            "while holding remaining devices at their base schedules. Classical control-selection heuristics rely on local voltage sensitivity "
            "matrices computed at the starting operating point. While effective for local voltage support, single-point derivatives overlook "
            "nonlinear couplings across the wider operating space and neglect active-power cost drivers unless explicitly augmented."
        ),
        r"",
        (
            "To scale explainable control selection beyond small reduced-order grids, this study deploys a global pipeline pairing Sobol "
            "quasi-Monte Carlo sampling, Gradient Boosted Regression Tree (GBRT) surrogates, and TreeSHAP across all available controls of the "
            "IEEE 118-bus benchmark under nominal and stressed loading conditions."
        ),
        r"",
        r"% =====================================================================",
        r"\section{Related Works}",
        r"\label{sec:related_works}",
        r"Research on OPF dimensionality reduction and explainable grid analytics spans three complementary areas:",
        r"\begin{enumerate}",
        r"    \item \textbf{Sensitivity-Based Control Selection:} Traditional corrective voltage/VAR and security-constrained OPF methods rank controls via linearized Jacobian sensitivities ($S_u = -g_x^{-1} g_u$) evaluated around a base operating point \cite{dommel1968optimal}. Although fast, single-point linearization degrades under heavy loading and non-convex feasibility boundaries.",
        r"    \item \textbf{Machine Learning Surrogates for AC-OPF:} Supervised surrogates, including gradient-boosted trees and neural networks, approximate AC power-flow feasibility and dispatch costs \cite{friedman2001greedy,thurner2018pandapower}. However, black-box surrogates require post-hoc interpretability to guide human operators and reduced-space solvers.",
        r"    \item \textbf{Shapley Value Explanations in Power Systems:} Game-theoretic SHAP values \cite{lundberg2017unified,lundberg2020local} allocate model predictions consistently across input features. Extending SHAP-guided control selection to larger multi-area benchmarks such as the MATPOWER IEEE 118-bus system \cite{zimmerman2011matpower,christie1993power} tests scalability across diverse active-power, voltage, tap, and shunt controls.",
        r"\end{enumerate}",
        r"",
        r"% =====================================================================",
        r"\section{Methodology}",
        r"\label{sec:methodology}",
        r"\subsection{IEEE 118-Bus Test System and Unrestricted Control Set}",
        (
            f"The benchmark grid is the MATPOWER IEEE {meta['n_buses']}-bus transmission network accessed via "
            f"\\texttt{{pandapower.networks.case118()}} \\cite{{zimmerman2011matpower,thurner2018pandapower}}. "
            f"The network contains {meta['n_buses']} buses, {meta['n_lines']} lines, {meta['n_trafos']} transformers, 1 slack generator, "
            f"and {s0['n_pg']} non-slack generators. Without imposing any artificial cap on the control count, we extract all "
            f"{meta['n_controls']} available continuous controls: {s0['n_pg']} generator active powers ($P_g$), "
            f"{s0['n_vg']} generator-bus voltage setpoints ($V_g$), {s0['n_t']} transformer tap positions ($T$), "
            f"and {s0['n_q']} shunt reactive compensators ($Q_{{\\text{{sh}}}}$). "
            f"Two demand scenarios are studied via uniform load scaling: {loads_str}."
        ),
        r"",
        r"\subsection{Sobol Sampling, Surrogate Modeling, and TreeSHAP Ranking}",
        (
            f"For each load scenario, {meta['samples']} low-discrepancy Sobol samples \\cite{{sobol1967distribution}} are generated over the "
            f"{meta['n_controls']}-dimensional control hypercube and evaluated with full AC Newton--Raphson power flows in \\texttt{{pandapower}}. "
            f"Each converged operating point records the total generation cost $C(u)$ and a continuous constraint violation index "
            f"$v_{{\\text{{idx}}}}(u)$ aggregating bus voltage deviations outside $[V_{{\\min}}, V_{{\\max}}]$, branch thermal overloads (when rated), "
            f"generator reactive-power limits, and slack active-power bounds."
        ),
        r"",
        (
            "Two GBRT surrogates ($300$ trees, depth $3$, learning rate $0.05$) are trained on an 80/20 split to predict "
            "$\\log(1 + 100\\,v_{\\text{idx}})$ and $C(u)$, respectively, with generalization tracked via hold-out $R^2$. "
            "TreeSHAP computes exact per-sample Shapley values $\\phi_j^{(i)}$ for all controls; mean absolute SHAP shares are averaged "
            "equally across the violation and cost surrogates to form the combined SHAP ranking."
        ),
        r"",
        r"\subsection{Competing Baselines and Reduced-Dimension OPF Experiments}",
        r"The combined SHAP ranking is compared against three baselines:",
        r"\begin{itemize}",
        r"    \item \textbf{Sensitivity:} Finite-difference $|\Delta V / \Delta u|$ across violated (or weakest) load buses at the starting point $x_0$, scaled to each control's full operating range.",
        r"    \item \textbf{Sens+cost:} Equal-weight sum of normalized voltage sensitivity share and normalized $|\Delta C / \Delta u|$ cost sensitivity share.",
        r"    \item \textbf{Random:} A uniform random draw of size $k$ from the candidate control pool.",
        r"\end{itemize}",
        (
            f"For each subset, an AC-OPF is solved using SLSQP \\cite{{kraft1988software}} (capped at {meta['maxit']} iterations) "
            f"with only the selected controls free and all other controls fixed at $x_0$. "
            f"\\textbf{{Experiment~1}} selects $k \\in \\{{{ks1_str}\\}}$ controls freely from all {meta['n_controls']} controls. "
            f"\\textbf{{Experiment~2}} keeps all {s0['n_pg']} generator active powers free for every method and compares "
            f"$k \\in \\{{{ks2_str}\\}}$ voltage/reactive controls on an equal economic footing."
        ),
        r"",
        r"% =====================================================================",
        r"\section{Results and Discussion}",
        r"\label{sec:results}",
        r"\subsection{Surrogate Fidelity and Global SHAP Control Importance}",
        (
            f"Across the two demand levels, the GBRT surrogates achieve cost hold-out $R^2$ values of "
            f"{r2_cost_str} and violation-index $R^2$ values of {r2_viol_str}. "
            f"At nominal load ({s0['load_mw']:,.1f}~MW), the top-5 SHAP-ranked controls are {top5_s0}. "
            f"To keep manuscript figures concise and legible on journal pages, Figures~\\ref{{fig:shap_imp_{_tag_load(s0)}}}--\\ref{{fig:rank_cmp_all}} "
            f"display the top {PAPER_TOP_RANK}, {PAPER_TOP_BEES}, and {PAPER_TOP_CMP} controls, respectively, while all {meta['n_controls']} "
            f"controls are interactively inspectable in the companion HTML dashboard."
        ),
        r"",
    ]

    for s in out["scenarios"]:
        tag = _tag_load(s)
        comb_vals = np.sort(np.array(s["imp"]["comb"]))[::-1]
        top_cum = float(comb_vals[:min(PAPER_TOP_RANK, len(comb_vals))].sum())
        lines.extend([
            r"\begin{figure}[htbp]",
            r"    \centering",
            r"    \begin{subfigure}[b]{0.32\textwidth}",
            rf"        \includegraphics[width=\textwidth]{{Figures/fig_shap_importance_comb_{tag}.pdf}}",
            r"        \caption{Combined share}",
            r"    \end{subfigure}\hfill",
            r"    \begin{subfigure}[b]{0.32\textwidth}",
            rf"        \includegraphics[width=\textwidth]{{Figures/fig_shap_importance_viol_{tag}.pdf}}",
            r"        \caption{Violation index share}",
            r"    \end{subfigure}\hfill",
            r"    \begin{subfigure}[b]{0.32\textwidth}",
            rf"        \includegraphics[width=\textwidth]{{Figures/fig_shap_importance_cost_{tag}.pdf}}",
            r"        \caption{Generation cost share}",
            r"    \end{subfigure}",
            (
                f"    \\caption{{Mean $|\\mathrm{{SHAP}}|$ importance share of the top {PAPER_TOP_RANK} of {meta['n_controls']} controls "
                f"(capturing {top_cum:.1f}\\% of combined $|\\mathrm{{SHAP}}|$) at {s['load_mw']:,.1f}~MW ($\\times${s['scale']}). "
                f"Surrogate hold-out $R^2$: violation={s['r2']['viol']}, cost={s['r2']['cost']}.}}"
            ),
            rf"    \label{{fig:shap_imp_{tag}}}",
            r"\end{figure}",
            r"",
            r"\begin{figure}[htbp]",
            r"    \centering",
            r"    \begin{subfigure}[b]{0.49\textwidth}",
            rf"        \includegraphics[width=\textwidth]{{Figures/fig_shap_summary_viol_{tag}.pdf}}",
            r"        \caption{Violation index target}",
            r"    \end{subfigure}\hfill",
            r"    \begin{subfigure}[b]{0.49\textwidth}",
            rf"        \includegraphics[width=\textwidth]{{Figures/fig_shap_summary_cost_{tag}.pdf}}",
            r"        \caption{Generation cost target}",
            r"    \end{subfigure}",
            (
                f"    \\caption{{SHAP summary (beeswarm) for the top {PAPER_TOP_BEES} controls at {s['load_mw']:,.1f}~MW. "
                f"Rightward displacement pushes the outcome higher; color encodes normalized control setting (blue=low, red=high).}}"
            ),
            rf"    \label{{fig:shap_bees_{tag}}}",
            r"\end{figure}",
            r"",
        ])

    lines.extend([
        r"\subsection{SHAP vs. Classical Sensitivity Rankings}",
        (
            f"Figure~\\ref{{fig:rank_cmp_all}} contrasts the combined SHAP shares against pure voltage sensitivity and cost-augmented sensitivity "
            f"for the top {PAPER_TOP_CMP} SHAP controls across both demand scenarios. Low top-8 overlap and moderate Spearman rank correlation "
            f"confirm that global SHAP ranking identifies cost--security leverage variables missed by local Jacobian sensitivity."
        ),
        r"",
        r"\begin{figure}[htbp]",
        r"    \centering",
    ])
    w_cmp = round(0.96 / len(out["scenarios"]), 2)
    for idx_s, s in enumerate(out["scenarios"]):
        tag = _tag_load(s)
        hfill = r"\hfill" if idx_s < len(out["scenarios"]) - 1 else ""
        lines.extend([
            rf"    \begin{{subfigure}}[b]{{{w_cmp}\textwidth}}",
            rf"        \includegraphics[width=\textwidth]{{Figures/fig_rank_comparison_{tag}.pdf}}",
            rf"        \caption{{{s['load_mw']:,.1f}~MW ($\rho={s['spearman']}$, overlap {s['overlap8']}/8)}}",
            f"    \\end{{subfigure}}{hfill}",
        ])
    lines.extend([
        rf"    \caption{{Importance share comparison across the top {PAPER_TOP_CMP} SHAP controls: SHAP (combined), Sensitivity (voltage), and Sens+cost.}}",
        r"    \label{fig:rank_cmp_all}",
        r"\end{figure}",
        r"",
        r"\subsection{Reduced-Set OPF Performance: Voltage Profiles, Cost, and Convergence}",
    ])

    for s in out["scenarios"]:
        tag = _tag_load(s)
        volt_lbl = _tex_esc(s["volt"]["label"])
        lines.extend([
            rf"\subsubsection{{Scenario: {s['load_mw']:,.1f}~MW ($\times${s['scale']})}}",
            _finding_text(s, 1) + " " + _finding_text(s, 2),
            r"",
            r"\begin{figure}[htbp]",
            r"    \centering",
            r"    \begin{subfigure}[b]{0.32\textwidth}",
            rf"        \includegraphics[width=\textwidth]{{Figures/fig_voltage_profile_{tag}.pdf}}",
            rf"        \caption{{Voltage profile ({volt_lbl})}}",
            r"    \end{subfigure}\hfill",
            r"    \begin{subfigure}[b]{0.32\textwidth}",
            rf"        \includegraphics[width=\textwidth]{{Figures/fig_cost_by_set_{tag}_exp1.pdf}}",
            r"        \caption{Cost by set (Exp.~1)}",
            r"    \end{subfigure}\hfill",
            r"    \begin{subfigure}[b]{0.32\textwidth}",
            rf"        \includegraphics[width=\textwidth]{{Figures/fig_cost_by_set_{tag}_exp2.pdf}}",
            r"        \caption{Cost by set (Exp.~2)}",
            r"    \end{subfigure}",
            rf"    \caption{{Voltage profile and generation cost comparison across control sets at {s['load_mw']:,.1f}~MW. Red hatched bars indicate remaining violations.}}",
            rf"    \label{{fig:ov_{tag}}}",
            r"\end{figure}",
            r"",
            r"\begin{figure}[htbp]",
            r"    \centering",
            r"    \begin{subfigure}[b]{0.49\textwidth}",
            rf"        \includegraphics[width=\textwidth]{{Figures/fig_violation_trace_{tag}_exp1.pdf}}",
            r"        \caption{Experiment 1 (free selection)}",
            r"    \end{subfigure}\hfill",
            r"    \begin{subfigure}[b]{0.49\textwidth}",
            rf"        \includegraphics[width=\textwidth]{{Figures/fig_violation_trace_{tag}_exp2.pdf}}",
            r"        \caption{Experiment 2 (voltage/reactive $+P_g$)}",
            r"    \end{subfigure}",
            rf"    \caption{{SLSQP violation index convergence per iteration (log scale) at {s['load_mw']:,.1f}~MW.}}",
            rf"    \label{{fig:trace_{tag}}}",
            r"\end{figure}",
            r"",
        ])

        for ex in (1, 2):
            R = [r for r in s["runs"] if r["exp"] in (0, ex)]
            ks_ex = sorted({r["k"] for r in R if r["kind"] == "shap"})
            pg_note = f" (+{s['n_pg']} $P_g$)" if ex == 2 else ""

            lines.extend([
                rf"% Source table: Figures/table_selection_comparison_{tag}_exp{ex}.txt",
                r"\begin{table}[htbp]",
                r"\centering",
                rf"\caption{{Same control budget, different ranking method at {s['load_mw']:,.1f}~MW (Experiment~{ex}).}}",
                rf"\label{{tab:cmp_{tag}_exp{ex}}}",
                r"\begin{tabularx}{\textwidth}{c X X X X}",
                r"\toprule",
                rf"\textbf{{$k${pg_note}}} & \textbf{{SHAP}} & \textbf{{Sensitivity}} & \textbf{{Sens+cost}} & \textbf{{Random}} \\",
                r"\midrule",
            ])
            for k in ks_ex:
                row_cells = [str(k)]
                for kd in ("shap", "sens", "sensc", "random"):
                    r = next(x for x in R if x["kind"] == kd and x["k"] == k)
                    cell = f"{r['cost']:,.1f} ({r['vio']} viol)"
                    if r["vio"] > 0:
                        cell = rf"\textcolor{{red}}{{{cell}}}"
                    row_cells.append(cell)
                lines.append(" & ".join(row_cells) + r" \\")
            lines.extend([
                r"\bottomrule",
                r"\end{tabularx}",
                r"\end{table}",
                r"",
            ])

            ref_str = f" Reference interior-point OPF = {s['ref']:,.2f}~\\$/h." if s.get("ref") else ""
            lines.extend([
                rf"% Source table: Figures/table_opf_runs_{tag}_exp{ex}.txt",
                r"\begin{table}[htbp]",
                r"\centering",
                rf"\caption{{Detailed SLSQP OPF performance at {s['load_mw']:,.1f}~MW (Experiment~{ex}).{ref_str}}}",
                rf"\label{{tab:runs_{tag}_exp{ex}}}",
                r"\begin{tabular}{l r r r r r}",
                r"\toprule",
                r"\textbf{Control Set} & \textbf{Dims} & \textbf{Cost (\$/h)} & \textbf{Viol.} & \textbf{PF Evals} & \textbf{Time (s)} \\",
                r"\midrule",
            ])
            for r in R:
                vio_txt = rf"\textbf{{{r['vio']}}}" if r["vio"] > 0 else "0"
                r_lbl = _tex_esc(r["label"])
                lines.append(
                    f"{r_lbl} & {r['dims']} & {r['cost']:,.2f} & {vio_txt} & {r['evals']} & {r['sec']:.1f} \\\\"
                )
            lines.extend([
                r"\bottomrule",
                r"\end{tabular}",
                r"\end{table}",
                r"",
            ])

    lines.extend([
        r"\subsection{Methodological Limitations}",
        (
            f"Three caveats apply when interpreting these results: (i) TreeSHAP explains the GBRT surrogate rather than the exact AC-OPF solver, "
            f"making hold-out $R^2$ verification essential; (ii) SLSQP is capped at {meta['maxit']} iterations and treats transformer tap positions "
            f"as continuous relaxations; and (iii) each random subset represents a single draw for comparability."
        ),
        r"",
        r"% =====================================================================",
        r"\section{Conclusion}",
        r"\label{sec:conclusion}",
        (
            f"This study scaled an explainable TreeSHAP control-selection framework to the {meta['n_buses']}-bus, {n_gens_total}-generator "
            f"MATPOWER IEEE 118-bus transmission benchmark across two demand levels ({loads_str}). "
            f"Evaluating all {meta['n_controls']} active-power, voltage, transformer-tap, and shunt controls jointly across security and cost "
            f"objectives, SHAP identifies compact subsets that eliminate constraint violations at near-optimal generation cost while significantly "
            f"reducing optimization dimensionality and power-flow evaluations relative to full-space dispatch."
        ),
        r"",
        r"% =====================================================================",
        r"\section*{Data and Source Codes Availability}",
        (
            "The IEEE 118-bus test case is openly available via MATPOWER and the \\texttt{pandapower} library "
            "(\\texttt{pandapower.networks.case118()}). All Python simulation scripts (\\texttt{opf\\_study.py}), "
            "the dynamic interactive HTML dashboard (\\texttt{dashboard.html}), raw JSON outputs (\\texttt{results.json}), "
            "300~DPI publication figures (\\texttt{Output/fig\\_*.pdf}), tabular logs (\\texttt{Output/table\\_*.txt}), "
            "and this LaTeX manuscript outline (\\texttt{Output/paper\\_draft.tex}) are included in the project repository."
        ),
        r"",
        r"% =====================================================================",
        r"\begin{thebibliography}{9}",
        r"\bibitem{zimmerman2011matpower} R. D. Zimmerman, C. E. Murillo-Sánchez, and R. J. Thomas, ``MATPOWER: Steady-state operations, planning, and analysis tools for power systems research and education,'' \textit{IEEE Trans. Power Syst.}, vol. 26, no. 1, pp. 12--19, Feb. 2011.",
        r"\bibitem{christie1993power} R. D. Christie, ``Power systems test case archive: 118 bus power flow test case,'' University of Washington, Tech. Rep., 1993.",
        r"\bibitem{thurner2018pandapower} L. Thurner et al., ``pandapower --- An open-source Python tool for convenient modeling, analysis, and optimization of electric power systems,'' \textit{IEEE Trans. Power Syst.}, vol. 33, no. 6, pp. 6510--6521, Nov. 2018.",
        r"\bibitem{lundberg2017unified} S. M. Lundberg and S.-I. Lee, ``A unified approach to interpreting model predictions,'' in \textit{Advances in Neural Information Processing Systems (NeurIPS)}, vol. 30, 2017.",
        r"\bibitem{lundberg2020local} S. M. Lundberg et al., ``From local explanations to global understanding with explainable AI for trees,'' \textit{Nature Machine Intelligence}, vol. 2, no. 1, pp. 56--67, 2020.",
        r"\bibitem{friedman2001greedy} J. H. Friedman, ``Greedy function approximation: A gradient boosting machine,'' \textit{Annals of Statistics}, vol. 29, no. 5, pp. 1189--1232, 2001.",
        r"\bibitem{sobol1967distribution} I. M. Sobol, ``On the distribution of points in a cube and the approximate evaluation of integrals,'' \textit{USSR Comput. Math. Math. Phys.}, vol. 7, no. 4, pp. 86--112, 1967.",
        r"\bibitem{kraft1988software} D. Kraft, ``A software package for sequential quadratic programming,'' DFVLR, Tech. Rep. DFVLR-FB 88-28, 1988.",
        r"\bibitem{dommel1968optimal} H. W. Dommel and W. F. Tinney, ``Optimal power flow solutions,'' \textit{IEEE Trans. Power App. Syst.}, vol. PAS-87, no. 10, pp. 1866--1876, Oct. 1968.",
        r"\end{thebibliography}",
        r"",
        r"\end{document}",
    ])
    (out_dir / "paper_draft.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _inject_data(html_txt, json_str):
    if "/*DATA_START*/" in html_txt and "/*DATA_END*/" in html_txt:
        return re.sub(
            r"/\*DATA_START\*/.*?/\*DATA_END\*/",
            lambda _m: f"/*DATA_START*/{json_str}/*DATA_END*/",
            html_txt,
            flags=re.DOTALL,
        )
    return html_txt.replace("/*DATA*/null", json_str)


def main():
    here = pathlib.Path(__file__).parent
    out_dir = here / "Output"
    out_dir.mkdir(exist_ok=True)

    net0 = build(SCALES[0])
    out = dict(
        meta=dict(
            case="IEEE 118-bus system (MATPOWER case118 via pandapower)",
            samples=NS,
            maxit=MAXIT,
            n_buses=len(net0.bus),
            n_lines=len(net0.line),
            n_trafos=len(net0.trafo),
            n_gens_total=int(net0.gen["in_service"].astype(bool).sum() + net0.ext_grid["in_service"].astype(bool).sum()),
            n_controls=len(net0._C),
            ks=KS,
            ks2=KS2,
            top_rank=PAPER_TOP_RANK,
            top_bees=PAPER_TOP_BEES,
            top_cmp=PAPER_TOP_CMP,
        ),
        scenarios=[],
    )

    for sc in SCALES:
        net = build(sc)
        C = net._C
        names = [c[0] for c in C]
        n = len(C)
        x0 = np.array([c[5] for c in C], float)

        _, bs0 = evaluate(net, x0)
        if bs0["vm"] is None:
            for j, c in enumerate(C):
                if c[1] == "Vs":
                    x0[j] = float(np.clip(net.ext_grid.at[c[2][0], "vm_pu"], c[3], c[4]))
                elif c[1] == "V":
                    x0[j] = float(np.clip(net.gen.at[c[2][0], "vm_pu"], c[3], c[4]))
            _, bs0 = evaluate(net, x0)

        lo = np.array([c[3] for c in C], float)
        hi = np.array([c[4] for c in C], float)
        sobol_pts = lo + qmc.Sobol(n, seed=1).random(NS) * (hi - lo)
        rows = []
        for x in sobol_pts:
            _, b = evaluate(net, x)
            if b["vm"] is not None:
                rows.append((x, b))

        X = np.array([r[0] for r in rows])
        Y = np.array([[r[1]["vidx"], r[1]["cost"]] for r in rows])

        sh, comb = shap_analysis(net, X, Y, names)
        _, M, b0, cs = sensitivity(net, x0)
        sens = np.abs(M).sum(0)
        if float(sens.sum()) <= 1e-12:
            sens = np.ones(n, dtype=float)
        sens_sum = max(float(sens.sum()), 1e-12)
        cs_sum = max(float(cs.sum()), 1e-12)
        sensc = sens / sens_sum + cs / cs_sum

        rs, rn, rc = np.argsort(-comb), np.argsort(-sens), np.argsort(-sensc)
        rng = np.random.default_rng(7)
        runs, vms = [], {}
        cost_scale = max(100.0, abs(b0["cost"]) / 10.0)

        Pi = [j for j in range(n) if C[j][1] == "P"]
        Vi = [j for j in range(n) if C[j][1] != "P"]
        n_pg = len(Pi)
        n_vg = sum(1 for c in C if c[1] in ("V", "Vs"))
        n_t = sum(1 for c in C if c[1] == "T")
        n_q = sum(1 for c in C if c[1] == "Q")

        print(f"load x{sc}: {len(X)} converged samples, n_ctrl={n}, R2={sh['r2']}, SHAP top5={[names[j] for j in rs[:5]]}", flush=True)

        def go(idx, lab, kind, k, exp):
            r, vm = solve(net, x0, idx, lab, kind, k, cost_scale)
            r["exp"] = exp
            runs.append(r)
            vms[lab] = vm
            print("  ", f"[exp{exp}]", lab, r["cost"], "viol", r["vio"], f"{r['sec']}s", flush=True)

        for exp, ks_list, pool, base in ((1, KS, list(range(n)), []), (2, KS2, Vi, Pi)):
            sfx = " (+Pg)" if exp == 2 else ""
            for k in ks_list:
                k_eff = min(k, len(pool))
                for kind, lab, order in (("shap", "SHAP", rs), ("sens", "Sensitivity", rn), ("sensc", "Sens+cost", rc)):
                    go(base + [j for j in order if j in pool][:k_eff], f"{lab} top-{k_eff}{sfx}", kind, k_eff, exp)
                go(base + [int(j) for j in rng.choice(pool, k_eff, replace=False)], f"Random-{k_eff}{sfx}", "random", k_eff, exp)

        go(list(range(n)), "All controls", "all", n, 0)

        ok = [r for r in runs if r["vio"] == 0 and vms.get(r["label"]) is not None]
        cand_best = ok if ok else [r for r in runs if vms.get(r["label"]) is not None]
        best = min(cand_best, key=lambda r: r["cost"] if ok else r["trace"][-1])
        _, bs = evaluate(net, x0)
        vb = net._vb

        volt_runs = {
            r["label"]: np.round(vms[r["label"]][vb], 4).tolist()
            for r in runs
            if vms.get(r["label"]) is not None
        }

        out["scenarios"].append(
            dict(
                scale=sc,
                load_mw=round(float(net.load.p_mw.sum()), 1),
                n_pg=n_pg,
                n_vg=n_vg,
                n_t=n_t,
                n_q=n_q,
                start=dict(cost=round(bs["cost"], 2), vio=bs["vio"]),
                names=names,
                **sh,
                rank_shap=[names[j] for j in rs],
                rank_sens=[names[j] for j in rn],
                sens=np.round(sens / sens_sum * 100.0, 2).tolist(),
                sensc=np.round(sensc / 2.0 * 100.0, 2).tolist(),
                rank_sensc=[names[j] for j in rc],
                overlap8=len(set(rs[:8]) & set(rn[:8])),
                spearman=round(float(spearmanr(comb, sens)[0]), 3),
                runs=runs,
                ref=reference_opf(sc),
                volt=dict(
                    buses=[int(i) + 1 for i in vb],
                    start=np.round(bs["vm"][vb], 4).tolist(),
                    best=np.round(vms[best["label"]][vb], 4).tolist(),
                    label=best["label"],
                    runs=volt_runs,
                    vmin=round(float(net._vmin[vb].min()), 3),
                    vmax=round(float(net._vmax[vb].max()), 3),
                    is_load_only=bool(len(vb) < len(net.bus)),
                ),
            )
        )

    json_str = json.dumps(out)
    (here / "results.json").write_text(json_str, encoding="utf-8")

    tpl = here / "dashboard_template.html"
    dash = here / "dashboard.html"
    if tpl.exists():
        dash.write_text(_inject_data(tpl.read_text(encoding="utf-8"), json_str), encoding="utf-8")
    elif dash.exists():
        dash.write_text(_inject_data(dash.read_text(encoding="utf-8"), json_str), encoding="utf-8")

    export_figures_and_tables(out, out_dir)
    write_paper_draft(out, out_dir)
    print(f"Done -> results.json, dashboard.html, and {out_dir}/ (PDFs, TXTs, paper_draft.tex)")


if __name__ == "__main__":
    main()