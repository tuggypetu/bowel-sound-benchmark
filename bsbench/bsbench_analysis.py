"""Analysis of saved benchmark runs: metrics, leakage gaps, duplicate effect,
Celik protocol ablation, per-subject statistics and clinical agreement.
Needs numpy, pandas, scipy and scikit-learn (all on Colab)."""
import glob
import json
import os

import numpy as np
import pandas as pd

import bsbench_core as core

MODEL_LABEL = {"crnn": "CRNN (Ficek)", "cdnn": "CDNN (Ficek)", "celik": "CWT-CNN (Celik)",
               "hubert": "HuBERT + head", "celik_ovl": "CWT-CNN, overlap framing",
               "celik_ovl_b16": "CWT-CNN, overlap framing, batch 16"}
UNIFORM_MODELS = ("crnn", "cdnn", "celik", "hubert")


# ==========================================================================
# Celik (2026) post-processing, copied from the released training script:
# calibration (temperature vs isotonic) and smoothing / hysteresis variants,
# each chosen by validation ACCURACY, applied per file.
# ==========================================================================
PROB_SMOOTH_KERNELS = [3, 5, 7, 9, 11]
BIN_SMOOTH_GRID = [(3, 1, 0), (3, 1, 1), (3, 2, 1), (5, 1, 0), (5, 2, 0), (5, 2, 1), (7, 2, 1), (9, 2, 2)]
HYST_GRID = [(th, max(0.05, th - dl), 1, 1) for th in [0.55, 0.60, 0.65, 0.70, 0.75] for dl in [0.10, 0.15]]


def _borders(fn):
    fn = np.asarray(fn); cut = np.r_[0, np.where(fn[1:] != fn[:-1])[0] + 1, len(fn)]
    return list(zip(cut[:-1], cut[1:] - 1))


def _best_thr_acc(y, p):
    ths = np.unique(np.r_[np.linspace(0.01, 0.99, 99), p])
    accs = [((p >= t) == y).mean() for t in ths]
    i = int(np.argmax(accs)); return float(accs[i]), float(ths[i])


def _prob_smooth(p, fn, k):
    from scipy.ndimage import median_filter
    out = p.astype(float).copy()
    for a, b in _borders(fn):
        out[a:b + 1] = median_filter(out[a:b + 1], size=k, mode="nearest")
    return out


def _bin_smooth(pred, fn, kernel, min_len, min_gap):
    from scipy.ndimage import median_filter
    out = pred.astype(int).copy()
    for a, b in _borders(fn):
        block = median_filter(out[a:b + 1], size=kernel, mode="nearest")
        rs = None
        for k in range(len(block) + 1):
            if k < len(block) and block[k] == 1 and rs is None:
                rs = k
            if (k == len(block) or block[k] == 0) and rs is not None:
                if k - rs < min_len:
                    block[rs:k] = 0
                rs = None
        if min_gap > 0:
            idx = np.where(block == 1)[0]
            if idx.size:
                grp = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
                for g1, g2 in zip(grp, grp[1:]):
                    if g2[0] - g1[-1] - 1 <= min_gap:
                        block[g1[-1]:g2[0] + 1] = 1
        out[a:b + 1] = block
    return out


def _hysteresis(p, fn, t_high, t_low, min_len, min_gap):
    out = np.zeros(len(p), int)
    for a, b in _borders(fn):
        q = p[a:b + 1]; pred = np.zeros(len(q), int); i = 0
        while i < len(q):
            if q[i] >= t_high:
                j = i + 1
                while j < len(q) and q[j] >= t_low:
                    j += 1
                if j - i >= min_len:
                    pred[i:j] = 1
                i = j
            else:
                i += 1
        if min_gap > 0:
            idx = np.where(pred == 1)[0]
            if idx.size:
                grp = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
                for g1, g2 in zip(grp, grp[1:]):
                    if g2[0] - g1[-1] - 1 <= min_gap:
                        pred[g1[-1]:g2[0] + 1] = 1
        out[a:b + 1] = pred
    return out


def celik_postprocess(z_val, y_val, fn_val, z_te, fn_te):
    from scipy.optimize import minimize
    from sklearn.isotonic import IsotonicRegression
    sig = lambda z: 1 / (1 + np.exp(-z))
    y_val = np.asarray(y_val).astype(int)

    def nll(T):
        p = np.clip(sig(z_val / np.clip(T[0], 1e-2, 100)), 1e-7, 1 - 1e-7)
        return -(y_val * np.log(p) + (1 - y_val) * np.log(1 - p)).mean()
    T = float(minimize(nll, x0=[1.0], method="L-BFGS-B", bounds=[(0.05, 20.0)]).x[0])
    pvT, ptT = sig(z_val / T), sig(z_te / T)
    accT, _ = _best_thr_acc(y_val, pvT)
    iso = IsotonicRegression(out_of_bounds="clip").fit(sig(z_val), y_val)
    pvI, ptI = iso.transform(sig(z_val)), iso.transform(sig(z_te))
    accI, _ = _best_thr_acc(y_val, pvI)
    pv, pt, cal = (pvI, ptI, "isotonic") if accI > accT else (pvT, ptT, "temperature")

    best_score, thr = _best_thr_acc(y_val, pv)
    strat, params, base_kind, base_k, cache_p = "RAW", dict(thr=thr), "raw", None, pv
    for k in PROB_SMOOTH_KERNELS:
        pvs = _prob_smooth(pv, fn_val, k); s, t = _best_thr_acc(y_val, pvs)
        if s > best_score:
            best_score, strat, params, base_kind, base_k, cache_p = s, "PROB_SMOOTH", dict(kernel=k, thr=t), "prob", k, pvs
    s0, base_thr = _best_thr_acc(y_val, cache_p); base_mask = (cache_p >= base_thr).astype(int)
    for k, ml, mg in BIN_SMOOTH_GRID:
        s = (_bin_smooth(base_mask, fn_val, k, ml, mg) == y_val).mean()
        if s > best_score:
            best_score, strat, params = s, "BIN_SMOOTH", dict(kernel=k, min_len=ml, min_gap=mg, thr_base=base_thr)
    for th, tl, ml, mg in HYST_GRID:
        s = (_hysteresis(cache_p, fn_val, th, tl, ml, mg) == y_val).mean()
        if s > best_score:
            best_score, strat, params = s, "HYSTERESIS", dict(t_high=th, t_low=tl, min_len=ml, min_gap=mg)

    pt_base = _prob_smooth(pt, fn_te, base_k) if base_kind == "prob" else pt
    if strat == "RAW":
        pred, probs = (pt >= params["thr"]).astype(int), pt
    elif strat == "PROB_SMOOTH":
        probs = _prob_smooth(pt, fn_te, params["kernel"]); pred = (probs >= params["thr"]).astype(int)
    elif strat == "BIN_SMOOTH":
        probs = pt_base
        pred = _bin_smooth((pt_base >= params["thr_base"]).astype(int), fn_te, params["kernel"], params["min_len"], params["min_gap"])
    else:
        probs = pt_base
        pred = _hysteresis(pt_base, fn_te, params["t_high"], params["t_low"], params["min_len"], params["min_gap"])
    return dict(pred=pred, probs=probs, strategy=strat, calibration=cal, params=params)


# ==========================================================================
# Per-run evaluation
# ==========================================================================
def load_runs(run_dir):
    runs = []
    for js in sorted(glob.glob(os.path.join(run_dir, "*.json"))):
        info = json.load(open(js))
        npz = js[:-5] + ".npz"
        if os.path.exists(npz):
            info["arrays"] = dict(np.load(npz, allow_pickle=False))
            runs.append(info)
    return runs


def _counts_metrics(c):
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    return dict(precision=tp / (tp + fp) if tp + fp else 0.0, sensitivity=tp / (tp + fn) if tp + fn else 0.0,
                specificity=tn / (tn + fp) if tn + fp else 0.0, f1=core.f1_from_counts(c))


def evaluate_run(run, idx, Y, refs):
    """Rows of metrics for one run. idx: the FULL index; Y: (N, 200) labels and
    refs: per-clip annotated events, both in full-index row order."""
    a = run["arrays"]; model = run["model"]
    test_ids, val_ids = a["test_ids"], a["val_ids"]
    rows, extras = [], {}
    base = dict(name=run["name"], model=model, protocol=run["protocol"], k=run["k"], seed=run["seed"],
                heldout=run["heldout"], params=run.get("params"), minutes=run.get("minutes"))
    if model == "celik_ovl" or model.startswith("celik_ovl"):
        yv, zv, yt, zt = a["y_val"], a["z_val"], a["y_test"], a["z_test"]
        pv, pt = 1 / (1 + np.exp(-zv)), 1 / (1 + np.exp(-zt))
        thr = core.best_f1_threshold(yv, pv)
        rows.append({**base, "postproc": "none", **core.frame_metrics(yt, pt, thr)})
        pp = celik_postprocess(zv, yv, a["clip_val"], zt, a["clip_test"])
        c = core.binary_counts(yt, pp["pred"])
        rows.append({**base, "postproc": "celik", "threshold": np.nan, **_counts_metrics(c), **c,
                     "auc": core.auc_score(yt, pp["probs"]), "ap": core.average_precision(yt, pp["probs"]),
                     "accuracy": (c["tp"] + c["tn"]) / len(yt), "pp_strategy": pp["strategy"]})
        return rows, extras
    pv = a["p_val"].astype(np.float32); pt = a["p_test"].astype(np.float32)
    yv, yt = Y[val_ids], Y[test_ids]
    thr = core.best_f1_threshold(yv.ravel(), pv.ravel())
    for tag, t in (("val-tuned", thr), ("0.5", 0.5)):
        m = core.frame_metrics(yt.ravel(), pt.ravel(), t)
        r = {**base, "postproc": "none", "thr_rule": tag, **m}
        if tag == "val-tuned":
            rt = [refs[i] for i in test_ids]
            for collar, off, lab in ((0.05, False, "ev50"), (0.10, False, "ev100"), (0.10, True, "ev100off")):
                ef = core.event_f1(core.event_counts(rt, pt, t, collar, off))
                r.update({f"{lab}_{k[3:]}": v for k, v in ef.items()})
        rows.append(r)
    if model == "celik" and "z_val" in a:          # post-processing ablation on the same run
        pp = celik_postprocess(a["z_val"], a["y_val"], a["clip_val"], a["z_test"], a["clip_test"])
        c = core.binary_counts(a["y_test"], pp["pred"])
        rows.append({**base, "postproc": "celik", "thr_rule": "celik", **_counts_metrics(c), **c,
                     "auc": core.auc_score(a["y_test"], pp["probs"]),
                     "ap": core.average_precision(a["y_test"], pp["probs"]),
                     "accuracy": (c["tp"] + c["tn"]) / len(a["y_test"]), "pp_strategy": pp["strategy"]})
    # per-group frame counts and clinical measures (val-tuned threshold)
    grp = idx.group.values[test_ids]
    extras["group_counts"] = {g: core.binary_counts(yt[grp == g].ravel(), pt[grp == g].ravel() >= thr)
                              for g in np.unique(grp)}
    extras["clinical"] = {}
    for g in np.unique(grp):
        sel = np.where(grp == g)[0]
        ref_ev = [[(max(0, s), min(core.CLIP_S, e)) for s, e in refs[test_ids[i]] if s < core.CLIP_S] for i in sel]
        est_ev = [core.predicted_events(pt[i], thr) for i in sel]
        extras["clinical"][g] = dict(n_clips=len(sel), ref=core.clinical_measures(ref_ev, len(sel)),
                                     est=core.clinical_measures(est_ev, len(sel)))
    # original official split (with q): clips whose duplicate copy is in the training set
    if run["protocol"] == "official_full":
        train_set = set(idx["clip"].values[a["train_ids"]]) if "train_ids" in a else set()
        has_copy = np.array([idx.dup_partner.values[i] in train_set for i in test_ids])
        for lab, m in (("copy_in_train", has_copy), ("no_copy", ~has_copy)):
            if m.any():
                extras[f"dup_{lab}"] = core.binary_counts(yt[m].ravel(), pt[m].ravel() >= thr)
    return rows, extras


# ==========================================================================
# Summary tables
# ==========================================================================
def _ms(x, d=3):
    x = np.asarray([v for v in x if v == v], float)
    if len(x) == 0:
        return "–"
    return f"{x.mean():.{d}f}" if len(x) == 1 else f"{x.mean():.{d}f} ± {x.std(ddof=1):.{d}f}"


def holm(pvals):
    p = np.asarray(pvals, float); order = np.argsort(p); m = len(p); adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def summarize(runs, idx, Y, refs, out_dir):
    from scipy.stats import wilcoxon
    rows, extras = [], {}
    for run in runs:
        r, e = evaluate_run(run, idx, Y, refs)
        rows += r; extras[run["name"]] = (run, e)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "all_runs_metrics.csv"), index=False)
    L = [f"# Benchmark results ({len(runs)} runs)\n"]
    main = df[(df.postproc == "none") & ((df.get("thr_rule") == "val-tuned") | df.model.str.startswith("celik_ovl"))]

    # ---- Table 1: protocols x models ------------------------------------
    L.append("## Table 1. Frame F1 by protocol (threshold tuned on validation clips)\n")
    L.append("| Model | Official (3 seeds) | Random 85/15 (3 seeds) | LOSO pooled [95% CI] | LOSO median per subject (IQR) | Gap official − LOSO | Gap random − LOSO |")
    L.append("|---|---|---|---|---|---|---|")
    pooled_by_model, per_group_f1 = {}, {}
    for model in [m for m in MODEL_LABEL if m in set(df.model)]:
        d = main[main.model == model]
        off, rnd = d[d.protocol == "official"].f1, d[d.protocol == "random"].f1
        loso_runs = [extras[n][1] for n in d[d.protocol == "loso"].name]
        cell_loso = cell_med = gap1 = gap2 = "–"
        if model in UNIFORM_MODELS and loso_runs:
            gc = {}
            for e in loso_runs:
                gc.update(e["group_counts"])
            tot = {k: sum(c[k] for c in gc.values()) for k in ("tp", "fp", "fn", "tn")}
            f1p = core.f1_from_counts(tot); lo, hi = core.cluster_bootstrap_f1(gc)
            pg = {g: core.f1_from_counts(c) for g, c in gc.items() if c["tp"] + c["fn"] > 0}
            per_group_f1[model] = pg; pooled_by_model[model] = f1p
            q = np.percentile(list(pg.values()), [25, 50, 75])
            cell_loso = f"{f1p:.3f} [{lo:.3f}, {hi:.3f}]"; cell_med = f"{q[1]:.3f} ({q[0]:.3f}–{q[2]:.3f})"
            if len(off):
                gap1 = f"{off.mean() - f1p:+.3f}"
            if len(rnd):
                gap2 = f"{rnd.mean() - f1p:+.3f}"
        elif loso_runs or len(d[d.protocol == "loso"]):
            dl = d[d.protocol == "loso"]
            tot = {k: int(dl[k].sum()) for k in ("tp", "fp", "fn", "tn")}
            f1p = core.f1_from_counts(tot); cell_loso = f"{f1p:.3f}"
            if len(off):
                gap1 = f"{off.mean() - f1p:+.3f}"
            if len(rnd):
                gap2 = f"{rnd.mean() - f1p:+.3f}"
        L.append(f"| {MODEL_LABEL[model]} | {_ms(off)} | {_ms(rnd)} | {cell_loso} | {cell_med} | {gap1} | {gap2} |")

    # ---- Table 2: more metrics ------------------------------------------
    L.append("\n## Table 2. Further metrics (mean over runs; LOSO pooled over held-out subjects)\n")
    L.append("| Model | Protocol | Precision | Sensitivity | Specificity | AUC | AP | Event F1 @50 ms | Event F1 @100 ms | Event F1 onset+offset @100 ms |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for model in [m for m in MODEL_LABEL if m in set(df.model)]:
        for prot in ("official", "random", "loso"):
            d = main[(main.model == model) & (main.protocol == prot)]
            if not len(d):
                continue
            if prot == "loso":
                tot = {k: int(d[k].sum()) for k in ("tp", "fp", "fn", "tn")}; cm = _counts_metrics(tot)
                cells = [f"{cm['precision']:.3f}", f"{cm['sensitivity']:.3f}", f"{cm['specificity']:.4f}",
                         f"{d.auc.median():.3f} (median)", f"{d.ap.median():.3f} (median)"]
            else:
                cells = [_ms(d.precision), _ms(d.sensitivity), _ms(d.specificity, 4), _ms(d.auc), _ms(d.ap)]
            for col in ("ev50_f1", "ev100_f1", "ev100off_f1"):
                cells.append(_ms(d[col]) if col in d and d[col].notna().any() else "–")
            L.append(f"| {MODEL_LABEL[model]} | {prot} | " + " | ".join(cells) + " |")

    # ---- Table 3: duplicate effect on the official split ----------------
    L.append("\n## Table 3. Original official split (all 19 letters, 1 seed): test clips whose duplicate copy (subjects b/q) is in training\n")
    L.append("| Model | F1, copy in training | F1, no copy | Difference |")
    L.append("|---|---|---|---|")
    for model in UNIFORM_MODELS:
        es = [e for n, (r, e) in extras.items() if r["model"] == model and r["protocol"] == "official_full"]
        if not es or "dup_copy_in_train" not in es[0]:
            continue
        a = [core.f1_from_counts(e["dup_copy_in_train"]) for e in es]
        b = [core.f1_from_counts(e["dup_no_copy"]) for e in es]
        L.append(f"| {MODEL_LABEL[model]} | {_ms(a)} | {_ms(b)} | {np.mean(a) - np.mean(b):+.3f} |")

    # ---- Table 4: Celik ablation ----------------------------------------
    L.append("\n## Table 4. Celik protocol ablation: label-dependent overlap framing × post-processing\n")
    L.append("| Framing | Post-processing | Official F1 | Random F1 | LOSO F1 (pooled) | Official AUC |")
    L.append("|---|---|---|---|---|---|")
    for model, fr in (("celik", "uniform 10 ms"), ("celik_ovl", "overlap in events (Celik)")):
        for pp in ("none", "celik"):
            d = df[(df.model == model) & (df.postproc == pp)]
            if "thr_rule" in d:
                d = d[(d.thr_rule != "0.5") | d.thr_rule.isna()]
            if not len(d):
                continue
            dl = d[d.protocol == "loso"]
            lo = core.f1_from_counts({k: int(dl[k].sum()) for k in ("tp", "fp", "fn", "tn")}) if len(dl) else float("nan")
            L.append(f"| {fr} | {pp} | {_ms(d[d.protocol == 'official'].f1)} | {_ms(d[d.protocol == 'random'].f1)} | "
                     f"{lo:.3f} | {_ms(d[d.protocol == 'official'].auc)} |")
    d16 = df[df.model == "celik_ovl_b16"]
    if len(d16):
        L.append(f"\nFaithful batch-16 reproduction (official split): F1 {', '.join(f'{v:.3f}' for v in d16.f1)} "
                 f"(post-processing: {', '.join(d16.postproc)}).")

    # ---- Table 5: paired tests across subjects --------------------------
    if len(per_group_f1) >= 2:
        L.append("\n## Table 5. LOSO per-subject F1, paired Wilcoxon tests (Holm-corrected)\n")
        best = max(pooled_by_model, key=pooled_by_model.get)
        L.append(f"Reference model: {MODEL_LABEL[best]}\n")
        L.append("| Model | Median diff vs reference | Subjects | p (raw) | p (Holm) |")
        L.append("|---|---|---|---|---|")
        res = []
        for m in per_group_f1:
            if m == best:
                continue
            gs = sorted(set(per_group_f1[m]) & set(per_group_f1[best]))
            x = np.array([per_group_f1[m][g] for g in gs]); y = np.array([per_group_f1[best][g] for g in gs])
            p = wilcoxon(x, y).pvalue if np.any(x != y) else 1.0
            res.append((m, float(np.median(x - y)), len(gs), p))
        if res:
            adj = holm([r[3] for r in res])
            for (m, md, n, p), pa in zip(res, adj):
                L.append(f"| {MODEL_LABEL[m]} | {md:+.3f} | {n} | {p:.4f} | {pa:.4f} |")

    # ---- Table 6: clinical agreement ------------------------------------
    L.append("\n## Table 6. Per-subject agreement with annotations under LOSO (detector vs annotation)\n")
    L.append("| Model | Subjects | Rate ICC(2,1) | Rate bias [LoA] (events/min) | Rate Spearman | Duration ICC(2,1) | Duration bias [LoA] (ms) |")
    L.append("|---|---|---|---|---|---|---|")
    clin_rows = []
    for model in UNIFORM_MODELS:
        cl = {}
        for n, (r, e) in extras.items():
            if r["model"] == model and r["protocol"] == "loso":
                cl.update(e["clinical"])
        if len(cl) < 3:
            continue
        for subset, keep in (("all", lambda v: True), ("≥10 clips", lambda v: v["n_clips"] >= 10)):
            g = [k for k, v in cl.items() if keep(v)]
            rr = np.array([cl[k]["ref"]["rate_per_min"] for k in g]); re_ = np.array([cl[k]["est"]["rate_per_min"] for k in g])
            dr = np.array([cl[k]["ref"]["mean_dur_ms"] for k in g]); de = np.array([cl[k]["est"]["mean_dur_ms"] for k in g])
            ok = np.isfinite(dr) & np.isfinite(de)
            ba_r, ba_d = core.bland_altman(rr, re_), core.bland_altman(dr[ok], de[ok])
            L.append(f"| {MODEL_LABEL[model]} | {len(g)} ({subset}) | {core.icc_2_1(rr, re_):.3f} | "
                     f"{ba_r['bias']:+.1f} [{ba_r['loa_low']:+.1f}, {ba_r['loa_high']:+.1f}] | {core.spearman(rr, re_):.3f} | "
                     f"{core.icc_2_1(dr[ok], de[ok]):.3f} | {ba_d['bias']:+.1f} [{ba_d['loa_low']:+.1f}, {ba_d['loa_high']:+.1f}] |")
            for k in g:
                clin_rows.append(dict(model=model, subject=k, n_clips=cl[k]["n_clips"],
                                      rate_ref=cl[k]["ref"]["rate_per_min"], rate_est=cl[k]["est"]["rate_per_min"],
                                      dur_ref=cl[k]["ref"]["mean_dur_ms"], dur_est=cl[k]["est"]["mean_dur_ms"],
                                      subset=subset))
    pd.DataFrame(clin_rows).to_csv(os.path.join(out_dir, "clinical_per_subject.csv"), index=False)
    pg_rows = [dict(model=m, subject=g, f1=v) for m, d in per_group_f1.items() for g, v in d.items()]
    pd.DataFrame(pg_rows).to_csv(os.path.join(out_dir, "loso_per_subject_f1.csv"), index=False)
    text = "\n".join(L)
    open(os.path.join(out_dir, "results_summary.md"), "w").write(text)
    return text, df
