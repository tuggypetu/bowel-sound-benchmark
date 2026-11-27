"""Core of the bowel sound subject-independent benchmark (numpy + pandas only).

Covers: dataset index and recording groups, the duplicate audit, frame labels,
evaluation protocols, the Ficek et al. (2021) STFT front end, frame / event /
per-group metrics, cluster bootstrap and clinical agreement statistics.
Everything here runs without scipy, sklearn or torch so it can be unit-tested
anywhere.
"""
import os
import re
import json
import wave

import numpy as np
import pandas as pd

FRAME_S = 0.010          # label resolution: 10 ms frames
N_FRAMES = 200           # 2 s clips
CLIP_S = 2.0
SR = 44100

# Subject q duplicates subject b (identical audio; see duplicate_audit). The main
# analyses exclude q, leaving 18 subjects; q is kept only for the duplicate analysis.
EXCLUDE_LETTERS = ("q",)


# --------------------------------------------------------------------------
# Audio and annotations
# --------------------------------------------------------------------------
def read_wav(path):
    """Mono float32 waveform and sample rate. Uses soundfile when available."""
    try:
        import soundfile as sf
        x, sr = sf.read(path, dtype="float32", always_2d=False)
        if x.ndim == 2:
            x = x.mean(axis=1)
        return x.astype(np.float32), int(sr)
    except ImportError:
        w = wave.open(path)
        sw, ch, n, sr = w.getsampwidth(), w.getnchannels(), w.getnframes(), w.getframerate()
        raw = w.readframes(n)
        if sw == 2:
            x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
        elif sw == 3:
            b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
            v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
            v = np.where(v >= 1 << 23, v - (1 << 24), v)
            x = v.astype(np.float32) / float(1 << 23)
        elif sw == 4:
            x = np.frombuffer(raw, "<i4").astype(np.float32) / float(1 << 31)
        else:
            raise ValueError(f"unsupported sample width {sw}")
        if ch > 1:
            x = x.reshape(-1, ch).mean(axis=1)
        return x, int(sr)


def fix_length(x, n):
    return x[:n] if len(x) >= n else np.pad(x, (0, n - len(x)))


def read_events(csv_path):
    """Annotated events as a sorted list of (start_s, end_s). Rows with a
    missing or non-positive duration are dropped (as in Celik, 2026)."""
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return []
    if len(df) == 0:
        return []
    cols = {c.lower().strip(): c for c in df.columns}
    s = pd.to_numeric(df[cols.get("start", df.columns[0])], errors="coerce").values
    e = pd.to_numeric(df[cols.get("end", df.columns[1])], errors="coerce").values
    out = [(float(a), float(b)) for a, b in zip(s, e) if np.isfinite(a) and np.isfinite(b) and b > a]
    return sorted(out)


def frame_labels(events, n_frames=N_FRAMES, frame_s=FRAME_S):
    """Any-overlap rule: frame k = [k*f, (k+1)*f) is positive if an event overlaps it."""
    t0 = np.arange(n_frames) * frame_s
    t1 = t0 + frame_s
    y = np.zeros(n_frames, dtype=np.int8)
    for s, e in events:
        y[(s < t1) & (e > t0)] = 1
    return y


def frame_labels_at(t0, t1, events):
    """Any-overlap labels for arbitrary frame boundaries (used by the overlap-framing ablation)."""
    t0 = np.asarray(t0); t1 = np.asarray(t1)
    y = np.zeros(len(t0), dtype=np.int8)
    for s, e in events:
        y[(s < t1) & (e > t0)] = 1
    return y


# --------------------------------------------------------------------------
# Index, groups and duplicate audit
# --------------------------------------------------------------------------
def load_index(data_dir):
    files = pd.read_csv(os.path.join(data_dir, "files.csv"))
    split_col = "train/test" if "train/test" in files.columns else files.columns[1]
    rows = []
    for _, r in files.iterrows():
        stem = str(r["filename"]).rsplit(".", 1)[0]
        m = re.match(r"^(\d+)_([a-z])$", stem)
        if m is None:
            raise ValueError(f"unexpected file name {stem}")
        letter = m.group(2)
        rows.append(dict(clip=stem, num=int(m.group(1)), letter=letter,
                         group=letter,
                         official=str(r[split_col]).strip(),
                         wav=os.path.join(data_dir, stem + ".wav"),
                         csv=os.path.join(data_dir, stem + ".csv")))
    idx = pd.DataFrame(rows).sort_values(["letter", "num"]).reset_index(drop=True)
    missing = [p for p in list(idx.wav) + list(idx.csv) if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} files missing, e.g. {missing[:3]}")
    partner = {}
    names = set(idx["clip"])
    for c, n, l in zip(idx["clip"], idx.num, idx.letter):
        other = {"b": "q", "q": "b"}.get(l)
        if other and f"{n}_{other}" in names:
            partner[c] = f"{n}_{other}"
    idx["dup_partner"] = idx["clip"].map(partner).fillna("")
    idx["row"] = np.arange(len(idx))          # row in the full index = row in every feature cache
    return idx


def main_index(idx_full, exclude=EXCLUDE_LETTERS):
    """The 18-subject index used for all main analyses (q removed). Keeps the
    'row' column, which points into the full index and the feature caches."""
    return idx_full[~idx_full.letter.isin(exclude)].reset_index(drop=True)


def duplicate_audit(idx, events_by_clip):
    """Quantify the b/q duplication on the FULL index: waveform similarity,
    annotation agreement, and how many duplicate pairs straddle the official
    train/test split. Reads only the b and q audio."""
    pos = {c: i for i, c in enumerate(idx["clip"])}
    wav_of = dict(zip(idx["clip"], idx.wav))
    corr, gain, resid = [], [], []
    yb, yq, nb, nq = [], [], 0, 0
    straddle, both_train, both_test = [], 0, 0
    for c, p, l in zip(idx["clip"], idx.dup_partner, idx.letter):
        if l != "b" or not p:
            continue
        a = read_wav(wav_of[c])[0].astype(np.float64); b = read_wav(wav_of[p])[0].astype(np.float64)
        k = min(len(a), len(b)); a, b = a[:k], b[:k]
        corr.append(float(np.corrcoef(a, b)[0, 1]))
        g = float(np.dot(a, b) / (np.dot(a, a) + 1e-12)); gain.append(g)
        resid.append(float(np.max(np.abs(b - g * a)) / (np.max(np.abs(b)) + 1e-12)))
        yb.append(frame_labels(events_by_clip[c])); yq.append(frame_labels(events_by_clip[p]))
        nb += len(events_by_clip[c]); nq += len(events_by_clip[p])
        sa = idx.official.iloc[pos[c]]; sb = idx.official.iloc[pos[p]]
        if sa != sb:
            straddle.append(c if sa == "test" else p)
        elif sa == "test":
            both_test += 1
        else:
            both_train += 1
    yb, yq = np.concatenate(yb), np.concatenate(yq)
    agree = binary_counts(yb, yq)
    off_test = idx[idx.official == "test"]
    return dict(
        n_pairs=len(corr), corr_min=float(np.min(corr)), corr_median=float(np.median(corr)),
        gain_median=float(np.median(gain)), max_rel_residual=float(np.max(resid)),
        annotation_frame_f1=f1_from_counts(agree), annotation_kappa=cohen_kappa(agree),
        events_b=nb, events_q=nq,
        pairs_straddling_official_split=len(straddle), pairs_both_train=both_train, pairs_both_test=both_test,
        official_test_clips=int(len(off_test)),
        official_test_clips_with_copy_in_train=sorted(straddle),
        official_test_letters=int(off_test.letter.nunique()),
        n_letters=int(idx.letter.nunique()))


def letter_retrieval_check(idx, waves, sr=SR, seed=0):
    """Sanity check that letter codes mark coherent recordings: nearest-neighbour
    retrieval on clip-level log-spectrum statistics, against a permutation null."""
    feats = []
    for x in waves:
        fr = np.lib.stride_tricks.sliding_window_view(x, 2048)[::1024]
        S = np.log(np.abs(np.fft.rfft(fr * np.hanning(2048), axis=1)) ** 2 + 1e-10)
        fq = np.fft.rfftfreq(2048, 1 / sr); sel = (fq >= 50) & (fq <= 4000)
        feats.append(np.concatenate([S[:, sel].mean(0), S[:, sel].std(0)]))
    F = np.stack(feats); F = (F - F.mean(0)) / (F.std(0) + 1e-8)
    F /= np.linalg.norm(F, axis=1, keepdims=True)
    sim = F @ F.T; np.fill_diagonal(sim, -9)
    lab = idx.group.values; num = idx.num.values
    for i in range(len(lab)):                     # exclude adjacent clips of the same recording
        sim[i, (lab == lab[i]) & (np.abs(num - num[i]) <= 1)] = -9
    nn = sim.argmax(1)
    acc = float(np.mean(lab[nn] == lab))
    rng = np.random.default_rng(seed)
    null = [float(np.mean((p := rng.permutation(lab))[nn] == p)) for _ in range(500)]
    per = {g: float(np.mean(lab[nn[lab == g]] == g)) for g in sorted(set(lab))}
    return dict(nn_same_group=acc, null_mean=float(np.mean(null)), null_max=float(np.max(null)),
                per_group=per)


# --------------------------------------------------------------------------
# Protocols
# --------------------------------------------------------------------------
def groups_sorted(idx):
    return sorted(idx.group.unique())


def val_split(train_ids, seed, frac=0.1):
    rng = np.random.RandomState(seed)
    ids = np.array(sorted(train_ids)); rng.shuffle(ids)
    n_val = max(1, int(round(len(ids) * frac)))
    return np.sort(ids[n_val:]), np.sort(ids[:n_val])


def make_split(idx, protocol, k):
    """Clip rows for one run, as rows of the FULL index / feature caches.
    protocol: 'official' and 'official_full' (k = seed; pass the main or the full
    index), 'random' (k = seed; 85/15 clip split as in Ficek et al. and Celik),
    'loso' (k = held-out subject index)."""
    n = len(idx); all_ids = np.arange(n)
    if protocol in ("official", "official_full"):
        seed = int(k)
        test = all_ids[idx.official.values == "test"]
        pool = all_ids[idx.official.values != "test"]
        held = "official test"
    elif protocol == "random":
        seed = int(k)
        perm = np.random.RandomState(1000 + seed).permutation(n)
        n_test = int(round(0.15 * n))
        test, pool = np.sort(perm[:n_test]), np.sort(perm[n_test:])
        held = "random 15%"
    elif protocol == "loso":
        seed = 0
        g = groups_sorted(idx)[int(k)]
        test = all_ids[idx.group.values == g]
        pool = all_ids[idx.group.values != g]
        held = g
    else:
        raise ValueError(protocol)
    train, val = val_split(pool, seed)
    rows = idx["row"].values if "row" in idx else np.arange(n)
    return dict(protocol=protocol, k=int(k), seed=seed, heldout=held,
                train=rows[train], val=rows[val], test=rows[np.sort(test)])


# --------------------------------------------------------------------------
# Ficek et al. (2021) STFT front end (also used by the CDNN)
# --------------------------------------------------------------------------
def hann_periodic(n):
    return (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)).astype(np.float32)


def stft_mag(x, n_fft, hop, center=True):
    if center:
        x = np.pad(x, n_fft // 2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop]
    return np.abs(np.fft.rfft(frames * hann_periodic(n_fft), axis=1)).T   # (bins, frames)


def amplitude_to_db(S, amin=1e-5, top_db=80.0):
    db = 20.0 * np.log10(np.maximum(S, amin))
    return np.maximum(db, db.max() - top_db)


def ficek_frontend(x, sr=SR):
    """Ficek et al. (2021): Hann STFT, window 441, hop 110 at 44.1 kHz, 0-1500 Hz
    (15 bins of 100 Hz), 4 columns per 10 ms frame, linear dB, standardised.
    Returns (200, 15, 4). We standardise per clip (Ficek used statistics over
    all recordings, which include test data)."""
    assert sr == SR
    x = fix_length(x, int(SR * CLIP_S))
    db = amplitude_to_db(stft_mag(x, 441, 110))[:15, :800]
    db = (db - db.mean()) / (db.std() + 1e-8)
    return db.reshape(15, N_FRAMES, 4).transpose(1, 0, 2).astype(np.float32)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def binary_counts(y, yhat):
    y = np.asarray(y).astype(bool); yhat = np.asarray(yhat).astype(bool)
    return dict(tp=int((y & yhat).sum()), fp=int((~y & yhat).sum()),
                fn=int((y & ~yhat).sum()), tn=int((~y & ~yhat).sum()))


def f1_from_counts(c):
    d = 2 * c["tp"] + c["fp"] + c["fn"]
    return 2 * c["tp"] / d if d else 0.0


def cohen_kappa(c):
    n = c["tp"] + c["fp"] + c["fn"] + c["tn"]
    po = (c["tp"] + c["tn"]) / n
    pe = ((c["tp"] + c["fp"]) * (c["tp"] + c["fn"]) + (c["tn"] + c["fn"]) * (c["tn"] + c["fp"])) / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def auc_score(y, p):
    """ROC AUC via the rank-sum statistic (average ranks for ties)."""
    y = np.asarray(y).astype(bool); p = np.asarray(p, dtype=np.float64)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(p).rank(method="average").values
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def average_precision(y, p):
    """AP as the step-wise area under the precision-recall curve (sklearn definition)."""
    y = np.asarray(y).astype(np.int64); p = np.asarray(p, dtype=np.float64)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-p, kind="mergesort"); y, p = y[order], p[order]
    last = np.r_[np.where(np.diff(p))[0], len(p) - 1]          # last index of each distinct score
    tp = np.cumsum(y)[last]; fp = (last + 1) - tp
    prec = tp / (tp + fp); rec = tp / y.sum()
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def frame_metrics(y, p, thr):
    c = binary_counts(y, np.asarray(p) >= thr)
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return dict(threshold=float(thr), accuracy=(tp + tn) / max(1, tp + fp + fn + tn),
                precision=prec, sensitivity=rec, specificity=tn / (tn + fp) if tn + fp else 0.0,
                f1=f1_from_counts(c), auc=auc_score(y, p), ap=average_precision(y, p), **c)


THRESH_GRID = np.round(np.linspace(0.01, 0.99, 99), 4)


def best_f1_threshold(y, p, grid=THRESH_GRID):
    """Threshold maximising F1 (chosen on validation data only)."""
    y = np.asarray(y).astype(bool); p = np.asarray(p)
    best_t, best_f = 0.5, -1.0
    for t in grid:
        f = f1_from_counts(binary_counts(y, p >= t))
        if f > best_f:
            best_t, best_f = float(t), f
    return best_t


# ---- events ---------------------------------------------------------------
def runs(binary):
    """Runs of consecutive ones as (start_index, end_index_inclusive)."""
    b = np.r_[0, np.asarray(binary).astype(np.int8), 0]
    d = np.diff(b)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def predicted_events(prob_row, thr, frame_s=FRAME_S):
    return [(a * frame_s, (b + 1) * frame_s) for a, b in runs(prob_row >= thr)]


def match_events(ref, est, collar, use_offset=False):
    """Greedy one-to-one matching on onset distance (sed_eval-style).
    With use_offset, offsets must also agree within max(collar, 20% of the reference length)."""
    cand = []
    for i, (rs, re_) in enumerate(ref):
        for j, (es, ee) in enumerate(est):
            d = abs(rs - es)
            if d > collar + 1e-9:
                continue
            if use_offset and abs(re_ - ee) > max(collar, 0.2 * (re_ - rs)) + 1e-9:
                continue
            cand.append((d, i, j))
    cand.sort()
    used_r, used_e, tp = set(), set(), 0
    for _, i, j in cand:
        if i not in used_r and j not in used_e:
            used_r.add(i); used_e.add(j); tp += 1
    return tp


def event_counts(refs, probs, thr, collar, use_offset=False):
    """refs: list (per clip) of annotated (start, end); probs: (n_clips, 200)."""
    tp = n_ref = n_est = 0
    for ref, row in zip(refs, probs):
        ref = [(max(0.0, s), min(CLIP_S, e)) for s, e in ref if s < CLIP_S]
        est = predicted_events(row, thr)
        tp += match_events(ref, est, collar, use_offset); n_ref += len(ref); n_est += len(est)
    return dict(tp=tp, n_ref=n_ref, n_est=n_est)


def event_f1(c):
    p = c["tp"] / c["n_est"] if c["n_est"] else 0.0
    r = c["tp"] / c["n_ref"] if c["n_ref"] else 0.0
    return dict(ev_precision=p, ev_recall=r, ev_f1=2 * p * r / (p + r) if p + r else 0.0)


# ---- groups, bootstrap, agreement ------------------------------------------
def cluster_bootstrap_f1(counts_by_group, n_boot=2000, seed=0):
    """95% CI of pooled F1, resampling groups (subjects) with replacement."""
    keys = list(counts_by_group)
    arr = np.array([[counts_by_group[k]["tp"], counts_by_group[k]["fp"], counts_by_group[k]["fn"]] for k in keys], float)
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        s = arr[rng.integers(0, len(keys), len(keys))].sum(0)
        d = 2 * s[0] + s[1] + s[2]
        stats.append(2 * s[0] / d if d else 0.0)
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def icc_2_1(a, b):
    """ICC(2,1): two-way random effects, absolute agreement, single measurement."""
    Y = np.column_stack([a, b]).astype(float); n, k = Y.shape
    gm = Y.mean()
    msr = k * np.sum((Y.mean(1) - gm) ** 2) / (n - 1)
    msc = n * np.sum((Y.mean(0) - gm) ** 2) / (k - 1)
    sse = np.sum((Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + gm) ** 2)
    mse = sse / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def bland_altman(ref, est):
    d = np.asarray(est, float) - np.asarray(ref, float)
    bias, sd = float(d.mean()), float(d.std(ddof=1))
    return dict(bias=bias, loa_low=bias - 1.96 * sd, loa_high=bias + 1.96 * sd)


def spearman(a, b):
    return float(pd.Series(a).corr(pd.Series(b), method="spearman"))


def clinical_measures(events_per_clip, n_clips):
    """BS rate (events per minute of audio) and mean event duration (ms)."""
    ev = [e for clip in events_per_clip for e in clip]
    minutes = n_clips * CLIP_S / 60.0
    dur = [(e - s) * 1000 for s, e in ev]
    return dict(rate_per_min=len(ev) / minutes if minutes else float("nan"),
                mean_dur_ms=float(np.mean(dur)) if dur else float("nan"))


def to_json(obj, path):
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=conv)
