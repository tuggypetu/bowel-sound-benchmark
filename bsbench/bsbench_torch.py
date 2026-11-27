"""PyTorch part of the benchmark: features that need pywt / torchaudio, the four
detectors, and their training engines.

Celik (2026) components (CWT front end, BandAwareTemporalModel, focal loss,
EMA, masking augmentation, sampler) follow the author's released code
(Zenodo doi:10.5281/zenodo.19202274, CC BY 4.0), adapted to run from in-memory
arrays on the GPU. Changes are marked "ADAPTED".
"""
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn

import bsbench_core as core

# ==========================================================================
# Celik (2026) CWT front end  (copied from the released feature script)
# ==========================================================================
C_TARGET_SR = 44100
C_WIN_S = 0.010
C_BPW_LOW, C_BPW_HIGH, C_BPW_ORDER = 40.0, 2000.0, 6
C_PREEMPH = 0.97
C_LF = (80.0, 400.0)
C_HF = (500.0, 1700.0)
C_VOICES = 12
C_WAVELET = "morl"
C_DITHER = 1e-5


def _nn(a):
    return np.nan_to_num(a, nan=0.0, posinf=1e6, neginf=-1e6).astype(np.float32)


def _bandpass(x, sr, low, high, order):
    from scipy.signal import butter, sosfiltfilt
    nyq = sr * 0.5
    low = max(1.0, min(low, nyq - 100.0)); high = max(low + 10.0, min(high, nyq - 1.0))
    sos = butter(order, [low / nyq, high / nyq], btype="band", output="sos")
    return sosfiltfilt(sos, x.astype(np.float64)).astype(np.float32)


def celik_preprocess(x, sr, rng):
    x = _nn(x - np.mean(x))
    x = _nn(_bandpass(x, sr, C_BPW_LOW, C_BPW_HIGH, C_BPW_ORDER))
    if len(x) > 1:
        x = np.append(x[0], x[1:] - C_PREEMPH * x[:-1]).astype(np.float32)
    x = _nn(x)
    if np.max(np.abs(x)) < 1e-6:
        x = x + C_DITHER * rng.standard_normal(x.shape).astype(np.float32)
    x = (x / (np.max(np.abs(x)) + 1e-8)).astype(np.float32)
    return _nn(x)


def celik_scales(sr, fmin, fmax):
    import pywt
    n_scales = max(2, int(np.ceil(np.log2(fmax / fmin) * C_VOICES)))
    freqs = np.logspace(np.log10(fmin), np.log10(fmax), num=n_scales)
    return (pywt.central_frequency(wavelet=C_WAVELET) * sr / freqs).astype(np.float32)


def celik_cwt(x, sr, scales):
    import pywt
    coeffs, _ = pywt.cwt(x, scales, C_WAVELET, sampling_period=1.0 / sr, method="fft")
    return _nn(np.log1p(np.abs(coeffs).astype(np.float32)))


def _rms_col(X_full, s, win):
    seg = X_full[:, s:min(s + win, X_full.shape[1])]
    if seg.shape[1] <= 1:
        return seg[:, 0].astype(np.float32)
    return np.sqrt(np.mean(seg ** 2, axis=1) + 1e-12).astype(np.float32)


def _frame_cwt(Xl, Xh, n, sr, events, overlap):
    win = int(round(C_WIN_S * sr)); hop_ev = max(1, int(round(win * 0.5)))
    cols, t0s, t1s, ys = [], [], [], []
    s = 0
    while s + win <= n:
        t0, t1 = s / sr, (s + win) / sr
        y = int(core.frame_labels_at([t0], [t1], events)[0])
        cols.append(np.concatenate([_rms_col(Xl, s, win), _rms_col(Xh, s, win)]))
        t0s.append(t0); t1s.append(t1); ys.append(y)
        s += hop_ev if (overlap and y == 1) else win
    return (np.stack(cols).astype(np.float32), np.array(t0s, np.float32),
            np.array(t1s, np.float32), np.array(ys, np.int8))


def celik_features(x, sr, events, scales_lf, scales_hf, rng):
    """CWT computed once; returns {'uniform': (X, t0, t1, y), 'overlap': (X, t0, t1, y)}.
    uniform: 10 ms frames, 200 per clip.
    overlap: Celik's EVENT50 framing, where the hop is 5 ms inside annotated events
             and 10 ms elsewhere, so the frame grid itself depends on the label."""
    assert sr == C_TARGET_SR
    x = celik_preprocess(core.fix_length(x, int(sr * core.CLIP_S)), sr, rng)
    if np.std(x) < 1e-8:
        x = x + C_DITHER * rng.standard_normal(x.shape).astype(np.float32)
    Xl, Xh = celik_cwt(x, sr, scales_lf), celik_cwt(x, sr, scales_hf)
    return {"uniform": _frame_cwt(Xl, Xh, len(x), sr, events, False),
            "overlap": _frame_cwt(Xl, Xh, len(x), sr, events, True)}


# ==========================================================================
# Frozen HuBERT embeddings (torchaudio)
# ==========================================================================
@torch.inference_mode()
def hubert_embeddings(waves, sr, device, batch=8):
    """Mean over the 12 transformer layers of HuBERT-Base, 20 ms frames, padded to
    100 frames per 2 s clip. Returns float16 array (N, 100, 768)."""
    from scipy.signal import resample_poly
    try:
        import torchaudio
        ta_model = torchaudio.pipelines.HUBERT_BASE.get_model().to(device).eval()
        source = "torchaudio HUBERT_BASE"

        def layers(xt):
            feats, _ = ta_model.extract_features(xt)
            return torch.stack(feats, 0)                           # (12, B, T, 768)
    except Exception:                                              # fallback: Hugging Face weights
        from transformers import HubertModel
        hf_model = HubertModel.from_pretrained("facebook/hubert-base-ls960").to(device).eval()
        source = "transformers facebook/hubert-base-ls960"

        def layers(xt):
            hs = hf_model(xt, output_hidden_states=True).hidden_states   # 13: CNN output + 12 layers
            return torch.stack(hs[1:], 0)
    print("HuBERT source:", source)
    out = np.zeros((len(waves), 100, 768), np.float16)
    for i in range(0, len(waves), batch):
        xb = np.stack([resample_poly(core.fix_length(w, int(sr * core.CLIP_S)), 160, 441).astype(np.float32)
                       for w in waves[i:i + batch]])
        f = layers(torch.from_numpy(xb).to(device)).mean(0)        # (B, T, 768)
        f = f[:, :100]
        if f.shape[1] < 100:
            f = torch.cat([f, f[:, -1:].expand(-1, 100 - f.shape[1], -1)], 1)
        out[i:i + len(xb)] = f.cpu().numpy().astype(np.float16)
    return out


# ==========================================================================
# Models
# ==========================================================================
class FicekCRNN(nn.Module):
    """Ficek et al. (2021) CRNN: per-frame Conv2D(30, 3x3) -> Conv2D(60, 4x2) ->
    dropout 0.4 -> BiGRU(80) -> dropout 0.4 -> per-frame sigmoid. 342,281 params.
    PyTorch's GRU uses tanh; the original Keras GRU used ReLU."""
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 30, 3); self.c2 = nn.Conv2d(30, 60, (4, 2))
        self.do1 = nn.Dropout(0.4); self.gru = nn.GRU(600, 80, batch_first=True, bidirectional=True)
        self.do2 = nn.Dropout(0.4); self.out = nn.Linear(160, 1)

    def forward(self, x):                      # x: (B, 200, 15, 4)
        B, T = x.shape[:2]
        z = x.reshape(B * T, 1, 15, 4)
        z = torch.relu(self.c2(torch.relu(self.c1(z)))).reshape(B, T, 600)
        z, _ = self.gru(self.do1(z))
        return self.out(self.do2(z)).squeeze(-1)   # logits (B, 200)


class FicekCDNN(nn.Module):
    """Ficek et al. (2021) CDNN: Dense(120) per frame, concatenation of 9 adjacent
    frames, dropout 0.4, Dense(100), Dense(1). 115,521 params."""
    def __init__(self, n_in=60, ctx=4):
        super().__init__()
        self.ctx = ctx; self.d1 = nn.Linear(n_in, 120); self.do = nn.Dropout(0.4)
        self.d2 = nn.Linear(120 * (2 * ctx + 1), 100); self.out = nn.Linear(100, 1)

    def forward(self, x):                      # x: (B, 200, 15, 4) or (B, 200, 60)
        B, T = x.shape[:2]
        z = torch.relu(self.d1(x.reshape(B, T, -1)))                # (B, T, 120)
        zp = Fnn.pad(z.transpose(1, 2), (self.ctx, self.ctx)).transpose(1, 2)
        z = torch.cat([zp[:, i:i + T] for i in range(2 * self.ctx + 1)], -1)
        return self.out(torch.relu(self.d2(self.do(z)))).squeeze(-1)


class HubertHead(nn.Module):
    """Light temporal head on frozen HuBERT features (20 ms) -> 10 ms logits."""
    def __init__(self, d=768):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 128), nn.GELU(), nn.Dropout(0.3))
        self.gru = nn.GRU(128, 64, batch_first=True, bidirectional=True)
        self.out = nn.Linear(128, 1)

    def forward(self, x):                      # x: (B, 100, 768)
        z, _ = self.gru(self.proj(x.float()))
        return self.out(z).squeeze(-1).repeat_interleave(2, dim=1)   # (B, 200)


# ---- Celik (2026) model, copied from the released training script ---------
class SE1D(nn.Module):
    def __init__(self, C, r=8):
        super().__init__(); hidden = max(4, C // r)
        self.fc1 = nn.Linear(C, hidden); self.fc2 = nn.Linear(hidden, C)
        self.act = nn.ReLU(); self.sig = nn.Sigmoid()

    def forward(self, x):
        s = x.mean(dim=1); w = self.sig(self.fc2(self.act(self.fc1(s)))).unsqueeze(1); return x * w


class TemporalBlock(nn.Module):
    def __init__(self, C, k=5, d=1, pdrop=0.2):
        super().__init__(); pad = d * (k // 2)
        self.dw = nn.Conv1d(C, C, kernel_size=k, padding=pad, dilation=d, groups=C)
        self.pw = nn.Conv1d(C, C, kernel_size=1)
        self.act = nn.GELU(); self.do = nn.Dropout(pdrop); self.ln = nn.LayerNorm(C)

    def forward(self, x):
        y = self.pw(self.dw(x.transpose(1, 2))).transpose(1, 2)
        return self.ln(x + self.do(self.act(y)))


class BandBranch(nn.Module):
    def __init__(self, F_in, hid=128, pdrop=0.2):
        super().__init__()
        self.in_proj = nn.Linear(F_in, hid)
        self.tb1 = TemporalBlock(hid, 5, 1, pdrop); self.tb2 = TemporalBlock(hid, 5, 2, pdrop)
        self.tb3 = TemporalBlock(hid, 5, 4, pdrop); self.se = SE1D(hid)
        self.head = nn.Sequential(nn.GELU(), nn.Dropout(pdrop))

    def forward(self, x):
        z = self.se(self.tb3(self.tb2(self.tb1(self.in_proj(x)))))
        return self.head(torch.cat([z.mean(dim=1), z.max(dim=1)[0]], dim=-1))


class CelikModel(nn.Module):
    """BandAwareTemporalModel (Celik, 2026): 373,217 params with 28 LF + 22 HF scales (matches the released code)."""
    def __init__(self, F_lf, F_hf, hid_lf=96, hid_hf=160, pdrop=0.25):
        super().__init__()
        self.lf = BandBranch(F_lf, hid_lf, pdrop); self.hf = BandBranch(F_hf, hid_hf, pdrop)
        H = 2 * hid_lf + 2 * hid_hf
        self.out = nn.Sequential(nn.Linear(H, 384), nn.GELU(), nn.Dropout(pdrop),
                                 nn.Linear(384, 128), nn.GELU(), nn.Dropout(pdrop / 2), nn.Linear(128, 1))

    def forward(self, x_lf, x_hf):
        return self.out(torch.cat([self.lf(x_lf), self.hf(x_hf)], dim=-1)).squeeze(-1)


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.5, label_smoothing=0.05):
        super().__init__(); self.g, self.a, self.eps = gamma, alpha, label_smoothing
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, logits, t):
        ts = t * (1 - self.eps) + 0.5 * self.eps
        bce = self.bce(logits, ts); p = torch.sigmoid(logits)
        pt = p * t + (1 - p) * (1 - t); w = self.a * t + (1 - self.a) * (1 - t)
        return (w * ((1 - pt).clamp_min(1e-6) ** self.g) * bce).mean()


def time_freq_mask(x, max_t=3, max_f=4, p=0.7):
    if np.random.rand() > p:
        return x
    x = x.clone(); B, T, F = x.shape
    for _ in range(2):
        t = np.random.randint(1, max_t + 1); t0 = np.random.randint(0, max(1, T - t)); x[:, t0:t0 + t, :] = 0
    for _ in range(2):
        f = np.random.randint(1, max_f + 1); f0 = np.random.randint(0, max(1, F - f)); x[:, :, f0:f0 + f] = 0
    return x


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def set_seed(seed):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==========================================================================
# Training engine 1: clip-sequence models (CRNN, CDNN, HuBERT head)
# ==========================================================================
CLIP_CFG = dict(batch=21, lr=1e-3, max_epochs=60, patience=8)


def build_clip_model(name):
    return {"crnn": FicekCRNN, "cdnn": FicekCDNN, "hubert": HubertHead}[name]()


@torch.no_grad()
def _predict_clips(model, X, ids, device, bs=64):
    model.eval(); out = []
    for i in range(0, len(ids), bs):
        xb = torch.as_tensor(X[ids[i:i + bs]]).to(device).float()
        out.append(torch.sigmoid(model(xb)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, core.N_FRAMES), np.float32)


def train_clip_model(name, X, Y, split, device, cfg=CLIP_CFG, log=print):
    """X: features per clip (N, ...); Y: (N, 200) labels. Early stopping on
    validation average precision (threshold-free), best weights restored."""
    set_seed(split["seed"])
    model = build_clip_model(name).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    lossf = nn.BCEWithLogitsLoss()
    tr, va = split["train"], split["val"]
    best_ap, best_state, wait, ep_best, t_start = -1.0, None, 0, 0, time.time()
    rng = np.random.RandomState(split["seed"])
    for ep in range(1, cfg["max_epochs"] + 1):
        model.train()
        order = rng.permutation(tr)
        for i in range(0, len(order), cfg["batch"]):
            b = np.sort(order[i:i + cfg["batch"]])
            xb = torch.as_tensor(X[b]).to(device).float(); yb = torch.as_tensor(Y[b]).to(device).float()
            opt.zero_grad(set_to_none=True); loss = lossf(model(xb), yb); loss.backward(); opt.step()
        pv = _predict_clips(model, X, va, device)
        ap = core.average_precision(Y[va].ravel(), pv.ravel())
        ap = ap if np.isfinite(ap) else 0.0
        if ap > best_ap:
            best_ap, ep_best, wait = ap, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    pv = _predict_clips(model, X, va, device); pt = _predict_clips(model, X, split["test"], device)
    info = dict(epochs_run=ep, best_epoch=ep_best, val_ap=float(best_ap), params=count_params(model),
                minutes=(time.time() - t_start) / 60)
    log(f"   {name}: best epoch {ep_best}/{ep}, val AP {best_ap:.3f}, {info['minutes']:.1f} min")
    return dict(p_val=pv.astype(np.float16), p_test=pt.astype(np.float16)), info


# ==========================================================================
# Training engine 2: Celik's frame-wise recipe
# ==========================================================================
CELIK_CFG = dict(radius=20, batch=128, lr=5e-4, weight_decay=5e-5, epochs=120, patience=7,
                 dropout=0.25, ema_ref=0.9995, ema_ref_batch=16, label_smooth=0.05)
# ADAPTED: batch 128 instead of 16 for compute (one faithful batch-16 run is in the plan);
# the learning rate is scaled by about sqrt(8) and the EMA decay is matched per sample.


class FrameStore:
    """All frames of all clips, concatenated, with clip boundaries for context windows."""
    def __init__(self, feats_per_clip, labels_per_clip, t0_per_clip=None):
        lens = np.array([len(f) for f in feats_per_clip])
        self.start = np.r_[0, np.cumsum(lens)[:-1]]; self.end = self.start + lens - 1
        self.X = np.concatenate(feats_per_clip).astype(np.float32)
        self.y = np.concatenate(labels_per_clip).astype(np.int8)
        self.clip = np.repeat(np.arange(len(lens)), lens)
        self.t0 = np.concatenate(t0_per_clip) if t0_per_clip is not None else None

    @classmethod
    def from_concat(cls, X, y, t0, lens):
        """Build directly from concatenated arrays (no per-clip slicing or copies)."""
        self = cls.__new__(cls)
        lens = np.asarray(lens)
        self.start = np.r_[0, np.cumsum(lens)[:-1]]; self.end = self.start + lens - 1
        self.X = np.ascontiguousarray(X, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.int8)
        self.clip = np.repeat(np.arange(len(lens)), lens)
        self.t0 = np.asarray(t0) if t0 is not None else None
        return self

    def frames_of(self, clip_ids):
        return np.concatenate([np.arange(self.start[c], self.end[c] + 1) for c in clip_ids])


def _windows(Xg, lo_g, hi_g, fidx, R):
    offs = torch.arange(-R, R + 1, device=Xg.device)
    I = fidx[:, None] + offs[None, :]
    I = torch.maximum(torch.minimum(I, hi_g[fidx][:, None]), lo_g[fidx][:, None])
    return Xg[I]                                   # (B, 2R+1, F)


@torch.no_grad()
def _celik_logits(model, Xg, lo_g, hi_g, fidx_np, R, n_lf, device, bs=4096):
    model.eval(); out = []
    for i in range(0, len(fidx_np), bs):
        f = torch.as_tensor(fidx_np[i:i + bs], device=device)
        W = _windows(Xg, lo_g, hi_g, f, R)
        out.append(model(W[:, :, :n_lf], W[:, :, n_lf:]).float().cpu().numpy())
    return np.concatenate(out)


def _rng_state():
    st = dict(np=np.random.get_state(), torch=torch.get_rng_state())
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def _set_rng_state(st):
    np.random.set_state(st["np"]); torch.set_rng_state(st["torch"].cpu())
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([t.cpu() for t in st["cuda"]])


def train_celik(store, n_lf, split, device, cfg=CELIK_CFG, log=print, ckpt_path=None, ckpt_minutes=10):
    """ckpt_path: if given, the full training state is saved there every `ckpt_minutes` and at each
    epoch end, and an existing checkpoint is resumed, so one long run can span several Colab sessions."""
    set_seed(split["seed"])
    R = cfg["radius"]
    f_tr, f_va, f_te = store.frames_of(split["train"]), store.frames_of(split["val"]), store.frames_of(split["test"])
    mu = store.X[f_tr].mean(0, keepdims=True); sd = store.X[f_tr].std(0, keepdims=True) + 1e-6
    Xg = torch.as_tensor((store.X - mu) / sd, device=device)
    clip_lo = torch.as_tensor(store.start[store.clip], device=device)
    clip_hi = torch.as_tensor(store.end[store.clip], device=device)
    y_all = torch.as_tensor(store.y.astype(np.float32), device=device)
    n_hf = store.X.shape[1] - n_lf
    model = CelikModel(n_lf, n_hf, 96, 160, cfg["dropout"]).to(device)
    pos_rate = float(store.y[f_tr].mean())
    crit = FocalLoss(2.0, float(np.clip(1.0 - pos_rate, 0.25, 0.75)), cfg["label_smooth"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    n_per_epoch = len(f_tr); steps = math.ceil(n_per_epoch / cfg["batch"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], steps_per_epoch=steps,
                                                epochs=cfg["epochs"], pct_start=0.1, anneal_strategy="cos")
    ema_decay = cfg["ema_ref"] ** (cfg["batch"] / cfg["ema_ref_batch"])
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    float_keys = [k for k, v in ema.items() if v.dtype.is_floating_point]
    other_keys = [k for k in ema if k not in float_keys]
    ytr = store.y[f_tr]
    w = np.where(ytr == 1, 1.0 / max(1, (ytr == 1).sum()), 1.0 / max(1, (ytr == 0).sum()))
    w_t = torch.as_tensor(w, dtype=torch.float, device=device)
    f_tr_t = torch.as_tensor(f_tr, device=device)
    yva = store.y[f_va]
    best_f1, best_state, best_thr, wait, ep_best, t_start = -1.0, None, 0.5, 0, 0, time.time()
    start_ep, start_step, draw, minutes_before = 1, 0, None, 0.0
    if ckpt_path and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        ema = ck["ema"]; best_state = ck["best_state"]; draw = ck["draw"]
        best_f1, best_thr, wait, ep_best = ck["best_f1"], ck["best_thr"], ck["wait"], ck["ep_best"]
        start_ep, start_step, minutes_before = ck["ep"], ck["step"], ck["minutes"]
        _set_rng_state(ck["rng"])
        log(f"   resumed from checkpoint: epoch {start_ep}, step {start_step}/{steps}, "
            f"best val F1 {best_f1:.3f} (epoch {ep_best}), {minutes_before:.0f} min already trained")

    def save_ckpt(ep_next, step_next, draw_now):
        if not ckpt_path:
            return
        tmp = ckpt_path + ".tmp"
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), ema=ema,
                        best_state=best_state, draw=draw_now, best_f1=best_f1, best_thr=best_thr, wait=wait,
                        ep_best=ep_best, ep=ep_next, step=step_next, rng=_rng_state(),
                        minutes=minutes_before + (time.time() - t_start) / 60), tmp)
        os.replace(tmp, ckpt_path)                 # atomic: a disconnect mid-save never corrupts it

    ema_f = [ema[k] for k in float_keys]
    live_f = [model.state_dict()[k] for k in float_keys]   # share storage with the live parameters/buffers
    t_ck = time.time(); ep = start_ep - 1
    for ep in range(start_ep, cfg["epochs"] + 1):
        model.train()
        if draw is None:
            draw = f_tr_t[torch.multinomial(w_t, n_per_epoch, replacement=True)]
        for i in range(start_step, steps):
            if ckpt_path and time.time() - t_ck > ckpt_minutes * 60:
                save_ckpt(ep, i, draw); t_ck = time.time()
            fb = draw[i * cfg["batch"]:(i + 1) * cfg["batch"]]
            if len(fb) == 0:
                break
            W = _windows(Xg, clip_lo, clip_hi, fb, R)
            xl = time_freq_mask(W[:, :, :n_lf], 3, 4, 0.7); xh = time_freq_mask(W[:, :, n_lf:], 3, 3, 0.7)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xl, xh), y_all[fb]); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step()
            with torch.no_grad():                  # same EMA update as before, fused across tensors
                torch._foreach_mul_(ema_f, ema_decay)
                torch._foreach_add_(ema_f, live_f, alpha=1 - ema_decay)
                if other_keys:
                    sd_now = model.state_dict()
                    for k in other_keys:
                        ema[k].copy_(sd_now[k])
        start_step, draw = 0, None
        live = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema)
        pva = 1 / (1 + np.exp(-_celik_logits(model, Xg, clip_lo, clip_hi, f_va, R, n_lf, device)))
        model.load_state_dict(live)
        thr = core.best_f1_threshold(yva, pva)
        f1 = core.f1_from_counts(core.binary_counts(yva, pva >= thr))
        if f1 > best_f1:
            best_f1, best_thr, ep_best, wait = f1, thr, ep, 0
            best_state = {k: v.detach().clone() for k, v in ema.items()}
        else:
            wait += 1
        if ckpt_path:
            log(f"   epoch {ep}: val F1 {f1:.3f} (best {best_f1:.3f} @ {ep_best}), "
                f"{minutes_before + (time.time() - t_start) / 60:.0f} min")
        if wait >= cfg["patience"]:
            break
        save_ckpt(ep + 1, 0, None); t_ck = time.time()
    model.load_state_dict(best_state)
    z_va = _celik_logits(model, Xg, clip_lo, clip_hi, f_va, R, n_lf, device)
    z_te = _celik_logits(model, Xg, clip_lo, clip_hi, f_te, R, n_lf, device)
    info = dict(epochs_run=ep, best_epoch=ep_best, val_f1=float(best_f1), params=count_params(model),
                minutes=minutes_before + (time.time() - t_start) / 60, batch=cfg["batch"], lr=cfg["lr"])
    log(f"   celik: best epoch {ep_best}/{ep}, val F1 {best_f1:.3f}, {info['minutes']:.1f} min")
    del Xg
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return dict(z_val=z_va.astype(np.float32), y_val=yva, clip_val=store.clip[f_va],
                z_test=z_te.astype(np.float32), y_test=store.y[f_te], clip_test=store.clip[f_te],
                t0_test=(store.t0[f_te] if store.t0 is not None else np.zeros(0))), info
