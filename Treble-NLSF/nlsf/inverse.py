"""Learned inverse model: harmonic envelope + pitch -> tract and source settings.

Trained on this simulator's own renders (never on LPC / reflection-coefficient
area estimates, which put constrictions in the wrong place): random voice
settings are drawn from plausible ranges, sung through the simulator,
measured exactly as recordings are measured (periodic.measure), and a small
network learns to map the measurement back to the settings. Because the
renders include source-tract interaction, yielding walls and the nose, the
inverse knows what this model does, not what a lossless tube would do.

Each output has a predicted uncertainty (Gaussian negative log likelihood):
settings the envelope can't pin down (several shapes giving the same
formants) come out uncertain instead of confidently wrong, and fitting can
weigh them accordingly. Predictions seed the analysis-by-synthesis fit
(vowelfit / voiceprint), which still makes the final choice.

    python -m nlsf.inverse data N       # render N training examples (bounded pool)
    python -m nlsf.inverse train        # fit the network
    python -m nlsf.inverse check        # accuracy on held-out renders
"""
import glob
import os
import sys

import numpy as np

DATA = os.path.join(os.path.dirname(__file__), "data", "inverse")
MODEL = os.path.join(DATA, "model.pt")

# feature grid: harmonic levels interpolated on log frequency
GRID = np.geomspace(100.0, 8000.0, 56)

# (name, lo, hi, log scale) of every predicted setting
PARAMS = (("front", 0.02, 0.98, False), ("open", 0.02, 0.98, False), ("round", 0.02, 0.98, False),
          ("scale", 0.78, 1.12, False), ("pharynx", 0.65, 1.25, False),
          ("adduction", -0.02, 0.06, False), ("taper", 0.0005, 0.015, True),
          ("lung", 0.6, 1.8, False), ("hf_loss", 0.02, 0.6, False),
          ("epilarynx", 0.3, 0.8, False), ("register", 0.0, 1.0, False))
F0_RANGE = (90.0, 650.0)


# ---------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------

def features(h):
    """Fixed-length input from a Harmonics measurement: levels on GRID (dB,
    mean-removed; bins below H1 are held at H1's level and flagged by the
    mask), the mask, confidence on GRID, and log pitch."""
    k = np.arange(1, len(h.db) + 1)
    fr = h.f0 * k
    lf = np.log(fr)
    db = np.interp(np.log(GRID), lf, h.db)
    conf = np.interp(np.log(GRID), lf, h.confidence)
    below = GRID < 0.9 * h.f0
    above = GRID > fr[-1] * 1.05
    mask = (~below & ~above).astype(float)
    db = db - (np.sum(db * mask) / max(mask.sum(), 1))
    db = np.where(mask > 0, db, 0.0)
    conf = np.where(mask > 0, conf, 0.0)
    return np.concatenate([db / 20.0, mask, conf, [np.log2(h.f0 / 220.0)]]).astype(np.float32)


# ---------------------------------------------------------------------------
# training data
# ---------------------------------------------------------------------------

def sample(rng):
    """Random settings (dict) and pitch."""
    p = {}
    for name, lo, hi, lg in PARAMS:
        u = rng.random()
        p[name] = float(np.exp(np.log(lo) + u * np.log(hi / lo))) if lg else float(lo + u * (hi - lo))
    # registers are mostly one or the other
    r = rng.random()
    p["register"] = 0.0 if r < 0.45 else (1.0 if r < 0.9 else p["register"])
    # breath noise, as recordings have (level and colour)
    p["aspiration"] = float(np.exp(rng.uniform(np.log(0.05), np.log(10.0))))
    p["asp_cutoff"] = float(np.exp(rng.uniform(np.log(1500.0), np.log(12000.0))))
    f0 = float(np.exp(rng.uniform(np.log(F0_RANGE[0]), np.log(F0_RANGE[1]))))
    return p, f0


def render(p, f0):
    """Harmonics of a vowel sung with settings p at f0, or None."""
    from . import periodic, vowels, vowelfit
    area = vowels.chart_shape({k: p[k] for k in vowels.CHART_KEYS}, p["epilarynx"])
    src = dict(adduction=p["adduction"], taper=p["taper"], lung=p["lung"],
               register=p["register"], pharynx=p["pharynx"], hf_loss=p["hf_loss"],
               aspiration=p.get("aspiration", 0.0), asp_cutoff=p.get("asp_cutoff"))
    x = vowelfit.render(area, p["scale"], src, f0, f0)
    if not np.all(np.isfinite(x)):
        return None
    # measured the way recordings are (vowelfit.reference), breath and all
    return periodic.measure(x, 44100, fmax=vowelfit.FMAX)


def _target(p):
    """Settings scaled to 0..1 (log where marked)."""
    out = []
    for name, lo, hi, lg in PARAMS:
        x = p[name]
        out.append(np.log(x / lo) / np.log(hi / lo) if lg else (x - lo) / (hi - lo))
    return np.array(out, np.float32)


def _from_target(y):
    out = {}
    for (name, lo, hi, lg), v in zip(PARAMS, y):
        v = float(np.clip(v, 0.0, 1.0))
        out[name] = float(np.exp(np.log(lo) + v * np.log(hi / lo))) if lg else lo + v * (hi - lo)
    return out


def _data_job(args):
    seed, n = args
    rng = np.random.default_rng(seed)
    X, Y = [], []
    for _ in range(n):
        p, f0 = sample(rng)
        try:
            h = render(p, f0)
        except Exception:
            h = None
        from .vowelfit import MAX_RESIDUAL
        if (h is None or not np.all(np.isfinite(h.db)) or h.residual > MAX_RESIDUAL
                or h.confidence[:3].mean() < 0.5):
            continue      # what vowelfit.reference rejects in recordings too
        X.append(features(h))
        Y.append(_target(p))
    return np.array(X), np.array(Y)


def make_data(n, chunk=500, log=print):
    """Render n examples into DATA/chunk_*.npz (appends)."""
    from .parallel import pool as Pool
    os.makedirs(DATA, exist_ok=True)
    start = len(glob.glob(os.path.join(DATA, "chunk_*.npz")))
    jobs = [(1000 + start + i, chunk) for i in range(max(1, n // chunk))]
    kept = 0
    with Pool() as pool:
        for i, (X, Y) in enumerate(pool.imap_unordered(_data_job, jobs)):
            np.savez(os.path.join(DATA, f"chunk_{start + i:04d}.npz"), X=X, Y=Y)
            kept += len(X)
            log(f"  chunk {i + 1}/{len(jobs)}: {kept} examples kept")
    return kept


def load_data():
    Xs, Ys = [], []
    for f in sorted(glob.glob(os.path.join(DATA, "chunk_*.npz"))):
        d = np.load(f)
        if len(d["X"]):
            Xs.append(d["X"])
            Ys.append(d["Y"])
    return np.concatenate(Xs), np.concatenate(Ys)


# ---------------------------------------------------------------------------
# network
# ---------------------------------------------------------------------------

def _net(n_in, n_out, drop=0.1):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(n_in, 256), nn.GELU(), nn.Dropout(drop),
                         nn.Linear(256, 256), nn.GELU(), nn.Dropout(drop),
                         nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 2 * n_out))


AUG_TILT_DB = 4.0     # sd of a random smooth spectral colouring (microphone,
                      # room, distance), linear + quadratic in log frequency
AUG_NOISE_DB = 1.5    # sd of independent per-bin level jitter


def _augment(xb):
    """Recording-chain colouring the envelope must not be fooled by."""
    import torch
    n, g = len(xb), len(GRID)
    lg = torch.tensor(np.linspace(-1, 1, g), dtype=xb.dtype)
    a = torch.randn(n, 1) * AUG_TILT_DB / 20
    b = torch.randn(n, 1) * AUG_TILT_DB / 20
    db, mask = xb[:, :g], xb[:, g:2 * g]
    db = db + (a * lg + b * (lg ** 2 - 1 / 3) + torch.randn(n, g) * AUG_NOISE_DB / 20) * mask
    db = (db - (db * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp(min=1)) * mask
    return torch.cat([db, xb[:, g:]], 1)


def train(epochs=200, log=print):
    import torch
    torch.set_num_threads(4)
    X, Y = load_data()
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(X))
    n_val = max(200, len(X) // 10)
    va, tr = idx[:n_val], idx[n_val:]
    Xt, Yt = torch.tensor(X[tr]), torch.tensor(Y[tr])
    Xv, Yv = torch.tensor(X[va]), torch.tensor(Y[va])
    net = _net(X.shape[1], Y.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)

    def nll(out, y):
        mu, logv = out[:, :y.shape[1]], out[:, y.shape[1]:].clamp(-12, 3)
        return (0.5 * (logv + (y - mu) ** 2 / logv.exp())).mean()

    best, best_state = 1e9, None
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 256):
            b = perm[i:i + 256]
            opt.zero_grad()
            loss = nll(net(_augment(Xt[b])), Yt[b])
            loss.backward()
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            v = nll(net(Xv), Yv).item()
        if v < best:
            best, best_state = v, {k: t.clone() for k, t in net.state_dict().items()}
        if ep % 20 == 0 or ep == epochs - 1:
            log(f"  epoch {ep:3d}: validation nll {v:.3f}")
    torch.save(dict(state=best_state, n_in=X.shape[1], n_out=Y.shape[1],
                    params=[p[0] for p in PARAMS]), MODEL)
    log(f"saved {MODEL} ({len(tr)} training, {len(va)} validation examples)")
    return best


_NET = None


def predict(h):
    """{setting: (value, sd)} for a Harmonics measurement (sd in the
    setting's own units, from the predicted 0..1-scale uncertainty)."""
    global _NET
    import torch
    if _NET is None:
        d = torch.load(MODEL, weights_only=False)
        _NET = _net(d["n_in"], d["n_out"])
        _NET.load_state_dict(d["state"])
        _NET.eval()
    with torch.no_grad():
        out = _NET(torch.tensor(features(h))[None])[0].numpy()
    n = len(PARAMS)
    mu, sd = out[:n], np.exp(0.5 * np.clip(out[n:], -12, 3))
    val = _from_target(mu)
    res = {}
    for (name, lo, hi, lg), m, s in zip(PARAMS, mu, sd):
        span = (val[name] * np.log(hi / lo)) if lg else (hi - lo)
        res[name] = (val[name], float(s * span))
    return res


def check(n=400, log=print):
    """Accuracy on fresh renders (never seen in training): median absolute
    error and how well the predicted uncertainty tracks it, per setting."""
    rng = np.random.default_rng(987654)
    errs = {p[0]: [] for p in PARAMS}
    zs = {p[0]: [] for p in PARAMS}
    done = 0
    while done < n:
        p, f0 = sample(rng)
        h = render(p, f0)
        from .vowelfit import MAX_RESIDUAL
        if h is None or h.residual > MAX_RESIDUAL or h.confidence[:3].mean() < 0.5:
            continue
        pr = predict(h)
        for name, *_ in PARAMS:
            e = pr[name][0] - p[name]
            errs[name].append(abs(e))
            zs[name].append(abs(e) / max(pr[name][1], 1e-9))
        done += 1
    log(f"held-out renders: {n}")
    for name, lo, hi, _ in PARAMS:
        log(f"  {name:10s} median error {np.median(errs[name]):.4f} (range {hi - lo:.3g}); "
            f"median |error| / predicted sd {np.median(zs[name]):.2f}")
    return errs


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "data":
        make_data(int(sys.argv[2]) if len(sys.argv) > 2 else 20000)
    elif cmd == "train":
        train(int(sys.argv[2]) if len(sys.argv) > 2 else 200)
    else:
        check()
