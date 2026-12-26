"""Lightweight AI autopitch: a small sequence model of the singer's pitch style.

Trained on labelled singing corpora (nlsf/pitchdata.py): given the phoneme
sequence, note structure and score tones of a phrase, predicts per 10 ms frame
the sung f0's deviation from a GLIDING base curve (score tone with
raised-cosine portamento ramps across contiguous note boundaries). Like
DiffSinger's pitch predictor, the target is the real sung f0 — vibrato
included, no pre-smoothing. The renderer (TrebleRenderer.LoadRenderedPitch)
runs the exported ONNX per phrase and falls back to the measured math glides
when a bank has no model.

    python -m nlsf.pitchmodel train              # fit + report held-out RMSE
    python -m nlsf.pitchmodel export [--out DIR] # ONNX + tokens json for banks

Model: phone embedding + continuous features -> BiGRU(128, 2 layers) ->
voiced logit + linear deviation. ~250k params; a whole phrase is one
inference, milliseconds on CPU.
"""
import json
import os
import sys

import numpy as np

from . import pitchdata

DS = pitchdata.OUT
# Per-bank models (DiffSinger-style): each bank gets a model trained on its own
# corpus. NLSF_SINGER (env) picks the corpus: "" = both pooled (legacy), "ad" =
# Adair, "pjs" = PJS. Holdouts are per singer, so eval always measures
# cross-song generalisation for THAT singer's model.
SINGER = os.environ.get("NLSF_SINGER", "")
_HOLDOUT_LISTS = {
    "": {"pjs098", "pjs099", "pjs100", "ad-16", "ad-17"},
    "pjs": {"pjs098", "pjs099", "pjs100"},
    "ad": {"ad-16", "ad-17"},
}
_IMG_LISTS = {"": {"pjs100", "ad-16"}, "pjs": {"pjs100"}, "ad": {"ad-16"}}
IMG_SONGS = _IMG_LISTS.get(SINGER, set())


def configure(ds=None, singer=None):
    """Point the pipeline at a custom dataset directory and singer tag — used
    for user-supplied DiffSinger datasets (voiceprint --autopitch)."""
    global DS, SINGER, IMG_SONGS
    if ds:
        DS = ds
    if singer is not None:
        SINGER = singer
        IMG_SONGS = _IMG_LISTS.get(singer, set())


def song_names():
    return [os.path.splitext(os.path.basename(p))[0] for p in glob_shards()]


def holdout_names():
    """Held-out song names: the known per-singer lists, or — for a custom
    dataset tag — every 10th song (at least one)."""
    if SINGER in _HOLDOUT_LISTS:
        return _HOLDOUT_LISTS[SINGER]
    if SINGER:
        names = song_names()
        return set(names[::10]) or set(names[-1:])
    return _HOLDOUT_LISTS[""]
WIN = 800          # frames per training chunk (8 s)
MIN_VOICED = 0.3   # chunk is dropped below this voiced fraction
EPOCHS = 40


def load_chunks():
    meta = json.load(open(os.path.join(DS, "meta.json"), encoding="utf-8"))
    train, held = [], []
    holdout = holdout_names()
    for p in sorted(glob_shards()):
        name = os.path.splitext(os.path.basename(p))[0]
        if SINGER and not name.startswith(SINGER) and SINGER in _HOLDOUT_LISTS:
            continue
        d = np.load(p)
        toks, cont, dev, voiced = d["toks"], d["cont"], d["dev"], d["voiced"]
        if len(toks) < WIN // 2:
            continue
        chunks = [slice(s, min(s + WIN, len(toks)))
                  for s in range(0, len(toks), WIN // 2)]
        for sl in chunks:
            if len(toks[sl]) < 100:
                continue
            item = (toks[sl], cont[sl], dev[sl], voiced[sl])
            (held if name in holdout else train).append(item)
    train = [c for c in train if c[3].mean() >= MIN_VOICED]
    return meta, train, held


def glob_shards():
    import glob as g
    return sorted(g.glob(os.path.join(DS, "*.npz")))


def build_model(vocab):
    import torch.nn as nn

    class PitchNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(vocab, 32)
            self.inp = nn.Linear(32 + 9, 128)
            self.gru = nn.GRU(128, 128, num_layers=2, batch_first=True,
                              bidirectional=True, dropout=0.1)
            self.voiced = nn.Linear(256, 1)
            self.pitch = nn.Linear(256, 1)
            self.logvar = nn.Linear(256, 1)

        def forward(self, toks, cont):
            h = self.inp(torch.cat([self.emb(toks), cont], -1))
            h, _ = self.gru(h)
            B, T, H = h.shape
            h2 = h.reshape(B * T, H)
            return (self.pitch(h2).reshape(B, T), self.voiced(h2).reshape(B, T),
                    self.logvar(h2).reshape(B, T))

    import torch
    return PitchNet()


def run_epoch(net, chunks, opt=None, dev_t=None):
    import torch
    training = opt is not None
    rng = np.random.default_rng(0 if not training else None)
    order = rng.permutation(len(chunks))
    tot = mse = nb = 0.0
    for s in range(0, len(order), 8):
        idx = order[s:s + 8]
        T = max(len(chunks[i][0]) for i in idx)
        toks = np.zeros((len(idx), T), dtype=np.int64)
        cont = np.zeros((len(idx), T, 9), dtype=np.float32)
        dev = np.zeros((len(idx), T), dtype=np.float32)
        msk = np.zeros((len(idx), T), dtype=np.float32)
        vo = np.full((len(idx), T), -1.0, dtype=np.float32)
        for r, i in enumerate(idx):
            t_, c_, d_, v_ = chunks[i]
            n = len(t_)
            toks[r, :n], cont[r, :n], dev[r, :n], msk[r, :n] = t_, c_, d_, v_
            vo[r, :n] = v_ * 2 - 1
        with torch.set_grad_enabled(training):
            toks_t = torch.from_numpy(toks)
            cont_t = torch.from_numpy(cont)
            msk_t = torch.from_numpy(msk)
            dev_t = torch.from_numpy(dev)
            pd, pv, plv = net(toks_t, cont_t)
            # Gaussian likelihood (heteroscedastic): the mean head gets the same
            # gradient as L2, but the model must ALSO learn WHERE the deviation
            # is large-but-unpredictable (vibrato on sustained notes) vs small
            # (glides). Sampling from that spread at inference is what keeps
            # the curve alive — a deterministic regressor shrinks to the mean.
            lv = torch.clamp(plv, -8.0, 2.0)
            nll = 0.5 * ((pd - dev_t) ** 2 * torch.exp(-lv) + lv)
            loss = (nll * msk_t).sum() / msk_t.sum().clamp(min=1)
            loss = loss + 0.5 * (torch.nn.functional.binary_cross_entropy_with_logits(
                pv, torch.from_numpy((vo + 1) / 2), reduction="none") * msk_t).mean()
            if training:
                opt.zero_grad()
                loss.backward()
                opt.step()
        with __import__("torch").no_grad():
            pred = pd.numpy()
        mse += (((pred - dev) ** 2) * msk).sum()
        tot += msk.sum()
        nb += 1
    return loss.item(), np.sqrt(mse / max(tot, 1))


def train(log=print, tb=True):
    import torch
    from torch.utils.tensorboard import SummaryWriter
    meta, train, held = load_chunks()
    log(f"{len(train)} train chunks, {len(held)} held-out")
    torch.manual_seed(0)
    net = build_model(len(meta["tokens"]))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    # contour images land here every few epochs so the fit can be watched
    # (tensorboard --logdir nlsf/data/pitchds/runs)
    img_songs = IMG_SONGS
    best = (1e9, -1)
    tag = SINGER or "pooled"
    path = os.path.join(DS, f"pitchnet-{tag}.pt")
    writer = SummaryWriter(os.path.join(DS, "runs", tag)) if tb else None
    for ep in range(EPOCHS):
        loss, rmse = run_epoch(net, train, opt)
        with torch.no_grad():
            _, hrmse = run_epoch(net, held)
            if ep % 2 == 0 or ep == EPOCHS - 1:
                m = held_metrics(net)
                if writer and m:
                    writer.add_scalar("held/shape_r", m["shape_r"], ep)
                    writer.add_scalar("held/offkey_cents", m["offkey_c"], ep)
                    writer.add_scalar("held/var_ratio", m["var_ratio"], ep)
                    writer.add_scalar("held/var_ratio_sampled", m["var_ratio_s"], ep)
                    writer.add_scalar("held/shape_sampled", m["shape_s"], ep)
                for name, pred, lv, dev, v, _ in _predict_held(net):
                    if name in img_songs and writer:
                        writer.add_image(f"contour/{name}",
                                         _contour_fig(name, pred, dev, v), ep,
                                         dataformats="HWC")
        if hrmse < best[0]:
            best = (hrmse, ep)
            torch.save(net.state_dict(), path)  # keep the best held-out epoch
        if writer:
            writer.add_scalar("train/rmse", rmse, ep)
            writer.add_scalar("train/loss", loss, ep)
            writer.add_scalar("held/rmse", hrmse, ep)
        log(f"  ep {ep + 1}: loss {loss:.4f} train rmse {rmse:.3f} st, held {hrmse:.3f} st"
            + (" *" if hrmse == best[0] else ""))
    log(f"best held rmse {best[0]:.3f} st at ep {best[1] + 1}")
    if writer:
        writer.close()
    net.load_state_dict(torch.load(path, map_location="cpu"))
    return net, meta


def load_net(log=print):
    """Load this singer's checkpoint (training it first if missing)."""
    import torch
    meta = json.load(open(os.path.join(DS, "meta.json"), encoding="utf-8"))
    net = build_model(len(meta["tokens"]))
    path = os.path.join(DS, f"pitchnet-{SINGER or 'pooled'}.pt")
    if not os.path.exists(path):
        train(log)
    net.load_state_dict(torch.load(path, map_location="cpu"))
    net.eval()
    return net, meta


def _predict_held(net):
    """[(name, pred, logvar, dev, voiced, cont)] for every holdout song — the
    model gets only what inference gets (tokens + note-pattern features)."""
    import torch
    out = []
    for name in sorted(holdout_names()):
        p = os.path.join(DS, name + ".npz")
        if not os.path.exists(p):
            continue
        d = np.load(p)
        toks, cont, dev, voiced = d["toks"], d["cont"], d["dev"], d["voiced"]
        with torch.no_grad():
            pd, _, plv = net(torch.from_numpy(toks[None]), torch.from_numpy(cont[None]))
        out.append((name, pd[0].numpy(), plv[0].numpy(), dev, voiced > 0.5, cont))
    return out


def sample_dev(pred, logvar, n_frames, seed=0, corr_s=0.12):
    """One draw from the predicted spread: mean + sigma * temporally-correlated
    noise (correlation time corr_s ~ vibrato scale, so the wiggle is smooth).
    The renderer does the same with a per-phrase seed."""
    rng = np.random.default_rng(seed)
    sig = np.exp(np.clip(logvar, -8, 2) / 2.0)
    k = max(1, int(3 * corr_s / 0.01))
    w = np.exp(-0.5 * (np.arange(-k, k + 1) * 0.01 / (corr_s / 2)) ** 2)
    w /= w.sum()
    eps = rng.standard_normal(n_frames + 2 * k)
    eps = np.convolve(eps, w, mode="valid")
    eps = eps / max(eps.std(), 1e-9)
    return pred + sig * eps[:n_frames]


def held_metrics(net):
    """Pooled shape/off-key/variance metrics over the holdout songs.

    shape_r     r of ~60ms-smoothed pred vs true (contour follow)
    offkey_c    rmse of the smoothed curves in cents (microtonal accuracy)
    var_ratio   std(pred dev) / std(true dev) on raw curves — <1 means the
                model flattens: scoops and drifts undersized
    var_ratio_s the same for SAMPLED curves (mean + sigma*correlated noise) —
                the number that matters once inference samples the spread
    shape_s     contour follow of the sampled curves
    """
    from .pitchdata import SLOW_SIGMA, HOP
    ps, ys, pr, yr, sr, sy2 = [], [], [], [], [], []
    for name, pred, lv, dev, v, _ in _predict_held(net):
        def smooth(x):
            k = int(3 * SLOW_SIGMA / HOP)
            w = np.exp(-0.5 * (np.arange(-k, k + 1) * HOP / SLOW_SIGMA) ** 2)
            w /= w.sum()
            return np.convolve(np.pad(x, k, mode="edge"), w, mode="valid")
        samp = sample_dev(pred, lv, len(pred), seed=hash(name) % (2**31))
        ps.append(smooth(pred)[v]); ys.append(smooth(dev)[v])
        pr.append(pred[v]); yr.append(dev[v])
        sr.append(samp[v]); sy2.append(dev[v])
    if not pr:
        return None
    p, y = np.concatenate(pr), np.concatenate(yr)
    s = np.concatenate(sr)
    return {"shape_r": float(np.corrcoef(np.concatenate(ps), np.concatenate(ys))[0, 1]),
            "offkey_c": float(np.sqrt(((np.concatenate(ps) - np.concatenate(ys)) ** 2).mean())) * 100,
            "var_ratio": float(p.std() / max(y.std(), 1e-9)),
            "var_ratio_s": float(s.std() / max(y.std(), 1e-9)),
            "shape_s": float(np.corrcoef(s, y)[0, 1])}


def _contour_fig(name, pred, dev, v):
    """pred vs sung deviation for one song: raw + smoothed, voiced only."""
    from .pitchdata import SLOW_SIGMA, HOP
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = int(3 * SLOW_SIGMA / HOP)
    w = np.exp(-0.5 * (np.arange(-k, k + 1) * HOP / SLOW_SIGMA) ** 2)
    w /= w.sum()
    sm = lambda x: np.convolve(np.pad(x, k, mode="edge"), w, mode="valid")
    idx = np.where(v)[0]
    fig, ax = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
    ax[0].plot(idx, pred[idx], label="pred", lw=0.8)
    ax[0].plot(idx, dev[idx], label="sung", lw=0.8, alpha=0.7)
    ax[0].set_title(f"{name}: raw deviation from gliding base (st)")
    ax[0].legend(loc="upper right")
    ax[1].plot(idx, sm(pred)[idx], label="pred smooth", lw=1.2)
    ax[1].plot(idx, sm(dev)[idx], label="sung smooth", lw=1.2, alpha=0.7)
    ax[1].set_title("smoothed (~60 ms): the contour the renderer would draw")
    ax[1].legend(loc="upper right")
    fig.tight_layout()
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return img


def evaluate(net, log=print):
    """Hidden-segment scoring: every HOLDOUT song is a sample the model never
    saw. Feed the model ONLY what inference gets (tokens, continuous features
    from the note pattern) and score the predicted deviation against the sung
    one on voiced frames — per song and pooled.

      rmse       predicted dev vs the sung f0 dev (st); the zero-deviation
                 baseline (curve sitting exactly on the gliding base) is shown
                 beside it, so < baseline means the model adds real style
      corr       Pearson r of predicted vs sung dev (raw — vibrato phase the
                 model cannot know from the score caps this, so it is NOT the
                 headline number)
      shape      r of the ~60 ms-smoothed curves: does the predicted CONTOUR
                 (scoops, drift, glide timing) follow the sung one
      off-key    rmse of the smoothed curves in cents — how far the rendered
                 pitch sits from what was actually sung (microtonal drift)
      bnd/mid    smoothed rmse split at 90 ms from a note boundary
    """
    import torch  # noqa: F401 — kept so a missing torch fails fast
    from .pitchdata import SLOW_SIGMA, HOP

    def smooth(x):
        k = int(3 * SLOW_SIGMA / HOP)
        w = np.exp(-0.5 * (np.arange(-k, k + 1) * HOP / SLOW_SIGMA) ** 2)
        w /= w.sum()
        return np.convolve(np.pad(x, k, mode="edge"), w, mode="valid")

    rows = []
    P, Y = [], []
    for name, pred, lv, dev, v, cont in _predict_held(net):
        if v.sum() < 20:
            continue
        ps, ys = smooth(pred), smooth(dev)
        err = pred[v] - dev[v]
        serr = ps[v] - ys[v]
        since, till = cont[v, 2], cont[v, 3]
        bnd = np.minimum(since, till) < 0.09
        mid = ~bnd & (np.minimum(since, till) > 0.25)
        row = (name,
               float(np.sqrt((err ** 2).mean())),
               float(np.sqrt((dev[v] ** 2).mean())),
               float(np.corrcoef(pred[v], dev[v])[0, 1]),
               float(np.corrcoef(ps[v], ys[v])[0, 1]),
               float(np.sqrt((serr ** 2).mean())) * 100,
               float(np.sqrt((serr[bnd] ** 2).mean())) if bnd.any() else float("nan"),
               float(np.sqrt((serr[mid] ** 2).mean())) if mid.any() else float("nan"))
        rows.append(row)
        P.append(ps[v])
        Y.append(ys[v])
    if not rows:
        log("no holdout shards found")
        return
    log("hidden-segment eval (songs the model never saw):")
    log("  song        rmse(base)   corr   shape  off-key  bnd/mid rmse")
    for name, rmse, base, r, rs, c, rb, rm in rows:
        log(f"  {name:<10}  {rmse:.3f} ({base:.3f})  {r:+.2f}  {rs:+.2f}  {c:5.0f}c  "
            f"{rb:.3f} / {rm:.3f}")
    p, y = np.concatenate(P), np.concatenate(Y)
    log(f"  POOLED smoothed off-key {np.sqrt(((p - y) ** 2).mean()) * 100:.0f} cents, "
        f"shape r {np.corrcoef(p, y)[0, 1]:+.2f}")


def export(net, meta, out_dir, log=print):
    import torch
    os.makedirs(out_dir, exist_ok=True)
    net.eval()
    toks = torch.zeros(1, 16, dtype=torch.int64)
    cont = torch.zeros(1, 16, 9)
    torch.onnx.export(
        net, (toks, cont), os.path.join(out_dir, "pitch.onnx"),
        input_names=["tokens", "cont"], output_names=["dev", "voiced", "logvar"],
        dynamic_axes={"tokens": {1: "T"}, "cont": {1: "T"},
                      "dev": {1: "T"}, "voiced": {1: "T"}, "logvar": {1: "T"}},
        opset_version=17)
    bank_meta = {"tokens": meta["tokens"], "vowels": meta["vowels"],
                 "tone_mean": meta["tone_mean"], "cont_names": meta["cont_names"],
                 "base": meta.get("base", {})}
    json.dump(bank_meta, open(os.path.join(out_dir, "pitch_tokens.json"), "w", encoding="utf-8"), indent=1)
    log(f"exported {out_dir}/pitch.onnx + pitch_tokens.json")


def plots(out_dir=None, log=print):
    """PNG contour comparisons (pred vs sung) for every holdout song, plus the
    variance ratio that diagnoses flatness: <1 means undersized scoops/drifts."""
    net, _ = load_net(log)
    out_dir = out_dir or os.path.join(DS, "plots", SINGER or "pooled")
    os.makedirs(out_dir, exist_ok=True)
    m = held_metrics(net)
    log(f"{SINGER or 'pooled'}: shape r {m['shape_r']:+.2f}, off-key {m['offkey_c']:.0f} cents, "
        f"variance ratio {m['var_ratio']:.2f} mean / {m['var_ratio_s']:.2f} sampled "
        f"(1.0 = same liveliness as the singer)")
    for name, pred, lv, dev, v, _ in _predict_held(net):
        img = _contour_fig(name, sample_dev(pred, lv, len(pred), seed=1), dev, v)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.image as mi
        mi.imsave(os.path.join(out_dir, f"{name}.png"), img)
        vr = pred[v].std() / max(dev[v].std(), 1e-9)
        log(f"  {name}: variance ratio {vr:.2f} -> {os.path.join(out_dir, name + '.png')}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "train"
    if cmd == "build":
        pitchdata.build()
    elif cmd == "train":
        train()
    elif cmd == "eval":
        net, _ = load_net()
        evaluate(net)
    elif cmd == "plot":
        plots()
    elif cmd == "export":
        net, meta = load_net()
        out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else os.path.join(DS, "onnx")
        export(net, meta, out)
