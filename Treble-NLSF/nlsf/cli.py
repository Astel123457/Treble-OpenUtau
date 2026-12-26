"""Command line interface.

  python -m nlsf say "_ h @ l o U _" [--f0 120] [--scale 1.0] [-o out.wav] [--play]
  python -m nlsf sing examples/scores/sakura.txt [-o out.wav] [--play]
  python -m nlsf ui [score.txt] [--no-audio]
  python -m nlsf editor [song.ustx | song.tnp.json]
  python -m nlsf shot -o out/ui.png [--score file --at 2.0 | --vowel i --f0 220 --hold s]
  python -m nlsf ust song.ust --list            (phrases with times and lyrics)
  python -m nlsf ust song.ust [--phrases 12:15 | --notes 10:60 | --start 12.5 --length 8]
                              [--transpose -5] [-o out.wav] [--play]
  python -m nlsf voiceprint ~/.local/share/OpenUtau/Singers/<bank> --name mybank
  python -m nlsf bench
  python -m nlsf phones
  python -m nlsf devices
"""
import argparse
import os
import sys
import time

import numpy as np


def _write(path, audio, fs):
    import soundfile as sf
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    sf.write(path, audio / (np.max(np.abs(audio)) or 1.0) * 0.9, fs)
    print(f"wrote {path} ({len(audio) / fs:.2f} s)")


def _play(audio, fs):
    import sounddevice as sd
    sd.play(audio / (np.max(np.abs(audio)) or 1.0) * 0.8, fs)
    sd.wait()


def cmd_say(a):
    from .phonemes import speak
    r = speak(a.phones, f0=a.f0, tract_scale=a.scale, pitch_lock=not a.no_lock,
              lung_pressure=a.lung)
    if a.out:
        _write(a.out, r.audio, r.fs)
    if a.play:
        _play(r.audio, r.fs)


def cmd_sing(a):
    from .score import render_score
    t = time.time()
    audio, fs, comp = render_score(open(a.score, encoding="utf-8").read())
    print(f"rendered {comp.duration:.2f} s in {time.time() - t:.2f} s; phones: "
          + " ".join(s for s, _, _ in comp.segments))
    out = a.out or os.path.join("out", os.path.splitext(os.path.basename(a.score))[0] + ".wav")
    _write(out, audio, fs)
    if a.play:
        _play(audio, fs)


def parse_range(a, u=None):
    kw = {}
    if a.phrases and u is not None:
        from . import ust
        ph = ust.phrases(u)
        lo, _, hi = a.phrases.partition(":")
        lo = int(lo) if lo else 0
        hi = int(hi) if hi else (lo if ":" not in a.phrases else len(ph) - 1)
        kw["first"], kw["last"] = ph[lo].first, ph[hi].last
    elif a.notes:
        lo, _, hi = a.notes.partition(":")
        kw["first"] = int(lo) if lo else None
        kw["last"] = int(hi) if hi else None
    elif a.start is not None:
        kw["start"], kw["length"] = a.start, a.length
    else:
        kw["max_notes"] = a.max
    return kw


def cmd_ust(a):
    from . import ust
    from .score import render_score
    u = ust.read(a.file)
    if a.list:
        print(f"{os.path.basename(a.file)}: tempo {u.tempo:g}, {len(u.notes)} notes")
        print(f"{'#':>3s}  {'time':>15s}  {'notes':>9s}  {'range':>9s}  lyrics")
        for p in ust.phrases(u):
            print(f"{p.index:3d}  {ust.fmt_time(p.start):>7s}-{ust.fmt_time(p.end):<7s}  "
                  f"{p.first:4d}-{p.last:<4d}  {ust.note_name(p.low + a.transpose):>4s}-"
                  f"{ust.note_name(p.high + a.transpose):<4s}  {p.text}")
        return
    text, info = ust.to_score(u, scale=a.scale, transpose=a.transpose,
                              lung=a.lung, profile=a.profile, **parse_range(a, u))
    print(f"{os.path.basename(a.file)}: tempo {u.tempo:g}, {len(u.notes)} notes; "
          f"importing {info['notes']} notes ({info['sung']} sung, "
          f"{info['seconds']:.1f} s)" + (f", profile {a.profile}" if a.profile
                                          else f", tract scale {info['scale']:g}"))
    stem = os.path.splitext(os.path.basename(a.file))[0]
    score_path = a.score or os.path.join("out", f"ust_{stem}.txt")
    os.makedirs(os.path.dirname(score_path) or ".", exist_ok=True)
    with open(score_path, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(f"wrote score {score_path}")
    if a.print:
        print(text)
    t = time.time()
    audio, fs, comp = render_score(text)
    print(f"rendered {comp.duration:.1f} s in {time.time() - t:.1f} s")
    _write(a.out or os.path.join("out", f"ust_{stem}.wav"), audio, fs)
    if a.play:
        _play(audio, fs)


def _refine_ab(prof, samples, name):
    """out/voiceprint_<name>_refined.wav: per anchor vowel, a recording then
    the refined synthesis at the recording's pitch."""
    import soundfile as sf
    from scipy.signal import resample_poly
    from . import vowels, vowelfit
    parts = []
    for v in prof.model.get("anchors", []):
        lst = samples.get(v) or []
        refs = [(x, fs) for x, fs, _ in lst if vowelfit.reference(x, fs) is not None]
        if not refs:
            continue
        x, fs = refs[0]
        h = vowelfit.reference(x, fs)
        rec = resample_poly(x, 44100, fs) if fs != 44100 else x
        syn = vowelfit.render(vowels.shape(prof.vowels[v]), prof.tract_scale, prof.source,
                              h.f0, prof.f0)[int(0.1 * 44100):]
        n = min(len(rec), len(syn))
        for y in (rec[:n], syn[:n]):
            parts += [y / (np.abs(y).max() or 1) * 0.8, np.zeros(int(0.2 * 44100))]
        parts.append(np.zeros(int(0.3 * 44100)))
    if parts:
        os.makedirs("out", exist_ok=True)
        path = f"out/voiceprint_{name}_refined.wav"
        sf.write(path, np.concatenate(parts), 44100)
        print(f"wrote {path} (each vowel: recording, then synthesis)")


def _load_table(path):
    """A user phoneme table from a JSON file: a flat {symbol: x-sampa}
    object, or {"map": {...}}."""
    import json
    t = json.load(open(path, encoding="utf-8"))
    m = t.get("map") if isinstance(t, dict) and "map" in t else t
    if not isinstance(m, dict) or not m:
        raise SystemExit('voiceprint: --table must be a JSON object of '
                         '{symbol: "x-sampa"} or {"map": {...}}')
    return {str(k): str(v) for k, v in m.items()}


def cmd_voiceprint(a):
    if not a.name and not getattr(a, "detect", False):
        raise SystemExit("voiceprint: --name is required (except with --detect)")
    table = _load_table(a.table) if getattr(a, "table", None) else None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import soundfile as sf
    from . import voiceprint as VP, vowels
    t = time.time()
    if a.detect:
        if not a.bank:
            raise SystemExit("voiceprint: --detect needs a voicebank folder")
        rep = VP.scan(a.bank, a.folder, table)
        n = sum(len(v) for k, v in rep.items() if k != "tokens")
        nv, nc = len(rep["vowel"]), len(rep["cv"])
        print(f"{n} distinct aliases: {nv} vowels, {nc} CVs, {n - nv - nc} unresolved")
        if rep["vowel"]:
            vs = sorted(rep["vowel"].items())
            shown = " ".join(f"{k}->{v}" for k, v in vs[:40])
            if len(vs) > 40:
                shown += f" ... (+{len(vs) - 40} more)"
            print("vowels: " + shown)
        if rep["other"]:
            print("unresolved tokens (map these in a --table JSON):")
            toks = sorted(rep["tokens"].items(), key=lambda kv: -kv[1])
            for tok, n in toks[:60]:
                if n > 0:
                    print(f"  {tok} x{n}")
            if len(toks) > 60:
                print(f"  ... (+{len(toks) - 60} more)")
        return
    if a.source_only:
        prof = VP.refit_source(VP.load(a.name))
        if table:
            prof.source["phoneme_table"] = {"map": table}
        print(f"saved profile {prof.save()} ({time.time() - t:.0f} s)")
        return
    if a.stability_only:
        prof = VP.load(a.name)
        if table:
            prof.source["phoneme_table"] = {"map": table}
        VP.stability_map(prof)
        print(f"saved profile {prof.save()} ({time.time() - t:.0f} s)")
        return
    if not a.bank:
        raise SystemExit("voiceprint: a voicebank folder is needed (or --source-only)")
    dataset = None
    if isinstance(a.bank, str) and VP.is_dataset_folder(a.bank):
        # a DiffSinger dataset folder (wav + .lab, like the Adair/PJS singing
        # sets): index the labelled vowels, then voiceprint from the index
        dataset = a.bank
        from . import singdata
        pairs = VP.dataset_pairs(dataset)
        print(f"DiffSinger dataset: {len(pairs)} labelled songs")
        singdata.index_labels(a.name, [w for w, _ in pairs], lang=VP.dataset_lang(pairs))
        a.bank = f"singing:{a.name}"
    elif a.autopitch:
        raise SystemExit("voiceprint: --autopitch needs a DiffSinger dataset "
                         "folder (wav files with .lab beside them)")
    if a.also:
        a.bank = [a.bank] + list(a.also)
    if a.layers_only:
        from . import layerfit
        prof = VP.load(a.name)
        if table:
            prof.source["phoneme_table"] = {"map": table}
        layerfit.fit(prof, a.bank)
        VP.stability_map(prof)
        print(f"saved profile {prof.save()} ({time.time() - t:.0f} s)")
        return
    if a.chart:
        prof = VP.refit_chart(VP.load(a.name), a.bank, a.folder, a.max, chain=a.chain)
        if table:
            prof.source["phoneme_table"] = {"map": table}
        print(f"saved profile {prof.save()} ({time.time() - t:.0f} s)")
        return
    if a.tone_only:
        from . import tonefit
        prof = VP.load(a.name)
        if table:
            prof.source["phoneme_table"] = {"map": table}
        samples = VP.collect(a.bank, a.folder, a.max, table)
        print("register ...")
        tonefit.fit_register(prof, samples)
        print("breath noise from harmonic clarity ...")
        b1 = tonefit.fit_breath(prof, a.bank, samples)
        print("tone ...")
        rep = tonefit.fit(prof, samples)
        print("breath noise again ...")
        b2 = tonefit.fit_breath(prof, a.bank, samples)
        if a.chain:
            print("recording chain ...")
            tonefit.fit_chain(prof, samples)
        else:
            prof.source.pop("chain_eq", None)
        prof.refinement = dict(prof.refinement or {}, tone=VP._jsonable(dict(breath=b1, tone=rep, breath2=b2)))
        VP.stability_map(prof)
        print(f"saved profile {prof.save()} ({time.time() - t:.0f} s)")
        return
    if a.glottal_only:
        prof = VP.load(a.name)
        if table:
            prof.source["phoneme_table"] = {"map": table}
        VP.fit_glottal(prof, VP.collect(a.bank, a.folder, a.max))
        VP.stability_map(prof)
        print(f"saved profile {prof.save()} ({time.time() - t:.0f} s)")
        return
    if a.noise_only:
        prof = VP.load(a.name)
        if table:
            prof.source["phoneme_table"] = {"map": table}
        VP.fit_noise(prof, VP.collect(a.bank, a.folder, a.max))
        VP.stability_map(prof)
        print(f"saved profile {prof.save()} ({time.time() - t:.0f} s)")
        return
    if a.refine_only:
        prof = VP.load(a.name)
        if table:
            prof.source["phoneme_table"] = {"map": table}
        samples = VP.collect(a.bank, a.folder, a.max, table)
        VP.refine_profile(prof, samples)
        VP.stability_map(prof)
        print(f"saved profile {prof.save()} ({time.time() - t:.0f} s)")
        _refine_ab(prof, samples, a.name)
        return
    if a.consonants_only:
        prof = VP.load(a.name)
        if table:
            prof.source["phoneme_table"] = {"map": table}
        cs = VP.fit_consonants(prof, VP.banks(a.bank)[0], a.folder)
        path = prof.save()
        print(f"saved profile {path} ({time.time() - t:.0f} s)")
        _consonant_ab(prof, cs, a.name)
        return
    prof, samples = VP.build(a.bank, a.name, folder=a.folder, per_vowel=a.max,
                             consonants=a.consonants, refine=not a.no_refine,
                             table=table)
    if table:
        prof.source["phoneme_table"] = {"map": table}
    path = prof.save()
    print(f"saved profile {path} ({time.time() - t:.0f} s)")
    from . import enunu
    enunu.sync_banks()                   # an OpenUtau bank for the new profile
    if a.consonants:
        _consonant_ab(prof, None, a.name, VP.banks(a.bank)[0], a.folder)
    # report: recorded harmonics vs fitted tube vs synthesized vowel
    vs = list(samples)
    fig, ax = plt.subplots(1, len(vs), figsize=(4 * len(vs), 4), squeeze=False)
    ab = []
    for i, v in enumerate(vs):
        F, L, G = VP.pooled_harmonics(samples[v])
        f0 = prof.synthesized[v]["f0"]
        x, fs = VP.synth_harmonics(vowels.shape(prof.vowels[v]), prof.tract_scale, f0, prof.source)
        fs_, ls_ = VP.harmonics(x, fs)
        ff = np.linspace(80, 5000, 400)
        Hm = VP.tract_response(vowels.shape(prof.vowels[v]), ff, prof.tract_scale)
        ax[0, i].plot(F, L, ".", ms=3, color="#888", label="recorded harmonics")
        ax[0, i].plot(fs_, ls_, "o-", ms=3, color="#d63", lw=1, label="synthesized")
        ax[0, i].plot(ff, Hm - Hm.max() - 5, color="#26a", lw=1, label="fitted tube")
        ax[0, i].set(title=f"{v}  ({prof.synthesized[v]['rms_db']:.1f} dB rms)", xlabel="Hz",
                     ylim=(-70, 5), xlim=(0, 5000))
        ax[0, i].legend(fontsize=6)
        rec, rfs, _ = samples[v][0]
        n = int(0.6 * rfs)
        rec = np.tile(rec, int(np.ceil(n / len(rec))))[:n] if len(rec) < n else rec[:n]
        if rfs != fs:
            from scipy.signal import resample_poly
            rec = resample_poly(rec, fs, rfs)
        ab += [rec / (np.abs(rec).max() or 1) * 0.8, np.zeros(int(0.15 * fs)),
               x[:int(0.6 * fs)] / (np.abs(x).max() or 1) * 0.8, np.zeros(int(0.4 * fs))]
    fig.tight_layout()
    os.makedirs("out", exist_ok=True)
    fig.savefig(f"out/voiceprint_{a.name}.png", dpi=80)
    sf.write(f"out/voiceprint_{a.name}_ab.wav", np.concatenate(ab), 44100)
    print(f"wrote out/voiceprint_{a.name}.png and out/voiceprint_{a.name}_ab.wav "
          "(each vowel: recorded, then synthesized)")
    if dataset and a.autopitch:
        _train_autopitch(dataset, a.name)


def _train_autopitch(folder, name):
    """Train the AI autopitch model on a DiffSinger dataset folder and export
    pitch.onnx to the matching OpenUtau bank (NLSF <name>) when there is one,
    otherwise next to the dataset."""
    from . import deps
    missing = deps.missing("torch", "tensorboard")
    if missing:
        pkgs = [deps.PIP_NAMES.get(m, m) for m in missing]
        raise SystemExit("autopitch training needs " + ", ".join(missing) +
                         " — install with: pip install " + " ".join(pkgs) +
                         " (then run again)")
    from . import pitchdata, pitchmodel, voiceprint as VP
    pairs = VP.dataset_pairs(folder)
    ds_dir = os.path.join(pitchdata.OUT, "custom", name)
    print(f"autopitch: building training data ({len(pairs)} songs) ...")
    pitchdata.build(pairs=pairs, out_dir=ds_dir)
    pitchmodel.configure(ds=ds_dir, singer=name)
    print("autopitch: training ...")
    net, meta = pitchmodel.train()
    pitchmodel.evaluate(net)
    from . import enunu
    dest = enunu.bank_dir(name)
    if not os.path.isdir(dest):
        dest = folder
    pitchmodel.export(net, meta, dest)
    print(f"autopitch: exported pitch.onnx + pitch_tokens.json to {dest}")


def _consonant_ab(prof, cs, name, bank=None, folder=None):
    """out/voiceprint_<name>_consonants.wav: each fitted consonant, recorded
    then synthesized."""
    import soundfile as sf
    from . import consprint
    if cs is None and bank:
        cs = consprint.collect(bank, folder,
                               table=(prof.source.get("phoneme_table") or {}).get("map"))
    if not cs or not prof.consonants:
        return
    from scipy.signal import resample_poly
    ab = []
    for sym, entry in prof.consonants.items():
        smp = cs.get(sym)
        if not smp:
            continue
        x, rfs, on, v, _ = smp[0]
        seg = x[max(int((on - 0.2) * rfs), 0):int((on + 0.25) * rfs)]
        if rfs != 44100:
            seg = resample_poly(seg, 44100, rfs)
        y, fs, yon = consprint.render_cv(prof, sym, v, entry)
        syn = y[int((yon - 0.2) * fs):int((yon + 0.25) * fs)]
        for z in (seg, syn):
            ab += [0.8 * z / (np.abs(z).max() or 1), np.zeros(int(0.25 * 44100))]
        ab.append(np.zeros(int(0.3 * 44100)))
    os.makedirs("out", exist_ok=True)
    sf.write(f"out/voiceprint_{name}_consonants.wav", np.concatenate(ab), 44100)
    print(f"wrote out/voiceprint_{name}_consonants.wav (each consonant: recorded, then synthesized)")


def cmd_ui(a):
    from .ui.app import run
    sys.exit(run(a.score, audio=not a.no_audio))


def cmd_editor(a):
    from .ui.app import run
    sys.exit(run(None, audio=not a.no_audio, editor=a.song or True))


def cmd_shot(a):
    from .ui.app import screenshot
    live = {}
    if a.vowel:
        live["vowel"] = a.vowel
    if a.f0:
        live["f0"] = a.f0
    if a.hold:
        live["hold"] = a.hold
    if a.velum is not None:
        live["velum"] = a.velum
    w, h = (int(x) for x in a.size.split("x"))
    e = screenshot(a.out, score=a.score, at=a.at, live=live, size=(w, h)).e
    print(f"wrote {a.out}; measured F0 {e.voice.f0:.1f} Hz at t={e.time:.2f} s"
          + (f"\nAUDIO ERROR:\n{e.error}" if e.error else ""))


def cmd_bench(a):
    from .live import LiveController
    from .stream import Voice
    from .ui.engine import FRAMES, BLOCK
    from .constants import FS_OUT
    for scale in (1.0, 0.85):
        v = Voice(tract_scale=scale, pitch_lock=True)
        lc = LiveController()
        lc.set(voice_on=True, f0=200)
        v.process(lc.block(FRAMES), FRAMES)          # compile/warm up
        n = 200
        t = time.time()
        for _ in range(n):
            v.process(lc.block(FRAMES), FRAMES)
        el = time.time() - t
        sec = n * BLOCK / FS_OUT
        print(f"tract_scale {scale}: {sec / el:5.1f}x real time "
              f"({el / n * 1000:.2f} ms per {BLOCK}-sample block, budget "
              f"{BLOCK / FS_OUT * 1000:.1f} ms)")


def cmd_phones(a):
    from .phonemes import PHONES, AFFRICATES
    by = {}
    for s, p in PHONES.items():
        by.setdefault(p.kind, []).append(s + ("" if p.voiced or p.kind in ("silence",) else "°"))
    for k, v in by.items():
        print(f"{k:10s} {' '.join(v)}")
    print(f"{'affricate':10s} {' '.join(AFFRICATES)}")
    print("° = voiceless")


def cmd_openutau(a):
    from . import enunu
    if a.action == "serve":
        enunu.serve(ports=tuple(a.port) if a.port else enunu.DEFAULT_PORTS)
    elif a.action == "install":
        from .voiceprint import available
        if not a.profile and not a.name and not a.dest:
            made = enunu.sync_banks(refresh=True)
            print(f"{len(made)} new bank(s); all banks up to date: "
                  + ", ".join(os.path.basename(enunu.bank_dir(p)) for p in [None] + available()))
            print("start the server with `nlsf openutau serve`, then pick the singer in OpenUtau")
            return
        if a.profile and a.profile not in available():
            raise SystemExit(f"unknown profile {a.profile!r}; have: {', '.join(available())}")
        dest = enunu.install(a.profile, a.name, a.dest, a.language, a.force)
        print(f"installed {dest}")
        print("start the server with `nlsf openutau serve`, then pick the singer in OpenUtau")


def cmd_devices(a):
    import sounddevice as sd
    print(sd.query_devices())


def cmd_autopitch(a):
    from .autopitch import stamp
    stamp(a.profile, a.singing)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="nlsf", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("say", help="speak a phone string")
    p.add_argument("phones")
    p.add_argument("--f0", type=float, default=120.0)
    p.add_argument("--scale", type=float, default=1.0, help="tract length (0.85 = female)")
    p.add_argument("--lung", type=float, default=0.8, help="lung pressure, kPa")
    p.add_argument("--no-lock", action="store_true", help="disable pitch lock")
    p.add_argument("-o", "--out")
    p.add_argument("--play", action="store_true")
    p.set_defaults(fn=cmd_say)
    p = sub.add_parser("sing", help="render a score file")
    p.add_argument("score")
    p.add_argument("-o", "--out")
    p.add_argument("--play", action="store_true")
    p.set_defaults(fn=cmd_sing)
    p = sub.add_parser("ust", help="import part of a UTAU .ust and sing it")
    p.add_argument("file")
    p.add_argument("--list", action="store_true", help="list the song's phrases and stop")
    p.add_argument("--phrases", help="phrase range from --list, e.g. 12 or 12:15")
    p.add_argument("--notes", help="note index range A:B (UST note numbers)")
    p.add_argument("--start", type=float, help="start time in seconds")
    p.add_argument("--length", type=float, help="length in seconds (with --start)")
    p.add_argument("--max", type=int, default=40, help="default: first N sung notes")
    p.add_argument("--scale", type=float, help="tract length (default: from pitch range)")
    p.add_argument("--transpose", type=int, default=0, help="semitones")
    p.add_argument("--lung", type=float, help="lung pressure, kPa")
    p.add_argument("--profile", help="voice profile from `voiceprint` (e.g. kimodo_minty)")
    p.add_argument("--score", help="where to save the converted score")
    p.add_argument("--print", action="store_true", help="print the converted score")
    p.add_argument("-o", "--out")
    p.add_argument("--play", action="store_true")
    p.set_defaults(fn=cmd_ust)
    p = sub.add_parser("voiceprint", help="fit the model to a voicebank's vowels "
                        "(or a DiffSinger dataset folder: wav + .lab)")
    p.add_argument("bank", nargs="?", help="UTAU voicebank folder (with oto.ini), or a "
                        "DiffSinger dataset folder (wav files with .lab beside them)")
    p.add_argument("--also", action="append", default=[], metavar="BANK",
                   help="voiceprint: another bank of the same singer (repeatable); vowels, "
                        "pitch layers, breath and recording chain are fitted on all of them, "
                        "consonants on the first")
    p.add_argument("--name", help="profile name")
    p.add_argument("--folder", help="only use oto.ini files whose path contains this")
    p.add_argument("--max", type=int, default=30, help="samples per vowel")
    p.add_argument("--consonants", action="store_true",
                   help="also fit fricatives, stops and h to the bank's CV samples")
    p.add_argument("--consonants-only", action="store_true",
                   help="refit only the consonants of the existing profile --name")
    p.add_argument("--refine-only", action="store_true",
                   help="rerun only the analysis-by-synthesis vowel refinement of the "
                        "existing profile --name against the bank")
    p.add_argument("--stability-only", action="store_true",
                   help="recompute where the existing profile --name cracks in each register "
                        "(no voicebank needed)")
    p.add_argument("--layers-only", action="store_true",
                   help="fit the existing profile --name per pitch layer of a multi-pitch bank "
                        "(vowel shapes and source per pitch; also writes training examples)")
    p.add_argument("--chain", action="store_true",
                   help="also fit a recording-chain EQ (off by default: it absorbs the "
                        "model's own errors and colours the voice)")
    p.add_argument("--chart", action="store_true",
                   help="refit the existing profile --name's vowels as positions on the vowel "
                        "chart (blends of the canonical shapes), then its source, layers and tone")
    p.add_argument("--tone-only", action="store_true",
                   help="fit the existing profile --name's overall tone (brightness, breath "
                        "noise level and colour, closure) to the bank's band balance")
    p.add_argument("--glottal-only", action="store_true",
                   help="refit the glottal source of the existing profile --name to the bank's "
                        "inverse-filtered flow (NAQ, H1*-H2*), then its vowels and breath noise")
    p.add_argument("--noise-only", action="store_true",
                   help="refit only the breath noise (level and colour) of the existing "
                        "profile --name against the bank")
    p.add_argument("--no-refine", action="store_true",
                   help="skip the analysis-by-synthesis vowel refinement")
    p.add_argument("--source-only", action="store_true",
                   help="refit only the glottal settings and register of the "
                        "existing profile --name (no voicebank needed)")
    p.add_argument("--table", metavar="JSON",
                   help="the bank's own phoneme symbols, as a JSON object of "
                        '{symbol: "x-sampa"} (or {"map": {...}}): lets any '
                        "phoneme system be imported and sung, with canonical "
                        "X-SAMPA always working as well. Saved into the "
                        "profile, so OpenUtau uses it at render time too")
    p.add_argument("--detect", action="store_true",
                   help="just report what the bank's oto aliases resolve to "
                        "(vowels, CVs, unresolved tokens a --table could map); "
                        "no analysis runs")
    p.add_argument("--autopitch", action="store_true",
                   help="DiffSinger datasets only: also train the AI autopitch "
                        "model on the dataset and export it (pitch.onnx) to the "
                        "matching OpenUtau bank, or next to the dataset")
    p.set_defaults(fn=cmd_voiceprint)
    p = sub.add_parser("ui", help="real-time interface")
    p.add_argument("score", nargs="?")
    p.add_argument("--no-audio", action="store_true")
    p.set_defaults(fn=cmd_ui)
    p = sub.add_parser("editor", help="song editor (opens with the real-time interface)")
    p.add_argument("song", nargs="?", help=".ustx or .tnp.json")
    p.add_argument("--no-audio", action="store_true")
    p.set_defaults(fn=cmd_editor)
    p = sub.add_parser("shot", help="render the UI offscreen to a PNG")
    p.add_argument("-o", "--out", default="out/ui.png")
    p.add_argument("--score")
    p.add_argument("--at", type=float, default=1.0, help="seconds to simulate first")
    p.add_argument("--vowel")
    p.add_argument("--f0", type=float)
    p.add_argument("--hold", help="hold a consonant (live mode)")
    p.add_argument("--velum", type=float)
    p.add_argument("--size", default="1600x980")
    p.set_defaults(fn=cmd_shot)
    p = sub.add_parser("bench", help="real-time speed")
    p.set_defaults(fn=cmd_bench)
    p = sub.add_parser("phones", help="list phone symbols")
    p.set_defaults(fn=cmd_phones)
    p = sub.add_parser("openutau", help="sing from OpenUtau (as an ENUNU voicebank)")
    p.add_argument("action", choices=["serve", "install"])
    p.add_argument("--port", action="append", help="serve: port(s), default 15556 and 15555")
    p.add_argument("--profile", help="install: one voice profile (default: a bank for "
                   "every profile and the generic voice)")
    p.add_argument("--name", help="install: singer name (default 'NLSF <profile>')")
    p.add_argument("--language", choices=["ja", "en"], default="ja",
                   help="install: default phonemizer (ENUNU or ENUNU EN)")
    p.add_argument("--dest", help="install: folder (default: OpenUtau's Singers folder)")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_openutau)
    p = sub.add_parser("devices", help="list audio devices")
    p.set_defaults(fn=cmd_devices)
    p = sub.add_parser("autopitch", help="measure a singer's pitch style and stamp it into their profile")
    p.add_argument("profile", help="voice profile name")
    p.add_argument("--singing", required=True, help="singing index name (nlsf/data/singing/<name>.json)")
    p.set_defaults(fn=cmd_autopitch)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
