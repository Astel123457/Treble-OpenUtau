"""Consonant intelligibility with a pretrained multilingual phoneme
recognizer (facebook/wav2vec2-xlsr-53-espeak-cv-ft), used as an outside
listener. Optional: needs torch, transformers and the model in the local
Hugging Face cache (nothing is downloaded or sent anywhere; HF_HUB_OFFLINE).

The recognizer is not ground truth. On real recordings (Kimodo Minty) it hears the
consonants right about 88% of the time; it has its own confusions.
Loads ~1.3 GB: use from one process at a time, never inside a worker pool.
"""
import os

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")

MODEL = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
REVISION = "2c733782da5604684829819a5eb744c193fe9398"

# consonant (X-SAMPA as nlsf phones) -> acceptable recognizer tokens
EXPECT = {
    "k": {"k", "kʰ", "c", "ɡ"}, "g": {"ɡ", "g", "ɣ", "k"}, "t": {"t", "tʰ", "d"},
    "d": {"d", "t", "ɾ"}, "p": {"p", "pʰ", "b"}, "b": {"b", "p", "β"},
    "s": {"s", "z"}, "s\\": {"ɕ", "ʃ", "ʂ", "s"}, "h": {"h", "ɦ", "x"},
    "C": {"ç", "h", "x", "ʃ", "ɕ"}, "p\\": {"ɸ", "f", "h"}, "z": {"z", "s", "dz"},
    "m": {"m"}, "n": {"n", "ŋ"}, "4": {"ɾ", "r", "l", "d", "ɹ"}, "j": {"j", "i"},
    "ts": {"ts", "t", "s"}, "ts\\": {"tɕ", "tʃ", "ʧ", "ʨ"}, "f": {"f", "ɸ"},
    "v": {"v", "β", "w"}, "S": {"ʃ", "ɕ"}, "T": {"θ", "f", "s"}, "l": {"l", "ɾ", "ɫ"},
}
CONS = ["k", "g", "t", "d", "p", "b", "s", "s\\", "h", "C", "p\\", "z", "m", "n", "4", "ts", "ts\\", "j"]

_model = None


def recognizer():
    global _model
    if _model is None:
        import json
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
        torch.set_num_threads(4)
        ext = Wav2Vec2FeatureExtractor.from_pretrained(MODEL, revision=REVISION)
        mdl = Wav2Vec2ForCTC.from_pretrained(MODEL, revision=REVISION).eval()
        vocab = json.load(open(hf_hub_download(MODEL, "vocab.json", revision=REVISION), encoding="utf-8"))
        _model = (ext, mdl, {v: k for k, v in vocab.items()})
    return _model


def recognize(x, fs):
    import torch
    from scipy.signal import resample_poly
    ext, mdl, tok = recognizer()
    g = np.gcd(int(fs), 16000)
    a = resample_poly(np.asarray(x, float), 16000 // g, int(fs) // g).astype(np.float32)
    a = a / (np.abs(a).max() + 1e-9) * 0.5
    inp = ext(a, sampling_rate=16000, return_tensors="pt")
    with torch.inference_mode():
        best = mdl(**inp).logits[0].argmax(-1).numpy()
    out, prev = [], None
    for b in best:
        if b != prev and b != mdl.config.pad_token_id:
            t = tok[int(b)]
            if not t.startswith("<") and t != "|":
                out.append(t)
        prev = b
    return out


def heard(phones):
    """Phones between the first and last vowel-ish token."""
    vow = set("aɑæɐeɛəiɪoɔuʊɯɨyøœʌ")
    idx = [i for i, p in enumerate(phones) if p and p[0] in vow]
    if len(idx) < 2:
        return phones
    return phones[idx[0] + 1:idx[-1]]


CONTEXTS = [('a_"', 277.0), ("i", 277.0), ("o_o", 277.0),
            ('a_"', 440.0), ("i", 440.0), ("o_o", 440.0)]


def sing(prof, c, vowel, pitch, extra=""):
    from nlsf.score import compile_score, parse_score
    from nlsf.stream import Voice
    comp = compile_score(parse_score(f"bpm 100\nvoice {extra}\nvibrato depth=0\n"
                                     f"{pitch} 1 {vowel}\n{pitch} 1 {c} {vowel}\n"),
                         default_profile=prof)
    nf = len(comp.ctrl["f0"])
    return Voice(**comp.voice).process(comp.ctrl, nf)["audio"]


def score(rows):
    return sum(ok for ok, _ in rows) / max(len(rows), 1)


def available():
    try:
        import transformers  # noqa: F401
        from huggingface_hub import try_to_load_from_cache
        return bool(try_to_load_from_cache(MODEL, "config.json", revision=REVISION))
    except Exception:
        return False


def intelligibility(prof, c, contexts=None):
    """Share of contexts in which consonant c, sung as "V cV", is heard as c."""
    rows = []
    for vowel, pitch in contexts or CONTEXTS:
        ph = heard(recognize(sing(prof, c, vowel, pitch), 44100))
        rows.append(bool(set(ph) & EXPECT.get(c, {c})))
    return float(np.mean(rows))
