using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenUtau.Core.Render;
using OpenUtau.Core.Ustx;
using Serilog;
using Engine = global::Nlsf;

namespace OpenUtau.Core.Treble {
    /// <summary>
    /// Lightweight AI autopitch: a per-singer ONNX model (trained by
    /// nlsf/pitchmodel.py on the singer's labelled singing) that predicts, per
    /// 10 ms frame, the singer's pitch deviation from the note tone plus a
    /// voiced flag. Loaded from the singer directory (pitch.onnx +
    /// pitch_tokens.json); banks without one fall back to the math glides.
    /// </summary>
    public class TreblePitchModel : IDisposable {
        readonly InferenceSession session;
        readonly Dictionary<string, int> tokens;
        readonly double toneMean;

        public static TreblePitchModel? Load(string singerDir) {
            string onnx = Path.Combine(singerDir, "pitch.onnx");
            string meta = Path.Combine(singerDir, "pitch_tokens.json");
            if (!File.Exists(onnx) || !File.Exists(meta)) {
                return null;
            }
            try {
                return new TreblePitchModel(onnx, meta);
            } catch (Exception e) {
                Log.Error(e, "Treble pitch model load failed");
                return null;
            }
        }

        static readonly Dictionary<string, TreblePitchModel?> cache = new();
        public static TreblePitchModel? For(USinger singer) {
            lock (cache) {
                if (!cache.TryGetValue(singer.Location, out var m)) {
                    m = Load(singer.Location);
                    cache[singer.Location] = m;
                }
                return m;
            }
        }

        TreblePitchModel(string onnxPath, string metaPath) {
            using var doc = JsonDocument.Parse(File.ReadAllText(metaPath));
            tokens = new Dictionary<string, int>();
            foreach (var kv in doc.RootElement.GetProperty("tokens").EnumerateObject()) {
                tokens[kv.Name] = kv.Value.GetInt32();
            }
            toneMean = doc.RootElement.GetProperty("tone_mean").GetDouble();
            session = new InferenceSession(onnxPath);
        }

        /// <summary>Pitch deviation (semitones) + voiced flag on a 10 ms grid
        /// starting at the phrase's leading edge.</summary>
        public (float[] dev, bool[] voiced, double startMs) Run(RenderPhrase phrase, Engine.VoiceContext vc) {
            var ta = phrase.timeAxis;
            double startMs = ta.TickPosToMsPos(phrase.position - phrase.leading);
            double endMs = ta.TickPosToMsPos(phrase.position + phrase.duration);
            int frames = Math.Max(2, (int)((endMs - startMs) / 10) + 2);
            var notes = phrase.notes.Where(n => !Engine.Phrase.PhonemeRests.Contains(n.lyric.Trim()))
                .OrderBy(n => n.position).ToArray();
            var phones = phrase.phones.OrderBy(p => p.positionMs).ToArray();

            var toks = new long[1, frames];
            var cont = new float[1, frames, 9];
            for (int i = 0; i < frames; i++) {
                double t = startMs + i * 10.0;
                // phoneme covering t, else the nearest
                RenderPhone? ph = null;
                double bd = double.MaxValue;
                foreach (var p in phones) {
                    if (p.positionMs <= t && t < p.endMs) { ph = p; break; }
                    double d = Math.Min(Math.Abs(t - p.positionMs), Math.Abs(t - p.endMs));
                    if (d < bd) { bd = d; ph = p; }
                }
                RenderNote? nt = null;
                bd = double.MaxValue;
                int nk = 0;
                for (int k = 0; k < notes.Length; k++) {
                    var n = notes[k];
                    if (n.positionMs <= t && t < n.endMs) { nt = n; nk = k; break; }
                    double d = Math.Min(Math.Abs(t - n.positionMs), Math.Abs(t - n.endMs));
                    if (d < bd) { bd = d; nt = n; nk = k; }
                }
                string sym = ph?.phoneme ?? "<sil>";
                if (!tokens.ContainsKey(sym)) {
                    // the training vocabulary came from alignment labels, which
                    // carry no X-SAMPA diacritics: fall back to the base symbol
                    // (a_" -> a, r_j stays r_j because it IS in the vocab)
                    string? b = Engine.Phones.Split(sym).b;
                    if (b != null && tokens.ContainsKey(b)) sym = b;
                }
                toks[0, i] = tokens.TryGetValue(sym, out int id) ? id : tokens["<unk>"];
                double tone = nt?.adjustedTone ?? 60;
                double prog = ph != null ? Math.Clamp((t - ph.positionMs) / Math.Max(1e-6, ph.endMs - ph.positionMs), 0, 1) : 0;
                double dur = ph != null ? ph.endMs - ph.positionMs : 0;
                double since = nt != null ? Math.Min(t - nt.positionMs, 2.0) : 0;
                double till = nt != null ? Math.Min(nt.endMs - t, 2.0) : 0;
                double nprog = nt != null ? (t - nt.positionMs) / Math.Max(1e-6, nt.endMs - nt.positionMs) : 0;
                double prev = nk > 0 ? (notes[nk - 1].adjustedTone - tone) / 12.0 : 0;
                double next = nk + 1 < notes.Length ? (notes[nk + 1].adjustedTone - tone) / 12.0 : 0;
                cont[0, i, 0] = (float)prog;
                cont[0, i, 1] = (float)Math.Log(1 + Math.Max(0, dur));
                cont[0, i, 2] = (float)since;
                cont[0, i, 3] = (float)till;
                cont[0, i, 4] = (float)Math.Clamp(nprog, 0, 1);
                cont[0, i, 5] = (float)((tone - toneMean) / 12.0);
                cont[0, i, 6] = (float)Math.Clamp(prev, -1, 1);
                cont[0, i, 7] = (float)Math.Clamp(next, -1, 1);
                cont[0, i, 8] = ph != null && Engine.Phrase.IsVowelSym(vc, sym) ? 1f : 0f;
            }

            var toksT = new DenseTensor<long>(new[] { 1, frames });
            var contT = new DenseTensor<float>(new[] { 1, frames, 9 });
            for (int i = 0; i < frames; i++) {
                toksT[0, i] = toks[0, i];
                for (int c = 0; c < 9; c++) {
                    contT[0, i, c] = cont[0, i, c];
                }
            }
            var inputs = new List<NamedOnnxValue> {
                NamedOnnxValue.CreateFromTensor("tokens", toksT),
                NamedOnnxValue.CreateFromTensor("cont", contT),
            };
            using var results = session.Run(inputs);
            var dev = results.First(r => r.Name == "dev").AsTensor<float>();
            var vo = results.First(r => r.Name == "voiced").AsTensor<float>();
            var lv = results.FirstOrDefault(r => r.Name == "logvar")?.AsTensor<float>();
            var devOut = new float[frames];
            var voOut = new bool[frames];
            for (int i = 0; i < frames; i++) {
                double d = dev[0, i];
                if (lv != null) {
                    d += SampleSigma(lv, i) * SampleNoise(frames, SeedFor(phrase))[i];
                }
                devOut[i] = Math.Clamp((float)d, -6f, 6f);
                voOut[i] = vo[0, i] > 0.5f;
            }
            // light 3-tap smoothing: kills isolated single-frame spikes without
            // touching vibrato-scale oscillation (periods are 20+ frames)
            for (int i = 0; i < frames; i++) {
                devOut[i] = (float)(0.25 * devOut[Math.Max(0, i - 1)] + 0.5 * devOut[i]
                    + 0.25 * devOut[Math.Min(frames - 1, i + 1)]);
            }
            return (devOut, voOut, startMs);
        }

        static int SeedFor(RenderPhrase phrase) =>
            unchecked((int)(phrase.position * 2654435761L ^ phrase.duration * 40503L));

        /// <summary>Per-frame standard deviation from the heteroscedastic head.</summary>
        static double SampleSigma(Tensor<float> logvar, int i) =>
            Math.Exp(Math.Clamp(logvar[0, i], -8f, 2f) / 2f);

        /// <summary>Gaussian noise temporally smoothed to a ~0.12 s correlation
        /// time (vibrato scale), normalised to unit std — mirrors
        /// sample_dev() in nlsf/pitchmodel.py. Deterministic per phrase so
        /// retakes of the same notes sound identical.</summary>
        static double[] SampleNoise(int frames, int seed) {
            const double corrS = 0.12, hopS = 0.01;
            int k = Math.Max(1, (int)(3 * corrS / hopS));
            var w = new double[2 * k + 1];
            double wsum = 0;
            for (int j = -k; j <= k; j++) {
                w[j + k] = Math.Exp(-0.5 * Math.Pow(j * hopS / (corrS / 2), 2));
                wsum += w[j + k];
            }
            for (int j = 0; j < w.Length; j++) w[j] /= wsum;
            var rng = new Random(seed);
            var raw = new double[frames + 2 * k];
            for (int i = 0; i < raw.Length; i++) {
                double u1 = 1 - rng.NextDouble(), u2 = rng.NextDouble();
                raw[i] = Math.Sqrt(-2 * Math.Log(u1)) * Math.Cos(2 * Math.PI * u2);
            }
            var eps = new double[frames];
            double mean = 0;
            for (int i = 0; i < frames; i++) {
                double e = 0;
                for (int j = 0; j < w.Length; j++) e += raw[i + j] * w[j];
                eps[i] = e;
                mean += e;
            }
            mean /= frames;
            double std = 0;
            for (int i = 0; i < frames; i++) { eps[i] -= mean; std += eps[i] * eps[i]; }
            std = Math.Sqrt(std / frames);
            if (std > 1e-9) {
                for (int i = 0; i < frames; i++) eps[i] /= std;
            }
            return eps;
        }

        public void Dispose() => session.Dispose();
    }
}
