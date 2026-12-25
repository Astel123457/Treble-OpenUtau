using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using OpenUtau.Core.Render;
using OpenUtau.Core.Ustx;
using Serilog;
using Engine = global::Nlsf;

namespace OpenUtau.Core.Treble {
    /// <summary>
    /// Treble, a physical singing synthesizer (Titze 2008 self-oscillating vocal folds and a
    /// wave-digital vocal tract), rendered natively: phonemes, the editor pitch and the bank's voice
    /// profile go through the C# control layer and simulator (Nlsf.Engine). No server.
    /// </summary>
    public class TrebleRenderer : IRenderer {
        public const int headTicks = 240;
        public const int tailTicks = 240;
        /// <summary>Rests shorter than this stay inside one phrase, as with the ENUNU bridge.</summary>
        const int mergeGapTicks = 240;

        /// <summary>Treble's own curve: the register, chest (0) to falsetto (100).</summary>
        public const string REG = "reg";
        /// <summary>Treble's own curves beyond OpenUtau's: abbreviation, name, default.</summary>
        static readonly (string abbr, string name, float def)[] own = {
            (REG, "falsetto", 0), ("fry", "vocal fry", 0), ("growl", "growl", 0), ("screm", "fry scream", 0),
        };

        static readonly HashSet<string> supportedExp = new HashSet<string>() {
            Format.Ustx.DYN,
            Format.Ustx.PITD,
            Format.Ustx.GENC,
            Format.Ustx.TENC,
            Format.Ustx.BREC,
            Format.Ustx.VOIC,
            REG,
            "fry",
            "growl",
            "screm",
        };

        // The simulator is CPU-heavy and its buffers are large: at most two phrases at a time.
        static readonly SemaphoreSlim slots = new SemaphoreSlim(2, 2);
        static readonly ConcurrentDictionary<string, (long stamp, Engine.BankConfig cfg)> banks = new();

        public USingerType SingerType => USingerType.Treble;
        public bool SupportsRenderPitch => true;
        public bool SupportsPhonemeEnvelope => false;
        public bool SupportsExpression(Doc.ExpressionDescriptorDoc descriptor) => supportedExp.Contains(descriptor.Abbr);
        public override string ToString() => Renderers.TREBLE;

        /// <summary>
        /// Phrases are split as the ENUNU bridge splits them (the voice was tuned that way): rests
        /// under half a beat stay inside a phrase and are sung as rests.
        /// </summary>
        public bool ShouldMergePhrases(USinger singer, WorkGraph.PhonemeDoc prev, WorkGraph.PhonemeDoc next) {
            return prev != null && next != null && next.Position - prev.End < mergeGapTicks;
        }

        public RenderResult Layout(RenderPhrase phrase) {
            var (headMs, tailMs) = HeadTail(phrase);
            return new RenderResult() {
                leadingMs = headMs,
                positionMs = phrase.positionMs,
                estimatedLengthMs = headMs + phrase.durationMs + tailMs,
            };
        }

        static (double headMs, double tailMs) HeadTail(RenderPhrase phrase) =>
            (phrase.positionMs - phrase.timeAxis.TickPosToMsPos(phrase.position - headTicks),
             phrase.timeAxis.TickPosToMsPos(phrase.end + tailTicks) - phrase.endMs);

        /// <summary>The bank's settings, profile and level; reloaded when one of its files changes.</summary>
        static Engine.BankConfig Bank(USinger singer) {
            var dir = singer.Location;
            long stamp = 0;
            foreach (var f in new[] { Engine.BankConfig.SettingsFile, "enuconfig.yaml", Engine.BankConfig.ProfileFile, Engine.BankConfig.LevelFile }) {
                var p = Path.Combine(dir, f);
                if (File.Exists(p)) {
                    stamp = stamp * 31 + File.GetLastWriteTimeUtc(p).Ticks;
                }
            }
            if (banks.TryGetValue(dir, out var hit) && hit.stamp == stamp) {
                return hit.cfg;
            }
            var cfg = Engine.BankConfig.Load(dir);
            foreach (var w in cfg.Warnings) {
                Log.Warning("Treble {Singer}: {Warning}", singer.Name, w);
            }
            banks[dir] = (stamp, cfg);
            return cfg;
        }

        public RenderResult Render(RenderPhrase phrase, Progress progress, int trackNo, CancellationTokenSource cancellation, bool isPreRender, RenderPhraseEvents? renderEvents = null) {
            var result = Layout(phrase);
            if (cancellation.IsCancellationRequested) {
                return result;
            }
            string progressInfo = $"Track {trackNo + 1}: {this} \"{string.Join(" ", phrase.phones.Select(p => p.phoneme))}\"";
            progress.Complete(0, progressInfo);
            var cfg = Bank(phrase.singer);
            ulong cfgHash = 0;
            foreach (var f in new[] { Engine.BankConfig.SettingsFile, "enuconfig.yaml", Engine.BankConfig.ProfileFile, Engine.BankConfig.LevelFile }) {
                var p = Path.Combine(phrase.singer.Location, f);
                if (File.Exists(p)) {
                    cfgHash = cfgHash * 1000003 + (ulong)File.GetLastWriteTimeUtc(p).Ticks;
                }
            }
            var rawPath = Path.Join(PathManager.Inst.CachePath, $"treble-{phrase.hash ^ cfgHash:x16}.f32");
            phrase.AddCacheFile(rawPath);
            float[] samples;
            if (File.Exists(rawPath)) {
                samples = ReadRaw(rawPath);
            } else {
                slots.Wait(cancellation.Token);
                try {
                    if (cancellation.IsCancellationRequested) {
                        return result;
                    }
                    var (notes, t0Ms, duration) = Notes(phrase);
                    var f0 = EditorF0(phrase, t0Ms, duration, cfg.FramePeriod);
                    samples = Engine.Phrase.Render(cfg, notes, duration, f0, 0,
                        w => Log.Warning("Treble {Singer}: {Warning}", phrase.singer.Name, w), cancellation.Token,
                        tf => CurvesAt(phrase, t0Ms, tf));
                    MuteDynamics(phrase, t0Ms, samples);
                } finally {
                    slots.Release();
                }
                WriteRaw(rawPath, samples);
            }
            result.samples = samples;   // dynamics are breath pressure (CurvesAt), not a gain
            progress.Complete(phrase.phones.Length, progressInfo);
            return result;
        }

        static float[] ReadRaw(string path) {
            var bytes = File.ReadAllBytes(path);
            var samples = new float[bytes.Length / 4];
            Buffer.BlockCopy(bytes, 0, samples, 0, samples.Length * 4);
            return samples;
        }

        static void WriteRaw(string path, float[] samples) {
            var bytes = new byte[samples.Length * 4];
            Buffer.BlockCopy(samples, 0, bytes, 0, bytes.Length);
            var tmp = path + ".part";
            File.WriteAllBytes(tmp, bytes);
            File.Move(tmp, path, true);
        }

        /// <summary>
        /// The phrase as the ENUNU bridge saw it: one note per phoneme, with rests for the head,
        /// any gaps and the tail, timed in seconds from the head rest's start.
        /// </summary>
        static (List<Engine.PhraseNote> notes, double t0Ms, double duration) Notes(RenderPhrase phrase) {
            var ta = phrase.timeAxis;
            double t0 = ta.TickPosToMsPos(phrase.position - headTicks);
            double S(double ms) => (ms - t0) / 1000.0;
            var notes = new List<Engine.PhraseNote> {
                new Engine.PhraseNote("R", 0, S(phrase.phones[0].positionMs), phrase.phones[0].tone),
            };
            for (int i = 0; i < phrase.phones.Length; i++) {
                var ph = phrase.phones[i];
                if (i > 0 && ph.position > phrase.phones[i - 1].end) {
                    var prev = phrase.phones[i - 1];
                    notes.Add(new Engine.PhraseNote("R", S(prev.endMs), S(ph.positionMs), prev.tone));
                }
                notes.Add(new Engine.PhraseNote(ph.phoneme, S(ph.positionMs), S(ph.endMs), ph.tone, Xsampa: true));
            }
            double end = S(ta.TickPosToMsPos(phrase.end + tailTicks));
            var last = phrase.phones[^1];
            notes.Add(new Engine.PhraseNote("R", S(last.endMs), end, last.tone));
            return (notes, t0, end);
        }

        /// <summary>The editor pitch (Hz) per frame from the head rest's start, 0 in the head and
        /// tail rests, each frame sampled at its own time.</summary>
        static double[] EditorF0(RenderPhrase phrase, double t0Ms, double duration, double frameMs) {
            int frames = (int)Math.Ceiling(duration * 1000 / frameMs) + 1;
            var f0 = new double[frames];
            if (phrase.pitches == null) {
                return f0;
            }
            int origin = phrase.position - phrase.leading;
            for (int i = 0; i < frames; i++) {
                double ms = t0Ms + i * frameMs;
                if (ms < phrase.positionMs || ms >= phrase.endMs) {
                    continue;
                }
                int ticks = phrase.timeAxis.MsPosToTickPos(ms) - origin;
                int index = Math.Max(0, ticks / 5);
                if (index < phrase.pitches.Length) {
                    f0[i] = MusicMath.ToneToFreq(phrase.pitches[index] * 0.01);
                }
            }
            return f0;
        }

        /// <summary>A curve (5-tick grid from position - leading) at the engine's frames (s from t0),
        /// edges held into the head and tail rests.</summary>
        static double[] Sample(RenderPhrase phrase, float[] curve, double t0Ms, double[] tf, Func<float, double> convert) {
            int origin = phrase.position - phrase.leading;
            var o = new double[tf.Length];
            for (int i = 0; i < tf.Length; i++) {
                int ticks = phrase.timeAxis.MsPosToTickPos(t0Ms + tf[i] * 1000.0) - origin;
                int index = Math.Clamp(ticks / 5, 0, curve.Length - 1);
                o[i] = convert(curve[index]);
            }
            return o;
        }

        /// <summary>The phrase's expression curves at the engine's frames, in the units of
        /// Engine.Curves: dynamics in dB, the rest as drawn.</summary>
        static IReadOnlyDictionary<string, double[]> CurvesAt(RenderPhrase phrase, double t0Ms, double[] tf) {
            var o = new Dictionary<string, double[]>();
            if (phrase.dynamics is { Length: > 0 } dyn) {
                o["dyn"] = Sample(phrase, dyn, t0Ms, tf, x => x > 0 ? 20 * Math.Log10(x) : -240);
            }
            foreach (var (abbr, curve) in new[] { ("genc", phrase.gender), ("tenc", phrase.tension),
                    ("brec", phrase.breathiness), ("voic", phrase.voicing) }) {
                if (curve is { Length: > 0 }) {
                    o[abbr] = Sample(phrase, curve, t0Ms, tf, x => x);
                }
            }
            foreach (var (abbr, _, _) in own) {
                var curve = phrase.curves?.FirstOrDefault(c => c.Item1 == abbr)?.Item2;
                if (curve is { Length: > 0 }) {
                    o[abbr] = Sample(phrase, curve, t0Ms, tf, x => x);
                }
            }
            return o;
        }

        /// <summary>Dynamics below the breath-pressure range (-24 dB; the curve's bottom mutes)
        /// as a gain on the rendered audio.</summary>
        static void MuteDynamics(RenderPhrase phrase, double t0Ms, float[] samples) {
            if (phrase.dynamics is not { Length: > 0 } dyn || dyn.All(x => x >= 0.0631)) {
                return;
            }
            int origin = phrase.position - phrase.leading;
            for (int i = 0; i < samples.Length; i++) {
                int ticks = phrase.timeAxis.MsPosToTickPos(t0Ms + i * 1000.0 / 44100) - origin;
                float x = dyn[Math.Clamp(ticks / 5, 0, dyn.Length - 1)];
                if (x < 0.0631) {
                    samples[i] *= (float)(x / 0.0631);   // 0.0631 = -24 dB, where breath pressure stops
                }
            }
        }

        public RenderPitchResult LoadRenderedPitch(RenderPhrase phrase) => LoadRenderedPitch(phrase, null);

        /// <summary>
        /// Autopitch, offered through the editor's "Load rendered pitch" (opt-in, like DiffSinger's):
        /// the flat editor pitch decorated the way the singer sings — a portamento glide into each
        /// note timed to the vowel onset, with a small overshoot on landing. No synthesized
        /// vibrato (the built-in vibrato editor covers that).
        /// Style values come from the bank profile's autopitch block (measured from the singer's
        /// own recordings); banks without one use conservative defaults.
        /// </summary>
        public RenderPitchResult LoadRenderedPitch(RenderPhrase phrase, HashSet<int> selectedNotePositions) {
            var cfg = Bank(phrase.singer);
            var vc = new Engine.VoiceContext(cfg.Profile);
            // AI autopitch when the bank ships a pitch model, math glides otherwise
            var ai = TreblePitchModel.For(phrase.singer);
            if (ai != null) {
                return LoadRenderedPitchAI(phrase, ai, selectedNotePositions, vc);
            }
            var ap = cfg.Profile?.Autopitch ?? new Engine.Profile.AutopitchStyle();
            var ta = phrase.timeAxis;
            var notes = phrase.notes.Where(n => !Engine.Phrase.PhonemeRests.Contains(n.lyric.Trim())).ToArray();
            if (notes.Length == 0) {
                return null;
            }
            // Each note's vowel onset: its first vowel phoneme, else its first phoneme.
            var onsetMs = new Dictionary<RenderNote, double>();
            foreach (var n in notes) {
                var phones = phrase.phones.Where(p => p.noteIndex == n.noteIndex)
                    .OrderBy(p => p.position).ToArray();
                var vowel = phones.FirstOrDefault(p => Engine.Phrase.IsVowelSym(vc, p.phoneme)) ?? phones.FirstOrDefault();
                onsetMs[n] = vowel != null ? vowel.positionMs : n.positionMs;
            }
            // Glide windows for adjacent notes a semitone-ish apart: the raised-cosine glide
            // straddles the crossing point (vowel onset + Cross), so the pitch leaves the old
            // note through its tail and lands around the vowel's start.
            var glides = new List<(double from, double to, double fromCents, double intervalCents, double crossMs)>();
            double frameMs = ta.TickPosToMsPos(phrase.position + 5) - ta.TickPosToMsPos(phrase.position);
            for (int k = 0; k + 1 < notes.Length; k++) {
                var (a, b) = (notes[k], notes[k + 1]);
                if (b.position - a.end > 30) {
                    continue;                      // a rest between them: re-attack, no glide
                }
                double intervalCents = (b.adjustedTone - a.adjustedTone) * 100;
                if (Math.Abs(intervalCents) < 40) {
                    continue;
                }
                double d = Math.Clamp(ap.TransA + ap.TransB * Math.Abs(intervalCents), ap.TransMin, ap.TransMax);
                double crossMs = onsetMs[b] + ap.Cross * 1000;
                // long consonants outlast half the glide: stretch the glide so it still
                // spans the note boundary (it then starts earlier in the old note's tail)
                d = Math.Max(d, (2 * (b.positionMs - crossMs) + 20) / 1000.0);
                // cap the slope so wide intervals stay smooth at the render frame grid
                d = Math.Max(d, Math.Abs(intervalCents) * Math.PI * frameMs / 160000.0);
                glides.Add((Math.Max(crossMs - d * 500, a.positionMs), crossMs + d * 500,
                    a.adjustedTone * 100, intervalCents, crossMs));
            }
            // Overlapping windows would jump where one ends and the next takes over: clamp each
            // glide to end where the next one starts, compressing its cosine so it still lands
            // exactly on the shared note's tone (the next glide starts from that same tone).
            for (int k = 0; k < glides.Count; k++) {
                double limit = double.PositiveInfinity;
                for (int j = k + 1; j < glides.Count; j++) {
                    limit = Math.Min(limit, glides[j].from);
                }
                if (glides[k].to > limit) {
                    glides[k] = (glides[k].from, limit, glides[k].fromCents,
                        glides[k].intervalCents, glides[k].crossMs);
                    if (glides[k].to - glides[k].from < 1e-6) {
                        glides[k] = (1, 0, glides[k].fromCents, glides[k].intervalCents, glides[k].crossMs);
                    }
                }
            }
            // No synthesized vibrato: OpenUtau's built-in vibrato editor gives the user far
            // better control than a fixed sine here. The rendered pitch only supplies what
            // the editor can't — the singer's portamento transition style.
            int frames = (phrase.duration + phrase.leading) / 5 + 2;
            var ticks = new float[frames];
            var tones = new float[frames];
            var voiced = new bool[frames];
            bool[]? retake = selectedNotePositions is { Count: > 0 } ? new bool[frames] : null;
            var selNotes = retake != null
                ? phrase.notes.Where(n => selectedNotePositions.Contains(phrase.position + n.position))
                    .Select(n => (from: n.position, to: n.end)).ToArray()
                : new (int from, int to)[0];
            int noteIdx = -1;                          // index into notes[] of the frame's owner
            for (int i = 0; i < frames; i++) {
                // frames are uniform in TICKS (5 apart), not ms: go through the time axis so
                // glide placement stays correct under any tempo (5 ticks ≠ 5 ms in general)
                double t = ta.TickPosToMsPos(phrase.position - phrase.leading + 5 * i);
                ticks[i] = 5 * i - phrase.leading;
                while (noteIdx + 1 < notes.Length && t >= notes[noteIdx + 1].positionMs) {
                    noteIdx++;
                }
                var owner = noteIdx >= 0 && t < notes[noteIdx].endMs ? notes[noteIdx] : null;
                if (owner == null) {
                    tones[i] = noteIdx >= 0 ? notes[noteIdx].adjustedTone : notes[0].adjustedTone;
                    continue;                      // head/tail rests: unvoiced, pitch held
                }
                voiced[i] = true;
                double cents = owner.adjustedTone * 100;
                foreach (var g in glides) {
                    if (t < g.from || t >= g.to) {
                        continue;
                    }
                    double x = (t - g.from) / (g.to - g.from);
                    cents = g.fromCents + g.intervalCents * (0.5 - 0.5 * Math.Cos(Math.PI * x));
                    if (t > g.crossMs) {           // overshoot past the target, settling
                        cents += Math.Sign(g.intervalCents) * ap.Overshoot
                            * Math.Exp(-(t - g.crossMs) / (ap.OvershootTau * 1000));
                    }
                    break;
                }
                tones[i] = (float)(cents / 100);
                if (retake != null) {
                    retake[i] = selNotes.Any(s => ticks[i] >= s.from && ticks[i] < s.to);
                }
            }
            return new RenderPitchResult {
                ticks = ticks,
                tones = tones,
                voiced = voiced,
                retakeMask = retake,
            };
        }

        /// <summary>
        /// AI autopitch: the singer's own pitch style from the ONNX model, added
        /// to the score's note tones on the render frame grid. The model runs on
        /// a 10 ms grid; deviations are interpolated onto the 5-tick frames.
        /// </summary>
        RenderPitchResult LoadRenderedPitchAI(RenderPhrase phrase, TreblePitchModel model,
                HashSet<int>? selectedNotePositions, Engine.VoiceContext vc) {
            var (dev, vo, startMs) = model.Run(phrase, vc);
            var notes = phrase.notes.Where(n => !Engine.Phrase.PhonemeRests.Contains(n.lyric.Trim())).ToArray();
            if (notes.Length == 0) {
                return null!;
            }
            int frames = (phrase.duration + phrase.leading) / 5 + 2;
            var ticks = new float[frames];
            var tones = new float[frames];
            var voiced = new bool[frames];
            bool[]? retake = selectedNotePositions is { Count: > 0 } ? new bool[frames] : null;
            var selNotes = retake != null
                ? phrase.notes.Where(n => selectedNotePositions.Contains(phrase.position + n.position))
                    .Select(n => (from: n.position, to: n.end)).ToArray()
                : new (int from, int to)[0];
            var ta = phrase.timeAxis;
            // Base portamento ramps — the inference-side twin of pitchdata.base_curve:
            // adjacent notes less than 60 ms apart are glued with a raised-cosine glide
            // of half-width 45 ms centred on the boundary midpoint; wider gaps are
            // re-attacks and step. The model's deviation sits ON this gliding base,
            // so the curve never snaps between notes.
            var ramps = new List<(double lo, double fromC, double intC)>();
            for (int k = 0; k + 1 < notes.Length; k++) {
                if (notes[k + 1].positionMs - notes[k].endMs > 60) {
                    continue;
                }
                double b = 0.5 * (notes[k].endMs + notes[k + 1].positionMs);
                ramps.Add((b - 45, notes[k].adjustedTone * 100,
                    (notes[k + 1].adjustedTone - notes[k].adjustedTone) * 100));
            }
            int noteIdx = -1;
            for (int i = 0; i < frames; i++) {
                double t = ta.TickPosToMsPos(phrase.position - phrase.leading + 5 * i);
                ticks[i] = 5 * i - phrase.leading;
                while (noteIdx + 1 < notes.Length && t >= notes[noteIdx + 1].positionMs) {
                    noteIdx++;
                }
                var owner = noteIdx >= 0 && t < notes[noteIdx].endMs ? notes[noteIdx] : null;
                if (owner == null) {
                    tones[i] = noteIdx >= 0 ? notes[noteIdx].adjustedTone : notes[0].adjustedTone;
                    continue;                      // head/tail rests: unvoiced, pitch held
                }
                double g = (t - startMs) / 10.0;
                int i0 = Math.Clamp((int)g, 0, dev.Length - 1);
                int i1 = Math.Min(i0 + 1, dev.Length - 1);
                double frac = Math.Clamp(g - i0, 0, 1);
                double d = dev[i0] * (1 - frac) + dev[i1] * frac;
                voiced[i] = vo[Math.Clamp((int)Math.Round(g), 0, vo.Length - 1)];
                double baseC = owner.adjustedTone * 100;
                foreach (var r in ramps) {
                    if (t >= r.lo && t <= r.lo + 90) {
                        double s = 0.5 - 0.5 * Math.Cos(Math.PI * (t - r.lo) / 90.0);
                        baseC = r.fromC + r.intC * s;
                    }
                }
                tones[i] = (float)(baseC / 100.0 + d);
                if (retake != null) {
                    retake[i] = selNotes.Any(s => ticks[i] >= s.from && ticks[i] < s.to);
                }
            }
            return new RenderPitchResult {
                ticks = ticks,
                tones = tones,
                voiced = voiced,
                retakeMask = retake,
            };
        }

        public Doc.ExpressionDescriptorDoc[] GetSuggestedExpressions(USinger singer, URenderSettings renderSettings) =>
            own.Select(e => Doc.ExpressionDescriptorDoc.CreateCurve($"{e.name} (curve)", e.abbr, 0, 100, e.def)).ToArray();
    }
}
