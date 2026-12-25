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
        public bool SupportsRenderPitch => false;
        public bool SupportsPhonemeEnvelope => false;
        public bool SupportsExpression(UExpressionDescriptor descriptor) => supportedExp.Contains(descriptor.abbr);
        public override string ToString() => Renderers.TREBLE;

        /// <summary>
        /// Phrases are split as the ENUNU bridge splits them (the voice was tuned that way): rests
        /// under half a beat stay inside a phrase and are sung as rests.
        /// </summary>
        public bool ShouldMergePhrases(UProject project, UTrack track, UPhoneme prev, UPhoneme next) {
            return prev != null && next != null && next.position - prev.End < mergeGapTicks;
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

        public Task<RenderResult> Render(RenderPhrase phrase, Progress progress, int trackNo, CancellationTokenSource cancellation, bool isPreRender, RenderPhraseEvents? renderEvents = null) {
            return Task.Run(async () => {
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
                    await slots.WaitAsync(cancellation.Token).ConfigureAwait(false);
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
            });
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

        public RenderPitchResult LoadRenderedPitch(RenderPhrase phrase) => null;

        public UExpressionDescriptor[] GetSuggestedExpressions(USinger singer, URenderSettings renderSettings) =>
            own.Select(e => new UExpressionDescriptor {
                name = $"{e.name} (curve)",
                abbr = e.abbr,
                type = UExpressionType.Curve,
                min = 0,
                max = 100,
                defaultValue = e.def,
                isFlag = false,
            }).ToArray();
    }
}
