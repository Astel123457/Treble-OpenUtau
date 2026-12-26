using System.Globalization;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace Nlsf;

/// <summary>A timed phone: X-SAMPA symbol over [A, B) seconds.</summary>
public sealed class Seg
{
    public string Sym;
    public double A, B;
    public Seg(string sym, double a, double b) { Sym = sym; A = a; B = b; }
    public override string ToString() => $"{Sym} {A:F4}-{B:F4}";
}

/// <summary>Voice construction settings from the profile (score.segment_controls' voice dict).</summary>
public sealed class VoiceSettings
{
    public double TractScale = 1.0;
    public double? HfLoss, AspCutoff, WallLoss;
    public double Pharynx = 1.0;
    public JsonElement? ChainEq;
    public double? PiriformArea, PiriformLength;
    public bool Piriform;
    public bool PitchLock = true;
    /// <summary>The tract's length follows the "length" control (gender curve; Voice.VariableLength).</summary>
    public bool VariableLength;

    public VoiceOptions ToOptions(long seed)
    {
        var o = new VoiceOptions { Seed = seed, TractScale = TractScale, HfLoss = HfLoss, AspCutoff = AspCutoff, WallLoss = WallLoss, Pharynx = Pharynx,
            PitchLock = PitchLock, VariableLength = VariableLength };
        if (ChainEq is JsonElement ce && ce.ValueKind != JsonValueKind.Null)
        {
            // the profile carries the precomputed minimum-phase FIR (tools/stamp_chain_fir.py)
            if (ce.ValueKind != JsonValueKind.Object || !ce.TryGetProperty("fir", out var fir)
                || fir.ValueKind != JsonValueKind.Array || fir.GetArrayLength() == 0)
                throw new NotSupportedException("NLSF: this profile's chain EQ has no FIR taps; run tools/stamp_chain_fir.py");
            o.ChainFir = fir.EnumerateArray().Select(t => t.GetDouble()).ToArray();
        }
        if (Piriform)
        {
            o.PiriformArea = PiriformArea ?? 0;
            o.PiriformLength = PiriformLength ?? 2.0;
        }
        return o;
    }
}

/// <summary>nlsf/score.py: per-frame Voice controls from timed phones and a pitch track.</summary>
public static class Score
{
    const double REF_F0 = 220.0, PASSAGGIO_MALE = 392.0, PASSAGGIO = 349.2, PASSAGGIO_ABOVE_FIT = 1.25;
    const double MIX_BELOW = 3.0, MIX_ABOVE = 4.0, FITTED_MIX = 0.35, MIX_FLIP = 0.5;
    const double FLIP_ABOVE = 5.0;   // semitones past the mix zone to reach full falsetto
    const double TWANG_BELOW = 5.0, TWANG_ABOVE = 2.0, TWANG_DEPTH = 0.25;
    const double REG_RAMP = 0.06, MODAL_ADD_HIGH = 0.0;
    static readonly (double lo, double hi) FALSETTO_ADD = (0.02, 0.06);
    const double TUNE_ABOVE = 1.2, TUNE_BELOW = 0.7, TUNE_FITTED_MARGIN = 2.0, TUNE_LOCK_LO = 0.86, TUNE_LOCK_HI = 1.10, TUNE_LOCK_ROUND = 0.78, TUNE_LOCK_SAFE = 0.03;
    const double VELUM_SEAL = 0.03, ASP_CUTOFF = 1000.0;

    static double Clip(double x, double lo, double hi) => Math.Min(Math.Max(x, lo), hi);   // np.clip, any bounds
    static bool On(string? v, string d) => (v ?? d).Trim().ToLowerInvariant() is "on" or "1" or "true" or "yes";
    static double F(string s) => double.Parse(s.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture);

    static readonly Dictionary<char, int> note = new() { ['c'] = 0, ['d'] = 2, ['e'] = 4, ['f'] = 5, ['g'] = 7, ['a'] = 9, ['b'] = 11 };

    /// <summary>score.pitch_hz: '440', 'A4', 'C#5', 'Bb3'.</summary>
    public static double PitchHz(string tok)
    {
        tok = tok.Trim();
        if (Regex.IsMatch(tok, @"^[0-9.]+$")) return F(tok);
        var m = Regex.Match(tok, @"^([A-Ga-g])([#b]?)(-?\d)$");
        if (!m.Success) throw new ArgumentException($"bad pitch '{tok}'");
        int n = note[char.ToLowerInvariant(m.Groups[1].Value[0])] + (m.Groups[2].Value == "#" ? 1 : m.Groups[2].Value == "b" ? -1 : 0);
        int midi = n + 12 * (int.Parse(m.Groups[3].Value) + 1);
        return 440.0 * Math.Pow(2, (midi - 69) / 12.0);
    }

    public static double Median(IEnumerable<double> v)
    {
        var a = v.ToArray();
        Array.Sort(a);
        int n = a.Length;
        return n % 2 == 1 ? a[n / 2] : (a[n / 2 - 1] + a[n / 2]) / 2.0;
    }

    /// <summary>np.percentile(v, q) (linear), with numpy's two-sided lerp.</summary>
    public static double Percentile(double[] v, double q)
    {
        var a = (double[])v.Clone();
        Array.Sort(a);
        int n = a.Length;
        double vi = q / 100 * (n - 1);
        int prev = (int)Math.Floor(vi);
        int next = Math.Min(prev + 1, n - 1);
        prev = Math.Clamp(prev, 0, n - 1);
        double t = vi - Math.Floor(vi);
        double lo = a[prev], hi = a[next], diff = hi - lo;
        return t >= 0.5 ? hi - diff * (1 - t) : lo + diff * t;
    }

    static bool[] Mask(double[] tf, double a, double b) => tf.Select(t => t >= a && t < b).ToArray();

    // ---- pitch layers ----------------------------------------------------------------

    static readonly (string key, double d)[] layerKeys =
    {
        ("adduction", 0.02), ("taper", 0.002), ("lung", 1.0), ("aspiration", 1.0),
        ("velum", 0.0), ("epilarynx", double.NaN), ("pharynx", 1.0),
    };

    /// <summary>score.layer_source: glottal settings per frame, interpolated over log pitch.</summary>
    public static Dictionary<string, double[]> LayerSource(List<Profile.Layer> layers, double[] f0, Profile prof)
    {
        var lf = layers.Select(L => Math.Log2(L.F0)).ToArray();
        var x = f0.Select(f => Math.Log2(Math.Max(f, 1.0))).ToArray();
        var o = new Dictionary<string, double[]>();
        foreach (var (k, d) in layerKeys)
        {
            var y = layers.Select(L => L.Source.TryGetValue(k, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetDouble() : prof.Src(k, d)).ToArray();
            o[k] = x.Select(xi => Np.Interp(xi, lf, y)).ToArray();
        }
        return o;
    }

    // ---- register --------------------------------------------------------------------

    public static double Passaggio(IReadOnlyDictionary<string, string> opts, Profile? prof, double scale)
    {
        if (opts.TryGetValue("passaggio", out var ps) && !string.IsNullOrWhiteSpace(ps)) return PitchHz(ps);
        double p = scale >= 0.9 ? PASSAGGIO_MALE : PASSAGGIO;
        if (prof != null && prof.Src("register", 0.0) >= 0.5) p = Math.Min(p, prof.F0 * Math.Pow(2, -1 / 12.0));
        else if (prof != null) p = Math.Max(p, PASSAGGIO_ABOVE_FIT * prof.F0);
        return p;
    }

    static double? RegisterMode(string mode)
    {
        var m = mode.Trim().ToLowerInvariant();
        if (m is "auto" or "fitted" or "") return null;
        if (m is "chest" or "modal" or "m") return 0.0;
        if (m is "falsetto" or "head" or "f") return 1.0;
        return Clip(F(m), 0.0, 1.0);
    }

    static bool Sung(VoiceContext vc, string sym, double a, double b)
    {
        var ph = vc.Phone(sym);
        return ph.Kind == "vowel" || (ph.Voiced && ph.Kind is "nasal" or "approx" && b - a > 0.15);
    }

    static (double x, double y) ChartXY(string sym)
    {
        var r = Data.VowelTable[sym];
        double h = r.Height, bk = r.Back;
        double x = 2.3 * h / 6 + bk / 4 * (4.6 - 2.3 * h / 6);
        x += r.Rounded ? 0.22 : -0.22;
        if (bk == 4.0 && !r.Rounded) x = Math.Min(x, 4.6 - 0.45);
        if (bk == 4.0 && r.Rounded) x = Math.Min(x, 4.6);
        return (x, -h);
    }

    static string? StabKey(string sym, List<string> keys)
    {
        if (keys.Contains(sym)) return sym;
        var b = VoiceContext.SplitDiacritics(sym.TrimEnd(':', '~')).b;
        if (keys.Contains(b)) return b;
        if (!Data.VowelTable.ContainsKey(b)) return null;
        var xy = ChartXY(b);
        string? best = null;
        double d = 1e9;
        foreach (var k in keys)
        {
            var kb = VoiceContext.SplitDiacritics(k).b;
            if (!Data.VowelTable.ContainsKey(kb)) continue;
            var kxy = ChartXY(kb);
            double dd = Math.Sqrt((xy.x - kxy.x) * (xy.x - kxy.x) + (xy.y - kxy.y) * (xy.y - kxy.y));
            if (dd < d) { best = k; d = dd; }
        }
        return best;
    }

    static bool Cracks(Profile.Stability? st, double reg, string sym, double f, int margin = 0)
    {
        if (st == null || !st.Any) return false;
        var table = st.Tables.TryGetValue(((int)reg).ToString(CultureInfo.InvariantCulture), out var t) ? t : new();
        var keys = new List<string>();
        foreach (var k in (st.Tables.TryGetValue("0", out var t0) ? t0.Keys : Enumerable.Empty<string>())
                 .Concat(st.Tables.TryGetValue("1", out var t1) ? t1.Keys : Enumerable.Empty<string>()).Concat(st.Vowels))
            if (!keys.Contains(k)) keys.Add(k);
        var key = keys.Count > 0 ? StabKey(sym, keys) : null;
        if (key == null) return false;
        int midi = (int)Np.Round(69 + 12 * Math.Log2(Math.Max(f, 1.0) / 440.0));
        var bad = table.TryGetValue(key, out var bb) ? bb : Array.Empty<int>();
        for (int m = midi - margin; m <= midi + margin; m++) if (bad.Contains(m)) return true;
        return false;
    }

    public static double MixGrade(double f, double pas)
    {
        double st = 12 * Math.Log2(Math.Max(f, 1.0) / pas);
        double x = Clip((st + MIX_BELOW) / (MIX_BELOW + MIX_ABOVE), 0.0, 1.0);
        return x * x * (3 - 2 * x);
    }

    static double Twang(double f0, double reg, double pas)
    {
        double st = 12 * Math.Log2(Math.Max(f0, 1.0) / pas);
        double x = Clip((st + TWANG_BELOW) / (TWANG_BELOW + TWANG_ABOVE), 0.0, 1.0);
        return 1.0 - TWANG_DEPTH * x * x * (3 - 2 * x) * (1.0 - reg);
    }

    /// <summary>score.register_track (no per-frame override).</summary>
    public static double[] RegisterTrack(VoiceContext vc, List<Seg> clean, double[] tf, double[] f0, string mode, double pas,
        Func<double, double> fitted, Profile.Stability? stability)
    {
        var m0 = mode.Trim().ToLowerInvariant();
        bool auto = m0 == "auto";
        var fixedR = RegisterMode(mode);
        int nf = tf.Length;
        var picks = new List<(double a, double b, double r)>();
        foreach (var sg in clean)
        {
            if (sg.Sym == "_" || !Sung(vc, sg.Sym, sg.A, sg.B)) continue;
            var sel = new List<double>();
            for (int j = 0; j < nf; j++) if (tf[j] >= sg.A && tf[j] < sg.B) sel.Add(f0[j]);
            if (sel.Count == 0) continue;
            double f = Median(sel);
            double r;
            if (fixedR is double fx) r = fx;
            else if (!auto)
            {
                r = fitted(f);
                if (r < 0.5)
                {
                    r = Math.Max(r, FITTED_MIX * MixGrade(f, pas));
                    // past the mix zone, flip the rest of the way to head voice
                    double st = 12.0 * Math.Log2(Math.Max(f, 1.0) / pas);
                    if (st > MIX_ABOVE)
                    {
                        double x = Clip((st - MIX_ABOVE) / FLIP_ABOVE, 0.0, 1.0);
                        r = Math.Max(r, FITTED_MIX + (1.0 - FITTED_MIX) * x * x * (3 - 2 * x));
                    }
                }
                double rr = Np.Round(r);
                double other = 1.0 - rr;
                if (Cracks(stability, rr, sg.Sym, f, 1) && !Cracks(stability, other, sg.Sym, f))
                    r = other == 1.0 ? Math.Max(MIX_FLIP, MixGrade(f, pas)) : other;
            }
            else r = MixGrade(f, pas);
            picks.Add((sg.A, sg.B, r));
        }
        if (picks.Count == 0)
        {
            double fr = fitted(Median(f0));
            var c = new double[nf];
            Array.Fill(c, fixedR ?? (auto ? 0.0 : fr));
            return c;
        }
        var reg = new double[nf];
        Array.Fill(reg, picks[0].r);
        double prevR = picks[0].r, prevEnd = picks[0].b;
        foreach (var (a, b, r) in picks.Skip(1))
        {
            if (r != prevR)
            {
                // straddle the boundary: a ramp inside the previous vowel's
                // tail was heard as a "turn" at the end of a steady note
                double lo = Math.Max(prevEnd, a - REG_RAMP / 2), hi = a + REG_RAMP / 2;
                for (int j = 0; j < nf; j++) reg[j] += (r - prevR) * Gestures.Ramp(tf[j], lo, hi);
            }
            prevR = r; prevEnd = b;
        }
        for (int j = 0; j < nf; j++) reg[j] = Clip(reg[j], 0.0, 1.0);
        return reg;
    }

    static double GlottalPosture(double add, double f0, double reg, double refF0, double? falsettoGap)
    {
        double up = Clip(Math.Log2(Math.Max(f0, 1.0) / refF0), 0.0, 1.0);
        double modal = add + (Math.Min(add, MODAL_ADD_HIGH) - add) * up;
        double lo = falsettoGap ?? FALSETTO_ADD.lo;
        double fal = Clip(add, lo, FALSETTO_ADD.hi);
        return (1 - reg) * modal + reg * fal;
    }

    // ---- formant tuning --------------------------------------------------------------

    static Dictionary<string, double> FittedPitches(Profile? prof)
    {
        var o = new Dictionary<string, double>();
        if (prof == null) return o;
        foreach (var L in prof.Layers)
            foreach (var v in L.Vowels)
                o[v.Key] = Math.Max(o.TryGetValue(v.Key, out var x) ? x : 0.0, L.F0);
        var list = prof.Anchors is { Count: > 0 } a ? a : prof.Measured;
        foreach (var v in list) o.TryAdd(v, prof.F0);
        return o;
    }

    /// <summary>score._tune_cands: `core` opened (lowered) or closed (raised) in 1/8
    /// steps, then one more step; a diacriticised core compounds toward its base's
    /// neighbour, a plain one ends at the neighbour itself.</summary>
    static List<string> TuneCands(VoiceContext vc, string core, string how)
    {
        var (b, mods) = VoiceContext.SplitDiacritics(core);
        var nb = VoiceContext.Neighbour(b, how);
        var d = how == "lowered" ? "_o" : "_r";
        var o = new List<string> { core };
        if (nb == null) return o;
        for (int j = 1; j <= 7; j++) o.Add($"{core}{d}{j}");
        string name = how == "lowered" ? "lowered" : "raised";
        o.Add(mods.Any(m => m.how == name) ? core + d : nb!);
        return o;
    }

    /// <summary>score.tune_vowels.</summary>
    public static List<Seg> TuneVowels(VoiceContext vc, List<Seg> segments, double[] tf, double[] f0, double scale,
        Dictionary<string, double> fitted, Func<double, double> pharynx)
    {
        var o = new List<Seg>();
        foreach (var sg in segments)
        {
            var core = sg.Sym.TrimEnd(':', '~');
            var suffix = sg.Sym[core.Length..];
            var sel = new List<double>();
            for (int j = 0; j < tf.Length; j++) if (tf[j] >= sg.A && tf[j] < sg.B) sel.Add(f0[j]);
            if (!VoiceContext.IsVowel(core) || sel.Count == 0) { o.Add(new Seg(sg.Sym, sg.A, sg.B)); continue; }
            int cnt = sel.Count;
            int i0 = (int)(0.1 * cnt), i1 = Math.Max((int)(0.9 * cnt), (int)(0.1 * cnt) + 1);
            var fm = sel.Skip(i0).Take(Math.Min(i1, cnt) - i0).ToArray();
            double hi = Percentile(fm, 95), lo = Percentile(fm, 5);
            double mid = Median(fm);
            double ph = pharynx(mid);
            if (fitted.TryGetValue(core, out var fp) && hi <= fp * Math.Pow(2, TUNE_FITTED_MARGIN / 12))
            {
                o.Add(new Seg(sg.Sym, sg.A, sg.B));
                continue;
            }
            var cands = TuneCands(vc, core, "lowered");
            var f1 = cands.Select(c => vc.VowelF1(c, scale, ph, mid)).ToArray();
            string pick;
            if (f1[0] >= TUNE_ABOVE * hi) pick = core;
            else
            {
                string above = null;
                for (int i = 0; i < cands.Count; i++)
                    if (f1[i] >= TUNE_ABOVE * hi) { above = cands[i]; break; }
                string belowLast = null;
                for (int i = 0; i < cands.Count; i++)
                    if (f1[i] <= TUNE_BELOW * lo) belowLast = cands[i];
                if (above != null) pick = above;
                else if (belowLast != null) pick = belowLast;
                else
                {
                    // none clears comfortably: the smallest change, opened or raised, outside the
                    // band where the folds have no steady pitch (score.TUNE_LOCK), else the farthest
                    double edge = "oO".Contains(core[0]) ? TUNE_LOCK_ROUND : TUNE_LOCK_LO;
                    double Margin(double f) => Math.Max(Math.Log(edge * lo / f), Math.Log(f / (TUNE_LOCK_HI * hi)));
                    var raised = TuneCands(vc, core, "raised");
                    var fb = new Dictionary<string, double>();
                    for (int i = 0; i < cands.Count; i++) fb[cands[i]] = f1[i];
                    for (int i = 1; i < raised.Count; i++) fb[raised[i]] = vc.VowelF1(raised[i], scale, ph, mid);
                    var both = new List<string> { core };
                    for (int j = 1; j < cands.Count; j++)
                    {
                        both.Add(cands[j]);
                        if (j < raised.Count) both.Add(raised[j]);
                    }
                    pick = both.FirstOrDefault(c => Margin(fb[c]) >= TUNE_LOCK_SAFE)!;
                    if (pick == null)
                    {
                        pick = both[0];
                        foreach (var c in both) if (Margin(fb[c]) > Margin(fb[pick])) pick = c;
                    }
                }
            }
            o.Add(new Seg(pick + suffix, sg.A, sg.B));
        }
        return o;
    }

    static double[] OralOpen(VoiceContext vc, List<Seg> clean, double[] tf)
    {
        var m = new double[tf.Length];
        Array.Fill(m, 1.0);
        foreach (var sg in clean)
        {
            if (sg.Sym == "_") continue;
            if (vc.Phone(sg.Sym).Kind is "stop" or "fricative" or "h" or "glottal")
                for (int j = 0; j < tf.Length; j++)
                    m[j] = Math.Min(m[j], 1 - Gestures.Ramp(tf[j], sg.A - VELUM_SEAL, sg.A) * (1 - Gestures.Ramp(tf[j], sg.B, sg.B + VELUM_SEAL)));
        }
        return m;
    }

    static double[] Full(int n, double v) { var a = new double[n]; Array.Fill(a, v); return a; }

    /// <summary>score.segment_controls: Voice controls from timed phones (clean, with "_" rests)
    /// and a pitch track f0 at the frame times tf. voiceOpts: the bank's voice settings as
    /// strings (enunu.VOICE_KEYS, without the profile).</summary>
    public static (Controls ctrl, VoiceSettings voice, List<Seg> tuned) SegmentControls(VoiceContext vc, List<Seg> clean,
        double[] tf, double[] f0, IReadOnlyDictionary<string, string> voiceOpts)
    {
        int nf = tf.Length;
        var prof = vc.Prof;
        var v = new Dictionary<string, string>(voiceOpts);
        string Inv(double x) => x.ToString("R", CultureInfo.InvariantCulture);
        if (prof != null)
        {
            v.TryAdd("scale", Inv(prof.TractScale));
            v.TryAdd("adduction", Inv(prof.Src("adduction", 0.02)));
            v.TryAdd("aspiration", Inv(prof.Src("aspiration", 1.0)));
            v.TryAdd("lung", Inv(prof.Src("lung", 1.0)));
        }
        double Opt(string k, double d) => v.TryGetValue(k, out var s) ? F(s) : d;
        double epi = Opt("epilarynx", 0.5);
        double add = Opt("adduction", 0.02);
        double lung = Opt("lung", 1.0);
        double scale = Opt("scale", 1.0);
        var layers = prof != null ? prof.Layers.OrderBy(L => L.F0).ToList() : new List<Profile.Layer>();
        if (On(v.GetValueOrDefault("tune"), "on"))
        {
            Func<double, double> phx;
            if (prof != null && layers.Count > 0 && layers.Any(L => L.Source.ContainsKey("pharynx")))
                phx = f => LayerSource(layers, new[] { f }, prof)["pharynx"][0];
            else
            {
                double c = prof != null ? prof.Src("pharynx", 1.0) : 1.0;
                phx = _ => c;
            }
            clean = TuneVowels(vc, clean, tf, f0, scale, FittedPitches(prof), phx);
        }
        var phones = clean.Select(s => (s.Sym, s.B - s.A)).ToList();
        var g = Gestures.PhoneTracks(vc, phones, tf, epi, add, f0);
        var lungT = new double[nf];
        for (int j = 0; j < nf; j++) lungT[j] = lung * 1.0 * g.Lung[j];
        if (prof != null)
        {
            double refF = Math.Max(prof.F0, 1.0);
            for (int j = 0; j < nf; j++) lungT[j] = lungT[j] * Clip(Math.Sqrt(Clip(f0[j] / refF, 1.0, double.PositiveInfinity)), 1.0, 2.0);
        }
        var ctrl = new Controls { Area = g.Area, AreaWidth = K.N_SUPRA };
        ctrl["f0"] = f0;
        ctrl["lung_pressure"] = lungT;
        ctrl["q_scale"] = g.Release.Select(r => 1.0 + Gestures.RELEASE_HOLD * r).ToArray();
        foreach (var (name, arr) in g.Frames())
            if (name is not ("release" or "lung")) ctrl[name] = arr;
        var adduction = ctrl["adduction"]!;
        var opening = adduction.Select(a => Clip((a - add) / Math.Max(Gestures.ABDUCTION - add, 1e-3), 0.0, 1.0)).ToArray();
        double aspV = Opt("aspiration", 1.0);
        var aspiration = ctrl["aspiration"]!;
        for (int j = 0; j < nf; j++) aspiration[j] = aspiration[j] * Math.Pow(aspV, 1.0 - opening[j]);
        double fc = prof?.SrcOrNull("asp_cutoff") is double ac && ac != 0 ? ac : ASP_CUTOFF;
        ctrl["asp_fc"] = opening.Select(o => Math.Exp((1 - o) * Math.Log(fc) + o * Math.Log(Gestures.VoicelessAspCutoff))).ToArray();
        double pas = Passaggio(v, prof, scale);
        Func<double, double> fittedReg;
        double fr0 = prof != null ? prof.Src("register", 0.0) : 0.0;
        if (layers.Count > 0)
        {
            var lfs = layers.Select(L => Math.Log2(L.F0)).ToArray();
            var regs = layers.Select(L => L.Source.TryGetValue("register", out var r) && r.ValueKind == JsonValueKind.Number ? r.GetDouble() : fr0).ToArray();
            fittedReg = f =>
            {
                double lf = Math.Log2(Math.Max(f, 1.0));
                int best = 0;
                for (int i = 1; i < lfs.Length; i++) if (Math.Abs(lfs[i] - lf) < Math.Abs(lfs[best] - lf)) best = i;
                return regs[best];
            };
        }
        else fittedReg = _ => fr0;
        var reg = RegisterTrack(vc, clean, tf, f0, v.GetValueOrDefault("register") ?? "fitted", pas, fittedReg, prof?.Stab);
        ctrl["register"] = reg;
        double refPitch = layers.Count > 0 ? layers.Max(L => L.F0) : Math.Min(prof?.F0 ?? REF_F0, pas);
        double? gap = prof?.SrcOrNull("falsetto_gap");
        for (int j = 0; j < nf; j++) adduction[j] = adduction[j] + GlottalPosture(add, f0[j], reg[j], refPitch, gap) - add;
        if (prof != null) ctrl["taper"] = Full(nf, prof.Src("taper", 0.002));
        Dictionary<string, double[]>? src = layers.Count > 0 ? LayerSource(layers, f0, prof!) : null;
        if (src != null && !voiceOpts.ContainsKey("adduction"))
        {
            var lp = ctrl["lung_pressure"]!;
            for (int j = 0; j < nf; j++)
            {
                adduction[j] = adduction[j] + (src["adduction"][j] - add);
                lp[j] = lp[j] * src["lung"][j] / Math.Max(lung, 1e-6);
                double vo = 1.0 - opening[j];
                aspiration[j] = aspiration[j] * Math.Pow(src["aspiration"][j] / Math.Max(aspV, 1e-6), vo);
            }
            ctrl["taper"] = src["taper"];
        }
        var vel = src != null ? src["velum"] : Full(nf, prof != null ? prof.Src("velum", 0.0) : 0.0);
        if (v.TryGetValue("nasality", out var nas)) vel = Full(nf, F(nas));
        if (vel.Any(x => x > 0))
        {
            var oo = OralOpen(vc, clean, tf);
            var velum = ctrl["velum"]!;
            for (int j = 0; j < nf; j++) velum[j] = Math.Max(velum[j], vel[j] * oo[j]);
        }
        if (prof != null && !voiceOpts.ContainsKey("epilarynx"))
        {
            var epiT = src != null ? src["epilarynx"] : Full(nf, prof.Src("epilarynx", double.NaN));
            if (!epiT.All(double.IsNaN)) ctrl["epilarynx"] = epiT;
        }
        if (src != null && layers.Any(L => L.Source.ContainsKey("pharynx"))) ctrl["pharynx"] = src["pharynx"];
        var baseEpi = ctrl["epilarynx"] ?? Full(nf, epi);
        ctrl["epilarynx"] = baseEpi.Select((e, j) => e * Twang(f0[j], reg[j], pas)).ToArray();
        var voice = new VoiceSettings
        {
            TractScale = Opt("scale", 1.0),
            HfLoss = prof?.SrcOrNull("hf_loss"),
            WallLoss = prof?.SrcOrNull("wall"),
            AspCutoff = prof?.SrcOrNull("asp_cutoff"),
            Pharynx = prof != null ? prof.Src("pharynx", 1.0) : 1.0,
            PitchLock = On(v.GetValueOrDefault("lock"), "on"),
        };
        if (prof != null && prof.Source.TryGetValue("chain_eq", out var ce) && ce.ValueKind != JsonValueKind.Null) voice.ChainEq = ce;
        if (prof != null && prof.Source.TryGetValue("piriform", out var pf) && pf.ValueKind == JsonValueKind.Object)
        {
            voice.Piriform = true;
            if (pf.TryGetProperty("area", out var pa)) voice.PiriformArea = pa.GetDouble();
            if (pf.TryGetProperty("length", out var pl)) voice.PiriformLength = pl.GetDouble();
        }
        return (ctrl, voice, clean);
    }
}
