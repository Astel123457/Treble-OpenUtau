using System.Text.Json;

namespace Nlsf;

/// <summary>A voice profile (voiceprint.Profile, the bank's profile.json): what the
/// control layer reads of it.</summary>
public sealed class Profile
{
    public string Name = "";
    public double TractScale = 1.0;
    public double F0 = 220.0;
    /// <summary>Profile vowels in file order (order matters for ties, as in Python dicts).</summary>
    public List<KeyValuePair<string, VowelParams>> Vowels = new();
    public Dictionary<string, JsonElement> Source = new();
    public List<string> Measured = new();
    public List<string>? Anchors;
    public List<KeyValuePair<string, ConsonantFit>> Consonants = new();
    public Stability? Stab;
    public List<Layer> Layers = new();
    /// <summary>The singer's pitch style, measured from their singing recordings
    /// (nlsf autopitch): null when never measured — the renderer then uses defaults.</summary>
    public AutopitchStyle? Autopitch;

    /// <summary>Pitch style for LoadRenderedPitch, in seconds and cents. The measured
    /// values come from the singer's own singing; the defaults are a conservative
    /// pop-singer average (pjs/adair measurements).</summary>
    public sealed class AutopitchStyle
    {
        public double TransA = 0.05;      // glide duration = A + B*|interval cents|
        public double TransB = 0.0006;
        public double TransMin = 0.04;
        public double TransMax = 0.40;
        public double Cross = -0.04;      // 50% crossing relative to the vowel onset
        public double Overshoot = 40;     // cents past the target, decaying after landing
        public double OvershootTau = 0.09;
        public double VibRate = 5.5;      // Hz
        public double VibExtent = 90;     // cents peak
        public double VibRamp = 0.25;     // s to full depth
        public double VibDelay = 0.15;    // s after the vowel onset before it starts
        public double VibMinDur = 0.35;   // notes shorter than this stay straight

        public static AutopitchStyle FromJson(JsonElement e)
        {
            double D(string name, double d) =>
                e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetDouble() : d;
            return new AutopitchStyle
            {
                TransA = D("trans_a", 0.05), TransB = D("trans_b", 0.0006),
                TransMin = D("trans_min", 0.04), TransMax = D("trans_max", 0.40),
                Cross = D("cross", -0.04),
                Overshoot = D("overshoot", 40), OvershootTau = D("overshoot_tau", 0.09),
                VibRate = D("vib_rate", 5.5), VibExtent = D("vib_extent", 90),
                VibRamp = D("vib_ramp", 0.25), VibDelay = D("vib_delay", 0.15),
                VibMinDur = D("vib_min_dur", 0.35),
            };
        }
    }

    public sealed class Layer
    {
        public double F0;
        public Dictionary<string, JsonElement> Source = new();
        public List<KeyValuePair<string, VowelParams>> Vowels = new();
    }

    /// <summary>The stability map: register ("0"/"1") -> vowel -> MIDI notes that crack.</summary>
    public sealed class Stability
    {
        public Dictionary<string, Dictionary<string, int[]>> Tables = new();
        public List<string> Vowels = new();
        public bool Any => Tables.Count > 0 || Vowels.Count > 0;
    }

    public double Src(string key, double d) =>
        Source.TryGetValue(key, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetDouble() : d;
    public double? SrcOrNull(string key) =>
        Source.TryGetValue(key, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetDouble() : null;
    public bool HasSrc(string key) => Source.ContainsKey(key);

    static List<KeyValuePair<string, VowelParams>> ReadVowels(JsonElement e) =>
        e.ValueKind != JsonValueKind.Object ? new() :
        e.EnumerateObject().Select(p => new KeyValuePair<string, VowelParams>(p.Name, VowelParams.FromJson(p.Value))).ToList();

    static Dictionary<string, JsonElement> ReadSource(JsonElement e) =>
        e.ValueKind != JsonValueKind.Object ? new() : e.EnumerateObject().ToDictionary(p => p.Name, p => p.Value.Clone());

    public static Profile Load(string path)
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(path));
        return FromJson(doc.RootElement);
    }

    public static Profile FromJson(JsonElement r)
    {
        var p = new Profile
        {
            Name = r.TryGetProperty("name", out var n) ? n.GetString() ?? "" : "",
            TractScale = r.GetProperty("tract_scale").GetDouble(),
            F0 = r.GetProperty("f0").GetDouble(),
            Vowels = ReadVowels(r.GetProperty("vowels")),
            Source = ReadSource(r.GetProperty("source")),
        };
        if (r.TryGetProperty("measured", out var m) && m.ValueKind == JsonValueKind.Object)
            p.Measured = m.EnumerateObject().Select(x => x.Name).ToList();
        if (r.TryGetProperty("model", out var md) && md.ValueKind == JsonValueKind.Object &&
            md.TryGetProperty("anchors", out var an) && an.ValueKind == JsonValueKind.Array)
            p.Anchors = an.EnumerateArray().Select(x => x.GetString()!).ToList();
        if (r.TryGetProperty("consonants", out var c) && c.ValueKind == JsonValueKind.Object)
            p.Consonants = c.EnumerateObject()
                .Select(x => new KeyValuePair<string, ConsonantFit>(x.Name, ConsonantFit.FromJson(x.Value))).ToList();
        if (r.TryGetProperty("stability", out var st) && st.ValueKind == JsonValueKind.Object)
        {
            var s = new Stability();
            foreach (var x in st.EnumerateObject())
            {
                if (x.Name == "vowels" && x.Value.ValueKind == JsonValueKind.Array)
                    s.Vowels = x.Value.EnumerateArray().Select(v => v.GetString()!).ToList();
                else if (x.Value.ValueKind == JsonValueKind.Object)
                    s.Tables[x.Name] = x.Value.EnumerateObject().ToDictionary(v => v.Name,
                        v => v.Value.ValueKind == JsonValueKind.Array ? v.Value.EnumerateArray().Select(i => (int)i.GetDouble()).ToArray() : Array.Empty<int>());
            }
            p.Stab = s;
        }
        if (r.TryGetProperty("autopitch", out var ap) && ap.ValueKind == JsonValueKind.Object)
            p.Autopitch = AutopitchStyle.FromJson(ap);
        if (r.TryGetProperty("layers", out var ls) && ls.ValueKind == JsonValueKind.Array)
            foreach (var L in ls.EnumerateArray())
                p.Layers.Add(new Layer
                {
                    F0 = L.GetProperty("f0").GetDouble(),
                    Source = L.TryGetProperty("source", out var ss) ? ReadSource(ss) : new(),
                    Vowels = L.TryGetProperty("vowels", out var vv) ? ReadVowels(vv) : new(),
                });
        return p;
    }
}

/// <summary>The active voice: the profile's vowel shapes and consonant fits over the generic
/// ones (vowels.PROFILE / PROFILE_CONS / PROFILE_LAYERS after voiceprint.apply), and the caches
/// Python keeps per profile version. One per phrase render; not thread-safe.</summary>
public sealed class VoiceContext
{
    public readonly Profile? Prof;
    /// <summary>The profile's user phoneme table (source.phoneme_table.map:
    /// user symbol -> X-SAMPA string), or null. Consulted by Phrase.ToXsampa
    /// before the built-in systems; rests and "cl" stay reserved.</summary>
    public readonly Dictionary<string, string>? UserTable;
    readonly List<KeyValuePair<string, VowelParams>> profileVowels;
    readonly List<KeyValuePair<string, ConsonantFit>> cons;
    readonly List<(double lf, Dictionary<string, VowelParams> vowels)> layers;
    readonly Dictionary<string, Phone> adjusted = new();
    readonly Dictionary<(string, double), VowelParams> at = new();
    readonly Dictionary<(string, double, double, double?), double> f1 = new();

    public VoiceContext(Profile? prof)
    {
        Prof = prof;
        profileVowels = prof?.Vowels ?? new();
        cons = prof?.Consonants ?? new();
        layers = (prof?.Layers ?? new())
            .Select(L => (Math.Log2(L.F0), L.Vowels.ToDictionary(v => v.Key, v => v.Value)))
            .OrderBy(x => x.Item1).ToList();
        if (prof != null && prof.Source.TryGetValue("phoneme_table", out var t) &&
            t.ValueKind == JsonValueKind.Object &&
            t.TryGetProperty("map", out var m) && m.ValueKind == JsonValueKind.Object)
            UserTable = m.EnumerateObject().ToDictionary(p => p.Name, p => p.Value.GetString() ?? "");
    }

    // ---- phones ---------------------------------------------------------------------

    /// <summary>phonemes.phone: the phone with the profile's consonant fit applied.</summary>
    public Phone Phone(string sym)
    {
        if (cons.Count == 0) return Phones.Generic(sym);
        if (adjusted.TryGetValue(sym, out var hit)) return hit;
        var ph = Phones.Generic(sym);
        string? key0 = cons.Any(c => c.Key == sym) ? sym : Phones.ConsBase(sym.TrimStart('"', '%', '\''), cons.Select(c => c.Key));
        ConsonantFit? adj = key0 == null ? null : cons.FirstOrDefault(c => c.Key == key0).Value;
        bool keepVot = true;
        if (adj != null && key0 != sym && adj.Vot != null && ph.Vot != Phones.Generic(key0!).Vot) keepVot = false;
        var r = adj != null && ph.Kind != "vowel" ? Phones.Adjust(ph, adj, keepVot) : ph;
        adjusted[sym] = r;
        return r;
    }

    public bool TryPhone(string sym, out Phone ph)
    {
        try { ph = Phone(sym); return true; }
        catch (ArgumentException) { ph = null!; return false; }
    }

    // ---- vowel shapes (vowels.area) ---------------------------------------------------

    static readonly double[] sectionPos = Enumerable.Range(0, K.N_SUPRA).Select(i => (i + 0.5) * K.SECTION_LEN).ToArray();
    public static double[] SectionPos => sectionPos;

    static readonly (string mod, string how)[] shapeMods =
        Phones.ShapeMods.OrderByDescending(kv => kv.Key.Length).Select(kv => (kv.Key, kv.Value)).ToArray();

    /// <summary>vowels.split_diacritics: 'e_o_O' -> ('e', [lowered, more rounded]).
    /// A blend diacritic with a strength digit ('a_o3') blends at digit/8 instead
    /// of the default half: its entry carries that weight, others 1.</summary>
    public static (string b, List<(string how, double w)> mods) SplitDiacritics(string sym)
    {
        var ms = new List<(string, double)>();
        bool changed = true;
        while (changed)
        {
            changed = false;
            var m = System.Text.RegularExpressions.Regex.Match(sym, "(_o|_r)([1-9])$");
            if (m.Success && sym.Length > m.Length)
            {
                sym = sym[..^m.Length];
                ms.Insert(0, (Phones.ShapeMods[m.Groups[1].Value], int.Parse(m.Groups[2].Value) / 8.0));
                changed = true;
                continue;
            }
            foreach (var (d, how) in shapeMods)
            {
                if (sym.EndsWith(d, StringComparison.Ordinal) && sym.Length > d.Length)
                {
                    sym = sym[..^d.Length];
                    ms.Insert(0, (how, 0.5));
                    changed = true;
                    break;
                }
            }
        }
        return (sym, ms);
    }

    static string Alias(string s) => s == "schwa" ? "@" : s;

    public static bool IsVowel(string sym) => Data.VowelTable.ContainsKey(SplitDiacritics(Alias(sym)).b);

    /// <summary>tract.area_function.</summary>
    public static double[] AreaFunction(double epilarynx, double b, double? pharynx, IEnumerable<Constriction> constrictions,
        double? lips, double lipLen, double pharynxEnd)
    {
        var x = sectionPos;
        var logA = new double[K.N_SUPRA];
        Array.Fill(logA, Math.Log(b));
        if (pharynx is double ph)
        {
            double lp = Math.Log(ph);
            for (int i = 0; i < logA.Length; i++)
            {
                double w = Math.Clamp((pharynxEnd - x[i]) / 3.0, 0, 1);
                logA[i] = w * lp + (1 - w) * logA[i];
            }
        }
        foreach (var c in constrictions)
        {
            double target = Math.Log(c.Area);
            for (int i = 0; i < logA.Length; i++)
            {
                double d = Math.Abs(x[i] - c.Centre) / (c.Length / 2);
                double bump = d < 1 ? 0.5 * (1 + Math.Cos(Math.PI * d)) : 0.0;
                logA[i] = logA[i] + bump * (target - logA[i]);
            }
        }
        var A = logA.Select(Math.Exp).ToArray();
        if (lips is double lp2)
            for (int i = 0; i < A.Length; i++) if (x[i] > Tract.TRACT_LEN - lipLen) A[i] = lp2;
        for (int i = 0; i < K.N_EPI; i++) A[i] = epilarynx;
        return A;
    }

    /// <summary>vowels.shape: a tube parameter set or a chart position.</summary>
    public static double[] Shape(VowelParams p, double epilarynx = 0.5)
    {
        if (p.IsChart) return ChartShape(p, epilarynx);
        return AreaFunction(epilarynx, p["base"], p["pharynx"],
            new[] { new Constriction(p["centre"], p["constriction"], p["width"]) },
            p["lips"], p["lip_len"], p.Get("pharynx_end", 7.5));
    }

    static double[] ChartPoint(double front, double opn)
    {
        double h = 6.0 * opn;
        double left = 2.3 * h / 6;
        return new[] { left + front * (4.6 - left), -h };
    }

    /// <summary>scipy Delaunay.find_simplex (first simplex containing the point, with
    /// scipy's tolerance), then the nearest centroid outside, then barycentric log-area.</summary>
    static double[] ChartLogArea(bool rounded, double[] pt)
    {
        var t = Data.Tri(rounded);
        const double eps = 100 * 2.220446049250313e-16;
        int k = -1;
        for (int s = 0; s < t.Simplices.Length && k < 0; s++)
        {
            var T = t.Transform[s];
            double b0 = T[0][0] * (pt[0] - T[2][0]) + T[0][1] * (pt[1] - T[2][1]);
            double b1 = T[1][0] * (pt[0] - T[2][0]) + T[1][1] * (pt[1] - T[2][1]);
            double b2 = 1 - (b0 + b1);
            if (b0 >= -eps && b1 >= -eps && b2 >= -eps && b0 <= 1 + eps && b1 <= 1 + eps && b2 <= 1 + eps) k = s;
        }
        if (k < 0)
        {
            double best = double.PositiveInfinity;
            for (int s = 0; s < t.Simplices.Length; s++)
            {
                var sp = t.Simplices[s];
                double cx = (t.Points[sp[0]][0] + t.Points[sp[1]][0] + t.Points[sp[2]][0]) / 3;
                double cy = (t.Points[sp[0]][1] + t.Points[sp[1]][1] + t.Points[sp[2]][1]) / 3;
                double d = (cx - pt[0]) * (cx - pt[0]) + (cy - pt[1]) * (cy - pt[1]);
                if (d < best) { best = d; k = s; }
            }
        }
        var Tk = t.Transform[k];
        double w0 = Tk[0][0] * (pt[0] - Tk[2][0]) + Tk[0][1] * (pt[1] - Tk[2][1]);
        double w1 = Tk[1][0] * (pt[0] - Tk[2][0]) + Tk[1][1] * (pt[1] - Tk[2][1]);
        var w = new[] { w0, w1, 1 - (w0 + w1) };
        for (int i = 0; i < 3; i++) w[i] = Math.Max(w[i], 0);
        double sum = w[0] + w[1] + w[2];
        for (int i = 0; i < 3; i++) w[i] /= sum;
        var simp = t.Simplices[k];
        var o = new double[K.N_SUPRA];
        for (int j = 0; j < o.Length; j++)
            o[j] = w[0] * t.LogArea[simp[0]][j] + w[1] * t.LogArea[simp[1]][j] + w[2] * t.LogArea[simp[2]][j];
        return o;
    }

    /// <summary>vowels.chart_shape.</summary>
    public static double[] ChartShape(VowelParams p, double epilarynx = 0.5)
    {
        var pt = ChartPoint(p["front"], p["open"]);
        double r = p["round"];
        var a = ChartLogArea(false, pt);
        var b = ChartLogArea(true, pt);
        var A = new double[K.N_SUPRA];
        for (int i = 0; i < A.Length; i++) A[i] = Math.Exp((1 - r) * a[i] + r * b[i]);
        for (int i = 0; i < K.N_EPI; i++) A[i] = epilarynx;
        return A;
    }

    /// <summary>vowels._neighbour.</summary>
    public static string? Neighbour(string sym, string how)
    {
        var tab = Data.VowelTable;
        var me = tab[sym];
        double h = me.Height, bk = me.Back;
        var cands = Data.VowelOrder.Where(s => tab[s].Rounded == me.Rounded && s != sym);
        Func<string, double> key;
        switch (how)
        {
            case "lowered":
                cands = cands.Where(s => tab[s].Height > h);
                key = s => 1.5 * (tab[s].Height - h) + 2 * Math.Abs(tab[s].Back - bk); break;
            case "raised":
                cands = cands.Where(s => tab[s].Height < h);
                key = s => 1.5 * (h - tab[s].Height) + 2 * Math.Abs(tab[s].Back - bk); break;
            case "advanced":
                cands = cands.Where(s => tab[s].Back < bk && Math.Abs(tab[s].Height - h) <= 1);
                key = s => (bk - tab[s].Back) + 2 * Math.Abs(tab[s].Height - h); break;
            case "retracted":
                cands = cands.Where(s => tab[s].Back > bk && Math.Abs(tab[s].Height - h) <= 1);
                key = s => (tab[s].Back - bk) + 2 * Math.Abs(tab[s].Height - h); break;
            default:
                cands = cands.Where(s => tab[s].Height == h && tab[s].Back != bk);
                key = s => Math.Abs(tab[s].Back - 2.0) + 0.1 * Math.Abs(tab[s].Back - bk); break;
        }
        string? best = null;
        double bv = double.PositiveInfinity;
        foreach (var s in cands)
        {
            double v = key(s);
            if (v < bv) { bv = v; best = s; }
        }
        return best;
    }

    static double[] LogMix(double[] A, double[] B, double w = 0.5)
    {
        var o = new double[A.Length];
        for (int i = 0; i < o.Length; i++)
            o[i] = Math.Exp((1 - w) * Math.Log(Math.Max(A[i], 1e-4)) + w * Math.Log(Math.Max(B[i], 1e-4)));
        return o;
    }

    static double[] Bump(double centre, double length, double taper = 1.5)
    {
        var o = new double[K.N_SUPRA];
        for (int i = 0; i < o.Length; i++)
        {
            double d = Math.Abs(sectionPos[i] - centre) - length / 2;
            o[i] = d <= 0 ? 1.0 : d < taper ? 0.5 + 0.5 * Math.Cos(Math.PI * d / taper) : 0.0;
        }
        return o;
    }

    static readonly string[] blend = { "lowered", "raised", "centralised", "advanced", "retracted" };
    static readonly (double c, double a, double l)[] rhotic = { (12.22, 0.45, 1.0), (6.04, 1.13, 3.0), (17.2, 2.76, 1.0) };

    (string? key, string extra) ProfileBase(string sym)
    {
        foreach (var k in profileVowels.Select(v => v.Key).OrderByDescending(k => k.Length))
        {
            if (!sym.StartsWith(k, StringComparison.Ordinal)) continue;
            if (SplitDiacritics("a" + sym[k.Length..]).b == "a") return (k, sym[k.Length..]);
        }
        return (null, "");
    }

    /// <summary>vowels.params_at: the shape of a profile vowel at a pitch, interpolated between
    /// pitch layers (cached per quarter semitone: the first pitch to reach a bucket fixes it,
    /// as in Python).</summary>
    VowelParams? ParamsAt(string sym, double f0)
    {
        var rows = layers.Where(L => L.vowels.ContainsKey(sym)).Select(L => (L.lf, p: L.vowels[sym])).ToList();
        if (rows.Count == 0) return null;
        double lf0 = Math.Log2(Math.Max(f0, 1.0));
        var key = (sym, Np.Round(lf0 * 48));
        if (at.TryGetValue(key, out var hit)) return hit;
        VowelParams p;
        if (lf0 <= rows[0].lf) p = rows[0].p;
        else if (lf0 >= rows[^1].lf) p = rows[^1].p;
        else
        {
            int i = rows.FindLastIndex(r => r.lf <= lf0);
            var (la, pa) = rows[i];
            var (lb, pb) = rows[i + 1];
            double w = (lf0 - la) / Math.Max(lb - la, 1e-9);
            var za = pa.ToZ();
            var zb = pb.ToZ();
            p = VowelParams.FromZ(za.Select((z, j) => (1 - w) * z + w * zb[j]).ToArray());
        }
        at[key] = p;
        return p;
    }

    static double[] GenericShape(string sym, double epilarynx) =>
        Shape(Data.GenericVowels.TryGetValue(sym, out var p) ? p : throw new KeyNotFoundException($"no fitted shape for vowel '{sym}'"), epilarynx);

    /// <summary>vowels.area (tract.vowel): the area function of a vowel symbol with quality
    /// diacritics, the profile's own shape (at pitch f0 with layers) when it has one.</summary>
    public double[] Area(string sym, double epilarynx = 0.5, double? f0 = null)
    {
        sym = Alias(sym);
        var (pk, extra) = profileVowels.Count > 0 ? ProfileBase(sym) : (null, "");
        double[] A;
        string b;
        List<(string how, double w)> mods;
        if (pk != null)
        {
            VowelParams? pAt = f0 is double f && f != 0 && layers.Count > 0 ? ParamsAt(pk, f) : null;
            var P = pAt ?? profileVowels.First(v => v.Key == pk).Value;
            A = Shape(P, epilarynx);
            (b, mods) = SplitDiacritics(SplitDiacritics(pk).b + extra);
            if (P.IsChart)
            {
                var own = SplitDiacritics(pk).mods.Where(m => !blend.Contains(m.how)
                    && m.how is not ("more rounded" or "less rounded" or "mid-centralised")).ToList();
                mods = own.Concat(mods).ToList();
            }
        }
        else
        {
            (b, mods) = SplitDiacritics(sym);
            A = GenericShape(b, epilarynx);
        }
        var x = sectionPos;
        foreach (var (how, mw) in mods)
        {
            if (blend.Contains(how))
            {
                var nb = Neighbour(b, how);
                if (nb != null) A = LogMix(A, GenericShape(nb, epilarynx), mw);
            }
            else if (how == "mid-centralised") A = LogMix(A, GenericShape("@", epilarynx));
            else if (how is "more rounded" or "less rounded")
            {
                A = (double[])A.Clone();
                for (int i = 0; i < A.Length; i++)
                    if (x[i] > Tract.TRACT_LEN - 1.2) A[i] = Math.Clamp(A[i] * (how == "more rounded" ? 0.45 : 2.0), 0.1, 14.0);
            }
            else if (how is "advanced tongue root" or "retracted tongue root")
            {
                A = (double[])A.Clone();
                for (int i = 0; i < A.Length; i++)
                    if (x[i] > 3.2 && x[i] < 8.5) A[i] *= how == "advanced tongue root" ? 1.45 : 0.65;
            }
            else if (how == "rhotic")
            {
                foreach (var (c, amin, len) in rhotic)
                {
                    var g = Bump(c, len);
                    for (int i = 0; i < A.Length; i++) A[i] = Math.Min(A[i], A[i] * (1 - g[i]) + g[i] * amin);
                }
            }
        }
        A = (double[])A.Clone();
        for (int i = 0; i < K.N_EPI; i++) A[i] = epilarynx;
        return A;
    }

    // ---- resonances (vowels.resonances) and the tuned F1 (score.vowel_f1) -----------------

    public static (int n, double sec) SimGrid(double tractScale)
    {
        int n = Tract.ScaledGeometry(tractScale, K.LOSS_LP).NSup;
        return (n, K.N_SUPRA * K.SECTION_LEN * tractScale / n);
    }

    static readonly double[] freqs = Enumerable.Range(0, 1240).Select(i => 40.0 + i * 4.0).ToArray();

    /// <summary>vowels.resonances on a grid: zeros of the lossless chain-matrix denominator.</summary>
    public static List<double> Resonances(double[] areas, int n, (int n, double sec) grid)
    {
        areas = Tract.Resample(areas, grid.n);
        double sec = grid.sec;
        int m = freqs.Length;
        var a = new double[m]; var b = new double[m]; var c = new double[m]; var d = new double[m];
        Array.Fill(a, 1.0); Array.Fill(d, 1.0);
        var k = new double[m];
        for (int i = 0; i < m; i++) k[i] = 2 * Math.PI * freqs[i] / K.C;
        foreach (var A0 in areas)
        {
            double A = Math.Max(A0, 1e-4);
            double Z = K.RHO * K.C / A;
            for (int i = 0; i < m; i++)
            {
                double Cs = Math.Cos(k[i] * sec), S = Math.Sin(k[i] * sec);
                double na = a[i] * Cs - b[i] * S / Z, nb = a[i] * Z * S + b[i] * Cs;
                double nc = c[i] * Cs + d[i] * S / Z, nd = -c[i] * Z * S + d[i] * Cs;
                a[i] = na; b[i] = nb; c[i] = nc; d[i] = nd;
            }
        }
        double AL = Math.Max(areas[^1], 1e-4);
        var D = new double[m];
        for (int i = 0; i < m; i++)
        {
            double w = 2 * Math.PI * freqs[i];
            double X = w * K.RHO * 8 * Math.Sqrt(AL / Math.PI) / (3 * Math.PI * AL);
            D[i] = d[i] - c[i] * X;
        }
        var o = new List<double>();
        for (int i = 0; i + 1 < m; i++)
        {
            if (Math.Sign(D[i]) == Math.Sign(D[i + 1])) continue;
            o.Add(freqs[i] + (freqs[i + 1] - freqs[i]) * D[i] / (D[i] - D[i + 1]));
            if (o.Count == n) break;
        }
        return o;
    }

    /// <summary>score.vowel_f1 (cached as in Python: per quarter semitone of f0).</summary>
    public double VowelF1(string sym, double scale, double pharynx, double? f0)
    {
        double? lf = f0 is double f ? Np.Round(Math.Log2(Math.Max(f, 1.0)) * 48) : null;
        var key = (sym, Np.Round(scale, 3), Np.Round(pharynx, 3), lf);
        if (f1.TryGetValue(key, out var hit)) return hit;
        var r = Resonances(Tract.Warp(Area(sym, 0.5, f0), pharynx), 1, SimGrid(scale));
        double v = r.Count > 0 ? r[0] * 1.08 : 1e9;
        f1[key] = v;
        return v;
    }
}
