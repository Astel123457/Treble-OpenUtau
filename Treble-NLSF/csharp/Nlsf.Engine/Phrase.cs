using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;

namespace Nlsf;

/// <summary>One note of a phrase as the ENUNU bridge reads it from a synthe UST: one
/// phoneme (or a rest) over [Start, End) seconds. Xsampa: the phoneme is X-SAMPA from a
/// Treble phonemizer (not an ENUNU / DiffSinger symbol).</summary>
public sealed record PhraseNote(string Lyric, double Start, double End, int Tone, bool Xsampa = false);

/// <summary>A bank's settings (the nlsf block of enuconfig.yaml), its profile and level.</summary>
public sealed class BankConfig
{
    public double FramePeriod = 5.0;
    public Dictionary<string, string> Nlsf = new();
    public Profile? Profile;
    public string? ProfilePath;
    public double Level = 1.0;
    public Dictionary<string, string[]>? Table;     // dic/nlsf.table, for the timing command
    public List<string> Warnings = new();

    public static readonly string[] VoiceKeys =
        { "profile", "scale", "lung", "lock", "tune", "aspiration", "epilarynx", "adduction", "register", "passaggio", "nasality" };

    public const string ProfileFile = "profile.json", LevelFile = "level.json", SettingsFile = "treble.yaml";

    /// <summary>enunu.load_bank, for the C# renderer: the bank's own profile.json only.</summary>
    public static BankConfig Load(string voiceDir)
    {
        var cfg = new BankConfig();
        var path = Path.Combine(voiceDir, "enuconfig.yaml");
        var own = Path.Combine(voiceDir, SettingsFile);
        if (File.Exists(own))
        {
            // treble.yaml: the voice settings, one level of key: value
            cfg.Nlsf = MiniYaml(File.ReadAllText(own, Encoding.UTF8)).top;
            if (cfg.Nlsf.TryGetValue("frame_period", out var fp0) && double.TryParse(fp0, NumberStyles.Float, CultureInfo.InvariantCulture, out var fpv0))
                cfg.FramePeriod = fpv0;
        }
        else if (File.Exists(path))
        {
            var (top, nlsf) = MiniYaml(File.ReadAllText(path, Encoding.UTF8));
            if (top.TryGetValue("frame_period", out var fp) && double.TryParse(fp, NumberStyles.Float, CultureInfo.InvariantCulture, out var fpv))
                cfg.FramePeriod = fpv;
            cfg.Nlsf = nlsf;
        }
        var prof = Path.Combine(voiceDir, ProfileFile);
        if (cfg.Nlsf.TryGetValue("profile", out var pn) && !string.IsNullOrWhiteSpace(pn))
        {
            if (File.Exists(prof))
            {
                cfg.ProfilePath = prof;
                cfg.Profile = global::Nlsf.Profile.Load(prof);
                cfg.Level = ReadLevel(voiceDir, prof, cfg.Warnings);
            }
            else cfg.Warnings.Add($"profile '{pn}' has no copy in the bank ({ProfileFile}); singing with the generic voice");
        }
        var tpath = Path.Combine(voiceDir, "dic", "nlsf.table");
        if (File.Exists(tpath)) cfg.Table = Phrase.ReadTable(tpath);
        return cfg;
    }

    /// <summary>The profile's output level (enunu.profile_level), computed at bank install and
    /// stored in level.json with the profile's hash; 1.0 (and a warning) when missing or stale.</summary>
    static double ReadLevel(string voiceDir, string profilePath, List<string> warnings)
    {
        var lp = Path.Combine(voiceDir, LevelFile);
        if (!File.Exists(lp)) { warnings.Add($"{LevelFile} missing: output level not matched (re-sync the bank)"); return 1.0; }
        try
        {
            using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllText(lp));
            var r = doc.RootElement;
            var hash = Convert.ToHexString(System.Security.Cryptography.SHA1.HashData(File.ReadAllBytes(profilePath))).ToLowerInvariant();
            if (r.GetProperty("profile_sha1").GetString() != hash)
            {
                warnings.Add($"{LevelFile} is for another profile.json: output level not matched (re-sync the bank)");
                return 1.0;
            }
            return r.GetProperty("level").GetDouble();
        }
        catch (Exception e)
        {
            warnings.Add($"{LevelFile}: {e.Message}");
            return 1.0;
        }
    }

    /// <summary>enunu._mini_yaml: two levels of key: value (our own enuconfig.yaml).</summary>
    static (Dictionary<string, string> top, Dictionary<string, string> nlsf) MiniYaml(string text)
    {
        var top = new Dictionary<string, string>();
        var nlsf = new Dictionary<string, string>();
        string? block = null;
        foreach (var line in text.Split('\n'))
        {
            var l = line.TrimEnd('\r');
            if (l.Trim().Length == 0 || l.TrimStart().StartsWith('#')) continue;
            var m = Regex.Match(l, @"^(\s*)([\w-]+):\s*(.*?)\s*$");
            if (!m.Success) continue;
            var (ind, k, v) = (m.Groups[1].Value, m.Groups[2].Value, m.Groups[3].Value);
            v = Regex.Replace(v, @"\s+#.*$", "").Trim('\'', '"');
            if (ind.Length == 0)
            {
                if (v.Length == 0) block = k;
                else { top[k] = v; block = null; }
            }
            else if (block == "nlsf") nlsf[k] = v;
        }
        return (top, nlsf);
    }

    public IReadOnlyDictionary<string, string> VoiceOpts() =>
        Nlsf.Where(kv => VoiceKeys.Contains(kv.Key) && kv.Key != "profile").ToDictionary(kv => kv.Key, kv => kv.Value);

    public double Gain => (Nlsf.TryGetValue("gain", out var g) && double.TryParse(g, NumberStyles.Float, CultureInfo.InvariantCulture, out var gv) ? gv : Phrase.GAIN) * Level;
}

/// <summary>nlsf/enunu.py: OpenUtau phonemes to timed X-SAMPA segments and control frames.</summary>
public static class Phrase
{
    public const double GAIN = 0.5;
    const double CONS_SHARE = 0.6, ONSET_MAX = 0.45, UNIT = 1e7;
    static readonly (double max, double share) OFFGLIDE = (0.12, 0.3);
    const string MORAIC = "N:", N_FINAL = "N\\";

    static readonly Dictionary<string, string[]> ja = Data.StringLists("ja"), arpa = Data.StringLists("arpa");
    static readonly HashSet<string> arpaOnly = arpa.Keys.Except(ja.Keys).ToHashSet();
    static readonly Dictionary<(string, string), string> enAllophones = Data.Root.GetProperty("en_allophones").EnumerateArray()
        .ToDictionary(e => (e[0].GetString()!, e[1].GetString()!), e => e[2].GetString()!);
    static readonly (HashSet<string> group, string sym)[] nPlace = Data.Root.GetProperty("n_place").EnumerateArray()
        .Select(e => (e[0].EnumerateArray().Select(x => x.GetString()!).ToHashSet(), e[1].GetString()!)).ToArray();
    public static readonly HashSet<string> Rests = Data.Root.GetProperty("rests").EnumerateArray().Select(x => x.GetString()!).ToHashSet();
    /// <summary>Rests at the phoneme level: lowercase "r" there is the consonant of ら..ろ.</summary>
    public static readonly HashSet<string> PhonemeRests = Data.Root.GetProperty("phoneme_rests").EnumerateArray().Select(x => x.GetString()!).ToHashSet();
    static readonly Dictionary<string, Dictionary<string, string>> dsdur = Data.Root.GetProperty("dsdur").EnumerateObject()
        .ToDictionary(p => p.Name, p => p.Value.EnumerateObject().ToDictionary(q => q.Name, q => q.Value.GetString()!));
    static readonly Lazy<Dictionary<string, string[]>> kana = new(() => Data.StringLists("kana_table"));

    public static Dictionary<string, string[]> KanaTable => kana.Value;

    public static string GuessLanguage(IEnumerable<string> phonemes, string setting = "auto") =>
        setting is "ja" or "en" ? setting : phonemes.Any(p => arpaOnly.Contains(p.ToLowerInvariant())) ? "en" : "ja";

    static List<string> Syms(VoiceContext vc, IEnumerable<string> seq) =>
        seq.SelectMany(s => Phones.Parse(s, vc.Phone, defaults: false).Select(x => x.sym)).ToList();

    /// <summary>enunu.to_xsampa: one OpenUtau phoneme to X-SAMPA symbols; null for a rest.
    /// Throws ArgumentException for an unknown phoneme.</summary>
    public static List<string>? ToXsampa(VoiceContext vc, string ph, string lang, bool xsampa = false)
    {
        if (xsampa)
        {
            if (Lexicon.XsampaRests.Contains(ph)) return null;
            if (ph == "cl") return new() { ph };
            try { return Syms(vc, new[] { ph }); }
            catch (ArgumentException) { throw new ArgumentException($"unknown phoneme '{ph}'"); }
        }
        if (PhonemeRests.Contains(ph)) return null;
        // the voice's user phoneme table (profile source.phoneme_table.map)
        // overrides the built-in systems; rests and "cl" stay reserved
        var ut = vc.UserTable;
        if (ut != null)
        {
            if (ut.TryGetValue(ph, out var u1) || ut.TryGetValue(ph.ToLowerInvariant(), out u1))
                return Syms(vc, new[] { u1 });
        }
        if (ph.Contains('/'))
        {
            int i = ph.IndexOf('/');
            var (l, s) = (ph[..i], ph[(i + 1)..]);
            if (dsdur.TryGetValue(l, out var t) && t.TryGetValue(s, out var x))
            {
                var xs = x.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries).ToList();
                if (xs.Count == 1 && xs[0] == "cl") return xs;
                if (xs.Count == 1 && xs[0] == "N" && l == "ja") return new() { MORAIC };
                return Syms(vc, xs);
            }
        }
        if (ph == "cl") return new() { ph };
        if (ph == "N") return lang == "ja" ? new() { MORAIC } : Syms(vc, arpa["n"]);
        var table = lang == "en" ? arpa : ja;
        var key = table.ContainsKey(ph) ? ph : ph.ToLowerInvariant();
        if (table.TryGetValue(key, out var hit)) return Syms(vc, hit);
        var other = lang == "en" ? ja : arpa;
        if (other.TryGetValue(ph, out var o)) return Syms(vc, o);
        // ust.lyric_to_phones' fallbacks: a kana / romaji syllable, or an nlsf phone string
        if (kana.Value.TryGetValue(ph, out var k))
        {
            var mapped = k.Where(p => p != "pau").Select(p => ToXsampa(vc, p, "ja")).ToList();
            if (mapped.All(m => m != null)) return mapped.SelectMany(m => m!).ToList();
        }
        try { return Phones.Parse(ph, vc.Phone).Select(x => x.sym).ToList(); }
        catch (ArgumentException) { throw new ArgumentException($"unknown phoneme '{ph}'"); }
    }

    /// <summary>Python's sum(): left to right (LINQ Sum may vectorise).</summary>
    public static double SeqSum(IEnumerable<double> v) { double s = 0; foreach (var x in v) s += x; return s; }

    public static bool IsVowelSym(VoiceContext vc, string s) => vc.TryPhone(s, out var p) && p.Kind == "vowel";
    static double DefaultDur(VoiceContext vc, string s) => vc.TryPhone(s, out var p) ? p.Duration : 0.08;

    static bool IsAffricatePair(VoiceContext vc, string a, string b) =>
        vc.TryPhone(a, out var pa) && vc.TryPhone(b, out var pb) && pa.Kind == "stop" && pb.Kind == "fricative";

    /// <summary>enunu.layout: X-SAMPA symbols spread over [a, b].</summary>
    public static List<Seg> Layout(VoiceContext vc, List<string> syms, double a, double b)
    {
        double span = b - a;
        if (syms.Count == 1) return new() { new Seg(syms[0], a, b) };
        int vi = syms.FindIndex(s => IsVowelSym(vc, s));
        var durs = new List<double>();
        for (int i = 0; i < syms.Count; i++)
        {
            var s = syms[i];
            if (vi >= 0 && i > vi && IsVowelSym(vc, s)) durs.Add(Math.Min(OFFGLIDE.max, OFFGLIDE.share * span));
            else if (i + 1 < syms.Count && IsAffricatePair(vc, s, syms[i + 1])) durs.Add(Phones.AFFRICATE_DUR * Phones.AFFRICATE_STOP_SHARE);
            else if (i > 0 && IsAffricatePair(vc, syms[i - 1], s)) durs.Add(Phones.AFFRICATE_DUR * (1 - Phones.AFFRICATE_STOP_SHARE));
            else durs.Add(DefaultDur(vc, s));
        }
        int hold = vi >= 0 ? vi : syms.Count - 1;
        if (vi < 0 && syms.Count == 2 && IsAffricatePair(vc, syms[0], syms[1]))
        {
            double st = Phones.AFFRICATE_STOP_SHARE * span;
            return new() { new Seg(syms[0], a, a + st), new Seg(syms[1], a + st, b) };
        }
        double fixedSum = 0;
        for (int i = 0; i < durs.Count; i++) if (i != hold) fixedSum += durs[i];
        double limit = CONS_SHARE * span;
        double k = fixedSum > 0 ? Math.Min(1.0, limit / fixedSum) : 1.0;
        for (int i = 0; i < durs.Count; i++) durs[i] *= k;
        double rest = 0;
        for (int i = 0; i < durs.Count; i++) if (i != hold) rest += durs[i];
        durs[hold] = Math.Max(span - rest, 0.0);
        var o = new List<Seg>();
        double t = a;
        for (int i = 0; i < syms.Count; i++) { o.Add(new Seg(syms[i], t, t + durs[i])); t += durs[i]; }
        o[^1].B = b;
        return o;
    }

    /// <summary>enunu.segments: timed X-SAMPA segments (rests '_') from one-phoneme notes.</summary>
    public static (List<Seg> clean, string lang) Segments(VoiceContext vc, IReadOnlyList<PhraseNote> notesIn, double duration,
        string langSetting, Action<string>? warn = null)
    {
        var notes = notesIn.ToList();
        var lang = GuessLanguage(notes.Where(n => !n.Xsampa).Select(n => n.Lyric.Trim()), langSetting);
        var mapped = new List<List<string>?>();
        foreach (var n in notes)
        {
            var ph = n.Lyric.Trim();
            List<string>? x;
            try { x = ToXsampa(vc, ph, lang, n.Xsampa); }
            catch (ArgumentException) { warn?.Invoke($"unknown phoneme '{ph}', sung as a rest"); x = null; }
            mapped.Add(x);
        }
        static bool Truthy(List<string>? x) => x is { Count: > 0 };
        for (int i = 0; i + 1 < mapped.Count; i++)
        {
            var (x, y) = (mapped[i], mapped[i + 1]);
            bool en = !notes[i].Xsampa && (lang == "en" || notes[i].Lyric.Trim().StartsWith("en/", StringComparison.Ordinal));
            if (en && Truthy(x) && Truthy(y) && x!.Count == 1 && y![0] != "cl")
                mapped[i] = new() { enAllophones.TryGetValue((x[0], y[0]), out var al) ? al : x[0] };
        }
        var segs = new List<Seg>();
        for (int i = 0; i < notes.Count; i++)
        {
            var n = notes[i];
            var x = mapped[i];
            double a = n.Start, b = n.End;
            if (b - a <= 0) continue;
            if (x == null) { segs.Add(new Seg("_", a, b)); continue; }
            int ni = -1;
            for (int j = i + 1; j < mapped.Count; j++) if (Truthy(mapped[j])) { ni = j; break; }
            var nxt = ni >= 0 ? mapped[ni] : null;
            string? nxtSym = nxt?[0];
            if (x.Count == 1 && x[0] == "cl")
            {
                if (nxt != null && nxtSym is not ("cl" or MORAIC) && !IsVowelSym(vc, nxtSym!) && ni == i + 1)
                {
                    mapped[i + 1] = nxt.ToList();
                    notes[i + 1] = notes[i + 1] with { Start = a };
                    continue;
                }
                x = new() { "?" };
            }
            if (x.Count == 1 && x[0] == MORAIC)
            {
                string sym = N_FINAL;
                foreach (var (g, s) in nPlace)
                    if (nxtSym != null && g.Contains(nxtSym)) { sym = s; break; }
                x = new() { sym };
            }
            segs.AddRange(Layout(vc, x, a, b));
        }
        var clean = new List<Seg>();
        foreach (var sg in segs)
        {
            double a = clean.Count > 0 ? clean[^1].B : sg.A;
            if (sg.B - a > 1e-4) clean.Add(new Seg(sg.Sym, a, sg.B));
        }
        if (clean.Count == 0 || clean[0].A > 0) clean.Insert(0, new Seg("_", 0.0, clean.Count > 0 ? clean[0].A : duration));
        return (clean, lang);
    }

    /// <summary>enunu.note_f0: the notes' pitch per frame, raised-cosine glides, 0 in rests.</summary>
    public static double[] NoteF0(IReadOnlyList<PhraseNote> notes, double duration, double framePeriod, double port = 0.07)
    {
        int n = (int)Math.Ceiling(duration * 1000 / framePeriod) + 1;
        var t = new double[n];
        for (int i = 0; i < n; i++) t[i] = i * framePeriod / 1000;
        var f0 = new double[n];
        var sung = notes.Where(x => !PhonemeRests.Contains(x.Lyric.Trim())).ToList();
        if (sung.Count == 0) return f0;
        var lf = new double[n];
        Array.Fill(lf, (double)sung[0].Tone);
        for (int k = 0; k + 1 < sung.Count; k++)
        {
            var (a, b) = (sung[k], sung[k + 1]);
            for (int i = 0; i < n; i++)
            {
                double x = Math.Clamp((t[i] - (b.Start - port / 2)) / port, 0, 1);
                lf[i] += (b.Tone - a.Tone) * (0.5 - 0.5 * Math.Cos(Math.PI * x));
            }
        }
        for (int i = 0; i < n; i++)
            if (sung.Any(x => t[i] >= x.Start && t[i] < x.End)) f0[i] = 440.0 * Math.Pow(2, (lf[i] - 69) / 12);
        return f0;
    }

    /// <summary>enunu.pitch_frames: an editor pitch track (Hz at framePeriod; null: the notes')
    /// at the control frames tf; unvoiced frames hold the nearest pitch.</summary>
    public static double[] PitchFrames(double[]? f0, IReadOnlyList<PhraseNote> notes, double duration, double framePeriod, double[] tf)
    {
        f0 ??= NoteF0(notes, duration, framePeriod);
        var ok = Enumerable.Range(0, f0.Length).Where(i => f0[i] > 20).ToArray();
        if (ok.Length == 0)
        {
            f0 = NoteF0(notes, duration, framePeriod);
            ok = Enumerable.Range(0, f0.Length).Where(i => f0[i] > 20).ToArray();
            if (ok.Length == 0) { var c = new double[tf.Length]; Array.Fill(c, 220.0); return c; }
        }
        var tt = ok.Select(i => i * framePeriod / 1000).ToArray();
        var lv = ok.Select(i => Math.Log2(f0[i])).ToArray();
        return tf.Select(t => Math.Pow(2, Np.Interp(t, tt, lv))).ToArray();
    }

    /// <summary>The control frames of one phrase (enunu.phrase_controls).</summary>
    public sealed class Result
    {
        public required Controls Ctrl;
        public required VoiceSettings Voice;
        public required int Frames;
        public required long Seed;
        public required double Gain;
        public required List<Seg> Segments, Tuned;
        public required double[] Tf, F0;
    }

    public static Result Controls(BankConfig cfg, IReadOnlyList<PhraseNote> notes, double duration, double[]? editorF0,
        long seed = 0, Action<string>? warn = null)
    {
        var vc = new VoiceContext(cfg.Profile);
        var (clean, _) = Segments(vc, notes, duration, cfg.Nlsf.GetValueOrDefault("language") ?? "auto", warn);
        duration = Math.Max(clean[^1].B, duration);
        clean[^1].B = duration;
        int nf = (int)Math.Ceiling(duration * K.FRAME_RATE);
        var tf = new double[nf];
        for (int i = 0; i < nf; i++) tf[i] = i / K.FRAME_RATE;
        var f0 = PitchFrames(editorF0, notes, duration, cfg.FramePeriod, tf);
        var segs = clean.Select(s => new Seg(s.Sym, s.A, s.B)).ToList();
        var (ctrl, voice, tuned) = Score.SegmentControls(vc, clean, tf, f0, cfg.VoiceOpts());
        long sd = cfg.Nlsf.TryGetValue("seed", out var ss) && long.TryParse(ss, out var sv) ? sv : seed;
        return new Result { Ctrl = ctrl, Voice = voice, Frames = nf, Seed = sd, Gain = cfg.Gain, Segments = segs, Tuned = tuned, Tf = tf, F0 = f0 };
    }

    /// <summary>Render a phrase: control frames, expression curves (curves: frame times in s ->
    /// per-frame values by abbreviation, see Curves), the Voice, gain and the output limiter
    /// (enunu.render_ust). Returns float samples at FS_OUT, at least duration long.</summary>
    public static float[] Render(BankConfig cfg, IReadOnlyList<PhraseNote> notes, double duration, double[]? editorF0,
        long seed = 0, Action<string>? warn = null, CancellationToken cancel = default,
        Func<double[], IReadOnlyDictionary<string, double[]>>? curves = null)
    {
        var r = Controls(cfg, notes, duration, editorF0, seed, warn);
        if (curves != null) Curves.Apply(r.Ctrl, curves(r.Tf), r.Voice.Pharynx, r.Voice);   // expression curves
        cancel.ThrowIfCancellationRequested();
        var voice = new Voice(r.Voice.ToOptions(r.Seed));
        var audio = voice.Process(r.Ctrl, r.Frames);
        for (int i = 0; i < audio.Length; i++) audio[i] *= r.Gain;
        audio = Limiter.Limit(audio);
        int n = (int)Math.Round(duration * K.FS_OUT);
        var o = new float[Math.Max(n, audio.Length)];
        for (int i = 0; i < audio.Length; i++) o[i] = (float)audio[i];
        return o;
    }

    // ---- the timing command (ENUNU phonemizer) ------------------------------------------

    public static Dictionary<string, string[]> ReadTable(string path)
    {
        var t = new Dictionary<string, string[]>();
        foreach (var line in File.ReadLines(path, Encoding.UTF8))
        {
            var parts = line.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length > 0 && !line.TrimStart().StartsWith('#')) t[parts[0]] = parts[1..];
        }
        return t;
    }

    /// <summary>enunu.lyric_phonemes.</summary>
    public static List<string> LyricPhonemes(string lyric, Dictionary<string, string[]> table)
    {
        var text = lyric.Trim();
        if (text.Length == 0 || Rests.Contains(text)) return new();
        if (table.TryGetValue(text, out var hit)) return hit.Where(p => p != "pau").ToList();
        var o = new List<string>();
        foreach (var part in text.Replace("っ", " っ ").Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries))
        {
            if (table.TryGetValue(part, out var h)) o.AddRange(h.Where(p => p != "pau"));
            else o.Add(part);
        }
        return o;
    }

    static bool IsVowelPhoneme(VoiceContext vc, string p, string lang)
    {
        try { var x = ToXsampa(vc, p, lang); return x is { Count: > 0 } && x.Any(s => IsVowelSym(vc, s)); }
        catch (ArgumentException) { return false; }
    }

    static double DefaultDurSeq(VoiceContext vc, List<string>? x)
    {
        if (x == null || x.Count == 0) return 0.08;
        if (x.Count == 1 && x[0] == "cl") return 0.06;
        if (x.Count == 1 && x[0] == MORAIC) return 0.08;
        return SeqSum(x.Select(s => DefaultDur(vc, s)));
    }

    static double PhoneLen(VoiceContext vc, string p, string lang)
    {
        try { return DefaultDurSeq(vc, ToXsampa(vc, p, lang)); }
        catch (ArgumentException) { return 0.08; }
    }

    /// <summary>enunu.cmd_timing: score.lab and timing.lab rows (start, end, phoneme) in
    /// HTK units for a timing UST's notes (lyrics in the bank's table).</summary>
    public static (List<(long a, long b, string p)> score, List<(long a, long b, string p)> timing) Timing(
        IReadOnlyList<PhraseNote> notes, Dictionary<string, string[]> table, string langSetting)
    {
        var vc = new VoiceContext(null);
        var per = notes.Select(n => LyricPhonemes(n.Lyric, table)).ToList();
        var lang = GuessLanguage(per.SelectMany(p => p), langSetting);
        var score = new List<(double, double, string)>();
        var timing = new List<double[]>();
        var names = new List<string>();
        double prevStart = 0.0;
        for (int i = 0; i < notes.Count; i++)
        {
            var (n, ps) = (notes[i], per[i]);
            double s = n.Start, e = n.End;
            if (ps.Count == 0)
            {
                score.Add((s, e, "pau"));
                timing.Add(new[] { s, e }); names.Add("pau");
                prevStart = s;
                continue;
            }
            foreach (var p in ps) score.Add((s, e, p));
            int vi = ps.FindIndex(p => IsVowelPhoneme(vc, p, lang));
            if (vi < 0) vi = ps.Count - 1;
            var onset = ps.Take(vi).ToList();
            double dOn = SeqSum(onset.Select(p => PhoneLen(vc, p, lang)));
            double floor = timing.Count > 0 ? timing[^1][0] + 0.01 : 0.0;
            double onStart = new[] { s - dOn, s - ONSET_MAX * (s - prevStart), floor, 0.0 }.Max();
            double k = dOn > 0 ? (s - onStart) / dOn : 1.0;
            double t = onStart;
            foreach (var p in onset)
            {
                double d = PhoneLen(vc, p, lang) * k;
                timing.Add(new[] { t, t + d }); names.Add(p);
                t += d;
            }
            var rest = ps.Skip(vi).ToList();
            double L = e - s;
            var cons = rest.Select((p, j) => j > 0 && !IsVowelPhoneme(vc, p, lang) ? PhoneLen(vc, p, lang) : 0.0).ToList();
            double cs = SeqSum(cons);
            double kk = cs > 0 ? Math.Min(1.0, CONS_SHARE * L / cs) : 1.0;
            cons = cons.Select(c => c * kk).ToList();
            int nv = cons.Count(c => c == 0.0);
            double share = (L - SeqSum(cons)) / Math.Max(nv, 1);
            t = s;
            for (int j = 0; j < rest.Count; j++)
            {
                double d = cons[j] > 0 ? cons[j] : share;
                timing.Add(new[] { t, t + d }); names.Add(rest[j]);
                t += d;
            }
            prevStart = s;
        }
        for (int i = 0; i + 1 < timing.Count; i++) timing[i][1] = timing[i + 1][0];
        long U(double x) => (long)Math.Round(x * UNIT, MidpointRounding.ToEven);
        return (score.Select(r => (U(r.Item1), U(r.Item2), r.Item3)).ToList(),
                timing.Select((r, i) => (U(r[0]), U(r[1]), names[i])).ToList());
    }
}
