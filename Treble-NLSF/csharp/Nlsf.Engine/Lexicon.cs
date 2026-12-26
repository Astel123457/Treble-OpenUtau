using System.Text.RegularExpressions;

namespace Nlsf;

/// <summary>
/// Lyrics to X-SAMPA for Treble's own phonemizers, X-SAMPA validation, and the placement of
/// a note's phones in time (the bridge's timing command, on X-SAMPA). The phonemes these
/// produce are the engine's own symbols; "cl" marks a geminate (the next closure is held).
/// </summary>
public static class Lexicon
{
    public const string Geminate = "cl";
    const double CONS_SHARE = 0.6, ONSET_MAX = 0.45, OFFGLIDE_MAX = 0.12, OFFGLIDE_SHARE = 0.3, DEFAULT_DUR = 0.08;

    static readonly Dictionary<string, string[]> ja = Data.StringLists("ja"), arpa = Data.StringLists("arpa");
    static readonly Lazy<Dictionary<string, string[]>> zh = new(() => Data.StringLists("zh_pinyin"));
    static readonly Lazy<Dictionary<string, string[]>> ko = new(() => Data.StringLists("ko_hangul"));
    static readonly Lazy<Dictionary<string, string[]>> yue = new(() => Data.StringLists("yue_jyutping"));
    static readonly Dictionary<string, Dictionary<string, string>> dsdur = Data.Root.GetProperty("dsdur").EnumerateObject()
        .ToDictionary(p => p.Name, p => p.Value.EnumerateObject().ToDictionary(q => q.Name, q => q.Value.GetString()!));
    static readonly Dictionary<(string, string), string> enAllophones = Data.Root.GetProperty("en_allophones").EnumerateArray()
        .ToDictionary(e => (e[0].GetString()!, e[1].GetString()!), e => e[2].GetString()!);
    static readonly (HashSet<string> group, string sym)[] nPlace = Data.Root.GetProperty("n_place").EnumerateArray()
        .Select(e => (e[0].EnumerateArray().Select(x => x.GetString()!).ToHashSet(), e[1].GetString()!)).ToArray();

    /// <summary>The moraic nasal ん before its place is known (resolved by PlaceMoraic).</summary>
    public const string Moraic = "N:";

    /// <summary>A rest lyric (R, r, pau, ...): the phonemizers sing it as "_".</summary>
    public static bool IsRest(string s) => s == "_" || Phrase.Rests.Contains(s);

    /// <summary>Rests among X-SAMPA phonemes ("R" and "r" there are phones: ʁ and the trill).</summary>
    public static readonly HashSet<string> XsampaRests = new() { "_", "pau", "sil", "SP", "AP" };

    /// <summary>Whether sym is a phone Treble can sing (an X-SAMPA phone with diacritics, an
    /// affricate, "cl"); error says why not.</summary>
    public static bool IsValid(string sym, out string? error)
    {
        error = null;
        if (sym == Geminate || XsampaRests.Contains(sym)) return true;
        if (sym.Any(char.IsWhiteSpace)) { error = $"'{sym}' is more than one phone"; return false; }
        try { Phones.Parse(sym, Phones.Generic); return true; }
        catch (ArgumentException e) { error = e.Message; return false; }
    }

    public static bool IsVowel(string sym)
    {
        try { return Phones.Generic(sym).Kind == "vowel"; }
        catch (ArgumentException) { return false; }
    }

    /// <summary>A phone's default length (s): the engine's own, an affricate's whole length.</summary>
    public static double DefaultDuration(string sym)
    {
        if (sym == Geminate) return 0.06;
        try { return Phrase.SeqSum(Phones.Parse(sym, Phones.Generic).Select(p => p.dur ?? DEFAULT_DUR)); }
        catch (ArgumentException) { return DEFAULT_DUR; }
    }

    static IEnumerable<string> Split(string x) => x.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);

    // ---- languages -----------------------------------------------------------------------

    static readonly Regex pitchSuffix = new(@"[A-G][#b]?\d$");

    /// <summary>Japanese: a kana or romaji syllable (the last one of a VCV-style lyric).
    /// ん comes back as Moraic, っ as "cl". Null when unknown.</summary>
    public static List<string>? Japanese(string lyric)
    {
        var toks = Split(lyric.Trim()).ToArray();
        if (toks.Length == 0) return null;
        var t = pitchSuffix.Replace(toks[^1], "");
        if (!Phrase.KanaTable.TryGetValue(t, out var ph) && !Phrase.KanaTable.TryGetValue(t.ToLowerInvariant(), out ph)) return null;
        var o = new List<string>();
        foreach (var p in ph)
        {
            if (p == "pau") continue;
            if (p == "N") o.Add(Moraic);
            else if (p == "cl") o.Add(Geminate);
            else if (ja.TryGetValue(p, out var x)) o.AddRange(x);
            else return null;
        }
        return o;
    }

    /// <summary>ん's place from the phone after it (n, m, N, J, or uvular at a phrase end).</summary>
    public static string PlaceMoraic(string? next)
    {
        if (next != null)
            foreach (var (g, s) in nPlace)
                if (g.Contains(next) || g.Contains(StripMods(next))) return s;
        return "N\\";
    }

    static string StripMods(string sym) => Phones.Split(sym).b ?? sym;

    /// <summary>English: ARPAbet (OpenUtau's G2P) to X-SAMPA phones, with the allophones the
    /// bridge applies (ɪ before ŋ, æ before nasals). Diphthongs give two vowels: the second is
    /// an offglide. Null when a symbol is unknown.</summary>
    public static List<string>? EnglishFromArpabet(IEnumerable<string> symbols)
    {
        var o = new List<string>();
        foreach (var s in symbols)
        {
            if (!arpa.TryGetValue(s.ToLowerInvariant().TrimEnd('0', '1', '2'), out var x)) return null;
            o.AddRange(x.SelectMany(Split));
        }
        for (int i = 0; i + 1 < o.Count; i++)
            if (enAllophones.TryGetValue((o[i], o[i + 1]), out var al)) o[i] = al;
        return o;
    }

    static List<string>? FromDiffSinger(Dictionary<string, string[]> dict, string key)
    {
        if (!dict.TryGetValue(key, out var toks)) return null;
        var o = new List<string>();
        foreach (var tok in toks)
        {
            int i = tok.IndexOf('/');
            if (i < 0 || !dsdur.TryGetValue(tok[..i], out var t) || !t.TryGetValue(tok[(i + 1)..], out var x)) return null;
            o.AddRange(Split(x));
        }
        return o;
    }

    /// <summary>Mandarin: a pinyin syllable (tone digits ignored).</summary>
    public static List<string>? Mandarin(string pinyin) =>
        FromDiffSinger(zh.Value, Regex.Replace(pinyin.Trim().ToLowerInvariant(), @"[0-5]$", "").Replace("ü", "v"));

    /// <summary>Korean: a hangul syllable.</summary>
    public static List<string>? Korean(string syllable) => FromDiffSinger(ko.Value, syllable.Trim());

    /// <summary>Cantonese: a Jyutping syllable (tone digits ignored).</summary>
    public static List<string>? Cantonese(string jyutping) =>
        FromDiffSinger(yue.Value, Regex.Replace(jyutping.Trim().ToLowerInvariant(), @"[0-9]$", ""));

    /// <summary>Whether the engine has a symbol table for this language (the G2P phonemizers').</summary>
    public static bool HasLanguage(string lang) => dsdur.ContainsKey(lang);

    /// <summary>A language G2P's symbols (as OpenUtau's G2P classes give them) to X-SAMPA, through
    /// the language's table; prefix selects a sub-inventory (German Marzipan: "mz_"). Null when a
    /// symbol is unknown.</summary>
    public static List<string>? FromG2p(string lang, IEnumerable<string> symbols, string prefix = "")
    {
        if (!dsdur.TryGetValue(lang, out var t)) return null;
        var o = new List<string>();
        foreach (var s in symbols)
        {
            if (!t.TryGetValue(prefix + s, out var x)) return null;
            o.AddRange(Split(x));
        }
        return o;
    }

    /// <summary>"lang/symbol" tokens (DiffSinger-style phoneme names) to X-SAMPA; null if unknown.</summary>
    public static List<string>? FromLangToken(string token)
    {
        int i = token.IndexOf('/');
        if (i <= 0 || !dsdur.TryGetValue(token[..i], out var t) || !t.TryGetValue(token[(i + 1)..], out var x)) return null;
        return Split(x).ToList();
    }

    // ---- timing --------------------------------------------------------------------------

    /// <summary>One placed phone: symbol, start (s), and why it is invalid (null if fine).</summary>
    public readonly record struct Placed(string Sym, double Start, string? Error);

    /// <summary>
    /// Place a note group's phones (the bridge's timing command): the consonants before the
    /// first vowel sit before the note (at most ONSET_MAX of the previous note or rest), the
    /// vowel starts on the note, later consonants keep their length (together at most
    /// CONS_SHARE of the note), a vowel right after a vowel is an offglide, and the other vowels
    /// share what is left. With several notes in the group (extenders), each further vowel
    /// starts on its own note. Invalid phones get a default length and keep their error.
    /// Each syllable's phones end where the next syllable's onset begins (and the last
    /// syllable's at <paramref name="codaEnd"/>, the next group's onset): OpenUtau gives every
    /// phoneme the span up to the next phoneme, so an overlap would crush the coda phones.
    /// </summary>
    public static List<Placed> Place(IReadOnlyList<string> syms, IReadOnlyList<double> noteStarts, double end,
        double? prevStart, IReadOnlyList<string?>? errors = null, double? codaEnd = null)
    {
        int n = syms.Count;
        var o = new List<Placed>();
        if (n == 0) return o;
        string? Err(int i) => errors != null && i < errors.Count ? errors[i] : null;
        bool Vowel(int i) => Err(i) == null && IsVowel(syms[i]);
        double Dur(int i) => Err(i) != null ? DEFAULT_DUR : DefaultDuration(syms[i]);
        // nuclei: runs of vowels (the first one starts a syllable, the rest are offglides)
        var nuclei = new List<int>();
        for (int i = 0; i < n; i++) if (Vowel(i) && (i == 0 || !Vowel(i - 1))) nuclei.Add(i);
        if (nuclei.Count == 0) nuclei.Add(n - 1);
        // syllable k covers [from_k, to_k): maximal onset, the coda goes with the last syllable
        int slots = noteStarts.Count;
        var bounds = new List<(int from, int to, int slot)>();
        int used = Math.Min(nuclei.Count, slots);
        for (int k = 0; k < used; k++)
        {
            int from = k == 0 ? 0 : nuclei[k] - Onset(nuclei[k]);
            int to = k + 1 < used ? nuclei[k + 1] - Onset(nuclei[k + 1]) : n;
            bounds.Add((from, to, k));
        }
        int Onset(int nucleus)
        {
            int c = 0;
            for (int i = nucleus - 1; i >= 0 && !Vowel(i); i--) c++;
            return c;
        }
        // each syllable's onset start, so the previous syllable can end there
        var onsetStart = new double[bounds.Count];
        double last = prevStart ?? double.NegativeInfinity;
        for (int k = 0; k < bounds.Count; k++)
        {
            var (from, to, slot) = bounds[k];
            double s = noteStarts[slot];
            int vi = from;
            while (vi < to && !Vowel(vi)) vi++;
            if (vi == to) vi = to - 1;
            double dOn = 0;
            for (int i = from; i < vi; i++) dOn += Dur(i);
            double limit = double.IsNegativeInfinity(last) ? s - dOn : s - ONSET_MAX * (s - last);
            onsetStart[k] = Math.Max(s - dOn, limit);
            last = s;
        }
        for (int k = 0; k < bounds.Count; k++)
        {
            var (from, to, slot) = bounds[k];
            double s = noteStarts[slot];
            double e = slot + 1 < slots && slot + 1 < used ? noteStarts[slot + 1] : end;
            double nextOn = k + 1 < bounds.Count ? onsetStart[k + 1] : codaEnd ?? double.PositiveInfinity;
            if (nextOn > s && nextOn < e) e = nextOn;
            int vi = from;
            while (vi < to && !Vowel(vi)) vi++;
            if (vi == to) vi = to - 1;
            // onset, before the note
            double dOn = 0;
            for (int i = from; i < vi; i++) dOn += Dur(i);
            double onStart = onsetStart[k];
            double k2 = dOn > 0 ? (s - onStart) / dOn : 1.0;
            double t = onStart;
            for (int i = from; i < vi; i++) { o.Add(new Placed(syms[i], t, Err(i))); t += Dur(i) * k2; }
            // the rest: consonants and offglides keep their length, vowels share
            double L = e - s;
            var fixedLen = new double[to - vi];
            for (int i = vi; i < to; i++)
            {
                bool offglide = i > vi && Vowel(i) && Vowel(i - 1);
                fixedLen[i - vi] = i == vi ? 0 : offglide ? Math.Min(OFFGLIDE_MAX, OFFGLIDE_SHARE * L) : Vowel(i) ? 0 : Dur(i);
            }
            double fs = Phrase.SeqSum(fixedLen);
            double kk = fs > 0 ? Math.Min(1.0, CONS_SHARE * L / fs) : 1.0;
            int nv = fixedLen.Count(x => x == 0);
            double share = (L - fs * kk) / Math.Max(nv, 1);
            t = s;
            for (int i = vi; i < to; i++)
            {
                o.Add(new Placed(syms[i], t, Err(i)));
                double f = fixedLen[i - vi] * kk;
                t += f > 0 ? f : share;
            }
        }
        return o;
    }

    /// <summary>Where a group's onset starts before its note: its leading consonants, taking
    /// at most ONSET_MAX of the way back to prevStart (the same rule Place applies). The
    /// phonemizer passes this as Place's codaEnd for the previous group, so a note's codas
    /// end where the next onset begins and the two never overlap.</summary>
    public static double OnsetStart(IReadOnlyList<string> syms, double s, double prevStart)
    {
        double dOn = 0;
        foreach (var sym in syms)
        {
            if (IsVowel(sym)) break;
            dOn += DefaultDuration(sym);
        }
        return double.IsNegativeInfinity(prevStart) ? s - dOn : s - Math.Min(dOn, ONSET_MAX * (s - prevStart));
    }
}
