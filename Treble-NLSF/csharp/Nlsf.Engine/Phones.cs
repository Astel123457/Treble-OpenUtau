using System.Text.Json;
using System.Text.RegularExpressions;

namespace Nlsf;

/// <summary>A constriction: centre (cm above the glottis), target area (cm^2), length (cm).</summary>
public readonly record struct Constriction(double Centre, double Area, double Length);

/// <summary>phonemes.Phone. A record, so <c>with</c> plays dataclasses.replace.</summary>
public sealed record Phone
{
    public string Kind { get; init; } = "vowel";
    public Constriction[] Constrictions { get; init; } = Array.Empty<Constriction>();
    public bool Voiced { get; init; } = true;
    public double Velum { get; init; }
    public string? Vowel { get; init; }
    public double Duration { get; init; } = 0.1;
    public double Noise { get; init; } = 1.0;
    public string? Target { get; init; }
    public double? Release { get; init; }
    public double? Abduct { get; init; }
    public double? Vot { get; init; }
    public double AdductDelta { get; init; }
    public double LungMult { get; init; } = 1.0;
    public double Asp { get; init; } = 1.0;
    public double Trill { get; init; }
    public bool NasalRelease { get; init; }
    public double Expand { get; init; } = 1.0;
    public (string vowel, double weight)? Body { get; init; }
    public double Lateral { get; init; }

    /// <summary>phonemes.primary: index of the narrowest constriction (first on ties), -1 if none.</summary>
    public int Primary
    {
        get
        {
            if (Constrictions.Length == 0) return -1;
            int best = 0;
            for (int i = 1; i < Constrictions.Length; i++)
                if (Constrictions[i].Area < Constrictions[best].Area) best = i;
            return best;
        }
    }
}

/// <summary>A voice profile's fit of one consonant (vowels.PROFILE_CONS entry).</summary>
public sealed class ConsonantFit
{
    public double? Shift, Noise, Vot, Area, Velum, Lateral;

    public static ConsonantFit FromJson(JsonElement e)
    {
        double? D(string k) => e.TryGetProperty(k, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetDouble() : null;
        return new ConsonantFit { Shift = D("shift"), Noise = D("noise"), Vot = D("vot"), Area = D("area"), Velum = D("velum"), Lateral = D("lateral") };
    }
}

/// <summary>The phone inventory (nlsf/phonemes.py): base phones, X-SAMPA diacritics applied
/// on demand, and a voice profile's consonant fit on top.</summary>
public static class Phones
{
    public const double LIPS = 17.2, LABIODENT = 17.0, DENTAL = 16.4, ALVEOLAR = 15.6;
    public const double POSTALV = 14.6, RETRO = 14.9, ALVPAL = 14.0, PALATAL = 13.2;
    public const double VELAR = 11.5, UVULAR = 9.6, PHARYNX = 6.0;
    public const double NASAL_VOWEL = 0.45, LONG = 1.7;
    public const double AFFRICATE_DUR = 0.12, AFFRICATE_STOP_SHARE = 0.35;

    static readonly object locker = new();
    static readonly Dictionary<string, Phone> phones;          // PHONES, with derived phones cached
    public static readonly Dictionary<string, string[]> Affricates;
    static readonly Dictionary<string, string> unsupported, phoneMods, shapeMods;
    static readonly string[] mods, ignored;

    static Phones()
    {
        var root = Data.Root;
        phones = new();
        foreach (var p in root.GetProperty("phones").EnumerateObject()) phones[p.Name] = Read(p.Value);
        Affricates = Data.StringLists("affricates");
        unsupported = Data.Strings("unsupported");
        phoneMods = Data.Strings("phone_mods");
        shapeMods = Data.Strings("shape_mods");
        mods = phoneMods.Keys.Union(shapeMods.Keys).OrderByDescending(m => m.Length).ToArray();
        ignored = root.GetProperty("ignored").EnumerateArray().Select(x => x.GetString()!).ToArray();
    }

    /// <summary>The base phones and affricates (before diacritics), for phoneme suggestions.</summary>
    public static readonly string[] Inventory = Data.Root.GetProperty("phones").EnumerateObject().Select(p => p.Name)
        .Concat(Data.Root.GetProperty("affricates").EnumerateObject().Select(p => p.Name)).ToArray();

    public static IReadOnlyDictionary<string, string> ShapeMods => shapeMods;
    public static string[] Mods => mods;

    static Phone Read(JsonElement e)
    {
        double? N(string k) => e.GetProperty(k).ValueKind == JsonValueKind.Null ? null : e.GetProperty(k).GetDouble();
        string? S(string k) => e.GetProperty(k).ValueKind == JsonValueKind.Null ? null : e.GetProperty(k).GetString();
        (string, double)? body = null;
        if (e.GetProperty("body").ValueKind == JsonValueKind.Array)
        {
            var b = e.GetProperty("body");
            body = (b[0].GetString()!, b[1].GetDouble());
        }
        return new Phone
        {
            Kind = e.GetProperty("kind").GetString()!,
            Constrictions = e.GetProperty("constrictions").EnumerateArray()
                .Select(c => new Constriction(c[0].GetDouble(), c[1].GetDouble(), c[2].GetDouble())).ToArray(),
            Voiced = e.GetProperty("voiced").GetBoolean(),
            Velum = e.GetProperty("velum").GetDouble(),
            Vowel = S("vowel"),
            Duration = e.GetProperty("duration").GetDouble(),
            Noise = e.GetProperty("noise").GetDouble(),
            Target = S("target"),
            Release = N("release"),
            Abduct = N("abduct"),
            Vot = N("vot"),
            AdductDelta = e.GetProperty("adduct_delta").GetDouble(),
            LungMult = e.GetProperty("lung_mult").GetDouble(),
            Asp = e.GetProperty("asp").GetDouble(),
            Trill = e.GetProperty("trill").GetDouble(),
            NasalRelease = e.GetProperty("nasal_release").GetBoolean(),
            Expand = e.GetProperty("expand").GetDouble(),
            Body = body,
            Lateral = e.GetProperty("lateral").GetDouble(),
        };
    }

    static string StripStress(string s) => s.TrimStart('"', '%', '\'');

    /// <summary>phonemes._split: the longest known base symbol, then its diacritics; (null, null) if none.</summary>
    public static (string? b, List<string>? mods) Split(string sym)
    {
        lock (locker)
        {
            for (int n = sym.Length; n > 0; n--)
            {
                var b = sym[..n];
                if (!(phones.ContainsKey(b) || Data.VowelTable.ContainsKey(b) || Affricates.ContainsKey(b))) continue;
                var rest = sym[n..];
                List<string>? ms = new();
                while (rest.Length > 0)
                {
                    var m = mods.FirstOrDefault(x => rest.StartsWith(x, StringComparison.Ordinal));
                    if (m != null)
                    {
                        // a blend diacritic may carry a strength digit ('a_o3')
                        int k = m.Length;
                        if ((m == "_o" || m == "_r") && rest.Length > k && char.IsDigit(rest[k]) && rest[k] != '0') k++;
                        ms.Add(rest[..k]);
                        rest = rest[k..];
                        continue;
                    }
                    var t = ignored.FirstOrDefault(x => rest.StartsWith(x, StringComparison.Ordinal));
                    if (t != null) { rest = rest[t.Length..]; continue; }
                    ms = null;
                    break;
                }
                if (ms != null) return (b, ms);
            }
            return (null, null);
        }
    }

    /// <summary>phonemes._phone: the generic phone of a symbol (no profile). Throws
    /// ArgumentException for an unknown symbol, as Python raises ValueError.</summary>
    public static Phone Generic(string sym)
    {
        lock (locker)
        {
            if (phones.TryGetValue(sym, out var ph)) return ph;
            var clean = StripStress(sym);
            if (clean != sym)
            {
                ph = Generic(clean);
                phones[sym] = ph;
                return ph;
            }
            if (unsupported.TryGetValue(sym, out var ipa))
                throw new ArgumentException($"'{sym}' ({ipa}) is a click; clicks need a velaric airstream, which this model does not have");
            var (b, ms) = Split(sym);
            if (b == null || ms == null || Affricates.ContainsKey(b)) throw new ArgumentException($"unknown phone '{sym}'");
            ph = phones.TryGetValue(b, out var bp) ? bp : new Phone { Kind = "vowel", Vowel = b, Duration = 0.16 };
            // a blend diacritic's strength digit stays: vowels.area reads it
            static string modBase(string m) => m.Length == 3 && (m.StartsWith("_o") || m.StartsWith("_r")) && char.IsDigit(m[2]) ? m[..2] : m;
            var shape = ms.Where(m => shapeMods.ContainsKey(modBase(m)) && (ph.Kind == "vowel" || m == "`")).ToList();
            if (ph.Kind == "vowel" && shape.Count > 0) ph = ph with { Vowel = ph.Vowel + string.Concat(shape) };
            foreach (var m in ms)
            {
                if (ph.Kind == "vowel" && shapeMods.ContainsKey(modBase(m))) continue;
                if (m == "`" && ph.Kind != "vowel")
                {
                    ph = ph with { Constrictions = ph.Constrictions.Append(new Constriction(RETRO, 0.5, 1.0)).ToArray() };
                    continue;
                }
                ph = Apply(ph, m);
            }
            phones[sym] = ph;
            return ph;
        }
    }

    static Constriction[] Shift(Constriction[] c, double dx) => c.Select(x => x with { Centre = x.Centre + dx }).ToArray();
    static Constriction[] Plus(Phone ph, double c, double a, double l) => ph.Constrictions.Append(new Constriction(c, a, l)).ToArray();

    /// <summary>phonemes._apply: one diacritic.</summary>
    static Phone Apply(Phone ph, string mod)
    {
        if (!phoneMods.TryGetValue(mod, out var how)) return ph;
        var cons = ph.Constrictions;
        switch (how)
        {
            case "voiceless":
                if (ph.Kind is "vowel" or "nasal" or "approx" or "tap" or "trill")
                    return ph with { Voiced = false, Abduct = 0.3, Asp = 2.5 };
                return ph with { Voiced = false, Abduct = ph.Abduct is double ab && ab != 0 ? ab : (ph.Kind == "stop" ? 0.14 : null) };
            case "voiced": return ph with { Voiced = true, Abduct = null };
            case "aspirated": return ph with { Abduct = 0.25, Vot = 0.065, Duration = Math.Max(ph.Duration, 0.045 + 0.065) };
            case "labialised": return ph with { Constrictions = Plus(ph, 17.35, 0.5, 0.3) };
            case "palatalised": return ph with { Constrictions = Plus(ph, PALATAL, 0.45, 3.0) };
            case "velarised": return ph with { Constrictions = Plus(ph, VELAR, 0.7, 2.5) };
            case "pharyngealised": return ph with { Constrictions = Plus(ph, PHARYNX, 0.6, 2.5) };
            case "nasalised": return ph with { Velum = Math.Max(ph.Velum, NASAL_VOWEL) };
            case "nasal release": return ph with { NasalRelease = true, Noise = ph.Noise * 0.3 };
            case "lateral release": return ph with { Noise = ph.Noise * 0.4, Release = 0.03 };
            case "unreleased": return ph with { Noise = 0.0, Release = 0.09, Vot = 0.0 };
            case "breathy voice": return ph with { AdductDelta = ph.AdductDelta + 0.06, Asp = ph.Asp * 3.0 };
            case "creaky voice": return ph with { AdductDelta = ph.AdductDelta - 0.035, LungMult = ph.LungMult * 0.75 };
            case "syllabic": return ph with { Duration = Math.Max(ph.Duration * 1.8, 0.14) };
            case "non-syllabic": return ph with { Duration = ph.Duration * 0.5 };
            case "extra short": return ph with { Duration = ph.Duration * 0.5 };
            case "half long": return ph with { Duration = ph.Duration * 1.3 };
            case "long": return ph with { Duration = ph.Duration * LONG };
            case "dental":
                return ph with { Constrictions = cons.Select(x => x with { Centre = Math.Abs(x.Centre - ALVEOLAR) < 1.2 ? DENTAL : x.Centre }).ToArray() };
            case "apical": return ph with { Constrictions = Shift(cons, 0.3) };
            case "laminal": return ph with { Constrictions = Shift(cons, -0.3) };
            case "linguolabial":
                return ph with { Constrictions = cons.Select(x => x with { Centre = x.Centre > 14 ? 16.9 : x.Centre }).ToArray() };
            case "advanced": return ph with { Constrictions = Shift(cons, 0.6) };
            case "retracted": return ph with { Constrictions = Shift(cons, -0.6) };
            case "more rounded": return ph with { Constrictions = Plus(ph, LIPS, 0.4, 1.0) };
            case "less rounded":
                return ph with
                {
                    Constrictions = cons.Select(x => x with { Area = x.Area * (x.Centre > 16.5 ? 2.0 : 1.0) }).ToArray(),
                    Target = ph.Target is "u" or "y" ? null : ph.Target,
                };
            case "ejective": return ph with { Voiced = false, AdductDelta = -0.25, Abduct = 0.0, Noise = ph.Noise * 2, Vot = 0.06 };
            case "implosive": return ph with { Voiced = true, Expand = 3.0, Noise = ph.Noise * 0.5 };
        }
        throw new ArgumentException($"diacritic '{mod}' not handled");
    }

    /// <summary>phonemes._cons_base: the longest key sym starts with when the rest is only diacritics.</summary>
    public static string? ConsBase(string sym, IEnumerable<string> keys)
    {
        foreach (var k in keys.OrderByDescending(k => k.Length))
        {
            if (!sym.StartsWith(k, StringComparison.Ordinal)) continue;
            var rest = sym[k.Length..];
            while (rest.Length > 0)
            {
                var m = mods.FirstOrDefault(x => rest.StartsWith(x, StringComparison.Ordinal));
                if (m == null) break;
                rest = rest[m.Length..];
            }
            if (rest.Length == 0) return k;
        }
        return null;
    }

    /// <summary>phonemes.adjust: a consonant fit applied to a phone.</summary>
    public static Phone Adjust(Phone ph, ConsonantFit adj, bool keepVot)
    {
        var cons = (Constriction[])ph.Constrictions.Clone();
        int i = ph.Primary;
        if (i >= 0 && adj.Shift is double sh && sh != 0)
            cons[i] = cons[i] with { Centre = Math.Min(Math.Max(cons[i].Centre + sh, 2.0), 17.4) };
        if (i >= 0 && adj.Area is double ar && ar != 1.0)
            cons[i] = cons[i] with { Area = Math.Clamp(cons[i].Area * ar, 0.0, 4.0) };
        var r = ph with { Constrictions = cons, Noise = ph.Noise * (adj.Noise ?? 1.0) };
        if (adj.Lateral is double la && la != 1.0 && ph.Lateral != 0) r = r with { Lateral = Math.Clamp(ph.Lateral * la, 0.0, 3.0) };
        if (adj.Velum is double ve && ve != 1.0 && ph.Velum != 0) r = r with { Velum = Math.Clamp(ph.Velum * ve, 0.0, 1.5) };
        if (keepVot && adj.Vot is double vot && ph.Kind == "stop" && !ph.Voiced) r = r with { Vot = vot };
        return r;
    }

    static readonly Regex token = new(@"^(.+?)(?::(\d+(?:\.\d+)?))?$", RegexOptions.CultureInvariant);

    /// <summary>phonemes.parse: 'a:200 m a' -> (symbol, seconds) with affricates expanded;
    /// with defaults false a phone without an explicit duration gets null.</summary>
    public static List<(string sym, double? dur)> Parse(string text, Func<string, Phone> phone, bool defaults = true)
    {
        var o = new List<(string, double?)>();
        foreach (var tok in text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries))
        {
            var m = token.Match(tok);
            string sym = m.Groups[1].Value;
            string? ms = m.Groups[2].Success ? m.Groups[2].Value : null;
            var (b, mds) = Split(StripStress(sym));
            if (b != null && Affricates.TryGetValue(b, out var halves))
            {
                double dur = ms != null ? double.Parse(ms, System.Globalization.CultureInfo.InvariantCulture) / 1000 : AFFRICATE_DUR;
                var suffix = string.Concat(mds ?? new List<string>());
                o.Add((halves[0] + suffix, dur * AFFRICATE_STOP_SHARE));
                o.Add((halves[1] + suffix, dur * (1 - AFFRICATE_STOP_SHARE)));
                phone(halves[0] + suffix);
                phone(halves[1] + suffix);
                continue;
            }
            var ph = phone(sym);
            o.Add((sym, ms != null ? double.Parse(ms, System.Globalization.CultureInfo.InvariantCulture) / 1000 : (defaults ? ph.Duration : null)));
        }
        return o;
    }
}
