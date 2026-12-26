using System.Reflection;
using System.Text.Json;

namespace Nlsf;

/// <summary>The static tables of the control layer (Data/nlsf_data.json, written by
/// tools/cs_data.py): phone inventory, vowel table and shapes, vowel chart
/// triangulations, phoneme maps, kana table and DiffSinger tables.</summary>
public static class Data
{
    static readonly Lazy<JsonDocument> doc = new(() =>
    {
        using var s = Assembly.GetExecutingAssembly().GetManifestResourceStream("nlsf_data.json")
            ?? throw new InvalidOperationException("nlsf_data.json resource missing");
        return JsonDocument.Parse(s);
    });

    public static JsonElement Root => doc.Value.RootElement;

    public sealed record VowelRow(string Ipa, double Height, double Back, bool Rounded);

    public sealed class ChartTri
    {
        public required string[] Syms;
        public required double[][] Points;
        public required int[][] Simplices;
        public required double[][][] Transform;
        public required double[][] LogArea;
    }

    static readonly Lazy<(string[] order, Dictionary<string, VowelRow> rows)> vowelTable = new(() =>
    {
        var order = new List<string>();
        var rows = new Dictionary<string, VowelRow>();
        foreach (var p in Root.GetProperty("vowel_table").EnumerateObject())
        {
            order.Add(p.Name);
            var v = p.Value;
            rows[p.Name] = new VowelRow(v.GetProperty("ipa").GetString()!, v.GetProperty("height").GetDouble(),
                v.GetProperty("back").GetDouble(), v.GetProperty("rounded").GetBoolean());
        }
        return (order.ToArray(), rows);
    });

    /// <summary>X-SAMPA vowels in vowels.TABLE order.</summary>
    public static string[] VowelOrder => vowelTable.Value.order;
    public static IReadOnlyDictionary<string, VowelRow> VowelTable => vowelTable.Value.rows;

    static readonly Lazy<Dictionary<string, VowelParams>> vowelParams = new(() =>
        Root.GetProperty("vowel_params").EnumerateObject()
            .ToDictionary(p => p.Name, p => VowelParams.FromJson(p.Value)));

    /// <summary>Fitted generic tube parameters per vowel (nlsf/data/vowels.json).</summary>
    public static IReadOnlyDictionary<string, VowelParams> GenericVowels => vowelParams.Value;

    static ChartTri ReadTri(JsonElement e) => new()
    {
        Syms = e.GetProperty("syms").EnumerateArray().Select(x => x.GetString()!).ToArray(),
        Points = Rows(e.GetProperty("points")),
        Simplices = e.GetProperty("simplices").EnumerateArray()
            .Select(r => r.EnumerateArray().Select(x => x.GetInt32()).ToArray()).ToArray(),
        Transform = e.GetProperty("transform").EnumerateArray().Select(Rows).ToArray(),
        LogArea = Rows(e.GetProperty("log_area")),
    };

    static double[][] Rows(JsonElement e) =>
        e.EnumerateArray().Select(r => r.EnumerateArray().Select(x => x.GetDouble()).ToArray()).ToArray();

    static readonly Lazy<ChartTri[]> tris = new(() => new[]
    {
        ReadTri(Root.GetProperty("chart_tri").GetProperty("unrounded")),
        ReadTri(Root.GetProperty("chart_tri").GetProperty("rounded")),
    });

    public static ChartTri Tri(bool rounded) => tris.Value[rounded ? 1 : 0];

    public static Dictionary<string, string[]> StringLists(string key) =>
        Root.GetProperty(key).EnumerateObject().ToDictionary(p => p.Name,
            p => p.Value.EnumerateArray().Select(x => x.GetString()!).ToArray());

    public static Dictionary<string, string> Strings(string key) =>
        Root.GetProperty(key).EnumerateObject().ToDictionary(p => p.Name, p => p.Value.GetString()!);
}

/// <summary>A vowel's shape parameters: the 8 tube parameters, or a vowel chart
/// position (front, open, round), as in vowels.shape.</summary>
public sealed class VowelParams
{
    public static readonly string[] ChartKeys = { "front", "open", "round" };
    public static readonly (string name, double lo, double hi)[] Tube =
    {
        ("pharynx", 0.15, 9.0), ("centre", 5.0, 16.5), ("constriction", 0.2, 6.0),
        ("width", 2.0, 14.0), ("base", 0.8, 16.0), ("lips", 0.15, 12.0),
        ("lip_len", 0.8, 2.5), ("pharynx_end", 4.5, 11.0),
    };

    public readonly Dictionary<string, double> Values = new();
    public bool IsChart => Values.ContainsKey("front");
    public double this[string k] => Values[k];
    public double Get(string k, double d) => Values.TryGetValue(k, out var v) ? v : d;

    public static VowelParams FromJson(JsonElement e)
    {
        var p = new VowelParams();
        foreach (var x in e.EnumerateObject())
            if (x.Value.ValueKind == JsonValueKind.Number) p.Values[x.Name] = x.Value.GetDouble();
        return p;
    }

    static bool Linear(string name) => name is "centre" or "pharynx_end";

    /// <summary>vowels._from_params: bounded logit coordinates.</summary>
    public double[] ToZ()
    {
        if (IsChart)
            return ChartKeys.Select(k => { double s = Math.Clamp(Values[k], 1e-3, 1 - 1e-3); return Math.Log(s / (1 - s)); }).ToArray();
        var z = new double[Tube.Length];
        for (int i = 0; i < Tube.Length; i++)
        {
            var (name, lo, hi) = Tube[i];
            double v = Values[name];
            double s = Linear(name) ? (v - lo) / (hi - lo) : Math.Log(v / lo) / Math.Log(hi / lo);
            s = Math.Clamp(s, 1e-3, 1 - 1e-3);
            z[i] = Math.Log(s / (1 - s));
        }
        return z;
    }

    /// <summary>vowels._to_params.</summary>
    public static VowelParams FromZ(double[] z)
    {
        var p = new VowelParams();
        var s = z.Select(x => 1.0 / (1.0 + Math.Exp(-x))).ToArray();
        if (s.Length == ChartKeys.Length)
        {
            for (int i = 0; i < s.Length; i++) p.Values[ChartKeys[i]] = s[i];
            return p;
        }
        for (int i = 0; i < Tube.Length; i++)
        {
            var (name, lo, hi) = Tube[i];
            p.Values[name] = Linear(name) ? lo + (hi - lo) * s[i] : lo * Math.Pow(hi / lo, s[i]);
        }
        return p;
    }
}
