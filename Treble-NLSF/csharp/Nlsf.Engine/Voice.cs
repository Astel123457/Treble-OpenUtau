using System.Reflection;
using System.Text.Json;

namespace Nlsf;

/// <summary>Control frames for <see cref="Voice.Process"/>: per-frame tracks by name (the
/// keys of stream.DEFAULTS; a missing track takes its default) and an area function per
/// frame (row-major, Area.Length = frames * AreaWidth) or one shared row.</summary>
public sealed class Controls
{
    public Dictionary<string, double[]> Tracks { get; } = new();
    public double[]? Area;
    public int AreaWidth = K.N_SUPRA;

    public double[]? this[string key]
    {
        get => Tracks.TryGetValue(key, out var v) ? v : null;
        set { if (value is null) Tracks.Remove(key); else Tracks[key] = value; }
    }

    /// <summary>Frames [start, start+n) of every track (and the area rows).</summary>
    public Controls Slice(int start, int n)
    {
        var c = new Controls { AreaWidth = AreaWidth };
        foreach (var (k, v) in Tracks) c.Tracks[k] = v.Length >= start + n ? v[start..(start + n)] : v;
        if (Area is not null)
            c.Area = Area.Length >= (start + n) * AreaWidth ? Area[(start * AreaWidth)..((start + n) * AreaWidth)] : Area;
        return c;
    }
}

public sealed class VoiceOptions
{
    public double TractScale = 1.0;
    public double? HfLoss;
    /// <summary>Extra per-section wall loss (one-pole absorption, 0 = none).</summary>
    public double? WallLoss;
    public string Interaction = "both";      // none, sub, supra, both
    public double Walls = 1.0;               // 0 = rigid
    public string Mode = "self";             // self or forced
    public bool PitchLock;
    public long Seed;
    public double? AspCutoff;
    public double Pharynx = 1.0;
    public double[]? ChainFir;               // minimum-phase FIR at FS_OUT (the profile's chain EQ)
    public double PiriformArea;              // cm^2, 0 = absent
    public double PiriformLength = 2.0;      // cm
    /// <summary>A tract whose length follows the "length" control (>= 1, x TractScale): the
    /// kernel's stretchable sections (engine_vl); TractScale is then the shortest length.</summary>
    public bool VariableLength;
    /// <summary>Stretch tables [tract, kap/eps, step] (stream.stretch_table); null: computed.</summary>
    public double[,,]? StretchTables;
}

/// <summary>A running voice (nlsf/stream.py Voice): keeps the kernel's buffers, the fold
/// state, filter memories and the noise generator between Process calls, so a phrase
/// can be rendered in blocks or streamed.</summary>
public sealed class Voice
{
    private static readonly string[] Scalars =
        { "f0", "q", "lung_pressure", "adduction", "chink", "aspiration", "frication", "velum", "expansion",
          "taper", "forced_amp", "register", "asp_fc", "q_scale", "epilarynx", "pharynx", "lateral", "lateral_pos", "length", "asym", "vent", "vent_ratio", "vent_noise", "growl" };

    private static readonly Dictionary<string, double> Defaults = new()
    {
        ["f0"] = 220.0, ["q"] = double.NaN, ["lung_pressure"] = 1.0, ["adduction"] = 0.02, ["chink"] = 0.0,
        ["aspiration"] = 1.0, ["frication"] = 1.0, ["velum"] = 0.0, ["expansion"] = 0.0, ["taper"] = 0.002,
        ["forced_amp"] = 0.1, ["register"] = 0.0, ["asp_fc"] = double.NaN, ["q_scale"] = 1.0,
        ["epilarynx"] = double.NaN, ["pharynx"] = double.NaN, ["lateral"] = 0.0, ["lateral_pos"] = double.NaN, ["length"] = 1.0, ["asym"] = 0.0,
        ["vent"] = -1.0, ["vent_ratio"] = 0.5, ["vent_noise"] = 0.0, ["growl"] = 0.0,
    };

    private readonly KernelConfig _cfg;
    private readonly KernelState _st;
    private readonly Rng _rng = new(0);
    private readonly Tract.Geometry _g;
    private readonly double _aspFc, _pharynx, _pfArea;
    private readonly int _pfLen, _latLen;
    private long _seed;
    private Frames? _last;
    private readonly double[] _dz, _lz;
    private readonly double[]? _eq;
    private readonly double[]? _eqz;

    public double Time { get; private set; }
    /// <summary>What the kernel received on the last Process call (diagnostics).</summary>
    public KernelInput? LastInput { get; private set; }
    public double[]? LastRadiated { get; private set; }
    public Tract.Geometry Geometry => _g;
    public KernelState State => _st;

    public Voice(VoiceOptions o)
    {
        double hf = o.HfLoss ?? K.LOSS_LP;
        _aspFc = o.AspCutoff ?? K.ASP_CUTOFF;
        _pharynx = o.Pharynx;
        _g = Tract.ScaledGeometry(o.TractScale, hf, _pharynx);
        var (subOn, supraOn) = o.Interaction switch
        {
            "none" => (0, 0), "sub" => (1, 0), "supra" => (0, 1), "both" => (1, 1),
            _ => throw new ArgumentException($"interaction {o.Interaction}"),
        };
        _pfArea = o.PiriformArea;
        _pfLen = (int)Math.Clamp(Np.Round(o.PiriformLength / K.SECTION_LEN), 1, K.BRANCH_MAX);
        _latLen = (int)Math.Clamp(Np.Round(K.LATERAL_LEN / K.SECTION_LEN), 1, K.BRANCH_MAX);
        _cfg = new KernelConfig
        {
            SubArea = Tract.Resample(Tract.SubglottalAreas(), _g.NSub),
            NasalArea = Tract.Resample(Tract.NasalAreas(), _g.NNas),
            BrLen = new long[] { _pfLen, _latLen },
            VelJ = _g.VelJ, NEpi = _g.NEpi, HfLoss = hf,
            WallLoss = o.WallLoss ?? 0.0,
            SubOn = subOn, SupraOn = supraOn,
            Forced = o.Mode == "forced" ? 1 : 0,
            PitchLock = o.PitchLock ? 1 : 0,
            Walls = o.Walls,
        };
        _st = new KernelState(_g.NSub, _g.NSup, _g.NNas);
        if (o.VariableLength)
        {
            _cfg.SrStep = Stretch.Step;
            _cfg.SrTabs = o.StretchTables ?? Stretch.Tables(hf, Math.Min(hf + K.NASAL_HF, 0.5));
        }
        _seed = o.Seed;
        _dz = new double[StreamData.Decim.Length / 6 * 2];
        _lz = new double[StreamData.LowCut.Length / 6 * 2];
        if (o.ChainFir is { Length: > 0 })
        {
            _eq = o.ChainFir;
            _eqz = new double[_eq.Length - 1];
        }
    }

    private sealed class Frames
    {
        public int N;
        public Dictionary<string, double[]> T = new();
        public double[] Area = Array.Empty<double>();   // N x nSup
        public double[] BrArea = Array.Empty<double>();
        public long[] BrJ = Array.Empty<long>();
    }

    private Frames MakeFrames(Controls ctrl, int n)
    {
        var f = new Frames { N = n };
        foreach (var k in Scalars)
        {
            var v = ctrl[k];
            if (v is null)
            {
                var a = new double[n];
                Array.Fill(a, Defaults[k]);
                f.T[k] = a;
            }
            else if (v.Length == 1 && n != 1)
            {
                var a = new double[n];
                Array.Fill(a, v[0]);
                f.T[k] = a;
            }
            else f.T[k] = v.Length == n ? v : v[..n];
        }
        int w = ctrl.AreaWidth;
        double[] rows = ctrl.Area ?? Tract.Neutral();
        bool shared = rows.Length == w;
        var ph = f.T["pharynx"];
        int ns = _g.NSup, ne = _g.NEpi;
        f.Area = new double[n * ns];
        var row = new double[w];
        for (int r = 0; r < n; r++)
        {
            Array.Copy(rows, shared ? 0 : r * w, row, 0, w);
            double p = double.IsNaN(ph[r]) ? _pharynx : Np.Round(ph[r], 3);
            var res = Tract.Resample(Tract.Warp(row, p), ns);
            Array.Copy(res, 0, f.Area, r * ns, ns);
        }
        var epi = f.T["epilarynx"];
        for (int r = 0; r < n; r++)
            if (!double.IsNaN(epi[r]))
                for (int i = 0; i < ne; i++) f.Area[r * ns + i] = epi[r];
        f.BrArea = new double[n * K.N_BRANCH];
        f.BrJ = new long[n * K.N_BRANCH];
        var lat = f.T["lateral"];
        var lpos = f.T["lateral_pos"];
        for (int r = 0; r < n; r++)
        {
            f.BrArea[r * 2] = _pfArea;
            f.BrJ[r * 2] = Math.Max(ne - 1, 0);
            f.BrArea[r * 2 + 1] = Math.Max(lat[r], 0.0);
            double pos = double.IsNaN(lpos[r]) ? 14.0 : lpos[r];
            f.BrJ[r * 2 + 1] = Math.Clamp((long)Np.Round(pos / Tract.TRACT_LEN * ns), ne, ns - 2);
        }
        var afc = f.T["asp_fc"];
        if (afc.All(double.IsNaN)) { afc = new double[n]; Array.Fill(afc, _aspFc); f.T["asp_fc"] = afc; }
        var q = f.T["q"];
        if (q.All(double.IsNaN))
        {
            var f0 = f.T["f0"];
            var fm = new double[n];
            for (int i = 0; i < n; i++) fm[i] = Math.Max(f0[i], 20.0);
            q = QCalibration.F0ToQ(fm, f.T["register"]);
        }
        var qs = f.T["q_scale"];
        var qq = new double[n];
        for (int i = 0; i < n; i++) qq[i] = q[i] * qs[i];
        f.T["q"] = qq;
        return f;
    }

    /// <summary>Advance n control frames (n * HOP simulation samples). Returns the audio at
    /// FS_OUT (n * HOP / OVERSAMPLE samples), scaled by STREAM_GAIN.</summary>
    public double[] Process(Controls ctrl, int n)
    {
        var cur = MakeFrames(ctrl, n);
        var prev = _last ?? cur;
        int pr = _last is null ? 0 : prev.N - 1;      // the previous block's last frame
        int ns = _g.NSup;
        var inp = new KernelInput { NSup = ns };
        double[] Ext(string key)
        {
            var a = new double[n + 1];
            a[0] = prev.T[key][pr];
            Array.Copy(cur.T[key], 0, a, 1, n);
            return a;
        }
        inp.SupraArea = new double[(n + 1) * ns];
        Array.Copy(prev.Area, pr * ns, inp.SupraArea, 0, ns);
        Array.Copy(cur.Area, 0, inp.SupraArea, ns, n * ns);
        inp.BrArea = new double[(n + 1) * K.N_BRANCH];
        Array.Copy(prev.BrArea, pr * K.N_BRANCH, inp.BrArea, 0, K.N_BRANCH);
        Array.Copy(cur.BrArea, 0, inp.BrArea, K.N_BRANCH, n * K.N_BRANCH);
        inp.BrJ = new long[(n + 1) * K.N_BRANCH];
        Array.Copy(prev.BrJ, pr * K.N_BRANCH, inp.BrJ, 0, K.N_BRANCH);
        Array.Copy(cur.BrJ, 0, inp.BrJ, K.N_BRANCH, n * K.N_BRANCH);
        inp.Velum = Ext("velum");
        var pl = Ext("lung_pressure");
        for (int i = 0; i < pl.Length; i++) pl[i] *= 1e4;
        inp.PL = pl;
        inp.Q = Ext("q"); inp.Ag0 = Ext("adduction"); inp.Chink = Ext("chink");
        inp.ForcedAmp = Ext("forced_amp"); inp.F0 = Ext("f0"); inp.AspGain = Ext("aspiration");
        inp.FricGain = Ext("frication"); inp.Expansion = Ext("expansion"); inp.Taper = Ext("taper");
        inp.Register = Ext("register"); inp.AspFc = Ext("asp_fc");
        inp.Asym = Ext("asym");
        inp.Vent = Ext("vent"); inp.VentRatio = Ext("vent_ratio"); inp.VentNoise = Ext("vent_noise"); inp.Growl = Ext("growl");
        if (_cfg.SrTabs != null) inp.Stretch = Ext("length");
        _last = cur;

        int nSim = n * K.HOP;
        var out_ = new double[K.N_OUT * nSim];
        Kernel.Simulate(n, K.HOP, _cfg, inp, _st, _rng, _seed, out_);
        LastInput = inp;
        LastRadiated = out_[..nSim];
        _seed = -1;
        var rad = Sos.Filter(StreamData.Decim, out_.AsSpan(0, nSim), _dz);
        var dec = new double[(nSim + K.OVERSAMPLE - 1) / K.OVERSAMPLE];
        for (int i = 0; i < dec.Length; i++) dec[i] = rad[i * K.OVERSAMPLE];
        var audio = Sos.Filter(StreamData.LowCut, dec, _lz);
        if (_eq is not null) audio = Fir.Filter(_eq, audio, _eqz!);
        for (int i = 0; i < audio.Length; i++) audio[i] *= K.STREAM_GAIN;
        Time += (double)nSim / K.FS_SIM;
        return audio;
    }
}

/// <summary>scipy.signal.sosfilt with persistent state (direct form II transposed).</summary>
public static class Sos
{
    /// <param name="sos">sections, 6 coefficients each (b0 b1 b2 a0 a1 a2)</param>
    /// <param name="zi">2 state values per section, updated</param>
    public static double[] Filter(double[] sos, ReadOnlySpan<double> x, double[] zi)
    {
        int ns = sos.Length / 6;
        var y = new double[x.Length];
        for (int i = 0; i < x.Length; i++)
        {
            double xc = x[i];
            for (int s = 0; s < ns; s++)
            {
                int o = s * 6;
                double xn = sos[o] * xc + zi[s * 2];
                zi[s * 2] = sos[o + 1] * xc - sos[o + 4] * xn + zi[s * 2 + 1];
                zi[s * 2 + 1] = sos[o + 2] * xc - sos[o + 5] * xn;
                xc = xn;
            }
            y[i] = xc;
        }
        return y;
    }
}

/// <summary>scipy.signal.lfilter(b, [1.0], x, zi) for an FIR.</summary>
public static class Fir
{
    public static double[] Filter(double[] b, double[] x, double[] z)
    {
        int nb = b.Length;
        var y = new double[x.Length];
        for (int i = 0; i < x.Length; i++)
        {
            double xi = x[i];
            double yi = nb > 1 ? z[0] + b[0] * xi : b[0] * xi;
            for (int n = 0; n < nb - 2; n++) z[n] = z[n + 1] + xi * b[n + 1];
            if (nb > 1) z[nb - 2] = xi * b[nb - 1];
            y[i] = yi;
        }
        return y;
    }
}

/// <summary>Filter coefficients and the fold tension calibration, from Data/stream_data.json
/// (written by tools/cs_ref.py from the Python engine).</summary>
public static class StreamData
{
    public static readonly double[] Decim, LowCut;
    internal static readonly double[][] CalLogF = new double[2][], CalLogQ = new double[2][];

    static StreamData()
    {
        using var s = Assembly.GetExecutingAssembly().GetManifestResourceStream("stream_data.json")
                      ?? throw new InvalidOperationException("stream_data.json missing");
        using var doc = JsonDocument.Parse(s);
        var r = doc.RootElement;
        Decim = Flat(r.GetProperty("decim_sos"));
        LowCut = Flat(r.GetProperty("lowcut_sos"));
        foreach (var reg in new[] { 0, 1 })
        {
            var c = r.GetProperty("q_calibration").GetProperty(reg.ToString());
            var q = c.GetProperty("q").EnumerateArray().Select(e => e.GetDouble()).ToArray();
            var f = c.GetProperty("f0").EnumerateArray().Select(e => e.GetDouble()).ToArray();
            var order = Enumerable.Range(0, f.Length).OrderBy(i => f[i]).ToArray();
            CalLogF[reg] = order.Select(i => Math.Log(f[i])).ToArray();
            CalLogQ[reg] = order.Select(i => Math.Log(q[i])).ToArray();
        }
    }

    private static double[] Flat(JsonElement e) =>
        e.EnumerateArray().SelectMany(row => row.EnumerateArray().Select(v => v.GetDouble())).ToArray();
}

/// <summary>synth.f0_to_q: fold tension for a no-load F0, log-interpolated between registers.</summary>
public static class QCalibration
{
    private static double QFor(double f0, int reg) => Np.Interp(Math.Log(f0), StreamData.CalLogF[reg], StreamData.CalLogQ[reg]);

    public static double[] F0ToQ(double[] f0, double[] register)
    {
        int n = f0.Length;
        var o = new double[n];
        var r = new double[n];
        bool any = false;
        for (int i = 0; i < n; i++)
        {
            r[i] = Math.Clamp(register[i], 0.0, 1.0);
            if (r[i] > 0) any = true;
        }
        for (int i = 0; i < n; i++)
            o[i] = any ? Math.Exp((1 - r[i]) * QFor(f0[i], 0) + r[i] * QFor(f0[i], 1)) : Math.Exp(QFor(f0[i], 0));
        return o;
    }
}
