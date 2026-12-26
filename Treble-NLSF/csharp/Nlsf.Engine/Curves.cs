namespace Nlsf;

/// <summary>Expression curves on Voice controls (nlsf/project.py apply_curves): dynamics as breath
/// pressure, tension, breathiness, gender (tract length per frame and pharynx proportion),
/// falsetto and voicing.</summary>
public static class Curves
{
    public const double WHISPER_ADD = 0.25, WHISPER_ASP = 1.0, GENDER_LENGTH = 1.1, GENDER_PHARYNX = 0.12;
    public const double SCREAM_GROWL = 0.8, SCREAM_NOISE = 30.0, SCREAM_LUNG = 1.0, SCREAM_ASYM = 0.15;
    public const double FRY_FROM = 0.6, FRY_SLACK = 0.85, FRY_ASYM = 0.4, FRY_ADD = 0.0, FRY_LUNG = 1.2;
    public const double TENSE_PRESS = 0.015, TENSE_LAX = 0.045, TENSE_LUNG = 0.2, TENSE_TAPER = 1.2, TENSE_EPI = 0.5;

    /// <summary>abbr -> (min, max, default), as project.EXPRESSIONS.</summary>
    public static readonly Dictionary<string, (double min, double max, double def)> Expressions = new()
    {
        ["dyn"] = (-24.0, 12.0, 0.0), ["pitd"] = (-1200.0, 1200.0, 0.0), ["tenc"] = (-100.0, 100.0, 0.0),
        ["brec"] = (-100.0, 100.0, 0.0), ["genc"] = (-100.0, 100.0, 0.0), ["reg"] = (0.0, 100.0, 0.0),
        ["voic"] = (0.0, 100.0, 100.0), ["fry"] = (0.0, 100.0, 0.0),
        ["growl"] = (0.0, 100.0, 0.0), ["screm"] = (0.0, 100.0, 0.0),
    };

    static double Clip(double x, double lo, double hi) => Math.Min(Math.Max(x, lo), hi);

    /// <summary>Apply per-frame curve values (missing curves at their defaults) to ctrl in place;
    /// with voice, gender also scales the tract length by the phrase's loudness-weighted mean.</summary>
    public static void Apply(Controls c, IReadOnlyDictionary<string, double[]> curves, double voicePharynx = 1.0,
        VoiceSettings? voice = null)
    {
        var f0 = c["f0"]!;
        int nf = f0.Length;
        double[] Cv(string ab)
        {
            if (curves.TryGetValue(ab, out var v)) return v;
            var d = new double[nf];
            Array.Fill(d, Expressions[ab].def);
            return d;
        }
        var pitd = Cv("pitd"); var dyn = Cv("dyn"); var tenc = Cv("tenc"); var brec = Cv("brec");
        var genc = Cv("genc"); var reg = Cv("reg"); var voic = Cv("voic"); var fry = Cv("fry"); var growl = Cv("growl"); var screm = Cv("screm");
        var lp = c["lung_pressure"]!;
        var add = c["adduction"]!;
        var asp = c["aspiration"]!;
        var nf0 = new double[nf];
        var taper = c["taper"];
        var nt = new double[nf];
        for (int j = 0; j < nf; j++)
        {
            nf0[j] = f0[j] * Math.Pow(2, pitd[j] / 1200);
            lp[j] = lp[j] * Math.Pow(2, Clip(dyn[j], -24, 12) / 9.0);
            double t = Clip(tenc[j] / 100, -1, 1);
            add[j] = add[j] - (t > 0 ? TENSE_PRESS : TENSE_LAX) * t;
            lp[j] = lp[j] * (1 + TENSE_LUNG * t);
            nt[j] = (taper != null ? taper[j] : 0.002) * Math.Exp(-TENSE_TAPER * t);
            double b = brec[j] / 100;
            asp[j] = asp[j] * Math.Exp(1.2 * b);
            add[j] = add[j] + 0.03 * Clip(b, 0, 1);
        }
        c["f0"] = nf0;
        c["taper"] = nt;
        if (c["epilarynx"] is double[] epi)
            for (int j = 0; j < nf; j++) epi[j] = epi[j] * Math.Exp(-TENSE_EPI * Clip(Clip(tenc[j] / 100, -1, 1), 0, 1));
        if (genc.Any(g => g != 0))
        {
            double vp = voicePharynx == 0 ? 1.0 : voicePharynx;
            var basePh = c["pharynx"];
            var ph = new double[nf];
            for (int j = 0; j < nf; j++)
            {
                double b0 = basePh != null && double.IsFinite(basePh[j]) ? basePh[j] : vp;
                ph[j] = Clip(b0 + GENDER_PHARYNX * (genc[j] / 100), 0.6, 1.3);
            }
            c["pharynx"] = ph;
            if (voice != null)
            {
                // the tract length per frame: from the phrase's shortest, stretched (engine_vl)
                var lam = new double[nf];
                double lo = double.PositiveInfinity, hi = double.NegativeInfinity;
                for (int j = 0; j < nf; j++)
                {
                    lam[j] = Math.Pow(GENDER_LENGTH, genc[j] / 100);
                    lo = Math.Min(lo, lam[j]); hi = Math.Max(hi, lam[j]);
                }
                voice.TractScale = voice.TractScale * lo;
                if (hi > lo * (1 + 1e-9))
                {
                    for (int j = 0; j < nf; j++) lam[j] = lam[j] / lo;
                    c["length"] = lam;
                    voice.VariableLength = true;
                }
            }
        }
        if (reg.Any(r => r / 100 > 0))
        {
            var rg = c["register"]!;
            for (int j = 0; j < nf; j++) rg[j] = Clip(Math.Max(rg[j], reg[j] / 100), 0, 1);
        }
        // vocal fry: slack, unequal, pressed folds (project.apply_curves)
        if (fry.Any(x => Clip(x / 100, 0, 1) > 0))
        {
            double med = Score.Median(add);
            var qs = c["q_scale"];
            var nq = new double[nf];
            var asy = new double[nf];
            for (int j = 0; j < nf; j++)
            {
                double fr = Clip(fry[j] / 100, 0, 1);
                double f = fr > 0 ? FRY_FROM + (1 - FRY_FROM) * fr : 0.0;
                nq[j] = (qs != null ? qs[j] : 1.0) * (1 - FRY_SLACK * f);
                asy[j] = FRY_ASYM * f;
                add[j] = add[j] + f * (FRY_ADD - med);
                lp[j] = lp[j] * (1 + FRY_LUNG * f);
            }
            c["q_scale"] = nq;
            c["asym"] = asy;
        }
        // growl (ventricular closure every second cycle) and fry scream (that closure with a
        // turbulent jet, uneven folds, more breath)
        bool anyG = growl.Any(x => Clip(x / 100, 0, 1) > 0), anyS = screm.Any(x => Clip(x / 100, 0, 1) > 0);
        if (anyG || anyS)
            c["growl"] = growl.Select((x, j) => Math.Max(Clip(x / 100, 0, 1), SCREAM_GROWL * Clip(screm[j] / 100, 0, 1))).ToArray();
        if (anyS)
        {
            var vn = new double[nf];
            var asy0 = c["asym"];
            var asy = new double[nf];
            for (int j = 0; j < nf; j++)
            {
                double sc = Clip(screm[j] / 100, 0, 1);
                vn[j] = SCREAM_NOISE * sc;
                lp[j] = lp[j] * (1 + SCREAM_LUNG * sc);
                asy[j] = Math.Max(asy0 != null ? asy0[j] : 0.0, SCREAM_ASYM * sc);
            }
            c["vent_noise"] = vn; c["asym"] = asy;
        }
        bool any = false;
        var w = new double[nf];
        for (int j = 0; j < nf; j++) { w[j] = 1 - Clip(voic[j] / 100, 0, 1); any |= w[j] > 0; }
        if (any)
            for (int j = 0; j < nf; j++)
            {
                add[j] = Math.Max(add[j], (1 - w[j]) * add[j] + w[j] * WHISPER_ADD);
                asp[j] = asp[j] * (1 + WHISPER_ASP * w[j]);
            }
    }
}
