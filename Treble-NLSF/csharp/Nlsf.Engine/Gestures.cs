namespace Nlsf;

/// <summary>Gesture tracks of a phone list (phonemes.gestures / phone_tracks): area, velum,
/// adduction, noise gains and the lung envelope per frame. Arrays are per frame; Area is
/// row-major [frame, section].</summary>
public sealed class GestureTracks
{
    public double[] Release = null!, Area = null!, Velum = null!, Adduction = null!, Expansion = null!,
        Frication = null!, Aspiration = null!, Lung = null!, Lateral = null!, LateralPos = null!;

    public IEnumerable<(string name, double[] v)> Frames() => new[]
    {
        ("release", Release), ("velum", Velum), ("adduction", Adduction), ("expansion", Expansion),
        ("frication", Frication), ("aspiration", Aspiration), ("lung", Lung), ("lateral", Lateral), ("lateral_pos", LateralPos),
    };
}

public static class Gestures
{
    const double VOICELESS_ASP_CUTOFF = 2500.0, STOP_ASP = 1.6;
    public const double STOP_RELEASE = 0.04, ABDUCTION = 0.25;
    const double VOICED_FRIC_NOISE = 4.0, FRIC_EXPANSION = 0.0, VOICED_FRIC_ADD = 0.08, VOICED_FRIC_OPEN = 0.05;
    const double EXPANSION = 3.0, VOT = 0.03, VELUM_LEAD = 0.06, VELUM_LAG = 0.05;
    const double NASAL_COART = 0.3, NASAL_ANTICIPATE = 0.4, NASAL_ANTICIPATE_MAX = 0.25, NASAL_CARRY = 0.1;
    const double APPROX_GLIDE_IN = 0.03, APPROX_GLIDE_OUT = 0.09, NASAL_APPROACH = 0.12;
    const double RELEASE = 0.18, RELEASE_LEAD = 0.3, RELEASE_OPEN_TIME = 1.0;
    public const double RELEASE_HOLD = 0.4;
    const double RELEASE_OPEN = 0.2, VOWEL_REACH = 0.11, CONSTRICT_POWER = 4.0, RELEASE_MIN = 0.015;
    const double VOWEL_SPEED = 5.6, VOWEL_REACH_MIN = 0.03;
    const double ONSET_ADD = 0.0, ONSET_HOLD = 0.03, ONSET_RELAX = 0.06, GLOTTAL_CLOSE = 0.008;
    const double ONSET_LEAD = 0.02;   // phonemes.ONSET_LEAD: voicing under way at the vowel onset (no notch after s, ts, k)
    const double REST_BREATH = 0.06, ONSET_REACH = 0.02, VOWEL_FRICATION = 0.1;
    const double BODY_IN = 0.06, BODY_CARRY = 0.08;
    const double CHUNK_MIN = 6.0, CHUNK_REST = 0.3, CHUNK_PAD = 1.5, CHUNK_LEN = 2.0;
    const int CHUNK_PHONES = 8;
    public static double VoicelessAspCutoff => VOICELESS_ASP_CUTOFF;

    static readonly Dictionary<string, (double rin, double rout)> ramps = new()
    {
        ["tap"] = (0.012, 0.012), ["stop"] = (0.02, STOP_RELEASE), ["nasal"] = (0.025, 0.02),
        ["fricative"] = (0.03, 0.03), ["approx"] = (0.06, 0.06), ["trill"] = (0.02, 0.02),
    };

    /// <summary>phonemes.NASAL_PATH: sections a nasal's oral closure may narrow.</summary>
    static readonly double[] nasalPath = VoiceContext.SectionPos
        .Select(x => Math.Clamp((x - (K.VELUM_JUNCTION + 1) * K.SECTION_LEN) / (2 * K.SECTION_LEN), 0.0, 1.0)).ToArray();

    /// <summary>_ramp: 0 before a, 1 after b, raised cosine between.</summary>
    public static double Ramp(double t, double a, double b)
    {
        double x = Math.Clamp((t - a) / Math.Max(b - a, 1e-6), 0, 1);
        return 0.5 - 0.5 * Math.Cos(Math.PI * x);
    }

    static double Trap(double t, double start, double end, double rin, double rout) =>
        Ramp(t, start - rin / 2, start + rin / 2) * (1 - Ramp(t, end - rout / 2, end + rout / 2));

    static double[] Profile(double centre, double length, double taper = 1.5)
    {
        var o = new double[K.N_SUPRA];
        for (int i = 0; i < o.Length; i++)
        {
            double d = Math.Abs(VoiceContext.SectionPos[i] - centre) - length / 2;
            o[i] = d <= 0 ? 1.0 : d < taper ? 0.5 + 0.5 * Math.Cos(Math.PI * d / taper) : 0.0;
        }
        return o;
    }

    static double Median(List<double> v)
    {
        v.Sort();
        int n = v.Count;
        return n % 2 == 1 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2.0;
    }

    static double[] Cumsum(IReadOnlyList<(string sym, double dur)> phones)
    {
        var s = new double[phones.Count + 1];
        for (int i = 0; i < phones.Count; i++) s[i + 1] = s[i] + phones[i].dur;
        return s;
    }

    /// <summary>phonemes.gestures.</summary>
    public static GestureTracks Build(VoiceContext vc, IReadOnlyList<(string sym, double dur)> phones, double[] t,
        double epilarynx, double adduction, double[]? f0)
    {
        const int W = K.N_SUPRA;
        int nt = t.Length, np_ = phones.Count;
        var starts = Cumsum(phones);
        var ph = phones.Select(p => vc.Phone(p.sym)).ToArray();
        var kinds = ph.Select(p => p.Kind).ToArray();

        bool RestBetween(int i, int step)
        {
            int j = i + step;
            while (j >= 0 && j < kinds.Length && kinds[j] != "vowel")
            {
                if (kinds[j] == "silence") return true;
                j += step;
            }
            return j < 0 || j >= kinds.Length;
        }

        var kt = new List<double>();
        var ks = new List<double[]>();
        var vseq = new List<(int i, double s, double dur, double[] shape)>();
        for (int i = 0; i < np_; i++)
        {
            var (sym, dur) = phones[i];
            double s = starts[i];
            if (ph[i].Kind != "vowel") continue;
            double? pf = null;
            if (f0 != null)
            {
                var sel = new List<double>();
                for (int j = 0; j < nt; j++) if (t[j] >= s && t[j] < s + dur) sel.Add(f0[j]);
                if (sel.Count > 0) pf = Median(sel);
            }
            vseq.Add((i, s, dur, vc.Area(ph[i].Vowel!, epilarynx, pf)));
        }
        // Glide window from how far apart the two vowel shapes are (fixed
        // articulator speed), not from the note length.
        double GlideTime(double[] a, double[] b)
        {
            double d = 0;
            for (int q = 0; q < W; q++)
            {
                double dl = Math.Log(Math.Max(b[q], 1e-3)) - Math.Log(Math.Max(a[q], 1e-3));
                d += dl * dl;
            }
            return Math.Clamp(Math.Sqrt(d / W) / VOWEL_SPEED, 2 * VOWEL_REACH_MIN, 2 * VOWEL_REACH);
        }
        for (int j = 0; j < vseq.Count; j++)
        {
            var (i, s, dur, shape) = vseq[j];
            // split the window across the boundary; notes too short for their
            // half give what they have (the transition is then as fast as
            // possible)
            double? tIn = j == 0 || RestBetween(i, -1) ? null : GlideTime(vseq[j - 1].shape, shape);
            double? tOut = j + 1 == vseq.Count || RestBetween(i, 1) ? null : GlideTime(shape, vseq[j + 1].shape);
            double rin = tIn is double ti ? Math.Min(0.45 * dur, ti / 2) : Math.Min(0.3 * dur, ONSET_REACH);
            double rout = tOut is double to ? Math.Min(0.45 * dur, to / 2) : 0.0;
            kt.Add(s + rin); ks.Add(shape);
            kt.Add(s + dur - rout); ks.Add(shape);
        }
        // A full closure (stop, nasal) masks the glide acoustically: hold the
        // shape active just before the closure (the previous vowel's out-key;
        // the last key at this point is the NEXT vowel's in-key) until the
        // release begins, so the formant move happens in the release and the
        // vowel instead of hiding behind the closure (the burst then opened
        // onto a tract already shaped for the next vowel: a splice, not a
        // glide)
        for (int k = 0; k < np_; k++)
        {
            var (_, dur) = phones[k];
            var p = ph[k];
            double s = starts[k], e = s + dur;
            string nkc = k + 1 < kinds.Length ? kinds[k + 1] : "silence";
            bool fullClosure = false;
            if ((p.Kind == "stop" || p.Kind == "nasal") && nkc == "vowel"
                && p.Constrictions.Length > 0)
                foreach (var c in p.Constrictions)
                    if (c.Area == 0.0) { fullClosure = true; break; }
            if (!fullClosure) continue;            double vot = p.Vot ?? VOT;
            double votEff = p.Kind == "stop" && !p.Voiced ? Math.Min(vot, Math.Max(0.4 * dur, dur - 0.045)) : 0.0;
            double routC = ramps[p.Kind].rout;
            if (p.Release is double rr) routC = rr;
            double relT = e - votEff;
            routC = Math.Min(routC, Math.Max(0.5 * (relT - s), RELEASE_MIN));
            double relLo = relT - routC;
            // the key with the LATEST time <= s (keys are not sorted yet and
            // earlier closures may have appended holds at the end)
            int prevKey = -1;
            double bestT = double.NegativeInfinity;
            for (int q = 0; q < kt.Count; q++)
                if (kt[q] <= s && kt[q] > bestT) { bestT = kt[q]; prevKey = q; }
            if (prevKey >= 0 && relLo > kt[prevKey]) { kt.Add(relLo); ks.Add(ks[prevKey]); }
        }
        if (kt.Count == 0) { kt.Add(0.0); ks.Add(vc.Area("@", epilarynx)); }
        {   // the closure-hold keys are appended out of order: sort by time
            var order = Enumerable.Range(0, kt.Count).OrderBy(q => kt[q]).ToList();
            var kt2 = order.Select(q => kt[q]).ToList();
            var ks2 = order.Select(q => ks[q]).ToList();
            kt.Clear(); kt.AddRange(kt2);
            ks.Clear(); ks.AddRange(ks2);
        }
        int nk = kt.Count;
        var lk = ks.Select(a => a.Select(v => Math.Log(Math.Max(v, 1e-3))).ToArray()).ToArray();
        var area = new double[nt * W];
        for (int j = 0; j < nt; j++)
        {
            // searchsorted(kt, t) (left) - 1
            int ss = 0;
            while (ss < nk && kt[ss] < t[j]) ss++;
            int idx = Math.Clamp(ss - 1, 0, nk - 1);
            int nx = Math.Clamp(idx + 1, 0, nk - 1);
            double span = Math.Max(kt[nx] - kt[idx], 1e-6);
            double a = nx > idx ? Math.Clamp((t[j] - kt[idx]) / span, 0, 1) : 0.0;
            a = 0.5 - 0.5 * Math.Cos(Math.PI * a);
            for (int q = 0; q < W; q++) area[j * W + q] = Math.Exp((1 - a) * lk[idx][q] + a * lk[nx][q]);
        }

        var velum = new double[nt];
        var lateral = new double[nt];
        var lateralPos = new double[nt];
        Array.Fill(lateralPos, double.NaN);
        var abduct = new double[nt];
        var release = new double[nt];
        var expand = new double[nt];
        var vfric = new double[nt];
        var fric = new double[nt];
        Array.Fill(fric, VOWEL_FRICATION);
        var asp = new double[nt];
        Array.Fill(asp, 1.0);
        var adelta = new double[nt];
        var lung = new double[nt];
        Array.Fill(lung, 1.0);
        int last = np_ - 1;
        var tmp = new double[nt];

        for (int k = 0; k < np_; k++)
        {
            var (sym, dur) = phones[k];
            var p = ph[k];
            double s = starts[k], e = s + dur;
            if (p.Kind == "silence")
            {
                bool prevVoiced = k > 0 && ph[k - 1].Voiced;
                double rel = prevVoiced ? Math.Min(RELEASE, 0.9 * dur) : 0.05;
                double r0 = prevVoiced ? s - RELEASE_LEAD * rel : s - 0.01;
                double? nxtV = null;
                for (int q = k + 1; q < np_; q++)
                    if (ph[q].Voiced && ph[q].Kind != "silence") { nxtV = starts[q]; break; }
                double early = nxtV != null && k + 1 < kinds.Length && kinds[k + 1] is "vowel" or "approx" ? REST_BREATH : 0.0;
                if (nxtV == null) early = 0.0;
                double addMax = Math.Max(RELEASE_OPEN - adduction, 0.0);
                for (int j = 0; j < nt; j++)
                {
                    double fall = Ramp(t[j], r0, r0 + rel);
                    if (k == last) lung[j] *= 1 - fall;
                    else if (k == 0) lung[j] *= Ramp(t[j], e - REST_BREATH, e);
                    else lung[j] *= 1 - fall * (1 - Ramp(t[j], e - REST_BREATH, e));
                    double opening = k > 0 ? Ramp(t[j], r0 - 0.02, r0 - 0.02 + RELEASE_OPEN_TIME * rel) : 1.0;
                    if (nxtV is double nv) opening = opening * (1 - Ramp(t[j], nv - early - 0.04, nv - early - 0.005));
                    abduct[j] = Math.Max(abduct[j], addMax * opening);
                    if (prevVoiced) release[j] = Math.Max(release[j], opening);
                }
                continue;
            }
            string nkind = k + 1 < kinds.Length ? kinds[k + 1] : "silence";
            bool beforeVowel = nkind is "vowel" or "approx";
            double vot = p.Vot ?? VOT;
            double votEff = p.Kind == "stop" && !p.Voiced && beforeVowel ? Math.Min(vot, Math.Max(0.4 * dur, dur - 0.045)) : 0.0;
            bool afterRest = k == 0 || kinds[k - 1] == "silence";
            double relT = e - votEff;
            if (p.Constrictions.Length > 0)
            {
                var (rin, rout) = ramps[p.Kind];
                if (p.Release is double rr) rout = rr;
                double relLo, relHi;
                if (beforeVowel && p.Kind == "approx" && nkind == "vowel")
                {
                    double nd = phones[k + 1].dur;
                    relLo = e - APPROX_GLIDE_IN; relHi = e + Math.Min(APPROX_GLIDE_OUT, 0.4 * nd);
                }
                else if (beforeVowel)
                {
                    rout = Math.Min(rout, Math.Max(0.5 * (relT - s), RELEASE_MIN));
                    relLo = relT - rout; relHi = relT;
                }
                else if (nkind == "fricative" && p.Kind == "stop") { relLo = e - 0.005; relHi = e + RELEASE_MIN; }
                else if (k + 1 < np_ && ph[k + 1].Constrictions.Length > 0) { relLo = e; relHi = e + rout; }
                else { relLo = e - rout / 2; relHi = e + rout / 2; }

                Func<double, double> wIn;
                if (afterRest) wIn = x => Ramp(x, s - REST_BREATH - rin, s - REST_BREATH + 0.005);
                else if (k > 0 && ph[k - 1].Constrictions.Length > 0) wIn = x => Ramp(x, s - rin, s);
                else if (beforeVowel && p.Kind is "stop" or "fricative") wIn = x => Ramp(x, s - rin, s);
                else if (p.Kind == "nasal" && k > 0 && kinds[k - 1] == "vowel")
                {
                    double pd = phones[k - 1].dur;
                    wIn = x => Ramp(x, s - Math.Min(NASAL_APPROACH, 0.5 * pd), s);
                }
                else wIn = x => Ramp(x, s - rin / 2, s + rin / 2);
                var w = new double[nt];
                for (int j = 0; j < nt; j++) w[j] = wIn(t[j]) * (1 - Ramp(t[j], relLo, relHi));

                if (p.Body is (string bv, double bwt))
                {
                    var tgt = vc.Area(bv, epilarynx).Select(v => Math.Log(Math.Max(v, 1e-3))).ToArray();
                    for (int j = 0; j < nt; j++)
                    {
                        double bw = bwt * Ramp(t[j], s - BODY_IN, s) * (1 - Ramp(t[j], relLo, relHi + BODY_CARRY));
                        for (int q = 0; q < W; q++)
                            area[j * W + q] = Math.Exp((1 - bw) * Math.Log(Math.Max(area[j * W + q], 1e-3)) + bw * tgt[q]);
                    }
                }
                if (p.Target != null)
                {
                    // glide targets blend in log area like the vowel glide and
                    // the body path above: a linear blend opened a narrow
                    // constriction (w's rounded lips) almost at once
                    var tgt = vc.Area(p.Target, epilarynx).Select(v => Math.Log(Math.Max(v, 1e-3))).ToArray();
                    for (int j = 0; j < nt; j++)
                        for (int q = 0; q < W; q++)
                            area[j * W + q] = Math.Exp((1 - w[j]) * Math.Log(Math.Max(area[j * W + q], 1e-3)) + w[j] * tgt[q]);
                }
                double[]? open = null;
                if (p.Trill > 0)
                {
                    open = new double[nt];
                    for (int j = 0; j < nt; j++) open[j] = 1.0 - (0.5 + 0.5 * Math.Cos(2 * Math.PI * p.Trill * (t[j] - s)));
                }
                for (int i = 0; i < p.Constrictions.Length; i++)
                {
                    var (centre, amin, length) = p.Constrictions[i];
                    var prof = Profile(centre, length);
                    bool nasal = p.Kind == "nasal";
                    bool trill = p.Trill > 0 && i == 0;
                    bool full = !trill && amin == 0.0;
                    for (int j = 0; j < nt; j++)
                    {
                        double at = trill ? amin * open![j] : amin;
                        for (int q = 0; q < W; q++)
                        {
                            double g = prof[q] * w[j];
                            if (nasal) g *= nasalPath[q];
                            double om = 1 - g;
                            double pw = full ? Math.Pow(om, CONSTRICT_POWER) : om;
                            double cur = area[j * W + q];
                            area[j * W + q] = Math.Min(cur, at + (cur - at) * pw);
                        }
                    }
                }
                double gain = p.Noise * (p.Voiced && p.Kind == "fricative" ? VOICED_FRIC_NOISE : 1.0);
                for (int j = 0; j < nt; j++)
                    fric[j] = Math.Max(fric[j], gain * Ramp(t[j], s - 0.015, s + 0.015) * (1 - Ramp(t[j], relT - 0.03, relT + 0.01)));
                if (p.Voiced && p.Kind == "fricative")
                    for (int j = 0; j < nt; j++) vfric[j] = Math.Max(vfric[j], Trap(t[j], s, e, 0.04, 0.04));
                if (p.Voiced && p.Kind is "stop" or "fricative")
                {
                    double amount = (p.Kind == "stop" ? EXPANSION : FRIC_EXPANSION * EXPANSION) * p.Expand;
                    for (int j = 0; j < nt; j++)
                        expand[j] = Math.Max(expand[j], amount * Trap(t[j], s - 0.02, e - 0.35 * dur, 0.04, 0.3 * dur));
                }
            }
            if (p.Lateral > 0 && p.Constrictions.Length > 0)
            {
                double pos = p.Constrictions[p.Primary].Centre;
                for (int j = 0; j < nt; j++)
                {
                    double lw = p.Lateral * Trap(t[j], s, s + dur, 0.03, 0.03);
                    if (lw > 0) lateralPos[j] = pos;
                    lateral[j] = Math.Max(lateral[j], lw);
                }
            }
            if (p.Velum > 0)
            {
                bool obstr = nkind is "stop" or "fricative" or "h";
                for (int j = 0; j < nt; j++)
                {
                    double vEnd = obstr ? Ramp(t[j], e - VELUM_LAG, e) : Ramp(t[j], e, e + VELUM_LAG);
                    velum[j] = Math.Max(velum[j], p.Velum * Ramp(t[j], s - VELUM_LEAD, s) * (1 - vEnd));
                }
            }
            if (p.Kind == "nasal" && p.Velum > 0)
            {
                double co = NASAL_COART * p.Velum;
                if (k > 0 && kinds[k - 1] == "vowel")
                {
                    double ps = starts[k - 1], pd = phones[k - 1].dur;
                    double a0 = Math.Max(ps + NASAL_ANTICIPATE * pd, s - NASAL_ANTICIPATE_MAX);
                    for (int j = 0; j < nt; j++)
                        velum[j] = Math.Max(velum[j], co * Ramp(t[j], a0, s - VELUM_LEAD) * (1 - Ramp(t[j], e, e + 0.01)));
                }
                if (nkind == "vowel")
                    for (int j = 0; j < nt; j++)
                        velum[j] = Math.Max(velum[j], co * Ramp(t[j], s, s + 0.01) * (1 - Ramp(t[j], e + VELUM_LAG, e + VELUM_LAG + NASAL_CARRY)));
            }
            if (p.NasalRelease)
                for (int j = 0; j < nt; j++) velum[j] = Math.Max(velum[j], 0.6 * Trap(t[j], e - 0.35 * dur, e + 0.05, 0.02, 0.04));
            if (p.AdductDelta != 0)
            {
                double rr = p.Kind == "glottal" ? 0.012 : 0.03;
                for (int j = 0; j < nt; j++) adelta[j] = adelta[j] + p.AdductDelta * Trap(t[j], s, e, rr, rr);
            }
            if (p.LungMult != 1.0)
                for (int j = 0; j < nt; j++) lung[j] = lung[j] * (1 - (1 - p.LungMult) * Trap(t[j], s, e, 0.03, 0.03));
            if (p.Asp != 1.0)
                for (int j = 0; j < nt; j++) asp[j] = Math.Max(asp[j], p.Asp * Trap(t[j], s, e, 0.03, 0.03));
            if (p.Kind == "h")
                for (int j = 0; j < nt; j++) asp[j] = Math.Max(asp[j], p.Noise * Trap(t[j], s, e, 0.03, 0.03));
            if (p.Kind == "stop" && !p.Voiced && votEff > 0)
                for (int j = 0; j < nt; j++)
                    asp[j] = Math.Max(asp[j], STOP_ASP * Ramp(t[j], relT - 0.005, relT + 0.005) * (1 - Ramp(t[j], e - 0.004, e + 0.004)));
            if (!p.Voiced)
            {
                double leadEnd = beforeVowel ? e - ONSET_LEAD : e + 0.005;
                double peak = p.Abduct ?? ABDUCTION;
                if (p.Kind == "stop")
                {
                    double o0 = s - 0.005;
                    double o1 = s + Math.Max(Math.Min(0.03, 0.5 * (relT - s)), 0.008);
                    double c0 = beforeVowel ? Math.Max(relT, leadEnd - GLOTTAL_CLOSE) : e - 0.01;
                    double c1 = beforeVowel ? leadEnd : e + Math.Max(vot, 0.005);
                    for (int j = 0; j < nt; j++)
                    {
                        double g = Ramp(t[j], o0, o1) * (1 - Ramp(t[j], c0, Math.Max(c1, c0 + 0.005)));
                        abduct[j] = Math.Max(abduct[j], (peak - adduction) * g);
                    }
                }
                else
                {
                    for (int j = 0; j < nt; j++)
                    {
                        double g = Ramp(t[j], s - 0.02, s + 0.02) * (1 - Ramp(t[j], leadEnd - 0.04, leadEnd));
                        abduct[j] = Math.Max(abduct[j], (peak - adduction) * g);
                    }
                }
            }
        }
        if (adduction > ONSET_ADD)
        {
            var press = new double[nt];
            for (int k = 0; k < np_; k++)
            {
                var p = ph[k];
                double s = starts[k];
                if (!p.Voiced || p.Kind == "silence") continue;
                var prev = k > 0 ? ph[k - 1] : null;
                if (prev == null || !prev.Voiced || prev.Kind == "silence")
                {
                    bool afterCons = prev != null && prev.Kind != "silence";
                    var (p0, p1) = afterCons ? (s - 0.008, s + 0.004) : (s - 0.04, s - 0.01);
                    for (int j = 0; j < nt; j++)
                        press[j] = Math.Max(press[j], Ramp(t[j], p0, p1) * (1 - Ramp(t[j], s + ONSET_HOLD, s + ONSET_HOLD + ONSET_RELAX)));
                }
            }
            for (int j = 0; j < nt; j++) adelta[j] = adelta[j] - (adduction - ONSET_ADD) * press[j];
        }
        double fricOpen = Math.Max(VOICED_FRIC_ADD - adduction, VOICED_FRIC_OPEN);
        var add = new double[nt];
        for (int j = 0; j < nt; j++) add[j] = adduction + abduct[j] + fricOpen * vfric[j] + adelta[j];
        return new GestureTracks
        {
            Release = release, Area = area, Velum = velum, Adduction = add, Expansion = expand,
            Frication = fric, Aspiration = asp, Lung = lung, Lateral = lateral, LateralPos = lateralPos,
        };
    }

    static int SearchSorted(double[] a, double v, bool right)
    {
        int lo = 0, hi = a.Length;
        while (lo < hi)
        {
            int mid = (lo + hi) >> 1;
            if (right ? a[mid] <= v : a[mid] < v) lo = mid + 1; else hi = mid;
        }
        return lo;
    }

    /// <summary>phonemes._gestures_chunked: a long phrase built in ~CHUNK_LEN chunks with context.</summary>
    static GestureTracks Chunked(VoiceContext vc, IReadOnlyList<(string sym, double dur)> phones, double[] t,
        double epilarynx, double adduction, double[]? f0)
    {
        var starts = Cumsum(phones);
        double total = starts[^1];
        var cuts = new List<double> { 0.0 };
        for (int i = 0; i < phones.Count; i++)
        {
            var (sym, d) = phones[i];
            double s = starts[i];
            double c = sym == "_" && d >= CHUNK_REST ? s + d / 2 : s;
            if (c - cuts[^1] >= CHUNK_LEN && total - c >= 1.0) cuts.Add(c);
        }
        if (cuts.Count < 2) return Build(vc, phones, t, epilarynx, adduction, f0);
        cuts.Add(double.PositiveInfinity);
        int nt = t.Length;
        const int W = K.N_SUPRA;
        GestureTracks? o = null;
        for (int ci = 0; ci + 1 < cuts.Count; ci++)
        {
            double c0 = cuts[ci], c1 = cuts[ci + 1];
            var m = new bool[nt];
            bool any = false;
            for (int j = 0; j < nt; j++) { m[j] = t[j] >= c0 && t[j] < c1; any |= m[j]; }
            if (!any) continue;
            int a0 = SearchSorted(starts, c0, true) - 1;
            int a1 = SearchSorted(starts, Math.Min(c1, total), false);
            int i0 = SearchSorted(starts, c0 - CHUNK_PAD, true) - 1;
            i0 = Math.Max(Math.Min(i0, a0 - CHUNK_PHONES), 0);
            int i1 = SearchSorted(starts, Math.Min(c1, total) + CHUNK_PAD, false);
            i1 = Math.Min(Math.Max(Math.Max(i1, a1 + CHUNK_PHONES), i0 + 1), phones.Count);
            double off = starts[i0];
            var sub = phones.Skip(i0).Take(i1 - i0).ToList();
            var ctxIdx = new List<int>();
            for (int j = 0; j < nt; j++)
                if ((t[j] >= starts[i0] && (i1 >= starts.Length || t[j] < starts[i1])) || m[j]) ctxIdx.Add(j);
            var tc = ctxIdx.Select(j => t[j] - off).ToArray();
            var f0c = f0 == null ? null : ctxIdx.Select(j => f0[j]).ToArray();
            var g = Build(vc, sub, tc, epilarynx, adduction, f0c);
            o ??= new GestureTracks
            {
                Release = new double[nt], Area = new double[nt * W], Velum = new double[nt], Adduction = new double[nt],
                Expansion = new double[nt], Frication = new double[nt], Aspiration = new double[nt], Lung = new double[nt],
                Lateral = new double[nt], LateralPos = new double[nt],
            };
            for (int q = 0; q < ctxIdx.Count; q++)
            {
                int j = ctxIdx[q];
                if (!m[j]) continue;
                o.Release[j] = g.Release[q]; o.Velum[j] = g.Velum[q]; o.Adduction[j] = g.Adduction[q];
                o.Expansion[j] = g.Expansion[q]; o.Frication[j] = g.Frication[q]; o.Aspiration[j] = g.Aspiration[q];
                o.Lung[j] = g.Lung[q]; o.Lateral[j] = g.Lateral[q]; o.LateralPos[j] = g.LateralPos[q];
                Array.Copy(g.Area, q * W, o.Area, j * W, W);
            }
        }
        return o!;
    }

    /// <summary>phonemes.phone_tracks: gestures plus the breath-in / final release on the lung envelope.</summary>
    public static GestureTracks PhoneTracks(VoiceContext vc, IReadOnlyList<(string sym, double dur)> phones, double[] t,
        double epilarynx = 0.5, double adduction = 0.02, double[]? f0 = null)
    {
        double end = 0;
        foreach (var p in phones) end += p.dur;
        var g = end > CHUNK_MIN ? Chunked(vc, phones, t, epilarynx, adduction, f0) : Build(vc, phones, t, epilarynx, adduction, f0);
        for (int j = 0; j < t.Length; j++)
            g.Lung[j] = Ramp(t[j], 0.0, 0.04) * (1 - Ramp(t[j], end - 0.03, end + 0.02)) * g.Lung[j];
        return g;
    }
}
