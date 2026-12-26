namespace Nlsf;

/// <summary>Per-frame control arrays for one <see cref="Kernel.Simulate"/> call. Each holds
/// n_run + 1 frames (the extra one is what the last frame interpolates toward).
/// 2-D arrays are row-major: SupraArea[frame * nSup + section],
/// BrArea/BrJ[frame * N_BRANCH + branch].</summary>
public sealed class KernelInput
{
    public int NSup;
    public double[] SupraArea = Array.Empty<double>();
    public double[] Velum = Array.Empty<double>(), PL = Array.Empty<double>(), Q = Array.Empty<double>(),
        Ag0 = Array.Empty<double>(), Chink = Array.Empty<double>(), ForcedAmp = Array.Empty<double>(),
        F0 = Array.Empty<double>(), AspGain = Array.Empty<double>(), FricGain = Array.Empty<double>(),
        Expansion = Array.Empty<double>(), Taper = Array.Empty<double>(), Register = Array.Empty<double>(),
        AspFc = Array.Empty<double>();
    /// <summary>Left-right fold tension imbalance per frame (engine.simulate asym); null: 0.</summary>
    public double[]? Asym;
    /// <summary>Ventricular folds (engine.simulate vent, vent_ratio, vent_noise, growl); null: absent.</summary>
    public double[]? Vent, VentRatio, VentNoise, Growl;
    public double[] BrArea = Array.Empty<double>();
    public long[] BrJ = Array.Empty<long>();
    /// <summary>Per-frame section stretch (>= 1) for the variable-length tract (engine_vl);
    /// null: the fixed tract (engine.simulate).</summary>
    public double[]? Stretch;
}

/// <summary>Fixed settings of a voice's kernel (engine.simulate's non-control arguments).</summary>
public sealed class KernelConfig
{
    public double[] SubArea = Array.Empty<double>();
    public double[] NasalArea = Array.Empty<double>();
    public double[] RegPar = (double[])K.FALSETTO.Clone();
    public double[] NasPar = { K.NASAL_LOSS, K.NASAL_HF, K.NASAL_LP };
    public long[] BrLen = new long[K.N_BRANCH];
    public int VelJ, NEpi;
    public double HfLoss;
    /// <summary>Extra per-section wall loss (one-pole absorption, 0 = none),
    /// cascaded after HfLoss's one-zero; not compensated in the geometry.</summary>
    public double WallLoss;
    public int SubOn = 1, SupraOn = 1, Forced, PitchLock;
    public double Walls = 1.0;
    public double Fs = K.FS_SIM;
    public int ArtFlow, Viscous;
    /// <summary>Variable-length tract (engine_vl): (kap, eps) tables over the stretch for the
    /// supraglottal, subglottal and nasal sections, [tract, 0 = kap / 1 = eps, step]; and the step.</summary>
    public double[,,]? SrTabs;
    public double SrStep = 0.005;
}

/// <summary>Everything engine.simulate keeps between calls.</summary>
public sealed class KernelState
{
    public double[] FSub, BSub, FSup, BSup, FNas, BNas, WallX, WallV, PfSup, PbSup, PfNas, PbNas;
    public double[] PwSup, BwSup, PwNas, BwNas;
    public double[] FBr = new double[K.N_BRANCH * K.BRANCH_MAX], BBr = new double[K.N_BRANCH * K.BRANCH_MAX];
    public double[] State = new double[K.N_STATE];
    public double[] Energy = new double[4];
    public double[] Snap, Prms;
    /// <summary>Variable-length tract: 5-sample histories of each section's wave streams.</summary>
    public double[] HfHist, HbHist, SfHist, SbHist, NfHist, NbHist;

    public KernelState(int nSub, int nSup, int nNas)
    {
        HfHist = new double[nSup * 5]; HbHist = new double[nSup * 5];
        SfHist = new double[nSub * 5]; SbHist = new double[nSub * 5];
        NfHist = new double[nNas * 5]; NbHist = new double[nNas * 5];
        FSub = new double[nSub]; BSub = new double[nSub];
        FSup = new double[nSup]; BSup = new double[nSup];
        FNas = new double[nNas]; BNas = new double[nNas];
        WallX = new double[nSup]; WallV = new double[nSup];
        PfSup = new double[nSup]; PbSup = new double[nSup];
        PfNas = new double[nNas]; PbNas = new double[nNas];
        PwSup = new double[nSup]; BwSup = new double[nSup];
        PwNas = new double[nNas]; BwNas = new double[nNas];
        Snap = new double[nSub + nSup + nNas];
        Prms = new double[nSub + nSup + nNas];
    }
}

/// <summary>The time-domain simulation kernel: a line-for-line port of
/// nlsf/engine.py simulate() (Titze 2008 Eq. 5 glottal flow, two-mass folds,
/// Kelly-Lochbaum tracts with walls, nasal and side branches, Reynolds-number
/// turbulence). Floating-point operations are kept in the Python order so the
/// result matches a strict (non-fastmath) build of the Python kernel exactly.</summary>
public static class Kernel
{
    private static double GlottalFlow(double ag, double aStarInv, double dp, double rv)
    {
        if (ag <= 0.0) return 0.0;
        double a = K.KT * K.RHO / (2.0 * ag * ag);
        double b = K.RHO * K.C * aStarInv + rv;
        double d = 2.0 * dp;
        if (d >= 0.0) return 2.0 * d / (b + Math.Sqrt(b * b + 4.0 * a * d));
        return 2.0 * d / (b + Math.Sqrt(b * b - 4.0 * a * d));
    }

    private static (double pos, double neg, double frac) Tapered(double aLin, double taper)
    {
        double m = aLin / K.LG;
        if (taper <= 1e-6)
        {
            if (m >= 0.0) return (aLin, 0.0, 0.0);
            return (0.0, -aLin, 1.0);
        }
        if (m >= taper) return (aLin, 0.0, 0.0);
        if (m <= -taper) return (0.0, -aLin, 1.0);
        double p = m + taper, q = taper - m;
        double pos = K.LG * (p * p) / (4.0 * taper);
        double neg = K.LG * (q * q) / (4.0 * taper);
        return (pos, neg, (taper - m) / (2.0 * taper));
    }

    private static double TurbAmp(double U, double A, double gain)
    {
        if (U <= 0.0 || A <= 1e-4 || gain <= 0.0) return 0.0;
        double Re = 2.0 * U / (Math.Sqrt(Math.PI * A) * K.NU);
        if (Re <= K.RE_CRIT) return 0.0;
        if (Re > 4e4) Re = 4e4;
        return gain * K.NOISE_GAIN * (Re * Re - K.RE_CRIT * K.RE_CRIT);
    }

    private static double SiteWeight(double A)
    {
        double w = (K.NOISE_AREA - A) / (K.NOISE_AREA - 0.1);
        return w > 1.0 ? 1.0 : (w < 0.0 ? 0.0 : w);
    }

    private static (double c0, double c1, double d1) RadiationCoeffs(double A, double fs)
    {
        double a = Math.Sqrt(A / Math.PI);
        double R = 128.0 / (9.0 * Math.PI * Math.PI);
        double L = 8.0 * a / (3.0 * Math.PI * K.C);
        double Kk = 2.0 * fs;
        double a0 = Kk * L * (R + 1.0) + R;
        return ((Kk * L * (R - 1.0) - R) / a0, (-Kk * L * (R - 1.0) - R) / a0,
                (R - Kk * L * (R + 1.0)) / a0);
    }

    /// <summary>Run nRun control frames of hop samples. out_ is N_OUT rows of nRun*hop
    /// samples, row-major. Pass seed &gt;= 0 to reseed the noise generator.</summary>
    /// <summary>engine_vl: this sample's stretch and the 5 tap weights of each tract's sections
    /// (wt[0..4] supraglottal, [5..9] subglottal, [10..14] nasal): an extra one-zero lowpass kap
    /// and cubic Lagrange delay eps, read from the tables (linear between grid points).</summary>
    static double StretchWeights(double[] stretch, int fr, int nxt, double t, double[,,] tabs, double step, double[] wt)
    {
        double sr = (1 - t) * stretch[fr] + t * stretch[nxt];
        double xs = (sr - 1.0) / step;
        int n = tabs.GetLength(2);
        for (int tb = 0; tb < 3; tb++)
        {
            double kap, eps;
            if (xs <= 0.0) { kap = tabs[tb, 0, 0]; eps = tabs[tb, 1, 0]; }
            else
            {
                int ks = (int)xs;
                if (ks >= n - 1) { kap = tabs[tb, 0, n - 1]; eps = tabs[tb, 1, n - 1]; }
                else
                {
                    double us = xs - ks;
                    kap = (1.0 - us) * tabs[tb, 0, ks] + us * tabs[tb, 0, ks + 1];
                    eps = (1.0 - us) * tabs[tb, 1, ks] + us * tabs[tb, 1, ks + 1];
                }
            }
            double h0 = (eps - 1.0) * (eps - 2.0) * (eps - 3.0) / -6.0;
            double h1 = eps * (eps - 2.0) * (eps - 3.0) / 2.0;
            double h2 = eps * (eps - 1.0) * (eps - 3.0) / -2.0;
            double h3 = eps * (eps - 1.0) * (eps - 2.0) / 6.0;
            wt[tb * 5 + 0] = (1.0 - kap) * h0;
            wt[tb * 5 + 1] = (1.0 - kap) * h1 + kap * h0;
            wt[tb * 5 + 2] = (1.0 - kap) * h2 + kap * h1;
            wt[tb * 5 + 3] = (1.0 - kap) * h3 + kap * h2;
            wt[tb * 5 + 4] = kap * h3;
        }
        return sr;
    }

    /// <summary>engine._fold_acc: accelerations of one fold's two masses at tension q.</summary>
    static (double, double) FoldAcc(double x1, double v1, double x2, double v2, double q, double rm, double kcm,
        double zr, double eta, double F1, double F2, double ab, double neg1, double neg2, double cf1, double cf2)
    {
        double m1 = K.IF_M1 * rm / q;
        double m2 = K.IF_M2 * rm / q;
        double k1 = K.IF_K1 * q;
        double k2 = K.IF_K2 * q;
        double kc = K.IF_KC * q * kcm;
        double z1 = K.IF_ZETA1 * zr + K.ABD_DAMP * ab;
        double z2 = K.IF_ZETA2 * zr + K.ABD_DAMP * ab;
        double fc1 = 0.0, fc2 = 0.0;
        if (neg1 > 0.0)
        {
            z1 += K.IF_ZETA_CLOSED * cf1;
            double d = -neg1 / (2.0 * K.LG);
            fc1 = 3.0 * k1 * d * (1.0 + K.IF_ETA_H * d * d);
        }
        if (neg2 > 0.0)
        {
            z2 += K.IF_ZETA_CLOSED * cf2;
            double d = -neg2 / (2.0 * K.LG);
            fc2 = 3.0 * k2 * d * (1.0 + K.IF_ETA_H * d * d);
        }
        double s1 = k1 * x1 * (1.0 + eta * x1 * x1);
        double s2 = k2 * x2 * (1.0 + eta * x2 * x2);
        double r1 = 2.0 * z1 * Math.Sqrt(m1 * k1);
        double r2 = 2.0 * z2 * Math.Sqrt(m2 * k2);
        double acc1 = (F1 - r1 * v1 - s1 - fc1 - kc * (x1 - x2)) / m1;
        double acc2 = (F2 - r2 * v2 - s2 - fc2 - kc * (x2 - x1)) / m2;
        return (acc1, acc2);
    }

    static double[] Fill(int n, double v) { var a = new double[n]; Array.Fill(a, v); return a; }

    static void Push(double[] h, int i, double v)
    {
        int o = i * 5;
        h[o + 4] = h[o + 3]; h[o + 3] = h[o + 2]; h[o + 2] = h[o + 1]; h[o + 1] = h[o]; h[o] = v;
    }

    static double Tap(double[] h, int i, double[] wt, int w)
    {
        int o = i * 5;
        return wt[w] * h[o] + wt[w + 1] * h[o + 1] + wt[w + 2] * h[o + 2] + wt[w + 3] * h[o + 3] + wt[w + 4] * h[o + 4];
    }

    public static void Simulate(int nRun, int hop, KernelConfig cfg, KernelInput inp, KernelState st,
                                Rng rng, long seed, double[] out_)
    {
        if (seed >= 0) rng.Seed((uint)seed);
        double[] sub_area = cfg.SubArea, nasal_area = cfg.NasalArea;
        int n_frames = nRun;
        int n_sub = sub_area.Length, n_sup = inp.NSup, n_nas = nasal_area.Length;
        int n_tot = n_sub + n_sup + n_nas;
        var sum_p = new double[n_tot];
        var sum_p2 = new double[n_tot];
        int J = cfg.VelJ;
        int EXPAND_FROM = cfg.NEpi, EXPAND_TO = cfg.VelJ;
        double fs = cfg.Fs;
        double dt = 1.0 / fs;
        double rc = K.RHO * K.C;
        int n_epi = cfg.NEpi;
        double hf_loss = cfg.HfLoss;
        double[] reg_par = cfg.RegPar;
        int sub_on = cfg.SubOn, supra_on = cfg.SupraOn, forced = cfg.Forced, pitch_lock = cfg.PitchLock;
        double walls = cfg.Walls;
        int art_flow = cfg.ArtFlow, viscous = cfg.Viscous;
        int nRows = inp.PL.Length;
        int nOutCols = nRun * hop;

        double[] supra_area = inp.SupraArea, velum = inp.Velum, PL = inp.PL, Q = inp.Q, ag0 = inp.Ag0,
            chink = inp.Chink, forced_amp = inp.ForcedAmp, f0 = inp.F0, asp_gain = inp.AspGain,
            fric_gain = inp.FricGain, expansion = inp.Expansion, taper = inp.Taper, register = inp.Register,
            asp_fc_t = inp.AspFc, br_area = inp.BrArea;
        long[] br_j = inp.BrJ, br_len = cfg.BrLen;
        double[] f_sub = st.FSub, b_sub = st.BSub, f_sup = st.FSup, b_sup = st.BSup, f_nas = st.FNas,
            b_nas = st.BNas, wall_x = st.WallX, wall_v = st.WallV, pf_sup = st.PfSup, pb_sup = st.PbSup,
            pf_nas = st.PfNas, pb_nas = st.PbNas, pw_sup = st.PwSup, bw_sup = st.BwSup,
            pw_nas = st.PwNas, bw_nas = st.BwNas, state = st.State, energy = st.Energy, snap = st.Snap,
            prms = st.Prms, f_br = st.FBr, b_br = st.BBr;

        var r_sub = new double[n_sub - 1];
        for (int i = 0; i < n_sub - 1; i++)
            r_sub[i] = (sub_area[i] - sub_area[i + 1]) / (sub_area[i] + sub_area[i + 1]);
        var att_sub = new double[n_sub];
        for (int i = 0; i < n_sub; i++) att_sub[i] = 1.0 - 0.0025 / Math.Sqrt(sub_area[i]);
        double r_lung = -0.8;
        double As = sub_area[n_sub - 1];

        var nas = (double[])nasal_area.Clone();
        var att_nas = new double[n_nas];
        var att_sup = new double[n_sup];
        var area = new double[n_sup];
        var darea = new double[n_sup];
        var nf_sub = new double[n_sub]; var nb_sub = new double[n_sub];
        var nf_sup = new double[n_sup]; var nb_sup = new double[n_sup];
        var nf_nas = new double[n_nas]; var nb_nas = new double[n_nas];
        int n_br = br_len.Length;
        int BM = K.BRANCH_MAX;
        var nf_br = new double[n_br * BM];
        var nb_br = new double[n_br * BM];
        var a_br = new double[n_br];
        var j_br = new long[n_br];
        var bb_br = new double[n_br];
        double lb = hf_loss;
        double wb = cfg.WallLoss;
        double nas_loss = cfg.NasPar[0], nas_hf = cfg.NasPar[1], nas_lp = cfg.NasPar[2];
        double lbn = Math.Min(hf_loss + nas_hf, 0.5);
        // variable-length tract (engine_vl)
        double[]? stretch = inp.Stretch;
        bool vl = stretch != null;
        var fa = new double[n_sup]; var ba = new double[n_sup];
        var sfa = new double[n_sub]; var sba = new double[n_sub];
        var nfa = new double[n_nas]; var nba = new double[n_nas];
        var wt = new double[15];
        double sr = 1.0;
        double[] hf_hist = st.HfHist, hb_hist = st.HbHist, sf_hist = st.SfHist, sb_hist = st.SbHist,
            nf_hist = st.NfHist, nb_hist = st.NbHist;

        double x1 = state[0], v1 = state[1], x2 = state[2], v2 = state[3];
        double x1r = state[22], v1r = state[23], x2r = state[24], v2r = state[25];
        double xv = state[26], vv = state[27], vn_lp = state[28];
        double g_par = state[29], g_start = state[30], g_per = state[31];
        int iv = (int)Np.Round(n_epi * K.VENT_POS);
        if (iv < 1) iv = 1;
        double[] vent = inp.Vent ?? Fill(nRows, -1.0), vent_ratio = inp.VentRatio ?? Fill(nRows, 0.5),
            vent_noise = inp.VentNoise ?? new double[nRows], growl = inp.Growl ?? new double[nRows];
        double[] asym = inp.Asym ?? new double[nRows];
        double phase = state[4], lip_z = state[5];
        double qmul = state[6] > 0.0 ? state[6] : 1.0;
        double x_mean = state[7], count = state[8], last_cross = state[9];
        double nose_z = state[10], prev_u_out = state[11];
        double fric_lp2 = state[12], asp_lp = state[13];
        double asp_lp2 = state[32], asp_lp3 = state[33];
        double prev_dev = state[14], f0_meas = state[15];
        double fric_lp3 = state[16];
        double env_f = state[17], env_a = state[18];
        double nose_lp1 = state[19], nose_lp2 = state[20];
        double u_jet = state[21];
        double a_jet = Math.Exp(-2.0 * Math.PI * K.FRIC_FLOW_LP / fs);
        double a_nlp = nas_lp > 0.0 ? Math.Exp(-2.0 * Math.PI * nas_lp / fs) : 0.0;
        double ka_t = K.TURB_ATTACK > 0 ? 1.0 - Math.Exp(-1.0 / (K.TURB_ATTACK * fs)) : 1.0;
        double kd_t = K.TURB_DECAY > 0 ? 1.0 - Math.Exp(-1.0 / (K.TURB_DECAY * fs)) : 1.0;
        double nz_f = 0.0;

        int k = 0;
        for (int fr = 0; fr < n_frames; fr++)
        {
            int nxt = fr + 1 < nRows ? fr + 1 : fr;
            int ro = fr * n_sup, rn = nxt * n_sup;
            for (int j = 0; j < hop; j++)
            {
                double t = (double)j / hop;
                if (vl) sr = StretchWeights(stretch!, fr, nxt, t, cfg.SrTabs!, cfg.SrStep, wt);
                // ---- interpolate controls ----
                for (int i = 0; i < n_sup; i++)
                {
                    area[i] = (1 - t) * supra_area[ro + i] + t * supra_area[rn + i];
                    darea[i] = (supra_area[rn + i] - supra_area[ro + i]) * fs / hop;
                    if (area[i] < 1e-4)
                    {
                        area[i] = 1e-4;
                        darea[i] = 0.0;
                    }
                    att_sup[i] = vl ? 1.0 - sr * 0.0025 / Math.Sqrt(area[i]) : 1.0 - 0.0025 / Math.Sqrt(area[i]);
                }
                if (vl)
                {
                    for (int i = 0; i < n_sup; i++)
                    {
                        double y1f = (1 - lb) * f_sup[i] + lb * pf_sup[i];
                        double wf = wb * pw_sup[i] + (1 - wb) * y1f;
                        pw_sup[i] = wf;
                        Push(hf_hist, i, wf);
                        fa[i] = Tap(hf_hist, i, wt, 0);
                        if (i == 0)
                        {
                            Push(hb_hist, i, b_sup[0]);   // reaches the glottis without the lowpass
                        }
                        else
                        {
                            double y1b = (1 - lb) * b_sup[i] + lb * pb_sup[i];
                            double wbi = wb * bw_sup[i] + (1 - wb) * y1b;
                            bw_sup[i] = wbi;
                            Push(hb_hist, i, wbi);
                        }
                        ba[i] = Tap(hb_hist, i, wt, 0);
                    }
                    for (int i = 0; i < n_sub; i++)
                    {
                        Push(sf_hist, i, f_sub[i]);
                        Push(sb_hist, i, b_sub[i]);
                        sfa[i] = Tap(sf_hist, i, wt, 5);
                        sba[i] = Tap(sb_hist, i, wt, 5);
                    }
                }
                for (int kb = 0; kb < n_br; kb++)
                {
                    a_br[kb] = (1 - t) * br_area[fr * n_br + kb] + t * br_area[nxt * n_br + kb];
                    j_br[kb] = br_j[fr * n_br + kb];
                }
                double vel = (1 - t) * velum[fr] + t * velum[nxt];
                nas[0] = vel > 1e-4 ? vel : 1e-4;
                for (int i = 0; i < n_nas; i++)
                    att_nas[i] = Math.Max(vl ? 1.0 - sr * nas_loss / Math.Sqrt(nas[i]) : 1.0 - nas_loss / Math.Sqrt(nas[i]), 0.0);
                if (vl)
                    for (int i = 0; i < n_nas; i++)
                    {
                        if (i == n_nas - 1)
                        {
                            Push(nf_hist, i, f_nas[i]);
                        }
                        else
                        {
                            double y1f = (1 - lbn) * f_nas[i] + lbn * pf_nas[i];
                            double wf = wb * pw_nas[i] + (1 - wb) * y1f;
                            pw_nas[i] = wf;
                            Push(nf_hist, i, wf);
                        }
                        if (i == 0)
                        {
                            Push(nb_hist, i, b_nas[i]);
                        }
                        else
                        {
                            double y1b = (1 - lbn) * b_nas[i] + lbn * pb_nas[i];
                            double wbi = wb * bw_nas[i] + (1 - wb) * y1b;
                            bw_nas[i] = wbi;
                            Push(nb_hist, i, wbi);
                        }
                        nfa[i] = Tap(nf_hist, i, wt, 10);
                        nba[i] = Tap(nb_hist, i, wt, 10);
                    }
                double pl = (1 - t) * PL[fr] + t * PL[nxt];
                double q = ((1 - t) * Q[fr] + t * Q[nxt]) * qmul;
                double a_rest = (1 - t) * ag0[fr] + t * ag0[nxt];
                double gap = (1 - t) * chink[fr] + t * chink[nxt];
                double rg = (1 - t) * register[fr] + t * register[nxt];
                gap += rg * reg_par[6];
                double g_asp = (1 - t) * asp_gain[fr] + t * asp_gain[nxt];
                double afc = (1 - t) * asp_fc_t[fr] + t * asp_fc_t[nxt];
                if (afc < 10.0) afc = 10.0;   // floor: the normalization below diverges as fc -> 0
                double lp_a = Math.Exp(-2.0 * Math.PI * afc / fs);
                double g_fric = (1 - t) * fric_gain[fr] + t * fric_gain[nxt];
                double target = (1 - t) * f0[fr] + t * f0[nxt];
                a_rest += rg * reg_par[5];
                double g_exp = ((1 - t) * expansion[fr] + t * expansion[nxt]) * K.EXPAND_G / (EXPAND_TO - EXPAND_FROM);
                double Ae = area[0];
                asp_lp = lp_a * asp_lp + (1.0 - lp_a) * rng.Gauss();
                asp_lp2 = lp_a * asp_lp2 + (1.0 - lp_a) * asp_lp;
                asp_lp3 = lp_a * asp_lp3 + (1.0 - lp_a) * asp_lp2;
                // normalize the 3-stage cascade to white-noise RMS: the exact
                // variance integral (stages are correlated, so this is NOT the
                // one-stage factor cubed)
                double b2 = lp_a * lp_a;
                double om = 1.0 - b2;
                double i6 = 6.0 * b2 / (om * om * om * om) + 6.0 * b2 * b2 / (om * om * om * om * om)
                    + 1.0 / (om * om * om);
                double om1 = 1.0 - lp_a;
                double nz_a = asp_lp3 * (1.0 / (om1 * om1 * om1 * Math.Sqrt(i6)));

                // ---- glottal area ----
                double a1, a2, neg1, neg2, cf1, cf2;
                double asy = (1 - t) * asym[fr] + t * asym[nxt];
                bool sym = asy == 0.0 && x1r == x1 && v1r == v1 && x2r == x2 && v2r == v2;
                if (forced == 1)
                {
                    double famp = (1 - t) * forced_amp[fr] + t * forced_amp[nxt];
                    phase += target * dt;
                    if (phase > 1.0) phase -= 1.0;
                    a1 = a_rest + famp * Math.Sin(2 * Math.PI * phase);
                    a2 = a1;
                    neg1 = neg2 = cf1 = cf2 = 0.0;
                }
                else
                {
                    double tp = (1 - t) * taper[fr] + t * taper[nxt];
                    if (sym)
                    {
                        (a1, neg1, cf1) = Tapered(a_rest + 2.0 * K.LG * x1, tp);
                        (a2, neg2, cf2) = Tapered(a_rest + 2.0 * K.LG * x2, tp);
                    }
                    else
                    {
                        (a1, neg1, cf1) = Tapered(a_rest + K.LG * (x1 + x1r), tp);
                        (a2, neg2, cf2) = Tapered(a_rest + K.LG * (x2 + x2r), tp);
                    }
                }
                double amin = a1 < a2 ? a1 : a2;
                double ag = (amin > 0.0 ? amin : 0.0) + gap;

                // ---- glottal flow, Eq. (5) ----
                double fsubN = vl ? sfa[n_sub - 1] : f_sub[n_sub - 1];
                double bsup0 = vl ? ba[0] : b_sup[0];
                double ps_in = sub_on == 1 ? fsubN : 0.5 * pl;
                double pe_in = supra_on == 1 ? bsup0 : 0.0;
                double A_star_inv = 0.0;
                if (sub_on == 1) A_star_inv += 1.0 / As;
                if (supra_on == 1) A_star_inv += 1.0 / Ae;
                double rv = 0.0;
                double dth = 1.0;
                if (viscous == 1 && forced == 0)
                {
                    dth = K.IF_D1 * (1.0 + rg * (reg_par[1] - 1.0)) + K.IF_D2 * (1.0 + rg * (reg_par[2] - 1.0));
                    rv = ag > 1e-6 ? 12.0 * K.RHO * K.NU * dth * K.LG * K.LG / (ag * ag * ag) : 1e12;
                }
                double ug = GlottalFlow(ag, A_star_inv, ps_in - pe_in, rv);

                double ps_out = fsubN - rc / As * ug;
                double pe_out = bsup0 + rc / Ae * ug;
                double amp = TurbAmp(ug, ag, g_asp * K.ASPIRATION_SCALE);
                env_a += (amp - env_a) * (amp > env_a ? ka_t : kd_t);
                pe_out += 0.5 * env_a * nz_a;
                double Ps = sub_on == 1 ? fsubN + ps_out : pl;
                double Pe = supra_on == 1 ? bsup0 + pe_out : 0.0;

                // ---- vocal fold mechanics (two-mass, Q-scaled) ----
                if (forced == 0)
                {
                    double rm = 1.0 + rg * (reg_par[0] - 1.0);
                    double kcm = 1.0 + rg * (reg_par[3] - 1.0);
                    double d1 = K.IF_D1 * (1.0 + rg * (reg_par[1] - 1.0));
                    double d2 = K.IF_D2 * (1.0 + rg * (reg_par[2] - 1.0));
                    double zr = 1.0 + rg * (reg_par[4] - 1.0);
                    double P1, P2;
                    if (amin > 0.0)
                    {
                        double ua = ug / a1;
                        P1 = Ps - 0.5 * K.RHO * (ua * ua);
                        if (viscous == 1 && rv < 1e11)
                        {
                            double sh = a1 > ag ? (ag / a1) : 1.0;
                            P1 -= 0.5 * rv * ug * (d1 / dth) * sh * sh * sh;
                        }
                        P2 = Pe;
                    }
                    else
                    {
                        P1 = Ps;
                        P2 = Pe;
                    }
                    double F1 = K.LG * d1 * P1;
                    double F2 = K.LG * d2 * P2;
                    double ab = (a_rest - K.ABD_DAMP_START) / K.ABD_DAMP_SPAN;
                    ab = ab < 0.0 ? 0.0 : (ab > 1.0 ? 1.0 : ab);
                    double eta = K.IF_ETA_K * (1.0 + rg * (reg_par[7] - 1.0));
                    if (sym)
                    {
                        var (acc1, acc2) = FoldAcc(x1, v1, x2, v2, q, rm, kcm, zr, eta, F1, F2, ab, neg1, neg2, cf1, cf2);
                        v1 += acc1 * dt;
                        v2 += acc2 * dt;
                        x1 += v1 * dt;
                        x2 += v2 * dt;
                        x1r = x1; v1r = v1; x2r = x2; v2r = v2;
                    }
                    else
                    {
                        var (acc1, acc2) = FoldAcc(x1, v1, x2, v2, q * (1.0 + asy), rm, kcm, zr, eta, F1, F2, ab, neg1, neg2, cf1, cf2);
                        var (acc1r, acc2r) = FoldAcc(x1r, v1r, x2r, v2r, q * (1.0 - asy), rm, kcm, zr, eta, F1, F2, ab, neg1, neg2, cf1, cf2);
                        v1 += acc1 * dt;
                        v2 += acc2 * dt;
                        x1 += v1 * dt;
                        x2 += v2 * dt;
                        v1r += acc1r * dt;
                        v2r += acc2r * dt;
                        x1r += v1r * dt;
                        x2r += v2r * dt;
                    }

                    count += 1.0;
                    x_mean += 0.0005 * (x1 - x_mean);
                    double dev = x1 - x_mean;
                    if (prev_dev < 0.0 && dev >= 0.0)
                    {
                        double period = count - last_cross;
                        double meas = period > 0 ? fs / period : 0.0;
                        if (40.0 < meas && meas < 2000.0) f0_meas = meas;
                        if (pitch_lock == 1 && target / K.LOCK_CAPTURE < meas && meas < target * K.LOCK_CAPTURE)
                        {
                            qmul *= Math.Exp(K.LOCK_GAIN * Math.Log(target / meas));
                            if (qmul < 0.4) qmul = 0.4;
                            else if (qmul > 2.5) qmul = 2.5;
                        }
                        last_cross = count;
                        g_par = 1.0 - g_par;
                        if (g_par == 0.0) g_start = count;
                        if (period > 0) g_per = period;
                    }
                    prev_dev = dev;
                }

                // ---- subglottal scattering ----
                nf_sub[0] = r_lung * (vl ? sba[0] : b_sub[0]) + 0.5 * (1.0 - r_lung) * pl;
                for (int i = 0; i < n_sub - 1; i++)
                {
                    double fi = vl ? sfa[i] * (sr == 1.0 ? att_sub[i] : 1.0 - sr * (1.0 - att_sub[i])) : f_sub[i] * att_sub[i];
                    double bi = vl ? sba[i + 1] * (sr == 1.0 ? att_sub[i + 1] : 1.0 - sr * (1.0 - att_sub[i + 1])) : b_sub[i + 1] * att_sub[i + 1];
                    nf_sub[i + 1] = (1.0 + r_sub[i]) * fi - r_sub[i] * bi;
                    nb_sub[i] = r_sub[i] * fi + (1.0 - r_sub[i]) * bi;
                }
                nb_sub[n_sub - 1] = ps_out;

                // ---- ventricular folds ----
                double ven = (1 - t) * vent[fr] + t * vent[nxt];
                double p_vn = 0.0;
                if (ven > 0.0)
                {
                    double fv = ((1 - t) * vent_ratio[fr] + t * vent_ratio[nxt]) * (f0_meas > 40.0 ? f0_meas : target);
                    double wv = 2.0 * Math.PI * fv;
                    double kv = K.VENT_M * (wv * wv);
                    double av = ven + 2.0 * K.VENT_L * xv;
                    double a_eff = av > 1e-4 ? av : 1e-4;
                    if (a_eff > area[iv]) a_eff = area[iv];
                    double Uv = (f_sup[iv] - b_sup[iv]) * a_eff / rc;
                    double p_c = f_sup[iv - 1] + b_sup[iv - 1];
                    if (Uv > 0.0)
                    {
                        double ua = Uv / a_eff;
                        p_c -= 0.5 * K.RHO * (ua * ua);
                    }
                    double fcv = 0.0;
                    if (av < 0.0)
                    {
                        double dv = -av / (2.0 * K.VENT_L);
                        fcv = 3.0 * kv * dv * (1.0 + K.IF_ETA_H * dv * dv);
                    }
                    double rvv = 2.0 * K.VENT_ZETA * Math.Sqrt(K.VENT_M * kv);
                    vv += (K.VENT_L * K.VENT_D * p_c - rvv * vv - kv * xv + fcv) / K.VENT_M * dt;
                    xv += vv * dt;
                    area[iv] = a_eff;
                    att_sup[iv] = vl ? 1.0 - sr * 0.0025 / Math.Sqrt(a_eff) : 1.0 - 0.0025 / Math.Sqrt(a_eff);
                    double g_vn = (1 - t) * vent_noise[fr] + t * vent_noise[nxt];
                    if (g_vn > 0.0)
                    {
                        vn_lp = 0.5 * vn_lp + 0.5 * rng.Gauss();
                        p_vn = TurbAmp(Uv, a_eff, g_vn) * vn_lp * 1.15;
                    }
                }
                else
                {
                    xv = 0.0;
                    vv = 0.0;
                }
                double grw = (1 - t) * growl[fr] + t * growl[nxt];
                if (grw > 0.0 && g_per > 0.0)
                {
                    double ph = (count - g_start) / (2.0 * g_per);
                    if (0.0 <= ph && ph < 1.0)
                    {
                        double bump = grw * Math.Sqrt(0.5 - 0.5 * Math.Cos(2.0 * Math.PI * ph));
                        for (int di = -K.GROWL_SPAN; di < K.GROWL_SPAN + 1; di++)
                        {
                            int ii = iv + di;
                            if (ii < 1 || ii >= n_sup) continue;
                            double ag_v = area[ii] * (1.0 - bump);
                            if (ag_v < 1e-4) ag_v = 1e-4;
                            if (ag_v < area[ii])
                            {
                                area[ii] = ag_v;
                                att_sup[ii] = vl ? 1.0 - sr * 0.0025 / Math.Sqrt(ag_v) : 1.0 - 0.0025 / Math.Sqrt(ag_v);
                            }
                        }
                    }
                    double g_vn2 = (1 - t) * vent_noise[fr] + t * vent_noise[nxt];
                    if (g_vn2 > 0.0 && ven <= 0.0)
                    {
                        vn_lp = 0.5 * vn_lp + 0.5 * rng.Gauss();
                        double Uv = (f_sup[iv] - b_sup[iv]) * area[iv] / rc;
                        p_vn = TurbAmp(Uv, area[iv], g_vn2) * vn_lp * 1.15;
                    }
                }

                // ---- supraglottal junctions ----
                int imin = n_epi;
                for (int i = n_epi; i < n_sup; i++)
                    if (area[i] < area[imin]) imin = i;
                int j_exit = -1;
                double p_fric = 0.0;
                double Amin = area[imin];
                if (Amin < K.NOISE_AREA)
                {
                    j_exit = n_sup - 1;
                    for (int i = imin; i < n_sup - 1; i++)
                    {
                        if (area[i + 1] >= 2.0 * Amin)
                        {
                            j_exit = i;
                            break;
                        }
                    }
                    double U = (f_sup[imin] - b_sup[imin]) * Amin / rc;
                    u_jet = a_jet * u_jet + (1.0 - a_jet) * U;
                    U = u_jet;
                    double vj = Math.Abs(U) / Amin;
                    double dj = Math.Sqrt(4.0 * Amin / Math.PI);
                    double fc = K.STROUHAL * vj / dj;
                    if (fc < 400.0) fc = 400.0;
                    else if (fc > 9000.0) fc = 9000.0;
                    double lpj = Math.Exp(-2.0 * Math.PI * fc / fs);
                    fric_lp2 = lpj * fric_lp2 + (1.0 - lpj) * rng.Gauss();
                    fric_lp3 = lpj * fric_lp3 + (1.0 - lpj) * fric_lp2;
                    nz_f = fric_lp3 * Math.Sqrt((1.0 + lpj) / (1.0 - lpj)) * 1.6;
                    double ampf = TurbAmp(U, Amin, g_fric * SiteWeight(Amin));
                    env_f += (ampf - env_f) * (ampf > env_f ? ka_t : kd_t);
                    p_fric = env_f * nz_f;
                }
                else
                {
                    env_f -= env_f * kd_t;
                    u_jet = 0.0;
                }

                nf_sup[0] = pe_out;
                double p_velum = 0.0;
                double u_wall = 0.0;
                for (int i = 0; i < n_sup - 1; i++)
                {
                    double fi, bi;
                    if (vl)
                    {
                        fi = fa[i] * att_sup[i];
                        bi = ba[i + 1] * att_sup[i + 1];
                    }
                    else
                    {
                        double y1f = (1 - lb) * f_sup[i] + lb * pf_sup[i];
                        double y1b = (1 - lb) * b_sup[i + 1] + lb * pb_sup[i + 1];
                        double wf = wb * pw_sup[i] + (1 - wb) * y1f;
                        double wbi = wb * bw_sup[i + 1] + (1 - wb) * y1b;
                        fi = wf * att_sup[i];
                        bi = wbi * att_sup[i + 1];
                        pw_sup[i] = wf;
                        bw_sup[i + 1] = wbi;
                    }
                    double AL = area[i];
                    double AR = area[i + 1];
                    double num = 2.0 * (AL * fi + AR * bi);
                    double den = AL + AR;
                    double bn = 0.0;
                    if (i == J)
                    {
                        bn = (vl ? nba[0] : b_nas[0]) * att_nas[0];
                        num += 2.0 * nas[0] * bn;
                        den += nas[0];
                    }
                    for (int kb = 0; kb < n_br; kb++)
                    {
                        if (j_br[kb] == i && a_br[kb] > 1e-4)
                        {
                            bb_br[kb] = b_br[kb * BM] * (1.0 - 0.0025 / Math.Sqrt(a_br[kb]));
                            num += 2.0 * a_br[kb] * bb_br[kb];
                            den += a_br[kb];
                        }
                    }
                    if (walls > 0.0)
                    {
                        double S = vl ? Math.Sqrt(Math.PI * 0.5 * (AL + AR)) * 2.0 * K.SECTION_LEN * sr
                                      : Math.Sqrt(Math.PI * 0.5 * (AL + AR)) * 2.0 * K.SECTION_LEN;
                        num -= rc * S * wall_v[i];
                        u_wall += S * wall_v[i];
                    }
                    if (art_flow == 1)
                        num -= vl ? rc * 0.5 * K.SECTION_LEN * sr * (darea[i] + darea[i + 1])
                                  : rc * 0.5 * K.SECTION_LEN * (darea[i] + darea[i + 1]);
                    double PJ = num / den;
                    if (g_exp > 0.0 && PJ > 0.0 && EXPAND_FROM <= i && i < EXPAND_TO)
                        PJ = num / (den + rc * g_exp);
                    nf_sup[i + 1] = PJ - bi;
                    nb_sup[i] = PJ - fi;
                    if (i == J)
                    {
                        nf_nas[0] = PJ - bn;
                        p_velum = PJ;
                    }
                    for (int kb = 0; kb < n_br; kb++)
                        if (j_br[kb] == i && a_br[kb] > 1e-4)
                            nf_br[kb * BM] = PJ - bb_br[kb];
                    if (walls > 0.0)
                    {
                        wall_v[i] += dt * (PJ - K.WALL_R * walls * wall_v[i] - K.WALL_K * wall_x[i]) / K.WALL_M;
                        wall_x[i] += dt * wall_v[i];
                    }
                    if (i == j_exit)
                    {
                        nf_sup[i + 1] += 0.5 * p_fric;
                        nb_sup[i] -= 0.5 * p_fric;
                    }
                    if (i == iv && p_vn != 0.0)
                    {
                        nf_sup[i + 1] += 0.5 * p_vn;
                        nb_sup[i] -= 0.5 * p_vn;
                    }
                }

                // ---- lip radiation ----
                double ALl = area[n_sup - 1];
                var (c0, c1, dd1) = RadiationCoeffs(ALl, fs);
                double inc;
                if (vl)
                {
                    inc = fa[n_sup - 1] * att_sup[n_sup - 1];
                }
                else
                {
                    double y1f = (1 - lb) * f_sup[n_sup - 1] + lb * pf_sup[n_sup - 1];
                    double wf = wb * pw_sup[n_sup - 1] + (1 - wb) * y1f;
                    pw_sup[n_sup - 1] = wf;
                    inc = wf * att_sup[n_sup - 1];
                }
                if (j_exit == n_sup - 1) inc += 0.5 * p_fric;
                double refl = c0 * inc + lip_z;
                lip_z = c1 * inc - dd1 * refl;
                nb_sup[n_sup - 1] = refl;
                double u_lip = (inc - refl) * ALl / rc;

                // ---- side branches ----
                for (int kb = 0; kb < n_br; kb++)
                {
                    long L_b = br_len[kb];
                    if (a_br[kb] <= 1e-4 || L_b < 1)
                    {
                        for (int m = 0; m < BM; m++)
                        {
                            nf_br[kb * BM + m] = 0.0;
                            nb_br[kb * BM + m] = 0.0;
                        }
                        continue;
                    }
                    double abr = 1.0 - 0.0025 / Math.Sqrt(a_br[kb]);
                    for (int m = 0; m < L_b - 1; m++)
                    {
                        nf_br[kb * BM + m + 1] = f_br[kb * BM + m] * abr;
                        nb_br[kb * BM + m] = b_br[kb * BM + m + 1] * abr;
                    }
                    nb_br[kb * BM + (int)L_b - 1] = f_br[kb * BM + (int)L_b - 1] * abr;
                }
                // ---- nasal tract ----
                for (int i = 0; i < n_nas - 1; i++)
                {
                    double fi, bi;
                    if (vl)
                    {
                        fi = nfa[i] * att_nas[i];
                        bi = nba[i + 1] * att_nas[i + 1];
                    }
                    else
                    {
                        double y1f = (1 - lbn) * f_nas[i] + lbn * pf_nas[i];
                        double y1b = (1 - lbn) * b_nas[i + 1] + lbn * pb_nas[i + 1];
                        double wf = wb * pw_nas[i] + (1 - wb) * y1f;
                        double wbi = wb * bw_nas[i + 1] + (1 - wb) * y1b;
                        fi = wf * att_nas[i];
                        bi = wbi * att_nas[i + 1];
                        pw_nas[i] = wf;
                        bw_nas[i + 1] = wbi;
                    }
                    double r = (nas[i] - nas[i + 1]) / (nas[i] + nas[i + 1]);
                    nf_nas[i + 1] = (1.0 + r) * fi - r * bi;
                    nb_nas[i] = r * fi + (1.0 - r) * bi;
                }
                double AN = nas[n_nas - 1];
                var (nc0, nc1, nd1) = RadiationCoeffs(AN, fs);
                double inc_n = (vl ? nfa[n_nas - 1] : f_nas[n_nas - 1]) * att_nas[n_nas - 1];
                double refl_n = nc0 * inc_n + nose_z;
                nose_z = nc1 * inc_n - nd1 * refl_n;
                nb_nas[n_nas - 1] = refl_n;
                double u_nose = (inc_n - refl_n) * AN / rc;

                // ---- commit ----
                for (int i = 0; i < n_sub; i++)
                {
                    f_sub[i] = nf_sub[i];
                    b_sub[i] = nb_sub[i];
                }
                for (int i = 0; i < n_sup; i++)
                {
                    pf_sup[i] = f_sup[i];
                    pb_sup[i] = b_sup[i];
                    f_sup[i] = nf_sup[i];
                    b_sup[i] = nb_sup[i];
                }
                for (int i = 0; i < n_nas; i++)
                {
                    pf_nas[i] = f_nas[i];
                    pb_nas[i] = b_nas[i];
                    f_nas[i] = nf_nas[i];
                    b_nas[i] = nb_nas[i];
                }
                Array.Copy(nf_br, f_br, n_br * BM);
                Array.Copy(nb_br, b_br, n_br * BM);

                if (k % 4 == 0)
                {
                    for (int i = 0; i < n_sub; i++)
                    {
                        double pp = f_sub[i] + b_sub[i];
                        sum_p[i] += pp;
                        sum_p2[i] += pp * pp;
                    }
                    for (int i = 0; i < n_sup; i++)
                    {
                        double pp = f_sup[i] + b_sup[i];
                        sum_p[n_sub + i] += pp;
                        sum_p2[n_sub + i] += pp * pp;
                    }
                    for (int i = 0; i < n_nas; i++)
                    {
                        double pp = f_nas[i] + b_nas[i];
                        sum_p[n_sub + n_sup + i] += pp;
                        sum_p2[n_sub + n_sup + i] += pp * pp;
                    }
                }
                nose_lp1 = a_nlp * nose_lp1 + (1.0 - a_nlp) * u_nose;
                nose_lp2 = a_nlp * nose_lp2 + (1.0 - a_nlp) * nose_lp1;
                double u_out = u_lip + nose_lp2 + K.WALL_RADIATION * u_wall;
                out_[0 * nOutCols + k] = (u_out - prev_u_out) * fs;
                out_[6 * nOutCols + k] = u_nose;
                prev_u_out = u_out;
                out_[1 * nOutCols + k] = ug;
                out_[2 * nOutCols + k] = forced == 0 ? amin : a1;
                out_[3 * nOutCols + k] = Ps;
                out_[4 * nOutCols + k] = Pe;
                out_[5 * nOutCols + k] = x1;
                out_[7 * nOutCols + k] = p_velum;
                out_[8 * nOutCols + k] = x2;
                energy[0] += pl * ug;
                energy[1] += ((inc * inc - refl * refl) * ALl + (inc_n * inc_n - refl_n * refl_n) * AN) / rc;
                energy[2] += 1.0;
                k++;
            }
        }

        state[0] = x1; state[1] = v1; state[2] = x2; state[3] = v2;
        state[22] = x1r; state[23] = v1r; state[24] = x2r; state[25] = v2r;
        state[26] = xv; state[27] = vv; state[28] = vn_lp;
        state[29] = g_par; state[30] = g_start; state[31] = g_per;
        state[4] = phase; state[5] = lip_z;
        state[6] = qmul; state[7] = x_mean; state[8] = count; state[9] = last_cross;
        state[10] = nose_z; state[11] = prev_u_out;
        state[12] = fric_lp2; state[13] = asp_lp; state[32] = asp_lp2; state[33] = asp_lp3;
        if (count - last_cross > fs / 40.0) f0_meas = 0.0;
        state[14] = prev_dev; state[15] = f0_meas;
        state[16] = fric_lp3;
        state[17] = env_f; state[18] = env_a;
        state[19] = nose_lp1; state[20] = nose_lp2;
        state[21] = u_jet;
        for (int i = 0; i < n_sub; i++) snap[i] = f_sub[i] + b_sub[i];
        for (int i = 0; i < n_sup; i++) snap[n_sub + i] = f_sup[i] + b_sup[i];
        for (int i = 0; i < n_nas; i++) snap[n_sub + n_sup + i] = f_nas[i] + b_nas[i];
        int mm = (k + 3) / 4;
        if (mm > 0)
        {
            for (int i = 0; i < n_tot; i++)
            {
                double mu = sum_p[i] / mm;
                double v = sum_p2[i] / mm - mu * mu;
                prms[i] = v > 0.0 ? Math.Sqrt(v) : 0.0;
            }
        }
    }
}
