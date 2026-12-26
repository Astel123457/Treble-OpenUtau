namespace Nlsf;

/// <summary>Tract geometry helpers (nlsf/tract.py).</summary>
public static class Tract
{
    public static readonly double TRACT_LEN = K.N_SUPRA * K.SECTION_LEN;

    public static double[] SubglottalAreas(double area = K.A_SUB)
    {
        var a = new double[K.N_SUB];
        Array.Fill(a, area);
        return a;
    }

    public static double[] NasalAreas()
    {
        var x = Np.Linspace(0, 1, K.N_NASAL);
        var A = new double[K.N_NASAL];
        for (int i = 0; i < x.Length; i++)
        {
            double c = Math.Clamp(x[i] / 0.85, 0, 1);
            A[i] = 1.5 + 1.6 * Math.Pow(Math.Sin(Math.PI * c), 1.5);
        }
        double last = 0;
        for (int i = 0; i < x.Length; i++) if (x[i] <= 0.8) last = A[i];
        double[] xp = { 0.8, 1.0 }, fp = { last, 0.9 };
        for (int i = 0; i < x.Length; i++) if (x[i] > 0.8) A[i] = Np.Interp(x[i], xp, fp);
        return A;
    }

    /// <summary>The 'neutral' shape: uniform 3 cm^2 with a 0.5 cm^2 epilarynx.</summary>
    public static double[] Neutral()
    {
        var a = new double[K.N_SUPRA];
        for (int i = 0; i < a.Length; i++) a[i] = Math.Exp(Math.Log(K.A_TRACT));
        for (int i = 0; i < K.N_EPI; i++) a[i] = 0.5;
        return a;
    }

    /// <summary>Resample one area function to n sections (linear in area, along normalised length).</summary>
    public static double[] Resample(double[] areas, int n)
    {
        int m = areas.Length;
        if (m == n) return (double[])areas.Clone();
        var src = new double[m];
        for (int i = 0; i < m; i++) src[i] = (i + 0.5) / m;
        var o = new double[n];
        for (int i = 0; i < n; i++) o[i] = Np.Interp((i + 0.5) / n, src, areas);
        return o;
    }

    public static double PharynxShare(double pharynx = 1.0)
    {
        double b = (double)K.VELUM_JUNCTION / K.N_SUPRA;
        return b * pharynx / (b * pharynx + 1.0 - b);
    }

    /// <summary>Re-proportion one area function so its pharynx takes PharynxShare(pharynx) of the length.</summary>
    public static double[] Warp(double[] areas, double pharynx = 1.0)
    {
        if (Math.Abs(pharynx - 1.0) < 1e-9) return areas;
        int m = areas.Length;
        double b = (double)K.VELUM_JUNCTION / K.N_SUPRA, b2 = PharynxShare(pharynx);
        var src = new double[m];
        for (int i = 0; i < m; i++) src[i] = (i + 0.5) / m;
        var o = new double[m];
        for (int i = 0; i < m; i++)
        {
            double s = (i + 0.5) / m;
            double u = s < b2 ? s / b2 * b : b + (s - b2) / (1 - b2) * (1 - b);
            o[i] = Np.Interp(u, src, areas);
        }
        return o;
    }

    public readonly record struct Geometry(int NSup, int NSub, int NNas, int VelJ, int NEpi);

    public static Geometry ScaledGeometry(double scale, double hfLoss = 0.0, double pharynx = 1.0)
    {
        double kLen = scale / (1.0 + hfLoss);
        int N(double kk) => Math.Max(4, (int)Np.Round(kk * kLen));
        double share = PharynxShare(pharynx) / ((double)K.VELUM_JUNCTION / K.N_SUPRA);
        return new Geometry(N(K.N_SUPRA), N(K.N_SUB), N(K.N_NASAL), N(K.VELUM_JUNCTION * share), N(K.N_EPI * share));
    }
}
