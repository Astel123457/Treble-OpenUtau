namespace Nlsf;

/// <summary>numpy behaviours the port must reproduce exactly.</summary>
public static class Np
{
    /// <summary>np.interp(x, xp, fp) for one point (xp ascending), numpy's formula and
    /// NaN fallback included.</summary>
    public static double Interp(double x, double[] xp, double[] fp)
    {
        int n = xp.Length;
        if (n == 1) return fp[0];
        if (double.IsNaN(x)) return x;
        if (x < xp[0]) return fp[0];
        if (x > xp[n - 1]) return fp[n - 1];
        if (x == xp[n - 1]) return fp[n - 1];
        // binary search: xp[j] <= x < xp[j+1]
        int lo = 0, hi = n - 1;
        while (hi - lo > 1)
        {
            int mid = (lo + hi) >> 1;
            if (x >= xp[mid]) lo = mid; else hi = mid;
        }
        int j = lo;
        if (x == xp[j]) return fp[j];
        double slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
        double r = slope * (x - xp[j]) + fp[j];
        if (double.IsNaN(r))
        {
            r = slope * (x - xp[j + 1]) + fp[j + 1];
            if (double.IsNaN(r) && fp[j] == fp[j + 1]) r = fp[j];
        }
        return r;
    }

    /// <summary>Python round() / np.round(x): half to even.</summary>
    public static double Round(double x) => Math.Round(x, MidpointRounding.ToEven);

    /// <summary>np.round(x, decimals) for decimals &gt;= 0: rint(x * 10^d) / 10^d.</summary>
    public static double Round(double x, int decimals)
    {
        double p = Math.Pow(10.0, decimals);
        return Math.Round(x * p, MidpointRounding.ToEven) / p;
    }

    /// <summary>np.linspace(start, stop, num) (endpoint included).</summary>
    public static double[] Linspace(double start, double stop, int num)
    {
        var y = new double[num];
        int div = num - 1;
        double delta = stop - start;
        double step = delta / div;
        for (int i = 0; i < num; i++) y[i] = i * step + start;
        if (num > 1) y[num - 1] = stop;
        return y;
    }
}
