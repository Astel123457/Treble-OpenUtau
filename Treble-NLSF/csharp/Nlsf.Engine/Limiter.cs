namespace Nlsf;

/// <summary>The bridge's output stage (nlsf/enunu.py limit / soft_limit): a look-ahead
/// peak limiter that keeps |x| under -1 dBFS without distortion, then a soft knee.</summary>
public static class Limiter
{
    public const double LIMIT_CEIL = 0.89, LIMIT_LOOKAHEAD = 0.005, LIMIT_RELEASE = 0.08, KNEE = 0.8;

    public static double[] Limit(double[] x, int fs = 44100)
    {
        int len = x.Length;
        double peak = 0;
        foreach (var v in x) peak = Math.Max(peak, Math.Abs(v));
        if (peak <= LIMIT_CEIL) return x;
        var need = new double[len];
        for (int i = 0; i < len; i++) need[i] = Math.Max(Math.Abs(x[i]) / LIMIT_CEIL, 1.0);
        int n = Math.Max(1, (int)(LIMIT_LOOKAHEAD * fs));
        need = MaxFilter(need, 2 * n + 1);
        need = UniformFilter(need, n);
        double k = Math.Exp(-1.0 / (LIMIT_RELEASE * fs));
        var y = new double[len];
        double e = 0.0;
        for (int i = 0; i < len; i++)
        {
            double a = Math.Log(need[i]);
            e = a > e ? a : e * k;
            y[i] = x[i] * Math.Exp(-e);
        }
        return SoftLimit(y);
    }

    public static double[] SoftLimit(double[] x, double knee = KNEE)
    {
        var y = (double[])x.Clone();
        for (int i = 0; i < y.Length; i++)
        {
            double a = Math.Abs(x[i]);
            if (a > knee) y[i] = Math.Sign(x[i]) * (knee + (1 - knee) * Math.Tanh((a - knee) / (1 - knee)));
        }
        return y;
    }

    /// <summary>scipy.ndimage 'reflect' boundary (d c b a | a b c d | d c b a).</summary>
    private static double At(double[] a, int i)
    {
        int n = a.Length;
        if (n == 1) return a[0];
        int period = 2 * n;
        i %= period;
        if (i < 0) i += period;
        return i < n ? a[i] : a[period - 1 - i];
    }

    /// <summary>scipy.ndimage.maximum_filter1d(a, size) (origin 0, reflect).</summary>
    private static double[] MaxFilter(double[] a, int size)
    {
        int lo = size / 2, hi = size - lo - 1;
        var o = new double[a.Length];
        for (int i = 0; i < a.Length; i++)
        {
            double m = double.NegativeInfinity;
            for (int j = i - lo; j <= i + hi; j++) m = Math.Max(m, At(a, j));
            o[i] = m;
        }
        return o;
    }

    /// <summary>scipy.ndimage.uniform_filter1d(a, size) (origin 0, reflect).</summary>
    private static double[] UniformFilter(double[] a, int size)
    {
        int lo = size / 2, hi = size - lo - 1;
        var o = new double[a.Length];
        double s = 0;
        for (int j = -lo; j <= hi; j++) s += At(a, j);
        for (int i = 0; i < a.Length; i++)
        {
            o[i] = s / size;
            s += At(a, i + hi + 1) - At(a, i - lo);
        }
        return o;
    }
}
