namespace Nlsf;

/// <summary>The variable-length tract's per-section tables (stream.stretch_table): for each
/// stretch sr = 1, 1 + Step, ... Max, an extra one-zero lowpass kap and a cubic Lagrange delay
/// eps (kap + eps = (1 + lb)(sr - 1)) adding the loss, at RefHz, of sr - 1 more fixed sections
/// with lowpass lb. Found by a bounded golden-section search (scipy: Brent), so they match the
/// Python tables to the search tolerance, not bit for bit.</summary>
public static class Stretch
{
    public const double Step = 0.005, Max = 1.5;
    static readonly double[] RefHz = { 4000.0, 8000.0, 11000.0 };

    static double OneZero(double c, double w) => Math.Sqrt(Math.Pow(1 - c + c * Math.Cos(w), 2) + Math.Pow(c * Math.Sin(w), 2));

    static double Lagrange(double e, double w)
    {
        double[] h = { (e - 1) * (e - 2) * (e - 3) / -6, e * (e - 2) * (e - 3) / 2, e * (e - 1) * (e - 3) / -2, e * (e - 1) * (e - 2) / 6 };
        double re = 0, im = 0;
        for (int k = 0; k < 4; k++) { re += h[k] * Math.Cos(k * w); im -= h[k] * Math.Sin(k * w); }
        return Math.Sqrt(re * re + im * im);
    }

    public static (double[] kap, double[] eps) Table(double lb)
    {
        var w = RefHz.Select(f => 2 * Math.PI * f / K.FS_SIM).ToArray();
        var section = w.Select(x => Math.Log(OneZero(lb, x))).ToArray();
        int n = (int)Math.Round((Max - 1.0) / Step) + 1;
        var kap = new double[n]; var eps = new double[n];
        for (int i = 1; i < n; i++)
        {
            double sr = 1.0 + i * Step;
            double total = (1 + lb) * (sr - 1);
            double Err(double c)
            {
                double s = 0;
                for (int k = 0; k < w.Length; k++)
                {
                    double d = Math.Log(OneZero(c, w[k])) + Math.Log(Lagrange(total - c, w[k])) - (sr - 1) * section[k];
                    s += d * d;
                }
                return s;
            }
            double a = 0.0, b = Math.Min(total, 0.5), g = (Math.Sqrt(5) - 1) / 2;
            double x1 = b - g * (b - a), x2 = a + g * (b - a), f1 = Err(x1), f2 = Err(x2);
            while (b - a > 1e-12)
            {
                if (f1 < f2) { b = x2; x2 = x1; f2 = f1; x1 = b - g * (b - a); f1 = Err(x1); }
                else { a = x1; x1 = x2; f1 = f2; x2 = a + g * (b - a); f2 = Err(x2); }
            }
            kap[i] = (a + b) / 2;
            eps[i] = total - kap[i];
        }
        return (kap, eps);
    }

    /// <summary>[tract (supraglottal, subglottal, nasal), kap / eps, step] for a voice.</summary>
    public static double[,,] Tables(double hfLoss, double nasalLb)
    {
        var tabs = new[] { Table(hfLoss), Table(0.0), Table(nasalLb) };
        int n = tabs[0].kap.Length;
        var o = new double[3, 2, n];
        for (int t = 0; t < 3; t++)
            for (int i = 0; i < n; i++) { o[t, 0, i] = tabs[t].kap[i]; o[t, 1, i] = tabs[t].eps[i]; }
        return o;
    }
}
