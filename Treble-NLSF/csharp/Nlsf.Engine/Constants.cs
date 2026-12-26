namespace Nlsf;

/// <summary>Physical constants and default geometry (CGS units), as nlsf/constants.py
/// and the module constants of nlsf/engine.py. Values must stay identical to the
/// Python ones: the port is checked bit for bit against them.</summary>
public static class K
{
    public const double RHO = 0.00114;          // air density, g/cm^3
    public const double C = 35000.0;            // speed of sound, cm/s
    public const double KT = 1.1;               // transglottal pressure coefficient

    public const int FS_OUT = 44100;
    public const int OVERSAMPLE = 2;
    public const int FS_SIM = FS_OUT * OVERSAMPLE;
    public static readonly double SECTION_LEN = C / FS_SIM;

    public const int N_SUB = 36;
    public const int N_SUPRA = 44;
    public const int N_EPI = 8;
    public const double A_SUB = 3.0;
    public const double A_TRACT = 3.0;
    public const int VELUM_JUNCTION = 21;
    public const int N_NASAL = 28;

    public const double NU = 0.15;
    public const double RE_CRIT = 1800.0;
    public const double NOISE_GAIN = 2e-6;
    public const double NOISE_AREA = 0.4;
    public const double ASPIRATION_SCALE = 0.6;

    public const double WALL_M = 2.2;
    public const double WALL_R = 1600.0;
    public const double WALL_K = 3.0e5;
    public const double LOSS_LP = 0.3;

    // engine.py
    public const double IF_M1 = 0.125, IF_M2 = 0.025;
    public const double IF_K1 = 80000.0, IF_K2 = 8000.0, IF_KC = 25000.0;
    public const double IF_D1 = 0.25, IF_D2 = 0.05;
    public const double IF_ETA_K = 100.0, IF_ETA_H = 500.0;
    public const double IF_ZETA1 = 0.1, IF_ZETA2 = 0.6;
    public const double IF_ZETA_CLOSED = 1.0;
    public static readonly double[] FALSETTO = { 0.8, 0.4, 0.2, 0.5, 0.75, 0.0, 0.0, 1.0 };
    public const double LG = 1.4;
    public const double STROUHAL = 0.25;
    public const double ABD_DAMP = 3.0, ABD_DAMP_START = 0.13, ABD_DAMP_SPAN = 0.10;
    public const int N_STATE = 34;   // 22-25: the right fold (asymmetry); 26-28 ventricular folds; 29-31 growl
    public const double TURB_ATTACK = 0.0, TURB_DECAY = 0.0;
    public const double EXPAND_G = 0.03;
    public const double LOCK_GAIN = 0.25;
    public const double WALL_RADIATION = 0.3;
    public const double NASAL_LOSS = 0.012, NASAL_HF = 0.0, NASAL_LP = 0.0;
    public const double FRIC_FLOW_LP = 500.0;
    // ventricular folds (engine.VENT_*)
    public const double VENT_M = 0.05, VENT_L = 1.4, VENT_D = 0.25, VENT_ZETA = 0.2, VENT_POS = 0.25;
    public const int GROWL_SPAN = 2;
    /// <summary>Pitch-lock capture range: the servo engages while the measured cycle is within
    /// this factor of the target. Wide enough to recover an octave escape (the folds can pop
    /// into a ~2x mode after a stop closure), which the qmul clamp (0.4..2.5) can just pull
    /// back; narrow enough to ignore vocal fry and other far-off regimes.</summary>
    public const double LOCK_CAPTURE = 2.5;
    public const int N_OUT = 9;

    // stream.py
    public const int HOP = 64;
    public const double ASP_CUTOFF = 1000.0;
    public const double LATERAL_LEN = 1.6;
    public static readonly double FRAME_RATE = (double)FS_SIM / HOP;
    public const int N_BRANCH = 2, BRANCH_MAX = 16;
    public const double STREAM_GAIN = 2.5e-7;
}
