"""Time-domain simulation kernel (numba), variable-length supraglottal tract.

A copy of engine.simulate whose supraglottal sections can stretch: each
section's travelling waves arrive `eps` samples later than in the fixed grid,
read from a 5-sample history: an extra one-zero lowpass kap and cubic
Lagrange interpolation at eps, so each section loses and delays what
`stretch` fixed sections do (sr_kap / sr_eps: tables over the stretch, from
stream.stretch_table). The subglottal and nasal tracts stretch with it
(sr_tabs: their own tables, no lowpass below the glottis, lbn in the nose). stretch[n] >= 1 per control frame (1 = the fixed
grid: the weights are exactly [1, 0, 0, 0] and this is engine.simulate). Wall
surface, displaced air and the per-section loss scale with the stretch. The
tract's length is n_sup * (1 + hf_loss) * SECTION_LEN * stretch: a voice sets
n_sup for the shortest length it will need and stretches from there.

Original description:

Signal chain, all at FS_SIM (88.2 kHz):

  lungs -> subglottal waveguide (36 sec) -> glottis -> supraglottal waveguide
  (44 sec, first 8 = epilarynx) -> lip radiation
                                     \\-- velum -> nasal waveguide (28 sec)
                                                   -> nostril radiation

* Waveguides are Kelly-Lochbaum lines with one sample delay per section
  (Titze 2006b ch. 6; Story 1995). f = wave travelling away from the lungs,
  b = wave travelling back. Pressure p = f + b.
* Every supraglottal junction is solved as a pressure node:
      P_J = (2 * sum(A_k p_in_k) - rho c U_wall) / sum(A_k)
  which is the two-port Kelly-Lochbaum junction when there is no wall flow,
  and the three-port branch at the velum when the nasal port is open.
* Glottal flow uses the interactive closed form of Titze (2008) Eq. (5):
      ug = (ag c / kt) * [ -ag/A* + sqrt((ag/A*)^2 + 4 kt (ps+ - pe-) / (rho c^2)) ]
  with A* = As Ae / (As + Ae) (Eq. 6). Then ps- = ps+ - (rho c / As) ug and
  pe+ = pe- + (rho c / Ae) ug.
* Vocal folds are the Ishizaka-Flanagan (1972) two-mass model scaled by the
  tension factor Q. Mass 1 sees the Bernoulli pressure upstream of flow
  separation and mass 2 sees the supraglottal pressure Pe (level 2).
* Turbulence: wherever the Reynolds number in a section exceeds RE_CRIT, a
  random pressure source NOISE_GAIN * (Re^2 - RE_CRIT^2) is placed at the
  junction just downstream. This gives fricatives, bursts and aspiration.
* Yielding walls: each supraglottal junction has a mass-spring-damper wall
  that absorbs volume velocity. This lets voicing continue briefly during a
  stop closure and widens low formant bandwidths. `walls` is 0 (rigid) or a
  multiplier on the wall damping WALL_R (1 = the default tissue).

Interaction switches reproduce the paper's simulations 1-4:
  sub_on = 0 -> glottis sees ps+ = PL/2 (constant subglottal pressure)
  supra_on = 0 -> glottis sees pe- = 0 (no supraglottal back pressure)
"""
import glob
import os

import numpy as np
from numba import njit


def _drop_stale_cache_unused():
    """numba's on-disk cache only watches this file, but the kernel bakes in
    constants from constants.py. Drop cached builds older than that file."""
    here = os.path.dirname(os.path.abspath(__file__))
    stamp = os.path.getmtime(os.path.join(here, "constants.py"))
    for f in glob.glob(os.path.join(here, "__pycache__", "engine.*.nb[ic]")):
        if os.path.getmtime(f) < stamp:
            try:
                os.remove(f)
            except OSError:
                pass


from .engine import _drop_stale_cache   # noqa: E402,F401  (engine.py already ran it)

from .constants import (ASPIRATION_SCALE, C, KT, NOISE_AREA,
                        NOISE_GAIN, NU, RE_CRIT, RHO, SECTION_LEN, WALL_K,
                        WALL_M, WALL_R)

# Ishizaka & Flanagan (1972) two-mass parameters, per fold, CGS.
IF_M1, IF_M2 = 0.125, 0.025          # g
IF_K1, IF_K2, IF_KC = 80000.0, 8000.0, 25000.0   # dyn/cm
IF_D1, IF_D2 = 0.25, 0.05            # mass thickness, cm
IF_ETA_K, IF_ETA_H = 100.0, 500.0    # spring nonlinearity, 1/cm^2
IF_ZETA1, IF_ZETA2 = 0.1, 0.6        # damping ratios, open
IF_ZETA_CLOSED = 1.0                 # added damping during contact
# Falsetto (register = 1) as multipliers on the modal values: mass, upper
# and lower thickness, coupling stiffness, damping, plus rest-area offset and
# extra posterior chink (both cm^2), and spring nonlinearity (a taut
# ligament limits the excursion)
FALSETTO = (0.8, 0.4, 0.2, 0.5, 0.75, 0.0, 0.0, 1.0)
LG = 1.4                             # vocal fold length, cm
STROUHAL = 0.25                      # frication noise corner = St * v / d
ABD_DAMP, ABD_DAMP_START, ABD_DAMP_SPAN = 3.0, 0.13, 0.10   # see fold damping

# state: x1 v1 x2 v2 phase lip_z qmul x_mean count last_cross nose_z
#        prev_u_out fric_lp asp_lp (32: asp lp stage 2, 33: asp lp stage 3)
N_STATE = 34   # 26-28: ventricular folds (x, v, noise lowpass); 29-31: growl
#                (cycle parity, start of the cycle pair, last cycle length); ... 12 fric noise lp, 13 asp lp, 14 prev dev, 15 measured F0,
#                16 fric lp3, 17 frication envelope, 18 aspiration envelope,
#                19-20 nostril low-pass, 21 smoothed jet flow,
#                22-25 the right fold (x1 v1 x2 v2; 0-3 are the left one)
TURB_ATTACK, TURB_DECAY = 0.0, 0.0   # s: optional build-up/decay of turbulence noise.
# Off: glottal turbulence pulses with every cycle (2.5-5 ms at 200-400 Hz),
# and an 8 ms build-up removed 3-8 dB of fitted breath noise from vowels
EXPAND_G = 0.03   # cm^3/s per dyn/cm^2: ~120 cm^3/s at 0.4 kPa
LOCK_GAIN = 0.25   # pitch lock: tension step per cycle (log of target/measured)
LOCK_CAPTURE = 2.5   # pitch lock engages within this factor of the target: wide enough
                     # to recover an octave escape after a stop closure, too far off to
                     # react to vocal fry
WALL_RADIATION = 0.3   # fraction of wall volume velocity that radiates
# nasal cavity wall loss per section (x 1/sqrt(area)): the real cavity is
# narrow, convoluted and mucosa-lined, so its resonances are broad
NASAL_LOSS = float(os.environ.get("NLSF_NASAL_LOSS", "0.012"))
# extra per-section high-frequency loss in the nose (added to the voice's
# hf_loss): narrow, folded, mucosa-lined passages damp the highs most
NASAL_HF = float(os.environ.get("NLSF_NASAL_HF", "0.0"))
# the nose's soft, convoluted passages damp everything above ~1 kHz far more
# than a smooth tube does (recorded murmurs sit 25-35 dB under the vowel
# above 1.5 kHz): a two-pole low-pass (Hz) on the sound leaving the nostrils
# (0 = off)
NASAL_LP = float(os.environ.get("NLSF_NASAL_LP", "0"))
# frication strength follows the jet's mean flow, low-passed at this corner
# (Hz): the noise it makes shakes the flow at kHz rates, and taking the
# strength from that unsmoothed flow fed the noise back into itself (a
# voiced fricative with a high fitted gain ran away to +44 dB over the vowel)
FRIC_FLOW_LP = 500.0
# ventricular (false) vocal folds: one mass per side in the lower epilarynx, tuned to
# vent_ratio x the measured glottal pitch, driven by the pressure below them less the
# Bernoulli drop in their gap, colliding when they close (growl: closing every second
# glottal cycle, Sakakibara et al. 2004; Bailly, Henrich & Pelorson 2010)
VENT_M = 0.05          # g, per fold
VENT_L = 1.4           # cm, fold length
VENT_D = 0.25          # cm, thickness the pressure acts over
VENT_ZETA = 0.2        # damping ratio
VENT_POS = 0.25        # position: this share of the epilarynx sections above the glottis
GROWL_SPAN = 2         # growl closes iv +-2 sections (~2 cm: ventricular + aryepiglottic folds)
# growl: the ventricular folds closing once every two glottal cycles, locked to the folds'
# own cycles (the kernel's cycle detection), by a raised-cosine bump of depth growl[n] (0..1:
# the share of the section's area they close). A self-oscillating ventricular fold (vent)
# goes from rest straight into chaos on most voices: right for a scream, not for a growl
N_OUT = 9     # rad, ug, ag, Ps, Pe, x1, nostril flow, P at velum junction, x2


@njit(cache=True, fastmath=True)
def _glottal_flow(ag, A_star_inv, dp, rv=0.0):
    """Eq. (5): flow through glottal area ag given incident-wave drive dp,
    generalised with a linear (viscous, Poiseuille) resistance rv:
        kt rho u^2 / (2 ag^2) + (rho c / A* + rv) u = 2 dp
    rv = 0 gives Titze's closed form exactly. Written in the form that
    stays accurate as ag -> 0."""
    if ag <= 0.0:
        return 0.0
    a = KT * RHO / (2.0 * ag * ag)
    b = RHO * C * A_star_inv + rv
    d = 2.0 * dp
    if d >= 0.0:
        return 2.0 * d / (b + np.sqrt(b * b + 4.0 * a * d))
    return 2.0 * d / (b + np.sqrt(b * b - 4.0 * a * d))


@njit(cache=True, fastmath=True)
def _tapered(a_lin, taper):
    """Open area, contact area and contact fraction of a glottis whose width
    varies linearly along the fold length by +-taper (cm) about the mean.

    The paper's simulation model has this anterior-posterior convergence.
    It makes closure progressive (zipper-like) instead of instantaneous,
    which softens the flow corner and the high-frequency buzz.
    """
    m = a_lin / LG
    if taper <= 1e-6:
        if m >= 0.0:
            return a_lin, 0.0, 0.0
        return 0.0, -a_lin, 1.0
    if m >= taper:
        return a_lin, 0.0, 0.0
    if m <= -taper:
        return 0.0, -a_lin, 1.0
    pos = LG * (m + taper) ** 2 / (4.0 * taper)
    neg = LG * (taper - m) ** 2 / (4.0 * taper)
    return pos, neg, (taper - m) / (2.0 * taper)


@njit(cache=True, fastmath=True)
def _fold_acc(x1, v1, x2, v2, q, rm, kcm, zr, eta, F1, F2, ab, neg1, neg2, cf1, cf2):
    """Accelerations of one fold's two masses (Ishizaka-Flanagan, Q-scaled):
    driving forces F1, F2, collision over the contact (neg, cf), springs,
    damping and coupling. Each fold has its own tension q (asymmetry)."""
    m1 = IF_M1 * rm / q
    m2 = IF_M2 * rm / q
    k1 = IF_K1 * q
    k2 = IF_K2 * q
    kc = IF_KC * q * kcm
    z1 = IF_ZETA1 * zr + ABD_DAMP * ab
    z2 = IF_ZETA2 * zr + ABD_DAMP * ab
    fc1 = 0.0
    fc2 = 0.0
    if neg1 > 0.0:      # collision over the part in contact
        z1 += IF_ZETA_CLOSED * cf1
        d = -neg1 / (2.0 * LG)
        fc1 = 3.0 * k1 * d * (1.0 + IF_ETA_H * d * d)
    if neg2 > 0.0:
        z2 += IF_ZETA_CLOSED * cf2
        d = -neg2 / (2.0 * LG)
        fc2 = 3.0 * k2 * d * (1.0 + IF_ETA_H * d * d)
    s1 = k1 * x1 * (1.0 + eta * x1 * x1)
    s2 = k2 * x2 * (1.0 + eta * x2 * x2)
    r1 = 2.0 * z1 * np.sqrt(m1 * k1)
    r2 = 2.0 * z2 * np.sqrt(m2 * k2)
    acc1 = (F1 - r1 * v1 - s1 - fc1 - kc * (x1 - x2)) / m1
    acc2 = (F2 - r2 * v2 - s2 - fc2 - kc * (x2 - x1)) / m2
    return acc1, acc2


@njit(cache=True, fastmath=True)
def _turbulence(U, A, gain, noise):
    """Pressure source for flow U through area A (Reynolds model).
    `noise` is a unit-variance band-limited noise sample."""
    return _turb_amp(U, A, gain) * noise


@njit(cache=True, fastmath=True)
def _turb_amp(U, A, gain):
    """Amplitude of the turbulence pressure source, gain*(Re^2 - Re_c^2)."""
    if U <= 0.0 or A <= 1e-4 or gain <= 0.0:
        return 0.0
    Re = 2.0 * U / (np.sqrt(np.pi * A) * NU)
    if Re <= RE_CRIT:
        return 0.0
    if Re > 4e4:
        Re = 4e4
    return gain * NOISE_GAIN * (Re * Re - RE_CRIT * RE_CRIT)


@njit(cache=True, fastmath=True)
def _site_weight(A):
    """Only real constrictions make frication noise. A wide channel such as
    the epilarynx or the pharynx in /a/ has no obstacle for the jet to hit."""
    w = (NOISE_AREA - A) / (NOISE_AREA - 0.1)
    return 1.0 if w > 1.0 else (0.0 if w < 0.0 else w)


@njit(cache=True, fastmath=True)
def _radiation_coeffs(A, fs):
    """Bilinear-transformed reflection filter of a parallel R-L radiation load."""
    a = np.sqrt(A / np.pi)
    R = 128.0 / (9.0 * np.pi * np.pi)
    L = 8.0 * a / (3.0 * np.pi * C)
    K = 2.0 * fs
    a0 = K * L * (R + 1.0) + R
    return ((K * L * (R - 1.0) - R) / a0, (-K * L * (R - 1.0) - R) / a0,
            (R - K * L * (R + 1.0)) / a0)


@njit(cache=True, fastmath=True, nogil=True)
def simulate(n_run, hop, sub_area, supra_area, nasal_area, velum, PL, Q, ag0, chink,
             forced_amp, f0, asp_gain, fric_gain, expansion, taper, register,
             asym, vent, vent_ratio, vent_noise, growl, reg_par, nas_par, br_area, br_j, br_len, f_br, b_br, vel_j,
             n_epi, hf_loss, wall_loss, sub_on, supra_on,
             forced,
             pitch_lock, walls, fs, seed, asp_fc_t, art_flow, viscous,
             stretch, hf_hist, hb_hist, sr_kap, sr_eps, sr_step,
             sf_hist, sb_hist, nf_hist, nb_hist, sr_tabs,
             f_sub, b_sub, f_sup, b_sup, f_nas, b_nas, wall_x, wall_v,
             pf_sup, pb_sup, pf_nas, pb_nas, pw_sup, bw_sup, pw_nas, bw_nas,
             state, out, energy, snap, prms):
    """Run n_run control frames of `hop` samples each. Control arrays may
    hold one extra frame so the last frame interpolates toward it.

    Per-frame control arrays (linearly interpolated inside a frame):
      supra_area[n, N_SUPRA]  vocal tract area function, glottis to lips
      velum[n]                velopharyngeal port area, cm^2 (0 = closed)
      PL[n]                   lung pressure, dyn/cm^2
      Q[n]                    fold tension factor
      ag0[n]                  rest glottal area, cm^2 (large = abducted)
      chink[n]                always-open posterior gap, cm^2
      forced_amp[n]           sinusoidal area amplitude when forced=1
      f0[n]                   forced frequency, and pitch-lock target
      asp_gain[n]             glottal turbulence gain (1 = physical default)
      fric_gain[n]            supraglottal turbulence gain
      asym[n]                 left-right tension imbalance: the folds' Q are
                              Q (1 + asym) and Q (1 - asym) (Steinecke & Herzel
                              1995: subharmonics, double pulses, chaos). 0 = the
                              symmetric model (one fold mirrored)
      vent[n]                 ventricular fold rest area, cm^2 (<= 0: absent)
      vent_ratio[n]           their tuning, x the measured glottal pitch
      vent_noise[n]           turbulence gain of the jet through them
      growl[n]                ventricular closure every second glottal cycle, 0..1
      taper[n]                glottal width difference, posterior minus
                              anterior, halved (cm). 0 = rectangular glottis
      expansion[n]            active pharynx expansion, 0 = none, 1 = a
                              typical voiced stop. Absorbs volume velocity
                              EXPAND_G * expansion * max(P, 0) over the
                              pharynx, so voicing survives a /b d g/ closure
                              without ever pulling the pressure negative.
    hf_loss is the per-section lowpass loss coefficient (0 = none).
    vel_j is the junction index where the nasal tract branches and n_epi
    the number of epilarynx sections; both scale with tract length.
    nasal_area is the fixed nasal area function; its first section is
    replaced each sample by the velum area.
    Side branches (closed-ended uniform tubes: the piriform sinuses, a
    lateral's pocket): br_area[n, k] is branch k's area per frame (cm^2,
    0 = absent), br_j[n, k] the supraglottal junction it opens into, br_len[k]
    its length in sections (SECTION_LEN each; no lowpass loss, so its
    quarter-wave notch c / 4L doesn't move with hf_loss); f_br/b_br[k, :]
    its persistent waves.
    All buffers, `state` and the RNG persist between calls, so audio can be
    streamed in blocks (pass seed=-1 after the first call). On return, `snap`
    holds the pressure in every section (subglottal, then supraglottal, then
    nasal) and `prms` the acoustic RMS pressure of each over this call.
    out has N_OUT rows; energy accumulates [aero, radiated, count, unused].
    """
    if seed >= 0:                # seed once; streaming calls pass -1
        np.random.seed(seed)
    n_frames = n_run              # control arrays hold n_run + 1 frames
    n_tot = sub_area.shape[0] + supra_area.shape[1] + nasal_area.shape[0]
    sum_p = np.zeros(n_tot)       # per-section sum of p and p^2 over the call
    sum_p2 = np.zeros(n_tot)
    n_sub = sub_area.shape[0]
    n_sup = supra_area.shape[1]
    n_nas = nasal_area.shape[0]
    J = vel_j                    # nasal branch junction index
    EXPAND_FROM, EXPAND_TO = n_epi, vel_j   # pharynx junctions that expand
    dt = 1.0 / fs
    rc = RHO * C

    r_sub = np.empty(n_sub - 1)
    for i in range(n_sub - 1):
        r_sub[i] = (sub_area[i] - sub_area[i + 1]) / (sub_area[i] + sub_area[i + 1])
    att_sub = np.empty(n_sub)
    for i in range(n_sub):
        att_sub[i] = 1.0 - 0.0025 / np.sqrt(sub_area[i])
    r_lung = -0.8
    As = sub_area[n_sub - 1]

    nas = nasal_area.copy()
    att_nas = np.empty(n_nas)
    att_sup = np.empty(n_sup)
    area = np.empty(n_sup)
    darea = np.zeros(n_sup)       # dA/dt of each section, cm^2/s
    nf_sub = np.empty(n_sub)
    nb_sub = np.empty(n_sub)
    nf_sup = np.empty(n_sup)
    nb_sup = np.empty(n_sup)
    fa = np.empty(n_sup)          # forward wave arriving at each section's far end
    ba = np.empty(n_sup)          # backward wave arriving at each section's near end
    sfa = np.empty(n_sub)         # the same for the subglottal and nasal tracts
    sba = np.empty(n_sub)
    nfa = np.empty(n_nas)
    nba = np.empty(n_nas)
    wt = np.empty((3, 5))         # per-sample tap weights: supraglottal, subglottal, nasal
    nf_nas = np.empty(n_nas)
    nb_nas = np.empty(n_nas)
    n_br = br_len.shape[0]
    nf_br = np.zeros(f_br.shape)
    nb_br = np.zeros(b_br.shape)
    a_br = np.zeros(n_br)
    j_br = np.zeros(n_br, np.int64)
    bb_br = np.zeros(n_br)
    # previous wave values for the per-section one-zero lowpass loss
    lb = hf_loss                 # per-section one-zero lowpass coefficient
    wb = wall_loss               # extra wall loss: one-pole absorption per
                                 # section (0 = none), cascaded after hf_loss's one-zero
                                 # (no geometry compensation: unlike hf_loss
                                 # it actually darkens the voice)
    # nasal tunables come in as arguments: numba freezes module globals into
    # its cached machine code, so NLSF_NASAL_* overrides were silently ignored
    nas_loss, nas_hf, nas_lp = nas_par[0], nas_par[1], nas_par[2]
    lbn = min(hf_loss + nas_hf, 0.5)   # the nose loses more at high frequencies

    x1, v1, x2, v2 = state[0], state[1], state[2], state[3]
    x1r, v1r, x2r, v2r = state[22], state[23], state[24], state[25]
    xv, vv, vn_lp = state[26], state[27], state[28]
    g_par, g_start, g_per = state[29], state[30], state[31]
    iv = int(round(n_epi * VENT_POS))
    if iv < 1:
        iv = 1
    phase, lip_z = state[4], state[5]
    qmul = state[6] if state[6] > 0.0 else 1.0
    x_mean, count, last_cross = state[7], state[8], state[9]
    nose_z, prev_u_out = state[10], state[11]
    fric_lp2, asp_lp = state[12], state[13]
    asp_lp2, asp_lp3 = state[32], state[33]
    prev_dev, f0_meas = state[14], state[15]
    fric_lp3 = state[16]
    env_f, env_a = state[17], state[18]
    nose_lp1, nose_lp2 = state[19], state[20]
    u_jet = state[21]
    a_jet = np.exp(-2.0 * np.pi * FRIC_FLOW_LP / fs)
    a_nlp = np.exp(-2.0 * np.pi * nas_lp / fs) if nas_lp > 0.0 else 0.0
    # turbulence builds up over TURB_ATTACK and dies over TURB_DECAY, so a
    # release or a fricative onset doesn't switch noise on in one sample
    ka_t = 1.0 - np.exp(-1.0 / (TURB_ATTACK * fs)) if TURB_ATTACK > 0 else 1.0
    kd_t = 1.0 - np.exp(-1.0 / (TURB_DECAY * fs)) if TURB_DECAY > 0 else 1.0

    # aspiration noise: lowpassed at asp_fc (default 1 kHz), so with +6 dB/oct radiation it is
    # roughly flat above that and the formants shape it.
    # frication noise: white, lowpassed at a Strouhal-scaled corner per sample
    # asp_fc_t[n]: per-frame corner (Hz) of the aspiration noise source
    nz_f = 0.0

    k = 0
    for fr in range(n_frames):
        nxt = fr + 1 if fr + 1 < PL.shape[0] else fr
        for j in range(hop):
            t = j / hop
            # ---- section stretch: arrivals eps samples late (cubic Lagrange) ----
            sr = (1 - t) * stretch[fr] + t * stretch[nxt]
            # extra per-section lowpass kap and fractional delay eps for this
            # stretch (stream.stretch_table: the loss of sr fixed sections with the
            # interpolation's own high-frequency gain cancelled, total delay
            # (1 + hf_loss) * sr); both 0 at sr = 1. Arrivals: the stream (with its
            # usual lowpass lb) through [1 - kap, kap] then cubic Lagrange at eps,
            # merged into 5 taps
            # sr_tabs[0] = (kap, eps) table of the supraglottal sections (sr_kap,
            # sr_eps), [1] subglottal (no lowpass), [2] nasal (its lowpass lbn)
            xs = (sr - 1.0) / sr_step
            for tb in range(3):
                if xs <= 0.0:
                    kap = sr_tabs[tb, 0, 0]
                    eps = sr_tabs[tb, 1, 0]
                else:
                    ks = int(xs)
                    if ks >= sr_tabs.shape[2] - 1:
                        kap = sr_tabs[tb, 0, sr_tabs.shape[2] - 1]
                        eps = sr_tabs[tb, 1, sr_tabs.shape[2] - 1]
                    else:
                        us = xs - ks
                        kap = (1.0 - us) * sr_tabs[tb, 0, ks] + us * sr_tabs[tb, 0, ks + 1]
                        eps = (1.0 - us) * sr_tabs[tb, 1, ks] + us * sr_tabs[tb, 1, ks + 1]
                h0 = (eps - 1.0) * (eps - 2.0) * (eps - 3.0) / -6.0
                h1 = eps * (eps - 2.0) * (eps - 3.0) / 2.0
                h2 = eps * (eps - 1.0) * (eps - 3.0) / -2.0
                h3 = eps * (eps - 1.0) * (eps - 2.0) / 6.0
                wt[tb, 0] = (1.0 - kap) * h0
                wt[tb, 1] = (1.0 - kap) * h1 + kap * h0
                wt[tb, 2] = (1.0 - kap) * h2 + kap * h1
                wt[tb, 3] = (1.0 - kap) * h3 + kap * h2
                wt[tb, 4] = kap * h3
            w0, w1, w2, w3, w4 = wt[0, 0], wt[0, 1], wt[0, 2], wt[0, 3], wt[0, 4]
            # ---- interpolate controls ----
            for i in range(n_sup):
                area[i] = (1 - t) * supra_area[fr, i] + t * supra_area[nxt, i]
                darea[i] = (supra_area[nxt, i] - supra_area[fr, i]) * fs / hop
                if area[i] < 1e-4:
                    area[i] = 1e-4
                    darea[i] = 0.0
                att_sup[i] = 1.0 - sr * 0.0025 / np.sqrt(area[i])
            # wave streams entering each section's far end (with the per-section
            # lowpass), pushed into their histories; arrivals interpolated
            for i in range(n_sup):
                hf_hist[i, 4] = hf_hist[i, 3]
                hf_hist[i, 3] = hf_hist[i, 2]
                hf_hist[i, 2] = hf_hist[i, 1]
                hf_hist[i, 1] = hf_hist[i, 0]
                y1f = (1 - lb) * f_sup[i] + lb * pf_sup[i]
                wf = wb * pw_sup[i] + (1 - wb) * y1f
                pw_sup[i] = wf
                hf_hist[i, 0] = wf
                fa[i] = (w0 * hf_hist[i, 0] + w1 * hf_hist[i, 1] + w2 * hf_hist[i, 2]
                         + w3 * hf_hist[i, 3] + w4 * hf_hist[i, 4])
                hb_hist[i, 4] = hb_hist[i, 3]
                hb_hist[i, 3] = hb_hist[i, 2]
                hb_hist[i, 2] = hb_hist[i, 1]
                hb_hist[i, 1] = hb_hist[i, 0]
                # section 0's backward wave reaches the glottis without the lowpass
                if i == 0:
                    hb_hist[i, 0] = b_sup[0]
                else:
                    y1b = (1 - lb) * b_sup[i] + lb * pb_sup[i]
                    wbi = wb * bw_sup[i] + (1 - wb) * y1b
                    bw_sup[i] = wbi
                    hb_hist[i, 0] = wbi
                ba[i] = (w0 * hb_hist[i, 0] + w1 * hb_hist[i, 1] + w2 * hb_hist[i, 2]
                         + w3 * hb_hist[i, 3] + w4 * hb_hist[i, 4])
            for i in range(n_sub):           # subglottal: no lowpass
                for m in range(4, 0, -1):
                    sf_hist[i, m] = sf_hist[i, m - 1]
                    sb_hist[i, m] = sb_hist[i, m - 1]
                sf_hist[i, 0] = f_sub[i]
                sb_hist[i, 0] = b_sub[i]
                sfa[i] = (wt[1, 0] * sf_hist[i, 0] + wt[1, 1] * sf_hist[i, 1] + wt[1, 2] * sf_hist[i, 2]
                          + wt[1, 3] * sf_hist[i, 3] + wt[1, 4] * sf_hist[i, 4])
                sba[i] = (wt[1, 0] * sb_hist[i, 0] + wt[1, 1] * sb_hist[i, 1] + wt[1, 2] * sb_hist[i, 2]
                          + wt[1, 3] * sb_hist[i, 3] + wt[1, 4] * sb_hist[i, 4])
            for i in range(n_nas):           # nasal: lowpass lbn inside, none at the ends
                for m in range(4, 0, -1):
                    nf_hist[i, m] = nf_hist[i, m - 1]
                    nb_hist[i, m] = nb_hist[i, m - 1]
                if i == n_nas - 1:
                    nf_hist[i, 0] = f_nas[i]
                else:
                    y1f = (1 - lbn) * f_nas[i] + lbn * pf_nas[i]
                    wf = wb * pw_nas[i] + (1 - wb) * y1f
                    pw_nas[i] = wf
                    nf_hist[i, 0] = wf
                if i == 0:
                    nb_hist[i, 0] = b_nas[i]
                else:
                    y1b = (1 - lbn) * b_nas[i] + lbn * pb_nas[i]
                    wbi = wb * bw_nas[i] + (1 - wb) * y1b
                    bw_nas[i] = wbi
                    nb_hist[i, 0] = wbi
                nfa[i] = (wt[2, 0] * nf_hist[i, 0] + wt[2, 1] * nf_hist[i, 1] + wt[2, 2] * nf_hist[i, 2]
                          + wt[2, 3] * nf_hist[i, 3] + wt[2, 4] * nf_hist[i, 4])
                nba[i] = (wt[2, 0] * nb_hist[i, 0] + wt[2, 1] * nb_hist[i, 1] + wt[2, 2] * nb_hist[i, 2]
                          + wt[2, 3] * nb_hist[i, 3] + wt[2, 4] * nb_hist[i, 4])
            for kb in range(n_br):
                a_br[kb] = (1 - t) * br_area[fr, kb] + t * br_area[nxt, kb]
                j_br[kb] = br_j[fr, kb]
            vel = (1 - t) * velum[fr] + t * velum[nxt]
            nas[0] = vel if vel > 1e-4 else 1e-4
            for i in range(n_nas):
                att_nas[i] = max(1.0 - sr * nas_loss / np.sqrt(nas[i]), 0.0)   # lossier cavity
            pl = (1 - t) * PL[fr] + t * PL[nxt]
            q = ((1 - t) * Q[fr] + t * Q[nxt]) * qmul
            a_rest = (1 - t) * ag0[fr] + t * ag0[nxt]
            gap = (1 - t) * chink[fr] + t * chink[nxt]
            rg = (1 - t) * register[fr] + t * register[nxt]
            gap += rg * reg_par[6]
            g_asp = (1 - t) * asp_gain[fr] + t * asp_gain[nxt]
            afc = (1 - t) * asp_fc_t[fr] + t * asp_fc_t[nxt]
            if afc < 10.0:
                afc = 10.0   # floor: the normalization below diverges as fc -> 0
            lp_a = np.exp(-2.0 * np.pi * afc / fs)
            g_fric = (1 - t) * fric_gain[fr] + t * fric_gain[nxt]
            target = (1 - t) * f0[fr] + t * f0[nxt]
            a_rest += rg * reg_par[5]
            g_exp = ((1 - t) * expansion[fr] + t * expansion[nxt]) \
                * EXPAND_G / (EXPAND_TO - EXPAND_FROM)
            Ae = area[0]
            asp_lp = lp_a * asp_lp + (1.0 - lp_a) * np.random.randn()
            asp_lp2 = lp_a * asp_lp2 + (1.0 - lp_a) * asp_lp
            asp_lp3 = lp_a * asp_lp3 + (1.0 - lp_a) * asp_lp2
            # normalize the 3-stage cascade to white-noise RMS: the exact
            # variance integral (stages are correlated, so this is NOT the
            # one-stage factor cubed) -- same as engine.simulate
            b2 = lp_a * lp_a
            om = 1.0 - b2
            i6 = 6.0 * b2 / (om * om * om * om) + 6.0 * b2 * b2 / (om * om * om * om * om) \
                + 1.0 / (om * om * om)
            om1 = 1.0 - lp_a
            nz_a = asp_lp3 * (1.0 / (om1 * om1 * om1 * np.sqrt(i6)))

            # ---- glottal area ----
            asy = (1 - t) * asym[fr] + t * asym[nxt]
            # both folds alike: the original mirrored model (the right one copies)
            sym = asy == 0.0 and x1r == x1 and v1r == v1 and x2r == x2 and v2r == v2
            if forced == 1:
                famp = (1 - t) * forced_amp[fr] + t * forced_amp[nxt]
                phase += target * dt
                if phase > 1.0:
                    phase -= 1.0
                a1 = a_rest + famp * np.sin(2 * np.pi * phase)
                a2 = a1
                neg1 = neg2 = cf1 = cf2 = 0.0
            else:
                tp = (1 - t) * taper[fr] + t * taper[nxt]
                if sym:
                    a1, neg1, cf1 = _tapered(a_rest + 2.0 * LG * x1, tp)
                    a2, neg2, cf2 = _tapered(a_rest + 2.0 * LG * x2, tp)
                else:
                    a1, neg1, cf1 = _tapered(a_rest + LG * (x1 + x1r), tp)
                    a2, neg2, cf2 = _tapered(a_rest + LG * (x2 + x2r), tp)
            amin = a1 if a1 < a2 else a2
            ag = (amin if amin > 0.0 else 0.0) + gap

            # ---- glottal flow, Eq. (5) ----
            ps_in = sfa[n_sub - 1] if sub_on == 1 else 0.5 * pl
            pe_in = ba[0] if supra_on == 1 else 0.0
            A_star_inv = 0.0
            if sub_on == 1:
                A_star_inv += 1.0 / As
            if supra_on == 1:
                A_star_inv += 1.0 / Ae
            rv = 0.0
            dth = 1.0
            if viscous == 1 and forced == 0:
                # Poiseuille resistance of the slit: 12 mu d L^2 / A^3
                # (Ishizaka & Flanagan 1972); it dominates near closure
                dth = IF_D1 * (1.0 + rg * (reg_par[1] - 1.0)) + IF_D2 * (1.0 + rg * (reg_par[2] - 1.0))
                rv = 12.0 * RHO * NU * dth * LG * LG / (ag * ag * ag) if ag > 1e-6 else 1e12
            ug = _glottal_flow(ag, A_star_inv, ps_in - pe_in, rv)

            ps_out = sfa[n_sub - 1] - rc / As * ug
            pe_out = ba[0] + rc / Ae * ug
            amp = _turb_amp(ug, ag, g_asp * ASPIRATION_SCALE)
            env_a += (amp - env_a) * (ka_t if amp > env_a else kd_t)
            pe_out += 0.5 * env_a * nz_a                                     # aspiration
            Ps = sfa[n_sub - 1] + ps_out if sub_on == 1 else pl
            Pe = ba[0] + pe_out if supra_on == 1 else 0.0

            # ---- vocal fold mechanics (two-mass, Q-scaled) ----
            if forced == 0:
                # register: 0 = modal (chest), 1 = falsetto. Falsetto folds
                # are stretched thin: only the light cover vibrates, the two
                # masses move nearly together and contact is brief or absent
                rm = 1.0 + rg * (reg_par[0] - 1.0)
                kcm = 1.0 + rg * (reg_par[3] - 1.0)
                d1 = IF_D1 * (1.0 + rg * (reg_par[1] - 1.0))
                d2 = IF_D2 * (1.0 + rg * (reg_par[2] - 1.0))
                zr = 1.0 + rg * (reg_par[4] - 1.0)
                if amin > 0.0:
                    P1 = Ps - 0.5 * RHO * (ug / a1) ** 2
                    if viscous == 1 and rv < 1e11:
                        # half of mass 1's share of the viscous drop: its
                        # thickness share, scaled by (A/a1)^3 when the
                        # narrowest point is elsewhere. Never more than the
                        # actual drop rv*u, so it can't run away near closure
                        sh = (ag / a1) if a1 > ag else 1.0
                        P1 -= 0.5 * rv * ug * (d1 / dth) * sh * sh * sh
                    P2 = Pe
                else:
                    P1 = Ps
                    P2 = Pe
                F1 = LG * d1 * P1
                F2 = LG * d2 * P2
                # spread (abducted) folds are slack and far apart and do not
                # oscillate; without this they flutter weakly under /s/
                ab = (a_rest - ABD_DAMP_START) / ABD_DAMP_SPAN
                ab = 0.0 if ab < 0.0 else (1.0 if ab > 1.0 else ab)
                eta = IF_ETA_K * (1.0 + rg * (reg_par[7] - 1.0))
                if sym:
                    acc1, acc2 = _fold_acc(x1, v1, x2, v2, q, rm, kcm, zr, eta, F1, F2, ab,
                                           neg1, neg2, cf1, cf2)
                    v1 += acc1 * dt
                    v2 += acc2 * dt
                    x1 += v1 * dt
                    x2 += v2 * dt
                    x1r, v1r, x2r, v2r = x1, v1, x2, v2
                else:
                    acc1, acc2 = _fold_acc(x1, v1, x2, v2, q * (1.0 + asy), rm, kcm, zr, eta,
                                           F1, F2, ab, neg1, neg2, cf1, cf2)
                    acc1r, acc2r = _fold_acc(x1r, v1r, x2r, v2r, q * (1.0 - asy), rm, kcm, zr, eta,
                                             F1, F2, ab, neg1, neg2, cf1, cf2)
                    v1 += acc1 * dt
                    v2 += acc2 * dt
                    x1 += v1 * dt
                    x2 += v2 * dt
                    v1r += acc1r * dt
                    v2r += acc2r * dt
                    x1r += v1r * dt
                    x2r += v2r * dt

                # pitch lock: measure each cycle, nudge tension toward target
                count += 1.0
                x_mean += 0.0005 * (x1 - x_mean)
                dev = x1 - x_mean
                if prev_dev < 0.0 and dev >= 0.0:
                    period = count - last_cross
                    meas = fs / period if period > 0 else 0.0
                    if 40.0 < meas < 2000.0:
                        f0_meas = meas
                    if pitch_lock == 1 and target / LOCK_CAPTURE < meas < target * LOCK_CAPTURE:
                        qmul *= np.exp(LOCK_GAIN * np.log(target / meas))
                        if qmul < 0.4:
                            qmul = 0.4
                        elif qmul > 2.5:
                            qmul = 2.5
                    last_cross = count
                    # growl: cycles in pairs, the ventricular folds close over each pair
                    g_par = 1.0 - g_par
                    if g_par == 0.0:
                        g_start = count
                    if period > 0:
                        g_per = period
                prev_dev = dev

            # ---- subglottal scattering ----
            nf_sub[0] = r_lung * sba[0] + 0.5 * (1.0 - r_lung) * pl
            for i in range(n_sub - 1):
                fi = sfa[i] * (att_sub[i] if sr == 1.0 else 1.0 - sr * (1.0 - att_sub[i]))
                bi = sba[i + 1] * (att_sub[i + 1] if sr == 1.0 else 1.0 - sr * (1.0 - att_sub[i + 1]))
                nf_sub[i + 1] = (1.0 + r_sub[i]) * fi - r_sub[i] * bi
                nb_sub[i] = r_sub[i] * fi + (1.0 - r_sub[i]) * bi
            nb_sub[n_sub - 1] = ps_out

            # ---- ventricular folds ----
            ven = (1 - t) * vent[fr] + t * vent[nxt]
            p_vn = 0.0
            if ven > 0.0:
                fv = ((1 - t) * vent_ratio[fr] + t * vent_ratio[nxt]) * (f0_meas if f0_meas > 40.0 else target)
                kv = VENT_M * (2.0 * np.pi * fv) ** 2
                av = ven + 2.0 * VENT_L * xv
                a_eff = av if av > 1e-4 else 1e-4
                if a_eff > area[iv]:
                    a_eff = area[iv]
                Uv = (f_sup[iv] - b_sup[iv]) * a_eff / rc
                p_c = f_sup[iv - 1] + b_sup[iv - 1]
                if Uv > 0.0:
                    p_c -= 0.5 * RHO * (Uv / a_eff) ** 2
                fcv = 0.0
                if av < 0.0:
                    dv = -av / (2.0 * VENT_L)
                    fcv = 3.0 * kv * dv * (1.0 + IF_ETA_H * dv * dv)
                rvv = 2.0 * VENT_ZETA * np.sqrt(VENT_M * kv)
                vv += (VENT_L * VENT_D * p_c - rvv * vv - kv * xv + fcv) / VENT_M * dt
                xv += vv * dt
                area[iv] = a_eff
                att_sup[iv] = 1.0 - sr * 0.0025 / np.sqrt(a_eff)
                g_vn = (1 - t) * vent_noise[fr] + t * vent_noise[nxt]
                if g_vn > 0.0:
                    vn_lp = 0.5 * vn_lp + 0.5 * np.random.randn()
                    p_vn = _turb_amp(Uv, a_eff, g_vn) * vn_lp * 1.15
            else:
                xv = 0.0
                vv = 0.0
            grw = (1 - t) * growl[fr] + t * growl[nxt]
            if grw > 0.0 and g_per > 0.0:
                ph = (count - g_start) / (2.0 * g_per)
                if 0.0 <= ph < 1.0:
                    # the folds (and the aryepiglottic region above them) close over
                    # ~2 cm: GROWL_SPAN sections each side of iv, flat-topped bump
                    bump = grw * np.sqrt(0.5 - 0.5 * np.cos(2.0 * np.pi * ph))
                    for di in range(-GROWL_SPAN, GROWL_SPAN + 1):
                        ii = iv + di
                        if ii < 1 or ii >= n_sup:
                            continue
                        ag_v = area[ii] * (1.0 - bump)
                        if ag_v < 1e-4:
                            ag_v = 1e-4
                        if ag_v < area[ii]:
                            area[ii] = ag_v
                            att_sup[ii] = 1.0 - sr * 0.0025 / np.sqrt(ag_v)
                g_vn = (1 - t) * vent_noise[fr] + t * vent_noise[nxt]
                if g_vn > 0.0 and ven <= 0.0:
                    # the jet through the narrowed folds is turbulent (scream)
                    vn_lp = 0.5 * vn_lp + 0.5 * np.random.randn()
                    Uv = (f_sup[iv] - b_sup[iv]) * area[iv] / rc
                    p_vn = _turb_amp(Uv, area[iv], g_vn) * vn_lp * 1.15

            # ---- supraglottal junctions (with walls, velum branch, noise) ----
            # locate the narrowest oral constriction and its exit
            imin = n_epi
            for i in range(n_epi, n_sup):
                if area[i] < area[imin]:
                    imin = i
            j_exit = -1
            p_fric = 0.0
            Amin = area[imin]
            if Amin < NOISE_AREA:
                j_exit = n_sup - 1
                for i in range(imin, n_sup - 1):
                    if area[i + 1] >= 2.0 * Amin:
                        j_exit = i
                        break
                U = (f_sup[imin] - b_sup[imin]) * Amin / rc
                u_jet = a_jet * u_jet + (1.0 - a_jet) * U
                U = u_jet
                # turbulence spectrum scales with jet speed / width
                # (Strouhal): narrow fast jets (s) hiss high, wider slower
                # ones further back (x, X, h-bar) are darker
                vj = abs(U) / Amin
                dj = np.sqrt(4.0 * Amin / np.pi)
                fc = STROUHAL * vj / dj
                if fc < 400.0:
                    fc = 400.0
                elif fc > 9000.0:
                    fc = 9000.0
                lpj = np.exp(-2.0 * np.pi * fc / fs)
                # two cascaded one-pole stages: -12 dB/oct above fc, so the
                # radiated (+6 dB/oct) spectrum still rolls off
                fric_lp2 = lpj * fric_lp2 + (1.0 - lpj) * np.random.randn()
                fric_lp3 = lpj * fric_lp3 + (1.0 - lpj) * fric_lp2
                nz_f = fric_lp3 * np.sqrt((1.0 + lpj) / (1.0 - lpj)) * 1.6
                amp = _turb_amp(U, Amin, g_fric * _site_weight(Amin))
                env_f += (amp - env_f) * (ka_t if amp > env_f else kd_t)
                p_fric = env_f * nz_f
            else:
                env_f -= env_f * kd_t
                u_jet = 0.0

            nf_sup[0] = pe_out
            p_velum = 0.0
            u_wall = 0.0
            for i in range(n_sup - 1):
                fi = fa[i] * att_sup[i]
                bi = ba[i + 1] * att_sup[i + 1]
                AL = area[i]
                AR = area[i + 1]
                num = 2.0 * (AL * fi + AR * bi)
                den = AL + AR
                bn = 0.0
                if i == J:
                    bn = nba[0] * att_nas[0]
                    num += 2.0 * nas[0] * bn
                    den += nas[0]
                for kb in range(n_br):
                    if j_br[kb] == i and a_br[kb] > 1e-4:
                        bb_br[kb] = b_br[kb, 0] * (1.0 - 0.0025 / np.sqrt(a_br[kb]))
                        num += 2.0 * a_br[kb] * bb_br[kb]
                        den += a_br[kb]
                if walls > 0.0:
                    S = np.sqrt(np.pi * 0.5 * (AL + AR)) * 2.0 * SECTION_LEN * sr
                    num -= rc * S * wall_v[i]
                    u_wall += S * wall_v[i]
                if art_flow == 1:
                    # a moving articulator displaces air: a section whose
                    # area grows takes in L dA/dt (a closing one pushes it
                    # out), shared by the junctions either side
                    num -= rc * 0.5 * SECTION_LEN * sr * (darea[i] + darea[i + 1])
                PJ = num / den
                if g_exp > 0.0 and PJ > 0.0 and EXPAND_FROM <= i < EXPAND_TO:
                    PJ = num / (den + rc * g_exp)    # implicit expansion sink
                nf_sup[i + 1] = PJ - bi
                nb_sup[i] = PJ - fi
                if i == J:
                    nf_nas[0] = PJ - bn
                    p_velum = PJ
                for kb in range(n_br):
                    if j_br[kb] == i and a_br[kb] > 1e-4:
                        nf_br[kb, 0] = PJ - bb_br[kb]
                if walls > 0.0:
                    wall_v[i] += dt * (PJ - WALL_R * walls * wall_v[i]
                                       - WALL_K * wall_x[i]) / WALL_M
                    wall_x[i] += dt * wall_v[i]
                # frication: one dipole source where the jet leaves the
                # narrowest constriction (Stevens 1998: jet hits teeth/walls)
                if i == j_exit:
                    nf_sup[i + 1] += 0.5 * p_fric
                    nb_sup[i] -= 0.5 * p_fric
                if i == iv and p_vn != 0.0:     # the jet through the ventricular folds
                    nf_sup[i + 1] += 0.5 * p_vn
                    nb_sup[i] -= 0.5 * p_vn

            # ---- lip radiation ----
            AL = area[n_sup - 1]
            c0, c1, d1 = _radiation_coeffs(AL, fs)
            inc = fa[n_sup - 1] * att_sup[n_sup - 1]
            if j_exit == n_sup - 1:   # jet leaves through the lips
                inc += 0.5 * p_fric
            refl = c0 * inc + lip_z
            lip_z = c1 * inc - d1 * refl
            nb_sup[n_sup - 1] = refl
            u_lip = (inc - refl) * AL / rc

            # ---- side branches: uniform, closed at the far end ----
            for kb in range(n_br):
                L_b = br_len[kb]
                if a_br[kb] <= 1e-4 or L_b < 1:
                    for m in range(f_br.shape[1]):
                        nf_br[kb, m] = 0.0
                        nb_br[kb, m] = 0.0
                    continue
                ab = 1.0 - 0.0025 / np.sqrt(a_br[kb])
                for m in range(L_b - 1):
                    nf_br[kb, m + 1] = f_br[kb, m] * ab
                    nb_br[kb, m] = b_br[kb, m + 1] * ab
                nb_br[kb, L_b - 1] = f_br[kb, L_b - 1] * ab     # closed end
            # ---- nasal tract ----
            for i in range(n_nas - 1):
                fi = nfa[i] * att_nas[i]
                bi = nba[i + 1] * att_nas[i + 1]
                r = (nas[i] - nas[i + 1]) / (nas[i] + nas[i + 1])
                nf_nas[i + 1] = (1.0 + r) * fi - r * bi
                nb_nas[i] = r * fi + (1.0 - r) * bi
            AN = nas[n_nas - 1]
            c0, c1, d1 = _radiation_coeffs(AN, fs)
            inc_n = nfa[n_nas - 1] * att_nas[n_nas - 1]
            refl_n = c0 * inc_n + nose_z
            nose_z = c1 * inc_n - d1 * refl_n
            nb_nas[n_nas - 1] = refl_n
            u_nose = (inc_n - refl_n) * AN / rc

            # ---- commit ----
            for i in range(n_sub):
                f_sub[i] = nf_sub[i]
                b_sub[i] = nb_sub[i]
            for i in range(n_sup):
                pf_sup[i] = f_sup[i]
                pb_sup[i] = b_sup[i]
                f_sup[i] = nf_sup[i]
                b_sup[i] = nb_sup[i]
            for i in range(n_nas):
                pf_nas[i] = f_nas[i]
                pb_nas[i] = b_nas[i]
                f_nas[i] = nf_nas[i]
                b_nas[i] = nb_nas[i]
            for kb in range(n_br):
                for m in range(f_br.shape[1]):
                    f_br[kb, m] = nf_br[kb, m]
                    b_br[kb, m] = nb_br[kb, m]

            # walls radiate through the neck and cheeks (the voice bar)
            # accumulate pressure statistics every 4th sample (for displays)
            if k % 4 == 0:
                for i in range(n_sub):
                    pp = f_sub[i] + b_sub[i]
                    sum_p[i] += pp
                    sum_p2[i] += pp * pp
                for i in range(n_sup):
                    pp = f_sup[i] + b_sup[i]
                    sum_p[n_sub + i] += pp
                    sum_p2[n_sub + i] += pp * pp
                for i in range(n_nas):
                    pp = f_nas[i] + b_nas[i]
                    sum_p[n_sub + n_sup + i] += pp
                    sum_p2[n_sub + n_sup + i] += pp * pp
            nose_lp1 = a_nlp * nose_lp1 + (1.0 - a_nlp) * u_nose
            nose_lp2 = a_nlp * nose_lp2 + (1.0 - a_nlp) * nose_lp1
            u_out = u_lip + nose_lp2 + WALL_RADIATION * u_wall
            out[0, k] = (u_out - prev_u_out) * fs     # radiated p ~ dU/dt
            out[6, k] = u_nose
            prev_u_out = u_out
            out[1, k] = ug
            out[2, k] = amin if forced == 0 else a1
            out[3, k] = Ps
            out[4, k] = Pe
            out[5, k] = x1
            out[7, k] = p_velum
            out[8, k] = x2
            energy[0] += pl * ug
            energy[1] += ((inc * inc - refl * refl) * AL
                          + (inc_n * inc_n - refl_n * refl_n) * AN) / rc
            energy[2] += 1.0
            k += 1

    state[0], state[1], state[2], state[3] = x1, v1, x2, v2
    state[22], state[23], state[24], state[25] = x1r, v1r, x2r, v2r
    state[26], state[27], state[28] = xv, vv, vn_lp
    state[29], state[30], state[31] = g_par, g_start, g_per
    state[4], state[5] = phase, lip_z
    state[6], state[7], state[8], state[9] = qmul, x_mean, count, last_cross
    state[10], state[11] = nose_z, prev_u_out
    state[12], state[13] = fric_lp2, asp_lp
    state[32], state[33] = asp_lp2, asp_lp3
    if count - last_cross > fs / 40.0:      # no cycle for 25 ms: not voicing
        f0_meas = 0.0
    state[14], state[15] = prev_dev, f0_meas
    state[16] = fric_lp3
    state[17], state[18] = env_f, env_a
    state[19], state[20] = nose_lp1, nose_lp2
    state[21] = u_jet
    # snapshot of pressure along subglottal, supraglottal and nasal tracts
    for i in range(n_sub):
        snap[i] = f_sub[i] + b_sub[i]
    for i in range(n_sup):
        snap[n_sub + i] = f_sup[i] + b_sup[i]
    for i in range(n_nas):
        snap[n_sub + n_sup + i] = f_nas[i] + b_nas[i]
    # acoustic (AC) RMS pressure per section over this call
    m = (k + 3) // 4
    if m > 0:
        for i in range(n_tot):
            mu = sum_p[i] / m
            v = sum_p2[i] / m - mu * mu
            prms[i] = np.sqrt(v) if v > 0.0 else 0.0
