"""Physical constants and default geometry (CGS units throughout).

All values follow Titze (2008), "Nonlinear source-filter coupling in
phonation: Theory", J. Acoust. Soc. Am. 123(5), Section III.A.
"""

RHO = 0.00114        # air density, g/cm^3
C = 35000.0          # speed of sound, cm/s
KT = 1.1             # transglottal pressure coefficient (Eq. 4)

# The paper runs at 44.1 kHz with sections 0.398 cm long. A Kelly-Lochbaum
# line with one sample of delay per section therefore runs at twice that rate.
FS_OUT = 44100
OVERSAMPLE = 2
FS_SIM = FS_OUT * OVERSAMPLE
SECTION_LEN = C / FS_SIM     # 0.3968 cm

N_SUB = 36           # subglottal sections  -> 14.3 cm trachea
N_SUPRA = 44         # supraglottal sections -> 17.5 cm vocal tract
N_EPI = 8            # first supraglottal sections form the epilarynx tube

A_SUB = 3.0          # uniform tracheal area, cm^2
A_TRACT = 3.0        # neutral supraglottal area, cm^2

# Nasal tract: branches from the supraglottal tract at the velopharyngeal
# port, junction VELUM_JUNCTION (between sections 21 and 22, 8.7 cm above the
# glottis), and runs 28 sections (11.1 cm) to the nostrils.
VELUM_JUNCTION = 21
N_NASAL = 28

# Turbulence noise (Flanagan & Cherry 1968; Stevens 1971). A pressure source
# of amplitude NOISE_GAIN * (Re^2 - RE_CRIT^2) is placed just downstream of
# any section whose Reynolds number Re = U d / nu exceeds RE_CRIT.
NU = 0.15            # kinematic viscosity of air, cm^2/s
RE_CRIT = 1800.0
NOISE_GAIN = 2e-6
NOISE_AREA = 0.4     # cm^2; only sections narrower than this make frication
ASPIRATION_SCALE = 0.6    # glottal jets are less turbulent than ones hitting teeth

# Yielding walls per unit area (Ishizaka, French & Flanagan 1975 style).
WALL_M = 2.2         # g/cm^2: closed-tract wall resonance ~180 Hz (Fant)
WALL_R = 1600.0      # dyn s/cm^3
WALL_K = 3.0e5       # dyn/cm^3

# Default frequency-dependent wall/viscous loss: each section traversal
# applies a one-zero lowpass (1 - b) + b z^-1. Real losses grow with
# frequency. Chosen so a vowel's band levels match recorded singing within
# about 4 dB (tools/tilt.py). Override per render with Controls.hf_loss.
LOSS_LP = 0.3
