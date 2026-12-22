"""Filter constants. Other modules import from here; nothing is retuned.

Process noise and the initial covariance are the hand-set KITTIParameters values.
The measurement noise, stop detector, jolt handling, and particle-filter values
are the real-time command that produced
results/kf_pf_realtime_zsm0.2_0.03_stop0.5_bias30.
"""
import numpy as np

# Gravity in the navigation frame (east, north, up), m/s^2.
G = np.array([0.0, 0.0, -9.80655])

# Process-noise variances (diagonal of Q).
COV_OMEGA = 2e-4
COV_ACC = 1e-3
COV_B_OMEGA = 1e-8
COV_B_ACC = 1e-6
COV_ROT_C_I = 1e-8
COV_T_C_I = 1e-8

# Initial-covariance variances.
COV_ROT0 = 1e-6
COV_V0 = 1e-1
COV_B_OMEGA0 = 1e-8
COV_B_ACC0 = 1e-3
COV_ROT_C_I0 = 1e-5
COV_T_C_I0 = 1e-2

P_DIM = 21
Q_DIM = 18

# Fixed measurement noise, lateral and up, (m/s)^2. Replaces the covariance network.
MEAS_COV_LAT = 0.1
MEAS_COV_UP = 1.0

# Stop detector. The accelerometer is averaged over ZUPT_ACC_SMOOTH_S before the
# variation test so engine idle still counts as a stop. The filter integrates the raw IMU.
ZUPT_WINDOW_S = 2.0
ZUPT_GYRO_THRESH = 0.02  # rad/s, mean gyro norm
ZUPT_ACC_STD_THRESH = 0.03  # m/s^2, max per-axis std of the averaged accelerometer
ZUPT_ACC_SMOOTH_S = 0.2
ZUPT_GRAVITY_TOL = 0.5  # m/s^2, |mean specific force| against gravity
ZUPT_COV = 1e-2  # (m/s)^2, velocity measurement during a stop, and the hard-stop covariance
ZARU_STD = 0.03  # rad/s, gyro-bias measurement during a stop

# At the first sample of each stop, the car frame is measured as level.
LEVEL_STD_DEG = 5.0
LEVEL_P0_DEG = 5.0  # car-to-IMU tilt std added before the first level update

# Phone roll and pitch are a measurement only when the tilt differs from the filter by more than this.
GAME_RV_STD_DEG = 2.0
GAME_RV_EVERY = 10  # samples; the phone attitude errors are time-correlated
TILT_GAP_DEG = 5.0

# A jolt is a gyro norm above this, or |specific force| more than SHOCK_ACC_THRESH from gravity.
# The sample stays a jolt until SHOCK_PAD_S after the last hit. The pad before the hit is not applied.
SHOCK_GYRO_THRESH = 1.5  # rad/s
SHOCK_ACC_THRESH = 8.0  # m/s^2
SHOCK_PAD_S = 0.1
SHOCK_INFLATE = 1.0  # car-to-IMU std added after a jolt, times the net rotation during it

N_NORMALIZE_ROT = 100
N_NORMALIZE_ROT_C_I = 1000

# Particle filter.
NUM_PARTICLES = 1000
RATE_HZ = 10.0
DT_REF = 0.01  # s; the walk sigmas below are for this interval and are scaled by sqrt(dt / DT_REF)
STOP_SPEED_MPS = 0.5  # below this, hold the particle
BIAS_BOUND_DEG = 30.0

INIT_POS_SIGMA_M = 1.5
INIT_YAW_SIGMA_RAD = 0.50
INIT_HEADING_RATE_SIGMA_RADPS = 0.012
INIT_SCALE_MEAN = 1.0
INIT_SCALE_SIGMA = 0.15
SCALE_BOUNDS = (0.5, 2.0)
INIT_ROAD_RADIUS_M = 40.0
INIT_ROAD_PICK_SIGMA_M = 15.0

HEADING_WALK_SIGMA_RAD = 0.004
HEADING_RATE_WALK_SIGMA_RADPS = 0.0004
HEADING_RATE_BOUND_RADPS = 0.035
SCALE_WALK_SIGMA = 0.012
NOISE_FACTOR = 0.1  # per-step walk is this times the per-sample sigma (noise expressed per second)
HEADING_ERROR_WEIGHT = 0.4  # log-weight cost is this * heading_error^2 * dt
FLIP_MARGIN_RAD = 0.35  # reverse along the edge only when that direction is closer by this much
FLIP_LOG_PENALTY = 1.0
EXIT_SIGMA_RAD = 0.5
EXIT_UTURN_LOG_PENALTY = 4.0
MAX_EDGE_HOPS = 8

BLOCKED_EMA_ALPHA = 0.15
RESAMPLE_ESS_FRAC = 0.25
CLUSTER_RADIUS_M = 2.5
CLUSTER_SWITCH_RATIO = 2.5
ROUGHEN_POS_SIGMA_M = 0.03
ROUGHEN_HEADING_SIGMA_RAD = 0.004

MAG_ROAD_WEIGHT = 1.0
MAG_BIAS_WEIGHT = 1.0
MAG_CAP_DEG = 30.0
MAG_MIN_SPEED_MPS = 3.0
MAG_MAX_AGE_S = 0.5

# Terrain weight (--terrain): barometer altitude against the road height of the centreline.
TERRAIN_STEP_M = 10.0  # one terrain update per this much travel
ALT_SIGMA_M = 3.0  # barometer-vs-road-height misfit
ALT_CORR_M = 50.0  # misfit correlation length; shorter steps get a larger sigma
BIAS_SIGMA0_M = 1.0  # initial std of the per-particle barometer offset
BIAS_WALK_M = 1.0  # offset random walk per sqrt(100 m)
BARO_SCALE_SIGMA = 0.03  # spread of the per-particle barometer height-change scale
BARO_SCALE_BOUNDS = (0.85, 1.15)
GATE_SIGMAS = 4.0  # a weighted-mean misfit beyond this rebases the offsets without reweighting
BARO_JUMP_M = 5.0  # a barometer step larger than this is an altimeter restart
BARO_HALF_S = 1.0  # barometer averaged over +-BARO_HALF_S, so the terrain step runs this much late

# CSV trim: drop the start and end of a recording while the phone is being handled.
MAX_MOUNT_TILT_DEG = 15.0
MAX_HANDLING_GYRO = 0.5  # rad/s
HANDLING_WINDOW_S = 30.0
