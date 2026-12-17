"""Run AI-IMU dead-reckoning out-of-the-box on rigidly mounted iPhone CSVs.

Uses KITTI-trained nets + KITTIParameters unchanged (baseline, no retuning).

    python main_iphone.py path/to/recording.csv
    python main_iphone.py --estimate-mount path/to/recording.csv
    python main_iphone.py --mount-rpy 180 0 -146 path/to/recording.csv
"""
import argparse
import os
import matplotlib
matplotlib.use('Agg')  # headless plot export

from main_kitti import launch, KITTIParameters
from iphone_dataset import PhoneDataset
from utils_plot import plot_before_divergence, plot_car_to_imu, plot_stationary_periods


class PhoneArgs():
    _repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    path_data_csv = os.path.join(_repo_root, 'data', 'our_data')
    path_data_save = os.path.join(_repo_root, 'data', 'iphone_zupt_raw')
    path_results = os.path.join(_repo_root, 'results', 'iphone_zupt_raw')
    path_temp = os.path.join(_repo_root, 'temp')  # KITTI iekfnets + normalize_factors

    epochs = 400
    seq_dim = 6000

    # all phone sequences are test (no training)
    cross_validation_sequences = []
    test_sequences = []  # filled after convert; empty => none held out as train
    continue_training = False

    read_data = 1  # set 0 to skip CSV→pickle if data/iphone already built
    train_filter = 0
    test_filter = 1
    results_filter = 1
    dataset_class = PhoneDataset
    parameter_class = KITTIParameters
    csv_path = None
    estimate_mount = False  # set True with --estimate-mount
    mount_rpy_deg = None   # fixed phone->car rotation as [roll, pitch, yaw] in degrees
    zupt = True  # IMU-only zero-velocity update while the phone is still
    fixed_cov = None  # [cov_lat, cov_up] to bypass MesNet; None = use learned net


def parse_cli():
    parser = argparse.ArgumentParser(
        description='Run AI-IMU dead-reckoning on an iPhone DeviceMotion CSV.')
    parser.add_argument(
        'csv', nargs='?', default=None,
        help='Path to one CSV. Omit to convert every CSV in data/our_data.')
    parser.add_argument(
        '--estimate-mount', dest='estimate_mount', action='store_true',
        help='Rotate IMU and attitude into the car frame using attitude and GPS heading.')
    parser.add_argument(
        '--mount-rpy', nargs=3, type=float, metavar=('ROLL', 'PITCH', 'YAW'),
        help='Rotate IMU and attitude by this fixed phone->car roll pitch yaw, in degrees.')
    parser.add_argument(
        '--fixed-cov', nargs=2, type=float, metavar=('COV_LAT', 'COV_UP'),
        help='Use fixed measurement covariances instead of the learned MesNet.')
    parser.add_argument(
        '--zupt-window', type=float, default=None, dest='zupt_window_s',
        help='ZUPT detector window in seconds (default: 1.0).')
    parser.add_argument(
        '--zaru-std', type=float, default=None,
        help='Zero angular-rate update noise during stops, rad/s (default: off).')
    parser.add_argument(
        '--zupt-hard', action='store_true', default=False,
        help='Hard clamp: force v=0 and reset velocity covariance during ZUPT.')
    parser.add_argument(
        '--tilt-gap', type=float, default=None, dest='tilt_gap_deg',
        help='Use the phone roll/pitch as a measurement only when it differs from the filter by more '
             'than this many degrees (default: off).')
    parser.add_argument(
        '--level-stops', type=float, default=None, dest='level_std_deg',
        help='At the start of every stop, measure the car frame as level with this noise in degrees. '
             'Learns the mount roll and pitch (default: off).')
    parser.add_argument(
        '--shock-gyro', type=float, default=None, dest='shock_gyro_thresh',
        help='Skip updates during IMU bursts above this gyro norm in rad/s, then re-learn the '
             'car-to-IMU rotation (default: off).')
    parser.set_defaults(estimate_mount=False)
    return parser.parse_args()


def _pickles_match_mount(args):
    """True when every sequence pickle was built with the same mount setting."""
    for name in args.test_sequences:
        path = os.path.join(args.path_data_save, name + '.p')
        d = PhoneDataset.load(path)
        stored_est = d.get('estimate_mount', True)
        stored_rpy = d.get('mount_rpy_deg', None)
        want_rpy = getattr(args, 'mount_rpy_deg', None)
        if want_rpy is not None:
            if stored_rpy is None or list(stored_rpy) != list(want_rpy):
                return False
        elif bool(stored_est) != bool(args.estimate_mount):
            return False
        elif stored_rpy is not None:
            return False
    return True


if __name__ == '__main__':
    args = PhoneArgs()
    cli = parse_cli()
    args.estimate_mount = cli.estimate_mount
    if cli.mount_rpy is not None:
        args.mount_rpy_deg = cli.mount_rpy
        args.estimate_mount = False  # user supplied the rotation, skip estimation
    if cli.fixed_cov is not None:
        args.fixed_cov = cli.fixed_cov
        args.skip_learned_covariance = True
        tag = 'fixed_{}_{}'.format(cli.fixed_cov[0], cli.fixed_cov[1])
        if cli.zupt_window_s is not None:
            tag += '_zupt{:g}'.format(cli.zupt_window_s)
        if cli.zaru_std is not None:
            tag += '_zaru{:g}'.format(cli.zaru_std)
        if cli.zupt_hard:
            tag += '_zupt_hard'
        if cli.tilt_gap_deg is not None:
            tag += '_tiltgap{:g}'.format(cli.tilt_gap_deg)
        if cli.shock_gyro_thresh is not None:
            tag += '_shock{:g}'.format(cli.shock_gyro_thresh)
        if cli.level_std_deg is not None:
            tag += '_level{:g}'.format(cli.level_std_deg)
        args.path_results = os.path.join(args._repo_root, 'results', 'fixed_cov', tag)
    if cli.zupt_window_s is not None:
        args.zupt_window_s = cli.zupt_window_s
    if cli.zaru_std is not None:
        args.zaru_std = cli.zaru_std
    if cli.zupt_hard:
        args.zupt_hard = True
    if cli.tilt_gap_deg is not None:
        args.game_rv_meas = True
        args.game_rv_gap_deg = cli.tilt_gap_deg
    if cli.shock_gyro_thresh is not None:
        args.shock_gyro_thresh = cli.shock_gyro_thresh
    if cli.level_std_deg is not None:
        args.level_std_deg = cli.level_std_deg
    csv_arg = cli.csv
    if csv_arg:
        csv_path = os.path.abspath(csv_arg)
        if not os.path.isfile(csv_path):
            raise SystemExit('CSV not found: {}'.format(csv_path))
        args.csv_path = csv_path
        args.test_sequences = [os.path.splitext(os.path.basename(csv_path))[0]]
    elif os.path.isdir(args.path_data_csv):
        # Populate test_sequences from CSV names so BaseDataset marks none as train
        args.test_sequences = [
            os.path.splitext(f)[0]
            for f in sorted(os.listdir(args.path_data_csv))
            if f.endswith('.csv')
        ]
    os.makedirs(args.path_data_save, exist_ok=True)
    os.makedirs(args.path_results, exist_ok=True)
    # Skip reconvert when pickles already exist unless forced
    if args.read_data and args.test_sequences:
        existing = {
            os.path.splitext(f)[0]
            for f in os.listdir(args.path_data_save)
            if f.endswith('.p')
        }
        if set(args.test_sequences) <= existing and _pickles_match_mount(args):
            print('Pickles already present in {}; set read_data=1 after deleting '
                  'them to reconvert.'.format(args.path_data_save))
            args.read_data = 0
        elif set(args.test_sequences) <= existing:
            print('Reconverting {} because estimate_mount={} does not match '
                  'existing pickles.'.format(args.path_data_save, args.estimate_mount))
    launch(args)
    if args.results_filter:
        ds = args.dataset_class(args)
        plot_before_divergence(args, ds)
        plot_stationary_periods(args, ds)
        plot_car_to_imu(args, ds)
