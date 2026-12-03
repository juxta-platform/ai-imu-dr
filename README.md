# AI-IMU Dead-Reckoning [[IEEE paper](https://ieeexplore.ieee.org/document/9035481), [ArXiv paper](https://arxiv.org/pdf/1904.06064.pdf)]

_1.10%_ translational error on the [KITTI](http://www.cvlibs.net/datasets/kitti/eval_odometry.php) odometry sequences with __only__ an Inertial Measurement Unit.

![Results on sequence 08](temp/08.gif)

## Overview

In the context of intelligent vehicles, robust and accurate dead reckoning based on the Inertial Measurement Unit (IMU) may prove useful to correlate feeds from imaging sensors, to safely navigate through obstructions, or for safe emergency stop in the extreme case of other sensors failure.

This repo contains the code of our novel accurate method for dead reckoning of wheeled vehicles based only on an IMU. The key components of the method are the Kalman filter and the use of deep neural networks to dynamically adapt the noise parameters of the filter. Our dead reckoning inertial method based only on the IMU accurately estimates 3D position, velocity, orientation of the vehicle and self-calibrates the IMU biases. We achieve on the KITTI odometry dataset on average a 1.10% translational error and the algorithm competes with top-ranked methods which, by contrast, use LiDAR or stereo vision.

![Structure of the approach](temp/structure.jpg)

The above figure illustrates the approach which consists of two main blocks summarized as follows:
1. the filter integrates the inertial measurements with exploits zero lateral and vertical velocity as measurements with covariance matrix to refine its estimates, see the figure below;
2. the noise parameter adapter determines in real-time the most suitable covariance noise matrix. This deep learning based adapter converts directly raw IMU signals into covariance matrices without requiring knowledge of any state estimate nor any other quantity.


![Structure of the filter](temp/iekf.jpg)

## Code
Our implementation is done in Python. We use [Pytorch](https://pytorch.org/) for the adapter block of the system. The code was tested under Python 3.5.
 
### Installation & Prerequies
1.  Install [pytorch](http://pytorch.org). We perform all training and testing on its development branch.
    
2.  Install the following required packages, `matplotlib`, `numpy`, `termcolor`, `scipy`, `navpy`, e.g. with the pip3 command
```
pip3 install matplotlib numpy termcolor scipy navpy
```
    
4.  Clone this repo
```
git clone https://github.com/mbrossar/ai-imu-dr.git
```

### Testing
1. Download reformated pickle format of the 00-11 KITTI IMU raw data at this [url](https://github.com/user-attachments/files/17930695/data.zip), extract and copy then in the `data` folder.
```
wget "https://github.com/user-attachments/files/17930695/data.zip"
mkdir ai-imu-dr/results
unzip data.zip -d ai-imu-dr
rm data.zip
```
These file can alternatively be generated after download the KITTI raw data and setting `read_data = 1` in the `main.py` file.

2. Download training parameters at this [url](https://www.dropbox.com/s/77kq4s7ziyvsrmi/temp.zip), extract and copy in the `temp` folder.
```
wget "https://www.dropbox.com/s/77kq4s7ziyvsrmi/temp.zip"
unzip temp.zip -d ai-imu-dr/temp
rm temp.zip
```
4. Test the filters !
```
cd ai-imu-dr/src
python3 main_kitti.py
```
This first launches the filters for the all sequences. Then, results are plotted. Note that the parameters are  trained on sequences 00, 01, 04-11, so only sequence 02 is a test sequence.

### Training
You can train for testing another sequence (we do not find difference in the results) or for our own sequence by modifying the dataset class.

## iPhone recordings

Recordings and maps are not in this repo. `data/` and `results/` are gitignored. A recording is an iPhone DeviceMotion CSV. A map is an occupancy `.npy` with a sibling `*_metadata.json` that gives the UTM grid, including `utm_epsg`. Road, snap, and centreline modes also need a roads JSON.

### Kalman filter

From `src`:

```
python3 main_iphone.py path/to/recording.csv
```

This converts the CSV to `data/iphone_zupt_raw/<name>.p` and runs the Kalman filter. Without `--fixed-cov` it uses the learned noise net, so `temp/iekfnets.p` from the Dropbox archive above has to be present. Results go to `results/iphone_zupt_raw/`.

```
python3 main_iphone.py path/to/recording.csv --fixed-cov 0.1 1.0
```

`--fixed-cov` uses those two measurement covariances and does not load the learned net. Results go to `results/fixed_cov/fixed_<lat>_<up>/`. That folder name is only the two covariances. Two runs that share the covariance and differ in `--zupt-window` or `--zaru-std` write to the same folder. The default window is 1 s. ZARU stays off unless `--zaru-std` is set.

`--estimate-mount` estimates the phone-to-car rotation. `--mount-rpy ROLL PITCH YAW` sets it in degrees.

### Kalman filter, then the particle filter

From `src`:

```
python3 pf/run_kf_pf.py path/to/recording.csv --map path/to/map.npy --seed 0
```

This runs the Kalman filter on the whole CSV, then the particle filter on that velocity. Defaults are fixed covariance 0.1 and 1.0, a 2 s ZUPT window, ZARU 0.03 rad/s, 1000 particles, and a 10 Hz particle step. It does not load `iekfnets.p`. One command is one seed.

```
python3 pf/run_kf_pf.py path/to/recording.csv --map map.npy --no-slide --seed 0
python3 pf/run_kf_pf.py path/to/recording.csv --map map.npy --road roads.json --seed 0
python3 pf/run_kf_pf.py path/to/recording.csv --map map.npy --snap roads.json --seed 0
python3 pf/run_kf_pf.py path/to/recording.csv --map map.npy --centreline roads.json --seed 0
```

The default mode lets particles slide along occupied cells. `--scale`, `--turn-jump`, and `--mag-road-weight` / `--mag-bias-weight` apply to `--centreline`. The magnetometer weights stay off unless they are set. `--start-align` rotates the Kalman velocity by the GPS start-alignment angle before the particle filter.

The command prints ATE, the final error, the 60 s RTE, the jump count, the heading error, and the speed scale, for the particle filter and for the Kalman filter. Position error uses every 10th sample, with no alignment. Files land in `results/kf_pf/<name>_<mode>_s<seed>.json`, plus a `.npz` of the trajectories and a `_particles.html` replay. The name includes the mode and the seed. It does not include the ZUPT window or ZARU, so two Kalman settings with the same mode and seed overwrite those files. `--out` chooses another directory.

`main_pf.py` steps the Kalman filter and the particle filter once per IMU sample, and it needs `iekfnets.p`. The 10 Hz particle filter is `pf/run_kf_pf.py`.

## Paper
The paper M. Brossard, A. Barrau and S. Bonnabel, "AI-IMU Dead-Reckoning," in _IEEE Transactions on Intelligent Vehicles_, 2020, relative to this repo is available at this [url](https://cloud.mines-paristech.fr/index.php/s/8YDqD0Y1e6BWzCG).


### Citation

If you use this code in your research, please cite:

```
@article{brossard2019aiimu,
  author = {Martin Brossard and Axel Barrau and Silv\`ere Bonnabel},
  journal={IEEE Transactions on Intelligent Vehicles}, 
  title = {{AI-IMU Dead-Reckoning}},
  year = {2020}
}
```

### Authors
Martin Brossard*, Axel Barrau° and Silvère Bonnabel*

*MINES ParisTech, PSL Research University, Centre for Robotics, 60 Boulevard Saint-Michel, 75006 Paris, France

°Safran Tech, Groupe Safran, Rue des Jeunes Bois-Châteaufort, 78772, Magny Les Hameaux Cedex, France
