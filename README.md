# Spinal and Functional Mobility Analysis using Camera + IMU

Camera-based and wearable-sensor quantification of spinal and functional mobility for Axial Spondyloarthritis (AxSpA) research.

This repository contains pose-estimation pipelines (MediaPipe, RTMLib/RTMPose, Sports2D, Pose2Sim), Shimmer3 IMU processing and camera + IMU fusion for clinical functional tests commonly used in AxSpA assessment (related to SPPB, ASPI, and BASMI/BASFI style metrics). Outputs are compared against Qualisys optical motion capture.

## Tests Implemented

- Timed Up and Go (TUG)
- 5-Metre Walk Test (5MWT) and 4-Metre Walk Test (4MWT)
- Balance / stance analysis (mediolateral sway)
- Stand-and-Reach
- Put-on-Socks
- Bending / pick-up task
- Cervical rotation
- Thoracic rotation
- Getting up from floor
- 30-second Chair Stand

## Features

### Camera
- MediaPipe Pose Landmarker (VIDEO mode)
- RTMLib (RTMPose, HALPE-26 keypoints) for keypoints, gait events and spatiotemporal metrics
- Sports2D for joint and segment angles
- Pose2Sim for multi-camera 3D (local desktop run)
- Multiple side-on cameras joined on the Qualisys clock to extend walkway coverage
- Joint and spinal angle calculation
- Time-series smoothing and peak detection
- Annotated output videos

### IMU (Shimmer3)
- Sensors at T2, T12 and sacrum
- Orientation from accelerometer and gyroscope (Mahony complementary filter)
- Trunk lean, angular velocity, heading and turning speed
- Trunk height by integration with zero-velocity drift correction
- Gait events, step time and cadence from the sacrum sensor; step length from the inverted pendulum model

### Processing and analysis
- Synchronisation of camera, IMU and Qualisys data on the Qualisys clock
- Gap filling (up to 10 frames) and zero-lag 4th-order Butterworth low-pass filtering
- TUG phase segmentation: sit-to-stand, walk out, turn 1, walk back, turn to sit, stand-to-sit
- Agreement statistics: ICC(A,1), RMSE and percentage difference from Qualisys
- CSV, Excel and summary metrics export

### Test-specific metrics
- Balance analysis: ML max, range, path length, mean velocity, demeaned RMS, and 95% confidence ellipse
- Stand-and-Reach: peak shoulder flexion angle, relative reach distance, and trial-level status
- Put-on-Socks: peak hip, knee, and trunk flexion angles across repeated trials

### Camera + IMU fusion (`src/pipeline/fusion_check.py`)
- Complementary fusion of camera and IMU trunk height (TUG transfer durations)
- Camera-assisted calibration of IMU step length (leave-one-out)
- Camera-assisted correction of IMU heel-strike delay
- Weighted camera and IMU yaw rate for turning (tested, no gain)
- Runs on the outputs of the TUG/5MWT processing pipeline (`--base` points to the data folder)

## Pilot comparison

All results are from one healthy adult and one trial per test. Settings were chosen on these data and will be fixed in advance for the main study.

- **30 s chair stand, camera vs Qualisys:** stand count matched (10/10); mean cycle-time difference 0.06 s; stand-timing MAE 0.06 s; hip ROM within 1.9 deg of the near side, knee ROM within 0.9 deg of the left side
- **Pose2Sim vs Qualisys (same session):** mean ICC 0.992, mean RMSE 4.08 deg, mean MAE 3.61 deg on peak shoulder/hip angle; Pose2Sim showed lower error than MediaPipe on the same metric
- **TUG:** total time within 0.7 % (IMU) and 4.5 % (camera) of Qualisys; trunk lean ICC 0.99 (IMU and camera); heading ICC 0.99 (IMU)
- **5MWT:** step length within 1.4 % (joined cameras); step time within 0.1 % (IMU); hip and knee angles ICC 0.94 to 0.99 (joined cameras); joined cameras raised walkway coverage from 34-46 % to 85-95 %
- **Camera + IMU fusion:**

| Metric | IMU alone | Camera alone | Combined |
|---|---|---|---|
| TUG sit-to-stand duration | -12.4 % | -19.5 % | -2.3 % |
| TUG stand-to-sit duration | -11.9 % | +11.1 % | +2.2 % |
| 5MWT step length | -4.4 % | -1.4 % | +0.9 % |
| 5MWT gait speed | -4.4 % | -2.1 % | +0.7 % |
| Heel-strike timing vs Qualisys | +69 ms | +21 ms | about 24 ms |

Percentages are differences from Qualisys.

## Project Structure

```text
spinal-mobility-imu-cv/
├── notebooks/               # MediaPipe analysis notebooks
├── src/
│   ├── vision/              # Shared MediaPipe pose utilities
│   ├── pose2sim/            # Local Pose2Sim scripts (desktop run)
│   └── pipeline/            # TUG + 5MWT processing pipeline (Qualisys, Shimmer, Sports2D/RTMLib, fusion, reports)
├── data/sample/             # Sample inputs (small files only)
├── results/sample_outputs/  # Example outputs
├── requirements.txt
└── README.md
```

## Running the TUG + 5MWT pipeline

```text
cd src/pipeline
py -m pip install -r requirements.txt
# put the data folder path on the last line of data_folder.txt (or set GAIT_BASE)
py run_whole_pipeline.py --list     # check every step's inputs
py run_whole_pipeline.py            # full run: Qualisys, IMUs, cameras, summary report and dashboard
py fusion_check.py                  # camera + IMU fusion check
```

The data folder must contain `Qualisys/`, `Shimmer_Sensor_Data/` and `Videos/` as described in `src/pipeline/SETUP_NEW_PC.txt`. Study data are not included in this repository.

## Data and privacy

No participant video or identifiable data are stored in this repository. Sample files are small, anonymised examples only.

## Author

Sarang Sharma, PhD researcher, School of Computing, Engineering and Intelligent Systems, Ulster University.
