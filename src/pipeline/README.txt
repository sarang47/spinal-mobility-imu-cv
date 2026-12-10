v18 (25 Nov 2026): SETUP_NEW_PC.txt explains how to install and run on another computer.
  Data folder is set in data_folder.txt (or GAIT_BASE). requirements.txt lists the packages.
  run_whole_pipeline.py runs RTMLib pose itself when its per-camera results are missing.

==========================================================================================
v15 (24 Nov 2026) - WHOLE PIPELINE: run_whole_pipeline.py
==========================================================================================
  One command reprocesses Qualisys (5MWT + TUG), all cameras with Sports2D (5MWT Cam1+Cam2+Cam3 joined,
  TUG Cam1+Cam2 joined), all three Shimmer IMUs, and rebuilds the supervisor dashboard.

    cd C:\gait
    py run_whole_pipeline.py --list          check inputs/outputs of every step
    py run_whole_pipeline.py                 run everything (Sports2D re-used where its output exists)
    py run_whole_pipeline.py --redo-pose     force Sports2D on every video
    py run_whole_pipeline.py --test 5mwt     5MWT steps + dashboard only   (--test tug for the TUG)
    py run_whole_pipeline.py --only dashboard

  New in v15: sports2d_cam2_metrics.py --cam (any 5MWT camera; also writes <cam>_sports2d_events.csv),
  combine_5mwt_cameras.py --source sports2d, 5MWT joined-camera section in the dashboard.
  run_full_study.py (v14) still works but uses RTMLib for the 5MWT cameras.

==========================================================================================
v14 (21 Nov 2026) - ONE COMMAND FOR THE WHOLE STUDY + SUPERVISOR DEMO
==========================================================================================
  run_full_study.py        runs every step in order (Qualisys, cameras, Shimmer; 5MWT and TUG),
                           logs each one, carries on if one fails, then builds the demo pack.
  make_demo_dashboard.py   builds  Desktop\12_Nov_2026\Supervisor_Demo\
                              index.html                     offline dashboard (double-click; no internet)
                              Study_results_12Nov2026.xlsx   all key tables in one workbook
                              figures\*.png                  every chart on the dashboard
                              reports\*.pdf                  the detailed overlay reports
                              run_log.txt                    what ran, how long, any errors
  RUN_FULL_STUDY.bat       double-click version of run_full_study.py

  In cmd:
    cd C:\gait
    py run_full_study.py --list              check inputs/outputs of every step
    py run_full_study.py                     run everything (re-uses existing pose/Sports2D output)
    py run_full_study.py --only dashboard    rebuild the demo pack only (a few seconds)
    py run_full_study.py --from tug-qualisys run the TUG steps + dashboard
    py run_full_study.py --redo-pose         force pose estimation / Sports2D to run on the videos again

  Steps: 5mwt-core, 5mwt-s2d, 5mwt-overlay, tug-qualisys, tug-imu, tug-camera, dashboard
  All scripts in this package use sheet_name= (pandas 3.x compatible).

5MWT trial 2: Qualisys vs Cameras 1-3 vs Shimmer3 IMUs
===========================================================
1. Unzip into a folder, e.g.  C:\gait
2. In the terminal:
      cd C:\gait
      py -m pip install numpy pandas scipy matplotlib opencv-python rtmlib onnxruntime openpyxl
      py run_all_5MWT_trial2.py
   (or double-click RUN_5MWT_Trial_2.bat)
3. Results:  D:\Studies\12_Nov_2026\Results_5MWT_Trial_2
      Combined_cameras\    Cameras_vs_Qualisys_combined.pdf (all cameras + pooled)
      Cam1\ Cam2\ Cam3\   <cam>_json (keypoints), previews (skeleton images), report\<cam>_report.pdf + CSVs
      IMU\                IMU_vs_Qualisys_report.pdf, clean + aligned Shimmer CSVs, metric CSVs
      All_results_5MWT_Trial_2.xlsx   every table in one workbook

Qualisys input: put the FULL walk export (e.g. Walk1_full.tsv, frames 1-1000) in Qualisys\5MWT and the static
trial export (e.g. "Static3 (FINAL).tsv") next to it. Files with "static" in the name are used as the static trial:
the knee centre then becomes the KneeOut/KneeIn midpoint (KneeIn rebuilt from the thigh markers). Only frames that
Qualisys actually tracked are used (no extrapolation outside the capture volume).

Folders and file names are set at the top of run_all_5MWT_trial2.py (CONFIG).
Useful options:  --cams Cam2   --redo-pose   --refine-sync   --mode performance   --device cuda   --skip-imu
The first pose run downloads the RTMPose model files (internet needed once).

v6 (18 Nov 2026) - IMU alignment update (shimmer_vs_qualisys.py, overlay_report.py)
  * Sync: each sensor's anchor is refined by 1-ms acceleration cross-correlation with the
    Qualisys markers (applied automatically when r > 0.9 and |lag| <= 100 ms; 0802 is not
    shifted because its accelerometer is faulty). Turn off with --no-sync-refine.
  * T12 sensor is now compared with the local spine direction at T12 (mean of the
    sacrum-T12 and T12-T2 marker lines) instead of the T12-T2 line only.
    The camera three-way AP trunk comparison still uses the T12-T2 line.
  * Filtering unchanged: 6 Hz low-pass was confirmed optimal (2-15 Hz tested).

v7 (20 Nov 2026) - TUG Qualisys reference
  qtm_label_repair.py       repairs QTM label swaps (AIM model mislabelled whole blocks of the TUG
                            trial). Links fragments into physical tracks and identifies them from
                            rigid-segment distances of the static trial. Writes *_repaired.tsv.
  qualisys_tug_reference.py TUG phases and parameters, trunk/sacrum time series and Shimmer
                            anchors for the TUG (uses qtm_label_repair.py automatically).
  Run:
    py qualisys_tug_reference.py --tsv "D:\Studies\12_Nov_2026\Qualisys\TUG\Timed_up_and_go.tsv" ^
       --static "D:\Studies\12_Nov_2026\Qualisys\5MWT\Static3 (FINAL).tsv" ^
       --ref-tsv "D:\Studies\12_Nov_2026\Qualisys\5MWT\Walk1_full.tsv" ^
       --shimmer-dir "D:\Studies\12_Nov_2026\Shimmer_Sensor_Data" ^
       --out "D:\Studies\12_Nov_2026\Results_TUG"

v8 (20 Nov 2026) - TUG IMU vs Qualisys
  tug_imu_vs_qualisys.py    IMU-only TUG processing (seated gyro bias, complementary filter,
                            functional sensor-to-segment calibration) compared with the Qualisys
                            reference folder from qualisys_tug_reference.py. Fills
                            TUG_agreement_analysis.xlsx (if present in that folder).
  Run (after qualisys_tug_reference.py):
    py tug_imu_vs_qualisys.py --qualisys-dir "D:\Studies\12_Nov_2026\Results_TUG" ^
       --shimmer-dir "D:\Studies\12_Nov_2026\Shimmer_Sensor_Data"
  Output: Results_TUG\IMU\TUG_IMU_vs_Qualisys_report.pdf, TUG_IMU_vs_Qualisys.xlsx,
          TUG_agreement_analysis_IMU.xlsx, tug_imu_qualisys_series.csv

v9 (20 Nov 2026) - TUG camera arm (Sports2D)
  sports2d_tug.py   Runs Sports2D on Cam_1_TUG.mp4 (chair: sit-to-stand, return, stand-to-sit) and
                    Cam_2_TUG.mp4 (3 m end: walk out, turn, walk back), syncs them to Qualisys,
                    computes the TUG metrics and compares with Qualisys and the IMU.
  Videos expected in  Desktop\12_Nov_2026\Videos\Camera_1\Cam_1_TUG.mp4  and  ...\Camera_2\Cam_2_TUG.mp4
  Run (after qualisys_tug_reference.py and tug_imu_vs_qualisys.py):
    py sports2d_tug.py                  (runs Sports2D, ~5-15 min per video on a CPU)
    py sports2d_tug.py --skip-sports2d  (re-analyse existing Sports2D output)
    py sports2d_tug.py --skip-sports2d --combine   (v10: Cam1 + Cam2 stitched: whole-TUG steps,
                        Cam1-vs-Cam2 overlap check, combined agreement; report pages 4-5)
  Output: Results_TUG\Sports2D\TUG_Sports2D_vs_Qualisys_IMU_report.pdf, TUG_Sports2D_vs_Qualisys.xlsx,
          TUG_agreement_analysis_IMU_camera.xlsx

v12 (20 Nov 2026) - sports2d_tug.py fixes after the first real run
  * Cam1 processed as two Sports2D segments (31-37 s, 39.5-46 s): Sports2D gives the subject a new
    ID after he leaves the view and kept only the return part before.
  * one metre scale per camera from the pixel files (segments share coordinates); frames where the
    trunk is outside the image are dropped; Sports2D asked not to fill long gaps.
  * facing direction from the nose (fixes the trunk-lean sign while turning to sit); lean only in
    profile view; Qualisys velocity along the walkway from the markers (not speed x heading);
    step time only from straight-walking steps; pelvis bounce compared after 0.8 Hz high-pass;
    Cam1-vs-Cam2 overlap only compared when both see the subject for >= 1 s.
  Re-run only Cam1 (Cam2 output reused):  py sports2d_tug.py --combine --run-cams Cam1
