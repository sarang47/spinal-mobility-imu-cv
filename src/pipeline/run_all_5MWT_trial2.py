#!/usr/bin/env python3
"""
run_all_5MWT_trial2.py  -  one command for the whole 5MWT trial 2 comparison
--------------------------------------------------------------------------
Qualisys (reference)  vs  smartphone cameras 1-3 (RTMLib/Pose2Sim keypoints)  vs  Shimmer3 IMUs

  py run_all_5MWT_trial2.py

What it does
  1. finds the files in the folders set in CONFIG below;
  2. for each camera: pose estimation on the trial-2 video (only the pass that matches the
     Qualisys clip; the later walking pass in the Cam2/Cam3 videos is not used), Pose2Sim-style
     JSON, camera-vs-Qualisys report (gait_camera_vs_qualisys.py);
  3. Shimmer: clean + aligned CSVs, trunk/lumbar/pelvis/step metrics, IMU-vs-Qualisys and
     three-way report (shimmer_vs_qualisys.py);
  4. collects every agreement table into one Excel workbook (or CSVs if openpyxl is missing).

The three .py files must be in the same folder as this one.
Re-running skips pose estimation where the JSON already exists (use --redo-pose to force it).
"""
import argparse, glob, os, re, subprocess, sys
import pandas as pd

# =============================== CONFIG (edit if your folders or file names change) ===============================
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__))); from gait_paths import base as _base
BASE = _base()
SHIMMER_DIR = os.path.join(BASE, 'Shimmer_Sensor_Data')
QUALISYS_DIR = os.path.join(BASE, 'Qualisys', '5MWT')
VIDEO_DIRS = {'Cam1': os.path.join(BASE, 'Videos', 'Camera_1'),
              'Cam2': os.path.join(BASE, 'Videos', 'Camera_2'),
              'Cam3': os.path.join(BASE, 'Videos', 'Camera_3')}
OUT_DIR = os.path.join(BASE, 'Results_5MWT_Trial_2')
TSV_NAME = None            # e.g. 'Walk1_full.tsv'; None = find automatically
STATIC_TSV = None          # static trial TSV with KneeIn markers; None = search for '*static*.tsv' near the Qualisys folder
VIDEO_PATTERN = r'trial[ _-]?0*2(?!\d)'      # matches '..._Trial_2.mp4' (not Trial_1 / Trial_12)
# video time minus Qualisys time (s) for 5MWT trial 2, found from gait events
OFFSETS = {'Cam1': 17.742, 'Cam2': 13.934, 'Cam3': 10.539}
# metres per pixel; None = automatic from head height (Cam2 value measured from its Pose2Sim run)
SCALES = {'Cam1': None, 'Cam2': 0.00342, 'Cam3': None}
# Shimmer sample index at Qualisys time 0 (0802 = T2, 4B38 = T12, D201 = sacrum), 5MWT trial 2
SHIMMER_ANCHORS = {'0802': 307364.29, '4B38': 302073.29, 'D201': 303997.29}
# ====================================================================================================================

HERE = os.path.dirname(os.path.abspath(__file__))


def find_tsv():
    if TSV_NAME:
        p = os.path.join(QUALISYS_DIR, TSV_NAME)
        if not os.path.isfile(p):
            sys.exit('Qualisys file not found: ' + p)
        return p
    c = sorted(f for f in glob.glob(os.path.join(QUALISYS_DIR, '*.tsv')) if 'static' not in os.path.basename(f).lower())
    if not c:
        sys.exit('No .tsv file in ' + QUALISYS_DIR + '  (export 3D trajectories from QTM as TSV)')
    if len(c) == 1:
        return c[0]
    t2 = [f for f in c if re.search(VIDEO_PATTERN, os.path.basename(f), re.I)]
    if len(t2) == 1:
        return t2[0]
    full = [f for f in c if 'full' in os.path.basename(f).lower()]
    if len(full) == 1:
        return full[0]
    exact = [f for f in c if os.path.basename(f).lower() == '5mwt.tsv']
    if exact:
        return exact[0]
    sys.exit('Several .tsv files found; set TSV_NAME in CONFIG to the trial-2 file:\n  ' + '\n  '.join(c))


def find_static():
    if STATIC_TSV:
        return STATIC_TSV if os.path.isfile(STATIC_TSV) else None
    for d in (QUALISYS_DIR, os.path.dirname(QUALISYS_DIR), BASE):
        c = sorted(glob.glob(os.path.join(d, '**', '*tatic*.tsv'), recursive=True))
        if c:
            return c[0]
    return None


def find_video(cam):
    d = VIDEO_DIRS[cam]
    c = [f for f in glob.glob(os.path.join(d, '*')) if f.lower().endswith(('.mp4', '.mov', '.avi', '.mkv'))]
    t2 = [f for f in c if re.search(VIDEO_PATTERN, os.path.basename(f), re.I)]
    if len(t2) == 1:
        return t2[0]
    if not t2:
        print(f'  {cam}: no trial-2 video in {d} (files: {[os.path.basename(f) for f in c]})')
        return None
    print(f'  {cam}: several trial-2 videos, using the first: {[os.path.basename(f) for f in t2]}')
    return sorted(t2)[0]


def run(cmd):
    print('\n>>> ' + ' '.join(f'"{x}"' if ' ' in x else x for x in cmd), flush=True)
    return subprocess.call(cmd)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cams', nargs='*', default=['Cam1', 'Cam2', 'Cam3'])
    ap.add_argument('--redo-pose', action='store_true', help='run pose estimation again even if JSON exists')
    ap.add_argument('--refine-sync', action='store_true', help='fine-tune each camera offset by +-100 ms')
    ap.add_argument('--mode', default='balanced', choices=['lightweight', 'balanced', 'performance'])
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--skip-cameras', action='store_true'); ap.add_argument('--skip-imu', action='store_true')
    a = ap.parse_args()
    for f in ['gait_camera_vs_qualisys.py', 'video_to_gait_report.py', 'shimmer_vs_qualisys.py', 'combined_cameras_report.py']:
        if not os.path.isfile(os.path.join(HERE, f)):
            sys.exit(f'{f} must be in the same folder as this script ({HERE})')
    os.makedirs(OUT_DIR, exist_ok=True)
    tsv = find_tsv()
    static = find_static()
    if static:
        os.environ['QUALISYS_STATIC'] = static        # all analysis scripts pick this up (true knee centre)
    print('Qualisys :', tsv); print('Static   :', static or 'none found - knee centre = KneeOut marker')
    print('Shimmer  :', SHIMMER_DIR); print('Results  :', OUT_DIR)

    cam_reports = []
    if not a.skip_cameras:
        for cam in a.cams:
            print(f'\n================ {cam} ================')
            vid = find_video(cam)
            if vid is None:
                continue
            print(f'  video: {vid}')
            out = os.path.join(OUT_DIR, cam)
            jdir = os.path.join(out, f'{cam}_json')
            cmd = [sys.executable, os.path.join(HERE, 'video_to_gait_report.py'), '--video', vid, '--cam', cam,
                   '--offset', str(OFFSETS[cam]), '--tsv', tsv, '--out', out, '--mode', a.mode, '--device', a.device]
            if SCALES.get(cam):
                cmd += ['--scale', str(SCALES[cam])]
            if a.refine_sync:
                cmd += ['--refine-sync']
            if not a.redo_pose and glob.glob(os.path.join(jdir, '*.json')):
                print('  JSON already present - skipping pose estimation (use --redo-pose to repeat it)')
                cmd += ['--skip-pose']
            rc = run(cmd)
            if rc != 0:
                print(f'  {cam}: finished with errors (code {rc}); continuing with the next step')
            if os.path.isdir(os.path.join(out, 'report')):
                cam_reports.append(os.path.join(out, 'report'))

    if cam_reports:
        print('\n================ Combined cameras vs Qualisys ================')
        run([sys.executable, os.path.join(HERE, 'combined_cameras_report.py'), '--tsv', tsv, '--report-dirs'] + cam_reports
            + ['--out', os.path.join(OUT_DIR, 'Combined_cameras')])

    if not a.skip_imu:
        print('\n================ Shimmer IMU ================')
        cmd = [sys.executable, os.path.join(HERE, 'shimmer_vs_qualisys.py'), '--tsv', tsv, '--shimmer-dir', SHIMMER_DIR,
               '--out', os.path.join(OUT_DIR, 'IMU'), '--anchor'] + [str(SHIMMER_ANCHORS[d]) for d in ('0802', '4B38', 'D201')]
        if cam_reports:
            cmd += ['--camera-dirs'] + cam_reports
        run(cmd)

    # ---- one workbook with every table
    tables = {}
    for cam in a.cams:
        r = os.path.join(OUT_DIR, cam, 'report')
        for kind in ['angle_stats', 'cycle_stats', 'spatiotemporal', 'events']:
            f = os.path.join(r, f'{cam}_{kind}.csv')
            if os.path.isfile(f) and os.path.getsize(f) > 2:
                try:
                    tables[f'{cam}_{kind}'] = pd.read_csv(f)
                except pd.errors.EmptyDataError:
                    pass
    f = os.path.join(OUT_DIR, 'Combined_cameras', 'cameras_vs_qualisys_combined_stats.csv')
    if os.path.isfile(f):
        tables['cameras_combined'] = pd.read_csv(f)
    for nm in ['imu_framewise_agreement', 'trunk_metrics_agreement', 'imu_spatiotemporal', 'three_way_trunk', 'sync_check', 'imu_steps']:
        f = os.path.join(OUT_DIR, 'IMU', nm + '.csv')
        if os.path.isfile(f) and os.path.getsize(f) > 2:
            try:
                tables[nm] = pd.read_csv(f)
            except pd.errors.EmptyDataError:
                pass
    if tables:
        x = os.path.join(OUT_DIR, 'All_results_5MWT_Trial_2.xlsx')
        try:
            with pd.ExcelWriter(x) as w:
                for k, v in tables.items():
                    v.to_excel(w, sheet_name=k[:31], index=False)
            print('\nWorkbook:', x)
        except Exception as e:     # openpyxl not installed
            print(f'\n(Excel workbook not written: {e}. Install with: py -m pip install openpyxl)')
    print('\nDone. Reports:')
    for f in sorted(glob.glob(os.path.join(OUT_DIR, '**', '*.pdf'), recursive=True)):
        print('  ' + f)


if __name__ == '__main__':
    main()
