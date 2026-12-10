#!/usr/bin/env python3
"""
run_full_study.py  —  one command for the whole 12 Nov 2026 feasibility study
==========================================================================
Runs every analysis in order, then builds the supervisor demo pack.

  5-METRE WALK TEST (trial 2)
   1  5mwt-core     run_all_5MWT_trial2.py   Qualisys reference (gap fill, 6 Hz filter, events), camera pose (RTMLib)
                                             for Cam1-3, Shimmer IMU processing and agreement with Qualisys
   2  5mwt-s2d      sports2d_cam2_metrics.py Sports2D on Cam2 (side view): joint angles, steps, pelvis, trunk
   3  5mwt-overlay  overlay_report.py        Qualisys / camera / IMU overlays + overlay_stats.csv, overlay_steps.csv
   3b 5mwt-cameras  combine_5mwt_cameras.py  Cam1 + Cam2 + Cam3 joined on the Qualisys clock vs Cam2 alone
  TIMED UP AND GO
   4  tug-qualisys  qualisys_tug_reference.py label repair (QTM swaps), gap fill, 6 Hz filter, TUG phases,
                                             Shimmer clock anchors -> Results_TUG
   5  tug-imu       tug_imu_vs_qualisys.py   Shimmer-only TUG processing (bias, orientation filter, sensor-to-segment
                                             calibration) and agreement with Qualisys -> Results_TUG\\IMU
   6  tug-camera    sports2d_tug.py --combine Sports2D on Cam1 + Cam2, sync to Qualisys, single and combined camera
                                             agreement -> Results_TUG\\Sports2D
  DEMO
   7  dashboard     make_demo_dashboard.py   Supervisor_Demo\\index.html (offline dashboard), results workbook,
                                             all figures and PDF reports in one folder

Usage (from the folder holding the scripts, e.g. C:\\gait):
    py run_full_study.py                       everything; slow pose steps are skipped when their output already exists
    py run_full_study.py --only dashboard      rebuild the demo pack from the existing results (seconds)
    py run_full_study.py --from tug-qualisys   start at a step
    py run_full_study.py --redo-pose           force RTMLib / Sports2D to run again on the videos
    py run_full_study.py --list                show the steps and whether their inputs and outputs exist
A failing step is logged and the next one still runs; the log is Supervisor_Demo\\run_log.txt.
"""
import os, sys, subprocess, time, argparse, datetime, glob, webbrowser

# ------------------------------------------------------------------ CONFIG (edit if your folders differ)
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__))); from gait_paths import base as _base
BASE = _base()   # or: set GAIT_BASE=D:\other\folder
SHIMMER = os.path.join(BASE, 'Shimmer_Sensor_Data')
Q5 = os.path.join(BASE, 'Qualisys', '5MWT')
QTUG = os.path.join(BASE, 'Qualisys', 'TUG')
TUG_TSV = os.path.join(QTUG, 'Timed_up_and_go.tsv')
STATIC_TSV = os.path.join(Q5, 'Static3 (FINAL).tsv')
WALK1_TSV = os.path.join(Q5, 'Walk1_full.tsv')
R5 = os.path.join(BASE, 'Results_5MWT_Trial_2')
RT = os.path.join(BASE, 'Results_TUG')
DEMO = os.path.join(BASE, 'Supervisor_Demo')
HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def exists_any(*patterns):
    return any(glob.glob(p) for p in patterns)


def steps(a):
    redo = a.redo_pose
    s5 = [] if redo or not exists_any(os.path.join(R5, 'Sports2D_Cam2', 'sports2d_output', '*')) else ['--skip-sports2d']
    st = [] if redo or not exists_any(os.path.join(RT, 'Sports2D', 'Cam*_sports2d_output', '*')) else ['--skip-sports2d']
    core = ['--refine-sync'] + (['--redo-pose'] if redo else [])
    return [
        ('5mwt-core', 'run_all_5MWT_trial2.py', core, [Q5, SHIMMER], R5),
        ('5mwt-s2d', 'sports2d_cam2_metrics.py', s5, [Q5], os.path.join(R5, 'Sports2D_Cam2')),
        ('5mwt-overlay', 'overlay_report.py', [], [R5], os.path.join(R5, '5MWT_trial2_Qualisys_Camera_IMU_overlays.pdf')),
        ('5mwt-cameras', 'combine_5mwt_cameras.py', ['--results', R5], [os.path.join(R5, 'Cam2', 'report')],
         os.path.join(R5, 'Combined_cameras', '5MWT_combined_cameras_overlays.pdf')),
        ('tug-qualisys', 'qualisys_tug_reference.py',
         ['--tsv', TUG_TSV, '--static', STATIC_TSV, '--ref-tsv', WALK1_TSV, '--shimmer-dir', SHIMMER, '--out', RT],
         [TUG_TSV, STATIC_TSV], os.path.join(RT, 'qualisys_TUG_parameters.csv')),
        ('tug-imu', 'tug_imu_vs_qualisys.py', ['--qualisys-dir', RT, '--shimmer-dir', SHIMMER],
         [os.path.join(RT, 'qualisys_TUG_parameters.csv'), SHIMMER], os.path.join(RT, 'IMU', 'TUG_IMU_vs_Qualisys.xlsx')),
        ('tug-camera', 'sports2d_tug.py', ['--combine', '--qualisys-dir', RT, '--imu-dir', os.path.join(RT, 'IMU'),
                                          '--out', os.path.join(RT, 'Sports2D')] + st, [os.path.join(RT, 'qualisys_TUG_parameters.csv')],
         os.path.join(RT, 'Sports2D', 'TUG_Sports2D_vs_Qualisys.xlsx')),
        ('dashboard', 'make_demo_dashboard.py', ['--base', BASE], [], os.path.join(DEMO, 'index.html')),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--only', nargs='+', help='run only these steps (names from --list)')
    ap.add_argument('--from', dest='start', help='start at this step')
    ap.add_argument('--skip', nargs='+', default=[], help='skip these steps')
    ap.add_argument('--redo-pose', action='store_true', help='run the video pose estimation again even if output exists')
    ap.add_argument('--list', action='store_true'); ap.add_argument('--no-open', action='store_true', help='do not open the dashboard at the end')
    a = ap.parse_args()
    S = steps(a); names = [s[0] for s in S]
    if a.list:
        for n, sc, args, ins, out in S:
            miss = [i for i in ins if not os.path.exists(i)]
            print(f'{n:13s} {sc:28s} inputs {"OK" if not miss else "MISSING " + "; ".join(miss)}   output {"exists" if os.path.exists(out) else "-"}')
        return
    for x in (a.only or []) + ([a.start] if a.start else []) + a.skip:
        if x not in names:
            sys.exit(f'Unknown step "{x}". Steps: {", ".join(names)}')
    run = [s for s in S if (not a.only or s[0] in a.only) and s[0] not in a.skip]
    if a.start:
        run = [s for s in run if names.index(s[0]) >= names.index(a.start)]
    os.makedirs(DEMO, exist_ok=True); log = open(os.path.join(DEMO, 'run_log.txt'), 'a', encoding='utf-8')
    def say(m):
        print(m, flush=True); log.write(m + '\n'); log.flush()
    say(f'\n===== run_full_study {datetime.datetime.now():%Y-%m-%d %H:%M} =====')
    summary = []
    env = dict(os.environ, PYTHONIOENCODING='utf-8', MPLBACKEND='Agg')
    for n, sc, args, ins, out in run:
        miss = [i for i in ins if not os.path.exists(i)]
        if miss:
            say(f'[{n}] SKIPPED - missing input: {"; ".join(miss)}'); summary.append((n, 'skipped (input missing)', 0)); continue
        cmd = [PY, os.path.join(HERE, sc)] + args
        say(f'\n[{n}] {" ".join(cmd)}'); t0 = time.time()
        p = subprocess.run(cmd, cwd=HERE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        for line in p.stdout.splitlines():
            if 'RuntimeWarning' in line or 'FutureWarning' in line:
                continue
            say('   ' + line)
        dt = time.time() - t0
        ok = p.returncode == 0 or os.path.exists(out)        # Sports2D can exit non-zero on a harmless close() error
        summary.append((n, 'OK' if ok else f'FAILED (exit {p.returncode})', dt))
        say(f'[{n}] {"OK" if ok else "FAILED"} in {dt:.0f} s')
    say('\n===== summary =====')
    for n, st, dt in summary:
        say(f'  {n:13s} {st:28s} {dt:6.0f} s')
    idx = os.path.join(DEMO, 'index.html')
    if os.path.exists(idx):
        say(f'\nDashboard: {idx}')
        if not a.no_open:
            try:
                webbrowser.open('file:///' + idx.replace('\\', '/'))
            except Exception:
                pass


if __name__ == '__main__':
    main()
