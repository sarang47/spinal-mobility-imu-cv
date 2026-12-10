#!/usr/bin/env python3
"""
run_whole_pipeline.py  -  the whole 12 Nov 2026 feasibility study in one command
================================================================================
Reprocesses every input and rebuilds the supervisor results:

  QUALISYS  (reference)
    5mwt-qualisys-imu  run_all_5MWT_trial2.py   (RTMLib pose on Cam1-3 too, the first time or with --redo-pose)
                       5MWT Qualisys: gap fill, 6 Hz filter, joint angles, gait events
                       + Shimmer IMUs 0802 (T2), 4B38 (T12), D201 (sacrum): sync, trunk/pelvis, steps, agreement
    tug-qualisys       qualisys_tug_reference.py   TUG: QTM label repair, gap fill, filter, phases, IMU clock anchors
  SHIMMER IMUs
    tug-imu            tug_imu_vs_qualisys.py      TUG from the IMUs alone, agreement with Qualisys
  CAMERAS  (all with Sports2D, all cameras joined on the Qualisys clock)
    5mwt-s2d-cam1/2/3  sports2d_cam2_metrics.py --cam CamN    Sports2D on each 5MWT video
    5mwt-cams-joined   combine_5mwt_cameras.py --source split      Cam1 + Cam2 + Cam3 joined vs Qualisys: joint angles from
                                                   Sports2D, gait events + spatiotemporal metrics from RTMLib
    5mwt-overlay       overlay_report.py           Qualisys / camera / IMU overlays (gait, trunk, pelvis, lumbar)
    tug-cameras        sports2d_tug.py --combine   Sports2D on TUG Cam1 + Cam2, joined vs Qualisys and IMU
  RESULTS
    summary-report     make_summary_report.py      Supervisor_Demo\\Summary_TUG_5MWT_12Nov2026.pdf: one page TUG + one page 5MWT
                                                   (key metrics, excellent-agreement table, overlays, findings)
    dashboard          make_demo_dashboard.py      Supervisor_Demo\\index.html, Study_results_12Nov2026.xlsx,
                                                   figures\\, reports\\ (all PDFs), run_log.txt

All scripts must sit in the same folder as this one (C:\\gait).

  py run_whole_pipeline.py --list            check every step's inputs and outputs
  py run_whole_pipeline.py                   run everything (Sports2D is re-used where its output already exists)
  py run_whole_pipeline.py --redo-pose       run Sports2D on every video again (slow)
  py run_whole_pipeline.py --test 5mwt       only the 5MWT steps + dashboard   (--test tug for the TUG)
  py run_whole_pipeline.py --only summary-report dashboard   rebuild the summary PDF and dashboard only
  py run_whole_pipeline.py --from tug-qualisys
A failing step is logged and the rest still run. Log: Supervisor_Demo\\run_log.txt
"""
import os, sys, glob, time, argparse, datetime, subprocess, webbrowser

# ============================== CONFIG ==============================
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__))); from gait_paths import base as _base
BASE = _base()
SHIMMER = os.path.join(BASE, 'Shimmer_Sensor_Data')
Q5 = os.path.join(BASE, 'Qualisys', '5MWT')
STATIC_TSV = os.path.join(Q5, 'Static3 (FINAL).tsv')
WALK_TSV = os.path.join(Q5, 'Walk1_full.tsv')                   # 5MWT trial 2 capture
TUG_TSV = os.path.join(BASE, 'Qualisys', 'TUG', 'Timed_up_and_go.tsv')
R5 = os.path.join(BASE, 'Results_5MWT_Trial_2')
RT = os.path.join(BASE, 'Results_TUG')
DEMO = os.path.join(BASE, 'Supervisor_Demo')
# 5MWT cameras for Sports2D: video, video seconds holding the pass, video time - Qualisys time, scale source
CAMS_5MWT = {
    'Cam1': dict(video=os.path.join(BASE, 'Videos', 'Camera_1', 'Cam_1_5MWT_Trial_2.mp4'), time_range=(19.8, 25.5), offset=17.742, scale='qualisys'),
    'Cam2': dict(video=os.path.join(BASE, 'Videos', 'Camera_2', 'Cam_2_5MWT_Trial_2.mp4'), time_range=(16.0, 21.7), offset=13.969, scale='qualisys'),
    'Cam3': dict(video=os.path.join(BASE, 'Videos', 'Camera_3', 'Cam_3_5MWT_Trial_2.mp4'), time_range=(12.6, 18.3), offset=10.539, scale='qualisys'),
}
VISIBLE_SIDE = 'right'          # all three cameras film the same side of the walkway
# ====================================================================
HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
NEEDED = ['run_all_5MWT_trial2.py', 'gait_camera_vs_qualisys.py', 'shimmer_vs_qualisys.py', 'sports2d_cam2_metrics.py',
          'combine_5mwt_cameras.py', 'overlay_report.py', 'qtm_label_repair.py', 'qualisys_tug_reference.py',
          'tug_imu_vs_qualisys.py', 'sports2d_tug.py', 'make_demo_dashboard.py', 'make_summary_report.py']


def has(pattern):
    return bool(glob.glob(pattern, recursive=True))


def steps(a):
    redo = a.redo_pose
    global JOIN_SOURCE      # hybrid: Sports2D angles + heel strikes pooled from Sports2D and RTMLib, when RTMLib results exist
    JOIN_SOURCE = 'split' if a.join_source == 'auto' else a.join_source     # step 1 makes the RTMLib results split needs
    rtm_done = has(os.path.join(R5, 'Cam*', 'report', 'Cam*_events.csv'))   # RTMLib per-camera results (needed for gait events)
    S = [('5mwt-qualisys-imu', 'run_all_5MWT_trial2.py', (['--skip-cameras'] if rtm_done and not redo else []) + ['--refine-sync']
          + (['--redo-pose'] if redo else []), [Q5, SHIMMER],
          os.path.join(R5, 'IMU', 'imu_framewise_agreement.csv'), '5mwt')]
    for cam, c in CAMS_5MWT.items():
        out = os.path.join(R5, f'Sports2D_{cam}')
        skip = [] if redo or not has(os.path.join(out, 'sports2d_output', '**', '*.trc')) else ['--skip-sports2d']
        S.append((f'5mwt-s2d-{cam.lower()}', 'sports2d_cam2_metrics.py',
                  ['--cam', cam, '--video', c['video'], '--tsv', WALK_TSV, '--static', STATIC_TSV, '--out', out,
                   '--time-range', str(c['time_range'][0]), str(c['time_range'][1]), '--offset', str(c['offset']),
                   '--visible-side', VISIBLE_SIDE, '--scale-source', c['scale'], '--imu-dir', os.path.join(R5, 'IMU')] + skip,
                  [c['video'], WALK_TSV], os.path.join(out, f'{cam}_sports2d_angles_vs_qualisys.csv'), '5mwt'))
    S += [
        ('5mwt-cams-joined', 'combine_5mwt_cameras.py', ['--results', R5, '--source', JOIN_SOURCE],
         [os.path.join(R5, 'Sports2D_Cam2')],
         os.path.join(R5, {'sports2d': 'Combined_cameras_Sports2D', 'hybrid': 'Combined_cameras_hybrid', 'split': 'Combined_cameras_split'}[JOIN_SOURCE],
                      '5MWT_combined_cameras_overlays.pdf'), '5mwt'),
        ('5mwt-overlay', 'overlay_report.py',
         ['--tsv', WALK_TSV, '--static', STATIC_TSV, '--s2d-dir', os.path.join(R5, 'Sports2D_Cam2', 'sports2d_output'),
          '--imu-dir', os.path.join(R5, 'IMU'), '--video', CAMS_5MWT['Cam2']['video'],
          '--out', os.path.join(R5, '5MWT_trial2_Qualisys_Camera_IMU_overlays.pdf')],
         [os.path.join(R5, 'IMU'), os.path.join(R5, 'Sports2D_Cam2', 'sports2d_output')],
         os.path.join(R5, '5MWT_trial2_Qualisys_Camera_IMU_overlays.pdf'), '5mwt'),
        ('tug-qualisys', 'qualisys_tug_reference.py',
         ['--tsv', TUG_TSV, '--static', STATIC_TSV, '--ref-tsv', WALK_TSV, '--shimmer-dir', SHIMMER, '--out', RT],
         [TUG_TSV, STATIC_TSV], os.path.join(RT, 'qualisys_TUG_parameters.csv'), 'tug'),
        ('tug-imu', 'tug_imu_vs_qualisys.py', ['--qualisys-dir', RT, '--shimmer-dir', SHIMMER],
         [os.path.join(RT, 'qualisys_TUG_parameters.csv'), SHIMMER], os.path.join(RT, 'IMU', 'TUG_IMU_vs_Qualisys.xlsx'), 'tug'),
        ('tug-cameras', 'sports2d_tug.py',
         ['--combine', '--qualisys-dir', RT, '--imu-dir', os.path.join(RT, 'IMU'), '--out', os.path.join(RT, 'Sports2D')]
         + ([] if redo or not has(os.path.join(RT, 'Sports2D', 'Cam*_sports2d_output', '*')) else ['--skip-sports2d']),
         [os.path.join(RT, 'qualisys_TUG_parameters.csv')], os.path.join(RT, 'Sports2D', 'TUG_Sports2D_vs_Qualisys.xlsx'), 'tug'),
        ('summary-report', 'make_summary_report.py', ['--base', BASE], [], os.path.join(DEMO, 'Summary_TUG_5MWT_12Nov2026.pdf'), 'all'),
        ('dashboard', 'make_demo_dashboard.py', ['--base', BASE], [], os.path.join(DEMO, 'index.html'), 'all'),
    ]
    return S


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--list', action='store_true', help='show steps, inputs and outputs, run nothing')
    ap.add_argument('--only', nargs='+', help='run only these steps')
    ap.add_argument('--from', dest='start', help='start at this step')
    ap.add_argument('--skip', nargs='+', default=[], help='skip these steps')
    ap.add_argument('--test', choices=['5mwt', 'tug'], help='only the steps of one test (+ dashboard)')
    ap.add_argument('--redo-pose', action='store_true', help='run Sports2D on every video again')
    ap.add_argument('--no-open', action='store_true', help='do not open the dashboard at the end')
    ap.add_argument('--join-source', choices=['auto', 'split', 'sports2d', 'hybrid'], default='auto',
                    help='5MWT joined cameras: split = Sports2D angles + gait events and spatiotemporal metrics from RTMLib '
                         '(default when RTMLib results exist, as in the summary)')
    a = ap.parse_args()
    S = steps(a); names = [s[0] for s in S]
    miss_scripts = [f for f in NEEDED if not os.path.isfile(os.path.join(HERE, f))]
    if a.list:
        print(f'Data folder: {BASE}')
        if miss_scripts:
            print('MISSING SCRIPTS in ' + HERE + ': ' + ', '.join(miss_scripts))
        for n, sc, args, ins, out, test in S:
            miss = [i for i in ins if not os.path.exists(i)]
            print(f'{n:18s} {sc:28s} inputs {"OK" if not miss else "MISSING " + "; ".join(miss)}   output {"exists" if os.path.exists(out) else "-"}')
        return
    if miss_scripts:
        sys.exit('These scripts are missing from ' + HERE + ': ' + ', '.join(miss_scripts))
    for x in (a.only or []) + ([a.start] if a.start else []) + a.skip:
        if x not in names:
            sys.exit(f'Unknown step "{x}". Steps: {", ".join(names)}')
    run = [s for s in S if (not a.only or s[0] in a.only) and s[0] not in a.skip and (not a.test or s[5] in (a.test, 'all'))]
    if a.start:
        run = [s for s in run if names.index(s[0]) >= names.index(a.start)]
    os.makedirs(DEMO, exist_ok=True); log = open(os.path.join(DEMO, 'run_log.txt'), 'a', encoding='utf-8')

    def say(m):
        print(m, flush=True); log.write(m + '\n'); log.flush()
    say(f'\n===== run_whole_pipeline {datetime.datetime.now():%Y-%m-%d %H:%M}  ({BASE}) =====')
    env = dict(os.environ, PYTHONIOENCODING='utf-8', MPLBACKEND='Agg', GAIT_BASE=BASE, GAIT_R5=R5)
    summary = []; t_all = time.time()
    for n, sc, args, ins, out, test in run:
        miss = [i for i in ins if not os.path.exists(i)]
        if miss:
            say(f'[{n}] SKIPPED - missing input: {"; ".join(miss)}'); summary.append((n, 'skipped (input missing)', 0)); continue
        cmd = [PY, os.path.join(HERE, sc)] + args
        say(f'\n[{n}] ' + ' '.join(f'"{c}"' if ' ' in c else c for c in cmd)); t0 = time.time()
        p = subprocess.Popen(cmd, cwd=HERE, env=dict(env, PYTHONUNBUFFERED='1'), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding='utf-8', errors='replace', bufsize=1)
        for line in p.stdout:                       # shown live, as each step runs
            line = line.rstrip()
            if line and 'Warning' not in line:
                say('   ' + line)
        p.wait()
        ok = p.returncode == 0 or (os.path.exists(out) and os.path.getmtime(out) >= t0 - 1)   # Sports2D may exit non-zero on a harmless close() error
        summary.append((n, 'OK' if ok else f'FAILED (exit {p.returncode})', time.time() - t0))
        say(f'[{n}] {"OK" if ok else "FAILED"} in {time.time() - t0:.0f} s')
    say('\n===== summary =====')
    for n, st, dt in summary:
        say(f'  {n:18s} {st:28s} {dt:6.0f} s')
    say(f'  total {time.time() - t_all:.0f} s')
    idx = os.path.join(DEMO, 'index.html')
    if os.path.exists(idx):
        say(f'\nSupervisor dashboard: {idx}')
        if not a.no_open:
            try:
                webbrowser.open('file:///' + idx.replace('\\', '/'))
            except Exception:
                pass


if __name__ == '__main__':
    main()
