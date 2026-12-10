#!/usr/bin/env python3
"""
sports2d_cam2_metrics.py
--------------------------------------------------------------------------
Camera arm with Sports2D (single camera, 2D sagittal) for 5MWT trial 2, Cam2:

  1. runs Sports2D on the Cam2 video (RTMLib body_with_feet); metres from a Qualisys-matched scale
     (head-marker height vs camera head-to-heel pixels), the checkerboard, or a body height;
  2. reads Sports2D's metre .trc (keypoints) and .mot (Sports2D joint/segment angles);
  3. primary metrics from the keypoints: gait speed, cadence, step time, step length,
     hip flexion, knee flexion, AP trunk angle (same definitions as the earlier camera analysis);
  4. compares with Qualisys (5MWT TSV) and, if available, the Shimmer IMU results
     (imu_steps.csv, imu_trunk_pelvis.csv from shimmer_vs_qualisys.py);
  5. writes CSV tables and a PDF report.

Install once (Windows terminal):
  py -m pip install sports2d numpy pandas scipy matplotlib opencv-python
Run:
  cd C:\\gait
  py sports2d_cam2_metrics.py
Re-analyse without running Sports2D again:
  py sports2d_cam2_metrics.py --skip-sports2d

Needs gait_camera_vs_qualisys.py in the same folder (Qualisys kinematics and statistics).
"""
import argparse, glob, os, shutil, subprocess, sys, textwrap, warnings
import numpy as np, pandas as pd
from scipy.signal import butter, filtfilt, find_peaks
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
warnings.filterwarnings('ignore', category=RuntimeWarning)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gait_camera_vs_qualisys import agreement, icc_a1, read_qualisys, qualisys_kinematics   # noqa: E402

# =============================== CONFIG ===============================
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__))); from gait_paths import base as _base
BASE = _base()
VIDEO = os.path.join(BASE, 'Videos', 'Camera_2', 'Cam_2_5MWT_Trial_2.mp4')
QUALISYS_DIR = os.path.join(BASE, 'Qualisys', '5MWT')          # the trial-2 .tsv is found here
IMU_DIR = os.path.join(BASE, 'Results_5MWT_Trial_2', 'IMU')       # optional (shimmer_vs_qualisys.py output)
OUT = os.path.join(BASE, 'Results_5MWT_Trial_2', 'Sports2D_Cam2')
STATIC_TSV = os.path.join(QUALISYS_DIR, 'Static3 (FINAL).tsv')   # static trial (knee centre + stature estimate); None to skip
SCALE_SOURCE = 'qualisys'      # 'qualisys': head-marker height from Qualisys matched to the camera head-to-heel pixels
                               # 'board'   : SCALE_M_PER_PX from the checkerboard (or --board-distance)
                               # 'height'  : Sports2D's own metres from SUBJECT_HEIGHT_M
SUBJECT_HEIGHT_M = None        # measured stature; None = estimated from the static trial head markers (+0.06 m), else 1.75
SCALE_M_PER_PX = 0.00326       # Cam2 checkerboard scale (30 mm squares, board 3.27 m + 0.20 m) - used when SCALE_SOURCE = 'board'
VISIBLE_SIDE = 'right'         # side of the body facing Cam2 (walking +X, camera on the right side)
TIME_RANGE = (16.0, 21.7)      # video seconds containing the Cam2 pass (later pass at ~30 s is excluded)
OFFSET = 13.969                # video time - Qualisys time (s) for Cam2
CAM = 'Cam2'
# ======================================================================

QC, SC, MC, IC = '#ea580c', '#16a34a', '#7c3aed', '#2563eb'
A4 = (11.69, 8.27)
LBL = {'hip_R': 'Hip flexion R', 'hip_L': 'Hip flexion L', 'knee_R': 'Knee flexion R', 'knee_L': 'Knee flexion L',
       'ankle_R': 'Ankle dorsiflexion R', 'ankle_L': 'Ankle dorsiflexion L', 'trunk_ap': 'AP trunk angle (mean-centred)'}


# ----------------------------------------------------------------------------- Sports2D
def run_sports2d(a):
    exe = shutil.which('sports2d')
    if exe is None:
        sys.exit('sports2d command not found. Install it:  py -m pip install sports2d   (then open a new terminal)')
    os.makedirs(a.s2d_dir, exist_ok=True)
    cmd = [exe, '--video_input', a.video, '--time_range', str(a.time_range[0]), str(a.time_range[1]),
           '--first_person_height', str(a.height), '--visible_side', a.visible_side, 'none',
           '--nb_persons_to_detect', '1', '--person_ordering_method', 'greatest_displacement',
           '--pose_model', 'body_with_feet', '--mode', a.mode, '--det_frequency', '1',
           '--result_dir', a.s2d_dir, '--show_realtime_results', 'false', '--show_graphs', 'false',
           '--save_vid', 'true', '--save_pose', 'true', '--save_angles', 'true', '--calculate_angles', 'true']
    print('Running Sports2D:\n  ' + ' '.join(f'"{c}"' if ' ' in c else c for c in cmd), flush=True)
    rc = subprocess.call(cmd)
    if rc != 0:
        print(f'Sports2D returned code {rc}. If an option is rejected by your Sports2D version, remove it from run_sports2d() '
              'or run "sports2d --help" to see the accepted names.')


def find_outputs(folder):
    trc = [f for f in glob.glob(os.path.join(folder, '**', '*.trc'), recursive=True)
           if '_m_' in os.path.basename(f) and 'LSTM' not in f and 'person00' in f]
    if not trc:
        trc = [f for f in glob.glob(os.path.join(folder, '**', '*.trc'), recursive=True) if '_m_' in os.path.basename(f)]
    mot = [f for f in glob.glob(os.path.join(folder, '**', '*.mot'), recursive=True) if '_ik' not in f and 'person00' in f]
    if not mot:
        mot = [f for f in glob.glob(os.path.join(folder, '**', '*.mot'), recursive=True) if '_ik' not in f]
    if not trc:
        sys.exit(f'No metre .trc (*_m_*.trc) found in {folder}. Did Sports2D run, and is to_meters on?')
    return sorted(trc, key=os.path.getmtime)[-1], (sorted(mot, key=os.path.getmtime)[-1] if mot else None)


def read_trc(path):
    with open(path, encoding='utf-8', errors='replace') as f:
        lines = f.read().splitlines()
    hdr = next(i for i, l in enumerate(lines) if l.split('\t')[0].strip().lower().startswith('frame'))
    names = [n.strip() for n in lines[hdr].split('\t')[2:] if n.strip()]
    rows = []
    for l in lines[hdr + 1:]:
        p = l.split('\t')
        try:
            float(p[0]); rows.append([float(x) if x.strip() not in ('', 'nan', 'NaN') else np.nan for x in p[:2 + 3 * len(names)]])
        except (ValueError, IndexError):
            continue
    A = np.array([r + [np.nan] * (2 + 3 * len(names) - len(r)) for r in rows], float)
    df = pd.DataFrame({'frame': A[:, 0], 't': A[:, 1]})
    for k, n in enumerate(names):
        for j, ax in enumerate('XYZ'):
            df[f'{n}_{ax}'] = A[:, 2 + 3 * k + j]
    return df, names


def read_mot(path):
    with open(path, encoding='utf-8', errors='replace') as f:
        lines = f.read().splitlines()
    i = next((k for k, l in enumerate(lines) if l.strip().lower() == 'endheader'), -1)
    df = pd.read_csv(path, sep='\t', skiprows=i + 1)
    df.columns = [c.strip() for c in df.columns]
    return df


def kp(df, names, *cands):
    low = {n.lower(): n for n in names}
    for c in cands:
        if c.lower() in low:
            n = low[c.lower()]; return np.c_[df[f'{n}_X'].values, df[f'{n}_Y'].values]
    return None


# ----------------------------------------------------------------------------- camera metrics
def moving_mask(x, t, min_speed=0.3):
    """longest run where the mid-hip moves faster than min_speed m/s (drops filled/static frames)"""
    v = np.abs(np.gradient(pd.Series(x).rolling(5, center=True, min_periods=2).median().values, t))
    m = (v > min_speed) & ~np.isnan(v)
    best, i = (0, -1), 0
    while i < len(m):
        if m[i]:
            j = i
            while j + 1 < len(m) and m[j + 1]:
                j += 1
            if j - i > best[1] - best[0]:
                best = (i, j)
            i = j + 1
        else:
            i += 1
    out = np.zeros(len(m), bool)
    if best[1] >= best[0]:
        out[best[0]:best[1] + 1] = True
    return out


def camera_metrics(df, names, fps, edge_ok=None):
    P = {k: kp(df, names, *c) for k, c in {
        'RHip': ('RHip',), 'LHip': ('LHip',), 'RKnee': ('RKnee',), 'LKnee': ('LKnee',), 'RAnkle': ('RAnkle',), 'LAnkle': ('LAnkle',),
        'RHeel': ('RHeel',), 'LHeel': ('LHeel',), 'RBigToe': ('RBigToe',), 'LBigToe': ('LBigToe',),
        'Neck': ('Neck',), 'Hip': ('Hip', 'MidHip'), 'Head': ('Head',)}.items()}
    missing = [k for k, v in P.items() if v is None and k not in ('Hip', 'Head')]
    if missing:
        sys.exit('Keypoints missing in the .trc: ' + ', '.join(missing) + '. Use pose_model body_with_feet.')
    if P['Hip'] is None:
        P['Hip'] = (P['RHip'] + P['LHip']) / 2
    t = df['t'].values
    b, a_ = butter(4, min(6 / (fps / 2), 0.99))           # 6 Hz low-pass on gap-free stretches (as in the study pipeline)
    def lp(v):
        out = v.copy()
        for c in range(v.shape[1]):
            x = pd.Series(v[:, c]).interpolate(limit=3, limit_area='inside').to_numpy(copy=True); m = ~np.isnan(x)
            if m.sum() > 15:
                i0, i1 = np.where(m)[0][[0, -1]]; seg = pd.Series(x[i0:i1 + 1]).interpolate().values
                x[i0:i1 + 1] = filtfilt(b, a_, seg); x[~m] = np.nan
            out[:, c] = x
        return out
    P = {k: (lp(v) if v is not None else None) for k, v in P.items()}
    # orientation: Y up (head above hip), walking +X
    if P['Head'] is not None and np.nanmean(P['Head'][:, 1]) < np.nanmean(P['Hip'][:, 1]):
        for k in P:
            if P[k] is not None:
                P[k] = P[k] * [1, -1]
    ok = ~np.isnan(P['Hip'][:, 0])
    direction = np.sign(np.polyfit(t[ok], P['Hip'][ok, 0], 1)[0]) or 1.0
    if direction < 0:
        for k in P:
            if P[k] is not None:
                P[k] = P[k] * [-1, 1]
    walk = moving_mask(P['Hip'][:, 0], t)
    legs_ok = np.ones(len(t), bool) if edge_ok is None else edge_ok      # leg keypoints away from the image edge
    incl = lambda v: np.degrees(np.arctan2(v[:, 0], -v[:, 1]))      # distal segment vs downward vertical, + = forward
    C = pd.DataFrame({'t_video': t})
    for s in 'RL':
        th = incl(P[s + 'Knee'] - P[s + 'Hip']); sh = incl(P[s + 'Ankle'] - P[s + 'Knee'])
        ok_s = walk & (legs_ok if np.ndim(legs_ok) == 1 else legs_ok[s])
        C['hip_' + s] = np.where(ok_s, th, np.nan); C['knee_' + s] = np.where(ok_s, th - sh, np.nan)
        fv = P[s + 'BigToe'] - P[s + 'Heel']; ft = np.degrees(np.arctan2(fv[:, 1], fv[:, 0]))   # foot pitch, toe up +
        C['ankle_' + s] = np.where(ok_s & (np.abs(ft - sh) < 60), ft - sh, np.nan)
    tr = P['Neck'] - P['Hip']
    C['trunk_ap'] = np.where(walk & (legs_ok['trunk'] if isinstance(legs_ok, dict) else legs_ok), np.degrees(np.arctan2(tr[:, 0], tr[:, 1])), np.nan)
    C['hip_x'] = np.where(walk, P['Hip'][:, 0], np.nan)
    C['hip_y'] = np.where(walk & (legs_ok['trunk'] if isinstance(legs_ok, dict) else legs_ok), P['Hip'][:, 1], np.nan)
    # speed
    m = walk & ~np.isnan(P['Hip'][:, 0])
    speed = abs(np.polyfit(t[m], P['Hip'][m, 0], 1)[0]) if m.sum() > 5 else np.nan
    # Zeni events, excluding the first/last 0.1 s of the pass
    tw = t[walk]; lo, hi = (tw.min() + 0.1, tw.max() - 0.1) if len(tw) else (np.inf, -np.inf)
    ev = []
    for s in 'RL':
        h = pd.Series(P[s + 'Heel'][:, 0] - P['Hip'][:, 0]).interpolate(limit_direction='both').values
        to = pd.Series(P[s + 'BigToe'][:, 0] - P['Hip'][:, 0]).interpolate(limit_direction='both').values
        for arr, kind, key in [(h, 'HS', s + 'Heel'), (-to, 'TO', s + 'BigToe')]:
            for i in find_peaks(arr, prominence=0.05, distance=max(3, int(0.3 * fps)))[0]:
                side_ok = legs_ok[s] if isinstance(legs_ok, dict) else legs_ok
                near = side_ok[max(0, i - 2):i + 3]                 # foot away from the image edge around the event
                if walk[i] and lo <= t[i] <= hi and near.all():
                    ev.append((t[i], s, kind, P[key][i, 0]))
    E = pd.DataFrame(ev, columns=['t_video', 'side', 'event', 'x_m']).sort_values('t_video').reset_index(drop=True)
    hs = E[E.event == 'HS'].reset_index(drop=True); steps = []
    for k in range(len(hs) - 1):
        a, b = hs.iloc[k], hs.iloc[k + 1]
        if a.side != b.side and 0.3 < b.t_video - a.t_video < 1.0:
            steps.append(dict(t0_video=a.t_video, t1_video=b.t_video, sides=f'{a.side}->{b.side}', step_time=b.t_video - a.t_video,
                              step_length=abs(b.x_m - a.x_m)))
    return C, E, pd.DataFrame(steps), speed, dict(direction='left-to-right' if direction > 0 else 'right-to-left',
                                                  pass_video_s=(float(tw.min()), float(tw.max())) if len(tw) else (np.nan, np.nan))


def edge_mask(trc_path, n_frames, width, edge_px):
    """per-side masks: True where that leg's keypoints are > edge_px from the left/right image border (pixel .trc)"""
    px = trc_path.replace('_m_', '_px_')
    if not os.path.isfile(px):
        print('  (no pixel .trc found - image-edge exclusion skipped)'); return None
    d, nm = read_trc(px)
    if len(d) != n_frames:
        print('  (pixel .trc has a different length - image-edge exclusion skipped)'); return None
    def ok(keys):
        m = np.ones(len(d), bool)
        for k in keys:
            if f'{k}_X' in d:
                x = d[f'{k}_X'].values; m &= (x > edge_px) & (x < width - edge_px)
        return m
    return {'R': ok(['RHip', 'RKnee', 'RAnkle', 'RHeel', 'RBigToe']), 'L': ok(['LHip', 'LKnee', 'LAnkle', 'LHeel', 'LBigToe']),
            'trunk': ok(['Neck', 'RHip', 'LHip'])}


def estimate_stature(static_tsv):
    """stature estimate from a static trial: highest head marker + 0.06 m (head markers sit below the vertex)"""
    if not static_tsv or not os.path.isfile(static_tsv):
        return None
    qs, _, _ = read_qualisys(static_tsv)
    z = [np.nanmean(qs[m + ' Z'].values) for m in ('HeadFront', 'HeadL', 'HeadR') if m + ' Z' in qs]
    return (np.nanmax(z) / 1000 + 0.06) if z else None


def qualisys_scale(dfpx, names, t_video, q, offset, width, edge_px):
    """m/px = Qualisys head-marker height above the floor / camera Head-keypoint height above the heels (px),
    both over the same moments of the pass (falls back to the whole tracked walk for Qualisys)."""
    k = {n.lower(): n for n in names}
    need = ['head', 'lheel', 'rheel', 'hip' if 'hip' in k else 'rhip']
    if not all(n in k for n in need[:3]):
        sys.exit('Pixel .trc lacks Head/LHeel/RHeel keypoints for the Qualisys scale')
    hy = dfpx[f"{k['head']}_Y"].values; fy = np.fmax(dfpx[f"{k['lheel']}_Y"].values, dfpx[f"{k['rheel']}_Y"].values)
    hx = dfpx[f"{k['head']}_X"].values
    px = fy - hy                                         # image y grows downwards
    ok = np.isfinite(px) & (hx > edge_px) & (hx < width - edge_px)
    ok &= px > 0.8 * np.nanmedian(px[ok]) if ok.any() else ok
    tq = t_video - offset
    heads = [m for m in ('HeadFront', 'HeadL', 'HeadR') if m + ' Z' in q]
    Z = np.nanmean(q[[m + ' Z' for m in heads]].values, axis=1) / 1000
    zt = q['Time'].values; zok = np.isfinite(Z)
    win = zok & (zt >= np.nanmin(tq[ok])) & (zt <= np.nanmax(tq[ok])) if ok.any() else zok
    h_m = np.nanmean(Z[win]) if win.sum() > 10 else np.nanmean(Z[zok])
    both = ok & (tq >= zt[zok].min()) & (tq <= zt[zok].max())
    h_px = np.nanmedian(px[both]) if both.sum() > 5 else np.nanmedian(px[ok])
    return h_m / h_px, h_m, h_px, int(win.sum()), int(both.sum() if both.sum() > 5 else ok.sum())


def sports2d_angles(mot, t_video, direction_sign):
    """Sports2D's own angles, matched to our keys by name (definitions are Sports2D's)."""
    if mot is None:
        return None
    cols = {c.lower(): c for c in mot.columns}
    tcol = cols.get('time', mot.columns[0])
    out = pd.DataFrame({'t_video': t_video})
    tm = mot[tcol].values.astype(float)
    if tm.min() < t_video.min() - 0.5:          # Sports2D time starting at 0
        tm = tm + t_video.min() - tm.min()
    for key, words in {'hip_R': ('right', 'hip'), 'hip_L': ('left', 'hip'), 'knee_R': ('right', 'knee'), 'knee_L': ('left', 'knee'),
                       'trunk_ap': ('trunk',)}.items():
        c = next((cols[n] for n in cols if all(w in n for w in words)), None)
        if c is None:
            continue
        v = mot[c].values.astype(float)
        if key == 'trunk_ap':                    # segment angle from horizontal (~90 deg upright) -> forward lean
            v = (90 - v) if direction_sign > 0 else (v - 90)
        out[key] = np.interp(t_video, tm, v, left=np.nan, right=np.nan)
    return out


# ----------------------------------------------------------------------------- main
def main():
    global CAM
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cam', default=CAM, help='camera name used in output file names (Cam1, Cam2, Cam3)')
    ap.add_argument('--video', default=VIDEO); ap.add_argument('--tsv', default=None)
    ap.add_argument('--imu-dir', default=IMU_DIR); ap.add_argument('--out', default=OUT)
    ap.add_argument('--scale-source', choices=['qualisys', 'board', 'height'], default=SCALE_SOURCE)
    ap.add_argument('--height', type=float, default=SUBJECT_HEIGHT_M); ap.add_argument('--visible-side', default=VISIBLE_SIDE)
    ap.add_argument('--time-range', nargs=2, type=float, default=TIME_RANGE)
    ap.add_argument('--offset', type=float, default=OFFSET); ap.add_argument('--refine-sync', action='store_true')
    ap.add_argument('--mode', default='balanced'); ap.add_argument('--skip-sports2d', action='store_true')
    ap.add_argument('--scale', type=float, default=SCALE_M_PER_PX, help='metres per pixel at the walking line (overrides height)')
    ap.add_argument('--board-distance', type=float, default=None,
                    help='alternative to --scale: camera-to-walking-line distance (m); scale = distance / focal length (px)')
    ap.add_argument('--focal-px', type=float, default=1062.4, help='focal length in pixels (Cam2 calibration: fx 1061.5, fy 1063.3)')
    ap.add_argument('--edge', type=float, default=80, help='exclude leg keypoints within this many px of the image edge')
    ap.add_argument('--static', default=STATIC_TSV, help='static-trial TSV with KneeIn markers (true knee centre)')
    ap.add_argument('--s2d-dir', default=None, help='Sports2D output folder (default <out>/sports2d_output)')
    a = ap.parse_args()
    CAM = a.cam
    a.s2d_dir = a.s2d_dir or os.path.join(a.out, 'sports2d_output'); os.makedirs(a.out, exist_ok=True)
    if a.tsv is None:
        c = sorted(f for f in glob.glob(os.path.join(QUALISYS_DIR, '*.tsv')) if 'static' not in os.path.basename(f).lower())
        if not c:
            sys.exit('No walk .tsv in ' + QUALISYS_DIR + ' (or give --tsv)')
        full = [f for f in c if 'full' in os.path.basename(f).lower()]
        a.tsv = full[0] if full else c[0]
    print('Qualisys:', a.tsv)

    if a.height is None:
        a.height = estimate_stature(a.static) or 1.75
        print(f'Sports2D person height: {a.height:.2f} m (estimated from the static trial head markers + 0.06 m)'
              if a.static and os.path.isfile(a.static) else 'Sports2D person height: 1.75 m (default)')
    if not a.skip_sports2d:
        run_sports2d(a)
    trc_path, mot_path = find_outputs(a.s2d_dir)
    print('Sports2D pose  :', trc_path); print('Sports2D angles:', mot_path)
    q, fq, _ = read_qualisys(a.tsv); Q, QE, q_speed_clip, _ = qualisys_kinematics(q, fq, a.static)
    width, img_h = 720, 1280
    try:
        import cv2
        cap = cv2.VideoCapture(a.video); ok_, im = cap.read()
        if ok_:
            img_h, width = im.shape[:2]
    except Exception:
        pass
    if a.scale_source == 'height':
        df, names = read_trc(trc_path)
        a.scale_note = f'metres from Sports2D (person height {a.height:.2f} m)'
    else:
        px_path = trc_path.replace('_m_', '_px_')
        if not os.path.isfile(px_path):
            sys.exit('The pixel .trc (*_px_*.trc) is needed next to ' + trc_path)
        df, names = read_trc(px_path)
        if df.t.min() < a.time_range[0] - 0.5:
            df['t'] = df.t + a.time_range[0]
        if a.scale_source == 'board':
            a.scale = a.board_distance / a.focal_px if a.board_distance else a.scale
            a.scale_note = f'scale {a.scale:.5f} m/px from the checkerboard'
        else:
            a.scale, h_m, h_px, nq, nc = qualisys_scale(df, names, df.t.values, q, a.offset, width, a.edge)
            a.scale_note = (f'scale {a.scale:.5f} m/px from Qualisys head-marker height {h_m:.3f} m / camera head-to-heel {h_px:.0f} px '
                            f'({nq} Qualisys frames, {nc} camera frames)')
        print('Scale:', a.scale_note)
        for n in names:                                   # pixels -> metres, Y up
            df[f'{n}_X'] = df[f'{n}_X'] * a.scale
            df[f'{n}_Y'] = (img_h - df[f'{n}_Y']) * a.scale
    fps = 1 / np.nanmedian(np.diff(df.t.values))
    if df.t.min() < a.time_range[0] - 0.5:     # trc time relative to the start of time_range
        df['t'] = df.t + a.time_range[0]
    C, E, ST, cam_speed, info = camera_metrics(df, names, fps, edge_mask(trc_path, len(df), width, a.edge))
    S2 = sports2d_angles(read_mot(mot_path) if mot_path else None, C.t_video.values, 1 if info['direction'] == 'left-to-right' else -1)
    if S2 is not None:
        for k in ['hip_R', 'hip_L', 'knee_R', 'knee_L', 'trunk_ap']:
            if k in S2:
                S2[k] = np.where(C[k].notna(), S2[k], np.nan)       # same frames as the keypoint angles
    print(f'{CAM}: {len(df)} frames at {fps:.2f} fps; walking {info["direction"]}; pass in video {info["pass_video_s"][0]:.2f}-{info["pass_video_s"][1]:.2f} s')

    # ---- Qualisys
    sacrum_x = q['WaistBack X'].values / 1000                     # tracked samples only (NaN elsewhere)

    def sync_stats(offset):
        tq = C.t_video.values - offset; inq = (tq >= Q.t.min() + 0.05) & (tq <= Q.t.max() - 0.05); vals = []
        for k in ('hip_R', 'hip_L', 'knee_R', 'knee_L'):
            v = icc_a1(np.where(inq, np.interp(tq, Q.t, Q[k]), np.nan), C[k].values)
            if not np.isnan(v):
                vals.append(v)
        return np.mean(vals) if vals else np.nan
    if a.refine_sync:
        scan = [(d, sync_stats(a.offset + d)) for d in np.arange(-0.15, 0.1501, 0.005)]
        d, s = max([x for x in scan if not np.isnan(x[1])], key=lambda x: x[1])
        print(f'sync refined: {a.offset:.3f} -> {a.offset + d:.3f} s (mean hip/knee ICC {s:.3f})'); a.offset += d
    C['t_q'] = C.t_video - a.offset
    inq = (C.t_q >= Q.t.min() + 0.05) & (C.t_q <= Q.t.max() - 0.05)
    for k in LBL:
        C['Q_' + k] = np.where(inq, np.interp(C.t_q, Q.t, Q[k]), np.nan)
    C.to_csv(os.path.join(a.out, f'{CAM}_sports2d_angles_vs_qualisys.csv'), index=False)
    # gait events on the Qualisys clock, matched to the nearest Qualisys event of the same kind and side (for joining cameras)
    if len(E):
        E = E.copy(); E['t_q'] = E.t_video - a.offset; E['qualisys_t'] = np.nan
        for i, r in E.iterrows():
            qq = QE[(QE.event == r.event) & (QE.side == r.side)] if 'side' in QE else QE[QE.event == r.event]
            if len(qq):
                j = (qq.t - r.t_q).abs().idxmin()
                if abs(qq.t[j] - r.t_q) < 0.2:
                    E.loc[i, 'qualisys_t'] = qq.t[j]
        E['diff_ms'] = 1000 * (E.t_q - E.qualisys_t)
        E.to_csv(os.path.join(a.out, f'{CAM}_sports2d_events.csv'), index=False)

    # ---- angle agreement: keypoint angles (ours) and Sports2D's own angles
    rows = []
    for src, D in [('Sports2D keypoints (study definitions)', C), ("Sports2D .mot angles (Sports2D definitions)", S2)]:
        if D is None:
            continue
        for k in LBL:
            if k not in D:
                continue
            ref = C['Q_' + k].values.copy(); cv = D[k].values.copy(); m = ~np.isnan(ref) & ~np.isnan(cv)
            if k == 'trunk_ap' and m.sum() > 2:
                ref = ref - ref[m].mean(); cv = cv - cv[m].mean()
            s = agreement(ref, cv); s.update(source=src, parameter=LBL[k], key=k); rows.append(s)
    A = pd.DataFrame(rows)
    A = A.reindex(columns=['source', 'parameter', 'n', 'qualisys_ROM', 'camera_ROM', 'ROM_diff', 'peak_max_diff', 'bias', 'LoA_low',
                           'LoA_high', 'MAE', 'RMSE', 'r', 'ICC_A1', 'key'])
    A.to_csv(os.path.join(a.out, f'{CAM}_sports2d_angle_agreement.csv'), index=False)

    # ---- spatiotemporal: camera vs Qualisys vs IMU
    ST['t0_q'] = ST.t0_video - a.offset if len(ST) else []
    ST['t1_q'] = ST.t1_video - a.offset if len(ST) else []
    qhs = QE[QE.event == 'HS'].sort_values('t').reset_index(drop=True)
    qsteps = pd.DataFrame([dict(t0=qhs.t[i], t1=qhs.t[i + 1], step_time=qhs.t[i + 1] - qhs.t[i], step_length=abs(qhs.pos_m[i + 1] - qhs.pos_m[i]))
                           for i in range(len(qhs) - 1) if qhs.side[i] != qhs.side[i + 1]])
    imu_steps = imu_trunk = None
    if a.imu_dir and os.path.isfile(os.path.join(a.imu_dir, 'imu_steps.csv')):
        imu_steps = pd.read_csv(os.path.join(a.imu_dir, 'imu_steps.csv'))
        if os.path.isfile(os.path.join(a.imu_dir, 'imu_trunk_pelvis.csv')):
            imu_trunk = pd.read_csv(os.path.join(a.imu_dir, 'imu_trunk_pelvis.csv'))
        print('IMU results:', a.imu_dir)
    for i, r in ST.iterrows():
        if len(qsteps):
            j = (qsteps.t1 - r.t1_q).abs().idxmin()
            if abs(qsteps.t1[j] - r.t1_q) < 0.25:
                ST.loc[i, 'q_step_time'] = qsteps.step_time[j]; ST.loc[i, 'q_step_length'] = qsteps.step_length[j]
        if imu_steps is not None and len(imu_steps):
            j = (imu_steps.t1 - r.t1_q).abs().idxmin()
            if abs(imu_steps.t1[j] - r.t1_q) < 0.3:
                ST.loc[i, 'imu_step_time'] = imu_steps.step_time[j]; ST.loc[i, 'imu_step_length'] = imu_steps.step_length[j]
    ST.to_csv(os.path.join(a.out, f'{CAM}_sports2d_steps.csv'), index=False)
    pw = C.t_q[C.hip_x.notna()]
    mq = (q['Time'].values >= pw.min()) & (q['Time'].values <= pw.max()) & ~np.isnan(sacrum_x)
    q_speed = abs(np.polyfit(q['Time'].values[mq], sacrum_x[mq], 1)[0]) if mq.sum() > 10 else q_speed_clip
    imu_speed = np.nan
    if imu_steps is not None and len(imu_steps):
        w = imu_steps[(imu_steps.t0 >= pw.min() - 0.3) & (imu_steps.t1 <= pw.max() + 0.3)]
        imu_speed = w.step_length.sum() / w.step_time.sum() if len(w) else np.nan

    def mean_col(c):
        return ST[c].mean() if c in ST and ST[c].notna().any() else np.nan
    SP = pd.DataFrame([
        dict(parameter='Gait speed (m/s)', camera=cam_speed, qualisys=q_speed, imu=imu_speed, n_camera=1),
        dict(parameter='Cadence (steps/min)', camera=60 / mean_col('step_time'), qualisys=60 / mean_col('q_step_time') if mean_col('q_step_time') > 0 else np.nan,
             imu=60 / mean_col('imu_step_time') if mean_col('imu_step_time') > 0 else np.nan, n_camera=len(ST)),
        dict(parameter='Step time (s)', camera=mean_col('step_time'), qualisys=mean_col('q_step_time'), imu=mean_col('imu_step_time'), n_camera=len(ST)),
        dict(parameter='Step length (m)', camera=mean_col('step_length'), qualisys=mean_col('q_step_length'), imu=mean_col('imu_step_length'), n_camera=len(ST))])
    SP['camera_vs_qualisys_%'] = 100 * (SP.camera - SP.qualisys) / SP.qualisys
    SP['camera_vs_imu_%'] = 100 * (SP.camera - SP.imu) / SP.imu
    SP.to_csv(os.path.join(a.out, f'{CAM}_sports2d_spatiotemporal.csv'), index=False)

    # ---- trunk AP: camera vs IMU (T12) over the camera pass
    trunk_imu = None
    if imu_trunk is not None and 'T12_ap' in imu_trunk:
        m = C.trunk_ap.notna() & (C.t_q >= imu_trunk.t.min()) & (C.t_q <= imu_trunk.t.max())
        if m.sum() > 5:
            cv = C.trunk_ap[m].values; iv = np.interp(C.t_q[m], imu_trunk.t, imu_trunk.T12_ap)
            s = agreement(iv - iv.mean(), cv - cv.mean()); trunk_imu = s
            pd.DataFrame([s]).to_csv(os.path.join(a.out, f'{CAM}_sports2d_trunk_vs_imu.csv'), index=False)

    # ---- PDF
    pdf_path = os.path.join(a.out, f'{CAM}_Sports2D_report.pdf'); pg = [1]

    def foot(fig):
        fig.text(0.5, 0.015, f'{CAM} Sports2D vs Qualisys{" vs IMU" if imu_steps is not None else ""}  -  page {pg[0]}', ha='center', fontsize=7, color='0.45'); pg[0] += 1

    def table(ax, df, colw=None, shade=None, fs=8.5):
        ax.axis('off')
        cells = [['' if (isinstance(v, float) and np.isnan(v)) else ((f'{v:.3g}' if abs(v) > 1e-9 else '0') if isinstance(v, (float, np.floating)) else str(v)) for v in r]
                 for r in df.itertuples(index=False)]
        tb = ax.table(cellText=cells, colLabels=list(df.columns), loc='upper center', cellLoc='center', colWidths=colw)
        tb.auto_set_font_size(False); tb.set_fontsize(fs); tb.scale(1, 1.5)
        for (r, c), cell in tb.get_celld().items():
            if r == 0:
                cell.set_facecolor('#f3f3f3'); cell.set_text_props(fontweight='bold')
            elif shade is not None and c == shade:
                try:
                    v = float(cells[r - 1][c]); cell.set_facecolor('#dcfce7' if v >= 0.9 else '#fef9c3' if v >= 0.75 else '#fee2e2')
                except ValueError:
                    pass
    with PdfPages(pdf_path) as pdf:
        fig = plt.figure(figsize=A4)
        fig.text(0.04, 0.93, f'{CAM} with Sports2D - primary gait metrics vs Qualisys' + (' and IMU' if imu_steps is not None else ''), fontsize=16, fontweight='bold')
        fig.text(0.04, 0.89, textwrap.fill(f'Video {os.path.basename(a.video)}, {a.time_range[0]}-{a.time_range[1]} s; {a.scale_note}; '
                                           f'walking {info["direction"]}; offset video-Qualisys {a.offset:.3f} s. Angles from Sports2D keypoints with the study definitions '
                                           '(hip = thigh vs vertical, knee = thigh - shank, trunk = neck-mid-hip vs vertical).', 160), fontsize=9, color='0.3', va='top')
        T = SP[['parameter', 'camera', 'qualisys', 'imu', 'camera_vs_qualisys_%', 'camera_vs_imu_%', 'n_camera']].copy()
        T.columns = ['Parameter', 'Camera (Sports2D)', 'Qualisys', 'IMU', 'Cam vs Q (%)', 'Cam vs IMU (%)', 'Camera steps']
        table(fig.add_axes([0.04, 0.55, 0.92, 0.28]), T, colw=[0.22, 0.13, 0.13, 0.13, 0.13, 0.13, 0.13])
        A1 = A[A.source.str.startswith('Sports2D keypoints')][['parameter', 'n', 'ROM_diff', 'bias', 'MAE', 'RMSE', 'r', 'ICC_A1']].copy()
        A1.columns = ['Angle (keypoints)', 'Frames', 'ROM diff (°)', 'Bias (°)', 'MAE (°)', 'RMSE (°)', 'r', 'ICC']
        if trunk_imu:
            fig.text(0.04, 0.12, f'AP trunk angle camera vs IMU T12 (mean-centred): ICC {trunk_imu.get("ICC_A1", np.nan):.2f}, RMSE {trunk_imu.get("RMSE", np.nan):.2f}°, '
                     f'n {trunk_imu.get("n", 0)}', fontsize=9)
        table(fig.add_axes([0.04, 0.16, 0.92, 0.33]), A1, colw=[0.25] + [0.107] * 7, shade=7)
        foot(fig); pdf.savefig(fig); plt.close(fig)

        fig, axs = plt.subplots(2, 3, figsize=A4); axs = axs.ravel()
        for ax, k in zip(axs, ['hip_R', 'hip_L', 'trunk_ap', 'knee_R', 'knee_L']):
            m = C['Q_' + k].notna() | C[k].notna(); qv, cv = C['Q_' + k].values, C[k].values
            if k == 'trunk_ap':
                mm = ~np.isnan(qv) & ~np.isnan(cv)
                if mm.any():
                    qv = qv - qv[mm].mean(); cv = cv - cv[mm].mean()
            ax.plot(C.t_q, qv, color=QC, lw=2.2, label='Qualisys'); ax.plot(C.t_q, cv, color=SC, lw=1.7, label='Sports2D keypoints')
            if S2 is not None and k in S2:
                sv = S2[k].values
                if k == 'trunk_ap':
                    sv = sv - np.nanmean(sv)
                ax.plot(C.t_q, sv, color=MC, lw=1.1, ls='--', label='Sports2D .mot')
            if k == 'trunk_ap' and imu_trunk is not None and 'T12_ap' in imu_trunk:
                iv = np.interp(C.t_q, imu_trunk.t, imu_trunk.T12_ap, left=np.nan, right=np.nan); mm = C.trunk_ap.notna().values & ~np.isnan(iv)
                if mm.any():
                    ax.plot(C.t_q[mm], iv[mm] - iv[mm].mean(), color=IC, lw=1.4, label='IMU T12')
            r = A[(A.key == k) & A.source.str.startswith('Sports2D keypoints')]
            ttl = LBL[k] + (f'\nICC {r.ICC_A1.iloc[0]:.2f}, RMSE {r.RMSE.iloc[0]:.1f}°' if len(r) and not np.isnan(r.ICC_A1.iloc[0]) else '')
            ax.set_title(ttl, loc='left', fontsize=9, fontweight='bold'); ax.grid(alpha=.25); ax.tick_params(labelsize=7)
            tv = C.t_q[C[k].notna()]
            if len(tv):
                ax.set_xlim(tv.min() - 0.2, tv.max() + 0.2)
            ax.set_xlabel('Qualisys time (s)', fontsize=8); ax.set_ylabel('°', fontsize=8)
        axs[-1].axis('off')
        h, l = [], []
        for ax in axs:
            for hh, ll in zip(*ax.get_legend_handles_labels()):
                if ll not in l:
                    h.append(hh); l.append(ll)
        fig.legend(h, l, loc='upper left', ncol=4, frameon=False, bbox_to_anchor=(0.02, 0.97))
        fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.08, hspace=0.5, wspace=0.25); foot(fig); pdf.savefig(fig); plt.close(fig)

        fig = plt.figure(figsize=A4); fig.text(0.04, 0.94, 'Angle agreement (both Sports2D angle sources) and steps', fontsize=13, fontweight='bold')
        A2 = A[['source', 'parameter', 'n', 'bias', 'LoA_low', 'LoA_high', 'RMSE', 'r', 'ICC_A1']].copy()
        A2.columns = ['Source', 'Angle', 'n', 'Bias', 'LoA low', 'LoA high', 'RMSE', 'r', 'ICC']
        table(fig.add_axes([0.03, 0.5, 0.94, 0.4]), A2, colw=[0.3, 0.2] + [0.0625] * 7, shade=8, fs=7.5)
        if len(ST):
            S3 = ST[[c for c in ['sides', 't0_q', 't1_q', 'step_time', 'q_step_time', 'imu_step_time', 'step_length', 'q_step_length', 'imu_step_length'] if c in ST]].copy()
            table(fig.add_axes([0.03, 0.06, 0.94, 0.38]), S3, fs=7.5)
        foot(fig); pdf.savefig(fig); plt.close(fig)

    pd.set_option('display.width', 200)
    print('\nSpatiotemporal:'); print(SP.round(3).to_string(index=False))
    print('\nAngles (Sports2D keypoints, study definitions):')
    print(A[A.source.str.startswith('Sports2D keypoints')][['parameter', 'n', 'bias', 'RMSE', 'ICC_A1']].round(2).to_string(index=False))
    if S2 is not None:
        print("\nAngles (Sports2D's own .mot angles):")
        print(A[A.source.str.startswith('Sports2D .mot')][['parameter', 'n', 'bias', 'RMSE', 'ICC_A1']].round(2).to_string(index=False))
    if trunk_imu:
        print(f'\nAP trunk camera vs IMU T12 (mean-centred): ICC {trunk_imu["ICC_A1"]:.2f}, RMSE {trunk_imu["RMSE"]:.2f} deg')
    print('\nWrote', pdf_path)


if __name__ == '__main__':
    main()
