#!/usr/bin/env python3
"""
sports2d_tug.py
--------------------------------------------------------------------------
Camera arm for the TUG trial (12 Nov 2026) with Sports2D, compared with Qualisys and the Shimmer IMUs.

What each camera sees (checked on the videos):
  Cam1  side view of the chair: seated -> sit-to-stand -> first steps (leaves the frame at the right)
        -> return walk -> turn-to-sit -> stand-to-sit -> seated.
        Gives: TUG total time, sit-to-stand / stand-to-sit / turn-to-sit times, trunk lean and its
        angular velocity in sit-to-stand, neck (≈T2) vertical velocity.
  Cam2  side view of the 3 m end: walk out -> turn 1 at the cone -> walk back.
        Gives: turn 1 timing and turning speed (2D estimate), step time / cadence, walking speed,
        AP trunk angle while walking, pelvis vertical motion.

Steps:
  1. runs Sports2D on each video (RTMLib body_with_feet, one person, metres from the body height);
  2. reads the metre and pixel .trc files;
  3. finds the time offset video -> Qualisys (start value from the file times, refined by
     cross-correlation: Cam1 neck height vs Qualisys T2 height; Cam2 hip velocity vs Qualisys velocity);
  4. computes the TUG metrics with the same rules as the Qualisys reference;
  5. compares with Qualisys (and the IMU, if tug_imu_vs_qualisys.py has been run): tables, frame-wise
     statistics, overlays (PDF), and fills the camera column of TUG_agreement_analysis.xlsx.

Install once:   py -m pip install sports2d openpyxl
Run:            cd C:\\gait
                py sports2d_tug.py
Re-analyse without running Sports2D again:
                py sports2d_tug.py --skip-sports2d
One camera only:
                py sports2d_tug.py --cams Cam1
Combine Cam1 + Cam2 into one camera timeline (whole-TUG steps, overlap check, combined agreement):
                py sports2d_tug.py --skip-sports2d --combine
Re-run Sports2D for one camera only, reuse the other's output:
                py sports2d_tug.py --combine --run-cams Cam1
Needs in the same folder: tug_imu_vs_qualisys.py, gait_camera_vs_qualisys.py, shimmer_vs_qualisys.py,
qtm_label_repair.py, qualisys_tug_reference.py, and the Qualisys TUG results (qualisys_tug_reference.py).
"""
import argparse, glob, os, shutil, subprocess, sys, warnings
import numpy as np, pandas as pd
from scipy.signal import butter, filtfilt, find_peaks
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
warnings.filterwarnings('ignore', category=RuntimeWarning)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from gait_camera_vs_qualisys import icc_a1          # noqa: E402

# =============================== CONFIG ===============================
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__))); from gait_paths import base as _base
BASE = _base()
QUALISYS_DIR = os.path.join(BASE, 'Results_TUG')                  # output of qualisys_tug_reference.py
IMU_DIR = os.path.join(QUALISYS_DIR, 'IMU')                       # output of tug_imu_vs_qualisys.py (optional)
OUT = os.path.join(QUALISYS_DIR, 'Sports2D')
SUBJECT_HEIGHT_M = 1.78        # stature estimated from the static trial (head markers + 0.06 m); Sports2D metres use it
CAMS = {
    # time_range = video seconds to analyse; offset = video time - Qualisys time (s). The offsets come from the
    # video file times (+1 s, as found for the 5MWT) and the visible events; the script refines them (+-1.5 s).
    # segments: the subject leaves Cam1's view (~37-39.7 s) and Sports2D then starts a new person ID, keeping only
    # one of them -> Cam1 is processed as two segments (sit-to-stand / return + sit) and joined here.
    'Cam1': dict(video=os.path.join(BASE, 'Videos', 'Camera_1', 'Cam_1_TUG.mp4'), segments=[(31.0, 37.0), (39.5, 46.0)], offset=29.8),
    'Cam2': dict(video=os.path.join(BASE, 'Videos', 'Camera_2', 'Cam_2_TUG.mp4'), segments=[(29.5, 37.0)], offset=24.6),
}
SCALE_M_PER_PX = {'Cam1': None, 'Cam2': None}   # None = taken from Sports2D (segment with the most upright frames)

TRUNK_EDGE_PX = 0               # frames dropped when a trunk keypoint is outside the image (+ this margin, px)
EDGE_PX = 40                   # leg keypoints closer than this to the left/right image border are not used for steps
# ======================================================================

QC, IC, CC = '#d95f02', '#1b9e77', '#7570b3'
PHASE_COL = {'seated': '#f0f0f0', 'sit-to-stand': '#fde0c5', 'walk out': '#d9ecd0', 'turn 1': '#cfe0f3',
             'walk back': '#d9ecd0', 'turn 2 + stand-to-sit': '#e6d6ee'}


# ----------------------------------------------------------------------------- Sports2D
def run_sports2d(video, time_range, height, out_dir, mode):
    exe = shutil.which('sports2d')
    if exe is None:
        sys.exit('sports2d command not found. Install it:  py -m pip install sports2d   (then open a new terminal)')
    if not os.path.isfile(video):
        sys.exit(f'Video not found: {video}  (edit CAMS at the top of the script)')
    os.makedirs(out_dir, exist_ok=True)
    cmd = [exe, '--video_input', video, '--time_range', str(time_range[0]), str(time_range[1]),
           '--first_person_height', str(height), '--visible_side', 'auto',
           '--nb_persons_to_detect', '1', '--person_ordering_method', 'greatest_displacement',
           '--pose_model', 'body_with_feet', '--mode', mode, '--det_frequency', '1',
           '--result_dir', out_dir, '--show_realtime_results', 'false', '--show_graphs', 'false',
           '--save_vid', 'true', '--save_pose', 'true', '--save_angles', 'true', '--calculate_angles', 'true']
    extra = ['--fill_large_gaps_with', 'nan', '--interp_gap_smaller_than', '10']   # no invented keypoints when the person is out of view
    print('Running Sports2D:\n  ' + ' '.join(f'"{c}"' if ' ' in c else c for c in cmd + extra), flush=True)
    rc = subprocess.call(cmd + extra)
    if find_trc(out_dir, 'px') is None:          # option names not accepted by this Sports2D version -> run without them
        print('Sports2D produced no output with the gap options; running again without them.')
        rc = subprocess.call(cmd)
    if find_trc(out_dir, 'px') is None:
        sys.exit(f'Sports2D failed (code {rc}) for {video} {time_range}. Run "sports2d --help" to check the option names.')
    if rc != 0:
        print(f'  (Sports2D exited with code {rc} after writing its files - known harmless issue in some versions)')


def find_trc(folder, kind):
    f = [p for p in glob.glob(os.path.join(folder, '**', f'*_{kind}_*.trc'), recursive=True) if 'LSTM' not in p]
    p0 = [p for p in f if 'person00' in p]
    f = p0 or f
    return sorted(f, key=os.path.getmtime)[-1] if f else None


def read_trc(path):
    with open(path, encoding='utf-8', errors='replace') as fh:
        lines = fh.read().splitlines()
    hdr = next(i for i, l in enumerate(lines) if l.split('\t')[0].strip().lower().startswith('frame'))
    names = [n.strip() for n in lines[hdr].split('\t')[2:] if n.strip()]
    rows = []
    for l in lines[hdr + 1:]:
        p = l.split('\t')
        try:
            float(p[0])
        except (ValueError, IndexError):
            continue
        r = [float(x) if x.strip() not in ('', 'nan', 'NaN') else np.nan for x in p[:2 + 3 * len(names)]]
        rows.append(r + [np.nan] * (2 + 3 * len(names) - len(r)))
    A = np.array(rows, float)
    d = {'frame': A[:, 0], 't': A[:, 1]}
    for k, n in enumerate(names):
        d[n] = A[:, 2 + 3 * k:4 + 3 * k]
    return d, names


# ----------------------------------------------------------------------------- helpers
def lp_gaps(x, fs, fc=6.0, max_gap=5, min_len=15):
    x = np.array(x, float); out = np.full_like(x, np.nan)
    if x.ndim == 1:
        return lp_gaps(x[:, None], fs, fc, max_gap, min_len)[:, 0]
    b, a = butter(4, min(fc / (fs / 2), 0.99))
    ok = np.isfinite(x).all(1); idx = np.where(ok)[0]
    if len(idx) < min_len:
        return out
    for r in np.split(idx, np.where(np.diff(idx) > max_gap + 1)[0] + 1):
        if len(r) < min_len:
            continue
        rr = np.arange(r[0], r[-1] + 1)
        seg = np.column_stack([np.interp(rr, r, x[r, k]) for k in range(x.shape[1])])
        out[rr] = filtfilt(b, a, seg, axis=0) if len(rr) > 27 else seg
    return out


def stats(q, s):
    q, s = np.asarray(q, float), np.asarray(s, float); m = np.isfinite(q) & np.isfinite(s)
    if m.sum() < 10:
        return dict(n=int(m.sum()))
    d = s[m] - q[m]; bias = d.mean() if abs(d.mean()) > 1e-9 else 0.0
    return dict(n=int(m.sum()), ICC_A1=icc_a1(q[m], s[m]), r=np.corrcoef(q[m], s[m])[0, 1], RMSE=np.sqrt((d ** 2).mean()),
                MAE=np.abs(d).mean(), bias=bias, LoA_low=d.mean() - 1.96 * d.std(ddof=1), LoA_high=d.mean() + 1.96 * d.std(ddof=1),
                range_Q=np.ptp(q[m]), range_cam=np.ptp(s[m]), range_diff=np.ptp(s[m]) - np.ptp(q[m]))


def highpass_stretches(x, mask, fs=100.0, fc=0.8):
    """0.8 Hz high-pass per continuous stretch (pelvis bounce without slow perspective/height trends)"""
    out = np.full(len(x), np.nan); idx = np.where(mask & np.isfinite(x))[0]
    b, a = butter(2, fc / (fs / 2), 'high')
    for r in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
        if len(r) >= 30:
            out[r] = filtfilt(b, a, x[r])
    return out


def grade(v):
    return '' if not np.isfinite(v) else 'excellent' if v >= 0.9 else 'good' if v >= 0.75 else 'moderate' if v >= 0.5 else 'poor'


def xcorr_lag(t_cam, s_cam, t_q, s_q, guess, span=1.5, step=None):
    """best offset (video - Qualisys) maximising r between camera and Qualisys signals"""
    step = step or 1 / 60
    best = (-2, guess)
    for off in np.arange(guess - span, guess + span + 1e-9, step):
        c = np.interp(t_q + off, t_cam, s_cam, left=np.nan, right=np.nan)
        m = np.isfinite(c) & np.isfinite(s_q)
        if m.sum() < 30:
            continue
        r = np.corrcoef(c[m], s_q[m])[0, 1]
        if r > best[0]:
            best = (r, off)
    return best[1], best[0]


# ----------------------------------------------------------------------------- camera signals
def load_camera(seg_dirs, width_px, scale=None):
    """Join the Sports2D pixel .trc files of all segments of one camera (video time) and convert them to metres
    with ONE scale (m/px), so segments share the same coordinates. Returns dict name -> (n,2) [m, Y up], t, fs,
    edge mask, scale used."""
    segs = []
    for sd in seg_dirs:
        px, m = find_trc(sd, 'px'), find_trc(sd, 'm')
        if px is None:
            sys.exit(f'No pixel .trc found in {sd}. Did Sports2D run for this segment?')
        dp, names = read_trc(px)
        r_seg, n_up = np.nan, 0
        if m is not None:
            dm, _ = read_trc(m)
            if len(dm['t']) and 'Neck' in dm and 'Hip' in dm:
                # match frames by time, ratio of neck-hip length in metres vs pixels
                tm = np.round(dm['t'], 3); tp = np.round(dp['t'], 3)
                common, im, ip = np.intersect1d(tm, tp, return_indices=True)
                lm = np.linalg.norm(dm['Neck'][im, :2] - dm['Hip'][im, :2], axis=1)
                lp_ = np.linalg.norm(dp['Neck'][ip, :2] - dp['Hip'][ip, :2], axis=1)
                ok = np.isfinite(lm) & np.isfinite(lp_) & (lp_ > 20)
                r_seg = np.nanmedian(lm[ok] / lp_[ok]) if ok.sum() > 5 else np.nan
        ank = np.nanmean(np.stack([dp[k][:, 1] for k in ('LAnkle', 'RAnkle') if k in dp]), 0) if any(k in dp for k in ('LAnkle', 'RAnkle')) else np.full(len(dp['t']), np.nan)
        segs.append(dict(d=dp, names=names, r=r_seg, span=ank - dp['Neck'][:, 1], file=px))
    allspan = np.concatenate([g['span'] for g in segs]); top = np.nanpercentile(allspan, 98) if np.isfinite(allspan).any() else np.nan
    for g in segs:
        g['n_up'] = int(np.sum(g['span'] > 0.85 * top)) if np.isfinite(top) else 0
    if scale is None:
        cand = [g for g in segs if np.isfinite(g['r'])]
        if not cand:
            sys.exit('Could not derive a metre scale from the Sports2D files; set SCALE_M_PER_PX at the top of the script.')
        scale = max(cand, key=lambda g: g['n_up'])['r']
    names = segs[0]['names']
    t = np.concatenate([g['d']['t'] for g in segs]); order = np.argsort(t, kind='stable')
    t = t[order]; keep = np.r_[True, np.diff(t) > 1e-6]
    D = {}
    for n in names:
        if all(n in g['d'] for g in segs):
            A = np.concatenate([g['d'][n][:, :2] for g in segs])[order][keep]
            edge_n = (A[:, 0] < EDGE_PX) | (A[:, 0] > width_px - EDGE_PX)
            D[n] = (A * [scale, -scale], edge_n, A[:, 0], width_px)
    t = t[keep]
    for g in segs:
        print(f"    {os.path.basename(g['file'])}: {np.isfinite(g['d']['Neck'][:, 0]).sum()} frames with the person, "
              f"{g['d']['t'][0]:.2f}-{g['d']['t'][-1]:.2f} s, Sports2D scale {g['r'] * 1000 if np.isfinite(g['r']) else np.nan:.3f} mm/px, upright frames {g['n_up']}")
    print(f'    metres: {scale * 1000:.3f} mm/px for all segments')
    return D, names, t, scale


def camera_signals(D, names, t):
    fs = 1 / np.median(np.diff(t))
    # body at the image edge (entering/leaving the view): keypoints there are unreliable -> drop those frames
    trunk_keys = [k for k in ('Neck', 'Hip', 'LShoulder', 'RShoulder', 'LHip', 'RHip', 'Head') if k in D]
    near = np.zeros(len(t), bool)
    for k in trunk_keys:
        x = D[k][2]
        near |= (x < TRUNK_EDGE_PX) | (x > D[k][3] - TRUNK_EDGE_PX)
    near = pd.Series(near).rolling(3, center=True, min_periods=1).max().astype(bool).values
    D = {k: (np.where(near[:, None], np.nan, v[0]),) + tuple(v[1:]) for k, v in D.items()}
    low = {n.lower(): n for n in names}
    def K(*c):
        for k in c:
            if k.lower() in low and low[k.lower()] in D:
                return lp_gaps(D[low[k.lower()]][0], fs)
        return None
    P = {k: K(*c) for k, c in {'Neck': ('Neck',), 'Hip': ('Hip', 'MidHip'), 'Head': ('Head',), 'Nose': ('Nose',),
                                'LSh': ('LShoulder',), 'RSh': ('RShoulder',), 'LHip': ('LHip',), 'RHip': ('RHip',),
                                'LHeel': ('LHeel',), 'RHeel': ('RHeel',), 'LToe': ('LBigToe',), 'RToe': ('RBigToe',)}.items()}
    for k in ('Neck', 'LSh', 'RSh', 'LHeel', 'RHeel', 'LToe', 'RToe'):
        if P[k] is None:
            sys.exit(f'Keypoint {k} missing. Run Sports2D with --pose_model body_with_feet.')
    if P['Hip'] is None:
        P['Hip'] = (P['LHip'] + P['RHip']) / 2
    edge = np.ones(len(t), bool)
    for k in ('LHeel', 'RHeel', 'LBigToe', 'RBigToe', 'LAnkle', 'RAnkle'):
        if k in D:
            edge &= ~D[k][1]
    vel = lambda p: np.gradient(p, 1 / fs, axis=0)
    hip_v = vel(P['Hip']); neck_v = vel(P['Neck'])
    spd = np.nanmedian(np.stack([np.linalg.norm(vel(P[k]), axis=1) for k in ('Neck', 'Hip', 'Head' if P['Head'] is not None else 'Neck')]), 0)
    # facing direction (+1 = facing +X): from the feet (toe ahead of heel), else from the walking direction
    foot = np.nanmean(np.stack([P['LToe'][:, 0] - P['LHeel'][:, 0], P['RToe'][:, 0] - P['RHeel'][:, 0]]), 0)
    face = np.sign(lp_gaps(foot, fs, fc=1.0))
    face = np.where(np.abs(hip_v[:, 0]) > 0.4, np.sign(hip_v[:, 0]), face)
    if P['Nose'] is not None:                       # profile view: the nose is ahead of the neck (most reliable when standing/sitting)
        nz = lp_gaps(P['Nose'][:, 0] - P['Neck'][:, 0], fs, fc=2.0)
        face = np.where(np.abs(nz) > 0.03, np.sign(nz), face)
    face = pd.Series(face).replace(0, np.nan).ffill().bfill()
    face = np.sign(face.rolling(int(0.5 * fs) | 1, center=True, min_periods=1).median()).replace(0, np.nan).ffill().bfill().values
    tr = P['Neck'] - P['Hip']
    lean = np.degrees(np.arctan2(tr[:, 0] * face, tr[:, 1]))          # + = forward lean (sagittal)
    lean_v = np.gradient(lp_gaps(lean, fs, fc=6), 1 / fs)
    # 2D turning estimate: apparent shoulder width / trunk length (profile ~ small, facing camera ~ max)
    w = np.abs(P['LSh'][:, 0] - P['RSh'][:, 0]) / np.linalg.norm(tr, axis=1)
    w = lp_gaps(w, fs, fc=3)
    lean = np.where(w < 0.35, lean, np.nan)        # sagittal lean is only meaningful in profile (not mid-turn)
    lean_v = np.where(w < 0.35, lean_v, np.nan)
    S = pd.DataFrame(dict(t_video=t, neck_x=P['Neck'][:, 0], neck_y=P['Neck'][:, 1], neck_vy=neck_v[:, 1],
                          hip_x=P['Hip'][:, 0], hip_y=P['Hip'][:, 1], hip_vx=hip_v[:, 0], hip_vy=hip_v[:, 1], speed=spd,
                          face=face, lean=lean, lean_vel=lean_v, shoulder_w=w, edge_ok=edge & ~near))
    feet = {s: (P[s + 'Heel'], P[s + 'Toe']) for s in 'LR'}
    return S, feet, fs


def heading_2d(S, fs):
    """heading magnitude 0..180 deg (0 = facing/walking +X) from walking direction and apparent shoulder width"""
    vx = S.hip_vx.values; w = S.shoulder_w.values
    walking = np.abs(vx) > 0.35
    w_prof = np.nanmedian(w[walking]) if walking.sum() > 10 else np.nanpercentile(w, 10)
    w_max = np.nanpercentile(w, 99)
    s = np.clip((w - w_prof) / max(w_max - w_prof, 1e-6), 0, 1)
    base = np.where(S.face.values > 0, 0.0, 180.0)                       # facing +X -> 0, facing -X -> 180
    h = np.full(len(vx), np.nan)
    # inside a reversal of the facing direction the heading passes 90 deg at the shoulder-width peak
    f = S.face.values; ch = np.where(np.diff(f) != 0)[0]
    h[:] = base
    for c in ch:
        lo = c; hi = c
        while lo > 0 and not (s[lo] <= 0.1): lo -= 1
        while hi < len(s) - 1 and not (s[hi] <= 0.1): hi += 1
        lo = max(lo, c - int(1.5 * fs)); hi = min(hi, c + int(1.5 * fs))
        start, end = base[max(lo - 1, 0)], base[min(hi + 1, len(s) - 1)]
        if start == end or not np.isfinite(s[lo:hi + 1]).any():
            continue
        pk = lo + int(np.nanargmax(s[lo:hi + 1]))
        for i in range(lo, hi + 1):
            a = np.degrees(np.arcsin(s[i]))
            h[i] = (start + np.sign(end - start) * a) if i <= pk else (end - np.sign(end - start) * a)
    h = lp_gaps(h, fs, fc=3)
    rate = np.gradient(h, 1 / fs)
    rate[np.abs(rate) > 500] = np.nan          # flips of the facing direction without a visible turn = artefact
    return h, rate


def zeni_steps(S, feet, fs):
    t = S.t_video.values; hipx = S.hip_x.values; walk = (np.abs(S.hip_vx.values) > 0.3) & S.edge_ok.values
    ev = []
    for s in 'LR':
        heel = feet[s][0][:, 0]
        x = pd.Series((heel - hipx) * S.face.values).interpolate(limit=3).values
        for i in find_peaks(np.nan_to_num(x, nan=-9), prominence=0.05, distance=max(3, int(0.3 * fs)))[0]:
            if walk[max(0, i - 2):i + 3].all():
                ev.append((t[i], s, heel[i]))
    E = pd.DataFrame(ev, columns=['t_video', 'side', 'x_m']).sort_values('t_video').reset_index(drop=True)
    st = []
    for k in range(len(E) - 1):
        a, b = E.iloc[k], E.iloc[k + 1]
        if a.side != b.side and 0.3 < b.t_video - a.t_video < 1.0:
            st.append(dict(t0_video=a.t_video, t1_video=b.t_video, sides=f'{a.side}->{b.side}', step_time=b.t_video - a.t_video,
                           step_length=abs(b.x_m - a.x_m)))
    return E, pd.DataFrame(st)


def turn_from_rate(t, rate, lo_t=-np.inf, hi_t=np.inf):
    yr = np.abs(np.nan_to_num(rate)); yr[(t < lo_t) | (t > hi_t)] = 0
    if yr.max() < 30:
        return None
    p = int(np.argmax(yr)); thr = max(15.0, 0.15 * yr[p]); s = e = p
    while s > 0 and yr[s] > thr: s -= 1
    while e < len(yr) - 1 and yr[e] > thr: e += 1
    return s, p, e



_QVX = {}
def qualisys_walkway_velocity(qd, tq, cache=False):
    """median velocity of the trunk markers along the walkway axis (direction of the walk-out), from the repaired TSV"""
    if cache and 'v' in _QVX:
        return _QVX['v']
    rep = glob.glob(os.path.join(qd, '*_repaired.tsv')) if qd else []
    if not rep:
        sys.exit(f'No *_repaired.tsv in {qd}. Run qualisys_tug_reference.py first.')
    import qtm_label_repair as LR, qualisys_tug_reference as QR
    _, q, nn, Y = LR.load(rep[0])
    V = []
    for m in ('SpineThoracic2', 'SpineThoracic12', 'WaistBack', 'Chest', 'HeadFront', 'HeadL', 'HeadR'):
        if m in nn:
            P = QR.seg_filter(Y[:, nn.index(m)]) / 1000.0
            V.append(np.gradient(P[:, :2], 1 / 100.0, axis=0))
    V = np.nanmedian(np.stack(V), 0)
    # walkway axis = mean direction of motion while fast (walk-out sign = direction in the first half)
    fast = np.linalg.norm(V, axis=1) > 0.6
    u = np.nanmean(V[fast] * np.sign(V[fast] @ np.nanmean(V[fast][:max(1, fast.sum() // 3)], 0))[:, None], 0)
    u = u / np.linalg.norm(u)
    first = np.where(fast)[0][0] if fast.any() else 0
    if V[first] @ u < 0:
        u = -u
    v = V @ u
    _QVX['v'] = np.interp(tq, q.Time.values, v)
    return _QVX['v']


# ----------------------------------------------------------------------------- combined camera arm (--combine)
def combine_cameras(res, Q, tq, IM, QS, qev):
    """Stitch Cam1 and Cam2 on the Qualisys clock (100 Hz). Overlaps: Cam2 shifted onto Cam1 (median difference
    for angles/heights), then averaged. Heel strikes from both cameras merged (same side within 0.15 s = one)."""
    cams = [c for c in ('Cam1', 'Cam2') if c in res]
    G = {}
    for c in cams:
        R = res[c]; S = R['S']; t = R['t']
        G[c] = {k: np.interp(tq, t, S[k].values, left=np.nan, right=np.nan) for k in ('lean', 'hip_y', 'hip_vx', 'neck_y')}
        G[c]['heading'] = np.interp(tq, t, R['heading'], left=np.nan, right=np.nan)
        G[c]['yaw'] = np.interp(tq, t, R['yaw'], left=np.nan, right=np.nan)
    both = (np.isfinite(G['Cam1']['hip_vx']) & np.isfinite(G['Cam2']['hip_vx'])) if len(cams) == 2 else np.zeros(len(tq), bool)
    shifts = {}
    if len(cams) == 2:
        for k in ('lean', 'hip_y', 'neck_y'):
            d = G['Cam2'][k][both] - G['Cam1'][k][both]
            shifts[k] = float(np.nanmedian(d)) if np.isfinite(d).sum() >= 10 else 0.0
            G['Cam2'][k] = G['Cam2'][k] - shifts[k]
    C = pd.DataFrame({'time_s': tq, 'phase': Q.phase.values})
    for k in ('lean', 'hip_y', 'hip_vx', 'neck_y', 'heading', 'yaw'):
        C[k] = np.nanmean(np.stack([G[c][k] for c in cams]), 0)
    src = np.array([''] * len(tq), dtype=object)
    for c in cams:
        src = np.where(np.isfinite(G[c]['hip_vx']) & (src == ''), c, src)
    src = np.where(both, 'both', src); C['source'] = src
    # ---- overlap check Cam1 vs Cam2
    OV = []
    if both.sum() >= 10:
        idx = np.where(both)[0]
        for r in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
            if len(r) < 100:            # < 1 s of joint view: too short for a meaningful comparison
                OV.append(dict(window=f'{tq[r[0]]:.2f}-{tq[r[-1]]:.2f} s', signal='(joint view < 1 s: not compared)', comparison='Cam2 vs Cam1', n=len(r)))
                continue
            win = f'{tq[r[0]]:.2f}-{tq[r[-1]]:.2f} s'
            for k, nm, cen in [('lean', 'Trunk lean (°)', True), ('hip_vx', 'Forward velocity (m/s)', False), ('hip_y', 'Pelvis height (m)', True)]:
                a1, a2 = G['Cam1'][k][r], G['Cam2'][k][r]
                if cen:
                    a1 = a1 - np.nanmean(a1); a2 = a2 - np.nanmean(a2)
                st = stats(a1, a2); st.update(window=win, signal=nm, comparison='Cam2 vs Cam1'); OV.append(st)
    OV = pd.DataFrame(OV)
    # ---- merged heel strikes
    ev = []
    for c in cams:
        R = res[c]
        E = R.get('E')
        if E is None:
            E, _ = zeni_steps(R['S'], R['feet'], R['fs']); E['t_qualisys'] = E.t_video - R['offset']; R['E'] = E
        for _, e in E.iterrows():
            ev.append((e.t_qualisys, e.side, c))
    ev.sort()
    merged, pairs = [], []
    for tt, sd, c in ev:
        if merged and merged[-1][1] == sd and abs(tt - merged[-1][0]) < 0.15 and c not in merged[-1][2]:
            pairs.append((merged[-1][0], tt, sd))
            merged[-1] = ((merged[-1][0] + tt) / 2, sd, merged[-1][2] + '+' + c)
        else:
            merged.append((tt, sd, c))
    HS = pd.DataFrame(merged, columns=['time_s', 'side', 'camera'])
    HS['phase'] = [Q.phase.values[min(np.searchsorted(tq, x), len(tq) - 1)] for x in HS.time_s]
    HS['step_time_s'] = HS.time_s.diff().where((HS.side != HS.side.shift()) & (HS.time_s.diff() < 1.0))
    PR = pd.DataFrame(pairs, columns=['Cam1_or_first_s', 'second_camera_s', 'side'])
    if len(PR):
        PR['difference_ms'] = (PR.second_camera_s - PR.Cam1_or_first_s) * 1000
    # coverage of the upright part
    ev1 = res['Cam1'].get('events', {}) if 'Cam1' in res else {}
    t0 = ev1.get('standing', qev.get('Standing reached (T2 >95% upright)')); t1 = ev1.get('stand_to_sit', qev.get('Stand-to-sit start (T2 <95% upright)'))
    up = (tq >= t0) & (tq <= t1)
    cover = float(np.isfinite(C.hip_vx.values[up]).mean() * 100) if up.any() else np.nan
    # ---- combined metrics
    P = []
    inwin = HS[(HS.time_s >= t0 - 0.3) & (HS.time_s <= t1 + 0.3)]
    P.append(('Steps, standing to sitting down (combined cameras)', 'n', 'Steps detected, standing to stand-to-sit', len(inwin),
              f'heel strikes, Cam1 + Cam2 merged; camera coverage of this window {cover:.0f} %'))
    # step times: taken within each camera (left/right labels are only consistent within one camera), then pooled;
    # a step seen by both cameras (start within 0.15 s) counts once
    pool = []
    for c in cams:
        R = res[c]
        ST_ = R.get('ST')
        if ST_ is None or not len(ST_):
            _, ST_ = zeni_steps(R['S'], R['feet'], R['fs'])
        if len(ST_):
            for _, r_ in ST_.iterrows():
                t0_, t1_ = r_.t0_video - R['offset'], r_.t1_video - R['offset']
                p0 = Q.phase.values[min(np.searchsorted(tq, t0_), len(tq) - 1)]; p1 = Q.phase.values[min(np.searchsorted(tq, t1_), len(tq) - 1)]
                if p0 in ('walk out', 'walk back') and p1 in ('walk out', 'walk back'):
                    pool.append((t0_, r_.step_time, c))
    pool.sort(); kept = []
    for t0_, st_, c in pool:
        if kept and abs(t0_ - kept[-1][0]) < 0.15:
            kept[-1] = (kept[-1][0], (kept[-1][1] + st_) / 2, kept[-1][2] + '+' + c)
        else:
            kept.append((t0_, st_, c))
    stw = pd.Series([k[1] for k in kept], dtype=float)
    if len(stw):
        P.append(('Step time, straight walking (combined cameras)', 's', 'Step time, straight walking', stw.mean(),
                  f'{len(stw)} steps ({", ".join(sorted(set(k[2] for k in kept)))}), SD {stw.std():.3f} s'))
        P.append(('Cadence, straight walking (combined cameras)', 'steps/min', 'Cadence, straight walking', 60 / stw.mean(), ''))
    for nm, sgn in [('walk out', 1), ('walk back', -1)]:
        m = (C.phase.values == nm) & (np.sign(C.hip_vx.values) == sgn) & (np.abs(C.hip_vx.values) > 0.3)
        if m.sum() > 10:
            P.append((f'Mean walking speed, {nm} (combined cameras)', 'm/s', f'Mean horizontal speed, {nm}', float(np.nanmean(np.abs(C.hip_vx.values[m]))),
                      f'{m.sum() / 100:.1f} s of the phase seen'))
            lv = C.lean.values[m]; qa = Q.thorax_ap_deg.values[C.phase.values == nm]
            P.append((f'AP trunk range (T12–T2), {nm} (combined cameras)', '°', f'=range {np.nanmax(qa) - np.nanmin(qa):.6f}' if np.isfinite(qa).any() else None,
                      float(np.nanmax(lv) - np.nanmin(lv)), 'neck–mid-hip; Qualisys = whole phase'))
    CP = pd.DataFrame(P, columns=['metric', 'unit', 'qualisys_key', 'Camera_combined', 'note'])
    # ---- combined agreement vs Qualisys and IMU
    q_vfwd = qualisys_walkway_velocity(None, tq, cache=True)
    upr = up
    A = []
    def add(sig, ref, qv, cv, mask, centre):
        mm = mask & np.isfinite(qv) & np.isfinite(cv)
        q = np.where(mm, qv, np.nan); c = np.where(mm, cv, np.nan)
        if centre:
            q = q - np.nanmean(q); c = c - np.nanmean(c)
        st = stats(q, c); st.update(signal=sig, reference=ref); A.append(st)
        return q, c
    ser = {}
    ser['vf'] = add('Velocity along the walkway (combined)', 'Qualisys', q_vfwd, C.hip_vx.values, np.ones(len(tq), bool), False)
    ser['ap'] = add('AP trunk angle, upright (combined)', 'Qualisys T12–T2', Q.thorax_ap_deg.values, C.lean.values, upr, True)
    both_ = upr & np.isfinite(C.hip_y.values) & np.isfinite(Q.sacrum_height_m.values)
    ser['pv'] = add('Pelvis vertical bounce, upright (combined, 0.8 Hz high-pass)', 'Qualisys sacrum', highpass_stretches(Q.sacrum_height_m.values, both_),
                    highpass_stretches(C.hip_y.values, both_), both_, False)
    ser['yaw'] = add('Turning speed |2D| (combined)', 'Qualisys', np.abs(Q.yaw_rate_degs.values), np.abs(C.yaw.values), np.ones(len(tq), bool), False)
    if IM is not None:
        add('AP trunk angle, upright (combined)', 'IMU 0802', IM.IMU_ap_0802.values, C.lean.values, upr, True)
        add('Turning speed |2D| (combined)', 'IMU 0802', np.abs(IM.IMU_yaw_rate_0802.values), np.abs(C.yaw.values), np.ones(len(tq), bool), False)
    A = pd.DataFrame(A)
    if len(A):
        A['grade'] = A.ICC_A1.apply(grade) if 'ICC_A1' in A else ''
    # step times vs Qualisys acceleration peaks
    SM = pd.DataFrame()
    if QS is not None and len(HS):
        rows = []
        for _, s_ in QS.iterrows():
            k = int(np.argmin(np.abs(HS.time_s.values - s_.time_s)))
            if abs(HS.time_s.values[k] - s_.time_s) < 0.3:
                rows.append((s_.phase, s_.time_s, HS.time_s.values[k], HS.camera.values[k], HS.time_s.values[k] - s_.time_s))
        SM = pd.DataFrame(rows, columns=['phase', 'Qualisys_peak_s', 'Camera_heel_strike_s', 'camera', 'Camera_minus_Qualisys_s'])
    return dict(C=C, OV=OV, HS=HS, PR=PR, CP=CP, A=A, SM=SM, shifts=shifts, cover=cover, ser=ser, G=G, up=(t0, t1))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--qualisys-dir', default=QUALISYS_DIR); ap.add_argument('--imu-dir', default=IMU_DIR)
    ap.add_argument('--out', default=OUT); ap.add_argument('--height', type=float, default=SUBJECT_HEIGHT_M)
    ap.add_argument('--cams', nargs='+', default=list(CAMS)); ap.add_argument('--skip-sports2d', action='store_true')
    ap.add_argument('--run-cams', nargs='+', default=None, help='run Sports2D only for these cameras (others: existing output reused)')
    ap.add_argument('--mode', default='balanced', help='Sports2D mode: lightweight / balanced / performance')
    ap.add_argument('--no-refine-sync', action='store_true', help='use the CONFIG offsets as they are')
    ap.add_argument('--video-width', type=int, default=720, help='width of the (rotated) video in pixels; portrait phone video = 720')
    ap.add_argument('--combine', action='store_true',
                    help='also stitch Cam1 + Cam2 into one camera timeline: whole-TUG steps, Cam1-vs-Cam2 overlap check, combined agreement')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    qd = a.qualisys_dir
    need = ['qualisys_TUG_timeseries.csv', 'qualisys_TUG_parameters.csv', 'qualisys_TUG_phases.csv']
    for n in need:
        if not os.path.isfile(os.path.join(qd, n)):
            sys.exit(f'{n} not found in {qd}. Run qualisys_tug_reference.py first.')
    Q = pd.read_csv(os.path.join(qd, 'qualisys_TUG_timeseries.csv')); tq = Q.time_s.values
    qpar = dict(zip(*[pd.read_csv(os.path.join(qd, 'qualisys_TUG_parameters.csv'))[c] for c in ('parameter', 'value')]))
    qpar = {k: pd.to_numeric(v, errors='coerce') for k, v in qpar.items()}
    qev = dict(zip(*[pd.read_csv(os.path.join(qd, 'qualisys_TUG_phases.csv'))[c] for c in ('event', 'time_s')]))
    QS = pd.read_excel(os.path.join(qd, 'Qualisys_reference_TUG.xlsx'), sheet_name='Steps') if os.path.isfile(os.path.join(qd, 'Qualisys_reference_TUG.xlsx')) else None
    IM = pd.read_csv(os.path.join(a.imu_dir, 'tug_imu_qualisys_series.csv')) if os.path.isfile(os.path.join(a.imu_dir, 'tug_imu_qualisys_series.csv')) else None
    IMP = pd.read_excel(os.path.join(a.imu_dir, 'TUG_IMU_vs_Qualisys.xlsx'), sheet_name='Parameters') if os.path.isfile(os.path.join(a.imu_dir, 'TUG_IMU_vs_Qualisys.xlsx')) else None
    # Qualisys sit-to-stand inclination estimate (from the IMU series file, else not available)
    q_sts = IM.Q_sts_incl_change.values if IM is not None and 'Q_sts_incl_change' in IM else np.full(len(tq), np.nan)
    q_sts_vel = np.gradient(q_sts, 0.01)
    q_vfwd = qualisys_walkway_velocity(qd, tq)      # velocity along the walkway (+ = walk-out direction)

    res, rows_stats, series = {}, [], {}
    for cam in a.cams:
        cfg = CAMS[cam]; s2d = os.path.join(a.out, f'{cam}_sports2d_output')
        segs = cfg.get('segments') or [cfg['time_range']]
        seg_dirs = [os.path.join(s2d, f'seg{k + 1}') for k in range(len(segs))] if len(segs) > 1 else [s2d]
        run_now = (not a.skip_sports2d) and (a.run_cams is None or cam in a.run_cams)
        if run_now:
            for tr, sd in zip(segs, seg_dirs):
                run_sports2d(cfg['video'], tr, a.height, sd, a.mode)
        print(f'{cam}:')
        D, names, tv, scale = load_camera(seg_dirs, a.video_width, SCALE_M_PER_PX.get(cam))
        if tv[0] < 0.5 and segs[0][0] > 1:          # some Sports2D versions restart time at 0 for time_range
            sys.exit(f'{cam}: the .trc times start at {tv[0]:.2f} s, not at the video time; please report this.')
        S, feet, fs = camera_signals(D, names, tv)
        # --- sync
        off = cfg['offset']; r_sync = np.nan
        if not a.no_refine_sync:
            if cam == 'Cam1':
                yn = S.neck_y.values
                off, r_sync = xcorr_lag(tv, yn, tq, Q.T2_height_m.values, cfg['offset'])
            else:
                off, r_sync = xcorr_lag(tv, S.hip_vx.values, tq, q_vfwd, cfg['offset'])
        tqc = tv - off                                 # camera time on the Qualisys clock
        print(f'  offset video - Qualisys = {off:.3f} s (start {cfg["offset"]:.2f}; r {r_sync:.3f})')
        R = dict(S=S, t=tqc, fs=fs, offset=off, r_sync=r_sync, feet=feet, scale=scale)
        # --- phases (Cam1: sitting; both: turns)
        if cam == 'Cam1':
            ny = S.neck_y.values
            seated = np.nanmedian(np.r_[ny[:int(fs)], ny[-int(fs):]]); upright = np.nanpercentile(ny, 95)
            hn = (ny - seated) / (upright - seated); R['hn'] = hn
            still = lp_gaps(S.speed.values, fs, fc=2) < 0.08
            i_up = np.where(hn > 0.95)[0]
            if len(i_up):
                i_stand, i_last = i_up[0], i_up[-1]
                pre = np.where(still[:i_stand])[0]; i_on = pre[-1] if len(pre) else 0
                i_end = None
                for i in range(i_last, len(tv) - int(0.2 * fs)):
                    if np.isfinite(hn[i]) and hn[i] < 0.1 and still[i:i + int(0.2 * fs)].all():
                        i_end = i; break
                if i_end is None:          # never still: fall back to the first seated-height frame
                    low_ = np.where((np.arange(len(tv)) > i_last) & (hn < 0.1))[0]
                    i_end = int(low_[0]) if len(low_) else len(tv) - 1
                    print('  warning: no still seated period found after sitting down; TUG end = first seated-height frame')
                seated_pre = np.where((np.arange(len(tv)) < i_on) & (hn < 0.1))[0]      # seated frames before the onset
                base = np.nanmedian(S.lean.values[seated_pre[:int(fs)]]) if len(seated_pre) >= 5 else np.nanmedian(S.lean.values[max(0, i_on - int(fs)):i_on + 1])
                R.update(i_on=i_on, i_stand=i_stand, i_sit0=i_last, i_end=i_end, lean_rel=S.lean.values - base)
        h, hr = heading_2d(S, fs); R['heading'] = h; R['yaw'] = hr
        res[cam] = R

    # ----------------------------------------------------------------------------- metrics
    PV = []
    def add(metric, unit, qv, cv, cam, note=''):
        PV.append(dict(metric=metric, unit=unit, Qualisys=qv, Camera=cv, camera=cam, note=note))
    imu_val = {}
    if IMP is not None:
        imu_val = dict(zip(IMP.metric, IMP.IMU))
    if 'Cam1' in res and 'i_on' in res['Cam1']:
        R = res['Cam1']; t = R['t']; S = R['S']; fs = R['fs']
        on, st, s0, en = (t[R[k]] for k in ('i_on', 'i_stand', 'i_sit0', 'i_end'))
        sts = slice(R['i_on'], R['i_stand'] + 1); s2s = slice(R['i_sit0'], R['i_end'] + 1)
        add('Total completion time', 's', qpar.get('TUG time (onset to seated)'), en - on, 'Cam1')
        add('Sit-to-stand duration', 's', qpar.get('Sit-to-stand duration'), st - on, 'Cam1', 'neck height 95 % of upright')
        add('Stand-to-sit duration', 's', qpar.get('Stand-to-sit duration'), en - s0, 'Cam1')
        lr = R['lean_rel']
        add('Peak trunk inclination, sit-to-stand (change from seated)', '°', np.nanmax(q_sts), np.nanmax(lr[sts]), 'Cam1', 'neck–mid-hip line')
        add('Peak trunk angular velocity, sit-to-stand (flexion)', '°/s', np.nanmax(q_sts_vel[tq < qev.get('Standing reached (T2 >95% upright)', 5.2)]),
            np.nanmax(S.lean_vel.values[sts]), 'Cam1')
        add('Peak T2 vertical velocity, sit-to-stand (up)', 'm/s', qpar.get('Peak upward velocity in sit-to-stand (T2)'), np.nanmax(S.neck_vy.values[sts]), 'Cam1', 'camera neck keypoint')
        add('Peak T2 vertical velocity, stand-to-sit (down)', 'm/s', qpar.get('Peak downward velocity in stand-to-sit (T2)'), -np.nanmin(S.neck_vy.values[s2s]), 'Cam1')
        yaw_up = np.where(R['hn'] > 0.5, R['yaw'], np.nan)          # turning only while standing
        trn = turn_from_rate(t, yaw_up, lo_t=qev.get('Turn 1 end', 9.6), hi_t=en)
        if trn:
            add('Turn-to-sit duration', 's', qpar.get('Turn 2 + stand-to-sit duration'), en - t[trn[0]], 'Cam1', '2D turn estimate for the start')
            add('Turn 2 peak turning speed', '°/s', qpar.get('Turn 2 peak yaw rate'), np.nanmax(np.abs(R['yaw'][trn[0]:trn[2] + 1])), 'Cam1', '2D estimate')
            R['turn'] = trn
        R['events'] = dict(onset=on, standing=st, stand_to_sit=s0, end=en)
    if 'Cam2' in res:
        R = res['Cam2']; t = R['t']; S = R['S']; fs = R['fs']
        trn = turn_from_rate(t, R['yaw'])
        if trn:
            R['turn'] = trn
            add('Turn duration (turn 1, 3 m)', 's', qpar.get('Turn 1 duration'), t[trn[2]] - t[trn[0]], 'Cam2', '2D estimate (shoulder width + direction)')
            add('Turn 1 peak turning speed', '°/s', qpar.get('Turn 1 peak yaw rate'), np.nanmax(np.abs(R['yaw'][trn[0]:trn[2] + 1])), 'Cam2', '2D estimate')
        E, ST = zeni_steps(S, R['feet'], fs)
        E['t_qualisys'] = E.t_video - R['offset']
        if len(ST):
            ST['t0'] = ST.t0_video - R['offset']; ST['t1'] = ST.t1_video - R['offset']
            ph = lambda x: Q.phase.values[min(np.searchsorted(tq, x), len(tq) - 1)]
            ST['phase0'] = [ph(x) for x in ST.t0]; ST['phase1'] = [ph(x) for x in ST.t1]
            ST['straight'] = ST.phase0.isin(['walk out', 'walk back']) & ST.phase1.isin(['walk out', 'walk back'])
            sw = ST[ST.straight]
            if len(sw):
                add('Step time, straight walking', 's', qpar.get('Step time, straight walking'), sw.step_time.mean(), 'Cam2',
                    f'{len(sw)} straight-walking steps (of {len(ST)} in view)')
                add('Cadence, straight walking', 'steps/min', qpar.get('Cadence, straight walking'), 60 / sw.step_time.mean(), 'Cam2')
        R['E'], R['ST'] = E, ST
        vx = S.hip_vx.values
        for nm, sgn, key in [('walk out', 1, 'Mean walking speed, walk out'), ('walk back', -1, 'Mean walking speed, walk back')]:
            qm = (Q.phase == nm).values
            tw = (t >= tq[qm].min()) & (t <= tq[qm].max()) if qm.any() else np.zeros(len(t), bool)
            m = tw & (np.sign(vx) == sgn) & (np.abs(vx) > 0.3)
            if m.sum() > 5:
                add(key, 'm/s', qpar.get(f'Mean horizontal speed, {nm}'), np.nanmean(np.abs(vx[m])), 'Cam2', 'metres from body height; Cam2 sees part of the phase')
                qv = Q.thorax_ap_deg.values[qm]
                add(f'AP trunk range (T12–T2), {nm}', '°', np.nanmax(qv) - np.nanmin(qv) if np.isfinite(qv).any() else np.nan,
                    np.nanmax(S.lean.values[m]) - np.nanmin(S.lean.values[m]), 'Cam2', 'camera: neck–mid-hip; part of the phase')
    PV = pd.DataFrame(PV)
    if len(PV):
        PV['Camera_minus_Qualisys'] = PV.Camera - PV.Qualisys
        PV['pct_diff'] = 100 * PV.Camera_minus_Qualisys / PV.Qualisys
        PV['IMU'] = PV.metric.map(lambda m: imu_val.get(m, np.nan))

    CB = None
    if a.combine:
        if not all(c in res for c in ('Cam1', 'Cam2')):
            print('  --combine needs both cameras; skipped')
        else:
            CB = combine_cameras(res, Q, tq, IM, QS, qev)
            print(f"Combined cameras: coverage of standing->sitting {CB['cover']:.0f} %; Cam2->Cam1 shifts " +
                  ', '.join(f'{k} {v:+.3f}' for k, v in CB['shifts'].items()))
            if len(CB['CP']):
                CP = CB['CP'].copy()
                CP['Qualisys'] = [float(k.split()[-1]) if isinstance(k, str) and k.startswith('=range') else (qpar.get(k, np.nan) if k else np.nan)
                                  for k in CP.qualisys_key]
                CP['Camera_minus_Qualisys'] = CP.Camera_combined - CP.Qualisys
                CP['pct_diff'] = 100 * CP.Camera_minus_Qualisys / CP.Qualisys
                CB['CP'] = CP

    # events
    EVr = []
    if 'Cam1' in res and 'events' in res['Cam1']:
        e = res['Cam1']['events']
        for k, qk in [('onset', 'Movement onset (TUG start)'), ('standing', 'Standing reached (T2 >95% upright)'),
                      ('stand_to_sit', 'Stand-to-sit start (T2 <95% upright)'), ('end', 'Seated & still (TUG end)')]:
            EVr.append(('Cam1', qk, qev.get(qk), e[k]))
        if 'turn' in res['Cam1']:
            EVr.append(('Cam1', 'Turn 2 (turn to sit) start', qev.get('Turn 2 (turn to sit) start'), res['Cam1']['t'][res['Cam1']['turn'][0]]))
    if 'Cam2' in res and 'turn' in res['Cam2']:
        R = res['Cam2']
        for k, qk in zip(R['turn'], ['Turn 1 start', 'Turn 1 peak yaw rate', 'Turn 1 end']):
            EVr.append(('Cam2', qk, qev.get(qk), R['t'][k]))
    EV = pd.DataFrame(EVr, columns=['camera', 'event', 'Qualisys_s', 'Camera_s'])
    EV['Camera_minus_Qualisys_s'] = EV.Camera_s - EV.Qualisys_s

    # steps matched to Qualisys trunk-acceleration step peaks (expect a lag: heel strike precedes the loading peak)
    SM = pd.DataFrame()
    if 'Cam2' in res and QS is not None and len(res['Cam2']['E']):
        ce = res['Cam2']['E'].t_qualisys.values
        rows = []
        for _, s in QS.iterrows():
            k = np.argmin(np.abs(ce - s.time_s))
            if abs(ce[k] - s.time_s) < 0.3:
                rows.append((s.phase, s.time_s, ce[k], ce[k] - s.time_s))
        SM = pd.DataFrame(rows, columns=['phase', 'Qualisys_peak_s', 'Camera_heel_strike_s', 'Camera_minus_Qualisys_s'])

    # ----------------------------------------------------------------------------- frame-wise agreement
    def fw(name, unit, cam, qv, cv_t, cv, mask, centre, window):
        c = np.interp(tq, cv_t, cv, left=np.nan, right=np.nan)
        mm = mask & np.isfinite(qv) & np.isfinite(c)
        q = np.where(mm, qv, np.nan); c = np.where(mm, c, np.nan)
        if centre:
            q = q - np.nanmean(q); c = c - np.nanmean(c)
        st = stats(q, c); st.update(signal=name, unit=unit, camera=cam, window=window); rows_stats.append(st)
        series[name] = (q, c)
    if 'Cam1' in res and 'i_on' in res['Cam1']:
        R = res['Cam1']; t = R['t']; e = R['events']
        stsm = (tq >= e['onset'] - 0.3) & (tq <= qev.get('Standing reached (T2 >95% upright)', e['standing']))
        fw('Trunk inclination change, sit-to-stand†', '°', 'Cam1', q_sts, t, R['lean_rel'], stsm, False, 'sit-to-stand')
        fw('Trunk angular velocity, sit-to-stand†', '°/s', 'Cam1', q_sts_vel, t, R['S'].lean_vel.values, stsm, False, 'sit-to-stand')
        whole = (tq >= e['onset'] - 0.5) & (tq <= e['end'] + 0.5)
        fw('T2 height (normalised; camera neck)', '–', 'Cam1', Q.T2_height_norm.values, t, R['hn'], whole, False, 'whole TUG (in view)')
        fw('T2 vertical velocity (camera neck)', 'm/s', 'Cam1', Q.T2_vertical_velocity_ms.values, t, R['S'].neck_vy.values, whole, False, 'whole TUG (in view)')
    if 'Cam2' in res:
        R = res['Cam2']; t = R['t']; S = R['S']
        inview = (tq >= t[0]) & (tq <= t[-1])
        walk = inview & np.isin(Q.phase.values, ['walk out', 'walk back'])
        fw('Turning speed (2D estimate)', '°/s', 'Cam2', np.abs(Q.yaw_rate_degs.values), t, np.abs(R['yaw']), inview, False, 'in view')
        fw('AP trunk angle (camera neck–mid-hip vs T12–T2)', '°', 'Cam2', Q.thorax_ap_deg.values, t, S.lean.values, walk, True, 'straight walking in view')
        hy = np.interp(tq, t, S.hip_y.values, left=np.nan, right=np.nan); both_ = walk & np.isfinite(hy) & np.isfinite(Q.sacrum_height_m.values)
        fw('Pelvis vertical bounce (camera mid-hip vs sacrum, 0.8 Hz high-pass)', 'm', 'Cam2', highpass_stretches(Q.sacrum_height_m.values, both_),
           tq, highpass_stretches(hy, both_), both_, False, 'straight walking in view')
        fw('Velocity along the walkway (camera mid-hip)', 'm/s', 'Cam2', q_vfwd, t, S.hip_vx.values, inview, False, 'in view')
    SA = pd.DataFrame(rows_stats)
    if len(SA):
        SA['grade'] = SA.ICC_A1.apply(grade) if 'ICC_A1' in SA else ''
        SA = SA[[c for c in ['signal', 'unit', 'camera', 'window', 'n', 'ICC_A1', 'r', 'RMSE', 'MAE', 'bias', 'LoA_low', 'LoA_high',
                             'range_Q', 'range_cam', 'range_diff', 'grade'] if c in SA]]

    # ----------------------------------------------------------------------------- outputs
    xl = os.path.join(a.out, 'TUG_Sports2D_vs_Qualisys.xlsx')
    with pd.ExcelWriter(xl) as w:
        PV.round(4).to_excel(w, sheet_name='Parameters', index=False); EV.round(3).to_excel(w, sheet_name='Events', index=False)
        SA.round(4).to_excel(w, sheet_name='Framewise_agreement', index=False)
        if len(SM): SM.round(3).to_excel(w, sheet_name='Steps_vs_Qualisys', index=False)
        if 'Cam2' in res and len(res['Cam2']['ST']): res['Cam2']['ST'].round(3).to_excel(w, sheet_name='Cam2_steps', index=False)
        if CB is not None:
            CB['CP'].round(4).to_excel(w, sheet_name='Combined_parameters', index=False)
            CB['A'].round(4).to_excel(w, sheet_name='Combined_agreement', index=False)
            CB['OV'].round(4).to_excel(w, sheet_name='Overlap_Cam1_vs_Cam2', index=False)
            CB['HS'].round(3).to_excel(w, sheet_name='Combined_heel_strikes', index=False)
            if len(CB['PR']): CB['PR'].round(3).to_excel(w, sheet_name='Overlap_heel_strikes', index=False)
            if len(CB['SM']): CB['SM'].round(3).to_excel(w, sheet_name='Combined_steps_vs_Qualisys', index=False)
            CB['C'].round(5).to_excel(w, sheet_name='Combined_series_100Hz', index=False)
        pd.DataFrame([(c, CAMS[c]['offset'], res[c]['offset'], res[c]['r_sync'], res[c]['fs'], res[c]['scale'] * 1000) for c in res],
                     columns=['camera', 'offset_start_s', 'offset_used_s', 'sync_r', 'fps', 'scale_mm_per_px']).to_excel(w, sheet_name='Sync', index=False)
        for c, R in res.items():
            D = R['S'].copy(); D.insert(1, 't_qualisys', R['t']); D['heading_2d'] = R['heading']; D['turn_rate_2d'] = R['yaw']
            if 'lean_rel' in R: D['lean_change'] = R['lean_rel']; D['height_norm'] = R['hn']
            D.round(5).to_excel(w, sheet_name=f'{c}_series', index=False)
    print(f'Wrote {xl}')

    # fill the analysis workbook (camera column)
    tpl = next((p for p in [os.path.join(a.imu_dir, 'TUG_agreement_analysis_IMU.xlsx'), os.path.join(qd, 'TUG_agreement_analysis.xlsx')]
                if os.path.isfile(p)), None)
    if tpl and len(PV):
        from openpyxl import load_workbook
        wb = load_workbook(tpl); ws = wb['Metrics']
        alias = {'Peak trunk inclination, sit-to-stand': 'Peak trunk inclination, sit-to-stand (change from seated)',
                 'Peak trunk angular velocity, sit-to-stand': 'Peak trunk angular velocity, sit-to-stand (flexion)'}
        pv = dict(zip(PV.metric, zip(PV.Camera, PV.camera)))
        for r_ in range(2, ws.max_row + 1):
            m = ws.cell(r_, 2).value
            key = alias.get(m, m)
            if key in pv and np.isfinite(pv[key][0]):
                ws.cell(r_, 5).value = round(float(pv[key][0]), 4)
                note = ws.cell(r_, 15).value or ''
                if pv[key][1] not in str(note):
                    ws.cell(r_, 15).value = (note + ' | ' if note else '') + f'camera: {pv[key][1]}'
        if CB is not None and len(CB['CP']):
            cmb = {r.qualisys_key: r.Camera_combined for r in CB['CP'].itertuples() if r.qualisys_key}
            keymap = {'Steps, standing to sitting down': 'Steps detected, standing to stand-to-sit', 'Step time, straight walking': 'Step time, straight walking',
                      'Cadence, straight walking': 'Cadence, straight walking', 'Mean walking speed, walk out': 'Mean horizontal speed, walk out',
                      'Mean walking speed, walk back': 'Mean horizontal speed, walk back'}
            for r_ in range(2, ws.max_row + 1):
                k = keymap.get(ws.cell(r_, 2).value)
                if k in cmb and np.isfinite(cmb[k]):
                    ws.cell(r_, 5).value = round(float(cmb[k]), 4)
                    note = ws.cell(r_, 15).value or ''
                    if 'combined' not in note:
                        ws.cell(r_, 15).value = (note + ' | ' if note else '') + 'camera: Cam1+Cam2 combined'
        sa = wb['Series_agreement']; sad = SA.set_index('signal') if len(SA) else None
        smap = {'yaw_rate_degs': 'Turning speed (2D estimate)', 'thorax_ap_deg': 'AP trunk angle (camera neck–mid-hip vs T12–T2)',
                'T2_height_m': 'T2 height (normalised; camera neck)', 'sacrum_vertical_velocity_ms': None}
        if sad is not None:
            for r_ in range(2, sa.max_row + 1):
                lab = sa.cell(r_, 1).value
                if not lab or sa.cell(r_, 3).value != 'Camera':
                    continue
                for col, sig in smap.items():
                    if sig and f'[{col}]' in lab and sig in sad.index:
                        s = sad.loc[sig]; sa.cell(r_, 2).value = f"{s.camera}: {s.window}"
                        for j, k in zip(range(4, 12), ['n', 'ICC_A1', 'r', 'RMSE', 'MAE', 'bias', 'range_Q', 'range_cam']):
                            v = s.get(k, np.nan); sa.cell(r_, j).value = None if not np.isfinite(v) else round(float(v), 4)
        filled = os.path.join(a.out, 'TUG_agreement_analysis_IMU_camera.xlsx'); wb.save(filled)
        print(f'Wrote {filled}')

    # ----------------------------------------------------------------------------- PDF
    lab = Q.phase.fillna('').values
    def shade(ax):
        i = 0
        while i < len(tq):
            j = i
            while j < len(tq) and lab[j] == lab[i]: j += 1
            if lab[i] in PHASE_COL: ax.axvspan(tq[i], tq[min(j, len(tq) - 1)], color=PHASE_COL[lab[i]], lw=0, zorder=0)
            i = j
    sad = SA.set_index('signal') if len(SA) else pd.DataFrame()
    def note(ax, sig):
        if sig in sad.index and 'ICC_A1' in sad and np.isfinite(sad.loc[sig].get('ICC_A1', np.nan)):
            s = sad.loc[sig]
            ax.text(0.01, 0.03, f"Camera: ICC {s.ICC_A1:.2f} ({s.grade}) · RMSE {s.RMSE:.3g} · bias {s.bias:+.3g} · range diff {s.range_diff:+.3g} (n={int(s.n)})",
                    transform=ax.transAxes, fontsize=7.5, bbox=dict(fc='white', ec='none', alpha=0.8))
    def hdr(fig, title, sub=''):
        fig.text(0.02, 0.965, title, fontsize=13, fontweight='bold'); fig.text(0.02, 0.94, sub, fontsize=8.5, color='0.3')
    pdfp = os.path.join(a.out, 'TUG_Sports2D_vs_Qualisys_IMU_report.pdf')
    with PdfPages(pdfp) as pdf:
        fig = plt.figure(figsize=(11.69, 8.27))
        hdr(fig, 'TUG trial (12 Nov 2026) — Qualisys vs smartphone camera (Sports2D) vs IMU',
            'Cam1: chair side view (sit-to-stand, return, stand-to-sit). Cam2: 3 m end (walk out, turn, walk back). Differences = system − Qualisys.')
        ax = fig.add_axes([0.02, 0.32, 0.96, 0.58]); ax.axis('off')
        if len(PV):
            f = lambda v, p='{:.3g}': p.format(v) if np.isfinite(v) else '–'
            cells = [[r.metric, r.unit, f(r.Qualisys), f(r.Camera), r.camera, f(r.Camera_minus_Qualisys, '{:+.3g}'), f(r.pct_diff, '{:+.1f} %'),
                      f(r.IMU), f(r.IMU - r.Qualisys, '{:+.3g}') if np.isfinite(r.IMU) and np.isfinite(r.Qualisys) else '–'] for r in PV.itertuples()]
            tb = ax.table(cellText=cells, colLabels=['Metric', 'Unit', 'Qualisys', 'Camera', 'Cam', 'Cam − Q', 'Cam % diff', 'IMU', 'IMU − Q'],
                          loc='upper left', cellLoc='left', colWidths=[0.38, 0.06, 0.08, 0.08, 0.05, 0.08, 0.09, 0.08, 0.08])
            tb.auto_set_font_size(False); tb.set_fontsize(7.5); tb.scale(1, 1.3)
            for (r_, c_), cell in tb.get_celld().items():
                if r_ == 0: cell.set_facecolor('#1f4e79'); cell.get_text().set_color('white'); cell.get_text().set_fontweight('bold')
        ax = fig.add_axes([0.02, 0.04, 0.55, 0.25]); ax.axis('off')
        if len(EV):
            cells = [[r.camera, r.event, f'{r.Qualisys_s:.2f}', f'{r.Camera_s:.2f}', f'{r.Camera_minus_Qualisys_s * 1000:+.0f}'] for r in EV.itertuples()]
            tb = ax.table(cellText=cells, colLabels=['Cam', 'Event', 'Qualisys s', 'Camera s', 'Δ ms'], loc='upper left', cellLoc='left',
                          colWidths=[0.08, 0.5, 0.14, 0.14, 0.12])
            tb.auto_set_font_size(False); tb.set_fontsize(7.5); tb.scale(1, 1.25)
        sync = '; '.join(f"{c}: video − Qualisys = {res[c]['offset']:.3f} s (r {res[c]['r_sync']:.2f})" for c in res)
        fig.text(0.6, 0.2, 'Synchronisation\n' + sync + '\n\n† Qualisys sit-to-stand angle is an estimate\n(left pelvis marker → T2; T12/sacrum hidden while seated).\n'
                 'Turn values from the camera are 2D estimates\n(shoulder width + walking direction).', fontsize=8, va='top')
        pdf.savefig(fig); plt.close(fig)

        if 'Cam1' in res and 'i_on' in res['Cam1']:
            R = res['Cam1']; t = R['t']
            fig, axs = plt.subplots(2, 2, figsize=(11.69, 8.27)); hdr(fig, '1. Cam1 — sit-to-stand and stand-to-sit', 'Three systems on the Qualisys clock.')
            panels = [(axs[0, 0], 'Trunk inclination change from seated†', '°', q_sts, R['lean_rel'], IM['IMU_incl_change_0802'] if IM is not None else None, 'Trunk inclination change, sit-to-stand†'),
                      (axs[0, 1], 'Trunk flexion angular velocity†', '°/s', q_sts_vel, R['S'].lean_vel.values, IM['IMU_flexion_velocity_0802'] if IM is not None else None, 'Trunk angular velocity, sit-to-stand†'),
                      (axs[1, 0], 'Height (0 seated, 1 upright): Qualisys T2, camera neck, IMU T12', '–', Q.T2_height_norm.values, R['hn'], IM['IMU_T12_height_norm_4B38'] if IM is not None and 'IMU_T12_height_norm_4B38' in IM else None, 'T2 height (normalised; camera neck)'),
                      (axs[1, 1], 'Vertical velocity: Qualisys T2, camera neck', 'm/s', Q.T2_vertical_velocity_ms.values, R['S'].neck_vy.values, None, 'T2 vertical velocity (camera neck)')]
            for ax, ttl, u, qv, cv, iv, sig in panels:
                ax.plot(tq, qv, color=QC, lw=2.2, label='Qualisys'); ax.plot(t, cv, color=CC, lw=1.6, label='Camera (Cam1)')
                if iv is not None: ax.plot(tq, iv, color=IC, lw=1.3, label='IMU')
                ax.set_title(ttl, loc='left', fontsize=9.5, fontweight='bold'); ax.set_ylabel(u); shade(ax); ax.grid(alpha=0.3)
                ax.set_xlim(max(t[0], tq[0]), min(t[-1], tq[-1])); note(ax, sig)
            axs[0, 0].legend(fontsize=8, frameon=False)
            fig.tight_layout(rect=(0, 0, 1, 0.92)); pdf.savefig(fig); plt.close(fig)

        if 'Cam2' in res:
            R = res['Cam2']; t = R['t']; S = R['S']
            fig, axs = plt.subplots(3, 1, figsize=(11.69, 8.27), sharex=True); hdr(fig, '2. Cam2 — walk out, turn 1, walk back', '')
            axs[0].plot(tq, np.abs(Q.yaw_rate_degs), color=QC, lw=2.2, label='Qualisys'); axs[0].plot(t, np.abs(R['yaw']), color=CC, lw=1.6, label='Camera (2D estimate)')
            if IM is not None: axs[0].plot(tq, np.abs(IM.IMU_yaw_rate_0802), color=IC, lw=1.3, label='IMU 0802')
            axs[0].set_title('Turning speed (magnitude)', loc='left', fontsize=9.5, fontweight='bold'); axs[0].set_ylabel('°/s'); note(axs[0], 'Turning speed (2D estimate)')
            q, c = series.get('AP trunk angle (camera neck–mid-hip vs T12–T2)', (None, None))
            if q is not None:
                axs[1].plot(tq, q, color=QC, lw=2.2); axs[1].plot(tq, c, color=CC, lw=1.6)
                if IM is not None:
                    iv = np.where(np.isfinite(q), IM.IMU_ap_0802, np.nan); axs[1].plot(tq, iv - np.nanmean(iv), color=IC, lw=1.3)
            axs[1].set_title('AP trunk angle, straight walking (mean-centred)', loc='left', fontsize=9.5, fontweight='bold'); axs[1].set_ylabel('°')
            note(axs[1], 'AP trunk angle (camera neck–mid-hip vs T12–T2)')
            axs[2].plot(tq, q_vfwd, color=QC, lw=2.2); axs[2].plot(t, S.hip_vx, color=CC, lw=1.6)
            if len(R['E']):
                for x in R['E'].t_qualisys: axs[2].axvline(x, color=CC, ls='--', lw=0.8)
            if QS is not None:
                for x in QS.time_s: axs[2].axvline(x, color=QC, ls=':', lw=0.8)
            axs[2].set_title('Velocity along the walkway (+ = walk-out direction); dashed = camera heel strikes, dotted = Qualisys step peaks', loc='left', fontsize=9.5, fontweight='bold')
            axs[2].set_ylabel('m/s'); axs[2].set_xlabel('time (s, Qualisys clock)'); note(axs[2], 'Velocity along the walkway (camera mid-hip)')
            for ax in axs:
                shade(ax); ax.grid(alpha=0.3)
            axs[0].legend(fontsize=8, frameon=False); axs[0].set_xlim(t[0], t[-1])
            fig.tight_layout(rect=(0, 0, 1, 0.92)); pdf.savefig(fig); plt.close(fig)

        if CB is not None:
            C = CB['C']; srcc = {'Cam1': '#c6dbef', 'Cam2': '#fdd0a2', 'both': '#c7e9c0'}
            def srcshade(ax):
                v = C.source.values; i = 0
                while i < len(v):
                    j = i
                    while j < len(v) and v[j] == v[i]: j += 1
                    if v[i] in srcc: ax.axvspan(tq[i], tq[min(j, len(v) - 1)], ymin=0, ymax=0.04, color=srcc[v[i]], lw=0)
                    i = j
            Ad = CB['A'].set_index(['signal', 'reference']) if len(CB['A']) else None
            def cnote(ax, sig, ref, y=0.05):
                if Ad is not None and (sig, ref) in Ad.index and np.isfinite(Ad.loc[(sig, ref)].get('ICC_A1', np.nan)):
                    s_ = Ad.loc[(sig, ref)]
                    ax.text(0.01, y, f"vs {ref}: ICC {s_.ICC_A1:.2f} ({s_.grade}) · RMSE {s_.RMSE:.3g} · bias {s_.bias:+.3g} (n={int(s_.n)})",
                            transform=ax.transAxes, fontsize=7.5, bbox=dict(fc='white', ec='none', alpha=0.8))
            fig, axs = plt.subplots(4, 1, figsize=(11.69, 8.27), sharex=True)
            hdr(fig, '4. Combined camera arm (Cam1 + Cam2) vs Qualisys and IMU — whole TUG',
                f"Bottom strip = camera source (blue Cam1, orange Cam2, green both). Coverage of standing→sitting: {CB['cover']:.0f} %.")
            q, c = CB['ser']['vf']
            axs[0].plot(tq, q, color=QC, lw=2.2, label='Qualisys'); axs[0].plot(tq, c, color=CC, lw=1.6, label='Camera (combined)')
            for x in CB['HS'].time_s: axs[0].axvline(x, color=CC, ls='--', lw=0.6)
            if QS is not None:
                for x in QS.time_s: axs[0].axvline(x, color=QC, ls=':', lw=0.6)
            axs[0].set_title('Velocity along the walkway (+ = walk-out direction); dashed = camera heel strikes, dotted = Qualisys step peaks', loc='left', fontsize=9.5, fontweight='bold')
            axs[0].set_ylabel('m/s'); cnote(axs[0], 'Velocity along the walkway (combined)', 'Qualisys')
            q, c = CB['ser']['ap']
            axs[1].plot(tq, q, color=QC, lw=2.2); axs[1].plot(tq, c, color=CC, lw=1.6)
            if IM is not None:
                iv = np.where(np.isfinite(q), IM.IMU_ap_0802.values, np.nan); axs[1].plot(tq, iv - np.nanmean(iv), color=IC, lw=1.3, label='IMU 0802')
                axs[1].legend(fontsize=8, frameon=False, loc='upper right')
            axs[1].set_title('AP trunk angle while upright (mean-centred)', loc='left', fontsize=9.5, fontweight='bold'); axs[1].set_ylabel('°')
            cnote(axs[1], 'AP trunk angle, upright (combined)', 'Qualisys T12–T2'); cnote(axs[1], 'AP trunk angle, upright (combined)', 'IMU 0802', 0.17)
            q, c = CB['ser']['pv']
            axs[2].plot(tq, q * 100, color=QC, lw=2.2); axs[2].plot(tq, c * 100, color=CC, lw=1.6)
            axs[2].set_title('Pelvis vertical bounce while upright (0.8 Hz high-pass)', loc='left', fontsize=9.5, fontweight='bold'); axs[2].set_ylabel('cm')
            cnote(axs[2], 'Pelvis vertical bounce, upright (combined, 0.8 Hz high-pass)', 'Qualisys sacrum')
            q, c = CB['ser']['yaw']
            axs[3].plot(tq, q, color=QC, lw=2.2); axs[3].plot(tq, c, color=CC, lw=1.6)
            if IM is not None: axs[3].plot(tq, np.abs(IM.IMU_yaw_rate_0802.values), color=IC, lw=1.3)
            axs[3].set_title('Turning speed, magnitude (camera = 2D estimate)', loc='left', fontsize=9.5, fontweight='bold'); axs[3].set_ylabel('°/s')
            axs[3].set_xlabel('time (s, Qualisys clock)'); cnote(axs[3], 'Turning speed |2D| (combined)', 'Qualisys'); cnote(axs[3], 'Turning speed |2D| (combined)', 'IMU 0802', 0.17)
            for ax in axs:
                shade(ax); srcshade(ax); ax.grid(alpha=0.3)
            axs[0].legend(fontsize=8, frameon=False, loc='upper left')
            fig.tight_layout(rect=(0, 0, 1, 0.92)); pdf.savefig(fig); plt.close(fig)

            fig = plt.figure(figsize=(11.69, 8.27))
            hdr(fig, '5. Combined camera metrics, Cam1-vs-Cam2 overlap check, combined agreement',
                'Cam2 angles/heights shifted onto Cam1 by their median difference in the overlap (' +
                ', '.join(f'{k} {v:+.3f}' for k, v in CB['shifts'].items()) + '), then averaged.')
            def table(rect, df, cols, labels, widths=None, fs_=7.5):
                ax = fig.add_axes(rect); ax.axis('off')
                if not len(df):
                    ax.text(0, 0.9, '(none)', fontsize=8); return
                f = lambda v: (f'{v:.3g}' if isinstance(v, (float, np.floating)) and np.isfinite(v) else ('–' if isinstance(v, (float, np.floating)) else str(v)))
                tb = ax.table(cellText=[[f(v) for v in r] for r in df[cols].values], colLabels=labels, loc='upper left', cellLoc='left', colWidths=widths)
                tb.auto_set_font_size(False); tb.set_fontsize(fs_); tb.scale(1, 1.3)
                for (r_, c_), cell in tb.get_celld().items():
                    if r_ == 0: cell.set_facecolor('#1f4e79'); cell.get_text().set_color('white'); cell.get_text().set_fontweight('bold')
            fig.text(0.02, 0.89, 'Combined camera metrics', fontsize=10, fontweight='bold')
            table([0.02, 0.6, 0.96, 0.28], CB['CP'], ['metric', 'unit', 'Qualisys', 'Camera_combined', 'Camera_minus_Qualisys', 'pct_diff', 'note'],
                  ['Metric', 'Unit', 'Qualisys', 'Camera', 'Cam − Q', '% diff', 'Note'], [0.3, 0.06, 0.07, 0.07, 0.07, 0.06, 0.37])
            fig.text(0.02, 0.56, 'Cam1 vs Cam2 in the overlap windows (same movement seen by both cameras)', fontsize=10, fontweight='bold')
            ov = CB['OV'].copy()
            for k in ('ICC_A1', 'r', 'RMSE', 'bias'):
                if k not in ov: ov[k] = np.nan
            table([0.02, 0.36, 0.6, 0.19], ov, ['window', 'signal', 'n', 'ICC_A1', 'r', 'RMSE', 'bias'], ['Window', 'Signal', 'n', 'ICC', 'r', 'RMSE', 'Bias'],
                  [0.18, 0.3, 0.07, 0.1, 0.1, 0.12, 0.13])
            pr = CB['PR']
            txt = (f"Heel strikes seen by both cameras: {len(pr)}; Cam2 − Cam1 = {pr.difference_ms.mean():+.0f} ± {pr.difference_ms.std():.0f} ms"
                   if len(pr) > 1 else f'Heel strikes seen by both cameras: {len(pr)}')
            fig.text(0.65, 0.5, txt, fontsize=8.5)
            fig.text(0.02, 0.32, 'Combined camera arm vs Qualisys and IMU (frame-wise)', fontsize=10, fontweight='bold')
            A_ = CB['A'].copy()
            for k in ('ICC_A1', 'r', 'RMSE', 'bias', 'range_Q', 'range_cam', 'grade'):
                if k not in A_: A_[k] = np.nan
            table([0.02, 0.05, 0.96, 0.26], A_, ['signal', 'reference', 'n', 'ICC_A1', 'r', 'RMSE', 'bias', 'range_Q', 'range_cam', 'grade'],
                  ['Signal', 'Reference', 'n', 'ICC', 'r', 'RMSE', 'Bias', 'Range ref', 'Range cam', 'Grade'], [0.28, 0.14, 0.06, 0.07, 0.07, 0.08, 0.08, 0.08, 0.08, 0.08])
            pdf.savefig(fig); plt.close(fig)
        fig = plt.figure(figsize=(11.69, 8.27)); hdr(fig, '3. Frame-wise agreement, camera vs Qualisys',
                                                      'ICC(A,1); bias and limits of agreement = camera − Qualisys within this trial (frames are not independent).')
        if len(SA):
            ax = fig.add_axes([0.02, 0.3, 0.96, 0.6]); ax.axis('off')
            cols = [c for c in ['signal', 'unit', 'camera', 'window', 'n', 'ICC_A1', 'r', 'RMSE', 'bias', 'LoA_low', 'LoA_high', 'range_Q', 'range_cam', 'grade'] if c in SA]
            cells = [[(f'{v:.3g}' if isinstance(v, (float, np.floating)) else str(v)) for v in r] for r in SA[cols].values]
            tb = ax.table(cellText=cells, colLabels=cols, loc='upper left', cellLoc='left')
            tb.auto_set_font_size(False); tb.set_fontsize(7.3); tb.scale(1, 1.5); tb.auto_set_column_width(list(range(len(cols))))
        fig.text(0.02, 0.22, 'Methods and caveats', fontsize=10, fontweight='bold')
        fig.text(0.02, 0.2, '\n'.join([
            '• Sports2D (RTMLib body_with_feet), one person, 6 Hz low-pass. Metres from the body height (1.78 m): speeds and vertical velocities carry that scale.',
            '• Trunk lean = neck–mid-hip line vs vertical (sagittal, + forward); Qualisys: T12–T2 line while upright, left pelvis marker → T2 in sit-to-stand (†, estimate).',
            '• Height phases use the camera neck (≈ C7) with the Qualisys rule (95 % of seated→upright). Onset/end: trunk keypoint speed < 0.08 m/s.',
            '• Turns: 2D estimate from the apparent shoulder width and walking direction; the turn angle itself is not measurable in 2D.',
            '• Camera steps are heel strikes (Zeni); Qualisys/IMU steps are trunk-acceleration loading peaks, so a constant lag of ~0.1 s is expected.',
            '• Each camera sees part of the TUG only; no metric needing the whole walk (e.g. total step count) is reported from the camera.',
            '• Single trial: differences only; limits of agreement across trials need more trials/participants.']), fontsize=8, va='top')
        pdf.savefig(fig); plt.close(fig)
    print(f'Wrote {pdfp}')
    pd.set_option('display.width', 220)
    if len(PV): print(PV.round(3).to_string(index=False))
    if len(EV): print(EV.round(3).to_string(index=False))
    if len(SA): print(SA.round(3).to_string(index=False))
    if CB is not None:
        print('\nCOMBINED CAMERAS'); print(CB['CP'].round(3).to_string(index=False))
        if len(CB['OV']): print(CB['OV'].round(3)[[c for c in ['window', 'signal', 'n', 'ICC_A1', 'r', 'RMSE', 'bias'] if c in CB['OV']]].to_string(index=False))
        if len(CB['A']): print(CB['A'].round(3)[[c for c in ['signal', 'reference', 'n', 'ICC_A1', 'r', 'RMSE', 'bias', 'grade'] if c in CB['A']]].to_string(index=False))


if __name__ == '__main__':
    main()
