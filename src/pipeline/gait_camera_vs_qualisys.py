#!/usr/bin/env python3
"""
gait_camera_vs_qualisys.py
--------------------------------------------------------------------------
Compare a smartphone camera (Pose2Sim / OpenPose JSON keypoints, HALPE-26)
with Qualisys marker data for one walking trial (e.g. 5MWT), and write:

  <out>/<cam>_angles.csv          camera + Qualisys joint angles per video frame
  <out>/<cam>_events.csv          heel-strike / toe-off events, camera vs Qualisys
  <out>/<cam>_angle_stats.csv     frame-wise agreement (bias, LoA, MAE, RMSE, r, ICC, ROM/peak diff)
  <out>/<cam>_cycle_stats.csv     stride-normalised (0-100 % gait cycle) agreement
  <out>/<cam>_spatiotemporal.csv  speed, step length/time, stance time, event timing
  <out>/<cam>_report.pdf          overlay report (time-domain, gait-cycle, Bland-Altman, tables)

Requirements (Windows):  py -m pip install numpy pandas scipy matplotlib
Run e.g.:
  py gait_camera_vs_qualisys.py --tsv dd082115-5MWT.tsv --json cam2_json_trimmed --cam Cam2 --offset 13.934
  py gait_camera_vs_qualisys.py --tsv dd082115-5MWT.tsv --json cam3_json_trimmed --cam Cam3 --offset 10.539

--json  : folder with the Pose2Sim JSON files (or a .zip of it). Extract a .rar first
          (Windows 11: right-click > Extract All, or 7-Zip).
--offset: video time minus Qualisys time, in seconds (Cam1 17.742, Cam2 13.934, Cam3 10.539
          for 5MWT trial 2). Video time of a JSON file = frame number / fps.

Conventions
  * Camera angles are 2D, in the image plane (sagittal for a side view). Walking direction is
    detected from the mid-hip keypoint and mirrored if the subject walks right-to-left.
  * Qualisys angles are lab-sagittal: hip = thigh inclination + pelvic tilt (Harrington hip
    centre), knee = thigh - shank, ankle = foot pitch - shank. Trunk = T12->T2 (Qualisys) vs
    neck->mid-hip (camera); trunk curves are compared mean-centred.
  * Marker gaps exported by QTM as 0.0 are treated as missing.
  * ICC = ICC(A,1), two-way random, absolute agreement, single measure (McGraw & Wong).
"""
import argparse, glob, io, json, os, re, sys, textwrap, warnings, zipfile
warnings.filterwarnings('ignore', category=RuntimeWarning)
import numpy as np, pandas as pd
from scipy.signal import butter, filtfilt, find_peaks
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# HALPE-26 keypoint indices
KP = dict(Nose=0, LShoulder=5, RShoulder=6, LHip=11, RHip=12, LKnee=13, RKnee=14, LAnkle=15, RAnkle=16,
          Head=17, Neck=18, MidHip=19, LBigToe=20, RBigToe=21, LHeel=24, RHeel=25)
QC, CC = '#ea580c', '#16a34a'
A4 = (11.69, 8.27)
LABEL = {'hip_L': 'Hip flexion - left', 'hip_R': 'Hip flexion - right', 'knee_L': 'Knee flexion - left',
         'knee_R': 'Knee flexion - right', 'ankle_L': 'Ankle dorsiflexion - left', 'ankle_R': 'Ankle dorsiflexion - right',
         'trunk_ap': 'AP trunk angle (mean-centred)'}


# ----------------------------------------------------------------------------- statistics
def icc_a1(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = ~np.isnan(x) & ~np.isnan(y)
    if m.sum() < 3:
        return np.nan
    M = np.c_[x[m], y[m]]; n, k = M.shape; g = M.mean()
    msr = k * ((M.mean(1) - g) ** 2).sum() / (n - 1)
    msc = n * ((M.mean(0) - g) ** 2).sum() / (k - 1)
    mse = ((M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + g) ** 2).sum() / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def agreement(ref, sysv):
    ref, sysv = np.asarray(ref, float), np.asarray(sysv, float)
    m = ~np.isnan(ref) & ~np.isnan(sysv)
    r_, s_ = ref[m], sysv[m]; d = s_ - r_; n = len(d)
    if n < 3:
        return dict(n=n)
    sd = d.std(ddof=1)
    return dict(n=n, qualisys_ROM=np.ptp(r_), camera_ROM=np.ptp(s_), ROM_diff=np.ptp(s_) - np.ptp(r_),
                peak_max_diff=s_.max() - r_.max(), peak_min_diff=s_.min() - r_.min(),
                bias=d.mean(), LoA_low=d.mean() - 1.96 * sd, LoA_high=d.mean() + 1.96 * sd,
                MAE=np.abs(d).mean(), RMSE=np.sqrt((d ** 2).mean()), r=np.corrcoef(r_, s_)[0, 1], ICC_A1=icc_a1(r_, s_))


# ----------------------------------------------------------------------------- Qualisys
def read_qualisys(path):
    with open(path, encoding='utf-8', errors='replace') as f:
        lines = f.readlines()
    meta, hdr = {}, None
    for i, ln in enumerate(lines):
        parts = ln.rstrip('\n').split('\t')
        if parts[0] in ('Frame', 'FRAME'):
            hdr = i; break
        if len(parts) > 1:
            meta[parts[0]] = parts[1:]
    if hdr is None:
        sys.exit('Qualisys TSV: header row starting with "Frame" not found.')
    q = pd.read_csv(path, sep='\t', skiprows=hdr)
    q = q.loc[:, ~q.columns.str.startswith('Unnamed')]
    mk = [c for c in q.columns if c not in ('Frame', 'Time')]
    q[mk] = q[mk].replace(0.0, np.nan)            # QTM writes gaps as 0.0
    fs = float(meta.get('FREQUENCY', ['100'])[0])
    return q, fs, meta


def _seg_filter(x, b, a, max_gap=20, min_len=15):
    """interpolate gaps <= max_gap frames (inside only), low-pass each tracked stretch separately; NaN elsewhere"""
    x = pd.DataFrame(x).interpolate(limit=max_gap, limit_area='inside').to_numpy(copy=True)
    ok = ~np.isnan(x).any(axis=1); out = np.full_like(x, np.nan)
    idx = np.where(ok)[0]
    if len(idx) == 0:
        return out
    runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
    for r in runs:
        if len(r) >= min_len:
            out[r] = filtfilt(b, a, x[r], axis=0)
    return out


def _peaks_valid(y, fs, prom):
    """find_peaks on each non-NaN stretch of y"""
    ok = ~np.isnan(y); idx = np.where(ok)[0]; out = []
    if len(idx) == 0:
        return out
    for r in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
        if len(r) > 5:
            out += list(r[find_peaks(y[r], distance=int(0.3 * fs), prominence=prom)[0]])
    return out


def _harrington(LA, RA, PS):
    mid = (LA + RA) / 2; W = np.linalg.norm(LA - RA, axis=-1); D = np.linalg.norm(mid - PS, axis=-1)
    ey = (LA - RA) / W[..., None]; ez = np.cross(mid - PS, ey); ez /= np.linalg.norm(ez, axis=-1, keepdims=True)
    Rp = np.stack([np.cross(ey, ez), ey, ez], -1)
    def hjc(sg):   # Harrington et al. 2007 regression
        loc = np.stack([-0.24 * D - 0.0099, sg * (0.33 * W + 0.0073), -0.30 * W - 0.0109], -1)
        return mid + np.einsum('...ij,...j->...i', Rp, loc)
    return mid, hjc


def _tframe(o, a, b):
    x = a - o; x = x / np.linalg.norm(x, axis=-1, keepdims=True); z = np.cross(x, b - o); z = z / np.linalg.norm(z, axis=-1, keepdims=True)
    return np.stack([x, np.cross(z, x), z], -1)


def static_knee_model(static_tsv):
    """from a static trial with KneeIn markers: KneeIn position in the thigh frame (HJC, KneeOut, ThighFrontLow)"""
    qs, _, _ = read_qualisys(static_tsv)
    m = lambda n: np.nanmean(qs[[n + ' X', n + ' Y', n + ' Z']].values, axis=0) / 1000.0
    need = ['WaistLFront', 'WaistRFront', 'WaistBack'] + [s + k for s in 'LR' for k in ('KneeOut', 'KneeIn', 'ThighFrontLow')]
    miss = [n for n in need if n + ' X' not in qs.columns or np.isnan(m(n)).any()]
    if miss:
        print('Static trial lacks', ', '.join(miss), '- knee centre falls back to the KneeOut marker'); return None
    _, hjc = _harrington(m('WaistLFront'), m('WaistRFront'), m('WaistBack'))
    model = {}
    for s, sg in (('L', 1), ('R', -1)):
        H = hjc(sg); R = _tframe(H, m(s + 'KneeOut'), m(s + 'ThighFrontLow'))
        model[s] = R.T @ (m(s + 'KneeIn') - H)
        model[s + '_width_mm'] = float(np.linalg.norm(m(s + 'KneeOut') - m(s + 'KneeIn')) * 1000)
    return model


def qualisys_kinematics(q, fs, static=None):
    """Lab-sagittal joint angles, Zeni events and speed from a QTM TSV.
    Uses only tracked frames (no extrapolation outside the capture volume). If a static TSV with KneeIn markers is
    given (argument or environment variable QUALISYS_STATIC), the knee centre is the KneeOut/KneeIn midpoint with
    KneeIn rebuilt from the thigh markers; otherwise the KneeOut marker is used."""
    static = static or os.environ.get('QUALISYS_STATIC') or None
    t = q['Time'].values
    b, a = butter(4, 6 / (fs / 2))
    raw = lambda m: q[[m + ' X', m + ' Y', m + ' Z']].values / 1000.0
    P = lambda m: _seg_filter(raw(m), b, a)
    need = ['WaistLFront', 'WaistRFront', 'WaistBack', 'SpineThoracic2', 'SpineThoracic12'] + \
           [s + m for s in 'LR' for m in ['KneeOut', 'AnkleOut', 'HeelBack', 'Forefoot2']]
    missing = [m for m in need if m + ' X' not in q.columns]
    if missing:
        sys.exit('Qualisys TSV is missing markers: ' + ', '.join(missing))
    sx = np.sign(np.nanmean(np.diff(q['WaistBack X'].interpolate(limit_area='inside').values))) or 1.0
    RA, PS = P('WaistRFront'), P('WaistBack'); LAr = raw('WaistLFront'); valid = ~np.isnan(LAr[:, 0])
    # fill left-front waist gaps rigidly from the other two pelvis markers + vertical
    with np.errstate(invalid='ignore'):
        x = RA - PS; x[:, 2] = 0; x /= np.linalg.norm(x, axis=1, keepdims=True)
    z = np.tile([0, 0, 1.0], (len(x), 1)); Fr = np.stack([x, np.cross(z, x), z], 2)
    both = valid & ~np.isnan(RA[:, 0]) & ~np.isnan(PS[:, 0])
    loc = np.einsum('nji,nj->ni', Fr, LAr - PS)[both].mean(0)
    LA = _seg_filter(np.where(valid[:, None], LAr, PS + np.einsum('nij,j->ni', Fr, loc)), b, a)
    mid, hjc = _harrington(LA, RA, PS)
    model = static_knee_model(static) if static else None
    incl = lambda v: np.degrees(np.arctan2(sx * v[:, 0], -v[:, 2]))
    tilt = np.degrees(np.arctan2(-(mid - PS)[:, 2], sx * (mid - PS)[:, 0]))
    out = {'t': t}
    for s, sg in [('L', 1), ('R', -1)]:
        H = hjc(sg); KO = P(s + 'KneeOut'); A = P(s + 'AnkleOut'); Hl = P(s + 'HeelBack'); T = P(s + 'Forefoot2')
        if model is not None and s + 'ThighFrontLow X' in q.columns:
            R = _tframe(H, KO, P(s + 'ThighFrontLow')); K = (KO + H + np.einsum('nij,j->ni', R, model[s])) / 2
        else:
            K = KO
        th, sh = incl(K - H), incl(A - K)
        ft = np.degrees(np.arctan2((T - Hl)[:, 2], sx * (T - Hl)[:, 0]))
        out['hip_' + s] = th + tilt; out['knee_' + s] = th - sh; out['ankle_' + s] = ft - sh
    up = P('SpineThoracic2') - P('SpineThoracic12')
    out['trunk_ap'] = np.degrees(np.arctan2(sx * up[:, 0], up[:, 2]))
    Q = pd.DataFrame(out)
    ev = []
    for s in 'LR':
        Hl = P(s + 'HeelBack'); To = P(s + 'Forefoot2')
        h = sx * (Hl[:, 0] - PS[:, 0]); to = sx * (To[:, 0] - PS[:, 0])
        for i in _peaks_valid(h, fs, 0.1):
            ev.append((t[i], s, 'HS', Hl[i, 0] * sx))
        for i in _peaks_valid(-to, fs, 0.1):
            ev.append((t[i], s, 'TO', To[i, 0] * sx))
    E = pd.DataFrame(ev, columns=['t', 'side', 'event', 'pos_m']); E['method'] = 'zeni'
    # fallback where the sacrum is not tracked: heel forward velocity falling through 0.5 m/s after swing,
    # with time/position offsets calibrated against Zeni heel strikes detected in the same trial
    vel = {}
    for s in 'LR':
        Hl = P(s + 'HeelBack'); vx = sx * np.gradient(Hl[:, 0], t)
        vel[s] = [(t[i], Hl[i, 0] * sx) for i in range(1, len(t))
                  if vx[i - 1] >= 0.5 > vx[i] and np.nanmax(vx[max(0, i - 40):i]) > 2.0]
    pairs = [(tv - tz, pv - pz) for s in 'LR' for tv, pv in vel[s]
             for tz, pz in E[(E.side == s) & (E.event == 'HS')][['t', 'pos_m']].values if abs(tv - tz) < 0.12]
    if len(pairs) >= 2:
        dt, dp = np.median(np.array(pairs), axis=0); extra = []
        for s in 'LR':
            for tv, pv in vel[s]:
                ti = int(np.argmin(np.abs(t - (tv - dt))))
                if np.isnan(PS[ti, 0]) or np.isnan(PS[max(0, ti - 15):ti + 16, 0]).any():
                    if not ((E.side == s) & (E.event == 'HS') & ((E.t - (tv - dt)).abs() < 0.3)).any():
                        extra.append((round(tv - dt, 3), s, 'HS', pv - dp, 'heel-velocity'))
        if extra:
            E = pd.concat([E, pd.DataFrame(extra, columns=E.columns)], ignore_index=True)
    E = E.sort_values('t').reset_index(drop=True)
    ok = ~np.isnan(PS[:, 0])
    speed = abs(np.polyfit(t[ok], PS[ok, 0], 1)[0])
    head = [c for c in ('HeadFront', 'HeadL', 'HeadR') if c + ' Z' in q.columns]
    head_h = np.nanmean(q[[c + ' Z' for c in head]].values) / 1000 if head else np.nan
    Q.attrs['knee_centre'] = 'KneeOut/KneeIn midpoint (static model)' if model is not None else 'KneeOut marker'
    Q.attrs['tracked_s'] = (float(t[ok][0]), float(t[ok][-1]))
    return Q, E, speed, head_h


# ----------------------------------------------------------------------------- camera
def load_json(path):
    files = []
    if path.lower().endswith('.zip'):
        z = zipfile.ZipFile(path)
        for n in sorted(z.namelist()):
            if n.lower().endswith('.json'):
                files.append((os.path.basename(n), json.loads(z.read(n))))
    else:
        for f in sorted(glob.glob(os.path.join(path, '**', '*.json'), recursive=True)):
            with open(f) as fh:
                files.append((os.path.basename(f), json.load(fh)))
    if not files:
        sys.exit('No JSON files found in ' + path)
    rows = []
    for name, d in files:
        m = re.findall(r'(\d+)\.json$', name)
        if not m:
            continue
        fr = int(m[0]); people = d.get('people', [])
        if not people:
            rows.append((fr, None)); continue
        # several people: keep the one with the highest mean confidence
        best = max(people, key=lambda p: np.nanmean(np.array(p['pose_keypoints_2d'], float).reshape(-1, 3)[:, 2]))
        rows.append((fr, np.array(best['pose_keypoints_2d'], float).reshape(-1, 3)))
    rows.sort(key=lambda r: r[0])
    return rows


def camera_kinematics(rows, fps, offset, width, conf_min, edge_px, min_speed=150):
    fr = np.array([r[0] for r in rows])
    nk = max((r[1].shape[0] for r in rows if r[1] is not None), default=0)
    K = np.full((len(rows), max(nk, 26), 3), np.nan)
    for i, (_, k) in enumerate(rows):
        if k is not None:
            K[i, :k.shape[0]] = k
    # keep only the walking pass: longest run of frames where the mid-hip moves > min_speed px/s
    # (removes people standing in view and partial detections before/after the pass)
    mhx = np.where(K[:, KP['MidHip'], 2] > 0, K[:, KP['MidHip'], 0], np.nan)
    sp_ = pd.Series(mhx).interpolate(limit=3, limit_area='inside')
    vx = np.abs(np.gradient(sp_.rolling(5, center=True, min_periods=2).median().values) * fps)
    moving = (vx > min_speed) & ~np.isnan(vx)
    runs, i = [], 0
    while i < len(moving):
        if moving[i]:
            j = i
            while j + 1 < len(moving) and (moving[j + 1] or (j + 2 < len(moving) and moving[j + 2] and np.isnan(mhx[j + 1]))):
                j += 1
            runs.append((i, j)); i = j + 1
        else:
            i += 1
    if runs:
        i0, i1 = max(runs, key=lambda r: r[1] - r[0])
        keep = np.zeros(len(K), bool); keep[i0:i1 + 1] = True
        K[~keep] = np.nan
        walking_frames = (int(fr[i0]), int(fr[i1]))
    else:
        walking_frames = None
    usable = (~np.isnan(K[:, KP['MidHip'], 0])) & (K[:, KP['MidHip'], 2] > 0)
    info = dict(files=len(rows), first_frame=int(fr.min()), last_frame=int(fr.max()),
                frames_with_person=int(sum(r[1] is not None for r in rows)), frames_usable=int(usable.sum()),
                keypoints=int(nk))
    if usable.sum() < 8:
        return None, None, info
    t_q = fr / fps - offset
    X, Y, Cf = K[:, :, 0].copy(), K[:, :, 1].copy(), K[:, :, 2].copy()
    X[Cf <= 0] = np.nan; Y[Cf <= 0] = np.nan
    # walking direction: mirror if mid-hip moves leftwards
    mh = X[:, KP['MidHip']]; ok = ~np.isnan(mh)
    direction = np.sign(np.polyfit(t_q[ok], mh[ok], 1)[0]) or 1.0
    Xw = X if direction > 0 else (width - X)
    # gap-limited interpolation, then 6 Hz low-pass
    b, a = butter(4, min(6 / (fps / 2), 0.99))
    def sm(v):
        s = pd.Series(v).interpolate(limit=3, limit_area='inside')
        out = s.values.copy(); m = ~np.isnan(out)
        if m.sum() > 15:
            seg = np.where(m)[0]; i0, i1 = seg[0], seg[-1] + 1
            fill = pd.Series(out[i0:i1]).interpolate(limit_direction='both').values
            out[i0:i1] = filtfilt(b, a, fill); out[~m] = np.nan
        return out
    Xs = np.stack([sm(Xw[:, j]) for j in range(K.shape[1])], 1)
    Ys = np.stack([sm(Y[:, j]) for j in range(K.shape[1])], 1)
    P = lambda n: np.c_[Xs[:, KP[n]], Ys[:, KP[n]]]
    incl = lambda v: np.degrees(np.arctan2(v[:, 0], v[:, 1]))     # + = distal end forward (image y down)
    def okmask(names):
        ids = [KP[n] for n in names]; x = Xw[:, ids]; c = Cf[:, ids]
        return ((x > edge_px) & (x < width - edge_px)).all(1) & (c > conf_min).all(1)
    out = {'frame': fr, 'video_t': fr / fps, 't': t_q}; masks = {}
    for s in 'LR':
        th = incl(P(s + 'Knee') - P(s + 'Hip')); sh = incl(P(s + 'Ankle') - P(s + 'Knee'))
        ftv = P(s + 'BigToe') - P(s + 'Heel'); ft = np.degrees(np.arctan2(-ftv[:, 1], ftv[:, 0]))
        leg = [s + 'Hip', s + 'Knee', s + 'Ankle', s + 'BigToe', s + 'Heel']
        for nm, v in [('hip', th), ('knee', th - sh), ('ankle', ft - sh)]:
            m = okmask(leg) & (np.abs(v) < 90); out[f'{nm}_{s}'] = np.where(m, v, np.nan); masks[f'{nm}_{s}'] = m
    tr = P('Neck') - P('MidHip')
    m = okmask(['LShoulder', 'RShoulder', 'LHip', 'RHip', 'Neck', 'MidHip'])
    out['trunk_ap'] = np.where(m, np.degrees(np.arctan2(tr[:, 0], -tr[:, 1])), np.nan); masks['trunk_ap'] = m
    C = pd.DataFrame(out)
    # Zeni events from keypoints (heel/toe relative to mid-hip)
    ev = []
    for s in 'LR':
        h = Xs[:, KP[s + 'Heel']] - Xs[:, KP['MidHip']]; to = Xs[:, KP[s + 'BigToe']] - Xs[:, KP['MidHip']]
        for arr, kind, kp in [(h, 'HS', s + 'Heel'), (-to, 'TO', s + 'BigToe')]:
            arr2 = pd.Series(arr).interpolate(limit_direction='both').values
            for i in find_peaks(arr2, prominence=20, distance=max(3, int(0.3 * fps)))[0]:
                edge = not (edge_px < Xw[i, KP[kp]] < width - edge_px) or np.isnan(arr[i])
                ev.append((t_q[i], s, kind, Xs[i, KP[kp]], bool(edge)))
    E = pd.DataFrame(ev, columns=['t', 'side', 'event', 'x_px', 'at_edge']).sort_values('t').reset_index(drop=True)
    # same event type on both feet within 0.1 s = left/right confusion: flag both, exclude from statistics
    for k in range(len(E)):
        for j in range(k + 1, len(E)):
            if E.t[j] - E.t[k] > 0.1:
                break
            if E.event[j] == E.event[k] and E.side[j] != E.side[k]:
                E.loc[[k, j], 'at_edge'] = True
    info['walking_pass_frames'] = walking_frames
    info['direction'] = 'left-to-right' if direction > 0 else 'right-to-left (mirrored)'
    info['qualisys_time_window'] = (float(np.nanmin(t_q[usable])), float(np.nanmax(t_q[usable])))
    return C, E, info, Xs, Ys


def auto_scale(Xs, Ys, C, head_h, edge_mask_trunk):
    """metres per pixel from the head-keypoint-to-heel height, matched to the Qualisys head marker height."""
    if np.isnan(head_h):
        return np.nan
    floor = np.nanmax(np.c_[Ys[:, KP['LHeel']], Ys[:, KP['RHeel']]], axis=1)
    hpx = floor - Ys[:, KP['Head']]
    m = edge_mask_trunk & ~np.isnan(hpx)
    return head_h / np.nanmedian(hpx[m]) if m.sum() > 3 else np.nan


# ----------------------------------------------------------------------------- plotting helpers
def footer(fig, n, cam):
    fig.text(0.5, 0.015, f'{cam} (Pose2Sim) vs Qualisys  -  page {n}', ha='center', fontsize=7, color='0.45')


def header(fig, title, sub):
    fig.suptitle(title, x=0.02, ha='left', y=0.975, fontsize=13, fontweight='bold')
    if sub:
        fig.text(0.02, 0.935, textwrap.fill(sub, 190), fontsize=8.5, color='0.35', va='top')


def gap_line(ax, t, v, **kw):
    t = np.asarray(t, float); v = np.asarray(v, float)
    if len(t) > 1:
        br = np.where(np.diff(t) > 0.08)[0] + 1; t = np.insert(t, br, np.nan); v = np.insert(v, br, np.nan)
    ax.plot(t, v, **kw)


def table_page(pdf, n, cam, title, sub, df, colw=None, shade_col=None):
    fig = plt.figure(figsize=A4); header(fig, title, sub)
    ax = fig.add_axes([0.02, 0.05, 0.96, 0.85]); ax.axis('off')
    cells = [[('' if (isinstance(v, float) and np.isnan(v)) else (f'{v:.3g}' if isinstance(v, (float, np.floating)) else str(v)))
              for v in row] for row in df.itertuples(index=False)]
    tb = ax.table(cellText=cells, colLabels=list(df.columns), loc='upper center', cellLoc='center', colWidths=colw)
    tb.auto_set_font_size(False); tb.set_fontsize(7.5); tb.scale(1, 1.25)
    for (r, c), cell in tb.get_celld().items():
        if r == 0:
            cell.set_facecolor('#f3f3f3'); cell.set_text_props(fontweight='bold')
        elif shade_col is not None and c == shade_col:
            try:
                v = float(cells[r - 1][c]); cell.set_facecolor('#dcfce7' if v >= 0.9 else '#fef9c3' if v >= 0.75 else '#fee2e2')
            except ValueError:
                pass
    footer(fig, n, cam); pdf.savefig(fig); plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tsv', required=True, help='Qualisys TSV export (3D trajectories)')
    ap.add_argument('--json', required=True, help='folder (or .zip) of Pose2Sim JSON files for one camera')
    ap.add_argument('--cam', default='Cam', help='camera name used in titles and file names')
    ap.add_argument('--offset', type=float, required=True, help='video time minus Qualisys time (s)')
    ap.add_argument('--fps', type=float, default=29.992713, help='video frame rate (default 29.992713)')
    ap.add_argument('--width', type=float, default=720, help='video width in pixels (portrait phone = 720)')
    ap.add_argument('--scale', type=float, default=None, help='metres per pixel; default: auto from head height')
    ap.add_argument('--conf', type=float, default=0.5, help='minimum keypoint confidence (default 0.5)')
    ap.add_argument('--edge', type=float, default=80, help='exclude keypoints within this many px of the image edge')
    ap.add_argument('--out', default=None, help='output folder (default: <cam>_vs_qualisys)')
    ap.add_argument('--static', default=None, help='static-trial TSV with KneeIn markers (true knee centre)')
    ap.add_argument('--refine-sync', action='store_true',
                    help='search +-100 ms (5 ms steps) around --offset for the best hip/knee agreement and use it '
                         '(agreement is then partly optimised, so report both offsets)')
    a = ap.parse_args()
    out = a.out or f'{a.cam}_vs_qualisys'; os.makedirs(out, exist_ok=True)

    q, qfs, meta = read_qualisys(a.tsv)
    Q, QE, q_speed, head_h = qualisys_kinematics(q, qfs, a.static)
    rows = load_json(a.json)
    res = camera_kinematics(rows, a.fps, a.offset, a.width, a.conf, a.edge)
    C, CE, info = res[0], res[1], res[2]
    print(f'{a.cam}: {info["files"]} JSON files, frames {info["first_frame"]}-{info["last_frame"]}, '
          f'person detected in {info["frames_with_person"]}, usable {info["frames_usable"]}')
    if C is None:
        msg = (f'{a.cam}: too few frames with keypoints ({info["frames_usable"]} usable of {info["files"]}). '
               'Re-run Pose2Sim pose estimation for this camera (lower the detection threshold, check video rotation, '
               'or run on a longer clip and trim afterwards).')
        print(msg)
        with PdfPages(os.path.join(out, f'{a.cam}_report.pdf')) as pdf:
            fig = plt.figure(figsize=A4); header(fig, f'{a.cam} vs Qualisys - no usable keypoints', None)
            fig.text(0.04, 0.8, textwrap.fill(msg, 120), fontsize=11, va='top'); footer(fig, 1, a.cam); pdf.savefig(fig); plt.close(fig)
        return
    Xs, Ys = res[3], res[4]
    given_offset = a.offset; refine_note = ''
    if a.refine_sync:
        keys = ['hip_L', 'hip_R', 'knee_L', 'knee_R']; best = (-np.inf, 0.0); scan = []
        for d in np.arange(-0.100, 0.1001, 0.005):
            tt = C.t.values - d; m_in = (tt >= Q.t.min() + 0.1) & (tt <= Q.t.max() - 0.1); vals = []
            for c in keys:
                v = icc_a1(np.where(m_in, np.interp(tt, Q.t, Q[c]), np.nan), C[c].values)
                if not np.isnan(v):
                    vals.append(v)
            sc = np.mean(vals) if vals else np.nan; scan.append((d, sc))
            if not np.isnan(sc) and sc > best[0]:
                best = (sc, d)
        a.offset = given_offset + best[1]
        res = camera_kinematics(rows, a.fps, a.offset, a.width, a.conf, a.edge)
        C, CE, info, Xs, Ys = res
        refine_note = f' (refined from {given_offset:.3f} s, shift {best[1] * 1000:+.0f} ms, mean hip/knee ICC {best[0]:.3f})'
        print(f'{a.cam}: sync refined: offset {given_offset:.3f} -> {a.offset:.3f} s ({best[1] * 1000:+.0f} ms)')
        pd.DataFrame(scan, columns=['shift_s', 'mean_hip_knee_ICC']).to_csv(os.path.join(out, f'{a.cam}_sync_scan.csv'), index=False)
    tq0, tq1 = Q.t.min() + 0.1, Q.t.max() - 0.1
    inq = (C.t >= tq0) & (C.t <= tq1)
    print(f'{a.cam}: pass covers Qualisys time {info["qualisys_time_window"][0]:.2f}-{info["qualisys_time_window"][1]:.2f} s; '
          f'Qualisys clip {Q.t.min():.2f}-{Q.t.max():.2f} s; overlapping frames: {int(inq.sum())}')

    # --- Qualisys resampled to camera frames
    for c in LABEL:
        C['Q_' + c] = np.where(inq, np.interp(C.t, Q.t, Q[c]), np.nan)
    C.to_csv(os.path.join(out, f'{a.cam}_angles.csv'), index=False)

    # --- frame-wise stats
    st = []
    for c in LABEL:
        cam_v = C[c].values.copy(); ref = C['Q_' + c].values.copy()
        if c == 'trunk_ap':
            m = ~np.isnan(cam_v) & ~np.isnan(ref)
            if m.sum() > 2:
                off = (cam_v[m] - ref[m]).mean(); cam_v = cam_v - np.nanmean(cam_v[m]); ref = ref - np.nanmean(ref[m])
            else:
                off = np.nan
        s = agreement(ref, cam_v); s['parameter'] = LABEL[c]; s['key'] = c
        s['frames_total'] = len(C); s['constant_offset'] = off if c == 'trunk_ap' else np.nan
        st.append(s)
    S = pd.DataFrame(st)
    cols = ['parameter', 'n', 'frames_total', 'qualisys_ROM', 'camera_ROM', 'ROM_diff', 'peak_max_diff', 'bias',
            'LoA_low', 'LoA_high', 'MAE', 'RMSE', 'r', 'ICC_A1', 'constant_offset', 'key']
    S = S.reindex(columns=cols); S.to_csv(os.path.join(out, f'{a.cam}_angle_stats.csv'), index=False)

    # --- events: camera vs Qualisys
    if len(CE):
        for i, e in CE.iterrows():
            qq = QE[(QE.side == e.side) & (QE.event == e.event)]
            if len(qq):
                j = (qq.t - e.t).abs().idxmin()
                if abs(qq.t[j] - e.t) < 0.25:
                    CE.loc[i, 'qualisys_t'] = qq.t[j]; CE.loc[i, 'diff_ms'] = round((e.t - qq.t[j]) * 1000)
    CE.to_csv(os.path.join(out, f'{a.cam}_events.csv'), index=False)

    # --- spatiotemporal
    scale = a.scale if a.scale else auto_scale(Xs, Ys, C, head_h, ~np.isnan(C.trunk_ap.values))
    sp = []
    mh = Xs[:, KP['MidHip']]; ok = ~np.isnan(mh) & ~np.isnan(C.trunk_ap.values)
    if ok.sum() > 5 and not np.isnan(scale):
        sp.append(('Gait speed (m/s)', abs(np.polyfit(C.t[ok], mh[ok], 1)[0]) * scale, q_speed))
    hs = CE[(CE.event == 'HS') & ~CE.at_edge] if len(CE) else CE
    qhs = QE[QE.event == 'HS'].reset_index(drop=True)
    for k in range(len(hs) - 1):
        e0, e1 = hs.iloc[k], hs.iloc[k + 1]
        if e0.side == e1.side or not (0.3 < e1.t - e0.t < 1.0):
            continue
        q0 = qhs.iloc[(qhs.t - e0.t).abs().argmin()]; q1 = qhs.iloc[(qhs.t - e1.t).abs().argmin()]
        if abs(q0.t - e0.t) < 0.25 and abs(q1.t - e1.t) < 0.25 and q0.side == e0.side:
            sp.append((f'Step time {e0.side}->{e1.side} at {e0.t:.2f} s (s)', e1.t - e0.t, q1.t - q0.t))
            sp.append((f'Cadence {e0.side}->{e1.side} (steps/min)', 60 / (e1.t - e0.t), 60 / (q1.t - q0.t)))
            if not np.isnan(scale):
                sp.append((f'Step length {e0.side}->{e1.side} (m)', (e1.x_px - e0.x_px) * scale, q1.pos_m - q0.pos_m))
    for s in 'LR':
        e = CE[(CE.side == s) & ~CE.at_edge] if len(CE) else CE
        for _, h in e[e.event == 'HS'].iterrows():
            to = e[(e.event == 'TO') & (e.t > h.t)]
            qh = QE[(QE.side == s) & (QE.event == 'HS')]; qt = QE[(QE.side == s) & (QE.event == 'TO')]
            if len(to) and len(qh):
                qh0 = qh.iloc[(qh.t - h.t).abs().argmin()]; qto = qt[qt.t > qh0.t]
                if abs(qh0.t - h.t) < 0.25 and len(qto):
                    sp.append((f'Stance time {s} (s)', to.t.iloc[0] - h.t, qto.t.iloc[0] - qh0.t))
    ev_ok = CE.dropna(subset=['diff_ms']) if 'diff_ms' in CE else CE.iloc[0:0]
    ev_ok = ev_ok[~ev_ok.at_edge] if len(ev_ok) else ev_ok
    for kind in ['HS', 'TO']:
        d = ev_ok[ev_ok.event == kind].diff_ms
        if len(d):
            sp.append((f'{kind} timing vs Qualisys, mean (ms, n={len(d)})', d.mean(), 0.0))
    SPT = pd.DataFrame(sp, columns=['parameter', 'camera', 'qualisys'])
    if len(SPT):
        SPT['difference'] = SPT.camera - SPT.qualisys
        SPT['pct_diff'] = np.where(SPT.qualisys != 0, 100 * SPT.difference / SPT.qualisys.replace(0, np.nan), np.nan)
    SPT.to_csv(os.path.join(out, f'{a.cam}_spatiotemporal.csv'), index=False)

    # --- gait-cycle (stride) normalisation using Qualisys heel strikes
    pc = np.linspace(0, 100, 101); cyc = []; cyc_curves = {}
    for s in 'LR':
        h = QE[(QE.side == s) & (QE.event == 'HS')].t.values
        for i in range(len(h) - 1):
            a0, b0 = h[i], h[i + 1]; tt = a0 + (b0 - a0) * pc / 100
            for c in ['hip_' + s, 'knee_' + s, 'ankle_' + s]:
                qv = np.interp(tt, Q.t, Q[c])
                cv_src = C[c].values; good = ~np.isnan(cv_src)
                if good.sum() < 5:
                    continue
                cv = np.interp(tt, C.t, pd.Series(cv_src).interpolate(limit_area='inside').values, left=np.nan, right=np.nan)
                nanfrac = np.interp(tt, C.t, np.isnan(cv_src).astype(float), left=1, right=1); cv[nanfrac > 0.5] = np.nan
                cov = (~np.isnan(cv) & ~np.isnan(qv)).mean() * 100
                if cov < 30:
                    continue
                cv[np.isnan(qv)] = np.nan; m = ~np.isnan(cv); d = cv[m] - qv[m]
                cyc.append(dict(parameter=LABEL[c], stride=f'{s} {a0:.2f}-{b0:.2f} s', coverage_pct=cov, ICC_A1=icc_a1(qv, cv),
                                RMSE=np.sqrt((d ** 2).mean()), MAE=np.abs(d).mean(), bias=d.mean(),
                                ROM_diff=np.ptp(cv[m]) - np.ptp(qv[m]), peak_diff=np.nanmax(cv) - qv[m].max()))
                cyc_curves[(c, f'{s} {a0:.2f}-{b0:.2f} s')] = (qv, cv)
    CY = pd.DataFrame(cyc); CY.to_csv(os.path.join(out, f'{a.cam}_cycle_stats.csv'), index=False)

    # ------------------------------------------------------------------ PDF report
    pdf_path = os.path.join(out, f'{a.cam}_report.pdf')
    with PdfPages(pdf_path) as pdf:
        n = 1
        fig = plt.figure(figsize=A4)
        fig.text(0.05, 0.9, f'{a.cam} (Pose2Sim) vs Qualisys', fontsize=20, fontweight='bold')
        fig.text(0.05, 0.86, os.path.basename(a.tsv) + '  |  ' + os.path.basename(a.json.rstrip('/\\')), fontsize=10, color='0.35')
        good = S.dropna(subset=['ICC_A1']).sort_values('ICC_A1', ascending=False)
        lines = [('JSON files', f'{info["files"]} (frames {info["first_frame"]}-{info["last_frame"]}), person in {info["frames_with_person"]}, usable {info["frames_usable"]}, {info["keypoints"]} keypoints'),
                 ('Walking direction', info['direction'] + (f'; walking pass = frames {info["walking_pass_frames"][0]}-{info["walking_pass_frames"][1]} (other frames ignored)' if info.get('walking_pass_frames') else '')),
                 ('Time window', f'camera pass {info["qualisys_time_window"][0]:.2f}-{info["qualisys_time_window"][1]:.2f} s on the Qualisys clock; Qualisys clip {Q.t.min():.2f}-{Q.t.max():.2f} s; overlap {int(inq.sum())} frames'),
                 ('Sync offset', f'video time - Qualisys time = {a.offset:.3f} s at {a.fps:.3f} fps' + refine_note),
                 ('Scale', f'{scale:.5f} m/px' + (' (given)' if a.scale else ' (auto: head keypoint to heel vs Qualisys head-marker height)') if not np.isnan(scale) else 'not available'),
                 ('Best agreement', '; '.join(f'{r.parameter} ICC {r.ICC_A1:.2f}' for r in good.head(3).itertuples()) or 'none (no overlap with Qualisys)')]
        y = 0.78
        for k, v in lines:
            w = textwrap.fill(v, 120); fig.text(0.05, y, k, fontsize=10, fontweight='bold', va='top'); fig.text(0.22, y, w, fontsize=10, va='top')
            y -= 0.05 + 0.025 * w.count('\n')
        if len(good):
            ax = fig.add_axes([0.30, 0.07, 0.62, 0.32]); g2 = good.sort_values('ICC_A1')
            ax.barh(g2.parameter, g2.ICC_A1, color=CC); ax.set_xlim(min(0, g2.ICC_A1.min() - 0.05), 1)
            for i, v in enumerate(g2.ICC_A1): ax.text(max(v, 0) + 0.01, i, f'{v:.2f}', va='center', fontsize=8)
            for xv in (0.5, 0.75, 0.9): ax.axvline(xv, color='0.6', ls=':', lw=.8)
            ax.set_title('Frame-wise agreement with Qualisys, ICC(A,1)', loc='left', fontsize=10, fontweight='bold')
        footer(fig, n, a.cam); pdf.savefig(fig); plt.close(fig); n += 1

        if inq.sum() >= 3:
            # time-domain overlays (angles)
            for velocity in (False, True):
                fig, axs = plt.subplots(3, 3, figsize=A4); axs = axs.ravel()
                keys = ['hip_R', 'hip_L', 'trunk_ap', 'knee_R', 'knee_L', None, 'ankle_R', 'ankle_L', None]
                for ax, c in zip(axs, keys):
                    if c is None:
                        ax.axis('off'); continue
                    qt_ = Q.t.values; qv = Q[c].values; ct = C.t.values; cv = C[c].values
                    if c == 'trunk_ap':
                        m = ~np.isnan(cv) & inq.values
                        qv = qv - np.nanmean(np.interp(ct[m], qt_, qv)) if m.any() else qv; cv = cv - np.nanmean(cv[m]) if m.any() else cv
                    if velocity:
                        qv = np.gradient(qv, qt_); cv = np.gradient(cv, ct)
                    w0, w1 = max(Q.t.min(), C.t.min() - 0.3), min(Q.t.max(), C.t.max() + 0.3)
                    mq = (qt_ >= w0) & (qt_ <= w1)
                    ax.plot(qt_[mq], qv[mq], color=QC, lw=2, label='Qualisys')
                    gap_line(ax, ct, cv, color=CC, lw=1.6, label=a.cam)
                    s = S[S.key == c].iloc[0]
                    unit = '°/s' if velocity else '°'
                    ax.set_title(LABEL[c].replace(' (mean-centred)', '') + (' - angular velocity' if velocity else ''), loc='left', fontsize=9, fontweight='bold')
                    if not velocity and not np.isnan(s.ICC_A1):
                        ax.text(0.01, -0.28, f'ICC {s.ICC_A1:.2f} | RMSE {s.RMSE:.1f}° | bias {s.bias:+.1f}° | ROM diff {s.ROM_diff:+.1f}° | n {int(s.n)}',
                                transform=ax.transAxes, fontsize=7, color='0.25')
                    if velocity:
                        cvi = np.interp(ct, qt_, qv); m = ~np.isnan(cv) & inq.values
                        if m.sum() > 3:
                            ax.text(0.01, -0.28, f'ICC {icc_a1(cvi[m], cv[m]):.2f} | RMSE {np.sqrt(np.mean((cv[m]-cvi[m])**2)):.0f} {unit}', transform=ax.transAxes, fontsize=7, color='0.25')
                    ax.set_ylabel(unit); ax.grid(alpha=.25); ax.tick_params(labelsize=7)
                h, l = axs[0].get_legend_handles_labels()
                fig.legend(h, l, loc='upper left', ncol=2, frameon=False, bbox_to_anchor=(0.015, 0.89))
                header(fig, ('2b. Joint angular velocities' if velocity else '2a. Joint angles') + ' over time (Qualisys clock)',
                       'Gaps = frames excluded (keypoint at image edge or confidence below threshold). Trunk: Qualisys T12-T2 vs camera neck-mid-hip, mean-centred.')
                fig.subplots_adjust(left=0.06, right=0.98, top=0.82, bottom=0.1, hspace=0.85, wspace=0.25)
                footer(fig, n, a.cam); pdf.savefig(fig); plt.close(fig); n += 1

            # gait-cycle overlays
            if cyc_curves:
                keys = list(cyc_curves.keys()); per = 6
                for p0 in range(0, len(keys), per):
                    fig, axs = plt.subplots(2, 3, figsize=A4); axs = axs.ravel()
                    for ax, k in zip(axs, keys[p0:p0 + per]):
                        qv, cv = cyc_curves[k]; r = CY[(CY.parameter == LABEL[k[0]]) & (CY.stride == k[1])].iloc[0]
                        ax.plot(pc, qv, color=QC, lw=2.2, label='Qualisys'); ax.plot(pc, cv, color=CC, lw=1.8, label=a.cam)
                        ax.fill_between(pc, qv, cv, where=~np.isnan(cv), color='0.6', alpha=.18, lw=0)
                        ax.set_title(f'{LABEL[k[0]]}\nstride {k[1]}', loc='left', fontsize=9, fontweight='bold')
                        ax.text(0.01, -0.2, f'ICC {r.ICC_A1:.2f} | RMSE {r.RMSE:.1f}° | coverage {r.coverage_pct:.0f}%', transform=ax.transAxes, fontsize=7.5, color='0.25')
                        ax.set_xlim(0, 100); ax.grid(alpha=.25); ax.set_xlabel('% gait cycle', fontsize=7.5); ax.tick_params(labelsize=7)
                    for ax in axs[len(keys[p0:p0 + per]):]:
                        ax.axis('off')
                    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='upper left', ncol=2, frameon=False, bbox_to_anchor=(0.015, 0.89))
                    header(fig, '3. Time-normalised gait cycles (heel strike to heel strike, Qualisys events)', 'Each stride resampled to 0-100 % of the gait cycle; only strides where the camera covers at least 30 % are shown.')
                    fig.subplots_adjust(left=0.06, right=0.98, top=0.8, bottom=0.1, hspace=0.75, wspace=0.25)
                    footer(fig, n, a.cam); pdf.savefig(fig); plt.close(fig); n += 1

            # best two + Bland-Altman
            best = S.dropna(subset=['ICC_A1'])
            best = best[best.key != 'trunk_ap'].sort_values('ICC_A1', ascending=False).head(2)
            if len(best):
                fig, axs = plt.subplots(2, len(best), figsize=A4, squeeze=False, gridspec_kw={'height_ratios': [2, 1]})
                for j, r in enumerate(best.itertuples()):
                    c = r.key; cand = [k for k in cyc_curves if k[0] == c]
                    A_ = axs[0, j]
                    if cand:
                        k = max(cand, key=lambda k: CY[(CY.parameter == LABEL[c]) & (CY.stride == k[1])].coverage_pct.iloc[0])
                        qv, cv = cyc_curves[k]; A_.plot(pc, qv, color=QC, lw=2.4, label='Qualisys'); A_.plot(pc, cv, color=CC, lw=2, label=a.cam)
                        A_.fill_between(pc, qv, cv, where=~np.isnan(cv), color='0.6', alpha=.18, lw=0); A_.set_xlabel('% gait cycle')
                        rr = CY[(CY.parameter == LABEL[c]) & (CY.stride == k[1])].iloc[0]
                        A_.set_title(f'{LABEL[c]} - stride {k[1]}\ncycle ICC {rr.ICC_A1:.2f}, RMSE {rr.RMSE:.1f}°', loc='left', fontsize=10, fontweight='bold')
                    else:
                        A_.plot(Q.t, Q[c], color=QC, lw=2, label='Qualisys'); gap_line(A_, C.t, C[c], color=CC, lw=1.8, label=a.cam)
                        A_.set_title(LABEL[c], loc='left', fontsize=10, fontweight='bold'); A_.set_xlabel('Time (s)')
                    A_.set_ylabel('Angle (°)'); A_.grid(alpha=.25); A_.legend(fontsize=8)
                    B = axs[1, j]; ref = C['Q_' + c].values; cv = C[c].values; m = ~np.isnan(ref) & ~np.isnan(cv)
                    mean, diff = (ref[m] + cv[m]) / 2, cv[m] - ref[m]; bi, sd = diff.mean(), diff.std(ddof=1)
                    B.scatter(mean, diff, s=14, color=CC, alpha=.8)
                    for yv, ls_, lab in [(bi, '-', f'bias {bi:+.1f}'), (bi + 1.96 * sd, '--', f'+1.96SD {bi + 1.96 * sd:.1f}'), (bi - 1.96 * sd, '--', f'-1.96SD {bi - 1.96 * sd:.1f}')]:
                        B.axhline(yv, color='#334155', ls=ls_, lw=1); B.text(1.0, yv, lab, ha='right', va='bottom', transform=B.get_yaxis_transform(), fontsize=7.5)
                    B.set_title(f'Bland-Altman ({int(m.sum())} frames)', loc='left', fontsize=9); B.set_xlabel('Mean of Qualisys and camera (°)'); B.set_ylabel('Camera - Qualisys (°)'); B.grid(alpha=.25)
                header(fig, '4. Best-matching parameters', None)
                fig.subplots_adjust(left=0.07, right=0.97, top=0.86, bottom=0.08, hspace=0.45, wspace=0.22)
                footer(fig, n, a.cam); pdf.savefig(fig); plt.close(fig); n += 1

        # tables
        T = S[['parameter', 'n', 'qualisys_ROM', 'camera_ROM', 'ROM_diff', 'peak_max_diff', 'bias', 'LoA_low', 'LoA_high', 'MAE', 'RMSE', 'r', 'ICC_A1']].copy()
        T.columns = ['Parameter', 'Frames', 'ROM Q', 'ROM cam', 'ROM diff', 'Peak diff', 'Bias', 'LoA low', 'LoA high', 'MAE', 'RMSE', 'r', 'ICC']
        table_page(pdf, n, a.cam, '5. Qualisys vs camera - frame-wise agreement (degrees)',
                   'Over camera frames that overlap the Qualisys clip. Trunk angle mean-centred (constant offset reported in the CSV). ICC shaded: green >= 0.90, yellow >= 0.75, red < 0.75.',
                   T, colw=[0.2] + [0.0667] * 12, shade_col=12); n += 1
        if len(CY):
            T2 = CY[['parameter', 'stride', 'coverage_pct', 'ICC_A1', 'RMSE', 'MAE', 'bias', 'ROM_diff', 'peak_diff']].copy()
            T2.columns = ['Parameter', 'Stride', 'Coverage %', 'ICC', 'RMSE', 'MAE', 'Bias', 'ROM diff', 'Peak diff']
            table_page(pdf, n, a.cam, '6. Gait-cycle agreement per stride', None, T2, colw=[0.2, 0.14] + [0.0825] * 7, shade_col=3); n += 1
        if len(SPT):
            T3 = SPT.copy(); T3.columns = ['Parameter', 'Camera', 'Qualisys', 'Difference', '% diff']
            table_page(pdf, n, a.cam, '7. Spatiotemporal parameters and gait-event timing',
                       'Step values use camera heel strikes away from the image edge, matched to the nearest Qualisys heel strike. Distances use the pixel-to-metre scale.',
                       T3, colw=[0.4, 0.15, 0.15, 0.15, 0.15]); n += 1
        if len(CE):
            T4 = CE.copy(); T4['t'] = T4.t.round(3); T4['x_px'] = T4.x_px.round(0)
            table_page(pdf, n, a.cam, '8. Gait events: camera vs Qualisys (Zeni method)', 'at_edge = event detected with the foot near the image edge (excluded from step statistics).', T4); n += 1
    print('Wrote', pdf_path)
    print(S[['parameter', 'n', 'ROM_diff', 'bias', 'RMSE', 'ICC_A1']].round(2).to_string(index=False))


if __name__ == '__main__':
    main()
