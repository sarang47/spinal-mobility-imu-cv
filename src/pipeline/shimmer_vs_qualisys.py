#!/usr/bin/env python3
"""
shimmer_vs_qualisys.py
--------------------------------------------------------------------------
Shimmer3 IMUs (T2 = 0802, T12 = 4B38, sacrum = D201) vs Qualisys for one 5MWT trial.

  1. reads the Shimmer Consensys CSV exports (timestamps may be 'null'; the sample index at
     102.4 Hz is used), writes a clean CSV per sensor and the part aligned to the Qualisys trial;
  2. optional sync check: cross-correlates IMU acceleration with marker acceleration;
  3. sensor-to-segment calibration (Wahba/SVD fit of gyro + WR-accelerometer to the marker
     segment frames), orientation by gyro integration from the marker pose at the clip start;
  4. trunk/lumbar/pelvis metrics: lateral sway T2 and T12, AP trunk angle, pelvic obliquity/tilt,
     lumbar sagittal angle (T12 relative to sacrum), angular velocities, SPARC smoothness,
     harmonic ratios; steps from the sacrum sensor (cadence, step time, inverted-pendulum
     step length x1.25, speed);
  5. agreement with Qualisys (bias, LoA, MAE, RMSE, r, ICC(A,1), ROM/peak difference),
     optional three-way comparison with camera results, CSV tables and a PDF report.

Run (Windows), e.g.:
  py shimmer_vs_qualisys.py --tsv 5MWT.tsv --shimmer-dir C:\\...\\Shimmer_Sensor_Data --out IMU_vs_qualisys ^
     --camera-dirs Cam1_from_video\\report Cam2_from_video\\report Cam3_from_video\\report

Needs gait_camera_vs_qualisys.py in the same folder (shared Qualisys code and statistics).
"""
import argparse, glob, json, os, sys, textwrap
import numpy as np, pandas as pd
from scipy.signal import butter, filtfilt, find_peaks
from scipy.spatial.transform import Rotation as Rot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gait_camera_vs_qualisys import icc_a1, agreement, read_qualisys, qualisys_kinematics   # noqa: E402

FS = 102.4
# sample index (0 = first data row of the Shimmer CSV) at Qualisys time 0, 5MWT trial 2, 12 Nov session
DEFAULT_ANCHORS = {'0802': 307364.29, '4B38': 302073.29, 'D201': 303997.29}
SITE = {'0802': 'T2', '4B38': 'T12', 'D201': 'Sacrum'}
QC, IC, CC = '#ea580c', '#2563eb', '#16a34a'
A4 = (11.69, 8.27)


# ----------------------------------------------------------------------------- Shimmer
def find_shimmer_files(folder):
    found = {}
    for dev in SITE:
        c = [f for f in glob.glob(os.path.join(folder, '**', f'*{dev}*.csv'), recursive=True)
             if '_clean' not in f and '_aligned' not in f]
        if c:
            found[dev] = sorted(c, key=os.path.getsize)[-1]
    return found


def read_shimmer(path):
    with open(path, encoding='utf-8', errors='replace') as f:
        first = f.readline()
    skip = 1 if first.lower().startswith('"sep=') or first.lower().startswith('sep=') else 0
    hdr = pd.read_csv(path, skiprows=skip, nrows=0).columns
    want = {}
    for c in hdr:
        cc = c.upper()
        for key, pat in [('ax', 'ACCEL_WR_X'), ('ay', 'ACCEL_WR_Y'), ('az', 'ACCEL_WR_Z'),
                         ('lx', 'ACCEL_LN_X'), ('ly', 'ACCEL_LN_Y'), ('lz', 'ACCEL_LN_Z'),
                         ('gx', 'GYRO_X'), ('gy', 'GYRO_Y'), ('gz', 'GYRO_Z')]:
            if pat in cc and cc.endswith('_CAL'):
                want[key] = c
    if not all(k in want for k in ('gx', 'gy', 'gz')):
        sys.exit(f'{path}: gyroscope columns not found')
    d = pd.read_csv(path, skiprows=[i for i in range(skip)] + [skip + 1], usecols=list(want.values()),
                    dtype=np.float64, na_values=['null'])
    d = d.rename(columns={v: k for k, v in want.items()})
    G = np.radians(d[['gx', 'gy', 'gz']].values)
    A_wr = d[['ax', 'ay', 'az']].values if all(k in d for k in ('ax', 'ay', 'az')) else None
    A_ln = d[['lx', 'ly', 'lz']].values if all(k in d for k in ('lx', 'ly', 'lz')) else None
    return d, G, A_wr, A_ln


def rest_bias(G, A, search_s=(60, 2700), win_s=10):
    """gyro bias = median of the quietest 10 s window (devices still), and accel magnitude there."""
    w = int(win_s * FS); lo = int(search_s[0] * FS); hi = min(len(G) - w, int(search_s[1] * FS))
    best, bi = np.inf, lo
    for i in range(lo, hi, w // 2):
        s = np.linalg.norm(G[i:i + w], axis=1).std()
        if s < best:
            best, bi = s, i
    g = np.median(G[bi:bi + w], 0)
    am = np.linalg.norm(A[bi:bi + w], axis=1).mean() if A is not None else np.nan
    return g, am, bi / FS


# ----------------------------------------------------------------------------- Qualisys segments
def marker_frames(q, fs_q):
    b, a = butter(4, 6 / (fs_q / 2))
    raw = lambda m: q[[m + ' X', m + ' Y', m + ' Z']].values / 1000.0
    F = lambda x: filtfilt(b, a, pd.DataFrame(x).interpolate(limit_direction='both').values, axis=0)
    P = lambda m: F(raw(m))
    sx = np.sign(np.nanmean(np.diff(q['WaistBack X'].interpolate().values))) or 1.0
    S = np.diag([sx, sx, 1.0])          # express everything with walking = +X, left = +Y
    RA, PS = P('WaistRFront') @ S, P('WaistBack') @ S; LAr = raw('WaistLFront') @ S; valid = ~np.isnan(LAr[:, 0])
    x = RA - PS; x[:, 2] = 0; x /= np.linalg.norm(x, axis=1, keepdims=True)
    z = np.tile([0, 0, 1.0], (len(x), 1)); Fr = np.stack([x, np.cross(z, x), z], 2)
    loc = np.einsum('nji,nj->ni', Fr, LAr - PS)[valid].mean(0)
    LA = F(np.where(valid[:, None], LAr, PS + np.einsum('nij,j->ni', Fr, loc))); mid = (LA + RA) / 2

    def frame_from(zv, yh):
        zz = zv / np.linalg.norm(zv, axis=1, keepdims=True); xx = np.cross(yh, zz); xx /= np.linalg.norm(xx, axis=1, keepdims=True)
        return np.stack([xx, np.cross(zz, xx), zz], 2)
    yp = LA - RA; Rp = frame_from(np.cross(mid - PS, yp), yp)
    T2, T12 = P('SpineThoracic2') @ S, P('SpineThoracic12') @ S
    Rt = frame_from(T2 - T12, P('LShoulderTop') @ S - P('RShoulderTop') @ S)
    acc = {}
    for nm, X in [('T2', T2), ('T12', T12), ('Sacrum', PS)]:
        A_ = np.gradient(np.gradient(X, 1 / fs_q, axis=0), 1 / fs_q, axis=0); A_[:, 2] += 9.81; acc[nm] = A_
    W = np.linalg.norm(LA - RA, axis=1)
    leg = float(np.mean(mid[:, 2] - 0.30 * W - 0.0109))     # Harrington hip-centre height = leg length
    return dict(Rp=Rp, Rt=Rt, valid=valid, acc=acc, leg=leg, sx=sx, T2=T2, T12=T12, PS=PS)


def body_omega(R, fs_q):
    dR = np.gradient(R, 1 / fs_q, axis=0); W = np.einsum('nji,njk->nik', R, dR)
    return np.stack([W[:, 2, 1], W[:, 0, 2], W[:, 1, 0]], 1)        # rad/s, segment frame


def wahba(X, Y):    # rotation C with Y ~ C @ X
    U, _, Vt = np.linalg.svd(Y.T @ X); D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]); return U @ D @ Vt


def rel_flex(Ra, Rb):   # flexion of b relative to a about a's medio-lateral axis
    return Rot.from_matrix(np.einsum('nji,njk->nik', Ra, Rb)).as_euler('YXZ', degrees=True)[:, 0]


def sparc(v, f, fc=10.0, th=0.05, pad=4):
    N = len(v); nfft = int(2 ** (np.ceil(np.log2(N)) + pad)); fr = np.arange(nfft) / nfft * f
    M = np.abs(np.fft.fft(v, nfft)); M /= M.max(); sel = fr <= fc; fr, M = fr[sel], M[sel]
    idx = np.where(M >= th)[0]; fr, M = fr[:idx[-1] + 1], M[:idx[-1] + 1]
    return -np.sum(np.sqrt((np.diff(fr) / (fr[-1] - fr[0])) ** 2 + np.diff(M) ** 2))


def harmonic_ratios(acc, t0, t1, t):
    """acc in lab frame (X AP, Y ML, Z V) over one stride t0-t1 -> (HR AP, HR V, HR ML)"""
    m = (t >= t0) & (t <= t1)
    def hr(x):
        X = np.abs(np.fft.rfft(x - x.mean()))[1:21]; return X[1::2].sum(), X[0::2].sum()
    ap, v, ml = hr(acc[m, 0]), hr(acc[m, 2]), hr(acc[m, 1])
    return ap[0] / ap[1], v[0] / v[1], ml[1] / ml[0]


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tsv', required=True, help='Qualisys TSV of the trial')
    ap.add_argument('--shimmer-dir', required=True, help='folder with the Shimmer CSV exports (0802, 4B38, D201)')
    ap.add_argument('--anchor', nargs=3, type=float, metavar=('S0802', 'S4B38', 'SD201'),
                    help='Shimmer sample index at Qualisys time 0 for 0802 4B38 D201 (default: 5MWT trial 2 values)')
    ap.add_argument('--no-sync-refine', dest='apply_sync_check', action='store_false',
                    help='do NOT apply the 1-ms acceleration cross-correlation refinement of the anchors (applied by default)')
    ap.add_argument('--apply-sync-check', action='store_true', help=argparse.SUPPRESS)
    ap.set_defaults(apply_sync_check=True)
    ap.add_argument('--bout', nargs=2, type=float, default=[1.4, 8.6], help='whole 5MWT walking bout, Qualisys time (s)')
    ap.add_argument('--camera-dirs', nargs='*', default=[], help='camera report folders (with <cam>_angles.csv) for the 3-way comparison')
    ap.add_argument('--out', default='IMU_vs_qualisys')
    ap.add_argument('--static', default=None, help='static-trial TSV with KneeIn markers')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    anchors = dict(zip(['0802', '4B38', 'D201'], a.anchor)) if a.anchor else dict(DEFAULT_ANCHORS)

    # --- Qualisys
    q, fq, _ = read_qualisys(a.tsv)
    core = ['WaistBack', 'WaistRFront', 'SpineThoracic2', 'SpineThoracic12']
    okc = np.all([q[m + ' X'].notna().values for m in core], axis=0)
    if not okc.any():
        sys.exit('Pelvis/trunk markers never tracked together in ' + a.tsv)
    i0, i1 = np.where(okc)[0][[0, -1]]
    if i0 > 0 or i1 < len(q) - 1:
        print(f'Qualisys: using tracked frames {int(q.Frame.iloc[i0])}-{int(q.Frame.iloc[i1])} '
              f'({q.Time.iloc[i0]:.2f}-{q.Time.iloc[i1]:.2f} s) of {len(q)}')
    q = q.iloc[i0:i1 + 1].reset_index(drop=True)
    Q, QE, q_speed, _ = qualisys_kinematics(q, fq, a.static)
    tq = q['Time'].values
    M = marker_frames(q, fq)
    Rp, Rt, valid = M['Rp'], M['Rt'], M['valid']
    print(f'Qualisys: {len(tq)} frames, {tq[0]:.2f}-{tq[-1]:.2f} s at {fq:.0f} Hz; speed {q_speed:.2f} m/s')

    # --- Shimmer files
    files = find_shimmer_files(a.shimmer_dir)
    missing = [d for d in SITE if d not in files]
    if missing:
        sys.exit('Shimmer files not found for: ' + ', '.join(missing) + ' in ' + a.shimmer_dir)
    bs, as_ = butter(4, 6 / (FS / 2))
    dev = {}
    log = []
    for d, path in files.items():
        print(f'Reading {d} ({SITE[d]}): {path}')
        raw, G, Awr, Aln = read_shimmer(path)
        bias, amag, tb = rest_bias(G, Awr)
        lnmag = rest_bias(G, Aln)[1] if Aln is not None else np.nan
        A = Awr
        acc_note = f'WR accel |a| at rest {amag:.2f} m/s2, LN {lnmag:.2f} m/s2'
        if not (9.3 < amag < 10.8) and Aln is not None and 9.3 < lnmag < 10.8:
            A = Aln; acc_note += ' -> using LN'
        elif not (9.3 < amag < 10.8):
            acc_note += ' -> WR accelerometer looks miscalibrated; gyro-only calibration used'
            A = None
        print(f'  {len(G)} samples ({len(G) / FS / 60:.1f} min), gyro bias {np.round(np.degrees(bias), 2)} deg/s at {tb / 60:.1f} min; {acc_note}')
        clean = raw.copy(); clean.insert(0, 'sample_index', np.arange(len(raw))); clean.insert(1, 'time_s', np.arange(len(raw)) / FS)
        clean.to_csv(os.path.join(a.out, f'shimmer3_{d}_clean.csv'), index=False, float_format='%.6g')
        dev[d] = dict(G=filtfilt(bs, as_, G, axis=0), A=None if A is None else filtfilt(bs, as_, A, axis=0), Graw=G, bias=bias, n=len(G))
        log.append((d, SITE[d], os.path.basename(path), len(G), acc_note))

    # --- sync check (cross-correlation of |a| IMU vs marker, +-1 s)
    sync_rows = []
    for d, site in SITE.items():
        if dev[d]['A'] is None:
            continue
        qa = np.linalg.norm(M['acc'][site], axis=1); qa = qa - qa.mean()
        ia_all = np.linalg.norm(dev[d]['A'], axis=1); best = (-1, 0.0)
        for grid in (np.arange(-1.0, 1.0001, 0.01), None):       # coarse 10 ms, then fine 1 ms around the best
            if grid is None:
                grid = np.arange(best[1] - 0.02, best[1] + 0.02001, 0.001)
            for lag in grid:
                ia = np.interp(anchors[d] + (tq + lag) * FS, np.arange(len(ia_all)), ia_all); ia = ia - ia.mean()
                r = np.corrcoef(qa[10:-10], ia[10:-10])[0, 1]
                if r > best[0]:
                    best = (r, lag)
        sync_rows.append(dict(device=d, site=site, anchor=anchors[d], best_lag_s=best[1], r=best[0]))
        apply_ = a.apply_sync_check and best[0] > 0.9 and abs(best[1]) <= 0.1
        print(f'  sync check {d}: best lag {best[1] * 1000:+.0f} ms (r {best[0]:.3f})' + ('  applied' if apply_ else '  not applied'))
        if apply_:
            anchors[d] += best[1] * FS
    pd.DataFrame(sync_rows).to_csv(os.path.join(a.out, 'sync_check.csv'), index=False)

    # --- aligned exports (bout -2 s .. +2 s)
    for d in SITE:
        i0 = int(anchors[d] + (a.bout[0] - 2) * FS); i1 = int(anchors[d] + (a.bout[1] + 2) * FS)
        c = pd.read_csv(os.path.join(a.out, f'shimmer3_{d}_clean.csv'), skiprows=range(1, i0 + 1), nrows=i1 - i0)
        c.insert(2, 'qualisys_time_s', (c.sample_index - anchors[d]) / FS)
        c.to_csv(os.path.join(a.out, f'shimmer3_{d}_aligned_5MWT.csv'), index=False, float_format='%.6g')

    # --- orientation
    wq_t, wq_p = body_omega(Rt, fq), body_omega(Rp, fq)

    def imu(d, Rseg, mask, site):
        G, A = dev[d]['G'], dev[d]['A']; bias = dev[d]['bias']; n = np.arange(dev[d]['n'])
        gq = np.stack([np.interp(anchors[d] + tq * FS, n, G[:, i]) for i in range(3)], 1) - bias
        wb = body_omega(Rseg, fq)
        if A is not None:
            aq = np.stack([np.interp(anchors[d] + tq * FS, n, A[:, i]) for i in range(3)], 1)
            ab = np.einsum('nji,nj->ni', Rseg, M['acc'][site]); sc = np.abs(ab).mean() / np.abs(wb).mean()
            C = wahba(np.vstack([ab[mask], wb[mask] * sc]), np.vstack([aq[mask], gq[mask] * sc]))
        else:
            C = wahba(wb[mask], gq[mask])
        i0 = int(round(anchors[d] + tq[0] * FS)); lo = int(anchors[d] + a.bout[0] * FS); hi = int(anchors[d] + a.bout[1] * FS)
        R0 = Rot.from_matrix(Rseg[0] @ C.T); Rs = {i0: R0}; R = R0
        for k in range(i0, hi):
            R = R * Rot.from_rotvec((G[k] - bias) / FS); Rs[k + 1] = R
        R = R0
        for k in range(i0, lo, -1):
            R = R * Rot.from_rotvec(-(G[k - 1] - bias) / FS); Rs[k - 1] = R
        idx = np.arange(lo, hi + 1); Rm = np.array([Rs[k].as_matrix() for k in idx])
        Rseg_i = np.einsum('nij,jk->nik', Rm, C)
        w_body = np.degrees(np.einsum('ij,nj->ni', C.T, G[idx] - bias))
        a_lab = np.einsum('nij,nj->ni', Rm, A[idx]) if A is not None else None
        return (idx - anchors[d]) / FS, Rseg_i, w_body, a_lab, C

    t12 = imu('4B38', Rt, np.ones(len(tq), bool), 'T12')
    t2 = imu('0802', Rt, np.ones(len(tq), bool), 'T2')
    sac = imu('D201', Rp, valid, 'Sacrum')
    n = min(len(t12[0]), len(t2[0]), len(sac[0])); ti = t12[0][:n]

    def detr(x):     # remove linear gyro drift estimated inside the Qualisys window
        m = (ti >= tq[0]) & (ti <= tq[-1]); p = np.polyfit(ti[m], x[m], 1); return x - np.polyval(p, ti) + np.polyval(p, ti[m]).mean()

    def lat_ap(R):
        up = R[:, :, 2]; return np.degrees(np.arctan2(up[:, 1], up[:, 2])), np.degrees(np.arctan2(up[:, 0], up[:, 2]))
    I = {'t': ti}
    for nm, R in [('T2', t2[1][:n]), ('T12', t12[1][:n])]:
        lat, apv = lat_ap(R); I[f'{nm}_lateral'] = detr(lat); I[f'{nm}_ap'] = detr(apv)
    I['pelvis_obliquity'] = detr(np.degrees(np.arcsin(sac[1][:n, 2, 1])))
    I['pelvis_tilt'] = detr(-np.degrees(np.arcsin(sac[1][:n, 2, 0])))
    I['lumbar_flex'] = detr(rel_flex(sac[1][:n], t12[1][:n]))
    for k in ['T2_lateral', 'T12_lateral', 'T12_ap', 'pelvis_obliquity', 'pelvis_tilt', 'lumbar_flex']:
        I[k + '_vel'] = np.gradient(I[k], 1 / FS)
    for nm, w in [('T2', t2[2]), ('T12', t12[2]), ('sacrum', sac[2])]:
        for i, ax_ in enumerate('xyz'):
            I[f'{nm}_w{ax_}'] = w[:n, i]
    I = pd.DataFrame(I)

    Qd = {'t': tq}
    lat, apv = lat_ap(Rt); Qd['T2_lateral'] = lat; Qd['T2_ap'] = apv; Qd['trunk_T12T2_ap'] = apv
    # T12 sensor: compare with the local spine direction at T12 = mean inclination of the sacrum->T12 and T12->T2 lines
    vt, vl = M['T2'] - M['T12'], M['T12'] - M['PS']
    lat_v = lambda v: np.degrees(np.arctan2(v[:, 1], v[:, 2])); ap_v = lambda v: np.degrees(np.arctan2(v[:, 0], v[:, 2]))
    Qd['T12_lateral'] = (lat_v(vt) + lat_v(vl)) / 2; Qd['T12_ap'] = (ap_v(vt) + ap_v(vl)) / 2
    Qd['pelvis_obliquity'] = np.where(valid, np.degrees(np.arcsin(Rp[:, 2, 1])), np.nan)
    Qd['pelvis_tilt'] = -np.degrees(np.arcsin(Rp[:, 2, 0])); Qd['lumbar_flex'] = rel_flex(Rp, Rt)
    for k in ['T2_lateral', 'T12_lateral', 'T12_ap', 'pelvis_obliquity', 'pelvis_tilt', 'lumbar_flex']:
        Qd[k + '_vel'] = np.gradient(Qd[k], 1 / fq)
    for i, ax_ in enumerate('xyz'):
        Qd[f'thorax_w{ax_}'] = np.degrees(wq_t[:, i]); Qd[f'pelvis_w{ax_}'] = np.degrees(wq_p[:, i])
    Qd = pd.DataFrame(Qd)
    Qd.to_csv(os.path.join(a.out, 'qualisys_trunk_pelvis.csv'), index=False)
    I.to_csv(os.path.join(a.out, 'imu_trunk_pelvis.csv'), index=False)

    # --- frame-wise agreement (Qualisys window, edges trimmed); angles mean-centred
    SIG = [('T2_lateral', 'Lateral trunk sway, T2 IMU (°)', True), ('T12_lateral', 'Lateral trunk sway, T12 IMU vs spine at T12 (°)', True),
           ('T12_ap', 'AP trunk angle, T12 IMU vs spine at T12 (°)', True), ('pelvis_obliquity', 'Pelvic obliquity, sacrum IMU (°)', True),
           ('pelvis_tilt', 'Pelvic tilt, sacrum IMU (°)', True), ('lumbar_flex', 'Lumbar sagittal angle T12-S (°)', True),
           ('T2_lateral_vel', 'Lateral sway velocity T2 (°/s)', False), ('T12_lateral_vel', 'Lateral sway velocity T12 (°/s)', False),
           ('T12_ap_vel', 'AP trunk angular velocity T12 (°/s)', False), ('pelvis_obliquity_vel', 'Pelvic obliquity velocity (°/s)', False),
           ('lumbar_flex_vel', 'Lumbar flex/ext angular velocity (°/s)', False)]
    e = slice(10, -10); te = tq[e]; rows = []; curves = {}
    for k, lab, centre in SIG:
        qv = Qd[k].values[e]; iv = np.interp(te, I.t, I[k])
        if centre:
            m = ~np.isnan(qv); qv = qv - np.nanmean(qv); iv = iv - iv[m].mean()
        s = agreement(qv, iv); s.update(parameter=lab, key=k); rows.append(s); curves[k] = (te, qv, iv)
    S = pd.DataFrame(rows).rename(columns={'camera_ROM': 'imu_ROM'})
    S = S[['parameter', 'n', 'qualisys_ROM', 'imu_ROM', 'ROM_diff', 'peak_max_diff', 'bias', 'LoA_low', 'LoA_high', 'MAE', 'RMSE', 'r', 'ICC_A1', 'key']]
    S.to_csv(os.path.join(a.out, 'imu_framewise_agreement.csv'), index=False)

    # --- steps from sacrum IMU
    Gd = dev['D201']; A = Gd['A'] if Gd['A'] is not None else None
    steps = pd.DataFrame()
    if A is not None:
        am = np.linalg.norm(A, axis=1); c = int(anchors['D201'])
        s0, s1 = c + int((a.bout[0] - 1) * FS), c + int((a.bout[1] + 1) * FS)
        pk, _ = find_peaks(am[s0:s1], height=np.median(am[s0:s1]), distance=int(0.35 * FS)); pk = pk + s0
        tpk = (pk - anchors['D201']) / FS
        gdir = A[s0:s1].mean(0); gdir /= np.linalg.norm(gdir); av = A @ gdir - np.linalg.norm(A[s0:s1].mean(0))
        bh, ah = butter(2, 0.3 / (FS / 2), 'high'); bl, al = butter(4, 8 / (FS / 2))
        vel = filtfilt(bh, ah, np.cumsum(filtfilt(bh, ah, filtfilt(bl, al, av))) / FS)
        pos = filtfilt(bh, ah, np.cumsum(vel) / FS)
        st = []
        for i in range(len(pk) - 1):
            h = np.ptp(pos[pk[i]:pk[i + 1]]); sl = 1.25 * 2 * np.sqrt(max(2 * M['leg'] * h - h * h, 0))
            st.append(dict(t0=tpk[i], t1=tpk[i + 1], step_time=tpk[i + 1] - tpk[i], com_excursion_m=h, step_length=sl))
        steps = pd.DataFrame(st)
        steps = steps[(steps.t0 >= a.bout[0]) & (steps.t1 <= a.bout[1])]
        steps['speed'] = steps.step_length / steps.step_time
    steps.to_csv(os.path.join(a.out, 'imu_steps.csv'), index=False)

    # Qualisys steps (heel strikes) for comparison
    qhs = QE[QE.event == 'HS'].sort_values('t').reset_index(drop=True); qst = []
    for i in range(len(qhs) - 1):
        if qhs.side[i] != qhs.side[i + 1]:
            qst.append(dict(t0=qhs.t[i], t1=qhs.t[i + 1], step_time=qhs.t[i + 1] - qhs.t[i], step_length=abs(qhs.pos_m[i + 1] - qhs.pos_m[i])))
    qst = pd.DataFrame(qst)
    sp = []
    if len(qst) and len(steps):
        win = steps[(steps.t0 >= tq[0] - 0.2) & (steps.t1 <= tq[-1] + 0.2)]
        for nm, col in [('Step time (s)', 'step_time'), ('Step length (m)', 'step_length')]:
            sp.append((nm, win[col].mean(), qst[col].mean(), steps[col].mean()))
        sp.append(('Cadence (steps/min)', 60 / win.step_time.mean(), 60 / qst.step_time.mean(), 60 / steps.step_time.mean()))
        sp.append(('Gait speed (m/s)', win.step_length.mean() / win.step_time.mean(), q_speed, steps.step_length.mean() / steps.step_time.mean()))
        # event timing: IMU acceleration peaks vs nearest Qualisys heel strike
        lags = [(t - qhs.t.values[np.abs(qhs.t.values - t).argmin()]) * 1000 for t in win.t0]
        lags = [l for l in lags if abs(l) < 250]
        if lags:
            sp.append(('Step event vs Qualisys heel strike (ms)', float(np.mean(lags)), 0.0, np.nan))
    SPT = pd.DataFrame(sp, columns=['parameter', 'imu_in_qualisys_window', 'qualisys', 'imu_whole_5MWT'])
    if len(SPT):
        SPT['difference'] = SPT.imu_in_qualisys_window - SPT.qualisys
        SPT['pct_diff'] = 100 * SPT.difference / SPT.qualisys.replace(0, np.nan)
    SPT.to_csv(os.path.join(a.out, 'imu_spatiotemporal.csv'), index=False)

    # --- per-stride trunk metrics (Qualisys vs IMU) + IMU-only whole 5MWT
    def stride_metrics(t, D, wT12, wT2, wS, accT12, accS, f, t0, t1):
        m = (t >= t0) & (t <= t1); r = {}
        r['Lumbar sagittal ROM (°)'] = np.ptp(D['lumbar_flex'][m])
        r['Lumbar flex/ext ang. vel. peak (°/s)'] = np.abs(D['lumbar_flex_vel'][m]).max()
        r['Lateral sway ROM T2 (°)'] = np.ptp(D['T2_lateral'][m]); r['Lateral sway ROM T12 (°)'] = np.ptp(D['T12_lateral'][m])
        r['Lateral sway velocity peak T2 (°/s)'] = np.abs(D['T2_lateral_vel'][m]).max()
        r['AP trunk ROM T12 (°)'] = np.ptp(D['T12_ap'][m])
        r['Pelvic obliquity ROM (°)'] = np.nanmax(D['pelvis_obliquity'][m]) - np.nanmin(D['pelvis_obliquity'][m])
        r['Pelvic tilt ROM (°)'] = np.ptp(D['pelvis_tilt'][m])
        for nm, w in [('T12', wT12), ('T2', wT2), ('Sacrum', wS)]:
            r[f'{nm} SPARC of |ω| (smoothness)'] = sparc(np.linalg.norm(w[m], axis=1), f)
        for nm, w in [('T12', wT12)]:
            for i, pl in enumerate(['frontal', 'sagittal', 'axial']):
                r[f'{nm} {pl} ang. vel. RMS (°/s)'] = np.sqrt(np.mean(w[m, i] ** 2))
        for nm, acc in [('T12', accT12), ('Sacrum', accS)]:
            if acc is not None:
                h = harmonic_ratios(acc, t0, t1, t)
                for j, pl in enumerate(['AP', 'V', 'ML']):
                    r[f'{nm} harmonic ratio {pl}'] = h[j]
        return r
    Qw_t = Qd[['thorax_wx', 'thorax_wy', 'thorax_wz']].values; Qw_p = Qd[['pelvis_wx', 'pelvis_wy', 'pelvis_wz']].values
    Iw12 = I[['T12_wx', 'T12_wy', 'T12_wz']].values; Iw2 = I[['T2_wx', 'T2_wy', 'T2_wz']].values; IwS = I[['sacrum_wx', 'sacrum_wy', 'sacrum_wz']].values
    Qdd = {k: Qd[k].values for k in Qd}; Idd = {k: I[k].values for k in I}
    ai12 = t12[3][:n] if t12[3] is not None else None; aiS = sac[3][:n] if sac[3] is not None else None
    # Qualisys strides (same-side heel strikes)
    strides = []
    for s in 'LR':
        h = QE[(QE.side == s) & (QE.event == 'HS')].t.values
        strides += [(f'{s} {h[i]:.2f}-{h[i + 1]:.2f}', h[i], h[i + 1]) for i in range(len(h) - 1)]
    pr = []
    for nm, t0, t1 in strides:
        mq = stride_metrics(tq, Qdd, Qw_t, Qw_t, Qw_p, M['acc']['T12'], M['acc']['Sacrum'], fq, t0, t1)
        mi = stride_metrics(I.t.values, Idd, Iw12, Iw2, IwS, ai12, aiS, FS, t0, t1)
        for p in mq:
            if p in mi:
                pr.append(dict(stride=nm, parameter=p, qualisys=mq[p], imu=mi[p]))
    PR = pd.DataFrame(pr); PR.to_csv(os.path.join(a.out, 'trunk_metrics_per_stride.csv'), index=False)
    ST = []
    if len(PR):
        for p, g in PR.groupby('parameter', sort=False):
            d = g.imu - g.qualisys
            ST.append(dict(parameter=p, strides=len(g), qualisys_mean=g.qualisys.mean(), imu_mean=g.imu.mean(), bias=d.mean(),
                           MAE=d.abs().mean(), RMSE=np.sqrt((d ** 2).mean()), pct_error=100 * d.abs().mean() / abs(g.qualisys.mean()),
                           ICC_A1=icc_a1(g.qualisys.values, g.imu.values) if len(g) >= 3 else np.nan))
    ST = pd.DataFrame(ST)
    # IMU whole bout (2-step strides from sacrum peaks)
    if len(steps):
        pk_t = np.r_[steps.t0.values, steps.t1.values[-1:]]
        full = [stride_metrics(I.t.values, Idd, Iw12, Iw2, IwS, ai12, aiS, FS, pk_t[i], pk_t[i + 2]) for i in range(len(pk_t) - 2)]
        FULL = pd.DataFrame(full)
        if len(ST):
            ST['imu_whole_5MWT_mean'] = ST.parameter.map(FULL.mean()); ST['imu_whole_5MWT_sd'] = ST.parameter.map(FULL.std())
        FULL.to_csv(os.path.join(a.out, 'imu_whole_5MWT_strides.csv'), index=False)
    ST.to_csv(os.path.join(a.out, 'trunk_metrics_agreement.csv'), index=False)

    # --- three-way with cameras (trunk AP angle + velocity, step time/cadence)
    cams = []
    for cd in a.camera_dirs:
        f = glob.glob(os.path.join(cd, '*_angles.csv'))
        if f:
            c = pd.read_csv(f[0]); name = os.path.basename(f[0]).replace('_angles.csv', '')
            spf = glob.glob(os.path.join(cd, '*_spatiotemporal.csv'))
            cams.append((name, c, pd.read_csv(spf[0]) if spf else None))
    three = []
    for name, c, csp in cams:
        m = (c.t >= tq[10]) & (c.t <= tq[-10]) & c.trunk_ap.notna()
        if m.sum() < 5:
            three.append(dict(camera=name, parameter='AP trunk angle (°, mean-centred)', note='no overlap')); continue
        ct = c.t[m].values; cv = c.trunk_ap[m].values; cv = cv - cv.mean()
        qv = np.interp(ct, tq, Qd.trunk_T12T2_ap); qv = qv - qv.mean(); iv = np.interp(ct, I.t, I.T12_ap); iv = iv - iv.mean()
        for pair, x, y in [('Qualisys vs camera', qv, cv), ('Qualisys vs IMU', qv, iv), ('Camera vs IMU', cv, iv)]:
            s = agreement(x, y); three.append(dict(camera=name, parameter='AP trunk angle (°, mean-centred)', pair=pair, n=s['n'],
                                                  RMSE=s.get('RMSE'), MAE=s.get('MAE'), r=s.get('r'), ICC_A1=s.get('ICC_A1')))
    TH = pd.DataFrame(three); TH.to_csv(os.path.join(a.out, 'three_way_trunk.csv'), index=False)

    # ------------------------------------------------------------------ PDF
    pdf_path = os.path.join(a.out, 'IMU_vs_Qualisys_report.pdf'); page = [1]

    def foot(fig):
        fig.text(0.5, 0.015, f'Shimmer3 IMU vs Qualisys{" vs camera" if cams else ""}  -  page {page[0]}', ha='center', fontsize=7, color='0.45')
        page[0] += 1

    def head(fig, title, sub=None):
        fig.suptitle(title, x=0.02, ha='left', y=0.975, fontsize=13, fontweight='bold')
        if sub:
            fig.text(0.02, 0.935, textwrap.fill(sub, 190), fontsize=8.5, color='0.35', va='top')

    def table(pdf, title, sub, df, shade=None, colw=None):
        fig = plt.figure(figsize=A4); head(fig, title, sub); ax = fig.add_axes([0.02, 0.05, 0.96, 0.85]); ax.axis('off')
        cells = [['' if (isinstance(v, float) and np.isnan(v)) else ((f'{v:.3g}' if abs(v) > 1e-9 else '0') if isinstance(v, (float, np.floating)) else str(v)) for v in r]
                 for r in df.itertuples(index=False)]
        tb = ax.table(cellText=cells, colLabels=list(df.columns), loc='upper center', cellLoc='center', colWidths=colw)
        tb.auto_set_font_size(False); tb.set_fontsize(7.5); tb.scale(1, 1.25)
        for (r, cc), cell in tb.get_celld().items():
            if r == 0:
                cell.set_facecolor('#f3f3f3'); cell.set_text_props(fontweight='bold')
            elif shade is not None and cc == shade:
                try:
                    v = float(cells[r - 1][cc]); cell.set_facecolor('#dcfce7' if v >= 0.9 else '#fef9c3' if v >= 0.75 else '#fee2e2')
                except ValueError:
                    pass
        foot(fig); pdf.savefig(fig); plt.close(fig)

    with PdfPages(pdf_path) as pdf:
        fig = plt.figure(figsize=A4)
        fig.text(0.05, 0.9, 'Shimmer3 IMU vs Qualisys - 5MWT', fontsize=20, fontweight='bold')
        fig.text(0.05, 0.86, os.path.basename(a.tsv), fontsize=10, color='0.35'); y = 0.8
        for d, site, fn, nsamp, note in log:
            fig.text(0.05, y, f'{d} ({site})', fontsize=10, fontweight='bold'); fig.text(0.2, y, f'{fn}: {nsamp} samples at {FS} Hz; {note}; '
                     f'anchor sample {anchors[d]:.1f} at Qualisys t=0', fontsize=9); y -= 0.04
        if sync_rows:
            fig.text(0.05, y, 'Sync check', fontsize=10, fontweight='bold')
            fig.text(0.2, y, '; '.join(f'{r["device"]} {r["best_lag_s"] * 1000:+.0f} ms (r {r["r"]:.2f})' for r in sync_rows) +
                     (' - applied' if a.apply_sync_check else ' - not applied (use --apply-sync-check)'), fontsize=9); y -= 0.04
        good = S.dropna(subset=['ICC_A1']).sort_values('ICC_A1')
        ax = fig.add_axes([0.32, 0.07, 0.6, y - 0.12]); ax.barh(good.parameter, good.ICC_A1, color=IC)
        for i, v in enumerate(good.ICC_A1):
            ax.text(max(v, 0) + 0.01, i, f'{v:.2f}', va='center', fontsize=8)
        for xv in (0.5, 0.75, 0.9):
            ax.axvline(xv, color='0.6', ls=':', lw=.8)
        ax.set_xlim(min(0, good.ICC_A1.min() - 0.05), 1); ax.tick_params(labelsize=8)
        ax.set_title('Frame-wise agreement with Qualisys, ICC(A,1)', loc='left', fontsize=10, fontweight='bold')
        foot(fig); pdf.savefig(fig); plt.close(fig)

        for group, title in [(SIG[:6], '1. Trunk, lumbar and pelvis angles (mean-centred)'), (SIG[6:], '2. Angular velocities')]:
            fig, axs = plt.subplots(3, 2, figsize=A4); axs = axs.ravel()
            for ax, (k, lab, _) in zip(axs, group):
                tt, qv, iv = curves[k]; s = S[S.key == k].iloc[0]
                ax.plot(tt, qv, color=QC, lw=2, label='Qualisys'); ax.plot(tt, iv, color=IC, lw=1.6, label='Shimmer IMU')
                ax.set_title(lab, loc='left', fontsize=9, fontweight='bold'); ax.grid(alpha=.25); ax.tick_params(labelsize=7)
                ax.text(0.01, -0.3, f'ICC {s.ICC_A1:.2f} | RMSE {s.RMSE:.2f} | bias {s.bias:+.2f} | ROM diff {s.ROM_diff:+.2f}', transform=ax.transAxes, fontsize=7.5, color='0.25')
            for ax in axs[len(group):]:
                ax.axis('off')
            h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='upper left', ncol=2, frameon=False, bbox_to_anchor=(0.015, 0.92))
            head(fig, title); fig.subplots_adjust(left=0.06, right=0.98, top=0.85, bottom=0.1, hspace=0.8, wspace=0.18)
            foot(fig); pdf.savefig(fig); plt.close(fig)

        best = S.dropna(subset=['ICC_A1']).sort_values('ICC_A1', ascending=False).head(2)
        fig, axs = plt.subplots(2, 2, figsize=A4, gridspec_kw={'height_ratios': [2, 1]})
        for j, r in enumerate(best.itertuples()):
            tt, qv, iv = curves[r.key]; A_ = axs[0, j]
            A_.plot(tt, qv, color=QC, lw=2.4, label='Qualisys'); A_.plot(tt, iv, color=IC, lw=2, label='Shimmer IMU')
            A_.fill_between(tt, qv, iv, color='0.6', alpha=.18, lw=0); A_.grid(alpha=.25); A_.legend(fontsize=8); A_.set_xlabel('Qualisys time (s)')
            A_.set_title(f'{r.parameter}\nICC {r.ICC_A1:.2f}, RMSE {r.RMSE:.2f}', loc='left', fontsize=10, fontweight='bold')
            m = ~np.isnan(qv); mean, diff = (qv[m] + iv[m]) / 2, iv[m] - qv[m]; bi, sd = diff.mean(), diff.std(ddof=1); B = axs[1, j]
            B.scatter(mean, diff, s=8, color=IC, alpha=.6)
            for yv, ls_ in [(bi, '-'), (bi + 1.96 * sd, '--'), (bi - 1.96 * sd, '--')]:
                B.axhline(yv, color='#334155', ls=ls_, lw=1); B.text(1.0, yv, f'{yv:+.2f}', ha='right', va='bottom', transform=B.get_yaxis_transform(), fontsize=7.5)
            B.set_title('Bland-Altman', loc='left', fontsize=9); B.set_xlabel('Mean'); B.set_ylabel('IMU - Qualisys'); B.grid(alpha=.25)
        head(fig, '3. Best-matching IMU parameters'); fig.subplots_adjust(left=0.07, right=0.97, top=0.86, bottom=0.08, hspace=0.45, wspace=0.22)
        foot(fig); pdf.savefig(fig); plt.close(fig)

        if cams:
            fig, axs = plt.subplots(len(cams), 2, figsize=A4, squeeze=False)
            for i, (name, c, csp) in enumerate(cams):
                w0, w1 = tq[10], tq[-10]; m = (c.t >= w0) & (c.t <= w1) & c.trunk_ap.notna()
                ax = axs[i, 0]; mq = (tq >= w0) & (tq <= w1); mi = (I.t >= w0) & (I.t <= w1)
                qv = Qd.trunk_T12T2_ap.values[mq]; ax.plot(tq[mq], qv - qv.mean(), color=QC, lw=2, label='Qualisys T12-T2')
                iv = I.T12_ap.values[mi]; ax.plot(I.t[mi], iv - iv.mean(), color=IC, lw=1.6, label='IMU T12')
                if m.sum() >= 5:
                    cv = c.trunk_ap[m].values; ax.plot(c.t[m], cv - cv.mean(), 'o-', color=CC, ms=3, lw=1.4, label=f'{name} neck-mid-hip')
                else:
                    ax.text(0.5, 0.5, f'{name}: no camera frames overlap the Qualisys clip', transform=ax.transAxes, ha='center', fontsize=9)
                ax.set_title(f'{name}: AP trunk angle (mean-centred, °)', loc='left', fontsize=9, fontweight='bold'); ax.grid(alpha=.25); ax.legend(fontsize=7)
                ax = axs[i, 1]
                if csp is not None:
                    ct_ = csp[csp.parameter.str.startswith('Step time')]
                    vals = {'Qualisys': SPT.qualisys[SPT.parameter == 'Step time (s)'].mean() if len(SPT) else np.nan,
                            'IMU': SPT.imu_in_qualisys_window[SPT.parameter == 'Step time (s)'].mean() if len(SPT) else np.nan,
                            name: ct_.camera.mean() if len(ct_) else np.nan}
                    ax.bar(list(vals), list(vals.values()), color=[QC, IC, CC])
                    for k_, (lab_, v) in enumerate(vals.items()):
                        ax.text(k_, (v if not np.isnan(v) else 0) + 0.01, 'n/a' if np.isnan(v) else f'{v:.3f}', ha='center', fontsize=8)
                    ax.set_title('Mean step time (s)', loc='left', fontsize=9, fontweight='bold')
                else:
                    ax.axis('off')
            head(fig, '4. Three-way comparison: Qualisys vs Shimmer IMU vs camera',
                 'Only trunk AP angle and step timing are measured by all three systems (the IMUs are on the trunk and pelvis; the camera gives hip/knee/ankle, which are in the camera report).')
            fig.subplots_adjust(left=0.06, right=0.98, top=0.85, bottom=0.08, hspace=0.6, wspace=0.2)
            foot(fig); pdf.savefig(fig); plt.close(fig)

        T = S.drop(columns='key').copy()
        T.columns = ['Parameter', 'n', 'ROM Q', 'ROM IMU', 'ROM diff', 'Peak diff', 'Bias', 'LoA low', 'LoA high', 'MAE', 'RMSE', 'r', 'ICC']
        table(pdf, '5. Frame-wise agreement, IMU vs Qualisys', 'Qualisys window, 0.1 s trimmed at each end; angles mean-centred (IMU orientation is relative). ICC: green >= 0.90, yellow >= 0.75, red < 0.75.',
              T, shade=12, colw=[0.24] + [0.0633] * 12)
        if len(ST):
            T2 = ST.copy(); table(pdf, '6. Trunk/lumbar metrics per stride, IMU vs Qualisys (+ IMU whole 5MWT)',
                                  'Stride = same-side Qualisys heel strikes. SPARC: closer to 0 = smoother. Harmonic ratio: higher = more regular. ICC from 3 or fewer strides is only indicative.',
                                  T2, shade=8, colw=[0.25] + [0.075] * (T2.shape[1] - 1))
        if len(SPT):
            table(pdf, '7. Spatiotemporal parameters (sacrum IMU vs Qualisys)',
                  'IMU steps = acceleration peaks of the sacrum sensor; step length = inverted pendulum (Zijlstra & Hof) x 1.25; "whole 5MWT" = every IMU step in the bout.', SPT,
                  colw=[0.3] + [0.7 / (SPT.shape[1] - 1)] * (SPT.shape[1] - 1))
        if len(TH):
            table(pdf, '8. Three-way agreement: AP trunk angle', None, TH, colw=[0.1, 0.26, 0.18] + [0.46 / max(TH.shape[1] - 3, 1)] * (TH.shape[1] - 3))
    print('Wrote', pdf_path)
    pd.set_option('display.width', 200)
    print(S[['parameter', 'ROM_diff', 'bias', 'RMSE', 'ICC_A1']].round(2).to_string(index=False))
    if len(SPT):
        print(SPT.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
