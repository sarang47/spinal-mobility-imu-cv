"""
tug_imu_vs_qualisys.py
--------------------------------------------------------------------------
TUG trial: Shimmer3 IMUs (0802 = T2, 4B38 = T12, D201 = sacrum) vs the Qualisys reference produced by
qualisys_tug_reference.py.

IMU processing is IMU-only (no Qualisys input except the time alignment):
  * gyro bias = mean of the seated rest before the test (0.2-2.4 s);
  * orientation: complementary (Mahony) filter, gravity correction only when |acc| is within 1 m/s^2 of g
    (0802: low-noise accelerometer rescaled to 9.81 at rest, because its wide-range accelerometer is faulty);
  * segment axes by functional calibration: medio-lateral = main rotation axis of the sit-to-stand,
    vertical = mean gravity direction while upright, AP = ML x vertical;
  * TUG phases with the same rules as the Qualisys reference (height from double-integrated vertical
    acceleration with zero-velocity drift correction, turns from the vertical angular velocity).

Outputs: tug_imu_vs_qualisys.xlsx (events, parameters, frame-wise agreement, steps, series),
TUG_IMU_vs_Qualisys_report.pdf (overlays), and TUG_agreement_analysis.xlsx filled with the IMU values.

Run (Windows):
  py tug_imu_vs_qualisys.py --qualisys-dir "D:\\Studies\\12_Nov_2026\\Results_TUG" ^
     --shimmer-dir "D:\\Studies\\12_Nov_2026\\Shimmer_Sensor_Data" ^
     --out "D:\\Studies\\12_Nov_2026\\Results_TUG\\IMU"
"""
import os, sys, glob, argparse
import numpy as np, pandas as pd
from scipy.signal import butter, filtfilt, find_peaks
from scipy.spatial.transform import Rotation as Rot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import shimmer_vs_qualisys as SQ
from gait_camera_vs_qualisys import icc_a1
import qtm_label_repair as LR

FS = 102.4
ZW = np.array([0, 0, 1.0])
SITES = {'0802': 'T2', '4B38': 'T12', 'D201': 'Sacrum'}
QC, IC = '#d95f02', '#1b9e77'


def lp(x, fc=6.0, fs=FS, order=4):
    b, a = butter(order, fc / (fs / 2)); return filtfilt(b, a, x, axis=0)


def attitude(G, A, t, bias, kp=1.0, acc_scale=1.0):
    n = len(G); R = np.zeros((n, 3, 3))
    seat = (t > 0.2) & (t < 2.4)
    z_s = A[seat].mean(0); z_s = z_s / np.linalg.norm(z_s)
    v = np.cross(z_s, ZW); s = np.linalg.norm(v)
    q = Rot.from_rotvec(v / s * np.arctan2(s, z_s @ ZW)) if s > 1e-9 else Rot.identity()
    for k in range(n):
        R[k] = q.as_matrix(); w = G[k] - bias
        a = A[k] * acc_scale; na = np.linalg.norm(a)
        if abs(na - 9.81) < 1.0:
            w = w + kp * np.cross(a / na, R[k].T @ ZW)
        q = q * Rot.from_rotvec(w / FS)
    return R


def stats(q, s):
    q, s = np.asarray(q, float), np.asarray(s, float); m = np.isfinite(q) & np.isfinite(s)
    if m.sum() < 10:
        return dict(n=int(m.sum()))
    d = s[m] - q[m]
    return dict(n=int(m.sum()), ICC_A1=icc_a1(q[m], s[m]), r=np.corrcoef(q[m], s[m])[0, 1], RMSE=np.sqrt((d ** 2).mean()),
                MAE=np.abs(d).mean(), bias=d.mean(), LoA_low=d.mean() - 1.96 * d.std(ddof=1), LoA_high=d.mean() + 1.96 * d.std(ddof=1),
                range_Q=np.ptp(q[m]), range_IMU=np.ptp(s[m]), range_diff=np.ptp(s[m]) - np.ptp(q[m]))


def grade(v):
    return '' if not np.isfinite(v) else 'excellent' if v >= 0.9 else 'good' if v >= 0.75 else 'moderate' if v >= 0.5 else 'poor'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--qualisys-dir', required=True, help='output folder of qualisys_tug_reference.py')
    ap.add_argument('--shimmer-dir', required=True)
    ap.add_argument('--template', default=None, help='TUG_agreement_analysis.xlsx to fill (optional)')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(a.qualisys_dir, 'IMU'); os.makedirs(out, exist_ok=True)
    Q = pd.read_csv(os.path.join(a.qualisys_dir, 'qualisys_TUG_timeseries.csv'))
    QP = pd.read_csv(os.path.join(a.qualisys_dir, 'qualisys_TUG_parameters.csv'))
    QE = pd.read_csv(os.path.join(a.qualisys_dir, 'qualisys_TUG_phases.csv'))
    AN = pd.read_csv(os.path.join(a.qualisys_dir, 'shimmer_TUG_anchors.csv'))
    QS = pd.read_excel(os.path.join(a.qualisys_dir, 'Qualisys_reference_TUG.xlsx'), sheet_name='Steps')
    tq = Q.time_s.values
    qev = dict(zip(QE.event, QE.time_s))
    qpar = dict(zip(QP.parameter, QP.value))

    # Qualisys STS trunk-inclination estimate (left pelvis marker -> T2; T12/sacrum hidden while seated)
    rep = glob.glob(os.path.join(a.qualisys_dir, '*_repaired.tsv'))
    q_sts = np.full(len(tq), np.nan)
    if rep:
        import qualisys_tug_reference as QR
        _, qq, nn, Y = LR.load(rep[0])
        if 'LAnkleOut' in nn:
            T2 = QR.seg_filter(Y[:, nn.index('SpineThoracic2')]); P = QR.seg_filter(Y[:, nn.index('LAnkleOut')])
            v = T2 - P; ang = np.degrees(np.arctan2(v[:, 0], v[:, 2]))
            m = tq < qev.get('Standing reached (T2 >95% upright)', 5.2)
            q_sts = np.where(m, ang, np.nan)
    q_vz12 = np.full(len(tq), np.nan)
    if rep and 'SpineThoracic12' in nn:
        z12 = QR.seg_filter(Y[:, nn.index('SpineThoracic12')])[:, 2] / 1000.0
        q_vz12 = np.gradient(z12, 1 / 100.0)
    q_sts0 = np.nanmedian(q_sts[(tq > 0.2) & (tq < 2.4)])
    q_sts_rel = q_sts - q_sts0
    q_sts_vel = np.gradient(q_sts, 1 / 100.0)

    # ---------------- IMU processing ----------------
    imu = {}
    for _, r in AN.iterrows():
        d = str(r.sensor)
        f = glob.glob(os.path.join(a.shimmer_dir, f'*{d}*.csv'))
        if not f:
            sys.exit(f'Shimmer file for {d} not found in {a.shimmer_dir}')
        _, G, Awr, Aln = SQ.read_shimmer(f[0])
        A = Aln if d == '0802' else Awr
        i0 = int(r.anchor - 3 * FS); i1 = int(r.anchor + (tq[-1] + 3) * FS)
        G, A = G[i0:i1], A[i0:i1]; t = (np.arange(i0, i1) - r.anchor) / FS
        seat = (t > 0.2) & (t < 2.4)
        bias = G[seat].mean(0); sc = 9.81 / np.linalg.norm(A[seat], axis=1).mean()
        # gravity correction for all three; 0802 uses its low-noise accelerometer rescaled to g at rest
        R = attitude(G, A, t, bias, kp=1.0, acc_scale=sc)
        ws = lp(G - bias, 6); ww = np.einsum('nij,nj->ni', R, ws)
        aw = np.einsum('nij,nj->ni', R, lp(A * sc, 6)); aw[:, 2] -= 9.81
        imu[d] = dict(t=t, R=R, ws=ws, ww=ww, aw=aw, bias=bias, scale=sc, anchor=r.anchor)

    t = imu['0802']['t']
    # phase detection on T2 (0802) as for the Qualisys reference; others resampled to the 0802 time base
    for d in imu:
        if d != '0802':
            for k in ('ww', 'aw', 'ws'):
                imu[d][k + '_i'] = np.stack([np.interp(t, imu[d]['t'], imu[d][k][:, i]) for i in range(3)], 1)
    T2 = imu['0802']
    wnorm = np.degrees(np.linalg.norm(T2['ws'], axis=1))
    yaw_rate = np.degrees(lp(T2['ww'][:, 2], 4))
    seat0 = (t > 0.2) & (t < 2.4)

    # vertical velocity / height by integration with zero-velocity drift correction
    def height(az, i_zero_lo, i_zero_hi, walk_lo, walk_hi, forward=True):
        dt = 1 / FS
        if forward:
            v = np.cumsum(az) * dt
        else:
            v = -np.cumsum(az[::-1])[::-1] * dt
        tz = t[i_zero_lo:i_zero_hi].mean(); tw = t[walk_lo:walk_hi].mean()
        vz, vw = v[i_zero_lo:i_zero_hi].mean(), v[walk_lo:walk_hi].mean()
        v = v - (vz + (vw - vz) * (t - tz) / (tw - tz))
        h = np.cumsum(v) * dt if forward else -np.cumsum(v[::-1])[::-1] * dt
        h = h - h[i_zero_lo:i_zero_hi].mean()
        return v, h

    # first guesses of the phases from tilt and yaw rate
    tilt = np.degrees(np.arccos(np.clip(np.einsum('nij,j->ni', T2['R'].transpose(0, 2, 1), ZW) @
                                         (np.einsum('nij,j->ni', T2['R'].transpose(0, 2, 1), ZW)[seat0].mean(0)), -1, 1)))
    i_lean = int(np.argmax(np.where(t < t[-1] / 2, tilt, -1)))
    i_lean2 = int(np.argmax(np.where(t > t[-1] / 2, tilt, -1)))
    yr = np.abs(yaw_rate.copy()); yr[:i_lean] = 0; yr[i_lean2 + 1:] = 0
    pk, pr = find_peaks(yr, height=40, distance=int(1.5 * FS))
    pk = sorted(pk[np.argsort(pr['peak_heights'])[::-1][:2]])
    turns = []
    for p in pk:
        thr = max(15.0, 0.15 * yr[p]); s_ = p; e_ = p
        while s_ > 0 and yr[s_] > thr: s_ -= 1
        while e_ < len(t) - 1 and yr[e_] > thr: e_ += 1
        turns.append((s_, p, e_))
    walk_out = (int(i_lean + 1.0 * FS), turns[0][0]) if turns else (int(i_lean + FS), int(i_lean + 3 * FS))
    walk_back = (turns[0][2], turns[1][0]) if len(turns) > 1 else walk_out
    seat_end = (len(t) - int(2.4 * FS), len(t) - int(0.5 * FS))
    i_s0 = (np.where(seat0)[0][0], np.where(seat0)[0][-1])
    az = imu['4B38']['aw_i'][:, 2]          # T12 sensor: 0802 accelerometers are miscalibrated, so heights come from 4B38
    v_up, h_up = height(az, i_s0[0], i_s0[1], *walk_out, forward=True)
    v_dn, h_dn = height(az, seat_end[0], seat_end[1], *walk_back, forward=False)
    hw = h_up[walk_out[0]:walk_out[1]].mean(); hn_up = h_up / hw
    hb = h_dn[walk_back[0]:walk_back[1]].mean(); hn_dn = h_dn / hb
    vz_comb = np.where(t < t[(walk_out[1] + walk_back[0]) // 2], v_up, v_dn)
    hn = np.where(t < t[(walk_out[1] + walk_back[0]) // 2], hn_up, hn_dn)

    i_stand = int(np.argmax((hn_up > 0.95) & (t > t[i_lean])))
    i_sit0 = int(np.where((hn_dn > 0.95) & (t < t[i_lean2]))[0][-1])
    still = lp(wnorm, 2) < 10
    vb = np.where(still[:i_lean] & (t[:i_lean] > 0))[0]
    i_on = int(vb[-1]) if len(vb) else 0
    i_end = len(t) - 1
    for i in range(i_lean2, len(t) - int(0.2 * FS)):
        if hn_dn[i] < 0.1 and still[i:i + int(0.2 * FS)].all():
            i_end = i; break

    # segment axes (functional calibration) for 0802 and 4B38
    ang = {}
    for d in ('0802', '4B38'):
        D = imu[d]; tt_ = D['t']; R = D['R']; ws = D['ws']
        sts = (tt_ >= t[i_on]) & (tt_ <= t[i_stand])
        u, s_, vt = np.linalg.svd(ws[sts] - 0, full_matrices=False); ml = vt[0]
        upr = np.einsum('nij,j->ni', R.transpose(0, 2, 1), ZW)
        upright = ((tt_ >= t[walk_out[0]]) & (tt_ <= t[walk_out[1]])) | ((tt_ >= t[walk_back[0]]) & (tt_ <= t[walk_back[1]]))
        up = upr[upright].mean(0); up /= np.linalg.norm(up)
        ml = ml - (ml @ up) * up; ml /= np.linalg.norm(ml)
        apx = np.cross(ml, up)
        # make AP point forward: during the STS flexion the vertical axis tilts toward +AP
        tmp = np.einsum('nij,j->ni', R, apx); upw = np.einsum('nij,j->ni', R, up)
        fh = tmp.copy(); fh[:, 2] = 0; fh /= np.linalg.norm(fh, axis=1, keepdims=True)
        apang = np.degrees(np.arctan2(np.sum(upw * fh, 1), upw[:, 2]))
        lean = (tt_ > t[i_on]) & (tt_ < t[i_lean] + 0.2)
        if np.nanmax(apang[lean]) - apang[(tt_ > 0.2) & (tt_ < 2.4)].mean() < -(np.nanmin(apang[lean]) - apang[(tt_ > 0.2) & (tt_ < 2.4)].mean()):
            apx, ml = -apx, -ml
        ml = np.cross(up, apx)
        Rseg = np.stack([apx, ml, up], 1)                       # columns: AP, ML(left), up in sensor frame
        Rw = np.einsum('nij,jk->nik', R, Rseg)
        upw, fw = Rw[:, :, 2], Rw[:, :, 0].copy(); fw[:, 2] = 0; fw /= np.linalg.norm(fw, axis=1, keepdims=True)
        lf = np.cross(ZW, fw)
        apd = np.degrees(np.arctan2(np.sum(upw * fw, 1), upw[:, 2])); lat = np.degrees(np.arctan2(np.sum(upw * lf, 1), upw[:, 2]))
        head = np.degrees(np.unwrap(np.arctan2(fw[:, 1], fw[:, 0])))
        sag_w = np.degrees(ws @ ml)                              # flexion (+) angular velocity
        rs = lambda x: np.interp(t, tt_, x)
        ang[d] = dict(ap=rs(apd), lat=rs(lat), heading=rs(head - head[(tt_ > 0.2) & (tt_ < 2.4)].mean()), sag_w=rs(sag_w))
    th = ang['0802']
    ap0 = th['ap'][seat0].mean()

    # steps: vertical acceleration peaks at the sacrum (D201), same rule as Qualisys
    azs = imu['D201']['aw_i'][:, 2] + 9.81
    sl = slice(max(i_stand - int(0.3 * FS), 0), min(i_sit0 + int(0.3 * FS), len(t)))
    pk_, _ = find_peaks(azs[sl], height=10.8, distance=int(0.35 * FS), prominence=1.0)
    ist = sl.start + pk_
    tst = t[ist]

    # ---------------- events and parameters ----------------
    T = lambda i: float(t[int(i)])
    ev = [('Movement onset (TUG start)', 'Movement onset (TUG start)', T(i_on)),
          ('Standing reached (T2 >95% upright)', 'Standing reached (T2 >95% upright)', T(i_stand)),
          ('Turn 1 start', 'Turn 1 start', T(turns[0][0])), ('Turn 1 peak yaw rate', 'Turn 1 peak yaw rate', T(turns[0][1])),
          ('Turn 1 end', 'Turn 1 end', T(turns[0][2])), ('Turn 2 (turn to sit) start', 'Turn 2 (turn to sit) start', T(turns[1][0])),
          ('Stand-to-sit start (T2 <95% upright)', 'Stand-to-sit start (T2 <95% upright)', T(i_sit0)),
          ('Turn 2 end', 'Turn 2 end', T(turns[1][2])), ('Seated & still (TUG end)', 'Seated & still (TUG end)', T(i_end))]
    EV = pd.DataFrame([(e, qev.get(qk, np.nan), v) for e, qk, v in ev], columns=['event', 'Qualisys_s', 'IMU_s'])
    EV['IMU_minus_Qualisys_s'] = EV.IMU_s - EV.Qualisys_s

    stw = np.diff(tst);
    phase_of = lambda x: ('walk out' if x < T(turns[0][0]) else 'turn 1' if x < T(turns[0][2]) else 'walk back' if x < T(turns[1][0]) else 'turn 2 + stand-to-sit')
    straight = np.array([phase_of(tst[k]) in ('walk out', 'walk back') and phase_of(tst[k - 1]) in ('walk out', 'walk back') and tst[k] - tst[k - 1] < 1.0
                         for k in range(1, len(tst))]) if len(tst) > 1 else np.array([], bool)
    st_time = stw[straight].mean() if straight.any() else np.nan
    sts = slice(i_on, i_stand); s2s = slice(i_sit0, i_end)
    pv = [
        ('Total completion time', 's', qpar.get('TUG time (onset to seated)'), T(i_end) - T(i_on)),
        ('Sit-to-stand duration', 's', qpar.get('Sit-to-stand duration'), T(i_stand) - T(i_on)),
        ('Turn duration (turn 1, 3 m)', 's', qpar.get('Turn 1 duration'), T(turns[0][2]) - T(turns[0][0])),
        ('Turn-to-sit duration', 's', qpar.get('Turn 2 + stand-to-sit duration'), T(i_end) - T(turns[1][0])),
        ('Stand-to-sit duration', 's', qpar.get('Stand-to-sit duration'), T(i_end) - T(i_sit0)),
        ('Peak trunk inclination, sit-to-stand (change from seated)', '°', np.nanmax(q_sts_rel), float(np.max(th['ap'][sts] - ap0))),
        ('Peak trunk angular velocity, sit-to-stand (flexion)', '°/s', np.nanmax(q_sts_vel[tq < 5.2]), float(np.max(th['sag_w'][sts]))),
        ('Peak T2 vertical velocity, sit-to-stand (up)', 'm/s', qpar.get('Peak upward velocity in sit-to-stand (T2)'), np.nan),
        ('Peak T2 vertical velocity, stand-to-sit (down)', 'm/s', qpar.get('Peak downward velocity in stand-to-sit (T2)'), np.nan),
        ('Peak T12 vertical velocity, sit-to-stand (IMU only)', 'm/s', np.nan, float(np.max(v_up[sts]))),
        ('Peak T12 vertical velocity, stand-to-sit (down)', 'm/s', float(-np.nanmin(q_vz12[(tq >= qev['Stand-to-sit start (T2 <95% upright)']) & (tq <= qev['Seated & still (TUG end)'])])), float(-np.min(v_dn[s2s]))),
        ('Turn 1 angle', '°', qpar.get('Turn 1 angle'), abs(th['heading'][turns[0][2]] - th['heading'][turns[0][0]])),
        ('Turn 1 peak turning speed', '°/s', qpar.get('Turn 1 peak yaw rate'), float(np.max(np.abs(yaw_rate[turns[0][0]:turns[0][2] + 1])))),
        ('Turn 2 angle', '°', qpar.get('Turn 2 angle'), abs(th['heading'][turns[1][2]] - th['heading'][turns[1][0]])),
        ('Turn 2 peak turning speed', '°/s', qpar.get('Turn 2 peak yaw rate'), float(np.max(np.abs(yaw_rate[turns[1][0]:turns[1][2] + 1])))),
        ('Step time, straight walking', 's', qpar.get('Step time, straight walking'), st_time),
        ('Cadence, straight walking', 'steps/min', qpar.get('Cadence, straight walking'), 60 / st_time if np.isfinite(st_time) else np.nan),
        ('Steps, standing to sitting down', 'n', qpar.get('Steps detected, standing to stand-to-sit'), len(tst)),
    ]
    for nm, (lo, hi), key in [('walk out', walk_out, 'walk out'), ('walk back', walk_back, 'walk back')]:
        qm = Q.phase == key
        pv.append((f'AP trunk range (T12–T2), {nm}', '°', np.ptp(Q.thorax_ap_deg[qm].dropna()) if qm.any() else np.nan,
                   np.ptp(th['ap'][int(lo):int(hi)])))
        pv.append((f'Lateral trunk range (T12–T2), {nm}', '°', np.ptp(Q.thorax_lat_deg[qm].dropna()) if qm.any() else np.nan,
                   np.ptp(th['lat'][int(lo):int(hi)])))
    PV = pd.DataFrame(pv, columns=['metric', 'unit', 'Qualisys', 'IMU'])
    PV['Qualisys'] = pd.to_numeric(PV.Qualisys, errors='coerce')
    PV['IMU_minus_Qualisys'] = PV.IMU - PV.Qualisys
    PV['pct_diff'] = 100 * PV.IMU_minus_Qualisys / PV.Qualisys

    # steps matched
    srows = []
    for _, s in QS.iterrows():
        k = np.argmin(np.abs(tst - s.time_s)) if len(tst) else None
        ti = tst[k] if k is not None and abs(tst[k] - s.time_s) < 0.25 else np.nan
        srows.append((s.phase, s.time_s, ti, ti - s.time_s, s.step_time_s))
    STp = pd.DataFrame(srows, columns=['phase', 'Qualisys_peak_s', 'IMU_peak_s', 'IMU_minus_Qualisys_s', 'Qualisys_step_time_s'])
    STp['IMU_step_time_s'] = STp.IMU_peak_s.diff().where(STp.Qualisys_step_time_s.notna())
    STp['step_time_diff_s'] = STp.IMU_step_time_s - STp.Qualisys_step_time_s

    # ---------------- frame-wise agreement on the Qualisys clock ----------------
    I = lambda x: np.interp(tq, t, x)
    S12 = ang['4B38']
    acc_norm = lambda d: np.linalg.norm(imu[d]['aw_i'] + [0, 0, 9.81], axis=1) if d != '0802' else np.linalg.norm(imu[d]['aw'] + [0, 0, 9.81], axis=1)
    rows = []
    def add(name, unit, qv, iv, window, centre=True, mask=None):
        m = np.ones(len(tq), bool) if mask is None else mask
        qv = np.where(m, qv, np.nan); iv = np.where(m & np.isfinite(qv), iv, np.nan)
        if centre:
            qv = qv - np.nanmean(qv); iv = iv - np.nanmean(iv)
        st = stats(qv, iv); st.update(signal=name, unit=unit, window=window, sensor=name.split('(')[-1].rstrip(')') if '(' in name else '')
        rows.append(st)
        return qv, iv
    upr = (tq >= T(i_stand)) & (tq <= T(i_sit0))
    whole = (tq >= T(i_on) - 0.5) & (tq <= T(i_end) + 0.5)
    stsm = (tq >= T(i_on)) & (tq <= qev['Standing reached (T2 >95% upright)'])
    series = {}
    series['yaw'] = add('Turning speed, thorax (0802)', '°/s', Q.yaw_rate_degs.values, I(yaw_rate), 'whole TUG', centre=False, mask=whole)
    series['yaw12'] = add('Turning speed, T12 (4B38)', '°/s', Q.yaw_rate_degs.values, I(np.degrees(lp(imu['4B38']['ww_i'][:, 2], 4))), 'whole TUG', centre=False, mask=whole)
    series['head'] = add('Heading, thorax (0802)', '°', Q.heading_deg.values, I(th['heading']), 'whole TUG', centre=False, mask=whole)
    series['ap'] = add('AP trunk angle, T12–T2 (0802)', '°', Q.thorax_ap_deg.values, I(th['ap']), 'upright (standing → stand-to-sit)', mask=upr)
    series['lat'] = add('Lateral trunk angle, T12–T2 (0802)', '°', Q.thorax_lat_deg.values, I(th['lat']), 'upright', mask=upr)
    series['ap12'] = add('AP spine angle at T12 (4B38)', '°', Q.T12_local_ap_deg.values, I(S12['ap']), 'upright', mask=upr)
    series['lat12'] = add('Lateral spine angle at T12 (4B38)', '°', Q.T12_local_lat_deg.values, I(S12['lat']), 'upright', mask=upr)
    series['sts'] = add('Trunk inclination change, sit-to-stand (0802)†', '°', q_sts_rel, I(th['ap'] - ap0), 'sit-to-stand', centre=False, mask=stsm)
    series['stsw'] = add('Trunk angular velocity, sit-to-stand (0802)†', '°/s', q_sts_vel, I(th['sag_w']), 'sit-to-stand', centre=False, mask=stsm)
    series['vz'] = add('T12 vertical velocity (4B38)', 'm/s', q_vz12, I(vz_comb), 'where Qualisys T12 tracked', centre=False, mask=whole)
    series['acc'] = add('Sacrum |acceleration| (D201)', 'm/s²', Q.acc_sacrum_ms2.values, I(acc_norm('D201')), 'whole TUG', centre=False, mask=whole)
    series['acc12'] = add('T12 |acceleration| (4B38)', 'm/s²', Q.acc_T12_ms2.values, I(acc_norm('4B38')), 'whole TUG', centre=False, mask=whole)
    SA = pd.DataFrame(rows)
    SA['grade'] = SA.ICC_A1.apply(grade)
    SA = SA[['signal', 'unit', 'window', 'n', 'ICC_A1', 'r', 'RMSE', 'MAE', 'bias', 'LoA_low', 'LoA_high', 'range_Q', 'range_IMU', 'range_diff', 'grade']]

    # ---------------- outputs ----------------
    SER = pd.DataFrame(dict(time_s=tq, phase=Q.phase, Q_yaw_rate=Q.yaw_rate_degs, IMU_yaw_rate_0802=I(yaw_rate),
                            Q_heading=Q.heading_deg, IMU_heading_0802=I(th['heading']),
                            Q_thorax_ap=Q.thorax_ap_deg, IMU_ap_0802=I(th['ap']), Q_thorax_lat=Q.thorax_lat_deg, IMU_lat_0802=I(th['lat']),
                            Q_T12_ap=Q.T12_local_ap_deg, IMU_ap_4B38=I(S12['ap']), Q_T12_lat=Q.T12_local_lat_deg, IMU_lat_4B38=I(S12['lat']),
                            Q_sts_incl_change=q_sts_rel, IMU_incl_change_0802=I(th['ap'] - ap0), IMU_flexion_velocity_0802=I(th['sag_w']),
                            Q_T12_vz=q_vz12, IMU_T12_vz_4B38=I(vz_comb), Q_T2_height_norm=Q.T2_height_norm, IMU_T12_height_norm_4B38=I(hn),
                            Q_acc_sacrum=Q.acc_sacrum_ms2, IMU_acc_D201=I(acc_norm('D201'))))
    SER.round(5).to_csv(os.path.join(out, 'tug_imu_qualisys_series.csv'), index=False)
    xl = os.path.join(out, 'TUG_IMU_vs_Qualisys.xlsx')
    with pd.ExcelWriter(xl) as w:
        PV.round(4).to_excel(w, sheet_name='Parameters', index=False); EV.round(3).to_excel(w, sheet_name='Events', index=False)
        SA.round(4).to_excel(w, sheet_name='Framewise_agreement', index=False); STp.round(3).to_excel(w, sheet_name='Steps', index=False)
        pd.DataFrame([(d, SITES[d], imu[d]['anchor'], *np.degrees(imu[d]['bias']).round(3), imu[d]['scale']) for d in imu],
                     columns=['sensor', 'site', 'anchor', 'bias_x_dps', 'bias_y_dps', 'bias_z_dps', 'acc_scale']).to_excel(w, sheet_name='IMU_settings', index=False)
        SER.round(4).to_excel(w, sheet_name='Series_100Hz', index=False)
    print(f'Wrote {xl}')

    # fill the analysis template
    tpl = a.template or os.path.join(a.qualisys_dir, 'TUG_agreement_analysis.xlsx')
    if os.path.exists(tpl):
        from openpyxl import load_workbook
        wb = load_workbook(tpl); ws_ = wb['Metrics']
        name_map = {'Peak trunk inclination, sit-to-stand': 'Peak trunk inclination, sit-to-stand (change from seated)',
                    'Peak trunk angular velocity, sit-to-stand': 'Peak trunk angular velocity, sit-to-stand (flexion)',
                    'Peak T2 vertical velocity, sit-to-stand (up)': 'Peak T2 vertical velocity, sit-to-stand (up)',
                    'Peak T2 vertical velocity, stand-to-sit (down)': 'Peak T2 vertical velocity, stand-to-sit (down)'}
        pvd = dict(zip(PV.metric, zip(PV.Qualisys, PV.IMU)))
        for r_ in range(2, ws_.max_row + 1):
            m = ws_.cell(r_, 2).value
            if not m:
                continue
            key = name_map.get(m, m)
            if key in pvd and np.isfinite(pvd[key][1]):
                ws_.cell(r_, 8).value = round(float(pvd[key][1]), 4)
                if m == 'Peak trunk inclination, sit-to-stand':
                    ws_.cell(r_, 4).value = round(float(pvd[key][0]), 2)
                    ws_.cell(r_, 15).value = '† Qualisys estimate; value = change from seated (pelvis marker→T2); IMU = 0802 change from seated'
        sa = wb['Series_agreement']
        smap = {'yaw_rate_degs': 'Turning speed, thorax (0802)', 'heading_deg': 'Heading, thorax (0802)', 'thorax_ap_deg': 'AP trunk angle, T12–T2 (0802)',
                'thorax_lat_deg': 'Lateral trunk angle, T12–T2 (0802)', 'T12_local_ap_deg': 'AP spine angle at T12 (4B38)',
                'T12_local_lat_deg': 'Lateral spine angle at T12 (4B38)', 'acc_sacrum_ms2': 'Sacrum |acceleration| (D201)'}
        sad = SA.set_index('signal')
        for r_ in range(2, sa.max_row + 1):
            lab = sa.cell(r_, 1).value; sysn = sa.cell(r_, 3).value
            if not lab or sysn != 'IMU':
                continue
            for col, sig in smap.items():
                if f'[{col}]' in lab and sig in sad.index:
                    s = sad.loc[sig]
                    sa.cell(r_, 2).value = s.window
                    for j, k in zip(range(4, 12), ['n', 'ICC_A1', 'r', 'RMSE', 'MAE', 'bias', 'range_Q', 'range_IMU']):
                        v = s[k]; sa.cell(r_, j).value = None if not np.isfinite(v) else round(float(v), 4)
        filled = os.path.join(out, 'TUG_agreement_analysis_IMU.xlsx'); wb.save(filled)
        print(f'Wrote {filled}')

    # ---------------- PDF ----------------
    pdfp = os.path.join(out, 'TUG_IMU_vs_Qualisys_report.pdf')
    colors = {'seated': '#f0f0f0', 'sit-to-stand': '#fde0c5', 'walk out': '#d9ecd0', 'turn 1': '#cfe0f3',
              'walk back': '#d9ecd0', 'turn 2 + stand-to-sit': '#e6d6ee'}
    lab_ = Q.phase.fillna('').values
    def shade(ax):
        i = 0
        while i < len(tq):
            j = i
            while j < len(tq) and lab_[j] == lab_[i]: j += 1
            if lab_[i] in colors: ax.axvspan(tq[i], tq[min(j, len(tq) - 1)], color=colors[lab_[i]], lw=0, zorder=0)
            i = j
    sad = SA.set_index('signal')
    def panel(ax, key, sig, title, unit):
        qv, iv = series[key]
        ax.plot(tq, qv, color=QC, lw=2.2, label='Qualisys'); ax.plot(tq, iv, color=IC, lw=1.6, label='IMU')
        s = sad.loc[sig]
        ax.set_title(title, loc='left', fontsize=9.5, fontweight='bold'); ax.set_ylabel(unit); shade(ax); ax.grid(alpha=0.3)
        ax.text(0.01, 0.03, f"ICC {s.ICC_A1:.2f} ({s.grade}) · RMSE {s.RMSE:.2f} · bias {s.bias:+.2f} · range diff {s.range_diff:+.2f}  (n={s.n})",
                transform=ax.transAxes, fontsize=7.5, color='0.2', bbox=dict(fc='white', ec='none', alpha=0.8))
    hs = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    with PdfPages(pdfp) as pdf:
        # page 1 summary
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.text(0.03, 0.95, 'TUG trial (12 Nov 2026) — Shimmer3 IMU vs Qualisys', fontsize=15, fontweight='bold')
        fig.text(0.03, 0.915, 'IMU-only processing (seated gyro bias, complementary filter, functional sensor-to-segment calibration); Qualisys used only for time alignment.',
                 fontsize=9, color='0.3')
        ax = fig.add_axes([0.03, 0.08, 0.55, 0.8]); ax.axis('off')
        cells = [[r.metric, r.unit, f'{r.Qualisys:.3g}' if np.isfinite(r.Qualisys) else '–', f'{r.IMU:.3g}', f'{r.IMU_minus_Qualisys:+.3g}' if np.isfinite(r.IMU_minus_Qualisys) else '–',
                  f'{r.pct_diff:+.1f} %' if np.isfinite(r.pct_diff) else '–'] for r in PV.itertuples()]
        tb = ax.table(cellText=cells, colLabels=['Metric', 'Unit', 'Qualisys', 'IMU', 'IMU − Q', '% diff'], loc='upper left', cellLoc='left',
                      colWidths=[0.5, 0.09, 0.11, 0.1, 0.11, 0.1])
        tb.auto_set_font_size(False); tb.set_fontsize(7.5); tb.scale(1, 1.32)
        for (r_, c_), cell in tb.get_celld().items():
            if r_ == 0: cell.set_facecolor('#1f4e79'); cell.get_text().set_color('white'); cell.get_text().set_fontweight('bold')
        ax2 = fig.add_axes([0.62, 0.08, 0.36, 0.8]); ax2.axis('off')
        cells = [[r.event.replace(' (T2 >95% upright)', '').replace(' (T2 <95% upright)', ''), f'{r.Qualisys_s:.2f}', f'{r.IMU_s:.2f}', f'{r.IMU_minus_Qualisys_s * 1000:+.0f}']
                 for r in EV.itertuples()]
        tb = ax2.table(cellText=cells, colLabels=['Event', 'Qualisys s', 'IMU s', 'Δ ms'], loc='upper left', cellLoc='left', colWidths=[0.55, 0.15, 0.15, 0.15])
        tb.auto_set_font_size(False); tb.set_fontsize(7.5); tb.scale(1, 1.32)
        for (r_, c_), cell in tb.get_celld().items():
            if r_ == 0: cell.set_facecolor('#1f4e79'); cell.get_text().set_color('white'); cell.get_text().set_fontweight('bold')
        fig.text(0.03, 0.03, '† Qualisys sit-to-stand inclination is an estimate (left pelvis marker → T2), because the T12 and sacrum markers were hidden while seated. '
                 'Single trial: differences only; no limits of agreement across trials.', fontsize=7.5, color='0.3', wrap=True)
        pdf.savefig(fig); plt.close(fig)
        # page 2 phases
        fig, axs = plt.subplots(3, 1, figsize=(11.69, 8.27), sharex=True)
        fig.suptitle('1. TUG phases — turning speed, heading and T2 height', x=0.02, ha='left', fontsize=13, fontweight='bold')
        panel(axs[0], 'yaw', 'Turning speed, thorax (0802)', 'Turning speed (vertical angular velocity), T2 sensor 0802 vs Qualisys thorax', '°/s')
        panel(axs[1], 'head', 'Heading, thorax (0802)', 'Heading relative to the seated start', '°')
        axs[2].plot(tq, Q.T2_height_norm, color=QC, lw=2.2, label='Qualisys T2'); axs[2].plot(tq, I(hn), color=IC, lw=1.6, label='IMU T12 (double-integrated, 4B38)')
        axs[2].set_ylabel('height (0 seated, 1 upright)'); axs[2].legend(fontsize=8, frameon=False); shade(axs[2]); axs[2].grid(alpha=0.3); axs[2].set_xlabel('time (s, Qualisys clock)')
        for k, r in EV.iterrows():
            for ax in axs:
                ax.axvline(r.IMU_s, color=IC, lw=0.7, ls='--'); ax.axvline(r.Qualisys_s, color=QC, lw=0.7, ls=':')
        axs[0].legend(loc='upper left', fontsize=8, frameon=False)
        fig.legend(hs, list(colors), loc='upper right', ncol=6, fontsize=7.5, frameon=False, bbox_to_anchor=(0.99, 0.975))
        fig.tight_layout(rect=(0, 0, 1, 0.94)); pdf.savefig(fig); plt.close(fig)
        # page 3 sit-to-stand
        fig, axs = plt.subplots(2, 2, figsize=(11.69, 8.27))
        fig.suptitle('2. Sit-to-stand (0.5 s before onset to standing)', x=0.02, ha='left', fontsize=13, fontweight='bold')
        w = (tq > T(i_on) - 0.5) & (tq < max(T(i_stand), qev['Standing reached (T2 >95% upright)']) + 0.5)
        for ax, key, sig, ttl, u in [(axs[0, 0], 'sts', 'Trunk inclination change, sit-to-stand (0802)†', 'Trunk inclination change from seated†', '°'),
                                      (axs[0, 1], 'stsw', 'Trunk angular velocity, sit-to-stand (0802)†', 'Trunk flexion angular velocity†', '°/s'),
                                      (axs[1, 0], 'vz', 'T12 vertical velocity (4B38)', 'T12 vertical velocity (Qualisys T12 hidden until 5.2 s)', 'm/s')]:
            panel(ax, key, sig, ttl, u); ax.set_xlim(tq[w][0], tq[w][-1])
        axs[1, 1].plot(tq, Q.T2_height_norm, color=QC, lw=2.2, label='Qualisys'); axs[1, 1].plot(tq, I(hn), color=IC, lw=1.6, label='IMU')
        axs[1, 1].set_xlim(tq[w][0], tq[w][-1]); axs[1, 1].set_title('Height (normalised): Qualisys T2 vs IMU T12', loc='left', fontsize=9.5, fontweight='bold'); axs[1, 1].grid(alpha=0.3); shade(axs[1, 1])
        axs[0, 0].legend(fontsize=8, frameon=False)
        fig.text(0.02, 0.01, '† Qualisys: left pelvis marker → T2 line (estimate; marker lost at ~4.55 s). IMU: 0802 functional sagittal axis.', fontsize=7.5, color='0.3')
        fig.tight_layout(rect=(0, 0.02, 1, 0.94)); pdf.savefig(fig); plt.close(fig)
        # page 4 trunk angles
        fig, axs = plt.subplots(2, 2, figsize=(11.69, 8.27), sharex=True)
        fig.suptitle('3. Trunk angles while upright (mean-centred; + = forward / left)', x=0.02, ha='left', fontsize=13, fontweight='bold')
        for ax, key, sig, ttl in [(axs[0, 0], 'ap', 'AP trunk angle, T12–T2 (0802)', 'AP trunk, T2 sensor vs T12–T2 line'),
                                  (axs[0, 1], 'lat', 'Lateral trunk angle, T12–T2 (0802)', 'Lateral trunk, T2 sensor vs T12–T2 line'),
                                  (axs[1, 0], 'ap12', 'AP spine angle at T12 (4B38)', 'AP, T12 sensor vs spine at T12'),
                                  (axs[1, 1], 'lat12', 'Lateral spine angle at T12 (4B38)', 'Lateral, T12 sensor vs spine at T12')]:
            panel(ax, key, sig, ttl, '°'); ax.set_xlim(T(i_stand) - 0.3, T(i_sit0) + 0.3)
        axs[0, 0].legend(fontsize=8, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 0.94)); pdf.savefig(fig); plt.close(fig)
        # page 5 accelerations + steps
        fig, axs = plt.subplots(3, 1, figsize=(11.69, 8.27), sharex=True)
        fig.suptitle('4. Accelerations and steps', x=0.02, ha='left', fontsize=13, fontweight='bold')
        panel(axs[0], 'acc', 'Sacrum |acceleration| (D201)', 'Sacrum acceleration magnitude (D201)', 'm/s²')
        panel(axs[1], 'acc12', 'T12 |acceleration| (4B38)', 'T12 acceleration magnitude (4B38)', 'm/s²')
        panel(axs[2], 'yaw12', 'Turning speed, T12 (4B38)', 'Turning speed, T12 sensor (4B38)', '°/s')
        for x in QS.time_s: axs[0].axvline(x, color=QC, lw=0.8, ls=':')
        for x in tst: axs[0].axvline(x, color=IC, lw=0.8, ls='--')
        axs[2].set_xlabel('time (s, Qualisys clock)'); axs[0].legend(fontsize=8, frameon=False, loc='upper left')
        fig.tight_layout(rect=(0, 0, 1, 0.94)); pdf.savefig(fig); plt.close(fig)
        # page 6 stats table
        fig = plt.figure(figsize=(11.69, 8.27)); fig.text(0.02, 0.95, '5. Frame-wise agreement with Qualisys', fontsize=13, fontweight='bold')
        fig.text(0.02, 0.92, 'ICC(A,1) two-way absolute agreement; bias and limits of agreement = IMU − Qualisys within this trial (frames are not independent). '
                 'Grades: Koo & Li 2016.', fontsize=8, color='0.3')
        ax = fig.add_axes([0.02, 0.1, 0.96, 0.8]); ax.axis('off')
        cols = ['signal', 'unit', 'window', 'n', 'ICC_A1', 'r', 'RMSE', 'MAE', 'bias', 'LoA_low', 'LoA_high', 'range_Q', 'range_IMU', 'grade']
        cells = [[(f'{v:.3g}' if isinstance(v, (float, np.floating)) else str(v)) for v in r] for r in SA[cols].values]
        tb = ax.table(cellText=cells, colLabels=['Signal', 'Unit', 'Window', 'n', 'ICC', 'r', 'RMSE', 'MAE', 'Bias', 'LoA low', 'LoA high', 'Range Q', 'Range IMU', 'Grade'],
                      loc='upper left', cellLoc='left', colWidths=[0.24, 0.04, 0.15, 0.04, 0.05, 0.05, 0.05, 0.05, 0.05, 0.055, 0.055, 0.055, 0.06, 0.07])
        tb.auto_set_font_size(False); tb.set_fontsize(7.3); tb.scale(1, 1.6)
        for (r_, c_), cell in tb.get_celld().items():
            if r_ == 0: cell.set_facecolor('#1f4e79'); cell.get_text().set_color('white'); cell.get_text().set_fontweight('bold')
        fig.text(0.02, 0.04, 'Turning speed/heading/accelerations are absolute (not centred); upright trunk angles are mean-centred because Qualisys and IMU segment definitions differ. '
                 '† Qualisys sit-to-stand angle is an estimate.', fontsize=7.5, color='0.3')
        pdf.savefig(fig); plt.close(fig)
    print(f'Wrote {pdfp}')
    pd.set_option('display.width', 220)
    print(PV.round(3).to_string(index=False)); print(EV.round(3).to_string(index=False))
    print(SA.round(3)[['signal', 'n', 'ICC_A1', 'r', 'RMSE', 'bias', 'range_Q', 'range_IMU', 'grade']].to_string(index=False))
    print(STp.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
