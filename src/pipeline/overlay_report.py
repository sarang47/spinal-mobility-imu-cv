#!/usr/bin/env python3
"""
overlay_report.py
--------------------------------------------------------------------------
5MWT trial 2 - Qualisys vs smartphone camera vs IMU
Overlay report: gait kinematics, trunk, pelvis and lumbar spine on a common time axis (9-page PDF)

Inputs (all produced by the other scripts in this folder):
  Qualisys : full walk TSV + static TSV (true knee centre)          -> gait_camera_vs_qualisys.py functions
  Camera   : Sports2D output folder (pixel .trc), scaled from Qualisys head height  -> sports2d_cam2_metrics.py functions
  IMU      : Results_5MWT_Trial_2\\IMU (imu_trunk_pelvis.csv, qualisys_trunk_pelvis.csv, imu_steps.csv,
             shimmer3_D201_aligned_5MWT.csv)                       -> shimmer_vs_qualisys.py output

Run (Windows):
  cd C:\\gait
  py overlay_report.py
Output: Results_5MWT_Trial_2\\5MWT_trial2_Qualisys_Camera_IMU_overlays.pdf  (+ overlay_series.csv, overlay_stats.csv, overlay_steps.csv)
"""
import argparse, glob, os, sys, textwrap, warnings
import numpy as np, pandas as pd
from scipy.signal import butter, filtfilt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
warnings.filterwarnings('ignore', category=RuntimeWarning)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gait_camera_vs_qualisys import read_qualisys, qualisys_kinematics, icc_a1, _seg_filter          # noqa: E402
from sports2d_cam2_metrics import find_outputs, read_trc, camera_metrics, edge_mask, qualisys_scale  # noqa: E402

# =============================== CONFIG ===============================
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__))); from gait_paths import base as _base
BASE = _base()
QUALISYS_DIR = os.path.join(BASE, 'Qualisys', '5MWT')
RESULTS = os.path.join(BASE, 'Results_5MWT_Trial_2')
VIDEO = os.path.join(BASE, 'Videos', 'Camera_2', 'Cam_2_5MWT_Trial_2.mp4')
S2D_DIR = os.path.join(RESULTS, 'Sports2D_Cam2', 'sports2d_output')
IMU_DIR = os.path.join(RESULTS, 'IMU')
OFFSET = 13.969                 # Cam2 video time - Qualisys time (s)
TIME_RANGE_START = 16.0         # video second where the Sports2D time range starts
CAMERA_LABEL = 'Sports2D, Cam 2'
# ======================================================================

C = {'Qualisys': '#ea580c', 'Camera': '#16a34a', 'IMU': '#2563eb'}
LS = {'Qualisys': '-', 'Camera': '-', 'IMU': '--'}; LW = {'Qualisys': 2.2, 'Camera': 1.7, 'IMU': 1.7}
LAB = {'trunk_ap': ('AP trunk angle', '°'), 'trunk_ap_vel': ('AP trunk angular velocity', '°/s'),
       'pelvis_vert': ('Vertical pelvis displacement', 'cm'), 'pelvis_vert_vel': ('Vertical pelvis velocity', 'cm/s'),
       'hip_R': ('Hip flexion — right', '°'), 'hip_L': ('Hip flexion — left', '°'), 'knee_L': ('Knee flexion — left', '°'),
       'knee_R': ('Knee flexion — right', '°'), 'ankle_L': ('Ankle dorsiflexion — left', '°'), 'ankle_R': ('Ankle dorsiflexion — right', '°'),
       'hip_R_vel': ('Hip angular velocity — right', '°/s'), 'hip_L_vel': ('Hip angular velocity — left', '°/s'),
       'knee_L_vel': ('Knee angular velocity — left', '°/s'), 'knee_R_vel': ('Knee angular velocity — right', '°/s'),
       'ankle_L_vel': ('Ankle angular velocity — left', '°/s'), 'ankle_R_vel': ('Ankle angular velocity — right', '°/s'),
       'trunk_lat': ('Lateral trunk sway (T2)', '°'), 'lumbar_flex': ('Lumbar flexion (T12 rel. sacrum)', '°'),
       'pelvis_obl': ('Pelvic obliquity (sacrum)', '°'), 'pelvis_tilt': ('Pelvic tilt (sacrum)', '°'),
       'trunk_lat_vel': ('Lateral trunk angular velocity (T2)', '°/s'), 'lumbar_vel': ('Lumbar flexion angular velocity', '°/s'),
       'pelvis_obl_vel': ('Pelvic obliquity angular velocity', '°/s'), 'pelvis_tilt_vel': ('Pelvic tilt angular velocity', '°/s'),
       'trunk_lat_T12': ('Lateral trunk sway (T12 vs spine at T12)', '°'), 'trunk_ap_T12': ('AP trunk angle (T12 vs spine at T12)', '°'),
       'trunk_lat_T12_vel': ('Lateral trunk angular velocity (T12)', '°/s'), 'trunk_ap_T12_vel': ('AP trunk angular velocity (T12)', '°/s')}
CENTRED = {'trunk_ap', 'pelvis_vert', 'trunk_lat', 'pelvis_obl', 'pelvis_tilt', 'lumbar_flex', 'trunk_lat_T12', 'trunk_ap_T12'}
A4 = (11.69, 8.27)
plt.rcParams.update({'font.size': 8.5, 'axes.titlesize': 10, 'axes.titleweight': 'bold'})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tsv', default=None); ap.add_argument('--static', default=None)
    ap.add_argument('--s2d-dir', default=S2D_DIR); ap.add_argument('--imu-dir', default=IMU_DIR)
    ap.add_argument('--video', default=VIDEO); ap.add_argument('--offset', type=float, default=OFFSET)
    ap.add_argument('--time-range-start', type=float, default=TIME_RANGE_START)
    ap.add_argument('--camera-label', default=CAMERA_LABEL); ap.add_argument('--edge', type=float, default=80)
    ap.add_argument('--out', default=os.path.join(RESULTS, '5MWT_trial2_Qualisys_Camera_IMU_overlays.pdf'))
    a = ap.parse_args()
    if a.tsv is None:
        c = sorted(f for f in glob.glob(os.path.join(QUALISYS_DIR, '*.tsv')) if 'static' not in os.path.basename(f).lower())
        full = [f for f in c if 'full' in os.path.basename(f).lower()]
        if not c:
            sys.exit('No walk TSV in ' + QUALISYS_DIR)
        a.tsv = full[0] if full else c[0]
    if a.static is None:
        s = sorted(glob.glob(os.path.join(QUALISYS_DIR, '*tatic*.tsv')))
        a.static = s[0] if s else None
    print('Qualisys:', a.tsv); print('Static  :', a.static); print('Sports2D:', a.s2d_dir); print('IMU     :', a.imu_dir)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    outdir = os.path.dirname(os.path.abspath(a.out))

    # ---------------- Qualisys ----------------
    q, fq, _ = read_qualisys(a.tsv)
    Q, QE, q_speed, _ = qualisys_kinematics(q, fq, a.static)
    tq = Q.t.values
    b, bb = butter(4, 6 / (fq / 2))
    zq = _seg_filter(q[['WaistBack X', 'WaistBack Y', 'WaistBack Z']].values / 10.0, b, bb)[:, 2]     # cm
    tr0, tr1 = Q.attrs.get('tracked_s', (tq[0], tq[-1]))
    win = (tr0 + 0.1, tr1 - 0.1)

    # ---------------- Camera (Sports2D pixel .trc, Qualisys-height scale) ----------------
    trc_path, _ = find_outputs(a.s2d_dir)
    px_path = trc_path.replace('_m_', '_px_')
    if not os.path.isfile(px_path):
        sys.exit('Pixel .trc (*_px_*.trc) not found next to ' + trc_path)
    df, names = read_trc(px_path)
    if df.t.min() < a.time_range_start - 0.5:
        df['t'] = df.t + a.time_range_start
    width, img_h = 720, 1280
    try:
        import cv2
        cap = cv2.VideoCapture(a.video); ok_, im = cap.read()
        if ok_:
            img_h, width = im.shape[:2]
    except Exception:
        pass
    scale, h_m, h_px, _, _ = qualisys_scale(df, names, df.t.values, q, a.offset, width, a.edge)
    for n in names:
        df[f'{n}_X'] = df[f'{n}_X'] * scale; df[f'{n}_Y'] = (img_h - df[f'{n}_Y']) * scale
    fps = 1 / np.nanmedian(np.diff(df.t.values))
    Cm, CE, CST, cam_speed, info = camera_metrics(df, names, fps, edge_mask(trc_path, len(df), width, a.edge))
    tc = Cm.t_video.values - a.offset
    print(f'Camera scale {scale:.5f} m/px (Qualisys head height {h_m:.3f} m / {h_px:.0f} px)')

    # ---------------- IMU ----------------
    IA = pd.read_csv(os.path.join(a.imu_dir, 'imu_trunk_pelvis.csv'))
    QI = pd.read_csv(os.path.join(a.imu_dir, 'qualisys_trunk_pelvis.csv'))
    ISt = pd.read_csv(os.path.join(a.imu_dir, 'imu_steps.csv'))
    D = pd.read_csv(os.path.join(a.imu_dir, 'shimmer3_D201_aligned_5MWT.csv'))
    fs = 102.4; ts = D.qualisys_time_s.values; A = D[['ax', 'ay', 'az']].values
    g = A.mean(0); g /= np.linalg.norm(g); av = A @ g; av -= av.mean()
    bh, ah = butter(2, 0.4 / (fs / 2), 'high'); bl, al = butter(4, 6 / (fs / 2))
    vel = filtfilt(bh, ah, np.cumsum(filtfilt(bl, al, av)) / fs); pos = filtfilt(bh, ah, np.cumsum(vel) / fs) * 100
    zi = np.interp(tq, ts, pos)

    # ---------------- series (long format, each system on its own samples) ----------------
    rows = []
    def add(metric, system, t, y):
        t = np.asarray(t, float); y = np.asarray(y, float).copy()
        if system == 'Qualisys':                      # drop 0.05 s at both ends of each tracked stretch (filter edges)
            ok = np.isfinite(y); idx = np.where(ok)[0]
            if len(idx):
                for r in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
                    y[r[(t[r] < t[r[0]] + 0.05) | (t[r] > t[r[-1]] - 0.05)]] = np.nan
        for ti, yi in zip(t, y):
            if np.isfinite(yi) and win[0] <= ti <= win[1]:
                rows.append((metric, system, round(float(ti), 3), round(float(yi), 4)))
    grad = lambda t, x: np.gradient(x, t)
    def detr(t, x):
        m = np.isfinite(x)
        if m.sum() < 3:
            return x
        p = np.polyfit(t[m], x[m], 1); return x - np.polyval(p, t)
    centre = lambda x: x - np.nanmean(x)
    # three-way
    add('trunk_ap', 'Qualisys', tq, centre(Q.trunk_ap.values)); add('trunk_ap', 'Camera', tc, centre(Cm.trunk_ap.values))
    ia_ap = np.interp(tq, IA.t, IA.T12_ap, left=np.nan, right=np.nan); add('trunk_ap', 'IMU', tq, centre(ia_ap))
    add('trunk_ap_vel', 'Qualisys', tq, grad(tq, Q.trunk_ap.values)); add('trunk_ap_vel', 'Camera', tc, grad(tc, Cm.trunk_ap.values))
    add('trunk_ap_vel', 'IMU', tq, np.interp(tq, IA.t, IA.T12_ap_vel, left=np.nan, right=np.nan))
    m = (tq >= win[0]) & (tq <= win[1])
    zq_d = np.where(m, detr(np.where(m, tq, np.nan), np.where(m, zq, np.nan)), np.nan)
    zc = Cm.hip_y.values * 100; zc_d = detr(tc, zc)
    zi_d = np.where(m, detr(np.where(m, tq, np.nan), np.where(m, zi, np.nan)), np.nan)
    add('pelvis_vert', 'Qualisys', tq, zq_d); add('pelvis_vert', 'Camera', tc, zc_d); add('pelvis_vert', 'IMU', tq, zi_d)
    add('pelvis_vert_vel', 'Qualisys', tq, grad(tq, zq_d)); add('pelvis_vert_vel', 'Camera', tc, grad(tc, zc_d)); add('pelvis_vert_vel', 'IMU', tq, grad(tq, zi_d))
    # Qualisys vs camera
    for j in ('hip', 'knee', 'ankle'):
        for s_ in 'LR':
            k = f'{j}_{s_}'
            add(k, 'Qualisys', tq, Q[k].values); add(k, 'Camera', tc, Cm[k].values)
            add(k + '_vel', 'Qualisys', tq, grad(tq, Q[k].values)); add(k + '_vel', 'Camera', tc, grad(tc, Cm[k].values))
    # Qualisys vs IMU (both on the Qualisys samples written by shimmer_vs_qualisys.py)
    ii = lambda col: np.interp(QI.t, IA.t, IA[col], left=np.nan, right=np.nan)
    for key, qc_, ic_ in [('trunk_lat', 'T2_lateral', 'T2_lateral'), ('lumbar_flex', 'lumbar_flex', 'lumbar_flex'),
                          ('trunk_lat_T12', 'T12_lateral', 'T12_lateral'), ('trunk_ap_T12', 'T12_ap', 'T12_ap'),
                          ('pelvis_obl', 'pelvis_obliquity', 'pelvis_obliquity'), ('pelvis_tilt', 'pelvis_tilt', 'pelvis_tilt')]:
        qv = QI[qc_].values; iv = ii(ic_); ok = np.isfinite(qv)
        add(key, 'Qualisys', QI.t.values, qv - np.nanmean(qv)); add(key, 'IMU', QI.t.values, iv - np.nanmean(iv[ok]))
    for key, qc_, ic_ in [('trunk_lat_vel', 'T2_lateral_vel', 'T2_lateral_vel'), ('lumbar_vel', 'lumbar_flex_vel', 'lumbar_flex_vel'),
                          ('trunk_lat_T12_vel', 'T12_lateral_vel', 'T12_lateral_vel'), ('trunk_ap_T12_vel', 'T12_ap_vel', 'T12_ap_vel'),
                          ('pelvis_obl_vel', 'pelvis_obliquity_vel', 'pelvis_obliquity_vel'), ('pelvis_tilt_vel', 'pelvis_tilt_vel', 'pelvis_tilt_vel')]:
        add(key, 'Qualisys', QI.t.values, QI[qc_].values); add(key, 'IMU', QI.t.values, ii(ic_))
    S = pd.DataFrame(rows, columns=['metric', 'system', 't', 'value'])
    S.to_csv(os.path.join(outdir, 'overlay_series.csv'), index=False)

    # ---------------- statistics vs Qualisys on the other system's samples ----------------
    st = []
    for (mt, sy), g_ in S.groupby(['metric', 'system']):
        if sy == 'Qualisys':
            continue
        qq = S[(S.metric == mt) & (S.system == 'Qualisys')].sort_values('t')
        if len(qq) < 3 or len(g_) < 3:
            continue
        ref = np.interp(g_.t, qq.t, qq.value, left=np.nan, right=np.nan); val = g_.value.values
        ok = np.isfinite(ref)
        # do not interpolate across Qualisys gaps
        gap = np.interp(g_.t, qq.t.values[:-1], np.diff(qq.t.values), left=1, right=1) > 0.05
        ok &= ~gap
        ref, val = ref[ok], val[ok]
        if len(ref) < 3:
            continue
        if mt in CENTRED:
            ref = ref - ref.mean(); val = val - val.mean()
        d = val - ref
        st.append(dict(metric=mt, system=sy, n=len(d), qualisys_range=round(np.ptp(ref), 2), system_range=round(np.ptp(val), 2),
                       range_diff=round(np.ptp(val) - np.ptp(ref), 2), bias=round(d.mean(), 2), rmse=round(np.sqrt((d ** 2).mean()), 2),
                       mae=round(np.abs(d).mean(), 2), r=round(np.corrcoef(ref, val)[0, 1], 2), icc=round(icc_a1(ref, val), 2)))
    ST = pd.DataFrame(st); ST.to_csv(os.path.join(outdir, 'overlay_stats.csv'), index=False)

    # ---------------- steps ----------------
    hs = QE[QE.event == 'HS'].sort_values('t').reset_index(drop=True)
    sp = []
    for i in range(len(hs) - 1):
        if hs.side[i] == hs.side[i + 1]:
            continue
        lab = f'{hs.side[i]}→{hs.side[i + 1]} ({hs.t[i + 1]:.2f} s)'; t1 = hs.t[i + 1]
        stt, sl = hs.t[i + 1] - hs.t[i], hs.pos_m[i + 1] - hs.pos_m[i]
        sp.append(dict(step=lab, system='Qualisys', heel_strike=t1, step_length=sl, step_time=stt, speed=sl / stt))
        if len(CST):
            j = (CST.t1_video - a.offset - t1).abs().idxmin(); r = CST.loc[j]
            if abs(r.t1_video - a.offset - t1) < 0.25:
                sp.append(dict(step=lab, system='Camera', heel_strike=r.t1_video - a.offset, step_length=r.step_length, step_time=r.step_time,
                               speed=r.step_length / r.step_time))
        j = (ISt.t1 - t1).abs().idxmin(); r = ISt.loc[j]
        if abs(r.t1 - t1) < 0.3:
            sp.append(dict(step=lab, system='IMU', heel_strike=r.t1, step_length=r.step_length, step_time=r.step_time, speed=r.speed))
    SP = pd.DataFrame(sp); SP.to_csv(os.path.join(outdir, 'overlay_steps.csv'), index=False)

    # ---------------- PDF ----------------
    cam_lab = f'Camera ({a.camera_label})'
    title_line = f'5MWT trial 2 — Qualisys vs smartphone camera ({a.camera_label}) vs IMU (Shimmer)'
    def footer(fig, n):
        fig.text(0.5, 0.015, f'{title_line}   ·   page {n}', ha='center', fontsize=7, color='0.45')
    def chart(ax, mt):
        d = S[S.metric == mt]
        for sy in ('Qualisys', 'Camera', 'IMU'):
            gg = d[d.system == sy].sort_values('t')
            if gg.empty:
                continue
            t = gg.t.values; v = gg.value.values.astype(float); br = np.where(np.diff(t) > 0.06)[0] + 1
            ax.plot(np.insert(t, br, np.nan), np.insert(v, br, np.nan), LS[sy], color=C[sy], lw=LW[sy], label=sy)
        lab, u = LAB[mt]; ax.set_title(lab, loc='left'); ax.set_ylabel(u); ax.grid(alpha=.25); ax.set_xlim(*win)
        if ax.get_ylim()[0] < 0 < ax.get_ylim()[1]:
            ax.axhline(0, color='0.6', lw=.6, ls=':')
        lines = [f"{r.system}: ICC {r.icc:.2f} · RMSE {r.rmse:g} {u} · range diff {r.range_diff:+g} {u}".replace('+-', '−') for r in ST[ST.metric == mt].itertuples()]
        ax.text(0.01, -0.2, '\n'.join(lines), transform=ax.transAxes, va='top', fontsize=7.5, color='0.25')
    def grid_page(pdf, n, title, sub, metrics, ncols):
        nrows = int(np.ceil(len(metrics) / ncols)); fig, axs = plt.subplots(nrows, ncols, figsize=A4); axs = np.atleast_1d(axs).ravel()
        for ax, mt in zip(axs, metrics):
            chart(ax, mt); ax.set_xlabel('Time (s, Qualisys clock)', fontsize=7.5)
        for ax in axs[len(metrics):]:
            ax.axis('off')
        hs_ = {}
        for ax in axs[:len(metrics)]:
            for hh, ll in zip(*ax.get_legend_handles_labels()):
                hs_.setdefault(ll, hh)
        order = [k for k in ('Qualisys', 'Camera', 'IMU') if k in hs_]
        names_ = {'Qualisys': 'Qualisys (markers, reference)', 'Camera': cam_lab, 'IMU': 'IMU (Shimmer)'}
        fig.legend([hs_[k] for k in order], [names_[k] for k in order], loc='upper left', ncol=3, fontsize=8.5, frameon=False, bbox_to_anchor=(0.015, 0.885))
        fig.suptitle(title, x=0.02, ha='left', y=0.975, fontsize=13, fontweight='bold')
        fig.text(0.02, 0.935, textwrap.fill(sub, 190), fontsize=8.5, color='0.35', va='top')
        fig.subplots_adjust(left=0.06, right=0.98, top=0.82, bottom=0.12, hspace=0.75 if nrows > 1 else 0.4, wspace=0.22)
        footer(fig, n); pdf.savefig(fig); plt.close(fig)

    nq_steps = (SP.system == 'Qualisys').sum(); nc_steps = (SP.system == 'Camera').sum()
    with PdfPages(a.out) as pdf:
        fig = plt.figure(figsize=A4)
        fig.text(0.06, 0.88, '5MWT trial 2 — Qualisys vs smartphone camera vs IMU', fontsize=20, fontweight='bold')
        fig.text(0.06, 0.84, 'Overlay report: gait kinematics, trunk, pelvis and lumbar spine on a common time axis', fontsize=11, color='0.35')
        ang = ST[~ST.metric.str.endswith('_vel') & (ST.metric != 'pelvis_vert')]
        best = lambda sy: ang[ang.system == sy].sort_values('icc', ascending=False).iloc[0]
        bc, bi = best('Camera'), best('IMU')
        lc = lambda mt: LAB[mt][0][0].lower() + LAB[mt][0][1:]
        txt = [('Systems', f'Qualisys (marker-based, reference; full walk export, knee centre from the static trial) · Smartphone camera: {a.camera_label} '
                           '(RTMLib HALPE-26 keypoints, right-side view) · IMU: Shimmer3 at T2 (0802), T12 (4B38) and sacrum (D201)'),
               ('Closest agreement', f'Camera: {lc(bc.metric)} (ICC {bc.icc:.2f}, RMSE {bc.rmse:g}°).  IMU: {lc(bi.metric)} (ICC {bi.icc:.2f}, RMSE {bi.rmse:g}°).'),
               ('Walk analysed', f'Qualisys tracked {tr0:.2f}–{tr1:.2f} s (capture volume); speed {q_speed:.2f} m/s; {nq_steps} Qualisys steps, {nc_steps} complete camera step(s).'),
               ('Three-way measures', 'AP trunk angle and angular velocity, vertical pelvis displacement and velocity, step length / time / speed.'),
               ('Camera only', 'Hip, knee and ankle angles and angular velocities (the IMUs have no leg sensors).'),
               ('IMU only', 'Lateral trunk sway, lumbar flexion (T12 relative to sacrum), pelvic obliquity and tilt, and their angular velocities.'),
               ('Contents', 'p2 Three-way overlays · p3 Step-by-step · p4–5 Qualisys vs camera (angles, velocities) · p6–7 Qualisys vs IMU (angles, velocities) · '
                            'p8 Agreement statistics · p9 Methods and caveats')]
        y = 0.78
        for k_, v_ in txt:
            w = textwrap.fill(v_, 125); fig.text(0.06, y, k_, fontsize=9.5, fontweight='bold', va='top'); fig.text(0.22, y, w, fontsize=9.5, va='top')
            y -= 0.045 + 0.025 * w.count('\n')
        ax = fig.add_axes([0.30, 0.06, 0.64, 0.33])
        k = ST[~ST.metric.str.endswith('_vel')].copy(); k = k[~((k.metric == 'pelvis_vert') & (k.system == 'IMU'))].sort_values('icc')
        k['lab'] = k.metric.map(lambda mt: LAB[mt][0]) + ' (' + k.system + ')'
        ax.barh(k.lab, k.icc.clip(lower=0), color=[C[s_] for s_ in k.system]); ax.set_xlim(0, 1)
        ax.axvline(0.75, color='0.5', ls=':', lw=.8); ax.axvline(0.9, color='0.5', ls=':', lw=.8)
        ax.set_title('Agreement with Qualisys by measure (angles and displacements, ICC(A,1))', loc='left'); ax.tick_params(axis='y', labelsize=7.5)
        for i, v in enumerate(k.icc):
            ax.text(max(v, 0) + 0.01, i, f'{v:.2f}', va='center', fontsize=7)
        ax.text(0.755, len(k) - 0.3, 'good', fontsize=7, color='0.4'); ax.text(0.905, len(k) - 0.3, 'excellent', fontsize=7, color='0.4')
        footer(fig, 1); pdf.savefig(fig); plt.close(fig)

        grid_page(pdf, 2, '1. All three systems together',
                  'Sagittal trunk motion and the vertical bounce of the pelvis, the only movement curves all three systems capture. Angles/displacements are mean-centred because '
                  'each system defines trunk and pelvis differently. The IMU clock was synced on sacrum acceleration, so its pelvis curve agrees partly by construction.',
                  ['trunk_ap', 'trunk_ap_vel', 'pelvis_vert', 'pelvis_vert_vel'], 2)

        fig = plt.figure(figsize=A4); fig.suptitle('2. Step by step', x=0.02, ha='left', y=0.975, fontsize=13, fontweight='bold')
        fig.text(0.02, 0.935, textwrap.fill(f'Each step from heel strike to the next heel strike. Cam 2 sees {nc_steps} complete step(s) away from the image edges. '
                              'The last Qualisys heel strike uses heel velocity (sacrum out of the capture volume). IMU step length: inverted pendulum ×1.25.', 190),
                 fontsize=8.5, color='0.35', va='top')
        steps = list(dict.fromkeys(SP.step))
        for i, (f_, u) in enumerate([('step_length', 'm'), ('step_time', 's'), ('speed', 'm/s')]):
            ax = fig.add_axes([0.06 + i * 0.32, 0.50, 0.27, 0.36]); w = 0.26
            for j, sy in enumerate(('Qualisys', 'Camera', 'IMU')):
                gg = SP[SP.system == sy].set_index('step').reindex(steps)[f_]
                xs = np.arange(len(steps)) + (j - 1) * w; ax.bar(xs, gg.values, w, color=C[sy], label=sy)
                for xx, vv in zip(xs, gg.values):
                    if np.isfinite(vv):
                        ax.text(xx, vv, f'{vv:.2f}', ha='center', va='bottom', fontsize=6)
            ax.set_xticks(range(len(steps)), [s_.split(' (')[0] for s_ in steps], fontsize=7)
            vals = SP[f_].dropna(); ax.set_ylim(vals.min() * 0.85, vals.max() * 1.06)
            ax.set_title({'step_length': 'Step length', 'step_time': 'Step time', 'speed': 'Speed'}[f_] + f' ({u})', loc='left'); ax.grid(alpha=.25, axis='y')
            if i == 0:
                ax.legend(fontsize=7, loc='lower left')
        ax = fig.add_axes([0.06, 0.06, 0.88, 0.36]); ax.axis('off')
        cells = [[r.step, r.system] + [f'{v:.3f}' for v in (r.heel_strike, r.step_length, r.step_time, r.speed)] for r in SP.itertuples()]
        tb = ax.table(cellText=cells, colLabels=['Step', 'System', 'Heel strike (s)', 'Step length (m)', 'Step time (s)', 'Speed (m/s)'], loc='upper center', cellLoc='center')
        tb.auto_set_font_size(False); tb.set_fontsize(8); tb.scale(1, 1.2)
        for (r_, c_), cell in tb.get_celld().items():
            if r_ == 0:
                cell.set_facecolor('#f3f3f3'); cell.set_text_props(fontweight='bold')
        footer(fig, 3); pdf.savefig(fig); plt.close(fig)

        grid_page(pdf, 4, '3a. Qualisys vs camera — joint angles',
                  'Sagittal-plane angles from the Cam 2 side view (2D). Qualisys knee centre = midpoint of the outer and (static-calibrated) inner knee markers. '
                  'Gaps are frames where the leg was at the image edge.', ['hip_R', 'hip_L', 'knee_L', 'knee_R', 'ankle_L', 'ankle_R'], 3)
        grid_page(pdf, 5, '3b. Qualisys vs camera — joint angular velocities', 'Derivatives of the filtered joint angles (6 Hz low-pass).',
                  ['hip_R_vel', 'hip_L_vel', 'knee_L_vel', 'knee_R_vel', 'ankle_L_vel', 'ankle_R_vel'], 3)
        grid_page(pdf, 6, '4a. Qualisys vs IMU — trunk sway, lumbar spine, pelvis',
                  'Mean-centred angles: the IMU starting orientation was taken from Qualisys, so shape and amplitude are compared. Pelvic obliquity has gaps where the '
                  'Qualisys left waist marker was missing. T12 sensor is compared with the local spine direction at T12 (mean of the sacrum–T12 and T12–T2 lines).',
                  ['trunk_lat', 'trunk_lat_T12', 'trunk_ap_T12', 'lumbar_flex', 'pelvis_obl', 'pelvis_tilt'], 3)
        grid_page(pdf, 7, '4b. Qualisys vs IMU — angular velocities',
                  'IMU angular velocity from the gyroscope; Qualisys from differentiated marker angles (peaks inflated by differentiation noise).',
                  ['trunk_lat_vel', 'trunk_lat_T12_vel', 'trunk_ap_T12_vel', 'lumbar_vel', 'pelvis_obl_vel', 'pelvis_tilt_vel'], 3)

        fig = plt.figure(figsize=A4); fig.suptitle('5. Agreement statistics vs Qualisys', x=0.02, ha='left', y=0.975, fontsize=13, fontweight='bold')
        fig.text(0.02, 0.935, textwrap.fill('Frame-by-frame over the Qualisys tracked walk (camera: frames in view only). ICC = ICC(A,1), two-way absolute agreement. '
                              'Range = peak-to-peak amplitude; differences are system − Qualisys.', 190), fontsize=8.5, color='0.35', va='top')
        T = ST.copy(); T['Measure'] = T.metric.map(lambda mt: LAB[mt][0]); T['Unit'] = T.metric.map(lambda mt: LAB[mt][1])
        T = T.sort_values(['system', 'icc'], ascending=[True, False])
        cols = ['Measure', 'system', 'Unit', 'icc', 'r', 'rmse', 'mae', 'bias', 'qualisys_range', 'system_range', 'range_diff', 'n']
        fmt = lambda v: '0' if abs(v) < 0.005 else f'{v:g}'
        cells = [[str(r[c_]) if c_ in ('Measure', 'system', 'Unit', 'n') else fmt(r[c_]) for c_ in cols] for _, r in T.iterrows()]
        ax = fig.add_axes([0.02, 0.04, 0.96, 0.87]); ax.axis('off')
        tb = ax.table(cellText=cells, colLabels=['Measure', 'System', 'Unit', 'ICC', 'r', 'RMSE', 'MAE', 'Bias', 'Range Q', 'Range sys', 'Range diff', 'Frames'],
                      loc='upper center', cellLoc='center', colWidths=[0.24, 0.07, 0.05] + [0.07] * 9)
        tb.auto_set_font_size(False); tb.set_fontsize(7.5); tb.scale(1, 1.12)
        for (r_, c_), cell in tb.get_celld().items():
            if r_ == 0:
                cell.set_facecolor('#f3f3f3'); cell.set_text_props(fontweight='bold')
            elif c_ == 3:
                v = float(cells[r_ - 1][3]); cell.set_facecolor('#dcfce7' if v >= 0.9 else '#fef9c3' if v >= 0.75 else '#fee2e2')
        footer(fig, 8); pdf.savefig(fig); plt.close(fig)

        fig = plt.figure(figsize=A4); fig.suptitle('6. Methods and caveats', x=0.02, ha='left', y=0.975, fontsize=13, fontweight='bold')
        notes = [f'Data: one 5MWT trial from one participant. Qualisys full export (1000 frames, 100 Hz); markers tracked only {tr0:.2f}–{tr1:.2f} s, the part of the walkway inside the '
                 f'capture volume (sacrum travel {abs(np.nanmax(q["WaistBack X"]) - np.nanmin(q["WaistBack X"])) / 1000:.2f} m). No values are extrapolated outside the tracked frames.',
                 'Qualisys: lab-sagittal angles from markers, 6 Hz low-pass per tracked stretch; hip-joint centre by Harrington regression; knee centre = midpoint of KneeOut and '
                 'KneeIn, with KneeIn rebuilt from the thigh markers using the static trial (knee width 121–122 mm). Heel strikes by the Zeni method; the last one by heel '
                 'velocity, calibrated against Zeni events in the same trial.',
                 f'Camera: {a.camera_label}, RTMLib HALPE-26 keypoints, 6 Hz low-pass; frames with leg keypoints within {a.edge:.0f} px of the image edge excluded. '
                 f'Metres from {scale:.5f} m/px = Qualisys head-marker height ({h_m:.3f} m) / camera head-to-heel ({h_px:.0f} px); the checkerboard gives 0.00326 m/px '
                 'independently. Camera speed and step length are therefore scaled from Qualisys; angles and timing are not.',
                 f'Synchronisation: Cam 2 video − Qualisys = {a.offset:.3f} s (gait events). Shimmer aligned by cross-correlating sacrum/trunk acceleration (check ±10 ms).',
                 'IMU: sensor-to-segment orientation calibrated against Qualisys at clip start, then gyro integration with drift removed within the clip. '
                 'Wide-range accelerometer used (low-noise accelerometers and the T2 wide-range accelerometer miscalibrated; T2 uses the gyroscope only).',
                 'Definitions differ: trunk = T12–T2 (Qualisys), neck–mid-hip (camera), T12 sensor (IMU); pelvis vertical = sacrum marker, camera mid-hip, sacrum IMU. '
                 'Trunk and pelvis curves are therefore mean-centred.',
                 'Agreement by construction: the IMU vertical pelvis curve uses the signal used for synchronisation, so its agreement is not independent evidence.',
                 'Statistics are within-trial, frame-wise agreement (ICC(A,1), r, RMSE, MAE, bias, range difference) — not reliability estimates; more trials and participants are needed.',
                 'Interpretation: ICC ≥ 0.90 excellent, 0.75–0.90 good, 0.50–0.75 moderate, < 0.50 poor (Koo & Li, 2016).']
        y = 0.88
        for t_ in notes:
            w = textwrap.fill(t_, 150); fig.text(0.04, y, '•', fontsize=10, va='top'); fig.text(0.06, y, w, fontsize=9.5, va='top')
            y -= 0.04 + 0.028 * w.count('\n')
        footer(fig, 9); pdf.savefig(fig); plt.close(fig)
    pd.set_option('display.width', 200)
    print(ST.sort_values(['system', 'icc'], ascending=[True, False]).to_string(index=False))
    print(SP.round(3).to_string(index=False))
    print('Wrote', a.out)


if __name__ == '__main__':
    main()
