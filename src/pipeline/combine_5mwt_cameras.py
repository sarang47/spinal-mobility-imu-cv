#!/usr/bin/env python3
"""
combine_5mwt_cameras.py  -  5MWT trial 2: Cam1 + Cam2 + Cam3 joined on the Qualisys clock
--------------------------------------------------------------------------------------------
The three cameras stand one after another along the walkway (Cam1 at the start, Cam2 in the
middle, Cam3 at the end), so each sees only 1-1.5 s of the walk. Joined on the Qualisys clock
they see the whole Qualisys capture. This script, as done for the TUG:

  1. reads each camera's joint angles already on the Qualisys clock
     (<cam>\\report\\<cam>_angles.csv, written by run_all_5MWT_trial2.py / gait_camera_vs_qualisys.py)
  2. joins them into one camera series: where two cameras overlap, the one with the better
     single-camera agreement for that joint is kept (default order Cam2 > Cam1 > Cam3)
  3. pools heel strikes / toe-offs from all cameras (events at the image edge are dropped when
     another camera saw the same event) and matches them to Qualisys
  4. compares Cam2 alone with the joined cameras: coverage, ICC(A,1), r, RMSE, bias, step times
Outputs (in <results>\\Combined_cameras):
  5MWT_combined_cameras_overlays.pdf      overlays + tables
  combined_cameras_series.csv              joined series (t, camera, joint, value, Qualisys)
  combined_vs_cam2_agreement.csv           frame-wise agreement, Cam2 only vs joined
  combined_cameras_steps.csv               pooled heel strikes and step times vs Qualisys

  py combine_5mwt_cameras.py                     (uses the default results folder)
  py combine_5mwt_cameras.py --results D:\\other\\Results_5MWT_Trial_2
"""
import os, argparse, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
warnings.filterwarnings('ignore')

import sys as _s; _s.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from gait_paths import base as _base
RESULTS = os.environ.get('GAIT_R5') or os.path.join(_base(), 'Results_5MWT_Trial_2')
CAMS = ['Cam1', 'Cam2', 'Cam3']
KEYS = ['hip_L', 'hip_R', 'knee_L', 'knee_R', 'ankle_L', 'ankle_R', 'trunk_ap']
LABEL = {'hip_L': 'Hip flexion L', 'hip_R': 'Hip flexion R', 'knee_L': 'Knee flexion L', 'knee_R': 'Knee flexion R',
         'ankle_L': 'Ankle dorsiflexion L', 'ankle_R': 'Ankle dorsiflexion R', 'trunk_ap': 'AP trunk angle (centred)'}
QC = '#d95f02'
CAMC = {'Cam1': '#4c72b0', 'Cam2': '#7570b3', 'Cam3': '#2a9d8f'}


def icc_a1(x, y):
    X = np.column_stack([x, y]); n, k = X.shape
    if n < 3:
        return np.nan
    gm = X.mean(); msr = k * ((X.mean(1) - gm) ** 2).sum() / (n - 1); msc = n * ((X.mean(0) - gm) ** 2).sum() / (k - 1)
    sse = ((X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + gm) ** 2).sum(); mse = sse / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def agree(q, c):
    q, c = np.asarray(q, float), np.asarray(c, float); m = ~np.isnan(q) & ~np.isnan(c); q, c = q[m], c[m]
    if len(q) < 5:
        return dict(n=len(q))
    d = c - q
    return dict(n=len(q), ICC_A1=icc_a1(q, c), r=np.corrcoef(q, c)[0, 1], RMSE=np.sqrt((d ** 2).mean()), bias=d.mean(),
                Q_range=np.ptp(q), cam_range=np.ptp(c))


def grade(v):
    return '' if not np.isfinite(v) else 'excellent' if v >= .9 else 'good' if v >= .75 else 'moderate' if v >= .5 else 'poor'


def load_sports2d(results):
    """Sports2D per-camera outputs of sports2d_cam2_metrics.py --cam CamN (folder Sports2D_CamN), put in the same form."""
    A, E = {}, {}
    for c in CAMS:
        d = os.path.join(results, f'Sports2D_{c}')
        p = os.path.join(d, f'{c}_sports2d_angles_vs_qualisys.csv')
        if not os.path.isfile(p):
            continue
        x = pd.read_csv(p).rename(columns={'t_q': 't'})
        for k in KEYS:
            if k not in x:
                x[k] = np.nan
            if f'Q_{k}' not in x:
                x[f'Q_{k}'] = np.nan
        A[c] = x
        p = os.path.join(d, f'{c}_sports2d_events.csv')
        if os.path.isfile(p):
            e = pd.read_csv(p).rename(columns={'t': 't_old'}).rename(columns={'t_q': 't'})
            e['at_edge'] = False                    # Sports2D script already drops events near the image edge
            E[c] = e
    if not A:
        raise SystemExit(f'No Sports2D_<cam>\\<cam>_sports2d_angles_vs_qualisys.csv under {results}. Run sports2d_cam2_metrics.py --cam ... first.')
    return A, E


def load_hybrid(results):
    """Joint angles from Sports2D; heel strikes pooled from Sports2D and RTMLib (<cam>\\report\\<cam>_events.csv).
    RTMLib events are moved onto the Sports2D clock of the same camera (each run has its own video-to-Qualisys offset)."""
    A, E = load_sports2d(results)
    for c in CAMS:
        ang = os.path.join(results, c, 'report', f'{c}_angles.csv'); evp = os.path.join(results, c, 'report', f'{c}_events.csv')
        if c not in A or not (os.path.isfile(ang) and os.path.isfile(evp)):
            continue
        r = pd.read_csv(ang, usecols=['t', 'video_t']).dropna()
        off_rtm = float(np.median(r.video_t - r.t))
        s = A[c][['t', 't_video']].dropna() if 't_video' in A[c] else None
        off_s2d = float(np.median(s.t_video - s.t)) if s is not None and len(s) else off_rtm
        e = pd.read_csv(evp)
        e['t'] = e.t + off_rtm - off_s2d
        e['diff_ms'] = 1000 * (e.t - e.qualisys_t)
        e['source'] = 'RTMLib'
        E[c] = pd.concat([E.get(c, pd.DataFrame()).assign(source='Sports2D'), e], ignore_index=True)
        print(f'{c}: RTMLib events moved by {1000 * (off_rtm - off_s2d):+.0f} ms onto the Sports2D clock')
    return A, E


def load(results):
    A, E = {}, {}
    for c in CAMS:
        p = os.path.join(results, c, 'report', f'{c}_angles.csv')
        if os.path.isfile(p):
            A[c] = pd.read_csv(p)
        p = os.path.join(results, c, 'report', f'{c}_events.csv')
        if os.path.isfile(p):
            E[c] = pd.read_csv(p)
    if not A:
        raise SystemExit(f'No <cam>\\report\\<cam>_angles.csv found under {results}. Run run_all_5MWT_trial2.py first.')
    return A, E


def refine_sync(A, E, max_lag=0.2, min_overlap=0.6):
    """Per camera, the clock shift (s) that best lines up hip and knee angles with Qualisys (as done for the TUG).
    Qualisys is re-sampled at the shifted camera times; heel-strike times are shifted the same way."""
    out = {}
    for c, d in A.items():
        seen = d.t[d[['hip_L', 'hip_R', 'knee_L', 'knee_R']].notna().any(axis=1) & d[['Q_hip_L', 'Q_hip_R']].notna().any(axis=1)]
        if len(seen) < 2 or np.ptp(seen) < min_overlap:      # too little overlap with Qualisys to fit a shift reliably
            out[c] = 0.0; continue
        lags = np.arange(-max_lag, max_lag + 1e-9, 0.005); cost = []
        for L in lags:
            e = []
            for k in ('hip_L', 'hip_R', 'knee_L', 'knee_R'):
                q = d[['t', f'Q_{k}']].dropna()
                if len(q) < 10 or k not in d:
                    continue
                m = d[k].notna() & (d.t - L >= q.t.min()) & (d.t - L <= q.t.max())
                if m.sum() < 8:
                    continue
                qi = np.interp(d.t[m] - L, q.t, q[f'Q_{k}']); e.append(np.mean((d[k][m] - qi) ** 2))
            cost.append(np.mean(e) if e else np.nan)
        cost = np.array(cost)
        if np.all(np.isnan(cost)):
            out[c] = 0.0; continue
        L = float(lags[np.nanargmin(cost)]); out[c] = L
        nd = d.copy()
        for k in KEYS:
            q = d[['t', f'Q_{k}']].dropna()
            if f'Q_{k}' in d and len(q) > 3:
                tt = d.t - L; v = np.interp(tt, q.t, q[f'Q_{k}']); v[(tt < q.t.min()) | (tt > q.t.max())] = np.nan
                nd[f'Q_{k}'] = v
        nd['t'] = d.t - L; A[c] = nd
        if c in E:
            E[c] = E[c].assign(t=E[c].t - L, diff_ms=E[c].diff_ms - 1000 * L)
    return out


def qualisys_window(A):
    t = np.concatenate([a.t[a[[f'Q_{k}' for k in KEYS if f'Q_{k}' in a]].notna().any(axis=1)].values for a in A.values()])
    return float(np.nanmin(t)), float(np.nanmax(t))


def join(A, single):
    """One camera series per joint. In overlaps keep the camera with the higher single-camera ICC for that joint."""
    rows = []
    for k in KEYS:
        order = sorted(A, key=lambda c: -np.nan_to_num(single.get((c, k), {}).get('ICC_A1', np.nan), nan=-9))
        taken = np.array([])
        for c in order:
            a = A[c]
            if k not in a:
                continue
            s = a[a[k].notna() & a[f'Q_{k}'].notna()][['t', k, f'Q_{k}']].copy()
            if len(taken):
                s = s[np.min(np.abs(s.t.values[:, None] - taken[None, :]), axis=1) > 0.02]
            if not len(s):
                continue
            cam, q = s[k].values.astype(float), s[f'Q_{k}'].values.astype(float)
            if k == 'trunk_ap':                       # each camera sees the trunk from its own angle: centre per camera
                cam, q = cam - cam.mean(), q - q.mean()
            rows.append(pd.DataFrame(dict(t=s.t.values, camera=c, joint=k, value=cam, qualisys=q)))
            taken = np.concatenate([taken, s.t.values])
    return pd.concat(rows, ignore_index=True).sort_values(['joint', 't'])


def pooled_events(E, tq0, tq1):
    ev = pd.concat([e.assign(camera=c) for c, e in E.items()], ignore_index=True)
    hs = ev[ev.event == 'HS'].sort_values('t').reset_index(drop=True)
    keep = []
    src = hs['source'] if 'source' in hs else pd.Series('', index=hs.index)
    rank = lambda j: (bool(hs.at_edge[j]), src[j] != 'Sports2D', j)     # same event twice: not at the edge, then Sports2D, then first
    for i, r in hs.iterrows():                    # same event seen by two cameras or two pose methods (same side, within 0.25 s)
        twins = hs.index[(hs.index != i) & (hs.side == r.side) & ((hs.t - r.t).abs() < 0.25)]
        if any(rank(j) < rank(i) for j in twins):
            continue
        keep.append(i)
    hs = hs.loc[keep].reset_index(drop=True)
    hs['in_qualisys'] = hs.qualisys_t.notna()
    hs['step_time_cam'] = hs.t.diff(); hs['step_time_Q'] = hs.qualisys_t.diff()
    bad = (hs.side == hs.side.shift()) | hs.at_edge | hs.at_edge.shift(fill_value=False)   # missed event or edge event: no step
    hs.loc[bad, ['step_time_cam', 'step_time_Q']] = np.nan
    hs['stride_time_cam'] = np.nan; hs['stride_time_Q'] = np.nan                         # same foot, across cameras
    for i, r in hs.iterrows():
        if r.at_edge:
            continue
        prev = hs[(hs.index < i) & (hs.side == r.side) & ~hs.at_edge]
        if len(prev) and 0.8 < r.t - prev.t.iloc[-1] < 1.6:
            hs.loc[i, 'stride_time_cam'] = r.t - prev.t.iloc[-1]; hs.loc[i, 'stride_time_Q'] = r.qualisys_t - prev.qualisys_t.iloc[-1]
    return hs


def spatiotemporal_summary(results, H, st, sr, tq0, tq1, min_overlap=0.6):
    """Gait speed, step time, cadence, step length, stride time and heel-strike timing: Qualisys and IMU means over the
    steps in the Qualisys capture (overlay_steps.csv of overlay_report.py); cameras from the RTMLib results:
    speed and step length = mean of the cameras whose pass overlaps the Qualisys capture by >= min_overlap s
    (<cam>\\report\\<cam>_spatiotemporal.csv), timing from the heel strikes pooled across cameras."""
    ov = os.path.join(results, 'overlay_steps.csv')
    O = pd.read_csv(ov) if os.path.isfile(ov) else pd.DataFrame(columns=['system', 'heel_strike', 'step_length', 'step_time', 'speed'])
    q, imu = O[O.system == 'Qualisys'], O[O.system == 'IMU']
    spd, sl, used = [], [], []
    for c in CAMS:
        f = os.path.join(results, c, 'report', f'{c}_spatiotemporal.csv'); ang = os.path.join(results, c, 'report', f'{c}_angles.csv')
        if not (os.path.isfile(f) and os.path.isfile(ang)):
            continue
        g = pd.read_csv(ang); g = g[g[['hip_L', 'hip_R']].notna().any(axis=1)]
        if not len(g) or min(g.t.max(), tq1) - max(g.t.min(), tq0) < min_overlap:
            continue                                   # camera sees too little of the Qualisys capture (Cam3)
        T = pd.read_csv(f).set_index('parameter').camera
        sp = [v for k, v in T.items() if k.startswith('Gait speed')]; ln = [v for k, v in T.items() if k.startswith('Step length')]
        if sp:
            spd.append(sp[0]); used.append(c)
        if ln:
            sl.append(np.mean(ln))
    imu_lag = np.nan
    if len(imu) and len(q):
        imu_lag = 1000 * np.mean([r.heel_strike - q.heel_strike.values[np.argmin(np.abs(q.heel_strike.values - r.heel_strike))] for r in imu.itertuples()])
    cam_st = st.step_time_cam.mean() if len(st) else np.nan
    rows = [('Gait speed', 'm/s', q.speed.mean(), np.mean(spd) if spd else np.nan, imu.speed.mean(), f'mean of {"+".join(used)}'),
            ('Step time', 's', q.step_time.mean(), cam_st, imu.step_time.mean(), f'{len(st)} steps pooled across cameras'),
            ('Cadence', 'steps/min', 60 / q.step_time.mean() if len(q) else np.nan, 60 / cam_st if cam_st > 0 else np.nan,
             60 / imu.step_time.mean() if len(imu) else np.nan, 'from step time'),
            ('Step length', 'm', q.step_length.mean(), np.mean(sl) if sl else np.nan, imu.step_length.mean(), f'mean of {"+".join(used)}'),
            ('Stride time', 's', sr.stride_time_Q.mean() if len(sr) else np.nan, sr.stride_time_cam.mean() if len(sr) else np.nan, np.nan,
             f'{len(sr)} strides across cameras (Qualisys: same strides)'),
            ('Heel-strike timing vs Qualisys', 'ms', np.nan, H.diff_ms[~H.at_edge.astype(bool)].mean() if len(H) else np.nan, imu_lag, 'mean difference'),
            ('Heel strikes matched to Qualisys', 'n', len(q) + 1 if len(q) else np.nan, int(H.qualisys_t.notna().sum()) if len(H) else 0, len(imu), '')]
    S = pd.DataFrame(rows, columns=['metric', 'unit', 'Qualisys', 'Cameras joined', 'IMU', 'camera_note'])
    for c in ('Cameras joined', 'IMU'):
        S[f'{c} vs Q %'] = np.where(S.unit.isin(['ms', 'n']), np.nan, 100 * (S[c] - S.Qualisys) / S.Qualisys)
    print('\nSpatiotemporal (Qualisys and IMU: steps in the Qualisys capture; cameras: RTMLib events pooled across cameras)')
    print(S[['metric', 'unit', 'Qualisys', 'Cameras joined', 'Cameras joined vs Q %', 'IMU', 'IMU vs Q %']].round(3).to_string(index=False))
    return S


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', default=RESULTS)
    ap.add_argument('--no-refine-sync', action='store_true', help='keep the original camera clock offsets')
    ap.add_argument('--source', choices=['rtmlib', 'sports2d', 'hybrid', 'split'], default='rtmlib',
                    help='rtmlib: RTMLib angles and events; sports2d: Sports2D angles and events; hybrid: Sports2D angles, events pooled '
                         'from both; split: Sports2D angles, all gait events and spatiotemporal metrics from RTMLib (as in the summary)')
    a = ap.parse_args()
    out = os.path.join(a.results, {'rtmlib': 'Combined_cameras', 'sports2d': 'Combined_cameras_Sports2D', 'hybrid': 'Combined_cameras_hybrid',
                                   'split': 'Combined_cameras_split'}[a.source])
    os.makedirs(out, exist_ok=True)
    if a.source == 'split':
        A, _ = load_sports2d(a.results)               # joint angles: Sports2D
        A_r, E = load(a.results)                      # gait events: RTMLib, on RTMLib's own clock
        if a.no_refine_sync:
            lags = {c: 0.0 for c in A}; lags_r = {c: 0.0 for c in A_r}
        else:
            lags = refine_sync(A, {}); lags_r = refine_sync(A_r, E)    # each method's clock fitted on its own angles
        print('Clock refinement, Sports2D angles: ' + ', '.join(f'{c} {1000 * L:+.0f} ms' for c, L in lags.items()))
        print('Clock refinement, RTMLib events  : ' + ', '.join(f'{c} {1000 * L:+.0f} ms' for c, L in lags_r.items()))
    else:
        A, E = {'rtmlib': load, 'sports2d': load_sports2d, 'hybrid': load_hybrid}[a.source](a.results)
        if a.no_refine_sync:
            print('Using the original camera clock offsets.'); lags = {c: 0.0 for c in A}
        else:
            lags = refine_sync(A, E)
            print('Clock refinement (camera earlier by): ' + ', '.join(f'{c} {1000 * L:+.0f} ms' for c, L in lags.items()))
    pd.DataFrame([dict(camera=c, shift_ms=1000 * L) for c, L in lags.items()]).to_csv(os.path.join(out, 'combined_cameras_sync_shift.csv'), index=False)
    tq0, tq1 = qualisys_window(A)
    single = {}
    for c, d in A.items():
        for k in KEYS:
            if k in d:
                x, q = d[k].values.astype(float), d[f'Q_{k}'].values.astype(float)
                if k == 'trunk_ap':
                    m = ~np.isnan(x) & ~np.isnan(q); x = x - np.nanmean(x[m]); q = q - np.nanmean(q[m])
                single[(c, k)] = agree(q, x)
    J = join(A, single)
    J.to_csv(os.path.join(out, 'combined_cameras_series.csv'), index=False)

    win = tq1 - tq0; rows = []
    for k in KEYS:
        s2 = single.get(('Cam2', k), {}); sj = J[J.joint == k]; aj = agree(sj.qualisys, sj.value)
        cov2 = A['Cam2'].t[A['Cam2'][k].notna() & A['Cam2'][f'Q_{k}'].notna()] if 'Cam2' in A else pd.Series(dtype=float)
        rows.append(dict(joint=LABEL[k], key=k,
                         cam2_n=s2.get('n'), cam2_coverage_pct=100 * (np.ptp(cov2) if len(cov2) else 0) / win,
                         cam2_ICC=s2.get('ICC_A1', np.nan), cam2_RMSE=s2.get('RMSE', np.nan),
                         joined_n=aj.get('n'), joined_cameras='+'.join(sorted(sj.camera.unique())),
                         joined_coverage_pct=100 * (np.ptp(sj.t) if len(sj) else 0) / win,
                         joined_ICC=aj.get('ICC_A1', np.nan), joined_r=aj.get('r', np.nan), joined_RMSE=aj.get('RMSE', np.nan),
                         joined_bias=aj.get('bias', np.nan), joined_grade=grade(aj.get('ICC_A1', np.nan))))
    T = pd.DataFrame(rows); T.to_csv(os.path.join(out, 'combined_vs_cam2_agreement.csv'), index=False)

    H = pooled_events(E, tq0, tq1) if E else pd.DataFrame()
    if len(H):
        H[[c for c in ['camera', 'source', 'side', 't', 'qualisys_t', 'diff_ms', 'at_edge', 'step_time_cam', 'step_time_Q', 'stride_time_cam', 'stride_time_Q'] if c in H]].to_csv(
            os.path.join(out, 'combined_cameras_steps.csv'), index=False)
    st = H.dropna(subset=['step_time_cam', 'step_time_Q']) if len(H) else H
    sr = H.dropna(subset=['stride_time_cam', 'stride_time_Q']) if len(H) else H
    st2 = st[st.camera == 'Cam2'] if len(st) else st
    SP = spatiotemporal_summary(a.results, H, st, sr, tq0, tq1) if a.source in ('split', 'rtmlib') else None
    if SP is not None:
        SP.to_csv(os.path.join(out, 'spatiotemporal_summary.csv'), index=False)

    # ------------------------------------------------------------------ report
    pdf = PdfPages(os.path.join(out, '5MWT_combined_cameras_overlays.pdf'))
    fig, axs = plt.subplots(4, 2, figsize=(11.69, 8.27), sharex=True)
    for ax, k in zip(axs.flat, KEYS + [None]):
        if k is None:
            ax.axis('off')
            for i, c in enumerate(CAMS):
                ax.plot([], [], color=CAMC[c], lw=1.6, label=c)
            ax.plot([], [], color=QC, lw=2.4, label='Qualisys')
            ax.legend(loc='center', frameon=False, fontsize=10, ncol=2); continue
        for c in CAMS:
            d = A.get(c)
            if d is None or k not in d:
                continue
            q = d[['t', f'Q_{k}']].dropna()
            if k == 'trunk_ap':
                continue
            ax.plot(q.t, q[f'Q_{k}'], color=QC, lw=2.2, zorder=1)
        sj = J[J.joint == k]
        if k == 'trunk_ap':
            for c in CAMS:
                s = sj[sj.camera == c]
                ax.plot(s.t, s.qualisys, color=QC, lw=2.2)
        for c in CAMS:
            s = sj[sj.camera == c]
            if len(s):
                br = np.where(np.diff(s.t.values) > 0.08)[0] + 1
                ax.plot(np.insert(s.t.values, br, np.nan), np.insert(s.value.values, br, np.nan), color=CAMC[c], lw=1.5, zorder=2)
        r = T[T.key == k].iloc[0]
        ax.set_title(f'{LABEL[k]}   joined ICC {r.joined_ICC:.2f} ({r.joined_cameras})   Cam2 alone {r.cam2_ICC:.2f}', loc='left', fontsize=9)
        ax.axvspan(tq0, tq1, color='#f2f2f2', zorder=0); ax.grid(alpha=.3)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
    for ax in axs[-1]:
        ax.set_xlabel('time (s, Qualisys clock); grey = Qualisys capture')
    fig.suptitle(f'5MWT trial 2: Cam1 + Cam2 + Cam3 joined on the Qualisys clock vs Qualisys (degrees; pose from {dict(rtmlib="RTMLib", sports2d="Sports2D", hybrid="Sports2D; heel strikes Sports2D + RTMLib", split="angles Sports2D; gait events RTMLib")[a.source]})', x=0.01, ha='left', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96)); pdf.savefig(fig); fig.savefig(os.path.join(out, 'combined_cameras_overlays.png'), dpi=130); plt.close(fig)

    fig = plt.figure(figsize=(11.69, 8.27)); fig.text(0.02, 0.96, 'Cam2 alone vs Cam1 + Cam2 + Cam3 joined', fontsize=13, weight='bold')
    cols = ['joint', 'cam2_coverage_pct', 'cam2_ICC', 'cam2_RMSE', 'joined_cameras', 'joined_coverage_pct', 'joined_ICC', 'joined_RMSE', 'joined_grade']
    hdr = ['Joint', 'Cam2 cover %', 'Cam2 ICC', 'Cam2 RMSE°', 'Joined', 'Joined cover %', 'Joined ICC', 'Joined RMSE°', 'Grade']
    cell = [[r.joint, f'{r.cam2_coverage_pct:.0f}', f'{r.cam2_ICC:.2f}', f'{r.cam2_RMSE:.1f}', r.joined_cameras, f'{r.joined_coverage_pct:.0f}',
             f'{r.joined_ICC:.2f}', f'{r.joined_RMSE:.1f}', r.joined_grade] for r in T.itertuples()]
    ax = fig.add_axes([0.02, 0.50, 0.96, 0.42]); ax.axis('off')
    tb = ax.table(cellText=cell, colLabels=hdr, loc='upper left', cellLoc='center', colWidths=[.17, .08, .08, .09, .15, .1, .09, .1, .09]); tb.auto_set_font_size(False); tb.set_fontsize(9); tb.scale(1, 1.5)
    if len(H):
        ax2 = fig.add_axes([0.02, 0.05, 0.96, 0.40]); ax2.axis('off')
        cell2 = [[r.camera, r.side, f'{r.t:.2f}', '–' if pd.isna(r.qualisys_t) else f'{r.qualisys_t:.2f}',
                  '–' if pd.isna(r.diff_ms) else f'{r.diff_ms:+.0f}', 'yes' if r.at_edge else '',
                  '–' if pd.isna(r.step_time_cam) else f'{r.step_time_cam:.3f}', '–' if pd.isna(r.step_time_Q) else f'{r.step_time_Q:.3f}',
                  '–' if pd.isna(r.stride_time_cam) else f'{r.stride_time_cam:.3f}', '–' if pd.isna(r.stride_time_Q) else f'{r.stride_time_Q:.3f}'] for r in H.itertuples()]
        tb = ax2.table(cellText=cell2, colLabels=['Camera', 'Side', 'Heel strike (s)', 'Qualisys (s)', 'Diff ms', 'At edge', 'Step cam', 'Step Q', 'Stride cam', 'Stride Q'],
                       loc='upper left', cellLoc='center'); tb.auto_set_font_size(False); tb.set_fontsize(9); tb.scale(1, 1.4)
        msg = (f'Joined cameras: {len(H[H.in_qualisys])} heel strikes matched to Qualisys (mean lag {H.diff_ms[~H.at_edge].mean():+.0f} ms); '
               f'{len(st)} steps, mean {st.step_time_cam.mean():.3f} s vs Qualisys {st.step_time_Q.mean():.3f} s; '
               f'{len(sr)} strides across cameras, mean {sr.stride_time_cam.mean():.3f} s vs {sr.stride_time_Q.mean():.3f} s. Cam2 alone: {len(st2)} step(s).') if len(st) else ''
        import textwrap
        fig.text(0.02, 0.015, '\n'.join(textwrap.wrap(msg + '  Clock shifts fitted per camera: ' + ', '.join(f'{c} {1000 * L:+.0f} ms' for c, L in lags.items()) + ' (Cam2-alone values use the same shift).', 150)), fontsize=9)
    pdf.savefig(fig); plt.close(fig)
    if SP is not None:
        fig = plt.figure(figsize=(11.69, 8.27)); fig.text(0.02, 0.95, 'Spatiotemporal metrics: Qualisys vs cameras joined vs IMU', fontsize=13, weight='bold')
        cell = [[r.metric, r.unit] + ['–' if pd.isna(v) else (f'{v:.0f}' if r.unit in ('n', 'ms') else f'{v:.3f}' if v < 10 else f'{v:.1f}')
                                      for v in (r.Qualisys, r._4, r.IMU)]
                + ['–' if pd.isna(v) else f'{v:+.1f} %' for v in (r._7, r._8)] + [r.camera_note] for r in SP.itertuples()]
        ax = fig.add_axes([0.02, 0.45, 0.96, 0.45]); ax.axis('off')
        tb = ax.table(cellText=cell, colLabels=['Metric', 'Unit', 'Qualisys', 'Cameras joined', 'IMU', 'Camera vs Q', 'IMU vs Q', 'Camera source'],
                      loc='upper left', cellLoc='center', colWidths=[.2, .07, .08, .1, .08, .09, .08, .3])
        tb.auto_set_font_size(False); tb.set_fontsize(9); tb.scale(1, 1.6)
        fig.text(0.02, 0.38, 'Qualisys and IMU: means over the steps inside the Qualisys capture. Cameras: gait events from RTMLib pose, pooled across '
                 'Cam1, Cam2 and Cam3 on the Qualisys clock; speed and step length from the cameras that see the Qualisys capture.', fontsize=9, wrap=True)
        pdf.savefig(fig); plt.close(fig)
    pdf.close()
    print(T[['joint', 'cam2_coverage_pct', 'cam2_ICC', 'joined_cameras', 'joined_coverage_pct', 'joined_ICC', 'joined_RMSE']].round(3).to_string(index=False))
    if len(H):
        print(H[[c for c in ['camera', 'source', 'side', 't', 'qualisys_t', 'diff_ms', 'at_edge', 'step_time_cam', 'step_time_Q', 'stride_time_cam', 'stride_time_Q'] if c in H]].round(3).to_string(index=False))
    print(f'\nQualisys capture {tq0:.2f}-{tq1:.2f} s.  Written to {out}')


if __name__ == '__main__':
    main()
