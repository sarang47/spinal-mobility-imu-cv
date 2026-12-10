#!/usr/bin/env python3
"""
make_summary_report.py  -  two-page supervisor summary (page 1 TUG, page 2 5MWT trial 2)
--------------------------------------------------------------------------------------------
Each page: key metrics (Qualisys vs camera vs IMU), the signals with excellent frame-by-frame
agreement (ICC, RMSE), two overlays and findings written from the numbers.
Built from the result files of run_whole_pipeline.py, so it is rebuilt on every run.

Output: <BASE>\\Supervisor_Demo\\Summary_TUG_5MWT_12Nov2026.pdf

  py make_summary_report.py                 (or as the 'summary-report' step of run_whole_pipeline.py)
  py make_summary_report.py --base D:\\other\\12_Nov_2026
"""
import os, sys, argparse, datetime, textwrap, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_demo_dashboard as MD                        # reuses its loaders for the TUG results

import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__))); from gait_paths import base as _base
BASE = _base()
QC, CC, IC = '#d95f02', '#7570b3', '#1b9e77'
A4 = (8.27, 11.69)
TUG_PRIMARY = [('Total completion time', 'Total completion time'), ('Sit-to-stand duration', 'Sit-to-stand duration'),
               ('Turn duration (turn 1, 3 m)', 'Turn 1 duration (3 m)'), ('Turn-to-sit duration', 'Turn-to-sit duration'),
               ('Stand-to-sit duration', 'Stand-to-sit duration'),
               ('Peak trunk inclination, sit-to-stand (change from seated)', 'Peak trunk lean, sit-to-stand'),
               ('Peak trunk angular velocity, sit-to-stand (flexion)', 'Peak trunk angular velocity, sit-to-stand'),
               ('Turn 1 peak turning speed', 'Turn 1 peak turning speed'), ('Turn 2 peak turning speed', 'Turn 2 peak turning speed')]
IMU5_LABEL = {'pelvis_vert': ('Pelvis vertical movement', 'IMU (sacrum)', 'cm'), 'trunk_lat': ('Lateral trunk sway, T2', 'IMU (T2)', '°'),
              'trunk_lat_T12': ('Lateral trunk sway, T12', 'IMU (T12)', '°'), 'trunk_ap_T12': ('AP trunk angle, T12', 'IMU (T12)', '°'),
              'pelvis_obl': ('Pelvic obliquity', 'IMU (sacrum)', '°'), 'pelvis_tilt': ('Pelvic tilt', 'IMU (sacrum)', '°'),
              'lumbar_flex': ('Lumbar flexion', 'IMU (T12–sacrum)', '°'), 'trunk_ap': ('AP trunk angle, T2', 'IMU (T2)', '°')}


def fmt(v, unit=''):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return '–'
    if unit in ('n',):
        return f'{v:.0f}'
    if unit == 'ms':
        return f'{v:+.0f}'
    if unit == 'steps/min':
        return f'{v:.1f}'
    return f'{v:.3f}' if abs(v) < 2 else f'{v:.2f}' if abs(v) < 20 else f'{v:.1f}' if abs(v) < 100 else f'{v:.0f}'


def pct(v):
    return '–' if v is None or not np.isfinite(v) else f'{v:+.1f} %'


def table(ax, rows, header, widths, fs=7.5):
    ax.axis('off')
    t = ax.table(cellText=rows, colLabels=header, colWidths=widths, loc='upper left', cellLoc='center')
    t.auto_set_font_size(False); t.set_fontsize(fs); t.scale(1, 1.32)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor('#dddddd')
        if r == 0:
            cell.set_facecolor('#f0f0f0'); cell.set_text_props(weight='bold')
        if c == 0 and r > 0:
            cell.set_text_props(ha='left'); cell._loc = 'left'
    return t


def findings(fig, y, items, title='Key findings'):
    fig.text(0.06, y, title, fontsize=10, weight='bold'); y -= 0.018
    for it in items:
        lines = textwrap.wrap(it, 118)
        fig.text(0.07, y, '•', fontsize=8.2)
        for j, ln in enumerate(lines):
            fig.text(0.085, y - j * 0.0135, ln, fontsize=8.2)
        y -= 0.0135 * len(lines) + 0.004
    return y


def header(fig, title, sub):
    fig.text(0.06, 0.965, title, fontsize=14, weight='bold')
    for j, ln in enumerate(textwrap.wrap(sub, 138)[:2]):
        fig.text(0.06, 0.949 - j * 0.0115, ln, fontsize=7.1, color='#555555')
    fig.text(0.94, 0.012, f'12 Nov 2026 feasibility trial · generated {datetime.datetime.now():%d %b %Y %H:%M} by make_summary_report.py',
             fontsize=6.5, color='#888888', ha='right')


# ------------------------------------------------------------------------------------------ TUG
def tug_page(pdf, P):
    P.load(); d = P.d
    T = P.tug_metrics()
    if T is None:
        return False
    fig = plt.figure(figsize=A4)
    header(fig, 'Timed Up and Go — camera and IMU vs Qualisys',
           'One volunteer, one trial. Reference: Qualisys (labels repaired, 6 Hz). Cameras: Sports2D, Cam1 at the chair + Cam2 at the 3 m turn, '
           'joined on the Qualisys clock. IMUs: Shimmer3 at T2, T12 and sacrum, processed from the sensors alone.')
    rows, within = [], {'Camera': [], 'IMU': []}
    for key, lab in TUG_PRIMARY:
        r = T[T.Metric == key]
        if not len(r):
            continue
        r = r.iloc[0]
        f2 = (lambda v: '–' if not np.isfinite(v) else f'{v:.2f}') if r.Unit == 's' else fmt
        rows.append([lab, r.Unit, f2(r.Qualisys), f2(r.Camera), pct(r['Camera %']), f2(r.IMU), pct(r['IMU %'])])
        for s in within:
            if np.isfinite(r[f'{s} %']):
                within[s].append((lab, r[f'{s} %']))
    fig.text(0.06, 0.915, 'Primary metrics', fontsize=10, weight='bold')
    table(fig.add_axes([0.06, 0.70, 0.88, 0.205]), rows, ['Metric', 'Unit', 'Qualisys', 'Camera', 'Cam vs Q', 'IMU', 'IMU vs Q'],
          [0.36, 0.07, 0.11, 0.11, 0.11, 0.11, 0.11])
    # agreement: excellent signals
    ag = []
    for k, s in (('iagr', 'IMU'), ('cagr', 'Camera'), ('cca', 'Camera (joined)')):
        x = d.get(k)
        if x is None:
            continue
        if 'reference' in x:
            x = x[x.reference == 'Qualisys']
        for r in x.itertuples():
            if np.isfinite(r.ICC_A1) and 'acceleration' not in str(r.signal):
                ag.append((str(r.signal).replace('†', ''), s, r.ICC_A1, r.RMSE, '' if str(getattr(r, 'unit', '')) in ('–', '-', 'nan') else str(getattr(r, 'unit', ''))))
    A = pd.DataFrame(ag, columns=['signal', 'system', 'icc', 'rmse', 'unit']).sort_values('icc', ascending=False)
    E = A[A.icc >= 0.9].head(8)
    fig.text(0.06, 0.680, f'Excellent frame-by-frame agreement (ICC(A,1) ≥ 0.90): {len(A[A.icc >= 0.9])} of {len(A)} signals' + (f' (best {len(E)} shown)' if len(A[A.icc >= 0.9]) > len(E) else ''), fontsize=10, weight='bold')
    table(fig.add_axes([0.06, 0.505, 0.88, 0.165]), [[textwrap.shorten(r.signal, 62), r.system, f'{r.icc:.2f}', f'{r.rmse:.3g} {r.unit}'.strip()]
                                                    for r in E.itertuples()], ['Signal', 'System', 'ICC', 'RMSE'], [0.58, 0.18, 0.1, 0.14])
    # overlays
    I = d.get('iser'); c1, c2 = d.get('c1'), d.get('c2')
    if I is not None:
        ax1 = fig.add_axes([0.08, 0.3, 0.40, 0.135]); ax2 = fig.add_axes([0.56, 0.3, 0.40, 0.135])
        ax1.plot(I.time_s, np.abs(I.Q_yaw_rate), color=QC, lw=1.8, label='Qualisys'); ax1.plot(I.time_s, np.abs(I.IMU_yaw_rate_0802), color=IC, lw=1.1, label='IMU')
        for c in (c1, c2):
            if c is not None and 'turn_rate_2d' in c:
                ax1.plot(c.t_qualisys, np.abs(c.turn_rate_2d), color=CC, lw=0.9, label='Camera' if c is c1 else None)
        ax1.set_title('Turning speed (°/s)', fontsize=8.5, loc='left')
        ax2.plot(I.time_s, I.Q_sts_incl_change, color=QC, lw=1.8); ax2.plot(I.time_s, I.IMU_incl_change_0802.where(I.time_s < I.time_s.min() + 8), color=IC, lw=1.1)
        if c1 is not None and 'lean' in c1:
            lc = c1['lean_change'] if 'lean_change' in c1 and c1['lean_change'].notna().any() else None
            if lc is None and c1.lean.notna().any():
                ok = c1.lean.notna(); t0 = c1.t_qualisys[ok].iloc[0]; lc = c1.lean - c1.lean[ok & (c1.t_qualisys < t0 + 0.5)].median()
            if lc is not None:
                ax2.plot(c1.t_qualisys, lc, color=CC, lw=0.9)
        ax2.set_title('Trunk lean from seated (°)', fontsize=8.5, loc='left')
        for ax in (ax1, ax2):
            ax.tick_params(labelsize=7); ax.grid(alpha=0.3); ax.set_xlabel('time (s, Qualisys clock)', fontsize=7)
            for sp in ('top', 'right'):
                ax.spines[sp].set_visible(False)
        fig.text(0.06, 0.462, 'Overlays: Qualisys (orange), camera (purple), IMU (green)', fontsize=10, weight='bold')
    # findings
    tot = T[T.Metric == 'Total completion time']
    F = []
    if len(tot):
        r = tot.iloc[0]
        F.append(f'Total completion time: Qualisys {r.Qualisys:.2f} s; IMU {r.IMU:.2f} s ({r["IMU %"]:+.1f} %); camera {r.Camera:.2f} s ({r["Camera %"]:+.1f} %).')
    for s in ('IMU', 'Camera'):
        w = within[s]
        if w:
            n10 = sum(abs(p) <= 10 for _, p in w); worst = sorted(w, key=lambda x: -abs(x[1]))[:2]
            F.append(f'{s}: {n10} of {len(w)} primary metrics within 10 % of Qualisys; largest differences '
                     + ' and '.join(f'{lab.lower()} ({p:+.1f} %)' for lab, p in worst) + '.')
    for s in ('IMU', 'Camera'):
        x = A[A.system.str.startswith(s)]
        if len(x):
            b = x.iloc[0]
            F.append(f'{s} frame-by-frame agreement: {int((x.icc >= 0.9).sum())} of {len(x)} signals excellent, {int(((x.icc >= 0.75) & (x.icc < 0.9)).sum())} good; '
                     f'best {b.signal.lower()} (ICC {b.icc:.2f}).')
    sy = []
    if d.get('csync') is not None:
        sy += [f'{r.camera} r {r.sync_r:.3f}' for r in d['csync'].itertuples()]
    if d.get('anch') is not None:
        sy += [f'IMU {r.sensor} r {r.r:.3f}' for r in d['anch'].itertuples()]
    if sy:
        F.append('Synchronisation to Qualisys: ' + ', '.join(sy) + '.')
    if d.get('ccp') is not None and len(d['ccp']) and 'coverage of this window' in str(d['ccp'].note.iloc[0]):
        F.append('Cameras joined cover ' + str(d['ccp'].note.iloc[0]).split('coverage of this window')[-1].strip().rstrip('.') +
                 ' of the TUG from standing to sitting; neither camera alone sees the whole test.')
    F.append('Limitations: one participant and one trial (feasibility, not reliability); camera turning is a 2D estimate; IMU 0802 (T2) has a faulty accelerometer.')
    findings(fig, 0.255, F)
    pdf.savefig(fig); plt.close(fig)
    return True


# ------------------------------------------------------------------------------------------ 5MWT
def mwt_page(pdf, base):
    r5 = os.path.join(base, 'Results_5MWT_Trial_2')
    for sub, src in (('Combined_cameras_split', 'joint angles from Sports2D, gait events from RTMLib'), ('Combined_cameras_Sports2D', 'Sports2D'),
                     ('Combined_cameras_hybrid', 'Sports2D, heel strikes Sports2D + RTMLib'), ('Combined_cameras', 'RTMLib')):
        d = os.path.join(r5, sub)
        if os.path.isfile(os.path.join(d, 'combined_vs_cam2_agreement.csv')):
            break
    else:
        return False
    J = pd.read_csv(os.path.join(d, 'combined_vs_cam2_agreement.csv'))
    SP = MD.csv(os.path.join(d, 'spatiotemporal_summary.csv')); SE = MD.csv(os.path.join(d, 'combined_cameras_series.csv'))
    OS = MD.csv(os.path.join(r5, 'overlay_stats.csv')); OV = MD.csv(os.path.join(r5, 'overlay_series.csv'))
    fig = plt.figure(figsize=A4)
    header(fig, '5-metre walk test, trial 2 — cameras and IMU vs Qualisys',
           f'One volunteer, one trial. Cam1, Cam2 and Cam3 along the walkway, joined on the Qualisys clock ({src}). '
           'Qualisys captured about 3 m mid-walkway: agreement refers to that section only.')
    y = 0.915
    if SP is not None:
        rows = [[r.metric, r.unit, fmt(r.Qualisys, r.unit), fmt(r._4, r.unit), pct(r._7), fmt(r.IMU, r.unit), pct(r._8)] for r in SP.itertuples()]
        fig.text(0.06, y, 'Spatiotemporal metrics', fontsize=10, weight='bold')
        table(fig.add_axes([0.06, y - 0.175, 0.88, 0.165]), rows, ['Metric', 'Unit', 'Qualisys', 'Cameras joined', 'Cam vs Q', 'IMU', 'IMU vs Q'],
              [0.34, 0.09, 0.11, 0.13, 0.11, 0.11, 0.11])
        y -= 0.195
    ag = [(r.joint, f'Cameras joined ({r.joined_cameras})', r.joined_ICC, r.joined_RMSE, '°', r.joined_coverage_pct) for r in J.itertuples()
          if np.isfinite(r.joined_ICC)]
    if OS is not None:
        ag += [(IMU5_LABEL[r.metric][0], IMU5_LABEL[r.metric][1], r.icc, r.rmse, IMU5_LABEL[r.metric][2], np.nan)
               for r in OS[(OS.system == 'IMU')].itertuples() if r.metric in IMU5_LABEL]
    A = pd.DataFrame(ag, columns=['signal', 'system', 'icc', 'rmse', 'unit', 'cov']).sort_values('icc', ascending=False)
    E = A[A.icc >= 0.9]
    fig.text(0.06, y, f'Excellent frame-by-frame agreement (ICC(A,1) ≥ 0.90): {len(E)} of {len(A)} signals', fontsize=10, weight='bold')
    h = 0.022 * (len(E) + 1)
    table(fig.add_axes([0.06, y - 0.01 - h, 0.88, h]), [[r.signal, r.system, f'{r.icc:.2f}', f'{r.rmse:.2f} {r.unit}'] for r in E.itertuples()],
          ['Signal', 'System', 'ICC', 'RMSE'], [0.4, 0.36, 0.1, 0.14])
    y -= 0.03 + h
    # overlays
    ax1 = fig.add_axes([0.08, y - 0.195, 0.40, 0.15]); ax2 = fig.add_axes([0.56, y - 0.195, 0.40, 0.15])
    if OV is not None:
        q = OV[(OV.metric == 'hip_R') & (OV.system == 'Qualisys')]; ax1.plot(q.t, q.value, color=QC, lw=1.8, label='Qualisys')
        q = OV[(OV.metric == 'pelvis_vert') & (OV.system == 'Qualisys')]; ax2.plot(q.t, q.value, color=QC, lw=1.8, label='Qualisys')
        i = OV[(OV.metric == 'pelvis_vert') & (OV.system == 'IMU')]; ax2.plot(i.t, i.value, color=IC, lw=1.1, label='IMU (sacrum)')
    if SE is not None:
        for k, c in enumerate(('Cam1', 'Cam2', 'Cam3')):
            s = SE[(SE.joint == 'hip_R') & (SE.camera == c)]
            if len(s):
                br = np.where(np.diff(s.t.values) > 0.08)[0] + 1
                ax1.plot(np.insert(s.t.values, br, np.nan), np.insert(s.value.values, br, np.nan), color=CC, lw=1.1, alpha=[1, 0.75, 0.5][k],
                         label='Cameras joined' if k == 0 else None)
    ax1.set_title('Hip flexion R (°), cameras joined', fontsize=8.5, loc='left'); ax2.set_title('Pelvis vertical movement (cm, centred), IMU', fontsize=8.5, loc='left')
    fig.text(0.06, y - 0.005, 'Overlays: Qualisys (orange), cameras joined (purple), IMU (green)', fontsize=10, weight='bold')
    for ax in (ax1, ax2):
        ax.tick_params(labelsize=7); ax.grid(alpha=0.3); ax.set_xlabel('time (s, Qualisys clock)', fontsize=7)

        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
    y -= 0.245
    # findings
    F = []
    F.append(f'Joining Cam1, Cam2 and Cam3 raised coverage of the Qualisys capture from {J.cam2_coverage_pct.min():.0f}–{J.cam2_coverage_pct.max():.0f} % '
             f'(Cam2 alone) to {J.joined_coverage_pct.min():.0f}–{J.joined_coverage_pct.max():.0f} %.')
    hk = J[J.key.isin(['hip_L', 'hip_R', 'knee_L', 'knee_R'])] if 'key' in J else J.head(4)
    if len(hk):
        F.append(f'Hip and knee flexion from the joined cameras: ICC {hk.joined_ICC.min():.2f}–{hk.joined_ICC.max():.2f}, RMSE {hk.joined_RMSE.min():.1f}–{hk.joined_RMSE.max():.1f}°.')
    if SP is not None:
        m = SP[SP.unit.isin(['m/s', 's', 'steps/min', 'm'])]
        for s, col in (('Cameras', 'Cameras joined vs Q %'), ('IMU', 'IMU vs Q %')):
            v = m[col].dropna()
            if len(v):
                w = m.loc[v.abs().idxmax()]
                F.append(f'{s}: spatiotemporal metrics within {v.abs().max():.1f} % of Qualisys (largest: {w.metric.lower()}, {w[col]:+.1f} %).')
        hs = SP[SP.metric.str.startswith('Heel-strike timing')]
        if len(hs):
            F.append(f'Heel-strike timing vs Qualisys: cameras {hs["Cameras joined"].iloc[0]:+.0f} ms, IMU {hs.IMU.iloc[0]:+.0f} ms; '
                     + str(SP[SP.metric == 'Step time'].camera_note.iloc[0] if (SP.metric == 'Step time').any() else '') + '.')
    ie = A[A.system.str.startswith('IMU') & (A.icc >= 0.9)]
    if len(ie):
        F.append('IMU excellent agreement: ' + ', '.join(f'{r.signal[0].lower() + r.signal[1:]} ({r.icc:.2f})' for r in ie.itertuples()) +
                 '. All cameras film from the side, so frontal-plane trunk and pelvis movement comes from the IMUs only.')
    F.append('Limitations: one participant, one trial; Qualisys covered only about 3 m, so 5MWT completion time and clinical gait speed over 5 m '
             'were not validated; camera clocks were fine-aligned to Qualisys, which slightly favours agreement.')
    findings(fig, y, F)
    pdf.savefig(fig); plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base', default=BASE)
    a = ap.parse_args()
    P = MD.Pack(a.base)
    out = os.path.join(P.out, 'Summary_TUG_5MWT_12Nov2026.pdf')
    with PdfPages(out) as pdf:
        ok1 = tug_page(pdf, P); ok2 = mwt_page(pdf, a.base)
    print(f'Summary report written to {out}  (TUG page: {"yes" if ok1 else "missing results"}, 5MWT page: {"yes" if ok2 else "missing results"})')


if __name__ == '__main__':
    main()
