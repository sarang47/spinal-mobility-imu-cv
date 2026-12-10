#!/usr/bin/env python3
"""
make_demo_dashboard.py
--------------------------------------------------------------------------
Builds the supervisor demo pack from the results of the whole 12 Nov 2026 study:

  <BASE>\\Supervisor_Demo\\
      index.html                         offline dashboard (open in any browser; no internet needed)
      Study_results_12Nov2026.xlsx       all key tables in one workbook
      figures\\*.png                      every figure on the dashboard
      reports\\*.pdf                      the detailed overlay reports of each analysis

Inputs (made by run_full_study.py / the analysis scripts):
  Results_5MWT_Trial_2\\overlay_stats.csv, overlay_steps.csv, overlay_series.csv, *.pdf
  Results_TUG\\qualisys_TUG_parameters.csv, qualisys_TUG_phases.csv, Qualisys_reference_TUG.pdf
  Results_TUG\\IMU\\TUG_IMU_vs_Qualisys.xlsx, TUG_IMU_vs_Qualisys_report.pdf
  Results_TUG\\Sports2D\\TUG_Sports2D_vs_Qualisys.xlsx, TUG_Sports2D_vs_Qualisys_IMU_report.pdf
Any part that is missing is left out of the dashboard with a note; the rest is still built.

Run:   py make_demo_dashboard.py            (or via run_full_study.py)
"""
import os, sys, glob, shutil, base64, html, datetime, argparse, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__))); from gait_paths import base as _base
BASE = _base()
QC, CC, IC = '#d95f02', '#7570b3', '#1b9e77'        # Qualisys, camera, IMU (same colours as the PDF reports)
PHASE_COL = {'seated': '#f0f0f0', 'sit-to-stand': '#fde0c5', 'walk out': '#d9ecd0', 'turn 1': '#cfe0f3',
             'walk back': '#d9ecd0', 'turn 2 + stand-to-sit': '#e6d6ee'}


def grade(v):
    return '' if not np.isfinite(v) else 'excellent' if v >= 0.9 else 'good' if v >= 0.75 else 'moderate' if v >= 0.5 else 'poor'


def xl(path, sheet):
    try:
        return pd.read_excel(path, sheet_name=sheet)
    except Exception:
        return None


def csv(path):
    try:
        return pd.read_csv(path)
    except Exception:
        return None


class Pack:
    def __init__(self, base):
        self.base = base
        self.out = os.path.join(base, 'Supervisor_Demo'); self.fig = os.path.join(self.out, 'figures'); self.rep = os.path.join(self.out, 'reports')
        for d in (self.out, self.fig, self.rep):
            os.makedirs(d, exist_ok=True)
        for f in glob.glob(os.path.join(self.rep, '*.pdf')) + glob.glob(os.path.join(self.fig, '*.png')):   # no stale copies from earlier runs
            try:
                os.remove(f)
            except OSError:
                pass
        self.r5 = os.path.join(base, 'Results_5MWT_Trial_2'); self.rt = os.path.join(base, 'Results_TUG')
        self.sections, self.tables, self.missing = [], {}, []

    # ------------------------------------------------------------------ helpers
    def save(self, fig, name):
        p = os.path.join(self.fig, name); fig.savefig(p, dpi=130, bbox_inches='tight'); plt.close(fig)
        with open(p, 'rb') as f:
            return f'<img src="data:image/png;base64,{base64.b64encode(f.read()).decode()}" alt="{html.escape(name)}">'

    @staticmethod
    def table(df, fmt=None, cls=''):
        fmt = fmt or {}
        h = ''.join(f'<th>{html.escape(str(c))}</th>' for c in df.columns)
        rows = []
        for _, r in df.iterrows():
            cells = []
            for c in df.columns:
                v = r[c]
                if isinstance(v, (float, np.floating)):
                    s = '–' if not np.isfinite(v) else (fmt.get(c, '{:.3g}').format(v))
                else:
                    s = '' if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)
                g = f' class="g-{s}"' if c in ('Grade', 'grade') else ''
                cells.append(f'<td{g}>{html.escape(s)}</td>')
            rows.append('<tr>' + ''.join(cells) + '</tr>')
        return f'<div class="tw"><table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'

    def add(self, title, body, sid):
        self.sections.append((sid, title, body))

    def copy_report(self, src, name=None):
        if src and os.path.isfile(src):
            dst = os.path.join(self.rep, name or os.path.basename(src)); shutil.copy2(src, dst)
            return f'reports/{os.path.basename(dst)}'
        return None

    # ------------------------------------------------------------------ data
    def load(self):
        d = {}
        d['s5'] = csv(os.path.join(self.r5, 'overlay_stats.csv'))
        d['st5'] = csv(os.path.join(self.r5, 'overlay_steps.csv'))
        d['se5'] = csv(os.path.join(self.r5, 'overlay_series.csv'))
        d['qpar'] = csv(os.path.join(self.rt, 'qualisys_TUG_parameters.csv'))
        d['qts'] = csv(os.path.join(self.rt, 'qualisys_TUG_timeseries.csv'))
        imux = os.path.join(self.rt, 'IMU', 'TUG_IMU_vs_Qualisys.xlsx')
        d['ipar'], d['iagr'], d['iev'], d['iser'] = (xl(imux, s) for s in ('Parameters', 'Framewise_agreement', 'Events', 'Series_100Hz'))
        camx = os.path.join(self.rt, 'Sports2D', 'TUG_Sports2D_vs_Qualisys.xlsx')
        d['cpar'], d['cagr'], d['cev'], d['csync'] = (xl(camx, s) for s in ('Parameters', 'Framewise_agreement', 'Events', 'Sync'))
        d['ccp'], d['cca'], d['cov'] = (xl(camx, s) for s in ('Combined_parameters', 'Combined_agreement', 'Overlap_Cam1_vs_Cam2'))
        d['c1'], d['c2'] = xl(camx, 'Cam1_series'), xl(camx, 'Cam2_series')
        d['anch'] = csv(os.path.join(self.rt, 'shimmer_TUG_anchors.csv'))
        for k, v in d.items():
            if v is None:
                self.missing.append(k)
        self.d = d

    # ------------------------------------------------------------------ TUG summary table
    def tug_metrics(self):
        d = self.d
        if d['ipar'] is None and d['cpar'] is None:
            return None
        rows = {}
        if d['ipar'] is not None:
            for r in d['ipar'].itertuples():
                rows.setdefault(r.metric, dict(Metric=r.metric, Unit=r.unit, Qualisys=r.Qualisys))['IMU'] = r.IMU
        if d['cpar'] is not None:
            alias = {'Peak trunk angular velocity, sit-to-stand (flexion)': 'Peak trunk angular velocity, sit-to-stand (flexion)'}
            for r in d['cpar'].itertuples():
                m = alias.get(r.metric, r.metric)
                e = rows.setdefault(m, dict(Metric=m, Unit=r.unit, Qualisys=r.Qualisys)); e['Camera'] = r.Camera; e['Camera view'] = r.camera
                if not np.isfinite(e.get('Qualisys', np.nan)):
                    e['Qualisys'] = r.Qualisys
        if d['ccp'] is not None:                          # combined cameras replace single-camera step / speed values
            m = {'Steps detected, standing to stand-to-sit': 'Steps, standing to sitting down', 'Step time, straight walking': 'Step time, straight walking',
                 'Cadence, straight walking': 'Cadence, straight walking', 'Mean horizontal speed, walk out': 'Mean walking speed, walk out',
                 'Mean horizontal speed, walk back': 'Mean walking speed, walk back'}
            for r in d['ccp'].itertuples():
                k = m.get(str(r.qualisys_key))
                if k:
                    e = rows.setdefault(k, dict(Metric=k, Unit=r.unit, Qualisys=r.Qualisys)); e['Camera'] = r.Camera_combined; e['Camera view'] = 'Cam1+Cam2'
                    if not np.isfinite(e.get('Qualisys', np.nan)):
                        e['Qualisys'] = r.Qualisys
        T = pd.DataFrame(list(rows.values()))
        for c in ('Camera', 'IMU', 'Camera view'):
            if c not in T:
                T[c] = np.nan
        T = T[T.Metric.notna()]
        for s in ('Camera', 'IMU'):
            T[f'{s} − Q'] = T[s] - T.Qualisys
            T[f'{s} %'] = 100 * T[f'{s} − Q'] / T.Qualisys
        T = T[['Metric', 'Unit', 'Qualisys', 'Camera', 'IMU', 'Camera − Q', 'Camera %', 'IMU − Q', 'IMU %', 'Camera view']]
        return T.dropna(subset=['Qualisys'], how='all')

    # ------------------------------------------------------------------ figures
    def fig_icc(self):
        rows = []
        d = self.d
        lab5 = {'hip_R': 'Hip flexion R', 'hip_L': 'Hip flexion L', 'knee_R': 'Knee flexion R', 'knee_L': 'Knee flexion L', 'ankle_R': 'Ankle R',
                'ankle_L': 'Ankle L', 'trunk_ap': 'AP trunk angle', 'pelvis_vert': 'Pelvis vertical', 'trunk_lat': 'Lateral sway T2',
                'trunk_lat_T12': 'Lateral sway T12', 'trunk_ap_T12': 'AP angle T12', 'pelvis_obl': 'Pelvic obliquity', 'pelvis_tilt': 'Pelvic tilt',
                'lumbar_flex': 'Lumbar flexion'}
        if d['s5'] is not None:
            for r in d['s5'].itertuples():
                if r.metric in lab5:
                    rows.append(('5MWT', r.system, lab5[r.metric], r.icc))
        if d['cagr'] is not None:
            for r in d['cagr'].itertuples():
                if np.isfinite(r.ICC_A1):
                    rows.append(('TUG', 'Camera', str(r.signal).replace('†', ''), r.ICC_A1))
        if d['cca'] is not None:
            for r in d['cca'][d['cca'].reference == 'Qualisys'].itertuples() if 'reference' in d['cca'] else []:
                if np.isfinite(r.ICC_A1):
                    rows.append(('TUG', 'Camera', str(r.signal), r.ICC_A1))
        if d['iagr'] is not None:
            for r in d['iagr'].itertuples():
                if np.isfinite(r.ICC_A1) and 'acceleration' not in str(r.signal):
                    rows.append(('TUG', 'IMU', str(r.signal).replace('†', ''), r.ICC_A1))
        if not rows:
            return None, None
        R = pd.DataFrame(rows, columns=['Test', 'System', 'Signal', 'ICC'])
        tests = [t for t in ('5MWT', 'TUG') if (R.Test == t).any()]
        n = R.groupby('Test').size()
        fig, axs = plt.subplots(len(tests), 1, figsize=(10, 0.3 * n.sum() + 1.5 * len(tests)), squeeze=False,
                                gridspec_kw=dict(height_ratios=[n[t] for t in tests]))
        for ax, t in zip(axs[:, 0], tests):
            S = R[R.Test == t].sort_values(['System', 'ICC'], ascending=[True, True]).reset_index(drop=True)
            for i, r in S.iterrows():
                ax.plot([0.3, r.ICC], [i, i], color='#e5e5e5', lw=1, zorder=0)
                ax.scatter(r.ICC, i, color=CC if r.System == 'Camera' else IC, s=46, zorder=3)
                ax.text(r.ICC + 0.008, i, f'{r.ICC:.2f}', va='center', fontsize=8)
            ax.set_yticks(range(len(S))); ax.set_yticklabels([f'{a}: {b}' for a, b in zip(S.System, S.Signal)], fontsize=8)
            for v in (0.75, 0.9):
                ax.axvline(v, ls='--', color='#999999', lw=1)
            ax.set_xlim(0.3, 1.05); ax.set_title(t, loc='left', fontweight='bold'); ax.set_xlabel('ICC(A,1) vs Qualisys')
            for s in ('top', 'right'):
                ax.spines[s].set_visible(False)
        fig.suptitle('Frame-by-frame agreement with Qualisys — camera (purple), IMU (green); dashed: 0.75 good, 0.90 excellent', x=0.01, ha='left', fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        R['Grade'] = R.ICC.apply(grade)
        return self.save(fig, 'icc_summary.png'), R

    def fig_tug_bars(self, T):
        ph = [('Sit-to-stand duration', 'Sit-to-stand'), ('Turn duration (turn 1, 3 m)', 'Turn 1'), ('Turn-to-sit duration', 'Turn-to-sit'),
              ('Stand-to-sit duration', 'Stand-to-sit'), ('Total completion time', 'Total')]
        S = [(lab, T[T.Metric == m].iloc[0]) for m, lab in ph if (T.Metric == m).any()]
        if not S:
            return None
        fig, ax = plt.subplots(figsize=(9, 3.6)); w = 0.26
        for k, (col, c) in enumerate([('Qualisys', QC), ('Camera', CC), ('IMU', IC)]):
            xs = np.arange(len(S)) + (k - 1) * w; vs = [float(r[col]) if pd.notna(r[col]) else np.nan for _, r in S]
            ax.bar(xs, vs, w, color=c, label=col)
            for x, v in zip(xs, vs):
                if np.isfinite(v):
                    ax.text(x, v + 0.1, f'{v:.2f}', ha='center', fontsize=7)
        ax.set_xticks(range(len(S))); ax.set_xticklabels([s[0] for s in S]); ax.set_ylabel('s'); ax.legend(frameon=False, ncol=3)
        ax.set_title('TUG phase durations by system', loc='left', fontweight='bold')
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        return self.save(fig, 'tug_phase_durations.png')

    def fig_tug_pct(self, T):
        S = T[(T['Camera %'].notna()) | (T['IMU %'].notna())].copy()
        S = S[~S.Metric.str.contains('range', case=False)]
        if not len(S):
            return None
        fig, ax = plt.subplots(figsize=(9, 0.33 * len(S) + 1.2)); y = np.arange(len(S))[::-1]
        ax.axvspan(-10, 10, color='#eeeeee'); ax.axvline(0, color='#999999', lw=1)
        ax.scatter(S['Camera %'].clip(-60, 60), y + 0.12, color=CC, label='Camera', zorder=3)
        ax.scatter(S['IMU %'].clip(-60, 60), y - 0.12, color=IC, label='IMU', zorder=3)
        ax.set_yticks(y); ax.set_yticklabels(S.Metric, fontsize=8); ax.set_xlabel('% difference from Qualisys (grey band ±10 %)')
        ax.legend(frameon=False, loc='lower right'); ax.set_title('TUG: difference from Qualisys per measure', loc='left', fontweight='bold')
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        return self.save(fig, 'tug_percent_difference.png')

    def fig_tug_overlays(self):
        d = self.d; I = d['iser']; Q = d['qts']
        if I is None:
            return None
        t = I.time_s.values
        c1 = d['c1']; c2 = d['c2']
        fig, axs = plt.subplots(4, 1, figsize=(11, 11), sharex=True)
        def shade(ax):
            if Q is None:
                return
            lab = Q.phase.fillna('').values; tq = Q.time_s.values; i = 0
            while i < len(tq):
                j = i
                while j < len(tq) and lab[j] == lab[i]:
                    j += 1
                if lab[i] in PHASE_COL:
                    ax.axvspan(tq[i], tq[min(j, len(tq) - 1)], color=PHASE_COL[lab[i]], lw=0, zorder=0)
                i = j
        # 1 turning speed
        ax = axs[0]; ax.plot(t, np.abs(I.Q_yaw_rate), color=QC, lw=2.2, label='Qualisys'); ax.plot(t, np.abs(I.IMU_yaw_rate_0802), color=IC, lw=1.4, label='IMU (T2)')
        for c, nm in ((c1, 'Cam1'), (c2, 'Cam2')):
            if c is not None and 'turn_rate_2d' in c:
                ax.plot(c.t_qualisys, np.abs(c.turn_rate_2d), color=CC, lw=1.2, alpha=0.9, label='Camera (2D estimate)' if nm == 'Cam1' else None)
        ax.set_ylabel('turning speed °/s'); ax.legend(frameon=False, ncol=3, fontsize=8, loc='upper left')
        # 2 trunk lean change (sit-to-stand, stand-to-sit)
        ax = axs[1]; ax.plot(t, I.Q_sts_incl_change, color=QC, lw=2.2); ax.plot(t, I.IMU_incl_change_0802, color=IC, lw=1.4)
        if c1 is not None and 'lean' in c1:
            lc = c1['lean_change'] if 'lean_change' in c1 and c1['lean_change'].notna().any() else None
            if lc is None:                          # lean change from the first 0.5 s the camera sees the seated trunk
                ok = c1.lean.notna()
                if ok.any():
                    t0 = c1.t_qualisys[ok].iloc[0]; lc = c1.lean - c1.lean[ok & (c1.t_qualisys < t0 + 0.5)].median()
            if lc is not None:
                ax.plot(c1.t_qualisys, lc, color=CC, lw=1.2)
        ax.set_ylabel('trunk lean from seated °')
        # 3 height
        ax = axs[2]; ax.plot(t, I.Q_T2_height_norm, color=QC, lw=2.2)
        if 'IMU_T12_height_norm_4B38' in I:
            ax.plot(t, I.IMU_T12_height_norm_4B38, color=IC, lw=1.4)
        if c1 is not None and 'height_norm' in c1:
            ax.plot(c1.t_qualisys, c1.height_norm, color=CC, lw=1.2)
        ax.set_ylabel('height (0 seated, 1 upright)')
        # 4 walkway velocity (camera only vs Qualisys)
        ax = axs[3]
        if Q is not None:
            vq = None
            try:                                   # same walkway velocity the camera comparison uses (from the repaired TSV)
                sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
                import sports2d_tug as ST
                vq = ST.qualisys_walkway_velocity(self.rt, Q.time_s.values)
            except BaseException:
                pass
            if vq is None:
                vq = Q.horizontal_speed_ms * np.cos(np.radians(Q.heading_deg))
            ax.plot(Q.time_s, vq, color=QC, lw=2.2)
        for c in (c1, c2):
            if c is not None and 'hip_vx' in c:
                ax.plot(c.t_qualisys, c.hip_vx, color=CC, lw=1.2)
        ax.set_ylabel('velocity along walkway m/s'); ax.set_xlabel('time (s, Qualisys clock)')
        for a in axs:
            shade(a); a.grid(alpha=0.3)
            for s in ('top', 'right'):
                a.spines[s].set_visible(False)
        fig.suptitle('TUG overlays: Qualisys (orange), camera (purple), IMU (green); shading = TUG phases', x=0.01, ha='left', fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        return self.save(fig, 'tug_overlays.png')

    def fig_5mwt_overlays(self):
        S = self.d['se5']
        if S is None:
            return None
        want = [('hip_R', 'Hip flexion R °'), ('knee_R', 'Knee flexion R °'), ('trunk_ap', 'AP trunk angle ° (centred)'),
                ('pelvis_vert', 'Pelvis vertical cm (centred)'), ('trunk_lat', 'Lateral trunk sway T2 ° (centred)'), ('pelvis_obl', 'Pelvic obliquity ° (centred)')]
        want = [w for w in want if (S.metric == w[0]).any()]
        if not want:
            return None
        fig, axs = plt.subplots((len(want) + 1) // 2, 2, figsize=(12, 2.8 * ((len(want) + 1) // 2)), squeeze=False)
        for ax, (m, lab) in zip(axs.flat, want):
            for sysn, c, w in (('Qualisys', QC, 2.2), ('Camera', CC, 1.4), ('IMU', IC, 1.4)):
                s = S[(S.metric == m) & (S.system == sysn)]
                if len(s):
                    ax.plot(s.t, s.value, color=c, lw=w, label=sysn)
            ax.set_title(lab, loc='left', fontsize=10); ax.grid(alpha=0.3)
            for sp in ('top', 'right'):
                ax.spines[sp].set_visible(False)
        for ax in list(axs.flat)[len(want):]:
            ax.axis('off')
        axs.flat[0].legend(frameon=False, fontsize=8)
        fig.suptitle('5MWT overlays on the Qualisys clock: Qualisys (orange), camera (purple), IMU (green)', x=0.01, ha='left', fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        return self.save(fig, '5mwt_overlays.png')

    # ------------------------------------------------------------------ 5MWT, cameras joined
    def joined_5mwt(self):
        for sub, src in (('Combined_cameras_split', 'Sports2D for joint angles; RTMLib for gait events'),
                         ('Combined_cameras_hybrid', 'Sports2D; heel strikes from Sports2D + RTMLib'), ('Combined_cameras_Sports2D', 'Sports2D'),
                         ('Combined_cameras', 'RTMLib')):
            d = os.path.join(self.r5, sub)
            if os.path.isfile(os.path.join(d, 'combined_vs_cam2_agreement.csv')):
                break
        else:
            self.missing.append('5MWT joined cameras'); return
        T = pd.read_csv(os.path.join(d, 'combined_vs_cam2_agreement.csv'))
        S = csv(os.path.join(d, 'combined_cameras_steps.csv')); Z = csv(os.path.join(d, 'combined_cameras_sync_shift.csv'))
        body = (f'<p>Cam1, Cam2 and Cam3 stand one after another along the walkway; joined on the Qualisys clock (pose from {src}) '
                'they see most of the Qualisys capture instead of the third to half seen by Cam2 alone.</p>')
        png = os.path.join(d, 'combined_cameras_overlays.png')
        if os.path.isfile(png):
            shutil.copy2(png, os.path.join(self.fig, '5mwt_joined_cameras_overlays.png'))
            with open(png, 'rb') as f:
                body += f'<img src="data:image/png;base64,{base64.b64encode(f.read()).decode()}" alt="5MWT joined cameras">'
        V = T[['joint', 'cam2_coverage_pct', 'cam2_ICC', 'cam2_RMSE', 'joined_cameras', 'joined_coverage_pct', 'joined_ICC', 'joined_RMSE', 'joined_grade']].rename(
            columns={'joint': 'Joint', 'cam2_coverage_pct': 'Cam2 coverage %', 'cam2_ICC': 'Cam2 ICC', 'cam2_RMSE': 'Cam2 RMSE °',
                     'joined_cameras': 'Joined', 'joined_coverage_pct': 'Joined coverage %', 'joined_ICC': 'Joined ICC',
                     'joined_RMSE': 'Joined RMSE °', 'joined_grade': 'Grade'})
        body += '<h3>Cam2 alone vs cameras joined</h3>' + self.table(V, {'Cam2 coverage %': '{:.0f}', 'Joined coverage %': '{:.0f}', 'Cam2 ICC': '{:.3f}',
                                                                            'Joined ICC': '{:.3f}', 'Cam2 RMSE °': '{:.1f}', 'Joined RMSE °': '{:.1f}'})
        self.tables['5MWT_joined_cameras'] = V
        P = csv(os.path.join(d, 'spatiotemporal_summary.csv'))
        if P is not None and len(P):
            V2 = P[['metric', 'unit', 'Qualisys', 'Cameras joined', 'Cameras joined vs Q %', 'IMU', 'IMU vs Q %', 'camera_note']].rename(
                columns={'metric': 'Metric', 'unit': 'Unit', 'camera_note': 'Camera source'})
            body += '<h3>Spatiotemporal metrics</h3>' + self.table(V2, {'Qualisys': '{:.3f}', 'Cameras joined': '{:.3f}', 'IMU': '{:.3f}',
                                                                      'Cameras joined vs Q %': '{:+.1f}', 'IMU vs Q %': '{:+.1f}'})
            self.tables['5MWT_spatiotemporal'] = V2
        if S is not None and len(S):
            st = S.dropna(subset=['step_time_cam', 'step_time_Q']); sr = S.dropna(subset=['stride_time_cam', 'stride_time_Q'])
            body += (f'<h3>Pooled heel strikes</h3><p>{int(S.qualisys_t.notna().sum())} heel strikes matched to Qualisys; '
                     f'{len(st)} step{"s" if len(st) != 1 else ""} (mean {st.step_time_cam.mean():.3f} s vs Qualisys {st.step_time_Q.mean():.3f} s); '
                     f'{len(sr)} strides across cameras (mean {sr.stride_time_cam.mean():.3f} s vs {sr.stride_time_Q.mean():.3f} s).</p>')
            body += self.table(S, {'t': '{:.3f}', 'qualisys_t': '{:.2f}', 'diff_ms': '{:+.0f}'}); self.tables['5MWT_joined_steps'] = S
        if Z is not None:
            body += '<p class="sub">Clock shift fitted per camera on hip and knee angles: ' + ', '.join(f'{r.camera} {r.shift_ms:+.0f} ms' for r in Z.itertuples()) + '.</p>'
        self.copy_report(os.path.join(d, '5MWT_combined_cameras_overlays.pdf'), f'5MWT_joined_cameras_{sub.split("_")[-1]}.pdf')
        self.add('5MWT: Cam1 + Cam2 + Cam3 joined', body, 'w5j')

    # ------------------------------------------------------------------ build
    def build(self):
        self.load(); d = self.d
        T = self.tug_metrics()
        icc_img, R = self.fig_icc()
        # headline
        cards = []
        def card(lbl, val, sub=''):
            cards.append(f'<div class="card"><div class="lbl">{html.escape(lbl)}</div><div class="val">{html.escape(val)}</div><div class="sub">{html.escape(sub)}</div></div>')
        if T is not None and (T.Metric == 'Total completion time').any():
            r = T[T.Metric == 'Total completion time'].iloc[0]
            card('TUG time, Qualisys', f'{r.Qualisys:.2f} s', 'reference')
            if pd.notna(r.Camera): card('TUG time, camera', f'{r.Camera:.2f} s', f'{r["Camera − Q"]:+.2f} s ({r["Camera %"]:+.1f} %)')
            if pd.notna(r.IMU): card('TUG time, IMU', f'{r.IMU:.2f} s', f'{r["IMU − Q"]:+.2f} s ({r["IMU %"]:+.1f} %)')
        if R is not None:
            for s in ('Camera', 'IMU'):
                x = R[R.System == s]
                if len(x):
                    card(f'{s}: signals with ICC ≥ 0.75', f'{(x.ICC >= 0.75).sum()} / {len(x)}', f'median ICC {x.ICC.median():.2f}')
        # feasibility checks
        fe = []
        if d['csync'] is not None:
            for r in d['csync'].itertuples():
                fe.append((f'{r.camera} synchronised to Qualisys (TUG)', f'r = {r.sync_r:.3f}', 'yes' if r.sync_r >= 0.9 else 'check'))
        if d['anch'] is not None:
            for r in d['anch'].itertuples():
                fe.append((f'Shimmer {r.sensor} ({r.site}) synchronised (TUG)', f'r = {r.r:.3f}', 'yes' if r.r >= 0.9 else 'partly (sensor fault)'))
        if d['ccp'] is not None and len(d['ccp']):
            note = str(d['ccp'].note.iloc[0]); cov = note.split('coverage of this window')[-1].strip() if 'coverage' in note else ''
            fe.append(('Cameras joined cover the whole TUG (standing → sitting)', cov, 'yes' if cov.startswith('100') else 'partly'))
        FE = pd.DataFrame(fe, columns=['Check', 'Result', 'Met']) if fe else None

        head = (f'<header><h1>Camera and wearable sensors vs Qualisys — 12 Nov 2026 feasibility trial</h1>'
                f'<p class="lede">One healthy volunteer; 5-metre walk test (trial 2) and Timed Up and Go. Qualisys is the reference; '
                f'smartphone cameras (RTMLib / Sports2D) and Shimmer3 IMUs (T2, T12, sacrum) are compared frame by frame and per measure.</p></header>'
                f'<div class="cards">{"".join(cards)}</div>')
        if icc_img:
            self.add('Agreement at a glance (ICC)', icc_img + self.table(R[['Test', 'System', 'Signal', 'ICC', 'Grade']], {'ICC': '{:.3f}'}), 'icc')
            self.tables['ICC_summary'] = R
        if FE is not None:
            self.add('Technical feasibility checks', self.table(FE), 'feas'); self.tables['Feasibility'] = FE
        # 5MWT
        b5 = ''
        if d['st5'] is not None:
            S = d['st5'].groupby('system')[['step_length', 'step_time', 'speed']].agg(['mean', 'std', 'count'])
            S.columns = [f'{a} {b}' for a, b in S.columns]; S = S.reset_index().rename(columns={'system': 'System'})
            b5 += '<h3>Steps (heel strike to heel strike)</h3>' + self.table(S, {c: '{:.3f}' for c in S.columns if c != 'System'}); self.tables['5MWT_steps'] = S
        if d['s5'] is not None:
            A = d['s5'].copy(); A['grade'] = A.icc.apply(grade)
            b5 += '<h3>Frame-wise agreement</h3>' + self.table(A[['metric', 'system', 'n', 'icc', 'r', 'rmse', 'bias', 'qualisys_range', 'system_range', 'grade']],
                                                              {'icc': '{:.3f}', 'r': '{:.3f}'}); self.tables['5MWT_agreement'] = A
        im = self.fig_5mwt_overlays()
        if im:
            b5 = im + b5
        if b5:
            self.add('5-metre walk test (trial 2)', b5, 'w5')
        self.joined_5mwt()
        # TUG
        if T is not None:
            bt = (self.fig_tug_bars(T) or '') + (self.fig_tug_pct(T) or '')
            bt += '<h3>Measures</h3>' + self.table(T, {'Camera %': '{:+.1f}', 'IMU %': '{:+.1f}', 'Camera − Q': '{:+.3f}', 'IMU − Q': '{:+.3f}'})
            self.tables['TUG_measures'] = T
            ov = self.fig_tug_overlays()
            if ov:
                bt += ('<h3>Overlays</h3>' + ov + '<p class="sub">IMU height comes from double-integrated acceleration and drifts once the '
                       'subject sits; camera turning speed is a 2D estimate from shoulder width; Qualisys trunk lean is shown for the sit-to-stand window.</p>')
            ag = []
            for k, s in (('cagr', 'Camera'), ('iagr', 'IMU')):
                if d[k] is not None:
                    x = d[k].copy(); x.insert(0, 'System', s); ag.append(x)
            if d['cca'] is not None:
                x = d['cca'].copy(); x.insert(0, 'System', 'Camera (Cam1+Cam2)'); ag.append(x)
            if ag:
                AG = pd.concat(ag, ignore_index=True)
                cols = [c for c in ['System', 'signal', 'reference', 'window', 'n', 'ICC_A1', 'r', 'RMSE', 'bias', 'grade'] if c in AG]
                bt += '<h3>Frame-wise agreement</h3>' + self.table(AG[cols], {'ICC_A1': '{:.3f}', 'r': '{:.3f}'}); self.tables['TUG_agreement'] = AG
            self.add('Timed Up and Go', bt, 'tug')
        if d['cov'] is not None and len(d['cov']):
            self.add('Single vs multiple cameras', '<p>Cam1 sees the chair (sit-to-stand, return, stand-to-sit); Cam2 the 3 m end (walk out, turn, walk back). '
                     'Neither alone covers the test; joined on the Qualisys clock they do. Agreement between the two cameras where both see the subject:</p>'
                     + self.table(d['cov'][[c for c in ['signal', 'window', 'comparison'] if c in d['cov']] + [c for c in d['cov'].columns if c not in ('signal', 'window', 'comparison')]].dropna(subset=[c for c in ['ICC_A1'] if c in d['cov']]), {'ICC_A1': '{:.3f}', 'r': '{:.3f}'}), 'cams')
        # downloads
        links = []
        srcs = [(os.path.join(self.r5, '5MWT_trial2_Qualisys_Camera_IMU_overlays.pdf'), None),
                (os.path.join(self.rt, 'Qualisys_reference_TUG.pdf'), None),
                (os.path.join(self.rt, 'IMU', 'TUG_IMU_vs_Qualisys_report.pdf'), None),
                (os.path.join(self.rt, 'Sports2D', 'TUG_Sports2D_vs_Qualisys_IMU_report.pdf'), None)]
        srcs += [(p, '5MWT_' + os.path.basename(p)) for p in glob.glob(os.path.join(self.r5, '**', '*report*.pdf'), recursive=True)]
        for src, nm in srcs:
            l = self.copy_report(src, nm)
            if l:
                links.append(f'<li><a href="{l}">{html.escape(os.path.basename(l))}</a></li>')
        for p in sorted(glob.glob(os.path.join(self.rep, '5MWT_joined_cameras_*.pdf'))):
            links.append(f'<li><a href="reports/{os.path.basename(p)}">{html.escape(os.path.basename(p))}</a></li>')
        wb = os.path.join(self.out, 'Study_results_12Nov2026.xlsx')
        with pd.ExcelWriter(wb) as w:
            for k, v in self.tables.items():
                v.to_excel(w, sheet_name=k[:31], index=False)
        links.insert(0, '<li><a href="Study_results_12Nov2026.xlsx">Study_results_12Nov2026.xlsx</a> (all tables)</li>')
        if os.path.isfile(os.path.join(self.out, 'Summary_TUG_5MWT_12Nov2026.pdf')):
            links.insert(0, '<li><a href="Summary_TUG_5MWT_12Nov2026.pdf">Summary_TUG_5MWT_12Nov2026.pdf</a> (two-page summary: TUG and 5MWT)</li>')
        self.add('Detailed reports and data', '<ul>' + ''.join(links) + '</ul>' +
                 (f'<p class="sub">Not found (step not run yet): {html.escape(", ".join(self.missing))}</p>' if self.missing else ''), 'files')
        notes = ('<ul><li>Qualisys: labels repaired where QTM had swapped them; 6 Hz low-pass; TUG steps from trunk acceleration (no foot markers).</li>'
                 '<li>Camera: 2D keypoints; metres from a 1.78 m body height; turn values are 2D estimates; sit-to-stand onset is detected later than Qualisys.</li>'
                 '<li>5MWT cameras joined: joint angles from Sports2D; gait events and spatiotemporal metrics from RTMLib pose, pooled across Cam1–Cam3; '
                 'Qualisys covered about 3 m, so agreement refers to that section only.</li>'
                 '<li>IMU: 0802 (T2) accelerometers faulty, so T2 angles drift more than T12; TUG processed from the sensors alone (Qualisys only for clock alignment).</li>'
                 '<li>One trial, one participant: differences from the reference, not reliability or limits of agreement across trials.</li></ul>')
        self.add('Methods and caveats', notes, 'notes')
        nav = ''.join(f'<a href="#{sid}">{html.escape(t)}</a>' for sid, t, _ in self.sections)
        body = ''.join(f'<section id="{sid}"><h2>{html.escape(t)}</h2>{b}</section>' for sid, t, b in self.sections)
        page = f'''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>12 Nov 2026 feasibility trial — results</title><style>
body{{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:0;color:#1d1d1f;background:#fafafa}}
main{{max-width:1150px;margin:auto;padding:24px}} h1{{font-weight:500;font-size:26px;margin:0 0 6px}} h2{{font-size:19px;margin:0 0 10px}} h3{{font-size:15px;margin:18px 0 6px}}
.lede{{color:#555;max-width:900px}} nav{{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:8px 24px;z-index:2;overflow-x:auto;white-space:nowrap}}
nav a{{margin-right:16px;color:#1f4e79;text-decoration:none;font-size:14px}} section{{background:#fff;border:1px solid #e3e3e3;border-radius:8px;padding:18px;margin:18px 0}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:16px 0}} .card{{background:#fff;border:1px solid #e3e3e3;border-radius:8px;padding:14px}}
.lbl{{font-size:12px;color:#666}} .val{{font-size:26px;margin:4px 0;font-variant-numeric:tabular-nums}} .sub{{font-size:12px;color:#666}}
img{{max-width:100%;height:auto;display:block;margin:8px 0}} .tw{{overflow-x:auto}} table{{border-collapse:collapse;font-size:13px;width:100%;font-variant-numeric:tabular-nums}}
th,td{{border-bottom:1px solid #eee;padding:5px 8px;text-align:right}} th:first-child,td:first-child{{text-align:left}} th{{background:#f3f3f3;font-weight:600}}
td.g-excellent{{color:#1b7a3e;font-weight:600}} td.g-good{{color:#2f6db5}} td.g-moderate{{color:#b26b00}} td.g-poor{{color:#b00020}}
footer{{color:#888;font-size:12px;margin:24px 0}}
td{{white-space:normal}} td:nth-child(-n+2){{min-width:110px}}
@page{{size:A4 landscape;margin:10mm}}
@media print{{nav{{display:none}} body{{background:#fff}} main{{max-width:none;padding:0}}
 section{{border:none;padding:0;margin:0 0 10px}} .tw{{overflow:visible}} table{{font-size:9px;table-layout:auto}}
 th,td{{padding:2px 4px}} tr,img,.card{{break-inside:avoid}} h2,h3{{break-after:avoid}} img{{max-height:180mm;width:auto;max-width:100%}}
 section#icc,section#tug{{break-before:page}} .cards{{grid-template-columns:repeat(5,1fr)}}}}
</style></head><body><nav>{nav}</nav><main>{head}{body}<footer>Built {datetime.datetime.now():%d %b %Y %H:%M} by make_demo_dashboard.py from the analysis results in {html.escape(self.base)}.</footer></main></body></html>'''
        p = os.path.join(self.out, 'index.html')
        with open(p, 'w', encoding='utf-8') as f:
            f.write(page)
        print(f'Supervisor demo written to {self.out}\n  open: {p}')
        if self.missing:
            print('  (some inputs were not found and are left out: ' + ', '.join(self.missing) + ')')
        return p


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base', default=BASE)
    a = ap.parse_args()
    Pack(a.base).build()
