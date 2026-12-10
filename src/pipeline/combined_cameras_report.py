#!/usr/bin/env python3
"""
combined_cameras_report.py  -  all cameras vs Qualisys in one report
--------------------------------------------------------------------------
Reads the per-camera outputs of gait_camera_vs_qualisys.py (<cam>_angles.csv, <cam>_angle_stats.csv,
<cam>_spatiotemporal.csv) and writes:
  <out>/Cameras_vs_Qualisys_combined.pdf
  <out>/cameras_vs_qualisys_combined_stats.csv   (per camera + pooled over all cameras)
  <out>/cameras_spatiotemporal_combined.csv

  py combined_cameras_report.py --tsv 5MWT.tsv --report-dirs Cam1\\report Cam2\\report Cam3\\report --out Combined
"""
import argparse, glob, os, sys, textwrap, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
warnings.filterwarnings('ignore', category=RuntimeWarning)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gait_camera_vs_qualisys import agreement, read_qualisys, qualisys_kinematics, LABEL   # noqa: E402

QC = '#ea580c'
CAMC = {'Cam1': '#2563eb', 'Cam2': '#16a34a', 'Cam3': '#9333ea'}
A4 = (11.69, 8.27)
KEYS = ['hip_L', 'hip_R', 'knee_L', 'knee_R', 'ankle_L', 'ankle_R', 'trunk_ap']


def gap_line(ax, t, v, **kw):
    t = np.asarray(t, float); v = np.asarray(v, float)
    br = np.where(np.diff(t) > 0.08)[0] + 1
    ax.plot(np.insert(t, br, np.nan), np.insert(v, br, np.nan), **kw)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tsv', required=True); ap.add_argument('--report-dirs', nargs='+', required=True)
    ap.add_argument('--out', default='Combined_cameras'); ap.add_argument('--static', default=None)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    q, fq, _ = read_qualisys(a.tsv); Q, QE, q_speed, _ = qualisys_kinematics(q, fq, a.static)

    cams = {}
    for d in a.report_dirs:
        f = glob.glob(os.path.join(d, '*_angles.csv'))
        if not f:
            print('no *_angles.csv in', d); continue
        name = os.path.basename(f[0]).replace('_angles.csv', '')
        C = pd.read_csv(f[0])
        spf = os.path.join(d, f'{name}_spatiotemporal.csv')
        cams[name] = dict(C=C, SP=pd.read_csv(spf) if os.path.isfile(spf) else pd.DataFrame())
    if not cams:
        sys.exit('No camera results found.')
    names = sorted(cams)

    # ---- statistics per camera and pooled
    rows = []; pooled = {k: ([], []) for k in KEYS}
    for nm in names:
        C = cams[nm]['C']
        for k in KEYS:
            ref, cv = C['Q_' + k].values.astype(float), C[k].values.astype(float)
            if k == 'trunk_ap':
                m = ~np.isnan(ref) & ~np.isnan(cv)
                if m.sum() > 2:
                    ref = ref - ref[m].mean(); cv = cv - cv[m].mean()
            s = agreement(ref, cv); s.update(camera=nm, parameter=LABEL[k], key=k); rows.append(s)
            m = ~np.isnan(ref) & ~np.isnan(cv)
            pooled[k][0].extend(ref[m]); pooled[k][1].extend(cv[m])
    for k in KEYS:
        s = agreement(pooled[k][0], pooled[k][1]); s.update(camera='Pooled', parameter=LABEL[k], key=k); rows.append(s)
    S = pd.DataFrame(rows)
    cols = ['camera', 'parameter', 'n', 'qualisys_ROM', 'camera_ROM', 'ROM_diff', 'bias', 'LoA_low', 'LoA_high', 'MAE', 'RMSE', 'r', 'ICC_A1', 'key']
    S = S.reindex(columns=cols); S.to_csv(os.path.join(a.out, 'cameras_vs_qualisys_combined_stats.csv'), index=False)

    sp = []
    for nm in names:
        SP = cams[nm]['SP']
        if len(SP):
            SP = SP.copy(); SP.insert(0, 'system', nm); sp.append(SP)
    SPT = pd.concat(sp, ignore_index=True) if sp else pd.DataFrame()
    SPT.to_csv(os.path.join(a.out, 'cameras_spatiotemporal_combined.csv'), index=False)

    def remark(icc, n):
        if n is None or np.isnan(n) or n < 5 or np.isnan(icc):
            return 'no overlap'
        tag = 'excellent' if icc >= 0.9 else 'good' if icc >= 0.75 else 'moderate' if icc >= 0.5 else 'poor'
        return tag + (' (few frames)' if n < 20 else '')

    pdf_path = os.path.join(a.out, 'Cameras_vs_Qualisys_combined.pdf'); page = [1]

    def foot(fig):
        fig.text(0.5, 0.015, f'Cameras ({", ".join(names)}) vs Qualisys  -  page {page[0]}', ha='center', fontsize=7, color='0.45'); page[0] += 1

    def head(fig, t, sub=None):
        fig.suptitle(t, x=0.02, ha='left', y=0.975, fontsize=13, fontweight='bold')
        if sub:
            fig.text(0.02, 0.935, textwrap.fill(sub, 190), fontsize=8.5, color='0.35', va='top')

    with PdfPages(pdf_path) as pdf:
        # page 1: summary matrix
        fig = plt.figure(figsize=A4)
        head(fig, 'Smartphone cameras vs Qualisys - 5MWT, combined',
             f'{os.path.basename(a.tsv)}. Frame-wise agreement over the frames where each camera overlaps the Qualisys clip '
             f'({Q.attrs.get("tracked_s", (Q.t.min(), Q.t.max()))[0]:.2f}-{Q.attrs.get("tracked_s", (Q.t.min(), Q.t.max()))[1]:.2f} s, knee centre: {Q.attrs.get("knee_centre", "KneeOut")}). Pooled = all cameras\' frames together. Cell: ICC(A,1) / RMSE (°) / frames.')
        ax = fig.add_axes([0.03, 0.12, 0.94, 0.76]); ax.axis('off')
        colnames = ['Parameter'] + names + ['Pooled']; cells, colours = [], []
        for k in KEYS:
            row, crow = [LABEL[k]], ['white']
            for nm in names + ['Pooled']:
                r = S[(S.camera == nm) & (S.key == k)].iloc[0]
                if r.n is None or np.isnan(r.n) or r.n < 5 or np.isnan(r.ICC_A1):
                    row.append('no overlap'); crow.append('#f3f4f6')
                else:
                    row.append(f'{r.ICC_A1:.2f} / {r.RMSE:.1f}° / {int(r.n)}')
                    crow.append('#dcfce7' if r.ICC_A1 >= 0.9 else '#fef9c3' if r.ICC_A1 >= 0.75 else '#fee2e2')
            cells.append(row); colours.append(crow)
        tb = ax.table(cellText=cells, colLabels=colnames, cellColours=colours, loc='upper center', cellLoc='center',
                      colWidths=[0.28] + [0.72 / (len(names) + 1)] * (len(names) + 1))
        tb.auto_set_font_size(False); tb.set_fontsize(10); tb.scale(1, 2.2)
        for (r, c), cell in tb.get_celld().items():
            if r == 0:
                cell.set_facecolor('#e5e7eb'); cell.set_text_props(fontweight='bold')
        # overlap note per camera
        notes = []
        for nm in names:
            C = cams[nm]['C']; v = C[['hip_L', 'hip_R', 'knee_L', 'knee_R']].notna().any(axis=1)
            if v.any():
                t0, t1 = C.t[v].min(), C.t[v].max()
                tr0, tr1 = Q.attrs.get('tracked_s', (Q.t.min(), Q.t.max())); ov = max(0, min(t1, tr1) - max(t0, tr0))
                notes.append(f'{nm}: subject in view at Qualisys time {t0:.2f}-{t1:.2f} s; overlap with the Qualisys clip {ov:.2f} s.')
        fig.text(0.03, 0.2, '\n'.join(notes) + '\nGreen ICC >= 0.90, yellow >= 0.75, red < 0.75. Trunk angle mean-centred '
                 '(Qualisys T12-T2 vs camera neck-mid-hip).', fontsize=9, va='top')
        foot(fig); pdf.savefig(fig); plt.close(fig)

        # pages 2-3: overlays (angles, velocities)
        for vel in (False, True):
            fig, axs = plt.subplots(3, 3, figsize=A4); axs = axs.ravel()
            order = ['hip_R', 'hip_L', 'trunk_ap', 'knee_R', 'knee_L', None, 'ankle_R', 'ankle_L', None]
            for ax, k in zip(axs, order):
                if k is None:
                    ax.axis('off'); continue
                qt, qv = Q.t.values, Q[k].values.copy()
                if k == 'trunk_ap':
                    qv = qv - qv.mean()
                if vel:
                    qv = np.gradient(qv, qt)
                ax.plot(qt, qv, color=QC, lw=2.4, label='Qualisys', zorder=1)
                txt = []
                for nm in names:
                    C = cams[nm]['C']; m = (C.t >= qt.min() - 0.3) & (C.t <= qt.max() + 0.3)
                    ct, cv = C.t[m].values, C[k][m].values.astype(float)
                    if k == 'trunk_ap':
                        ok = ~np.isnan(cv) & ~np.isnan(C['Q_' + k][m].values)
                        if ok.sum() > 2:
                            cv = cv - cv[ok].mean() + np.interp(ct[ok], qt, Q[k].values - Q[k].values.mean()).mean()
                    if vel:
                        cv = np.gradient(cv, ct) if len(ct) > 2 else cv
                    if np.isfinite(cv).sum() >= 3:
                        gap_line(ax, ct, cv, color=CAMC.get(nm, '0.3'), lw=1.6, label=nm, zorder=2)
                        r = S[(S.camera == nm) & (S.key == k)].iloc[0]
                        if not vel and not np.isnan(r.ICC_A1):
                            txt.append(f'{nm} ICC {r.ICC_A1:.2f}')
                ax.set_title(LABEL[k].replace(' (mean-centred)', '') + (' - velocity' if vel else ''), loc='left', fontsize=9, fontweight='bold')
                if txt:
                    ax.text(0.01, -0.3, ' | '.join(txt), transform=ax.transAxes, fontsize=7.5, color='0.25')
                ax.set_ylabel('°/s' if vel else '°'); ax.grid(alpha=.25); ax.tick_params(labelsize=7)
                trk = Q.t[Q[[k for k in KEYS]].notna().any(axis=1)]
                ax.set_xlim(trk.min() - 0.1, trk.max() + 0.1)
            h, l = [], []
            for ax in axs:
                for hh, ll in zip(*ax.get_legend_handles_labels()):
                    if ll not in l:
                        h.append(hh); l.append(ll)
            fig.legend(h, l, loc='upper left', ncol=len(l), frameon=False, bbox_to_anchor=(0.015, 0.91))
            head(fig, ('2. Joint angular velocities' if vel else '1. Joint angles') + ' - Qualisys and all cameras (Qualisys clock)',
                 'Each camera is drawn only where its subject is in view; gaps = excluded frames (image edge, low confidence).')
            fig.subplots_adjust(left=0.06, right=0.98, top=0.84, bottom=0.1, hspace=0.85, wspace=0.25)
            foot(fig); pdf.savefig(fig); plt.close(fig)

        # page 4: best two pooled + Bland-Altman coloured by camera
        P = S[(S.camera == 'Pooled') & (S.key != 'trunk_ap')].dropna(subset=['ICC_A1']).sort_values('ICC_A1', ascending=False).head(2)
        if len(P):
            fig, axs = plt.subplots(2, len(P), figsize=A4, squeeze=False, gridspec_kw={'height_ratios': [1, 1]})
            for j, r in enumerate(P.itertuples()):
                k = r.key; A_ = axs[0, j]; B = axs[1, j]
                allr, allc = [], []
                for nm in names:
                    C = cams[nm]['C']; ref, cv = C['Q_' + k].values, C[k].values; m = ~np.isnan(ref) & ~np.isnan(cv)
                    if m.sum():
                        A_.scatter(ref[m], cv[m], s=16, color=CAMC.get(nm, '0.3'), label=f'{nm} (n={m.sum()})')
                        B.scatter((ref[m] + cv[m]) / 2, cv[m] - ref[m], s=16, color=CAMC.get(nm, '0.3'))
                        allr += list(ref[m]); allc += list(cv[m])
                allr, allc = np.array(allr), np.array(allc); lim = [min(allr.min(), allc.min()) - 3, max(allr.max(), allc.max()) + 3]
                A_.plot(lim, lim, color='0.4', ls='--', lw=1); A_.set_xlim(lim); A_.set_ylim(lim)
                A_.set_xlabel('Qualisys (°)'); A_.set_ylabel('Camera (°)'); A_.grid(alpha=.25); A_.legend(fontsize=8)
                A_.set_title(f'{r.parameter}: pooled ICC {r.ICC_A1:.2f}, RMSE {r.RMSE:.1f}°, r {r.r:.2f}', loc='left', fontsize=10, fontweight='bold')
                d = allc - allr; bi, sd = d.mean(), d.std(ddof=1)
                for yv, ls_ in [(bi, '-'), (bi + 1.96 * sd, '--'), (bi - 1.96 * sd, '--')]:
                    B.axhline(yv, color='#334155', ls=ls_, lw=1); B.text(1.0, yv, f'{yv:+.1f}°', ha='right', va='bottom', transform=B.get_yaxis_transform(), fontsize=8)
                B.set_title('Bland-Altman (pooled)', loc='left', fontsize=9); B.set_xlabel('Mean of Qualisys and camera (°)'); B.set_ylabel('Camera - Qualisys (°)'); B.grid(alpha=.25)
            head(fig, '3. Best-matching parameters, all cameras pooled')
            fig.subplots_adjust(left=0.07, right=0.97, top=0.88, bottom=0.08, hspace=0.4, wspace=0.22)
            foot(fig); pdf.savefig(fig); plt.close(fig)

        # page 5: full statistics table
        T = S.drop(columns='key').copy()
        T['remark'] = [remark(i, n) for i, n in zip(T.ICC_A1, T.n)]
        T.columns = ['Camera', 'Parameter', 'n', 'ROM Q', 'ROM cam', 'ROM diff', 'Bias', 'LoA low', 'LoA high', 'MAE', 'RMSE', 'r', 'ICC', 'Remark']
        fig = plt.figure(figsize=A4); head(fig, '4. Frame-wise agreement - every camera and pooled (degrees)')
        ax = fig.add_axes([0.02, 0.04, 0.96, 0.88]); ax.axis('off')
        cells = [['' if (isinstance(v, float) and np.isnan(v)) else ((f'{v:.3g}' if abs(v) > 1e-9 else '0') if isinstance(v, (float, np.floating)) else str(v)) for v in rr]
                 for rr in T.itertuples(index=False)]
        tb = ax.table(cellText=cells, colLabels=list(T.columns), loc='upper center', cellLoc='center',
                      colWidths=[0.06, 0.17] + [0.055] * 11 + [0.12])
        tb.auto_set_font_size(False); tb.set_fontsize(6.8); tb.scale(1, 1.12)
        for (rr, c), cell in tb.get_celld().items():
            if rr == 0:
                cell.set_facecolor('#f3f3f3'); cell.set_text_props(fontweight='bold')
            elif c == 12:
                try:
                    v = float(cells[rr - 1][c]); cell.set_facecolor('#dcfce7' if v >= 0.9 else '#fef9c3' if v >= 0.75 else '#fee2e2')
                except ValueError:
                    pass
            if rr > 0 and cells[rr - 1][0] == 'Pooled':
                cell.set_text_props(fontweight='bold')
        foot(fig); pdf.savefig(fig); plt.close(fig)

        # page 6: spatiotemporal
        if len(SPT):
            T3 = SPT.copy(); T3.columns = ['Camera', 'Parameter', 'Camera value', 'Qualisys', 'Difference', '% diff']
            fig = plt.figure(figsize=A4)
            head(fig, '5. Spatiotemporal parameters and gait-event timing, per camera',
                 f'Qualisys gait speed over the clip {q_speed:.2f} m/s. Step values use camera heel strikes away from the image edge. Cam2 scale measured; other cameras auto-scaled from head height.')
            ax = fig.add_axes([0.02, 0.05, 0.96, 0.85]); ax.axis('off')
            cells = [['' if (isinstance(v, float) and np.isnan(v)) else (f'{v:.3g}' if isinstance(v, (float, np.floating)) else str(v)) for v in rr] for rr in T3.itertuples(index=False)]
            tb = ax.table(cellText=cells, colLabels=list(T3.columns), loc='upper center', cellLoc='center', colWidths=[0.08, 0.4, 0.13, 0.13, 0.13, 0.13])
            tb.auto_set_font_size(False); tb.set_fontsize(8); tb.scale(1, 1.3)
            for (rr, c), cell in tb.get_celld().items():
                if rr == 0:
                    cell.set_facecolor('#f3f3f3'); cell.set_text_props(fontweight='bold')
            foot(fig); pdf.savefig(fig); plt.close(fig)
    print('Wrote', pdf_path)
    pd.set_option('display.width', 200)
    print(S[['camera', 'parameter', 'n', 'RMSE', 'ICC_A1']].round(2).to_string(index=False))


if __name__ == '__main__':
    main()
