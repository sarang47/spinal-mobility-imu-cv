"""
qualisys_tug_reference.py
--------------------------------------------------------------------------
Qualisys reference parameters for the Timed Up and Go (TUG) trial, prepared for comparison with the
Shimmer3 IMUs (0802 = T2, 4B38 = T12, D201 = sacrum).

  1. repairs QTM label swaps (qtm_label_repair.py) and writes the repaired TSV;
  2. NaN-aware 6 Hz low-pass per tracked stretch (no extrapolation);
  3. TUG phases: movement onset, sit-to-stand, walk out, turn, walk back, turn + stand-to-sit, end;
  4. parameters: TUG time, phase durations, STS vertical velocities, turn angle/duration/peak yaw rate,
     walking speed, step count / cadence from trunk vertical oscillation;
  5. time series on the Qualisys clock for the IMU comparison: thorax inclination (T12->T2 line, in the
     heading frame), local spine direction at T12, lower-trunk line (sacrum->T12), heading and yaw rate,
     sacrum height / vertical velocity, marker accelerations at the three sensor sites;
  6. Shimmer anchors (sample index at Qualisys t = 0) from the Qualisys time stamps relative to the
     5MWT trial, refined by acceleration cross-correlation when the Shimmer CSVs are given.

Run (Windows), e.g.:
  py qualisys_tug_reference.py --tsv "D:\\Studies\\12_Nov_2026\\Qualisys\\TUG\\Timed_up_and_go.tsv" ^
     --static "D:\\Studies\\12_Nov_2026\\Qualisys\\5MWT\\Static3 (FINAL).tsv" ^
     --ref-tsv "D:\\Studies\\12_Nov_2026\\Qualisys\\5MWT\\Walk1_full.tsv" ^
     --shimmer-dir "D:\\Studies\\12_Nov_2026\\Shimmer_Sensor_Data" ^
     --out "D:\\Studies\\12_Nov_2026\\Results_TUG"
"""
import os, sys, glob, argparse, textwrap, warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)
import numpy as np, pandas as pd
from scipy.signal import butter, filtfilt, find_peaks
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import qtm_label_repair as LR

FQ = 100.0
FS_IMU = 102.4
REF_ANCHORS = {'0802': 307364.29, '4B38': 302073.29, 'D201': 303997.29}    # 5MWT Walk1 anchors (sample at Qualisys t = 0)
SITES = {'0802': 'SpineThoracic2', '4B38': 'SpineThoracic12', 'D201': 'WaistBack'}
QC = '#d95f02'


def time_stamp(tsv):
    with open(tsv) as f:
        for l in f:
            if l.startswith('TIME_STAMP'):
                return float(l.strip().split('\t')[-1])
            if l.startswith('Frame'):
                break
    return None


def seg_filter(P, fc=6.0, max_gap=10, min_len=15):
    """Fill gaps <= max_gap frames linearly, low-pass each tracked stretch separately; returns filtered copy."""
    P = np.array(P, float); out = np.full_like(P, np.nan)
    ok = np.isfinite(P[:, 0]); idx = np.where(ok)[0]
    if len(idx) < min_len:
        return out
    gaps = np.diff(idx)
    breaks = np.where(gaps > max_gap + 1)[0]
    b, a = butter(4, fc / (FQ / 2))
    for r in np.split(idx, breaks + 1):
        if len(r) < min_len:
            continue
        rr = np.arange(r[0], r[-1] + 1)
        seg = np.column_stack([np.interp(rr, r, P[r, k]) for k in range(P.shape[1])])
        if len(rr) > 3 * 9:
            seg = filtfilt(b, a, seg, axis=0)
        out[rr] = seg
    return out


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tsv', required=True, help='TUG TSV exported from QTM')
    ap.add_argument('--static', required=True, help='static trial TSV (marker template)')
    ap.add_argument('--ref-tsv', default=None, help='5MWT Walk1 TSV whose Shimmer anchors are known (for the time-stamp offset)')
    ap.add_argument('--shimmer-dir', default=None, help='Shimmer CSV folder: refines the anchors by cross-correlation')
    ap.add_argument('--no-repair', action='store_true', help='use the TSV labels as they are')
    ap.add_argument('--out', default='Results_TUG')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # ---------------- 1. label repair ----------------
    if a.no_repair:
        head, q, names, X = LR.load(a.tsv); Y = X; out_names = names; R = None
    else:
        head, q, names, out_names, X, Y, R = LR.repair(a.tsv, a.static)
        rep = os.path.join(a.out, os.path.splitext(os.path.basename(a.tsv))[0] + '_repaired.tsv')
        LR.write_tsv(head, q, out_names, Y, rep)
        R.to_csv(rep.replace('.tsv', '_track_map.csv'), index=False)
        print(f'Label repair: {int((R.identified_as.notna() & (R.frames >= 10)).sum())} tracks identified -> {rep}')
    t = q.Time.values.astype(float); N = len(t)
    raw = {m: Y[:, j] for j, m in enumerate(out_names)}
    M = {m: seg_filter(raw[m]) / 1000.0 for m in out_names}          # metres, filtered
    have = lambda m: np.isfinite(M[m][:, 0])
    cov = pd.DataFrame([(m, np.isfinite(X[:, names.index(m), 0]).mean() * 100 if m in names else 0.0,
                         np.isfinite(raw[m][:, 0]).mean() * 100) for m in out_names],
                       columns=['marker', 'labelled_in_TSV_%', 'after_repair_%'])

    # ---------------- 2. composite trunk signals ----------------
    trunk = ['SpineThoracic2', 'SpineThoracic12', 'Chest', 'HeadFront', 'HeadL', 'HeadR', 'WaistBack']
    T2z = M['SpineThoracic2'][:, 2]
    # T2 height; where T2 is missing, T12 / Chest heights shifted by their median offset to T2 in the neighbouring frames
    H = T2z.copy()
    for m in ['Chest', 'SpineThoracic12']:
        z = M[m][:, 2]; both = have(m) & np.isfinite(T2z)
        if both.sum() < 20:
            continue
        miss = ~np.isfinite(H) & np.isfinite(z)
        for i in np.where(miss)[0]:
            near = np.where(both)[0]; near = near[np.argsort(np.abs(near - i))[:50]]
            H[i] = z[i] + np.median(T2z[near] - z[near])
    H = seg_filter(H[:, None], fc=4, max_gap=30)[:, 0]
    seated = np.nanmedian(np.r_[H[:100], H[-100:]])
    upright = np.nanpercentile(H, 90)
    Hn = (H - seated) / (upright - seated)                                             # 0 seated, 1 upright
    # horizontal velocity: median over trunk markers
    V = np.stack([np.gradient(M[m][:, :2], 1 / FQ, axis=0) for m in trunk], 0)          # k x N x 2
    vh = np.nanmedian(V, 0); speed = np.linalg.norm(vh, axis=1)
    V3 = np.stack([np.linalg.norm(np.gradient(M[m], 1 / FQ, axis=0), axis=1) for m in trunk], 0)
    vtrunk = np.nanmedian(V3, 0)
    vz = np.gradient(H, 1 / FQ)

    # heading: thorax forward = horizontal part of Chest - T2 and the normal of the shoulder line (offset-matched,
    # averaged as unit vectors); head markers only where neither is visible; velocity direction as last resort
    def hor(v):
        v = v.copy(); v[:, 2] = 0; return unit(v)
    zl = np.array([0, 0, 1.0])
    src = [hor(M['Chest'] - M['SpineThoracic2']), hor(np.cross(M['LShoulderTop'] - M['RShoulderTop'], zl)),
           hor(np.cross(M['HeadL'] - M['HeadR'], zl)), hor(M['HeadFront'] - (M['HeadL'] + M['HeadR']) / 2)]
    cz = [s_[:, 0] + 1j * s_[:, 1] for s_ in src]
    for k in range(1, 4):                                   # rotate each source onto the Chest-T2 direction
        both = np.isfinite(cz[0]) & np.isfinite(cz[k])
        if both.sum() > 20:
            cz[k] = cz[k] * np.exp(1j * np.angle(np.nanmean(cz[0][both] / cz[k][both])))
    thor = np.nanmean(np.stack(cz[:2]), 0)
    headc = np.nanmean(np.stack(cz[2:]), 0)
    velc = np.where(speed > 0.4, (vh[:, 0] + 1j * vh[:, 1]) / np.maximum(speed, 1e-9), np.nan)
    hsrc = np.where(np.isfinite(thor), 'thorax', np.where(np.isfinite(headc), 'head', np.where(np.isfinite(velc), 'velocity', '')))
    c = np.where(np.isfinite(thor), thor, np.where(np.isfinite(headc), headc, velc))
    psi = np.angle(c)
    ok = np.isfinite(psi)
    heading = np.full(N, np.nan)
    if ok.sum() > 10:
        idx = np.where(ok)[0]; hu = np.unwrap(psi[ok])
        hfill = np.interp(np.arange(N), idx, hu)
        for g0, g1 in zip(idx[:-1], idx[1:]):
            if g1 - g0 > 60:
                hfill[g0 + 1:g1] = np.nan
        hfill[:idx[0]] = np.nan; hfill[idx[-1] + 1:] = np.nan
        psi0 = hu[0]
        heading = seg_filter(np.degrees(hfill - psi0)[:, None], fc=3, max_gap=60)[:, 0]
    else:
        psi0 = 0.0
    yaw_rate = np.gradient(heading, 1 / FQ)

    # ---------------- 3. phases ----------------
    still = vtrunk < 0.05
    i_up = np.where(Hn > 0.95)[0]
    if len(i_up) == 0:
        sys.exit('Could not find the upright phase (T2 never reached standing height).')
    i_stand = i_up[0]; i_last_up = i_up[-1]
    # onset: last still frame before standing, scanning back from the rise
    vb = np.where(np.isfinite(vtrunk[:i_stand]) & (vtrunk[:i_stand] < 0.08))[0]
    i_on = vb[-1] if len(vb) else 0
    # end: first still & seated frame after the last upright frame
    i_end = N - 1
    for i in range(i_last_up, N - 20):
        if np.isfinite(Hn[i]) and Hn[i] < 0.1 and np.nanmax(vtrunk[i:i + 20]) < 0.08:
            i_end = i; break
    # turns from yaw rate
    yr = np.abs(np.nan_to_num(yaw_rate)); yr[:i_stand] = 0; yr[i_end:] = 0
    pk, pr = find_peaks(yr, height=40, distance=150)
    pk = sorted(pk[np.argsort(pr['peak_heights'])[::-1][:2]])
    turns = []
    for p in pk:
        thr = max(15.0, 0.15 * yr[p])
        s = p
        while s > 0 and yr[s] > thr:
            s -= 1
        e = p
        while e < N - 1 and yr[e] > thr:
            e += 1
        turns.append((s, p, e))
    i_t1s, i_t1p, i_t1e = turns[0] if turns else (np.nan,) * 3
    i_t2s, i_t2p, i_t2e = turns[1] if len(turns) > 1 else (np.nan,) * 3
    # stand-to-sit start: last frame with Hn > 0.95 (descending)
    i_sit0 = i_last_up
    tt = lambda i: float(t[int(i)]) if np.isfinite(i) else np.nan
    phases = [('Movement onset (TUG start)', tt(i_on)), ('Standing reached (T2 >95% upright)', tt(i_stand)),
              ('Turn 1 start', tt(i_t1s)), ('Turn 1 peak yaw rate', tt(i_t1p)), ('Turn 1 end', tt(i_t1e)),
              ('Turn 2 (turn to sit) start', tt(i_t2s)), ('Stand-to-sit start (T2 <95% upright)', tt(i_sit0)),
              ('Turn 2 end', tt(i_t2e)), ('Seated & still (TUG end)', tt(i_end))]
    PH = pd.DataFrame(phases, columns=['event', 'time_s']).sort_values('time_s').reset_index(drop=True)
    label = np.array([''] * N, dtype=object)
    def lab(i0, i1, s):
        if np.isfinite(i0) and np.isfinite(i1):
            label[int(i0):int(i1)] = s
    lab(0, i_on, 'seated'); lab(i_on, i_stand, 'sit-to-stand'); lab(i_stand, i_t1s, 'walk out'); lab(i_t1s, i_t1e, 'turn 1')
    lab(i_t1e, i_t2s, 'walk back'); lab(i_t2s, i_end, 'turn 2 + stand-to-sit'); lab(i_end, N, 'seated')

    # ---------------- 4. trunk angles (heading frame) ----------------
    hr = np.radians(np.nan_to_num(heading) + 0)
    fw = np.stack([np.cos(psi0 + hr), np.sin(psi0 + hr), np.zeros(N)], 1)
    lf = np.cross(zl, fw)
    def incl(v):
        v = unit(v)
        apv = np.degrees(np.arctan2(np.sum(v * fw, 1), v[:, 2]))       # + = forward lean
        latv = np.degrees(np.arctan2(np.sum(v * lf, 1), v[:, 2]))      # + = lean to the left
        bad = ~np.isfinite(heading)
        apv[bad] = np.nan; latv[bad] = np.nan
        return apv, latv
    T2, T12, S = M['SpineThoracic2'], M['SpineThoracic12'], M['WaistBack']
    th_ap, th_lat = incl(T2 - T12)
    loc = unit(unit(T2 - T12) + unit(T12 - S)); t12_ap, t12_lat = incl(loc)
    lo_ap, lo_lat = incl(T12 - S)
    def accel(P):
        A = np.gradient(np.gradient(P, 1 / FQ, axis=0), 1 / FQ, axis=0); A[:, 2] += 9.81
        return A
    acc = {d: accel(M[m]) for d, m in SITES.items()}

    # ---------------- 5. parameters ----------------
    def seg(i0, i1):
        return slice(int(i0), int(i1)) if np.isfinite(i0) and np.isfinite(i1) else slice(0, 0)
    sts = seg(i_on, i_stand); wo = seg(i_stand, i_t1s); wb = seg(i_t1e, i_t2s); sit = seg(i_sit0, i_end)
    P = []
    add = lambda k, v, u, note='': P.append((k, v, u, note))
    add('TUG time (onset to seated)', tt(i_end) - tt(i_on), 's', 'onset = trunk starts moving; end = T2 back at seated height and still')
    add('Sit-to-stand duration', tt(i_stand) - tt(i_on), 's', 'onset to T2 at 95 % of upright height')
    add('Walk out duration', tt(i_t1s) - tt(i_stand), 's')
    add('Turn 1 duration', tt(i_t1e) - tt(i_t1s), 's', 'thorax yaw rate above 15 % of its peak')
    add('Walk back duration', tt(i_t2s) - tt(i_t1e), 's')
    add('Turn 2 + stand-to-sit duration', tt(i_end) - tt(i_t2s), 's')
    add('Stand-to-sit duration', tt(i_end) - tt(i_sit0), 's', 'T2 below 95 % upright to seated and still')
    for nm, (s_, p_, e_) in zip(['Turn 1', 'Turn 2'], turns):
        add(f'{nm} angle', abs(heading[int(e_)] - heading[int(s_)]), '°', 'thorax heading change')
        add(f'{nm} peak yaw rate', float(np.nanmax(np.abs(yaw_rate[int(s_):int(e_) + 1]))), '°/s')
    add('Peak upward velocity in sit-to-stand (T2)', float(np.nanmax(vz[sts])) if sts.stop > sts.start else np.nan, 'm/s')
    add('Peak downward velocity in stand-to-sit (T2)', float(-np.nanmin(vz[sit])) if sit.stop > sit.start else np.nan, 'm/s')
    add('Min T2 height in sit-to-stand (forward lean)', float(np.nanmin(H[sts])) if sts.stop > sts.start else np.nan, 'm')
    add('T2 height seated / upright', f'{seated:.3f} / {upright:.3f}', 'm')
    add('Peak trunk speed in sit-to-stand', float(np.nanmax(vtrunk[sts])) if sts.stop > sts.start else np.nan, 'm/s')
    for nm, sl in [('walk out', wo), ('walk back', wb)]:
        add(f'Mean horizontal speed, {nm}', float(np.nanmean(speed[sl])), 'm/s')
        add(f'Peak horizontal speed, {nm}', float(np.nanmax(speed[sl])), 'm/s')
    # steps: loading peaks of the vertical trunk acceleration (sacrum, else T12, else T2), one per foot contact;
    # this trial has no usable foot markers, so these peaks stand in for heel strikes (expect a short delay)
    accz = np.full(N, np.nan); asrc = np.array([''] * N, dtype=object)
    for d in ('0802', '4B38', 'D201'):
        az_ = acc[d][:, 2]; m_ = np.isfinite(az_)
        accz[m_] = az_[m_]; asrc[m_] = SITES[d]
    steps = []
    up_sl = seg(i_stand - 30, i_sit0 + 30)
    x = accz[up_sl]
    pk_, _ = find_peaks(np.nan_to_num(x, nan=9.81), height=10.8, distance=35, prominence=1.0)
    for p_ in pk_:
        i = up_sl.start + p_
        steps.append((label[i] or 'walk out', float(t[i]), float(accz[i]), asrc[i]))
    ST = pd.DataFrame(steps, columns=['phase', 'time_s', 'vertical_acc_peak_ms2', 'marker'])
    if len(ST):
        ST['step_time_s'] = ST.time_s.diff()
        ST.loc[ST.step_time_s > 1.0, 'step_time_s'] = np.nan
        add('Steps detected, standing to stand-to-sit', len(ST), 'n', 'vertical trunk-acceleration loading peaks (no foot markers in this trial)')
        for nm in ['walk out', 'turn 1', 'walk back', 'turn 2 + stand-to-sit']:
            s_ = ST[ST.phase == nm]
            if len(s_):
                add(f'Steps, {nm}', len(s_), 'n')
        stw = ST[ST.phase.isin(['walk out', 'walk back'])].step_time_s.dropna()
        if len(stw) >= 2:
            add('Step time, straight walking', float(stw.mean()), 's', f'SD {stw.std():.3f} s')
            add('Cadence, straight walking', float(60 / stw.mean()), 'steps/min')
    i_lean = int(np.nanargmin(np.where(np.arange(N) < i_stand, H, np.nan))) if i_stand > 0 else 0
    add('Maximum forward lean in sit-to-stand (T2 lowest; ~seat-off)', float(t[i_lean]), 's', 'time on the Qualisys clock')
    path = np.nansum(speed[int(i_stand):int(i_t2s)] / FQ) if np.isfinite(i_t2s) else np.nan
    add('Trunk horizontal path, standing to turn 2', float(path), 'm')
    rng = lambda x, sl: float(np.nanmax(x[sl]) - np.nanmin(x[sl])) if np.isfinite(x[sl]).sum() > 10 else np.nan
    for nm, sl in [('walk out', wo), ('walk back', wb)]:
        add(f'Thorax AP ROM (T12-T2), {nm}', rng(th_ap, sl), '°')
        add(f'Thorax lateral ROM (T12-T2), {nm}', rng(th_lat, sl), '°')
    add('Lower-trunk AP range (sacrum-T12) in stand-to-sit', rng(lo_ap, sit), '°')
    PR = pd.DataFrame(P, columns=['parameter', 'value', 'unit', 'definition'])

    # ---------------- 6. Shimmer anchors ----------------
    anchors = []
    ts_tug = time_stamp(a.tsv); ts_ref = time_stamp(a.ref_tsv) if a.ref_tsv else None
    dt = ts_tug - ts_ref if (ts_tug is not None and ts_ref is not None) else None
    files = {}
    if a.shimmer_dir:
        import shimmer_vs_qualisys as SQ
        for d in SITES:
            f = glob.glob(os.path.join(a.shimmer_dir, f'*{d}*.csv'))
            if f:
                files[d] = f[0]
    for d, m in SITES.items():
        pred = REF_ANCHORS[d] + dt * FS_IMU if dt is not None else np.nan
        row = dict(sensor=d, site=m, time_offset_from_5MWT_s=dt, predicted_anchor=pred, refined_lag_ms=np.nan,
                   r=np.nan, anchor=pred)
        if d in files and np.isfinite(pred):
            _, G, Awr, Aln = SQ.read_shimmer(files[d])
            A_ = Aln if d == '0802' else Awr          # 0802: WR accelerometer is faulty -> LN
            an = np.linalg.norm(A_, axis=1); an = np.nan_to_num(an, nan=np.nanmedian(an))
            bb, aa = butter(4, 6 / (FS_IMU / 2)); an = filtfilt(bb, aa, an)
            qa = np.linalg.norm(acc[d], axis=1); okq = np.isfinite(qa)
            okq[np.where(okq)[0][:5]] = False
            best = (-1, 0.0)
            for grid in (np.arange(-2, 2.0001, 0.01), None):
                if grid is None:
                    grid = np.arange(best[1] - 0.02, best[1] + 0.0201, 0.001)
                for lag in grid:
                    ia = np.interp(pred + (t + lag) * FS_IMU, np.arange(len(an)), an)
                    r = np.corrcoef(qa[okq], ia[okq])[0, 1]
                    if r > best[0]:
                        best = (r, lag)
            row.update(refined_lag_ms=best[1] * 1000, r=best[0])
            if best[0] > 0.9:
                row['anchor'] = pred + best[1] * FS_IMU
            print(f'  {d} ({m}): predicted anchor {pred:.2f}, xcorr lag {best[1] * 1000:+.0f} ms (r {best[0]:.3f}) -> {row["anchor"]:.2f}')
        anchors.append(row)
    AN = pd.DataFrame(anchors)

    # ---------------- 7. outputs ----------------
    TS = pd.DataFrame(dict(time_s=t, phase=label, T2_height_m=H, T2_height_norm=Hn, trunk_speed_3d_ms=vtrunk,
                           horizontal_speed_ms=speed, T2_vertical_velocity_ms=vz, heading_deg=heading, heading_source=hsrc, yaw_rate_degs=yaw_rate,
                           thorax_ap_deg=th_ap, thorax_lat_deg=th_lat, T12_local_ap_deg=t12_ap, T12_local_lat_deg=t12_lat,
                           lower_trunk_ap_deg=lo_ap, lower_trunk_lat_deg=lo_lat,
                           sacrum_height_m=S[:, 2], sacrum_vertical_velocity_ms=np.gradient(S[:, 2], 1 / FQ),
                           acc_T2_ms2=np.linalg.norm(acc['0802'], axis=1), acc_T12_ms2=np.linalg.norm(acc['4B38'], axis=1),
                           acc_sacrum_ms2=np.linalg.norm(acc['D201'], axis=1)))
    for c in TS.columns[2:]:
        if c != 'heading_source':
            TS[c] = TS[c].astype(float).round(5)
    TS.to_csv(os.path.join(a.out, 'qualisys_TUG_timeseries.csv'), index=False)
    PR.to_csv(os.path.join(a.out, 'qualisys_TUG_parameters.csv'), index=False)
    PH.to_csv(os.path.join(a.out, 'qualisys_TUG_phases.csv'), index=False)
    AN.to_csv(os.path.join(a.out, 'shimmer_TUG_anchors.csv'), index=False)
    xl = os.path.join(a.out, 'Qualisys_reference_TUG.xlsx')
    with pd.ExcelWriter(xl) as w:
        PR.to_excel(w, sheet_name='Parameters', index=False); PH.to_excel(w, sheet_name='Phases', index=False)
        ST.to_excel(w, sheet_name='Steps', index=False); AN.to_excel(w, sheet_name='Shimmer_anchors', index=False)
        cov.to_excel(w, sheet_name='Marker_coverage', index=False)
        if R is not None:
            R[R.frames >= 10].sort_values('frame0').to_excel(w, sheet_name='Label_repair', index=False)
        TS.to_excel(w, sheet_name='Timeseries_100Hz', index=False)
    print(f'Wrote {xl}')

    # ---------------- 8. report ----------------
    pdfp = os.path.join(a.out, 'Qualisys_reference_TUG.pdf')
    colors = {'seated': '#eeeeee', 'sit-to-stand': '#fde0c5', 'walk out': '#d9ecd0', 'turn 1': '#cfe0f3',
              'walk back': '#d9ecd0', 'turn 2 + stand-to-sit': '#e6d6ee'}
    def shade(ax):
        i = 0
        while i < N:
            j = i
            while j < N and label[j] == label[i]:
                j += 1
            if label[i] in colors:
                ax.axvspan(t[i], t[min(j, N - 1)], color=colors[label[i]], lw=0, zorder=0)
            i = j
    with PdfPages(pdfp) as pdf:
        fig, axs = plt.subplots(4, 1, figsize=(11.69, 8.27), sharex=True)
        fig.suptitle('TUG trial — Qualisys reference (12 Nov 2026): phases', x=0.02, ha='left', fontsize=13, fontweight='bold')
        axs[0].plot(t, H, color=QC, lw=2, label='T2 height'); axs[0].plot(t, S[:, 2], color='0.3', lw=1.5, label='sacrum height')
        axs[0].set_ylabel('m'); axs[0].legend(loc='upper right', fontsize=8, frameon=False)
        axs[1].plot(t, speed, color=QC, lw=2, label='horizontal'); axs[1].plot(t, vtrunk, color='0.3', lw=1, label='3D'); axs[1].set_ylabel('trunk speed m/s')
        axs[1].legend(loc='upper right', fontsize=8, frameon=False)
        axs[2].plot(t, heading, color=QC, lw=2); axs[2].set_ylabel('heading °')
        axs[3].plot(t, yaw_rate, color=QC, lw=2); axs[3].set_ylabel('yaw rate °/s'); axs[3].set_xlabel('time (s, Qualisys clock)')
        for ax in axs:
            shade(ax); ax.grid(alpha=0.3)
        hs = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
        fig.legend(hs, list(colors), loc='upper right', ncol=6, fontsize=8, frameon=False, bbox_to_anchor=(0.99, 0.975))
        fig.tight_layout(rect=(0, 0, 1, 0.94)); pdf.savefig(fig); plt.close(fig)

        fig, axs = plt.subplots(3, 1, figsize=(11.69, 8.27), sharex=True)
        fig.suptitle('Trunk inclination for the IMU comparison (heading frame; + = forward / left)', x=0.02, ha='left', fontsize=13, fontweight='bold')
        axs[0].plot(t, th_ap, color=QC, lw=2, label='thorax T12→T2 (0802)'); axs[0].plot(t, t12_ap, color='#1b9e77', lw=1.5, label='spine at T12 (4B38)')
        axs[0].plot(t, lo_ap, color='#7570b3', lw=1.5, label='lower trunk sacrum→T12'); axs[0].set_ylabel('AP °'); axs[0].legend(fontsize=8, frameon=False, ncol=3)
        axs[1].plot(t, th_lat, color=QC, lw=2); axs[1].plot(t, t12_lat, color='#1b9e77', lw=1.5); axs[1].plot(t, lo_lat, color='#7570b3', lw=1.5); axs[1].set_ylabel('lateral °')
        for k, (d, m) in enumerate(SITES.items()):
            axs[2].plot(t, np.linalg.norm(acc[d], axis=1), lw=1.3, label=f'{m} ({d})')
        axs[2].set_ylabel('|acc| m/s²'); axs[2].legend(fontsize=8, frameon=False, ncol=3); axs[2].set_xlabel('time (s, Qualisys clock)')
        for ax in axs:
            shade(ax); ax.grid(alpha=0.3)
        fig.tight_layout(rect=(0, 0, 1, 0.95)); pdf.savefig(fig); plt.close(fig)

        fig = plt.figure(figsize=(11.69, 8.27)); fig.suptitle('Parameters, phases and Shimmer anchors', x=0.02, ha='left', fontsize=13, fontweight='bold')
        def tab(ax, df, cw=None):
            ax.axis('off')
            cells = [[(f'{v:.3f}' if isinstance(v, float) else str(v)) for v in r] for r in df.values]
            tb = ax.table(cellText=cells, colLabels=list(df.columns), loc='upper left', cellLoc='left', colWidths=cw)
            tb.auto_set_font_size(False); tb.set_fontsize(7.5); tb.scale(1, 1.25)
        tab(fig.add_axes([0.02, 0.05, 0.6, 0.87]), PR[['parameter', 'value', 'unit']], [0.62, 0.22, 0.16])
        tab(fig.add_axes([0.64, 0.5, 0.35, 0.42]), PH, [0.75, 0.25])
        tab(fig.add_axes([0.64, 0.05, 0.35, 0.4]), AN[['sensor', 'site', 'refined_lag_ms', 'r', 'anchor']].rename(columns={'refined_lag_ms': 'lag ms'}).round(3), [0.14, 0.38, 0.17, 0.12, 0.2])
        pdf.savefig(fig); plt.close(fig)
    print(f'Wrote {pdfp}')
    print(PR.to_string(index=False)); print(PH.to_string(index=False))


if __name__ == '__main__':
    main()
