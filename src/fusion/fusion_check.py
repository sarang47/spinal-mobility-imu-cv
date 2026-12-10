#!/usr/bin/env python3
"""
fusion_check.py - does combining camera and IMU metrics improve agreement with Qualisys?
--------------------------------------------------------------------------------------
Tests the four combinations proposed in the 12 Nov 2026 summary, using the outputs the
whole pipeline already writes (run run_whole_pipeline.py first):

  A  TUG   camera trunk height  -> corrects the drifting IMU height
           (outcome: sit-to-stand and stand-to-sit durations)
  B  TUG   IMU turning (T2 gyro) -> combined with the camera's 2D turning
           (outcome: turn 1 duration, peak turning speed, turning-speed ICC/RMSE)
  C  5MWT  camera step length   -> calibrates the IMU step-length model per participant
           (outcome: step length and gait speed)
  D  5MWT  IMU step timing (sacrum) -> fills the steps the cameras missed
           (outcome: steps covered, step time, cadence)

For each test it reports camera alone, IMU alone and combined, each against Qualisys.
The combined result only "improves accuracy" if its error is smaller than the better of
the two single methods.

Run (Windows terminal):
  cd path\\to\\scripts
  py fusion_check.py --base "path\\to\\data_folder"
  (or set the GAIT_BASE environment variable to the data folder)

Writes  <base>\\Results_Fusion\\fusion_check.xlsx  and  fusion_check_summary.csv,
and prints the summary table.

Honest-test rules built in:
  - Calibration factors (C) use leave-one-out: a step is never corrected with itself.
  - The IMU event delay (D) is estimated from camera vs IMU only, never from Qualisys.
  - Weights and cut-offs (A, B) are reported for every value tried, not only the best one.
    With one trial, choosing the best value on the same data is optimistic: in the main
    study, fix them on some participants and test on the others.
"""
import argparse, glob, os, re, sys
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

# ----------------------------------------------------------------- paths
def default_base():
    try:
        import gait_paths
        return gait_paths.base()
    except Exception:
        return os.environ.get('GAIT_BASE', os.path.join('.', 'data'))

def find_file(*cands):
    for c in cands:
        hits = glob.glob(c)
        if hits:
            return sorted(hits)[0]
    return None

# ----------------------------------------------------------------- statistics
def icc_a1(a, b):
    X = np.c_[a, b]; X = X[np.isfinite(X).all(1)]
    n = len(X)
    if n < 5:
        return np.nan
    m = X.mean()
    msr = 2 * ((X.mean(1) - m) ** 2).sum() / (n - 1)
    msc = n * ((X.mean(0) - m) ** 2).sum()
    mse = ((X - X.mean(1, keepdims=True) - X.mean(0) + m) ** 2).sum() / (n - 1)
    return (msr - mse) / (msr + mse + 2 * (msc - mse) / n)

def rmse(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[np.isfinite(d)]
    return float(np.sqrt(np.mean(d ** 2))) if len(d) else np.nan

def pct(x, ref):
    return 100.0 * (x - ref) / ref if (np.isfinite(x) and np.isfinite(ref) and ref) else np.nan

def lowpass(x, fc, fs):
    b, a = butter(2, fc / (fs / 2))
    return filtfilt(b, a, x)

ROWS = []   # summary rows: test, metric, method, value, qualisys, error, abs_pct_error

def add(test, metric, method, value, ref, unit=''):
    e = value - ref if np.isfinite(value) and np.isfinite(ref) else np.nan
    ROWS.append(dict(test=test, metric=metric, unit=unit, method=method, value=value,
                     qualisys=ref, error=e, abs_pct_error=abs(pct(value, ref)) if np.isfinite(e) else np.nan))

# ================================================================= TUG
def tug_inputs(base):
    imu_x = find_file(os.path.join(base, 'Results_TUG', 'IMU', 'TUG_IMU_vs_Qualisys.xlsx'))
    cam_x = find_file(os.path.join(base, 'Results_TUG', 'Sports2D', 'TUG_Sports2D_vs_Qualisys.xlsx'))
    ph = find_file(os.path.join(base, 'Results_TUG', 'qualisys_TUG_phases.csv'))
    if not (imu_x and cam_x and ph):
        print('  TUG inputs missing (need Results_TUG IMU and Sports2D workbooks and qualisys_TUG_phases.csv); TUG tests skipped.')
        return None
    S = pd.read_excel(imu_x, sheet_name='Series_100Hz')
    IE = pd.read_excel(imu_x, sheet_name='Events')
    cams = pd.read_excel(cam_x, sheet_name=None)
    Q = pd.read_csv(ph)
    qev = dict(zip(Q.event, Q.time_s))
    iev = dict(zip(IE.event, IE.IMU_s))
    return S, cams, qev, iev

def ev(d, key):
    for k, v in d.items():
        if k.lower().startswith(key.lower()):
            return float(v)
    return np.nan

def height_phases(t, h, t_on, t_end_hint):
    """Shared rule for every system: standing reached = first frame >= 0.95 after onset;
    stand-to-sit start = last frame >= 0.95 before the end; end = first frame <= 0.10 after that."""
    ok = np.isfinite(h)
    up = np.where(ok & (t > t_on) & (h >= 0.95))[0]
    if not len(up):
        return np.nan, np.nan, np.nan
    t_stand = t[up[0]]
    before_end = np.where(ok & (h >= 0.95) & (t < t_end_hint))[0]
    t_s2s = t[before_end[-1]] if len(before_end) else np.nan
    down = np.where(ok & (t > t_s2s) & (h <= 0.10))[0]
    t_end = t[down[0]] if len(down) else np.nan
    return t_stand, t_s2s, t_end

def test_A(S, cams, qev, iev):
    print('\nA  TUG: camera trunk height corrects the IMU height (phase durations)')
    t = S.time_s.values; fs = 1 / np.median(np.diff(t))
    Qh = S['Q_T2_height_norm'].values
    Ih = S[[c for c in S.columns if c.startswith('IMU_T12_height_norm')][0]].values
    C1 = cams.get('Cam1_series')
    if C1 is None or 'height_norm' not in C1:
        print('   Cam1_series with height_norm not found in the Sports2D workbook; test A skipped.'); return
    C1 = C1.dropna(subset=['t_qualisys', 'height_norm'])
    if 'edge_ok' in C1:
        C1 = C1[C1.edge_ok.astype(bool)]
    Ch = np.interp(t, C1.t_qualisys.values, C1.height_norm.values, left=np.nan, right=np.nan)
    gap = np.ones_like(t, bool)                      # mark frames with no camera sample within 0.1 s
    tc = C1.t_qualisys.values
    idx = np.searchsorted(tc, t).clip(1, len(tc) - 1)
    gap = np.minimum(abs(t - tc[idx]), abs(t - tc[idx - 1])) > 0.1
    Ch[gap] = np.nan

    q_on, q_end = ev(qev, 'Movement onset'), ev(qev, 'Seated')
    q_sts = ev(qev, 'Standing reached') - q_on
    q_s2s = q_end - ev(qev, 'Stand-to-sit start')
    i_on, i_end = ev(iev, 'Movement onset'), ev(iev, 'Seated')

    # seated and upright levels from IMU events only (no Qualisys information is used)
    i_stand, i_t1 = ev(iev, 'Standing reached'), ev(iev, 'Turn 1 start')
    def renorm(h):
        seated = np.nanmedian(h[(t < i_on)]) if (t < i_on).any() else np.nanpercentile(h, 5)
        walk = (t > i_stand + 0.3) & (t < i_t1)
        upright = np.nanmedian(h[walk]) if walk.sum() > 10 else np.nanpercentile(h, 95)
        return (h - seated) / (upright - seated)

    def durations(h, on, end):
        # same rule as the pipeline: onset and end (seated and still) come from the IMU gyroscope,
        # standing reached and stand-to-sit start from the height signal being tested
        ts, t2, _ = height_phases(t, h, on, end)
        return ts - on, end - t2

    sts_I, s2s_I = durations(Ih, i_on, i_end)
    CE = cams.get('Events')
    if CE is not None:
        ce = dict(zip(CE.event, CE.Camera_s))
        sts_C = ev(ce, 'Standing reached') - ev(ce, 'Movement onset')
        s2s_C = ev(ce, 'Seated') - ev(ce, 'Stand-to-sit start')
    else:
        sts_C = s2s_C = np.nan
    add('A TUG', 'Sit-to-stand duration', 'IMU alone', sts_I, q_sts, 's')
    add('A TUG', 'Stand-to-sit duration', 'IMU alone', s2s_I, q_s2s, 's')
    add('A TUG', 'Sit-to-stand duration', 'Camera alone', sts_C, q_sts, 's')
    add('A TUG', 'Stand-to-sit duration', 'Camera alone', s2s_C, q_s2s, 's')
    add('A TUG', 'Height vs Qualisys T2, ICC', 'IMU alone', icc_a1(Qh, Ih), 1.0)
    add('A TUG', 'Height vs Qualisys T2, ICC', 'Camera alone', icc_a1(Qh, Ch), 1.0)
    for fc in (0.2, 0.5, 1.0):
        d = Ch - Ih
        ok = np.isfinite(d)
        if ok.sum() < 20:
            continue
        d = np.interp(t, t[ok], d[ok])             # carry the correction across camera gaps
        F = Ih + lowpass(d, fc, fs)                # complementary: IMU fast changes + camera slow level
        F = renorm(F)                              # back to 0 = seated, 1 = upright, like the inputs
        sts_F, s2s_F = durations(F, i_on, i_end)
        m = f'Combined (complementary, {fc} Hz)'
        add('A TUG', 'Sit-to-stand duration', m, sts_F, q_sts, 's')
        add('A TUG', 'Stand-to-sit duration', m, s2s_F, q_s2s, 's')
        add('A TUG', 'Height vs Qualisys T2, ICC', m, icc_a1(Qh, F), 1.0)

def turn_window(t, w, t0, t1):
    """Turn start and end = turning speed above 15 % of its peak (min 15 deg/s), inside [t0, t1]."""
    m = (t >= t0) & (t <= t1) & np.isfinite(w)
    if m.sum() < 5:
        return np.nan, np.nan, np.nan
    tt, ww = t[m], abs(w[m])
    k = np.argmax(ww); pk = ww[k]; thr = max(15.0, 0.15 * pk)
    a = k
    while a > 0 and ww[a - 1] > thr:
        a -= 1
    b = k
    while b < len(ww) - 1 and ww[b + 1] > thr:
        b += 1
    return tt[b] - tt[a], pk, tt[k]

def test_B(S, cams, qev):
    print('B  TUG: IMU turning (T2 gyroscope) combined with the camera turning')
    t = S.time_s.values
    Qw = S['Q_yaw_rate'].values
    Iw = S[[c for c in S.columns if c.startswith('IMU_yaw_rate')][0]].values
    CS = cams.get('Combined_series_100Hz')
    if CS is None or 'yaw' not in CS:
        print('   Combined_series_100Hz (camera yaw) not found; test B skipped.'); return
    Cw = np.interp(t, CS.time_s.values, CS.yaw.values, left=np.nan, right=np.nan)
    valid = np.interp(t, CS.time_s.values, CS.source.notna().astype(float).values, left=0, right=0) > 0.5
    Cw[~valid] = np.nan
    # sign: align camera yaw sign with the IMU over the whole test
    if np.nansum(Cw * Iw) < 0:
        Cw = -Cw
    t1s, t1e = ev(qev, 'Turn 1 start'), ev(qev, 'Turn 1 end')
    t2s, t2e = ev(qev, 'Turn 2'), ev(qev, 'Seated')
    win1, win2 = (t1s - 1.5, t1e + 1.5), (t2s - 1.0, t2e)
    q_d1, q_p1, _ = turn_window(t, Qw, *win1)
    _, q_p2, _ = turn_window(t, Qw, *win2)
    methods = {'Camera alone': np.where(np.isfinite(Cw), Cw, 0.0), 'IMU alone': Iw}
    for w in (0.25, 0.5, 0.75):
        methods[f'Combined (camera weight {w})'] = np.where(np.isfinite(Cw), w * Cw + (1 - w) * Iw, Iw)
    for name, x in methods.items():
        d1, p1, _ = turn_window(t, x, *win1)
        _, p2, _ = turn_window(t, x, *win2)
        add('B TUG', 'Turn 1 duration', name, d1, q_d1, 's')
        add('B TUG', 'Turn 1 peak turning speed', name, p1, q_p1, 'deg/s')
        add('B TUG', 'Turn 2 peak turning speed', name, p2, q_p2, 'deg/s')
        add('B TUG', 'Turning speed vs Qualisys, ICC', name, icc_a1(abs(Qw), abs(x)), 1.0)
        ROWS.append(dict(test='B TUG', metric='Turning speed vs Qualisys, RMSE', unit='deg/s', method=name,
                         value=rmse(abs(Qw), abs(x)), qualisys=0.0, error=rmse(abs(Qw), abs(x)), abs_pct_error=np.nan))

# ================================================================= 5MWT
def mwt_inputs(base):
    R = os.path.join(base, 'Results_5MWT_Trial_2')
    ov = find_file(os.path.join(R, 'overlay_steps.csv'))
    imu = find_file(os.path.join(R, 'IMU', 'imu_steps.csv'))
    cst = find_file(os.path.join(R, 'Combined_cameras_split', 'combined_cameras_steps.csv'),
                    os.path.join(R, 'Combined_cameras*', 'combined_cameras_steps.csv'))
    sp = sorted(glob.glob(os.path.join(R, 'Cam*', 'report', 'Cam*_spatiotemporal.csv')))
    if not (ov and imu):
        print('  5MWT inputs missing (overlay_steps.csv and IMU/imu_steps.csv); 5MWT tests skipped.')
        return None
    return pd.read_csv(ov), pd.read_csv(imu), (pd.read_csv(cst) if cst else None), sp

def camera_step_lengths(sp_files):
    """Per-step camera step lengths from Cam*_spatiotemporal.csv: (camera, step start time, length)."""
    out = []
    for f in sp_files:
        cam = os.path.basename(f).split('_')[0]
        D = pd.read_csv(f)
        starts = {}
        for p in D.parameter:
            m = re.match(r'Step time (\S+) at ([\d.]+) s', str(p))
            if m:
                starts[m.group(1)] = float(m.group(2))
        for _, r in D.iterrows():
            m = re.match(r'Step length (\S+) \(m\)', str(r.parameter))
            if m and m.group(1) in starts and np.isfinite(r.camera):
                out.append(dict(camera=cam, start=starts[m.group(1)], length=float(r.camera)))
    return pd.DataFrame(out)

def test_C(ov, imu, sp_files):
    print('C  5MWT: camera step length calibrates the IMU step-length model')
    CL = camera_step_lengths(sp_files)
    if not len(CL):
        print('   no per-step camera step lengths found in Cam*_spatiotemporal.csv; test C skipped.'); return
    # match each camera step to the IMU step whose start is nearest (IMU events lag by ~0.07 s)
    pairs = []
    for _, r in CL.iterrows():
        k = int(np.argmin(abs(imu.t0.values - r.start)))
        if abs(imu.t0.values[k] - r.start) < 0.25:
            pairs.append(dict(imu_idx=k, camera=r.camera, cam_len=r.length, imu_len=imu.step_length.values[k],
                              ratio=r.length / imu.step_length.values[k]))
    P = pd.DataFrame(pairs)
    print(f'   camera steps used for calibration: {len(P)} '
          f'({", ".join(f"{a}: {b:.3f}" for a, b in zip(P.camera, P.ratio)) if len(P) else "none"})')
    if not len(P):
        return
    Qs = ov[ov.system == 'Qualisys'].set_index('step')
    Is = ov[ov.system == 'IMU'].set_index('step')
    Cs = ov[ov.system == 'Camera'].set_index('step')
    rows = []
    for step in Qs.index:
        if step not in Is.index:
            continue
        il, it = Is.loc[step, 'step_length'], Is.loc[step, 'step_time']
        k_imu = int(np.argmin(abs(imu.t1.values - Is.loc[step, 'heel_strike'])))
        other = P[P.imu_idx != k_imu]                       # leave-one-out
        f = other.ratio.mean() if len(other) else np.nan
        rows.append(dict(step=step, Q_len=Qs.loc[step, 'step_length'], Q_speed=Qs.loc[step, 'speed'],
                         IMU_len=il, IMU_speed=il / it, Fused_len=il * f, Fused_speed=il * f / it,
                         Cam_len=Cs.loc[step, 'step_length'] if step in Cs.index else np.nan,
                         Cam_speed=Cs.loc[step, 'speed'] if step in Cs.index else np.nan, factor=f))
    T = pd.DataFrame(rows)
    for metric, q, i, f_, c, u in [('Step length', 'Q_len', 'IMU_len', 'Fused_len', 'Cam_len', 'm'),
                                   ('Gait speed', 'Q_speed', 'IMU_speed', 'Fused_speed', 'Cam_speed', 'm/s')]:
        add('C 5MWT', f'{metric} (mean of {len(T)} Qualisys steps)', 'IMU alone', T[i].mean(), T[q].mean(), u)
        add('C 5MWT', f'{metric} (mean of {len(T)} Qualisys steps)', 'Combined (camera-calibrated IMU)', T[f_].mean(), T[q].mean(), u)
        cm = T[c].notna()
        if cm.any():
            add('C 5MWT', f'{metric} (camera-seen steps only, n={cm.sum()})', 'Camera alone', T.loc[cm, c].mean(), T.loc[cm, q].mean(), u)
        ROWS.append(dict(test='C 5MWT', metric=f'{metric}, per-step RMSE', unit=u, method='IMU alone',
                         value=rmse(T[i], T[q]), qualisys=0.0, error=rmse(T[i], T[q]), abs_pct_error=np.nan))
        ROWS.append(dict(test='C 5MWT', metric=f'{metric}, per-step RMSE', unit=u, method='Combined (camera-calibrated IMU)',
                         value=rmse(T[f_], T[q]), qualisys=0.0, error=rmse(T[f_], T[q]), abs_pct_error=np.nan))
    return T

def test_D(ov, imu, cst):
    print('D  5MWT: IMU step timing fills the steps the cameras missed')
    if cst is None:
        print('   combined_cameras_steps.csv not found; test D skipped.'); return
    Qs = ov[ov.system == 'Qualisys']
    qhs = np.unique(np.round(np.r_[Qs.heel_strike.values, (Qs.heel_strike - Qs.step_time).values], 3))
    lo, hi = qhs.min() - 0.15, qhs.max() + 0.15
    cam = np.sort(cst.loc[~cst.at_edge.astype(bool), 't'].values)
    ih = np.unique(np.r_[imu.t0.values, imu.t1.values])
    # IMU delay estimated from camera vs IMU only (no Qualisys)
    lag = [ih[np.argmin(abs(ih - c))] - c for c in cam if abs(ih - c).min() < 0.25]
    delay = float(np.median(lag)) if lag else 0.0
    ihc = ih - delay
    fused = list(cam) + [x for x in ihc if abs(cam - x).min() > 0.25] if len(cam) else list(ihc)
    fused = np.sort(np.array(fused))

    def steps(ev_t):
        e = np.sort(ev_t[(ev_t >= lo) & (ev_t <= hi)])
        st = np.diff(e); keep = st < 0.9          # a longer gap means a missed heel strike, not a step
        return e, st[keep]

    q_st = Qs.step_time.mean()
    out = {}
    for name, e_t in [('Camera alone', cam), ('IMU alone (delay-corrected)', ihc), ('Combined (camera + IMU fill)', fused)]:
        e, st = steps(np.asarray(e_t, float))
        out[name] = (e, st)
        add('D 5MWT', 'Steps measured in the Qualisys section', name, float(len(st)), float(len(Qs)), 'n')
        add('D 5MWT', 'Step time (mean)', name, st.mean() if len(st) else np.nan, q_st, 's')
        add('D 5MWT', 'Cadence', name, 60 / st.mean() if len(st) else np.nan, 60 / q_st, 'steps/min')
        err = [ (x - qhs[np.argmin(abs(qhs - x))]) * 1000 for x in e if abs(qhs - x).min() < 0.25]
        ROWS.append(dict(test='D 5MWT', metric='Heel-strike timing vs Qualisys, mean abs', unit='ms', method=name,
                         value=float(np.mean(np.abs(err))) if err else np.nan, qualisys=0.0,
                         error=float(np.mean(np.abs(err))) if err else np.nan, abs_pct_error=np.nan))
    print(f'   IMU delay from camera vs IMU: {delay * 1000:.0f} ms (n={len(lag)})')
    return delay

# ================================================================= main
def verdict(R):
    """For each test and metric: is the best combined result better than the better single method?"""
    out = []
    for (test, metric), g in R.groupby(['test', 'metric'], sort=False):
        lower_better = not metric.endswith('ICC') and 'Steps measured' not in metric
        score = g.abs_pct_error.where(g.abs_pct_error.notna(), g.error.abs())
        if metric.endswith('ICC'):
            score = -g.value
        if 'Steps measured' in metric:
            score = -g.value
        g = g.assign(score=score.values)
        single = g[~g.method.str.startswith('Combined')]
        comb = g[g.method.str.startswith('Combined')]
        if not len(single) or not len(comb):
            continue
        bs, bc = single.loc[single.score.idxmin()], comb.loc[comb.score.idxmin()]
        better = bc.score < bs.score - 1e-9
        cam = single[single.method.str.startswith('Camera')]
        imu = single[single.method.str.startswith('IMU')]
        vs = lambda s_: ('' if not len(s_) else ('YES' if bc.score < s_.score.min() - 1e-9 else 'no'))
        out.append(dict(test=test, metric=metric, best_single=bs.method, best_single_value=bs.value,
                        best_combined=bc.method, best_combined_value=bc.value, qualisys=bs.qualisys,
                        better_than_camera=vs(cam), better_than_IMU=vs(imu),
                        combined_improves='YES' if better else 'no'))
    return pd.DataFrame(out)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base', default=default_base(), help='data folder (contains Results_TUG and Results_5MWT_Trial_2)')
    a = ap.parse_args()
    print(f'Data folder: {a.base}')
    T = tug_inputs(a.base)
    if T:
        S, cams, qev, iev = T
        test_A(S, cams, qev, iev)
        test_B(S, cams, qev)
    M = mwt_inputs(a.base)
    C_table = None
    if M:
        ov, imu, cst, sp = M
        C_table = test_C(ov, imu, sp)
        test_D(ov, imu, cst)
    if not ROWS:
        sys.exit('Nothing was tested: check --base points at the folder with Results_TUG and Results_5MWT_Trial_2.')
    R = pd.DataFrame(ROWS)
    V = verdict(R)
    od = os.path.join(a.base, 'Results_Fusion'); os.makedirs(od, exist_ok=True)
    R.to_csv(os.path.join(od, 'fusion_check_all.csv'), index=False)
    V.to_csv(os.path.join(od, 'fusion_check_summary.csv'), index=False)
    with pd.ExcelWriter(os.path.join(od, 'fusion_check.xlsx')) as w:
        V.round(4).to_excel(w, sheet_name='Summary', index=False)
        R.round(4).to_excel(w, sheet_name='All_results', index=False)
        if C_table is not None:
            C_table.round(4).to_excel(w, sheet_name='C_5MWT_steps', index=False)
    pd.set_option('display.width', 200, 'display.max_columns', 20, 'display.max_colwidth', 45)
    print('\nAll results (error = method minus Qualisys; abs_pct_error in %):')
    print(R[['test', 'metric', 'method', 'value', 'qualisys', 'abs_pct_error']].round(3).to_string(index=False))
    print('\nSummary: does the best combined result beat the better single method?')
    print(V[['test', 'metric', 'best_combined', 'best_combined_value', 'qualisys', 'better_than_camera', 'better_than_IMU', 'combined_improves']].round(3).to_string(index=False))
    print(f'\nSaved: {os.path.join(od, "fusion_check.xlsx")}')
    print('Note: one participant, one trial. Treat YES/no as a first indication; confirm in the main study '
          'with weights fixed on some participants and tested on others.')

if __name__ == '__main__':
    main()
