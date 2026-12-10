"""Repair QTM label swaps in a TSV export (used for the 12 Nov TUG trial).

1. Split every labelled trajectory into continuous fragments (break at gaps or >40 mm/frame jumps).
2. Link fragments into physical tracks: a fragment that ends where another (any label) starts, within
   5 frames and ~25 mm of the extrapolated position, is the same marker (QTM swapped the label, not the marker).
3. Score each time block: labels in a block are trusted when every rigid-segment distance (static trial)
   among the labelled markers agrees within 30 mm (non-rigid T12/shank/upper-arm markers 60 mm).
4. Each track gets the label it carries in trusted blocks (frame-weighted vote).
5. Tracks with no trusted label are fitted to free marker names of their rigid group by distance
   templates against already identified tracks (>= 2 identified partners, error < 25 mm).
"""
import sys, itertools, numpy as np, pandas as pd

GROUPS = {
    'pelvis': ['WaistBack', 'WaistR', 'WaistRFront', 'WaistL', 'WaistLFront'],
    'thorax': ['SpineThoracic2', 'Chest', 'LShoulderTop', 'RShoulderTop', 'SpineThoracic12'],
    'head': ['HeadL', 'HeadR', 'HeadFront'],
    'Lthigh': ['LThighFrontLow', 'LKneeOut', 'LKneeIn'],
    'Rthigh': ['RThighFrontLow', 'RKneeOut', 'RKneeIn'],
    'Lshank': ['LShinFrontHigh', 'LAnkleOut'], 'Rshank': ['RShinFrontHigh', 'RAnkleOut'],
    'Lfoot': ['LHeelBack', 'LForefoot2', 'LForefoot5'],
    'Rfoot': ['RHeelBack', 'RForefoot2', 'RForefoot5'],
    'Larm': ['LElbowOut', 'LElbowIn', 'LArm'], 'Rarm': ['RElbowOut', 'RElbowIn', 'RArm'],
    'Lhand': ['LWristIn', 'LWristOut', 'LHand2'], 'Rhand': ['RWristIn', 'RWristOut', 'RHand2'],
}


def load(tsv):
    with open(tsv) as f:
        head = [next(f) for _ in range(11)]
    skip = next(i for i, l in enumerate(head) if l.startswith('Frame'))
    q = pd.read_csv(tsv, sep='\t', skiprows=skip)
    names = [c[:-2] for c in q.columns if c.endswith(' X')]
    X = np.stack([q[[n + ' X', n + ' Y', n + ' Z']].values for n in names], 1).astype(float)   # T x M x 3
    X[(X == 0).all(2)] = np.nan
    return head[:skip], q, names, X


def fragments(X, names, jump=40, minlen=8):
    F = []
    for j, n in enumerate(names):
        P = X[:, j]; ok = np.isfinite(P).all(1)
        d = np.r_[np.inf, np.linalg.norm(np.diff(P, axis=0), axis=1)]
        start = None
        for i in range(len(P) + 1):
            brk = i == len(P) or (not ok[i]) or (d[i] > jump)
            if start is not None and brk:
                if i - start >= minlen:
                    F.append(dict(label=n, f0=start, f1=i, P=P[start:i]))
                start = None
            if i < len(P) and ok[i] and start is None:
                start = i
    return F


def tmpl(static_tsv):
    _, _, names, X = load(static_tsv)
    return {n: np.nanmedian(X[:, j], 0) for j, n in enumerate(names) if np.isfinite(X[:, j]).any()}


def write_tsv(head, q, names, Y, out):
    head = list(head)
    for i, l in enumerate(head):
        if l.startswith('NO_OF_MARKERS'):
            head[i] = f'NO_OF_MARKERS\t{len(names)}\n'
        elif l.startswith('MARKER_NAMES'):
            head[i] = 'MARKER_NAMES\t' + '\t'.join(names) + '\n'
        elif l.startswith('TRAJECTORY_TYPES'):
            head[i] = 'TRAJECTORY_TYPES\t' + '\t'.join(['Measured'] * len(names)) + '\n'
    with open(out, 'w', newline='') as f:
        f.writelines(head)
        cols = ['Frame', 'Time'] + [f'{n} {a}' for n in names for a in 'XYZ']
        f.write('\t'.join(cols) + '\n')
        Z = np.nan_to_num(Y, nan=0.0).reshape(len(Y), -1)
        for k in range(len(Y)):
            f.write(f"{int(q.Frame.iloc[k])}\t{q.Time.iloc[k]:.5f}\t" + '\t'.join(f'{v:.3f}' for v in Z[k]) + '\n')


LOOSE = {'SpineThoracic12', 'LShinFrontHigh', 'RShinFrontHigh', 'LArm', 'RArm'}
# tolerance (mm) for distances between markers of different groups; None = not used (joint moves too much)
NEAR = {frozenset(['pelvis', 'thorax']): 90, frozenset(['head', 'thorax']): 70, frozenset(['Lthigh', 'Lshank']): 45,
        frozenset(['Rthigh', 'Rshank']): 45, frozenset(['Lshank', 'Lfoot']): 40, frozenset(['Rshank', 'Rfoot']): 40,
        frozenset(['Larm', 'Lhand']): None, frozenset(['Rarm', 'Rhand']): None}


def pair_tol(m1, m2):
    g1, g2 = GROUP_OF.get(m1), GROUP_OF.get(m2)
    if g1 == g2:
        return 60 if (m1 in LOOSE or m2 in LOOSE) else 30
    return NEAR.get(frozenset([g1, g2]))
GROUP_OF = {m: g for g, ms in GROUPS.items() for m in ms}


def tracks(F):
    links = []
    for i, f in enumerate(F):
        e = f['P'][-1]; ve = (f['P'][-1] - f['P'][-3]) / 2 if len(f['P']) >= 3 else 0
        for k, g in enumerate(F):
            gap = g['f0'] - f['f1']
            if 0 <= gap <= 5:
                d = np.linalg.norm(g['P'][0] - (e + ve * (gap + 1)))
                if d < 25 + 10 * gap:
                    links.append((d, i, k))
    nxt, prv = {}, {}
    for d, i, k in sorted(links):
        if i not in nxt and k not in prv:
            nxt[i] = k; prv[k] = i
    out = []
    for i in range(len(F)):
        if i in prv:
            continue
        c = [i]
        while c[-1] in nxt:
            c.append(nxt[c[-1]])
        out.append(c)
    return out


def block_trust(X, names, T, F):
    bps = sorted(set([f['f0'] for f in F] + [f['f1'] for f in F]))
    trust = {}
    for a, b in zip(bps[:-1], bps[1:]):
        for g, ms in GROUPS.items():
            ms = [m for m in ms if m in names and m in T and np.isfinite(X[a:b, names.index(m), 0]).mean() > 0.8]
            if len(ms) < 2:
                continue
            ok = True; npair = 0
            for m1, m2 in itertools.combinations(ms, 2):
                d = np.nanmedian(np.linalg.norm(X[a:b, names.index(m1)] - X[a:b, names.index(m2)], axis=1))
                tol = 60 if (m1 in LOOSE or m2 in LOOSE) else 30
                if abs(d - np.linalg.norm(T[m1] - T[m2])) > tol:
                    ok = False; break
                npair += 1
            for m in ms:
                trust[(a, b, m)] = ok and (len(ms) >= 3 or g in ('Larm', 'Rarm'))   # a lone pair is weak evidence
    # propagate: an untrusted label is trusted when its distances to >= 2 trusted markers of the block fit the template
    for a, b in zip(bps[:-1], bps[1:]):
        for it in range(3):
            tr = [m for m in names if trust.get((a, b, m))]
            for m in names:
                if trust.get((a, b, m)) or m not in T or np.isfinite(X[a:b, names.index(m), 0]).mean() < 0.8:
                    continue
                n_ok, bad = 0, False
                for m2 in tr:
                    tol = pair_tol(m, m2)
                    if tol is None:
                        continue
                    d = np.nanmedian(np.linalg.norm(X[a:b, names.index(m)] - X[a:b, names.index(m2)], axis=1))
                    if abs(d - np.linalg.norm(T[m] - T[m2])) > tol:
                        bad = True; break
                    n_ok += 1
                if not bad and n_ok >= 2:
                    trust[(a, b, m)] = True
    return bps, trust


def repair(tsv, static_tsv, verbose=True):
    head, q, names, X = load(tsv)
    T = tmpl(static_tsv)
    F = fragments(X, names, minlen=1)
    C = tracks(F)
    bps, trust = block_trust(X, names, T, F)
    ident = {}
    votes_all = []
    for ci, c in enumerate(C):
        votes = {}
        for k in c:
            f = F[k]
            for a, b in zip(bps[:-1], bps[1:]):
                if a >= f['f0'] and b <= f['f1'] and trust.get((a, b, f['label'])):
                    votes[f['label']] = votes.get(f['label'], 0) + (b - a)
        votes_all.append(votes)
        if votes:
            lab, n = max(votes.items(), key=lambda kv: kv[1])
            if n >= 0.6 * sum(votes.values()):
                ident[ci] = lab
    # conflicts: two tracks with the same identity overlapping in time -> keep the one with more trusted frames
    span = lambda ci: (F[C[ci][0]]['f0'], F[C[ci][-1]]['f1'])
    for lab in set(ident.values()):
        cs = sorted([ci for ci in ident if ident[ci] == lab], key=lambda ci: -votes_all[ci].get(lab, 0))
        kept = []
        for ci in cs:
            occ = np.zeros(len(X), bool)
            for k in C[ci]:
                occ[F[k]['f0']:F[k]['f1']] = True
            if any((occ & o).sum() > 3 for o in kept):
                del ident[ci]
            else:
                kept.append(occ)
    # track arrays
    def arr(ci):
        A = np.full((len(X), 3), np.nan)
        for k in C[ci]:
            A[F[k]['f0']:F[k]['f1']] = F[k]['P']
        return A
    TA = {ci: arr(ci) for ci in range(len(C))}
    # fit unidentified tracks
    for sweep in range(3):
        changed = False
        for ci in sorted(range(len(C)), key=lambda ci: -np.isfinite(TA[ci][:, 0]).sum()):
            if ci in ident or np.isfinite(TA[ci][:, 0]).sum() < 10:
                continue
            best = None
            for m in T:
                if m not in GROUP_OF:
                    continue
                occ = np.isfinite(TA[ci][:, 0])
                if any(ident.get(cj) == m and (np.isfinite(TA[cj][:, 0]) & occ).sum() > 3 for cj in ident):
                    continue
                partners = [cj for cj, l in ident.items() if l in T and pair_tol(m, l) is not None]
                errs, same = [], 0
                for cj in partners:
                    ov = occ & np.isfinite(TA[cj][:, 0])
                    if ov.sum() < 5:
                        continue
                    d = np.nanmedian(np.linalg.norm(TA[ci][ov] - TA[cj][ov], axis=1))
                    tol = pair_tol(m, ident[cj]) * (0.8 if GROUP_OF[m] == GROUP_OF.get(ident[cj]) else 1)
                    errs.append(abs(d - np.linalg.norm(T[m] - T[ident[cj]])) / tol)
                    same += GROUP_OF[m] == GROUP_OF.get(ident[cj])
                if len(errs) >= 3 and max(errs) < 1 and same >= 1:
                    sc = np.mean(errs)
                    if best is None or sc < best[0]:
                        best = (sc, m)
            if best is not None:
                ident[ci] = best[1]; changed = True
        if not changed:
            break
    out_names = names + [m for g in GROUPS.values() for m in g if m in T and m not in names]
    Y = np.full((len(X), len(out_names), 3), np.nan)
    rows = []
    for ci, c in enumerate(C):
        lab = ident.get(ci)
        nfr = int(np.isfinite(TA[ci][:, 0]).sum())
        rows.append((ci, F[c[0]]['f0'], F[c[-1]]['f1'], nfr, ' > '.join(f"{F[k]['label']}[{F[k]['f0']}-{F[k]['f1']}]" for k in c), lab))
        if lab is None:
            continue
        j = out_names.index(lab); ok = np.isfinite(TA[ci][:, 0])
        Y[ok, j] = TA[ci][ok]
    R = pd.DataFrame(rows, columns=['track', 'frame0', 'frame1', 'frames', 'tsv_labels', 'identified_as'])
    return head, q, names, out_names, X, Y, R


if __name__ == '__main__':
    if len(sys.argv) < 4:
        sys.exit('usage: py qtm_label_repair.py <trial.tsv> <static.tsv> <out_repaired.tsv>')
    tsv, static, out = sys.argv[1:4]
    head, q, names, out_names, X, Y, R = repair(tsv, static)
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500); pd.set_option('display.max_colwidth', 120)
    print(R[R.frames >= 10].sort_values('frame0').to_string(index=False))
    R.to_csv(out.replace('.tsv', '_track_map.csv'), index=False)
    write_tsv(head, q, out_names, Y, out)
    for j, n in enumerate(out_names):
        b = np.isfinite(X[:, j, 0]).mean() * 100 if j < len(names) else 0
        print(f'{n:16s} labelled {b:5.1f}%  repaired {np.isfinite(Y[:, j, 0]).mean() * 100:5.1f}%')
