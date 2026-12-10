#!/usr/bin/env python3
"""
make_pose2sim_calibration.py
--------------------------------------------------------------------------
Builds the Pose2Sim "calibration" folder from your phone videos:

  calibration/intrinsics/int_cam01_img/*.jpg   40 sharp, varied checkerboard frames per camera
  calibration/extrinsics/ext_cam01_img/*.jpg   1 empty-scene frame per camera, taken from the trial video
  calibration_checks/                          coverage pictures + intrinsics check (RMS, fx, fy, cx, cy)
  calibration_checks/README.txt                Config.toml settings to copy

Run (Windows terminal):
  cd C:\\gait
  py -m pip install numpy opencv-python
  py make_pose2sim_calibration.py

Videos are found automatically in CALIB_DIR and TRIAL_DIR (see CONFIG, sub-folders included) by their names:
  intrinsics  = "Calibration..." video of a camera WITHOUT "Distance"/"Moving" in its name
  extrinsics  = the camera's 5MWT trial video (TRIAL_PATTERN), empty frames before/after the subject
Camera number is read from the file or folder name: Cam_1, Camera_1, cam 1, Cam1 ...
"""
import argparse, glob, json, os, re, sys
import numpy as np
import cv2

# =============================== CONFIG ===============================
CALIB_DIR = r'D:\Studies\12_Nov_Workshop\Videos\calib'      # cam 1, cam 2, cam 3 sub-folders
TRIAL_DIR = r'D:\Studies\12_Nov_2026\Videos'                # Camera_1, Camera_2, Camera_3 sub-folders
OUT = r'D:\Studies\12_Nov_2026\Pose2Sim_calibration'
BOARD = (10, 7)                 # INTERNAL corners of the checkerboard (11 x 8 squares)
N_IMAGES = 40                   # intrinsic images per camera
STEP = 3                        # look at every 3rd video frame
TRIAL_PATTERN = r'5MWT.*trial[ _-]?0*2(?!\d)'   # video used for the extrinsic (empty-scene) image
# ======================================================================

VIDEO_EXT = ('.mp4', '.mov', '.avi', '.mkv', '.m4v')


def cam_number(path):
    for part in [os.path.basename(path), os.path.basename(os.path.dirname(path))]:
        m = re.search(r'cam(?:era)?[ _-]?0*(\d+)', part, re.I)
        if m:
            return int(m.group(1))
    return None


def find_videos(folders):
    allv = sorted({f for base in folders for f in glob.glob(os.path.join(base, '**', '*'), recursive=True)
                   if f.lower().endswith(VIDEO_EXT)})
    intr, trial, other = {}, {}, {}
    for f in allv:
        n = cam_number(f); name = os.path.basename(f).lower()
        if n is None:
            continue
        if 'calib' in name and 'distance' not in name and 'moving' not in name:
            intr.setdefault(n, []).append(f)
        elif re.search(TRIAL_PATTERN, os.path.basename(f), re.I):
            trial.setdefault(n, []).append(f)
        elif 'calib' in name:
            other.setdefault(n, []).append(f)
    return intr, trial, other


def read_frame(cap, i):
    cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, im = cap.read()
    return im if ok else None


def pick_intrinsic_frames(video, cam, out_dir, check_dir):
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        print('  cannot open', video); return None
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    obj = np.zeros((BOARD[0] * BOARD[1], 3), np.float32); obj[:, :2] = np.mgrid[0:BOARD[0], 0:BOARD[1]].T.reshape(-1, 2)
    flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    cand, shape = [], None
    print(f'  scanning {n} frames (every {STEP}) ...', flush=True)
    for i in range(0, n, STEP):
        im = read_frame(cap, i)
        if im is None:
            continue
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY); shape = g.shape
        ok, cr = cv2.findChessboardCornersSB(g, BOARD, flags)
        if not ok:
            continue
        cr = cr.reshape(-1, 2); x0, y0 = np.maximum(cr.min(0).astype(int), 0); x1, y1 = cr.max(0).astype(int)
        sharp = cv2.Laplacian(g[y0:y1, x0:x1], cv2.CV_64F).var()
        e = lambda a, b: np.linalg.norm(cr[a] - cr[b])
        c0, c1, c2, c3 = 0, BOARD[0] - 1, BOARD[0] * (BOARD[1] - 1), BOARD[0] * BOARD[1] - 1
        cand.append(dict(i=i, cr=cr, sharp=sharp,
                         f=[cr[:, 0].mean() / g.shape[1], cr[:, 1].mean() / g.shape[0], 2 * (x1 - x0) * (y1 - y0) / g.size,
                            3 * np.log(e(c0, c1) / e(c2, c3)), 3 * np.log(e(c0, c2) / e(c1, c3))]))
    if len(cand) < 10:
        print(f'  only {len(cand)} frames with the full board - check BOARD = {BOARD} (internal corners)'); return None
    sh = np.array([d['sharp'] for d in cand])
    keep = [d for d in cand if d['sharp'] >= np.percentile(sh, 30)]          # drop the blurriest 30 %
    F = np.array([d['f'] for d in keep]); sel = [int(np.argmax([d['sharp'] for d in keep]))]
    while len(sel) < min(N_IMAGES, len(keep)):                              # spread over position, size and tilt
        dmin = np.min(np.linalg.norm(F[:, None] - F[sel][None], axis=2), axis=1); dmin[sel] = -1
        sel.append(int(np.argmax(dmin)))
    chosen = sorted([keep[s] for s in sel], key=lambda d: d['i'])
    rms, K, D, _, _ = cv2.calibrateCamera([obj] * len(chosen), [d['cr'].reshape(-1, 1, 2).astype(np.float32) for d in chosen],
                                          shape[::-1], None, None, flags=cv2.CALIB_FIX_K3)
    os.makedirs(out_dir, exist_ok=True)
    for d in chosen:
        cv2.imwrite(os.path.join(out_dir, f'{cam}_{d["i"]:05d}.jpg'), read_frame(cap, d['i']), [cv2.IMWRITE_JPEG_QUALITY, 95])
    cov = np.full((shape[0], shape[1], 3), 255, np.uint8)
    idx = [0, BOARD[0] - 1, BOARD[0] * BOARD[1] - 1, BOARD[0] * (BOARD[1] - 1)]
    for d in chosen:
        cv2.polylines(cov, [d['cr'][idx].astype(np.int32)], True, (200, 80, 0), 2)
    cv2.imwrite(os.path.join(check_dir, f'{cam}_board_coverage.jpg'), cov)
    res = dict(video=os.path.basename(video), frames_with_board=len(cand), images_saved=len(chosen), rms_px=round(float(rms), 3),
               fx=round(K[0, 0], 1), fy=round(K[1, 1], 1), cx=round(K[0, 2], 1), cy=round(K[1, 2], 1),
               dist=[round(float(v), 4) for v in D.ravel()], image_size_wh=[shape[1], shape[0]])
    print(f'  {len(chosen)} images saved; check calibration RMS {rms:.2f} px, fx {K[0,0]:.0f} fy {K[1,1]:.0f} cx {K[0,2]:.0f} cy {K[1,2]:.0f}')
    if rms > 1.0:
        print('  note: RMS above 1 px - look at the images and delete blurred ones, then calibrate in Pose2Sim')
    return res


def empty_frame(video, cam, out_dir):
    cap = cv2.VideoCapture(video); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frs = [int(x) for x in np.linspace(5, n - 5, 25)]
    ims = [read_frame(cap, i) for i in frs]
    ok = [(i, im) for i, im in zip(frs, ims) if im is not None]
    med = np.median(np.stack([im for _, im in ok]), axis=0)
    diff = [np.abs(im.astype(np.int16) - med).mean() for _, im in ok]
    bi, best = ok[int(np.argmin(diff))]                    # frame closest to the median = nobody in view
    os.makedirs(out_dir, exist_ok=True)
    name = f'{cam}_{os.path.splitext(os.path.basename(video))[0]}_empty_frame{bi:05d}.jpg'
    cv2.imwrite(os.path.join(out_dir, name), best, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f'  extrinsic image: frame {bi} of {os.path.basename(video)} -> {name}')
    return best


def position_shift(a, b):
    """pixel shift between two views of the same camera (to see if the camera moved)"""
    if a is None or b is None:
        return None
    g = [cv2.cvtColor(cv2.resize(x, (a.shape[1], a.shape[0])), cv2.COLOR_BGR2GRAY) for x in (a, b)]
    orb = cv2.ORB_create(4000); k1, d1 = orb.detectAndCompute(g[0], None); k2, d2 = orb.detectAndCompute(g[1], None)
    if d1 is None or d2 is None:
        return None
    m = sorted(cv2.BFMatcher(cv2.NORM_HAMMING, True).match(d1, d2), key=lambda x: x.distance)[:400]
    if len(m) < 20:
        return None
    H, _ = cv2.estimateAffinePartial2D(np.float32([k1[x.queryIdx].pt for x in m]), np.float32([k2[x.trainIdx].pt for x in m]),
                                       method=cv2.RANSAC, ransacReprojThreshold=3)
    return None if H is None else float(np.hypot(H[0, 2], H[1, 2]))


README = """Pose2Sim calibration images
===========================
Copy the folder "calibration" into your Pose2Sim project folder (next to Config.toml).

Intrinsics: {ninfo}
Extrinsics: one empty-scene image per camera, taken from the trial video, so it matches
the camera position during the trial.

Board: {bx} x {by} INTERNAL corners ({sx} x {sy} squares). Measure one square in mm.

Config.toml - calibration section
[calibration]
calibration_type = 'calculate'
   [calibration.calculate]
      [calibration.calculate.intrinsics]
      overwrite_intrinsics = true
      show_detection_intrinsics = true
      intrinsics_extension = 'jpg'
      extract_every_N_sec = 1
      intrinsics_corners_nb = [{bx},{by}]
      intrinsics_square_size = 30      # mm  <- put YOUR measured square size
      [calibration.calculate.extrinsics]
      calculate_extrinsics = true
      extrinsics_method = 'scene'      # 'board' only if all cameras saw the SAME board position at the SAME time
      moving_cameras = false
         [calibration.calculate.extrinsics.scene]
         show_reprojection_error = true
         extrinsics_extension = 'jpg'
         # >= 6 points you measured (metres, Z up), visible in every ext image, not all on the floor;
         # click them in the same order in each image when Pose2Sim asks
         object_coords_3d = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]]

Why not the "Distance" videos for extrinsics: Pose2Sim's board method needs one board position
seen by ALL cameras at the SAME moment (best: board flat on the floor mid-walkway). Videos filmed
one camera at a time with a hand-held board cannot give that.
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--calib-dir', default=CALIB_DIR, help='folder with the calibration videos (sub-folders included)')
    ap.add_argument('--trial-dir', default=TRIAL_DIR, help='folder with the 5MWT trial videos (sub-folders included)')
    ap.add_argument('--out', default=OUT, help='output folder')
    a = ap.parse_args()
    for d in (a.calib_dir, a.trial_dir):
        print(('found   ' if os.path.isdir(d) else 'MISSING ') + d)
    intr, trial, other = find_videos([a.calib_dir, a.trial_dir])
    cams = sorted(set(intr) | set(trial))
    if not cams:
        sys.exit('No calibration or trial videos found - check CALIB_DIR and TRIAL_DIR at the top of the script')
    calib = os.path.join(a.out, 'calibration'); check = os.path.join(a.out, 'calibration_checks'); os.makedirs(check, exist_ok=True)
    report = {}
    for n in cams:
        cam = f'cam{n:02d}'; print(f'\n===== {cam} =====')
        if n in intr:
            v = sorted(intr[n])[0]; print('  intrinsic video:', v)
            report[cam] = pick_intrinsic_frames(v, cam, os.path.join(calib, 'intrinsics', f'int_{cam}_img'), check) or {}
        else:
            print('  no intrinsic calibration video found'); report[cam] = {}
        if n in trial:
            v = sorted(trial[n])[0]; print('  trial video:', v)
            ext = empty_frame(v, cam, os.path.join(calib, 'extrinsics', f'ext_{cam}_img'))
            for ov in other.get(n, []):
                c = cv2.VideoCapture(ov); s = position_shift(ext, read_frame(c, 5))
                if s is not None:
                    print(f'  camera position vs {os.path.basename(ov)}: shift {s:.0f} px' + ('  (camera moved)' if s > 15 else '  (same position)'))
                    report[cam]['shift_px_vs_' + os.path.basename(ov)] = round(s, 1)
        else:
            print('  no trial video matching', TRIAL_PATTERN)
    with open(os.path.join(check, 'intrinsics_check.json'), 'w') as f:
        json.dump(report, f, indent=1)
    ninfo = '; '.join(f'{c}: {r.get("images_saved", 0)} images, RMS {r.get("rms_px", "-")} px' for c, r in report.items())
    with open(os.path.join(check, 'README.txt'), 'w') as f:
        f.write(README.format(ninfo=ninfo, bx=BOARD[0], by=BOARD[1], sx=BOARD[0] + 1, sy=BOARD[1] + 1))
    print('\nDone:', a.out)
    print('  ' + calib); print('  ' + check)


if __name__ == '__main__':
    main()
