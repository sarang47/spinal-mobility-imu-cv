#!/usr/bin/env python3
"""
video_to_gait_report.py
--------------------------------------------------------------------------
Start from the original smartphone video:

  1. pose estimation on every frame with RTMLib (the engine Pose2Sim uses), HALPE-26
     keypoints (body + feet), with the phone's rotation flag applied first;
  2. one OpenPose/Pose2Sim-style JSON file per frame  ->  <out>/<cam>_json/<cam>_000549.json;
  3. optional preview images with the skeleton drawn, to check detection;
  4. the camera-vs-Qualisys analysis (gait_camera_vs_qualisys.py, same folder):
     overlay report PDF + agreement tables.

Install once (Windows terminal):
  py -m pip install numpy pandas scipy matplotlib opencv-python rtmlib onnxruntime
  (the RTMPose/YOLOX model files download automatically on the first run; internet needed once)

Examples (5MWT trial 2):
  py video_to_gait_report.py --video Cam_2_5MWT_Trial_2.mp4 --cam Cam2 --offset 13.934 --tsv dd082115-5MWT.tsv --scale 0.00342
  py video_to_gait_report.py --video Cam_3_5MWT_Trial_2.mp4 --cam Cam3 --offset 10.539 --tsv dd082115-5MWT.tsv

--offset  video time minus Qualisys time (s): Cam1 17.742, Cam2 13.934, Cam3 10.539 for this trial.
Frames processed: by default the part of the video that overlaps the Qualisys clip, +-1.5 s.
Use --start/--end (seconds of video) or --all to choose otherwise.
"""
import argparse, json, os, subprocess, sys, time
import numpy as np

HALPE26_EDGES = [(0, 17), (17, 18), (18, 5), (18, 6), (5, 7), (7, 9), (6, 8), (8, 10), (18, 19), (19, 11), (19, 12),
                 (11, 13), (13, 15), (15, 24), (15, 20), (20, 22), (12, 14), (14, 16), (16, 25), (16, 21), (21, 23)]


def open_video(path, rotate_arg):
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit('Cannot open video: ' + path)
    meta = 0.0
    try:   # read the rotation flag and switch off OpenCV's own rotation, so behaviour is the same on every version
        meta = cap.get(cv2.CAP_PROP_ORIENTATION_META)
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    except Exception:
        pass
    rot = rotate_arg if rotate_arg is not None else int(round(meta)) % 360
    code = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(rot)
    fps = cap.get(cv2.CAP_PROP_FPS); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return cap, code, rot, fps, n


def qualisys_time_range(tsv):
    import pandas as pd
    with open(tsv, encoding='utf-8', errors='replace') as f:
        for i, ln in enumerate(f):
            if ln.startswith('Frame\t') or ln.startswith('FRAME\t'):
                hdr = i; break
        else:
            sys.exit('Qualisys TSV: header row starting with "Frame" not found.')
    t = pd.read_csv(tsv, sep='\t', skiprows=hdr, usecols=['Time'])['Time']
    return float(t.min()), float(t.max())


def make_tracker(mode, device, backend, det_frequency):
    try:
        from rtmlib import PoseTracker, BodyWithFeet
    except ImportError:
        sys.exit('rtmlib is not installed. Run:  py -m pip install rtmlib onnxruntime opencv-python')
    try:
        return PoseTracker(BodyWithFeet, det_frequency=det_frequency, to_openpose=False, mode=mode, backend=backend, device=device)
    except TypeError:   # older/newer rtmlib signatures
        return PoseTracker(BodyWithFeet, det_frequency=det_frequency, mode=mode, backend=backend, device=device)


def pick_person(kpts, scores, prev_mid, min_score):
    """choose the walking subject: tallest confident skeleton, preferring continuity with the previous frame"""
    best, best_val = None, -np.inf
    for i in range(len(kpts)):
        k, s = np.asarray(kpts[i], float), np.asarray(scores[i], float)
        good = s > min_score
        if good.sum() < 8:
            continue
        h = np.ptp(k[good, 1]); val = h
        if prev_mid is not None and s[19] > min_score:
            val -= 0.5 * np.linalg.norm(k[19] - prev_mid)
        if val > best_val:
            best, best_val = i, val
    return best


def draw_preview(img, k, s, path, min_score):
    import cv2
    im = img.copy()
    for a, b in HALPE26_EDGES:
        if s[a] > min_score and s[b] > min_score:
            cv2.line(im, tuple(int(v) for v in k[a]), tuple(int(v) for v in k[b]), (0, 200, 0), 3)
    for j in range(len(k)):
        if s[j] > min_score:
            cv2.circle(im, tuple(int(v) for v in k[j]), 5, (0, 0, 255) if j in (24, 25) else (255, 120, 0), -1)
    cv2.imwrite(path, im)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--video', required=True); ap.add_argument('--cam', required=True)
    ap.add_argument('--offset', type=float, required=True, help='video time minus Qualisys time (s)')
    ap.add_argument('--tsv', help='Qualisys TSV; if given, the analysis and report are run after pose estimation')
    ap.add_argument('--start', type=float, help='first video second to process'); ap.add_argument('--end', type=float, help='last video second')
    ap.add_argument('--all', action='store_true', help='process the whole video')
    ap.add_argument('--margin', type=float, default=1.5, help='seconds added around the Qualisys window (default 1.5)')
    ap.add_argument('--rotate', type=int, choices=[0, 90, 180, 270], help='override the rotation flag (degrees clockwise)')
    ap.add_argument('--mode', default='balanced', choices=['lightweight', 'balanced', 'performance'], help='RTMLib model size')
    ap.add_argument('--device', default='cpu', help='cpu or cuda'); ap.add_argument('--backend', default='onnxruntime')
    ap.add_argument('--det-frequency', type=int, default=1, help='run the person detector every N frames (1 = every frame)')
    ap.add_argument('--min-score', type=float, default=0.3, help='keypoint score for person choice and previews')
    ap.add_argument('--previews', type=int, default=6, help='number of skeleton preview images to save (0 = none)')
    ap.add_argument('--out', default=None, help='output folder (default <cam>_from_video)')
    ap.add_argument('--skip-pose', action='store_true', help='reuse JSON already in <out>/<cam>_json')
    ap.add_argument('--scale', type=float, help='metres per pixel for the analysis (default: automatic)')
    ap.add_argument('--refine-sync', action='store_true', help='let the analysis fine-tune the offset (+-100 ms)')
    ap.add_argument('--static', default=None, help='static-trial TSV with KneeIn markers (true knee centre)')
    a = ap.parse_args()
    out = a.out or f'{a.cam}_from_video'; jdir = os.path.join(out, f'{a.cam}_json'); pdir = os.path.join(out, 'previews')
    os.makedirs(jdir, exist_ok=True)

    import cv2
    cap, rot_code, rot, fps, nfr = open_video(a.video, a.rotate)
    dur = nfr / fps if fps else 0
    if a.all:
        t0, t1 = 0.0, dur
    elif a.start is not None or a.end is not None:
        t0, t1 = a.start or 0.0, a.end if a.end is not None else dur
    elif a.tsv:
        q0, q1 = qualisys_time_range(a.tsv); t0, t1 = max(0.0, q0 + a.offset - a.margin), min(dur, q1 + a.offset + a.margin)
    else:
        t0, t1 = 0.0, dur
    f0, f1 = int(np.floor(t0 * fps)), min(nfr - 1, int(np.ceil(t1 * fps)))
    print(f'{a.cam}: {os.path.basename(a.video)}  {nfr} frames at {fps:.3f} fps, rotation flag {rot} deg; '
          f'processing frames {f0}-{f1} (video {f0 / fps:.2f}-{f1 / fps:.2f} s)')

    if not a.skip_pose:
        tracker = make_tracker(a.mode, a.device, a.backend, a.det_frequency)
        os.makedirs(pdir, exist_ok=True)
        prev_frames = set(np.linspace(f0, f1, a.previews + 2)[1:-1].astype(int)) if a.previews else set()
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0); prev_mid = None; found = 0; tic = time.time(); shape = None
        for fr in range(f0, f1 + 1):
            ok, img = cap.read()
            if not ok:
                break
            if rot_code is not None:
                img = cv2.rotate(img, rot_code)
            shape = img.shape
            kpts, scores = tracker(img)
            kpts = np.asarray(kpts) if kpts is not None else np.zeros((0, 26, 2))
            scores = np.asarray(scores) if scores is not None else np.zeros((0, 26))
            if kpts.ndim == 2:
                kpts, scores = kpts[None], scores[None]
            i = pick_person(kpts, scores, prev_mid, a.min_score) if len(kpts) else None
            people = []
            if i is not None:
                k, s = kpts[i], scores[i]
                people.append({'person_id': [-1], 'pose_keypoints_2d': np.c_[k, s].ravel().round(3).tolist(),
                               'face_keypoints_2d': [], 'hand_left_keypoints_2d': [], 'hand_right_keypoints_2d': [],
                               'pose_keypoints_3d': [], 'face_keypoints_3d': [], 'hand_left_keypoints_3d': [], 'hand_right_keypoints_3d': []})
                found += 1
                if s[19] > a.min_score:
                    prev_mid = k[19]
                if fr in prev_frames:
                    draw_preview(img, k, s, os.path.join(pdir, f'{a.cam}_{fr:06d}.jpg'), a.min_score)
            elif fr in prev_frames:
                cv2.imwrite(os.path.join(pdir, f'{a.cam}_{fr:06d}_NO_PERSON.jpg'), img)
            with open(os.path.join(jdir, f'{a.cam}_{fr:06d}.json'), 'w') as fh:
                json.dump({'version': 1.3, 'people': people}, fh)
            if (fr - f0) % 30 == 0:
                print(f'  frame {fr}/{f1}  persons {len(kpts)}  ({(fr - f0 + 1) / max(time.time() - tic, 1e-6):.1f} fps)', flush=True)
        total = f1 - f0 + 1
        print(f'{a.cam}: person found in {found}/{total} frames; JSON in {jdir}; frame size {shape[1]}x{shape[0]} (w x h)')
        if found < 0.5 * total:
            print('  Warning: the subject was missed in many frames. Check the preview images; try --mode performance, '
                  '--det-frequency 1, or --rotate if the previews look sideways.')
        width = shape[1] if shape else 720
    else:
        ok, img = cap.read(); img = cv2.rotate(img, rot_code) if (ok and rot_code is not None) else img
        width = img.shape[1] if ok else 720

    if a.tsv:
        here = os.path.dirname(os.path.abspath(__file__))
        cmd = [sys.executable, os.path.join(here, 'gait_camera_vs_qualisys.py'), '--tsv', a.tsv, '--json', jdir,
               '--cam', a.cam, '--offset', str(a.offset), '--fps', str(fps), '--width', str(width),
               '--out', os.path.join(out, 'report')]
        if a.scale:
            cmd += ['--scale', str(a.scale)]
        if a.refine_sync:
            cmd += ['--refine-sync']
        if a.static:
            cmd += ['--static', a.static]
        print('Running analysis:', ' '.join(cmd))
        sys.exit(subprocess.call(cmd))


if __name__ == '__main__':
    main()
