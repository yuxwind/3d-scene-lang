"""Stage 2 of the whole-benchmark auto annotation: GT camera-pose jumps, per scene.  (Written by Claude.)

Consecutive keyframes j -> j+1: the camera motion measured from the images (SuperPoint + LightGlue, F-RANSAC, PnP on
keyframe j's SLAM point map; dup_match.pose_check) against the GT motion. Scale: median |image| / |GT| over pairs with
>= 30 PnP inliers. A pair is a jump when |image / scale - GT| >= JUMP m and the GT motion is >= 2.5x the image motion
and SLAM agrees with the image motion (|image - SLAM| / scale < 0.3 m): the GT camera teleports. Jumps split the keyframes into segments; the segment of keyframe 0 is taken as right, the
segments alternate, so keyframes in the other segments carry a suspect GT pose (as f3685d06a9 k53-k101 before
build_annot's POSEFIX). Keyframes inside a POSEFIX range are not suspect.
Out: <ANN>/<scene>/pose.json
  ANN=<EXPD>/box_annot_all LG_PATH=... CUDA_VISIBLE_DEVICES=g python pose_jumps.py <part> <nparts>
"""
import os, sys, glob, json, numpy as np
import dup_match as dm
from build_annot import POSEFIX
JUMP = 0.5


def jumps(rows, n):
    e = [r for r in rows if 'v_gt' in r and r['inl'] >= 30]
    if len(e) < 5: return dict(scale=None, pairs=len(e), jumps=[], suspect=[])
    s = float(np.median([r['img'] / r['gt'] for r in e if r['gt'] > 0.1] or [1.0]))
    J = []
    for r in e:
        d = float(np.linalg.norm(np.array(r['v_img']) / s - np.array(r['v_gt']))); a, b = r['img'] / s, r['gt']
        if d >= JUMP and b >= 2.5 * a and r['err_slam'] / s < 0.3: J.append(dict(j=r['j'], diff=round(d, 2), img=round(a, 2), gt=round(b, 2), inl=r['inl']))
    bad, on, cut = [], False, {x['j'] for x in J}
    for j in range(n):
        if bad is not None and on: bad.append(j)
        if j in cut: on = not on
    return dict(scale=round(s, 3), pairs=len(e), jumps=J, suspect=bad)


if __name__ == '__main__':
    part, npart = int(sys.argv[1]), int(sys.argv[2])
    scenes = sorted(os.path.basename(os.path.dirname(f)) for f in glob.glob(f"{dm.ANN}/*/data.json"))[part::npart]
    for sc in scenes:
        out = f'{dm.ANN}/{sc}/pose.json'
        if os.path.exists(out): continue
        try:
            S = dm.load(sc); dm._lg.get('f', {}).clear(); dm._kp.clear(); rows = dm.pose_check(S); n = len(S['COL'])
            r = jumps(rows, n); fix = {j for a, b, _ in POSEFIX.get(sc, []) for j in range(a, b + 1)}
            r['suspect'] = [j for j in r['suspect'] if j not in fix]; r['posefix'] = sorted(fix)
            json.dump(dict(scene=sc, **r, rows=rows), open(out, 'w'))
            print(sc, 'pairs', r['pairs'], 'jumps', [(x['j'], x['diff']) for x in r['jumps']], 'suspect', len(r['suspect']), flush=True)
        except Exception as ex:
            print(sc, 'ERROR', repr(ex)[:300], flush=True)
