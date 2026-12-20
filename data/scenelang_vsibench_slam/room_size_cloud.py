"""(Written by Claude.) Room size (floor area, m^2) from the VGGT-SLAM point cloud of the SAM 3 box files (s3qpbox_*: 20k points, wall-aligned, z up,
estimated scale), vs VSI-Bench room_size_estimation answers. MRA as VSI-Bench (thresholds .50:.05:.95)."""
import json, os, numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull
EXPD = '/scr/xinyu/projects/VGGT-SLAM/exps/vsibench_objects/all'
Q = {}
for l in open('/scr/xinyu/code/3d-scene-lang/data/scenelang_vsibench_slam/rows_s3q_roomdoor_radiator_all5130_full.jsonl'):
    r = json.loads(l)
    if r['question_type'] == 'room_size_estimation': Q.setdefault(r['scene_name'], []).append((float(r['ground_truth']), r['dataset']))
def mra(p, g): return np.mean([abs(p - g) / g < 1 - t for t in np.arange(0.5, 0.96, 0.05)])
def grid_area(XY, c=0.1, k=1, close=2):
    ij = np.floor((XY - XY.min(0)) / c).astype(int); G = np.zeros(ij.max(0) + 1, int); np.add.at(G, tuple(ij.T), 1)
    B = G >= k
    if close: B = ndimage.binary_closing(B, iterations=close)
    B = ndimage.binary_fill_holes(B); lab, n = ndimage.label(B)
    if n > 1: B = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
    return B.sum() * c * c
M = {'rect p1-99': lambda X: np.prod(np.percentile(X[:, :2], 99, 0) - np.percentile(X[:, :2], 1, 0)),
     'rect p2-98': lambda X: np.prod(np.percentile(X[:, :2], 98, 0) - np.percentile(X[:, :2], 2, 0)),
     'grid all pts': lambda X: grid_area(X[:, :2]),
     'grid floor pts': lambda X: grid_area(X[X[:, 2] < np.percentile(X[:, 2], 2) + 0.25][:, :2], c=0.15, close=3),
     'convex hull (p1-99 clip)': lambda X: ConvexHull(np.clip(X[:, :2], np.percentile(X[:, :2], 1, 0), np.percentile(X[:, :2], 99, 0))).volume}
res = {m: {'est': [], 'true': []} for m in M}; per_ds = {}
for s, qs in sorted(Q.items()):
    f = f'{EXPD}/s3qpbox_alt-door+rad-radiator_{s}.json'
    if not os.path.exists(f): continue
    D = json.load(open(f)); X = np.array(D['cloud']); k = D['s_gt'] / D['s_cls']
    for m, fn in M.items():
        a = fn(X)
        for g, ds in qs:
            res[m]['est'].append(mra(a, g)); res[m]['true'].append(mra(a * k * k, g))
            per_ds.setdefault((m, ds), []).append(mra(a, g))
n = len(res['rect p1-99']['est'])
print(f'{n} room-size questions; MRA x100 (current code solver from boxes: 33-39; video model: 73)')
print(f"{'method':28s} {'est. scale':>10s} {'true scale':>10s}   " + '  '.join(f'{d:>11s}' for d in ('arkitscenes', 'scannet', 'scannetpp')))
for m in M:
    print(f"{m:28s} {100*np.mean(res[m]['est']):10.1f} {100*np.mean(res[m]['true']):10.1f}   " + '  '.join(f"{100*np.mean(per_ds.get((m, d), [np.nan])):11.1f}" for d in ('arkitscenes', 'scannet', 'scannetpp')))
# bias: median ratio predicted / GT area, and MRA after a global factor (one number, fit on the other folds)
print()
for m in ('rect p1-99', 'convex hull (p1-99 clip)', 'grid all pts'):
    for sc in ('est', 'true'):
        P, G = [], []
        for s, qs in sorted(Q.items()):
            f = f'{EXPD}/s3qpbox_alt-door+rad-radiator_{s}.json'
            if not os.path.exists(f): continue
            D = json.load(open(f)); X = np.array(D['cloud']); k = (D['s_gt'] / D['s_cls']) ** 2 if sc == 'true' else 1
            for g, ds in qs: P.append(M[m](X) * k); G.append(g)
        P, G = np.array(P), np.array(G); r = P / G; idx = np.arange(len(P)) % 5
        cal = np.concatenate([[mra(p / np.median(r[idx != f_]), g) for p, g in zip(P[idx == f_], G[idx == f_])] for f_ in range(5)])
        print(f'{m:28s} {sc:5s} median pred/GT {np.median(r):.2f}  (p10 {np.percentile(r, 10):.2f}, p90 {np.percentile(r, 90):.2f})  MRA after global factor {100 * cal.mean():.1f}')
