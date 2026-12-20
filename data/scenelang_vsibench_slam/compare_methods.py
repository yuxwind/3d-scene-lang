"""(Written by Claude.) 3D boxes of several object-list methods on the same VSI-Bench scenes, with eval_lists_3d.py's matching
(per label after the VSI-Bench synonyms, oriented IoU, best score first) and its GT (union of the questions' GT objects).

    python compare_methods.py name=s3:<dir>:<prefix> name=rows:<rows file> ... [--min 0.7] [--scenes common|<file>]

  s3:<dir>:<prefix>   box lists <dir>/<prefix>_<scene>.json in a predicted frame (sam3box.py format: SAM 3 + VGGT-SLAM,
                      SegVGGT via segvggt_run.py + sam3box.py, ESAM + SAM 3 'esam'); moved into the GT frame by a rigid fit of
                      the camera centres ('est': the list's own scale) or a similarity fit ('true': the true scale).
  rows:<file>         a rows file already in the GT frame at the true scale (detector lists); scored under 'true' only.
  --min               score threshold of the s3 lists (rows lists: all boxes); 0 = every box (AP then ranks by the list's own score).
  --scenes common     (default) only the scenes every list has; or a file of scene names.
Columns: AP / recall at IoU 0.25 and 0.5, precision at IoU 0.25, recall with the centre within 0.5 m, class-agnostic recall
at IoU 0.25 (a box of any label; segmentation quality alone)."""
import glob, json, os, sys, numpy as np
argv = sys.argv[1:]; MIN = float(argv[argv.index('--min') + 1]) if '--min' in argv else 0.7
SCN = argv[argv.index('--scenes') + 1] if '--scenes' in argv else 'common'
SPECS = [a for i, a in enumerate(argv) if '=' in a and not a.startswith('--') and (i == 0 or argv[i - 1] not in ('--min', '--scenes'))]
sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scenelang_vsibench_det_objq'))
import eval_lists_3d as E                                       # prints its header line only


def load_s3(d, pre, mode):
    out = {}
    for f in glob.glob(f'{d}/{pre}_*.json'):
        s = os.path.basename(f)[len(pre) + 1:-5]
        if s not in E.GT: continue                              # other lists sharing the prefix (<pre>_mtrack_<scene>, alt- ...)
        D = json.load(open(f)); v = np.array(D['valid']); k, R, t = E.rigid(np.array(D['cams'])[v], np.array(D['gt_cams'])[v], mode == 'true'); yaw = np.arctan2(R[1, 0], R[0, 0])
        out[s] = [(E.can(o['label']), np.r_[k * R @ np.array(o['manh'][:3]) + t, k * np.array(o['manh'][3:6]), yaw], o['score']) for o in D['pred'] if o['score'] >= MIN]
    return out


def agn(P, scenes):
    hit = n = 0
    for s in scenes:
        G = E.GT[s]; n += len(G); Q = P.get(s, [])
        hit += sum(any(E.iou(p[1], g[1]) >= 0.25 for p in Q) for g in G)
    return 100 * hit / max(n, 1)


L = {}
for sp in SPECS:
    name, spec = sp.split('=', 1); kind, rest = spec.split(':', 1)
    if kind == 's3': d, pre = rest.rsplit(':', 1); L[name] = {m: load_s3(d, pre, m) for m in ('true', 'est')}
    else: L[name] = {'true': E.preds_rows(rest)}
sc = set.intersection(*[set(v['true']) for v in L.values()]) if SCN == 'common' else set(open(SCN).read().split())
print(f'{len(sc)} scenes ({", ".join(f"{k} {sum(E.DS[s] == k for s in sc)}" for k in ("scannet", "arkitscenes", "scannetpp"))}); s3 lists: score >= {MIN}')
print(f"{'list':34s} {'scale':5s} {'scope':10s} {'GT':>5s} {'boxes':>6s} {'AP25':>6s} {'AP50':>6s} {'rec25':>6s} {'rec50':>6s} {'prec25':>6s} {'cen0.5':>6s} {'agn25':>6s}")
for mode in ('true', 'est'):
    for name, v in L.items():
        if mode not in v: continue
        P = {s: x for s, x in v[mode].items() if s in sc}
        for scope, ds in (('all', None), ('ScanNet', 'scannet'), ('ARKit', 'arkitscenes'), ('ScanNet++', 'scannetpp')):
            ss = [s for s in sc if ds is None or E.DS[s] == ds]
            if not ss: continue
            R = E.evaluate(P, lambda s, ss=set(ss): s in ss); a2, a5 = R[0.25], R[0.5]
            print(f"{name:34s} {mode:5s} {scope:10s} {a2['n_gt']:5d} {a2['n_pred']:6d} {a2['ap']:6.1f} {a5['ap']:6.1f} {a2['rec']:6.1f} {a5['rec']:6.1f} {a2['prec']:6.1f} {a2['cen']:6.1f} {agn(P, ss):6.1f}")
    print()
