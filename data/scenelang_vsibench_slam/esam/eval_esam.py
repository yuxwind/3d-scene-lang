"""(Written by Claude.) 3D box evaluation of the ESAM + SAM 3 lists against SAM 3 + VGGT-SLAM lists on the same scenes, with
eval_lists_3d.py's matching (per label, oriented IoU, rigid camera fit for est. scale, similarity fit for true scale).

    python eval_esam.py <esam out dir> [<esam out dir> ...] [--min 0.7] [--base s3qbox,s3qbox_alt-door+rad-radiator_mall-cons]

Only the scenes present in every ESAM dir are scored, so the columns compare like with like.
'agn' = class-agnostic recall: share of GT objects with any box (any label) at IoU >= 0.25 (segmentation quality alone)."""
import glob, json, os, sys, numpy as np
argv = sys.argv[1:]; MIN = float(argv[argv.index('--min') + 1]) if '--min' in argv else 0.7
BASE = (argv[argv.index('--base') + 1] if '--base' in argv else 's3qbox,s3qbox_alt-door+rad-radiator_mall-cons').split(',')
DIRS = [a for i, a in enumerate(argv) if not a.startswith('--') and (i == 0 or argv[i - 1] not in ('--min', '--base'))]
sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'scenelang_vsibench_det_objq'))
import eval_lists_3d as E                                       # prints its header line only (no list arguments)


def load(pre, mode, d=None):
    out = {}
    for f in glob.glob(f'{d or E.S3}/{pre}_*.json'):
        s = os.path.basename(f)[len(pre) + 1:-5]
        if '+' in s or 'alt-' in s or s not in E.GT: continue
        D = json.load(open(f)); v = np.array(D['valid']); k, R, t = E.rigid(np.array(D['cams'])[v], np.array(D['gt_cams'])[v], mode == 'true'); yaw = np.arctan2(R[1, 0], R[0, 0])
        out[s] = [(E.can(o['label']), np.r_[k * R @ np.array(o['manh'][:3]) + t, k * np.array(o['manh'][3:6]), yaw], o['score']) for o in D['pred'] if o['score'] >= MIN]
    return out


def agn(P, scenes):
    hit = n = 0
    for s in scenes:
        G = E.GT[s]; n += len(G); Q = P.get(s, [])
        hit += sum(any(E.iou(p[1], g[1]) >= 0.25 for p in Q) for g in G)
    return 100 * hit / max(n, 1)


lists = {d.rstrip('/').split('/')[-1]: ('esam', d) for d in DIRS}
lists.update({b: (b, None) for b in BASE})
sc = set.intersection(*[{os.path.basename(f)[5:-5] for f in glob.glob(f'{d}/esam_*.json')} for d in DIRS])
print(f'{len(sc)} scenes ({", ".join(f"{k} {sum(E.DS[s] == k for s in sc)}" for k in ("scannet", "arkitscenes", "scannetpp"))}); score >= {MIN}')
print(f"{'list':45s} {'scale':5s} {'scope':12s} {'GT':>5s} {'boxes':>6s} {'AP25':>6s} {'AP50':>6s} {'rec25':>6s} {'rec50':>6s} {'prec25':>6s} {'cen0.5':>6s} {'agn25':>6s}")
for mode in ('true', 'est'):
    for name, (pre, d) in lists.items():
        P = load(pre, mode, d); P = {s: v for s, v in P.items() if s in sc}
        for scope, sel in (('all', lambda s: s in sc), ('ScanNet', lambda s: s in sc and E.DS[s] == 'scannet'), ('ARKit', lambda s: s in sc and E.DS[s] == 'arkitscenes'), ('ScanNet++', lambda s: s in sc and E.DS[s] == 'scannetpp')):
            ss = [s for s in sc if sel(s)]
            if not ss: continue
            R = E.evaluate(P, sel); a2, a5 = R[0.25], R[0.5]
            print(f"{name:45s} {mode:5s} {scope:12s} {a2['n_gt']:5d} {a2['n_pred']:6d} {a2['ap']:6.1f} {a5['ap']:6.1f} {a2['rec']:6.1f} {a5['rec']:6.1f} {a2['prec']:6.1f} {a2['cen']:6.1f} {agn(P, ss):6.1f}")
    print()
