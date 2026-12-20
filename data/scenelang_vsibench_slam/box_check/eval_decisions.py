"""Score the box-check agent's decisions against GT (GT used only here).  (Written by Claude.)

Per box (score >= MINSCORE, estimated scale, as eval_lists_3d):
  TP     matched: same label, IoU >= .25, greedy by score per label
  DUP    same label IoU >= .25 but the GT object is already taken (redundant)
  LOOSE  same label, 0.05 < IoU < .25
  WRONG  overlaps (IoU > .05) only GT of other labels
  NOGT   overlaps no GT
Decision checks: drop / duplicate should hit non-TP boxes; relabel should give the label of the GT it overlaps.
List quality before / after applying the decisions, and the score >= 0.7 list on the same boxes, for comparison.

  /scr/xinyu/envs/vggt_slam/bin/python eval_decisions.py [scene ...]   (default: every scene folder with decisions.json)
"""
import sys, os, json, glob, runpy, collections, numpy as np
argv = sys.argv; sys.argv = ['x']; g = runpy.run_path('/scr/xinyu/code/3d-scene-lang/data/scenelang_vsibench_det_objq/eval_lists_3d.py'); sys.argv = argv
GT, iou, can, rigid = g['GT'], g['iou'], g['can'], g['rigid']
BC = os.environ.get('OUT', '/scr/xinyu/projects/VGGT-SLAM/exps/vsibench_objects/box_check')
EXPD = '/scr/xinyu/projects/VGGT-SLAM/exps/vsibench_objects'


def to_gt(scene, ids):
    D = json.load(open(f'{EXPD}/all/s3qbox_alt-door+rad-radiator_{scene}.json')); v = np.array(D['valid'])
    k, R, t = rigid(np.array(D['cams'])[v], np.array(D['gt_cams'])[v], False); yaw = np.arctan2(R[1, 0], R[0, 0])
    return {i: np.r_[k * R @ np.array(D['pred'][i]['manh'][:3]) + t, k * np.array(D['pred'][i]['manh'][3:6]), yaw] for i in ids}


def match(Q, G):
    """Q: {id: (label, box, score)} -> {id: category}, matched GT index per TP, and the count of TPs."""
    cat, used_by = {}, {}
    for c in {q[0] for q in Q.values()}:
        gs = [j for j, x in enumerate(G) if x[0] == c]; used = set()
        for i in sorted([i for i, q in Q.items() if q[0] == c], key=lambda i: -Q[i][2]):
            v = [(iou(Q[i][1], G[j][1]), j) for j in gs]; free = [x for x in v if x[1] not in used]
            if free and max(free)[0] >= 0.25: used.add(max(free)[1]); cat[i] = 'TP'; used_by[i] = max(free)[1]
            elif v and max(v)[0] >= 0.25: cat[i] = 'DUP'
            elif v and max(v)[0] > 0.05: cat[i] = 'LOOSE'
    for i, (l, b, _) in Q.items():
        if i in cat: continue
        ov = [(iou(b, gb), j) for j, (gl, gb) in enumerate(G)]; ov = [x for x in ov if x[0] > 0.05]
        cat[i] = 'WRONG' if ov else 'NOGT'
    return cat, used_by


def other_gt_label(b, G):
    ov = [(iou(b, gb), gl) for gl, gb in G]; ov = [x for x in ov if x[0] > 0.05]; return max(ov)[1] if ov else None


scenes = argv[1:] or sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(f'{BC}/*/decisions.json'))
tot = collections.Counter(); conf = collections.Counter(); lists = collections.defaultdict(collections.Counter); notes = []
for s in scenes:
    B = json.load(open(f'{BC}/{s}/boxes.json')); Dc = json.load(open(f'{BC}/{s}/decisions.json'))
    ids = [b['id'] for b in B['boxes']]; lab = {b['id']: b['label'] for b in B['boxes']}; sc = {b['id']: b['score'] for b in B['boxes']}
    dec = {d['id']: d for d in Dc['boxes']}; assert set(dec) == set(ids), (s, 'decision ids differ from boxes')
    G = [(can(l), b) for l, b in GT[s]]; X = to_gt(s, ids); vocab = {can(v) for v in B['label_vocabulary']}
    Q = {i: (can(lab[i]), X[i], sc[i]) for i in ids}; cat, _ = match(Q, G)
    for i in ids:
        d = dec[i]; v = d['verdict']; c = cat[i]; tot[(v, c)] += 1
        if v == 'relabel':
            gl = other_gt_label(X[i], G); ok = gl is not None and can(d['label']) == gl; tot[('relabel_ok', ok)] += 1
            notes.append(f"{s} #{i} {lab[i]} -> {d['label']} ({c}; GT here: {gl}) {'OK' if ok else 'WRONG'}: {d['reason']}")
        if v in ('drop', 'duplicate') and c == 'TP': notes.append(f"{s} #{i} {lab[i]} {v} but TP: {d['reason']}")
        if v == 'keep' and c in ('NOGT', 'WRONG') and d.get('conf') == 'high': conf[('kept_high_conf', c)] += 1
    # list quality
    nG = sum(1 for l, _ in G if l in vocab)
    after = {i: (can(dec[i]['label']), X[i], sc[i]) for i in ids if dec[i]['verdict'] in ('keep', 'relabel')}
    thr = {i: Q[i] for i in ids if sc[i] >= 0.7}
    for name, L in (('all >= 0.3 (input)', Q), ('score >= 0.7', thr), ('agent', after)):
        c2, _ = match(L, G); n = len(L); tp = sum(1 for x in c2.values() if x == 'TP')
        lists[name].update(boxes=n, tp=tp, gt=nG, dup=sum(1 for x in c2.values() if x == 'DUP'), nogt=sum(1 for x in c2.values() if x == 'NOGT'), wrong=sum(1 for x in c2.values() if x == 'WRONG'))
print(f'scenes {len(scenes)}: {", ".join(scenes)}\n')
cats = ['TP', 'DUP', 'LOOSE', 'WRONG', 'NOGT']; verd = ['keep', 'relabel', 'drop', 'duplicate']
print('verdict \\ GT category  ' + ''.join(f'{c:>7s}' for c in cats) + '   total')
for v in verd: print(f'{v:22s} ' + ''.join(f'{tot[(v, c)]:7d}' for c in cats) + f'{sum(tot[(v, c)] for c in cats):8d}')
print(f"{'all':22s} " + ''.join(f'{sum(tot[(v, c)] for v in verd):7d}' for c in cats))
rem = sum(tot[(v, c)] for v in ('drop', 'duplicate') for c in cats); bad = sum(tot[(v, 'TP')] for v in ('drop', 'duplicate'))
print(f"\nremoved {rem}: {rem - bad} non-TP ({(rem - bad) / max(rem, 1):.0%}), {bad} TP lost | relabel correct {tot[('relabel_ok', True)]}/{tot[('relabel_ok', True)] + tot[('relabel_ok', False)]}")
print(f"non-TP boxes removed: {sum(tot[(v, c)] for v in ('drop', 'duplicate') for c in cats[1:])} of {sum(tot[(v, c)] for v in verd for c in cats[1:])}")
print('\nlist                  boxes    TP  prec  recall    F1   dup  wrong  nogt')
for name, c in lists.items():
    p, r = c['tp'] / max(c['boxes'], 1), c['tp'] / max(c['gt'], 1); f = 2 * p * r / max(p + r, 1e-9)
    print(f"{name:20s} {c['boxes']:6d} {c['tp']:5d} {p:5.1%} {r:6.1%} {f:6.1%} {c['dup']:5d} {c['wrong']:6d} {c['nogt']:5d}")
print('\n' + '\n'.join(notes))
