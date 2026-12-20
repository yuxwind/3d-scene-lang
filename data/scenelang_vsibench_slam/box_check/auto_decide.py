"""Stage 3 of the whole-benchmark auto annotation: keep / drop / merge per estimated box, from the GT binding
(build_annot.py) and the GT pose check (pose_jumps.py); only what changes the final box set and that the evidence cannot
settle is 'uncertain' (for the human).  (Written by Claude.)

1. GT box per estimated box
   * bound (rule clear / fixed): that GT box.
   * conflict / unchecked, resolved here with GT:
       - same-label candidates (labels with synonyms merged): the only one, or one with >= 1.5x the evidence of the
         next (and >= W_MIN), or one with a clearly larger 3D IoU (>= 0.1 and >= 1.5x the next);
       - still split, but every same-label candidate already has a bound box: the box is redundant whichever it is
         -> merged into the strongest candidate's kept box;
       - no same-label candidate: drop (its masks lie on GT boxes of other labels only);
       - else uncertain.
   * label_differs -> drop (masks on GT boxes of another label only).
   * no_gt -> drop: 'category not in GT' when the scene has no GT box of its label, else 'mask on no GT box'.
2. Per GT box: the box with the most evidence on it -> keep; the others -> merge into it.
3. Uncertain (only where the outcome changes the final box set):
   * keep with weak evidence (sum of keyframe scores < W_MIN) on its GT box;
   * keep whose clear keyframes all carry a suspect GT pose (pose_jumps; keyframes inside build_annot's POSEFIX are fixed);
   * drop 'mask on no GT box' of a strong detection (score >= S_STRONG, >= 3 mask keyframes) while a GT box of its label
     has no estimated box (a misprojected match?), or with suspect-pose keyframes;
   * split conflicts not settled above; unchecked boxes (no keyframe to judge) whose label is in the GT.
   Not uncertain: a merge whose two boxes both have masks in one keyframe (noted only: the box is removed either way).
Scene check (off by default, RES_MAX): GT-to-SLAM camera fit residual > RES_MAX m -> every decision uncertain. The binding
projects with the GT cameras directly, and this residual did not track binding quality (41159504: 1.18 m, 86% bound).
Out: <ANN>/<scene>/decisions.json, <ANN>/summary.json
  ANN=<EXPD>/box_annot_all python auto_decide.py
"""
import os, glob, json, collections
EXPD = '/scr/xinyu/projects/VGGT-SLAM/exps/vsibench_objects'; ANN = os.environ.get('ANN', f'{EXPD}/box_annot_all')
W_MIN, S_STRONG, RES_MAX = 0.25, 0.6, float(os.environ.get('RES_MAX', 'inf'))


def suspect(d, pose):
    """Keyframes with a suspect GT pose. The jumps split the keyframes into segments of two alternating classes; the
    wrong class is the one where fewer mask keyframes vote clearly for a GT box (ties: the smaller class)."""
    if not pose or not pose['jumps']: return set()
    cut = sorted(x['j'] for x in pose['jumps']); n = d['keyframes']; cls = [sum(j > c for c in cut) % 2 for j in range(n)]
    V = [(v['j'], v['kind'] == 'clear') for p in d['pred'] for v in p['bind'].get('votes', [])]
    rate = [sum(c for j, c in V if cls[j] == k) / max(1, sum(1 for j, c in V if cls[j] == k)) for k in (0, 1)]
    size = [cls.count(0), cls.count(1)]
    bad = 0 if (rate[0], -size[0]) < (rate[1], -size[1]) else 1
    return {j for j in range(n) if cls[j] == bad} - set(pose.get('posefix', []))


def decide(scene):
    d = json.load(open(f'{ANN}/{scene}/data.json'))
    pj = f'{ANN}/{scene}/pose.json'; pose = json.load(open(pj)) if os.path.exists(pj) else None
    sus = suspect(d, pose)
    W = {(e['p'], e['g']): e['w'] for e in d['graph']['edges']}
    GL = {g['id']: g['label'] for g in d['gt']}; gl = collections.Counter(GL.values())
    res = d['align']['cam_residual_median']; bad_scene = res > RES_MAX
    P = {p['id']: p for p in d['pred']}; R = {}
    clean = {p['id']: p['bind']['g'] for p in d['pred'] if p['bind'].get('g') is not None}
    covered = set(clean.values())
    # 1. GT box per estimated box
    for p in d['pred']:
        b = p['bind']; g = b.get('g'); rule = b['rule']; i3 = {int(k): v for k, v in (p.get('ious') or {}).items()}
        r = R[p['id']] = dict(id=p['id'], label=p['label'], score=p['score'], mask_keyframes=p['mask_keyframes'], rule=rule, why=b.get('why', ''), notes=[])
        if g is not None: r.update(gt=g, how=rule); continue
        if rule in ('conflict', 'unchecked'):
            cands = b.get('cands') or sorted({gg for (pp, gg) in W if pp == p['id']} | set(i3))
            same = sorted([gg for gg in cands if GL[gg] == p['label']], key=lambda gg: (-W.get((p['id'], gg), 0), -i3.get(gg, 0)))
            if not same:
                if rule == 'unchecked' and gl.get(p['label']): r.update(gt=None, pending='uncertain', how='unchecked: no keyframe to judge')
                elif rule == 'unchecked': r.update(gt=None, decision='drop', drop_reason='category not in GT', how='unchecked')
                else: r.update(gt=None, decision='drop', drop_reason='masks on GT boxes of other labels only', how='conflict, other labels only',
                               on_labels=sorted({GL[gg] for gg in cands}))
                continue
            w = [W.get((p['id'], gg), 0) for gg in same]; io = sorted([i3.get(gg, 0) for gg in same], reverse=True) + [0]
            top3 = max(same, key=lambda gg: i3.get(gg, 0))
            if len(same) == 1 and w[0] >= W_MIN: r.update(gt=same[0], how='resolved: the only same-label candidate')
            elif len(same) > 1 and w[0] >= W_MIN and w[0] >= 1.5 * w[1]: r.update(gt=same[0], how=f'resolved: {w[0]:.2f} vs {w[1]:.2f} evidence')
            elif io[0] >= 0.1 and io[0] >= 1.5 * io[1]: r.update(gt=top3, how=f'resolved: 3D IoU {io[0]:.2f} vs {io[1]:.2f}')
            elif all(gg in covered for gg in same): r.update(gt=same[0], how='resolved: redundant, every same-label candidate (' + ', '.join(f'g{gg}' for gg in same) + ') already has a box')
            else: r.update(gt=None, pending='uncertain', how=f'{rule}: ' + b.get('why', ''), cands=same)
        elif rule == 'label_differs':
            on = collections.Counter(v['g'] for v in b.get('votes', []) if v['g'] is not None)
            r.update(gt=None, decision='drop', drop_reason='masks on GT boxes of other labels only', how=rule, on_labels=sorted({GL[gg] for gg in on}))
        else:
            r.update(gt=None, decision='drop', drop_reason='category not in GT' if not gl.get(p['label']) else 'mask on no GT box', how=rule)
    # 2. per GT box: strongest box kept, the others merged into it
    groups = collections.defaultdict(list)
    for i, r in R.items():
        if r.get('gt') is not None: groups[r['gt']].append(i)
    for g, mem in groups.items():
        mem.sort(key=lambda i: (R[i]['how'].startswith('resolved: redundant'), -W.get((i, g), 0), -P[i]['score']))
        for i in mem:
            R[i].update(gt_label=GL[g], w=round(W.get((i, g), 0), 3))
            if i == mem[0]: R[i]['decision'] = 'keep'
            else: R[i].update(decision='merge', into=mem[0])
    # 3. uncertain
    unboxed = {g for g in GL if g not in groups}
    for i, r in R.items():
        why = []; p = P[i]; votes = p['bind'].get('votes', [])
        if r.get('pending') == 'uncertain': why.append(r['how'])
        elif r['decision'] == 'keep':
            g = r['gt']; clear = [v['j'] for v in votes if v['kind'] == 'clear' and v['g'] == g]
            if r['w'] < W_MIN: why.append(f"weak evidence on g{g} {GL[g]} (w {r['w']:.2f} < {W_MIN}) and no other box for it")
            if sus and clear and all(j in sus for j in clear): why.append(f'its keyframes on g{g} (' + ', '.join('k%d' % j for j in clear) + ') have a suspect GT pose')
        elif r['decision'] == 'merge':
            both = sorted({v['j'] for v in votes} & {v['j'] for v in P[r['into']]['bind'].get('votes', [])})
            if both: r['notes'].append(f"it and #{r['into']} both have a mask in " + ', '.join('k%d' % j for j in both[:4]))
        elif r['decision'] == 'drop' and r.get('drop_reason') == 'mask on no GT box':
            miss = sorted(g for g in unboxed if GL[g] == p['label'])
            if p['score'] >= S_STRONG and p['mask_keyframes'] >= 3 and miss:
                why.append(f"strong detection (score {p['score']:.2f}, {p['mask_keyframes']} keyframes) on no GT box, while " + ', '.join(f'g{g}' for g in miss) + f" {p['label']} has no box")
            if sus and any(v['j'] in sus for v in votes): why.append('keyframes with a suspect GT pose')
        elif r['decision'] == 'drop' and sus and any(v['j'] in sus for v in votes): why.append('keyframes with a suspect GT pose')
        if bad_scene: why.append(f'GT-to-SLAM camera fit residual {res:.2f} m > {RES_MAX}')
        if why: r.update(uncertain=True, uncertain_why=why, suggest=r.get('decision'))
    out = [R[i] for i in sorted(R)]
    missed = [dict(id=g, label=GL[g]) for g in sorted(unboxed)]
    rec = dict(scene=scene, dataset=d['dataset'], gt=len(d['gt']), boxes=len(out), cam_residual=res, pose_jumps=pose['jumps'] if pose else None,
               suspect_keyframes=sorted(sus), gt_without_box=missed, decisions=out)
    json.dump(rec, open(f'{ANN}/{scene}/decisions.json', 'w'), indent=1)
    return rec


if __name__ == '__main__':
    scenes = sorted(os.path.basename(os.path.dirname(f)) for f in glob.glob(f'{ANN}/*/data.json'))
    R = [decide(s) for s in scenes]; C = collections.Counter(); U = collections.Counter(); H = collections.Counter(); D = collections.Counter()
    for r in R:
        for x in r['decisions']:
            C['uncertain' if x.get('uncertain') else x['decision']] += 1; D[r['dataset'], 'uncertain' if x.get('uncertain') else x['decision']] += 1
            for w in x.get('uncertain_why', []): U[w.split(':')[0].split(' (')[0].split(' on ')[0].split(' of ')[0][:40]] += 1
            if not x.get('uncertain'): H[x['decision'] + ': ' + (x.get('drop_reason') or x['how'].split(':')[0] + (': ' + x['how'].split(':')[1].split(',')[0].split('(')[0].strip() if x['how'].startswith('resolved') else ''))] += 1
    S = dict(scenes=len(R), boxes=sum(C.values()), counts=dict(C), by_dataset={f'{a}/{b}': n for (a, b), n in sorted(D.items())},
             uncertain_reasons=dict(U.most_common()), auto_reasons=dict(H.most_common()), scenes_with_pose_jumps=[r['scene'] for r in R if r['pose_jumps']],
             scenes_bad_fit=[r['scene'] for r in R if r['cam_residual'] > RES_MAX], gt=sum(r['gt'] for r in R),
             gt_without_box=sum(len(r['gt_without_box']) for r in R))
    S['pose_jump_scenes'] = {r['scene']: dict(jumps=[x['j'] for x in r['pose_jumps']], suspect=len(r['suspect_keyframes'])) for r in R if r['pose_jumps']}
    json.dump(S, open(f'{ANN}/summary.json', 'w'), indent=1); print(json.dumps(S, indent=1))
