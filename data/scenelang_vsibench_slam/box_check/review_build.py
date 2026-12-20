"""Review set of the whole-benchmark auto annotation: the boxes auto_decide.py left uncertain, plus the boxes whose
category has no GT box in the scene (GT cannot judge them).  (Written by Claude.)

Per box every keyframe where it has a SAM 3 mask (PER_ROW panels per row, height H_PX), captioned with that keyframe's
vote ('on g24', 'g24/g23?', 'on no GT box'), then one view of each GT box in question ('g23 view (no mask)'). Drawn: the box's SAM 3 mask
(red outline + tint) and projected edges (red), the kept box it would merge into (cyan), the GT boxes in question
(green wireframe, 'g<id> <label>'). Strips are stacked into sprites per scene, <= SPRITE_H px tall each (img/<scene>_<k>.jpg).
Out: <SITE>/data.json, <SITE>/img/<scene>_<k>.jpg  (CLEAN=1: the same sprites without masks / boxes, for the hover view);
     <SITE>/ov/<scene>_<k>.json: those masks / boxes as vectors per box and panel (strip pixels), drawn by the page as SVG
  ANN=<EXPD>/box_annot_all python review_build.py <site dir>
"""
import os, sys, glob, json, numpy as np, cv2
EXPD = '/scr/xinyu/projects/VGGT-SLAM/exps/vsibench_objects'; ANN = os.environ.get('ANN', f'{EXPD}/box_annot_all'); H_PX = 300; PER_ROW = 3; SPRITE_H = 9000
CLEAN = os.environ.get('CLEAN') == '1'


def spans(x, d):
    """Does the box look like one box over several same-label GT boxes (under-segmented)? Per keyframe, the same-label
    GT boxes that hold a large share of its mask (score >= 0.25 and >= 0.6x the best); the GT pair found together most
    often, if in >= 2 keyframes and >= 40% of the box's keyframes. Returns (gt ids, keyframes with the pair, keyframes) or None."""
    import collections, itertools
    GL = {g['id']: g['label'] for g in d['gt']}; P = {p['id']: p for p in d['pred']}
    V = P[x['id']]['bind'].get('votes', []); c = collections.Counter()
    for v in V:
        sc = {int(g): e['score'] for g, e in v['ev'].items() if GL[int(g)] == x['label']}
        if not sc: continue
        top = max(sc.values()); S = sorted(g for g, s in sc.items() if s >= 0.25 and s >= 0.6 * top)
        c.update(itertools.combinations(S, 2))
    if not c: return None
    pair, n = c.most_common(1)[0]
    return (list(pair), n, len(V)) if n >= 2 and n >= 0.4 * len(V) else None


def draw(scene, d, j, box, into, gts, cap=None):
    f = d['frames'].get(str(j))
    if f is None: return None
    img = cv2.imread(f'{ANN}/{scene}/{f["img"]}'); ov = img.copy()
    if CLEAN: return label(img, j, cap)                       # CLEAN=1: the same panel without masks / boxes (page shows it on hover)
    for q in f['pred']:
        if q['id'] in (box, into):
            col = (40, 40, 230) if q['id'] == box else (230, 200, 40)
            for c in q['mask']:
                c = np.round(np.array(c)).astype(np.int32).reshape(-1, 1, 2); cv2.fillPoly(ov, [c], col)
    img = cv2.addWeighted(ov, 0.3, img, 0.7, 0)
    for q in f['gt']:
        if q['id'] in gts:
            for x0, y0, x1, y1 in q['edges']: cv2.line(img, (int(x0), int(y0)), (int(x1), int(y1)), (60, 200, 60), 2, cv2.LINE_AA)
            e = np.array(q['edges']).reshape(-1, 2); e = e[(e[:, 0] > 0) & (e[:, 0] < f['w']) & (e[:, 1] > 0) & (e[:, 1] < f['h'])]
            if len(e):
                x, y = e[np.argmin(e[:, 1])]; t = f"g{q['id']} {d['gt'][q['id']]['label']}"
                cv2.putText(img, t, (int(x) + 3, max(16, int(y) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(img, t, (int(x) + 3, max(16, int(y) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 230, 90), 2, cv2.LINE_AA)
    for q in f['pred']:
        if q['id'] in (box, into):
            col = (40, 40, 255) if q['id'] == box else (255, 220, 40)
            for c in q['mask']: cv2.polylines(img, [np.round(np.array(c)).astype(np.int32).reshape(-1, 1, 2)], True, col, 2, cv2.LINE_AA)
            for x0, y0, x1, y1 in q['edges']: cv2.line(img, (int(x0), int(y0)), (int(x1), int(y1)), col, 1, cv2.LINE_AA)
    return label(img, j, cap)


def overlay(d, j, box, into, gts):
    """What draw() paints on keyframe j, as vectors in panel pixels (H_PX tall): masks (contours), projected box edges, GT labels.
    The page draws them as SVG over the clean sprite (hover view, keys m / b)."""
    f = d['frames'][str(j)]; s = H_PX / f['h']; r = lambda v: round(float(v) * s, 1)
    M, E, T = [], [], []
    for q in f['pred']:
        if q['id'] in (box, into):
            c = 'box' if q['id'] == box else 'into'
            for poly in q['mask']:
                a = np.round(np.array(poly, np.float32).reshape(-1, 1, 2)); a = cv2.approxPolyDP(a, 1.0, True).reshape(-1, 2)
                if len(a) >= 3: M.append([c, [v for p in a for v in (r(p[0]), r(p[1]))]])
            E += [[c, [r(v) for v in e]] for e in q['edges']]
    for q in f['gt']:
        if q['id'] in gts:
            E += [['gt', [r(v) for v in e]] for e in q['edges']]
            e = np.array(q['edges']).reshape(-1, 2); e = e[(e[:, 0] > 0) & (e[:, 0] < f['w']) & (e[:, 1] > 0) & (e[:, 1] < f['h'])]
            if len(e):
                x, y = e[np.argmin(e[:, 1])]; T.append([f"g{q['id']} {d['gt'][q['id']]['label']}", r(x + 3), round(max(16, float(y * s) - 4), 1)])
    return dict(m=M, e=E, t=T)


def label(img, j, cap):
    cv2.putText(img, f'k{j}', (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA); cv2.putText(img, f'k{j}', (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    if cap:
        y0 = img.shape[0] - 8
        cv2.putText(img, cap, (6, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA); cv2.putText(img, cap, (6, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    s = H_PX / img.shape[0]; return cv2.resize(img, (int(round(img.shape[1] * s)), H_PX), interpolation=cv2.INTER_AREA)


if __name__ == '__main__':
    site = sys.argv[1]; os.makedirs(f'{site}/img', exist_ok=True); os.makedirs(f'{site}/ov', exist_ok=True); items = []; scenes = {}; sizes = {}; OV = {}
    for fn in sorted(glob.glob(f'{ANN}/*/decisions.json')):
        r = json.load(open(fn)); scene = r['scene']; d = json.load(open(f'{ANN}/{scene}/data.json')); P = {p['id']: p for p in d['pred']}
        rows = []; y = 0; chunk = [0]
        def flush():                            # one sprite per chunk of a scene: img/<scene>_<k>.jpg (<= SPRITE_H px tall)
            W = max(s_.shape[1] for s_ in rows); sp = np.full((sum(s_.shape[0] for s_ in rows), W, 3), 255, np.uint8); yy = 0
            for s_ in rows: sp[yy:yy + s_.shape[0], :s_.shape[1]] = s_; yy += s_.shape[0]
            cv2.imwrite(f'{site}/img/{scene}_{chunk[0]}.jpg', sp, [cv2.IMWRITE_JPEG_QUALITY, 72]); sizes[f'{scene}_{chunk[0]}'] = [W, sp.shape[0]]
            rows.clear(); chunk[0] += 1
        for x in r['decisions']:
            kind = 'uncertain' if x.get('uncertain') else ('nogt' if x.get('drop_reason') == 'category not in GT' else None)
            if not kind: continue
            gts = set(x.get('cands') or []) | ({x['gt']} if x.get('gt') is not None else set())
            for w in x.get('uncertain_why', []):
                if 'has no box' in w: gts |= {g['id'] for g in d['gt'] if g['label'] == x['label'] and not g['bound']}
            sp = spans(x, d) if kind == 'uncertain' else None
            if sp: gts |= set(sp[0])
            gts = sorted(gts, key=lambda g: (not sp or g not in sp[0], g))[:4]; into = x.get('into')
            # every keyframe where the box has a SAM 3 mask, in order, captioned with its vote; GT boxes drawn: the ones in
            # question + the ones the mask lies on in that keyframe. No mask keyframe with an image: one view per GT box in question.
            votes = {v['j']: v for v in P[x['id']]['bind'].get('votes', [])}
            fr = [int(j) for j, f in sorted(d['frames'].items(), key=lambda t: int(t[0])) if any(q['id'] == x['id'] and q['mask'] for q in f['pred'])]
            own = bool(fr); gview = {}
            for g in gts:                       # + one view of each GT box in question (as before)
                v = d['gt'][g]['views']
                if v and v[0] not in fr and v[0] not in gview: gview[v[0]] = g
            fr = fr + list(gview)
            def cap(j):
                if j in gview: return f'g{gview[j]} view (no mask)'
                v = votes.get(j)
                if not v:                       # build_annot skips masks < 150 px, keyframes without a GT camera and keyframes without 3D points
                    ck = next((c for c in P[x['id']].get('check', {}).get('frames', []) if c['j'] == j), {})
                    if ck.get('skip') == 'tiny mask': return f"not judged: mask {ck['px']} px < 150"
                    if ck.get('skip'): return f"not judged: {ck['skip']}"
                    q = next(q for q in d['frames'][str(j)]['pred'] if q['id'] == x['id'])
                    px = sum(cv2.contourArea(np.array(c, np.int32).reshape(-1, 1, 2)) for c in q['mask'])
                    return f'not judged: mask {px:.0f} px < 150' if px < 200 else 'not judged'
                if v['kind'] == 'clear': return f"on g{v['g']}"
                if v['kind'] == 'ambig': return 'g' + '/g'.join(str(g) for g in v['g']) + '?'
                ev = sorted(((e['score'], g) for g, e in v.get('ev', {}).items()), reverse=True)
                return f'on no GT box (best g{ev[0][1]} {ev[0][0]:.2f} < 0.2)' if ev else 'on no GT box (overlaps none)'
            def on(j):
                v = votes.get(j); g = v and v['g']; return set(g if isinstance(g, list) else [g] if g is not None else [])
            fr = [j for j in fr if str(j) in d['frames']]
            panels = [draw(scene, d, j, x['id'], into, set(gts) | on(j), cap(j)) for j in fr]
            ovl = [overlay(d, j, x['id'], into, set(gts) | on(j)) if im is not None else None for j, im in zip(fr, panels)]
            fr = [j for j, im in zip(fr, panels) if im is not None]; ovl = [o for o, im in zip(ovl, panels) if im is not None]; panels = [im for im in panels if im is not None]
            nmask = sum(1 for j in fr if j not in gview)
            strip = None
            if panels:
                pw = max(p.shape[1] for p in panels); nr = -(-len(panels) // PER_ROW); strip = np.full((nr * H_PX, min(len(panels), PER_ROW) * pw, 3), 255, np.uint8)
                for k, p in enumerate(panels): strip[(k // PER_ROW) * H_PX:(k // PER_ROW + 1) * H_PX, (k % PER_ROW) * pw:(k % PER_ROW) * pw + p.shape[1]] = p
                if rows and y + strip.shape[0] > SPRITE_H: flush(); y = 0
                OV.setdefault(f'{scene}_{chunk[0]}', {})[str(x['id'])] = [dict(x=(k % PER_ROW) * pw, y=(k // PER_ROW) * H_PX, **o) for k, o in enumerate(ovl)]
                rows.append(strip)
            sug = x.get('suggest') if kind == 'uncertain' else ('keep' if x['score'] >= 0.5 else 'drop')
            items.append(dict(scene=scene, dataset=r['dataset'], id=x['id'], label=x['label'], score=round(x['score'], 3), kind=kind,
                              suggest=sug, into=into, gt=x.get('gt'), gt_label=x.get('gt_label'), cands=x.get('cands'),
                              why=x.get('uncertain_why') or [], how=x.get('how', ''), frames=fr, own_masks=own, nmask=nmask, sprite=f'{scene}_{chunk[0]}' if panels else None, y=y if panels else None, w=strip.shape[1] if panels else 0, hh=strip.shape[0] if panels else 0,
                              same_label=[dict(id=q['id'], decision=q.get('decision'), gt=q.get('gt')) for q in r['decisions']
                                          if q['label'] == x['label'] and q['id'] != x['id'] and q.get('decision') == 'keep'],
                              gts=[dict(id=g, label=d['gt'][g]['label']) for g in gts],
                              spans=dict(gts=sp[0], n=sp[1], of=sp[2]) if sp else None))
            y += strip.shape[0] if panels else 0
        if rows: flush()
        scenes[scene] = dict(dataset=r['dataset'])
    for k, v in OV.items(): json.dump(v, open(f'{site}/ov/{k}.json', 'w'), separators=(',', ':'))     # overlays per sprite: {box id: [panel]}
    S = json.load(open(f'{ANN}/summary.json'))
    json.dump(dict(items=items, scenes=scenes, summary=dict(scenes=S['scenes'], boxes=S['boxes'], counts=S['counts'], gt=S['gt'], gt_without_box=S['gt_without_box'],
                                                            pose_jump_scenes=S['pose_jump_scenes'], by_dataset=S['by_dataset']), h=H_PX, sprites=sizes),
              open(f'{site}/data.json', 'w'))
    print(len(items), 'items', len(scenes), 'scenes', sum(1 for i in items if i['kind'] == 'uncertain'), 'uncertain')
