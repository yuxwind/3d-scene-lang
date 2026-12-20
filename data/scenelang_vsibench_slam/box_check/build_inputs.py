"""Inputs of the box-check agent, per scene (GT-free).  (Written by Claude.)

For every base-list box (s3qbox_alt-door+rad-radiator) with score >= MINSCORE:
  * complementary views among the keyframes where the box has its own SAM 3 mask (no single score):
      FULL   mask not on the image border, >= 90% of the projected box in frame, largest mask   -> shape, extent
      CLOSE  closest view with >= 60% of FULL's mask pixels                                   -> texture, parts
      CLEAR  observes most of the object's 3D points (depth test against the point map)        -> visibility
      SIDE   greedy: most object points not yet observed, >= 45 deg from every pick, >= 30% of FULL's
             pixels, >= 50% of the box in frame; stop when it adds < 5% or at MAXV images     -> other sides, 3D extent
    Two picks merge (one image, both roles) only when < 20 deg apart, distance within 15% and the second adds < 5%.
    Image = the full keyframe, original RGB, the box's SAM 3 mask outlined in red.
  * neighbours: 3D box overlap, top-down footprint overlap, 2D mask overlap in a shared keyframe
    (intersection / smaller mask >= 0.3); for each neighbour pair one shared keyframe with both masks
    (red = lower id, cyan = higher id); groups = connected components.
  * bev.jpg: top-down point cloud with every box and its id.
Out: <OUT>/<scene>/{pred.json, boxes.json, bev.jpg, img/*.jpg}

  /scr/xinyu/envs/vggt_slam/bin/python build_inputs.py <scene> [<scene> ...]
"""
import os, sys, json, subprocess, numpy as np, cv2
from shapely.geometry import Polygon
EXPD = '/scr/xinyu/projects/VGGT-SLAM/exps/vsibench_objects'; sys.path.insert(0, EXPD)
from slambox import umeyama
import s3_drop
OUT = os.environ.get('OUT', f'{EXPD}/box_check'); MINSCORE = float(os.environ.get('MINSCORE', 0.3)); MAXV = int(os.environ.get('MAXV', 5))
PREFIX = 's3qbox_alt-door+rad-radiator'
RUN = r'''
import os, sys, builtins; sys.path.insert(0, %r); import sam3box
o = sys.argv[2]
sam3box.open = lambda f, mode='r', *a, **k: builtins.open(o if any(c in mode for c in 'wa') else f, mode, *a, **k)
print(sam3box.process(sys.argv[1]))
''' % EXPD


def dump_pred(scene, out):
    """Base-list boxes with their 2D detections: sam3box rerun with DUMP=1, its write redirected."""
    if os.path.exists(out): return json.load(open(out))
    env = dict(os.environ, QV='1', ALT='door,rad-radiator', DIR='all', DUMP='1', MERGE='', BOXV='5')
    r = subprocess.run([sys.executable, '-c', RUN, scene, os.path.abspath(out)], env=env, cwd=EXPD, capture_output=True, text=True)
    if r.returncode: raise RuntimeError(r.stderr[-800:])
    D = json.load(open(out)); ref = json.load(open(f'{EXPD}/all/{PREFIX}_{scene}.json'))['pred']
    assert len(ref) == len(D['pred']) and all(a['label'] == b['label'] and abs(a['score'] - b['score']) < 1e-6 for a, b in zip(ref, D['pred'])), 'dump differs from the box file'
    return D


def foot(b):
    x, y, _, w, d, _, yaw = b; cs = np.array([[-w / 2, -d / 2], [w / 2, -d / 2], [w / 2, d / 2], [-w / 2, d / 2]])
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]); return Polygon(cs @ R.T + [x, y])


def process(scene):
    od = f'{OUT}/{scene}'; os.makedirs(f'{od}/img', exist_ok=True)
    D = dump_pred(scene, f'{od}/pred.json'); C = np.array(D['cams'])
    F, dets = s3_drop.load_dets(scene); H, W = [int(x) for x in F['sam3q']['shape']]
    Z0 = np.load(f'{EXPD}/all/slam_{scene}.npz'); PT, OK, COL = Z0['points'], Z0['conf_ok'], Z0['colors']
    PAD = [int(x) for x in Z0['pad']] if 'pad' in Z0.files else [0, 0, H, W]           # image region inside a padded point map
    s, R, t = umeyama(Z0['cam_center'].astype(float), C)                                  # SLAM world -> box frame
    uu, vv = np.meshgrid(np.arange(W), np.arange(H)); cache = {}

    def frame(j):                                       # point map in the box frame + camera (DLT from the point map itself)
        if j not in cache:
            X = PT[j].reshape(-1, 3).astype(float) @ (s * R).T + t; ok = OK[j].ravel()
            sel = np.flatnonzero(ok)[::max(1, ok.sum() // 1500)]; xh = np.c_[X[sel], np.ones(len(sel))]; z = 0 * xh
            A = np.r_[np.c_[xh, z, -uu.ravel()[sel, None] * xh], np.c_[z, xh, -vv.ravel()[sel, None] * xh]]
            Pm = np.linalg.svd(A, full_matrices=False)[2][-1].reshape(3, 4)
            if (np.c_[X[sel[:50]], np.ones(min(50, len(sel)))] @ Pm[2]).mean() < 0: Pm = -Pm
            cache[j] = (X.reshape(H, W, 3), Pm)
        return cache[j]

    def mask(di):
        fk, rw, _, _, _ = dets[di]; return np.unpackbits(F[fk]['mask'][rw])[:H * W].reshape(H, W).astype(bool)

    def on_edge(M):
        t_, l_, h_, w_ = PAD; m = M[t_:t_ + h_, l_:l_ + w_]; return bool(m[:3].any() or m[-3:].any() or m[:, :3].any() or m[:, -3:].any())

    def draw(j, outlines):
        img = cv2.cvtColor(COL[j], cv2.COLOR_RGB2BGR).copy()
        if len(outlines) > 1:                          # pair: light tint of each mask, so overlap shows as mixed colour
            tint = img.astype(np.float32)
            for M, col in outlines: tint[M] = 0.75 * tint[M] + 0.25 * np.array(col, np.float32)
            img = tint.astype(np.uint8)
        for n, (M, col) in enumerate(outlines):
            cs, _ = cv2.findContours(M.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(img, cs, -1, col, 3 if n == 0 else 1, cv2.LINE_AA)
        t_, l_, h_, w_ = PAD; return img[t_:t_ + h_, l_:l_ + w_]

    ids = [i for i, p in enumerate(D['pred']) if p['score'] >= MINSCORE]; info = {}; masks = {}
    for i in ids:
        b = D['pred'][i]; c, sz, yaw = np.array(b['manh'][:3]), np.array(b['manh'][3:6]), b['manh'][6]
        Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        corn = np.array([[a, e, f] for a in (-.5, .5) for e in (-.5, .5) for f in (-.5, .5)]) * sz @ Rz.T + c
        V = {}
        for di, j, sc in b['dets']:                       # one candidate per keyframe: union of the box's masks there
            M = mask(di)
            if j in V: V[j]['M'] |= M; V[j]['sam'] = max(V[j]['sam'], sc); continue
            V[j] = dict(j=int(j), sam=sc, M=M)
        for v in V.values():
            j = v['j']; X, Pm = frame(j); M = v['M']
            hc = np.c_[corn, np.ones(8)] @ Pm.T; m = np.zeros((H, W), np.uint8)
            if (hc[:, 2] > 0).all():
                hull = cv2.convexHull((hc[:, :2] / hc[:, 2:]).astype(np.float32)); full = cv2.contourArea(hull); cv2.fillPoly(m, [np.round(hull).astype(np.int32)], 1)
                t_, l_, h_, w_ = PAD; ins = float(m[t_:t_ + h_, l_:l_ + w_].sum() / full) if full > 0 else 0.0
            else: ins = 0.0
            vec = c - C[j]; inb = (np.abs((X - c) @ Rz) <= sz / 2 * 1.1 + 0.02).all(-1)
            v.update(Pm=Pm, px=int(M.sum()), edge=on_edge(M), inside=min(ins, 1.0), dist=float(np.linalg.norm(vec)),
                     az=float(np.degrees(np.arctan2(-vec[1], -vec[0]))), el=float(np.degrees(np.arctan2(-vec[2], np.linalg.norm(vec[:2])))), pts=X[M & inb & OK[j]])
        L = [v for v in V.values() if v['px'] > 0]
        P3 = np.vstack([v['pts'] for v in L]) if any(len(v['pts']) for v in L) else c[None]
        O = np.unique(np.floor(P3 / 0.03), axis=0) * 0.03 + 0.015          # object points, 3 cm voxels
        for v in L:                                                         # observed: in the image and not behind the visible surface
            X, Pm = frame(v['j']); h = np.c_[O, np.ones(len(O))] @ Pm.T; zz = h[:, 2]; ok = zz > 1e-9
            u = np.full(len(O), -1); w = np.full(len(O), -1); u[ok], w[ok] = np.round(h[ok, 0] / zz[ok]).astype(int), np.round(h[ok, 1] / zz[ok]).astype(int)
            k = np.flatnonzero(ok & (u >= 0) & (u < W) & (w >= 0) & (w < H)); o = np.zeros(len(O), bool)
            dp = np.linalg.norm(O[k] - C[v['j']], axis=1); dm = np.linalg.norm(X[w[k], u[k]] - C[v['j']], axis=1); o[k] = OK[v['j']][w[k], u[k]] & (dp <= dm + 0.08); v['obs'] = o
        dang = lambda a, b: abs((a['az'] - b['az'] + 180) % 360 - 180); picks = []
        def add(v, role, why):
            for p in picks:
                if p['j'] == v['j'] or (dang(p, v) < 20 and abs(np.log(p['dist'] / v['dist'])) < np.log(1.15) and (v['obs'] & ~p['obs']).mean() < 0.05):
                    p['roles'].append(role); p['why'].append(why); return
            picks.append(dict(v, roles=[role], why=[why]))
        whole = [v for v in L if not v['edge'] and v['inside'] >= 0.9]
        f = max(whole or L, key=lambda v: (v['px'] if whole else (-v['edge'], v['inside'], v['px'])))
        add(f, 'FULL', 'whole object in frame' if whole else 'no view shows it whole: least cut-off')
        f = max(L, key=lambda v: (v['px'] >= 0.6 * picks[0]['px'], -v['dist'])); add(f, 'CLOSE', f"closest, {(picks[0]['dist'] / f['dist']) ** 2:.1f}x the detail of FULL")
        f = max(L, key=lambda v: v['obs'].mean()); add(f, 'CLEAR', f"sees {f['obs'].mean():.0%} of the object")
        seen = np.any([p['obs'] for p in picks], 0)
        while len(picks) < MAXV:
            cand = [v for v in L if all(dang(v, p) >= 45 for p in picks) and v['px'] >= 0.3 * picks[0]['px'] and v['inside'] >= 0.5]
            if not cand: break
            g = max(cand, key=lambda v: (v['obs'] & ~seen).sum()); gain = (g['obs'] & ~seen).mean()
            if gain < 0.05: break
            add(g, 'SIDE', f"+{gain:.0%} of the object not seen in the other picks"); seen |= g['obs']
        acc = np.zeros(len(O), bool); views = []
        for p in picks:
            new = float((p['obs'] & ~acc).mean()); acc |= p['obs']; fn = f'img/b{i}_k{p["j"]}.jpg'
            cv2.imwrite(f'{od}/{fn}', draw(p['j'], [(p['M'], (0, 0, 255))]), [cv2.IMWRITE_JPEG_QUALITY, 85])
            views.append(dict(img=fn, keyframe=p['j'], roles=p['roles'], why=p['why'], dist_m=round(p['dist'], 2), azimuth=round(p['az']), elevation=round(p['el']),
                              mask_frac=round(p['px'] / (PAD[2] * PAD[3]), 3), cut_off=p['edge'], sees=round(float(p['obs'].mean()), 2), adds=round(new, 2), sam=round(p['sam'], 2)))
        masks[i] = {v['j']: v['M'] for v in L}
        info[i] = dict(id=i, label=b['label'], score=round(b['score'], 2), center=[round(x, 2) for x in b['manh'][:3]], size=[round(x, 2) for x in b['manh'][3:6]],
                       yaw=round(b['manh'][6], 3), mask_keyframes=len(L), detections=len(b['dets']), object_seen_by_views=round(float(acc.mean()), 2),
                       best_single_view=round(float(max(v['obs'].mean() for v in L)), 2), views=views, neighbours=[])
    # neighbours
    pairs = []
    for a_ in range(len(ids)):
        for b_ in range(a_ + 1, len(ids)):
            i, k = ids[a_], ids[b_]; A, B = D['pred'][i]['manh'], D['pred'][k]['manh']; why = {}
            pa, pb = foot(A), foot(B); inter = pa.intersection(pb).area
            if inter > 0:
                why['bev_overlap'] = round(inter / min(pa.area, pb.area), 2)
                dz = min(A[2] + A[5] / 2, B[2] + B[5] / 2) - max(A[2] - A[5] / 2, B[2] - B[5] / 2)
                if dz > 0: v3 = inter * dz; why['iou_3d'] = round(v3 / (pa.area * A[5] + pb.area * B[5] - v3), 3)
            sh = []
            for j in set(masks[i]) & set(masks[k]):
                Ma, Mb = masks[i][j], masks[k][j]; ov = (Ma & Mb).sum() / max(1, min(Ma.sum(), Mb.sum()))
                if ov >= 0.3: sh.append((ov, min(Ma.sum(), Mb.sum()), j))
            if sh: why['mask_overlap_2d'] = round(float(max(x[0] for x in sh)), 2); why['mask_overlap_keyframes'] = len(sh)
            both = set(masks[i]) & set(masks[k])
            if not why: continue
            img = None
            if both:                                     # one keyframe with both masks: where they overlap most, else where the smaller is largest
                j = max(sh, key=lambda x: (x[0], x[1]))[2] if sh else max(both, key=lambda j: min(masks[i][j].sum(), masks[k][j].sum())); img = f'img/pair_{i}_{k}_k{j}.jpg'
                why['pair_keyframe'] = int(j)
                cv2.imwrite(f'{od}/{img}', draw(j, [(masks[i][j], (0, 0, 255)), (masks[k][j], (255, 255, 0))]), [cv2.IMWRITE_JPEG_QUALITY, 85])
            why['shared_keyframes'] = len(both); pairs.append(dict(a=i, b=k, img=img, **why))
            info[i]['neighbours'].append(k); info[k]['neighbours'].append(i)
    par = {i: i for i in ids}
    def root(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for p in pairs: par[root(p['a'])] = root(p['b'])
    G = {}
    for i in ids: G.setdefault(root(i), []).append(i)
    groups = [sorted(g) for g in G.values() if len(g) > 1]
    # top-down map
    cl = np.array(D.get('cloud', [])); allb = [D['pred'][i]['manh'] for i in ids]
    xs = np.r_[cl[:, 0] if len(cl) else [], [b[0] for b in allb]]; ys = np.r_[cl[:, 1] if len(cl) else [], [b[1] for b in allb]]
    x0, x1, y0, y1 = np.percentile(xs, 0.5) - 0.5, np.percentile(xs, 99.5) + 0.5, np.percentile(ys, 0.5) - 0.5, np.percentile(ys, 99.5) + 0.5
    sc = min(1100 / (x1 - x0), 1100 / (y1 - y0), 150); Wd, Hd = int((x1 - x0) * sc), int((y1 - y0) * sc)
    bev = np.full((Hd, Wd, 3), 255, np.uint8); P = lambda x, y: (int((x - x0) * sc), int((y1 - y) * sc))
    for p in cl[np.argsort(cl[:, 2])] if len(cl) else []:
        u, w = P(p[0], p[1])
        if 0 <= u < Wd and 0 <= w < Hd: bev[w, u] = (200, 200, 200)
    for g in range(int(np.floor(x0)), int(np.ceil(x1)) + 1): cv2.line(bev, P(g, y0), P(g, y1), (235, 235, 235), 1)
    for g in range(int(np.floor(y0)), int(np.ceil(y1)) + 1): cv2.line(bev, P(x0, g), P(x1, g), (235, 235, 235), 1)
    rs = np.random.RandomState(1)
    for i in ids:
        col = tuple(int(x) for x in rs.randint(0, 180, 3)); pts = np.array([P(*q) for q in foot(D['pred'][i]['manh']).exterior.coords], np.int32)
        cv2.polylines(bev, [pts], True, col, 2, cv2.LINE_AA); info[i]['_col'] = col
    for i in ids:
        u, w = P(*D['pred'][i]['manh'][:2]); cv2.putText(bev, str(i), (u - 8, w + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(bev, str(i), (u - 8, w + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, info[i].pop('_col'), 1, cv2.LINE_AA)
    cv2.imwrite(f'{od}/bev.jpg', bev, [cv2.IMWRITE_JPEG_QUALITY, 88])
    json.dump(dict(scene=scene, dataset=D['dataset'], box_list=PREFIX, min_score=MINSCORE, units='metres (estimated scale); x, y horizontal, z up',
                   bev=dict(img='bev.jpg', x_range=[round(x0, 2), round(x1, 2)], y_range=[round(y0, 2), round(y1, 2)], px_per_m=round(sc, 1), note='x to the right, y up, 1 m grid'),
                   boxes=[info[i] for i in ids], pairs=pairs, groups=groups), open(f'{od}/boxes.json', 'w'), indent=1)
    nimg = sum(len(info[i]['views']) for i in ids)
    return f"{scene}: {len(ids)} boxes, {nimg} view images ({nimg / max(1, len(ids)):.1f}/box), {len(pairs)} neighbour pairs, {len(groups)} groups"


if __name__ == '__main__':
    for sc in sys.argv[1:]:
        try: print(process(sc), flush=True)
        except Exception as e: import traceback; print(sc, 'FAILED', traceback.format_exc()[-1500:], flush=True)
