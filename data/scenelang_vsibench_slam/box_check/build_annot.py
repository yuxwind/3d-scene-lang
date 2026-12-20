"""Inputs of the box annotation page (GT vs estimated boxes), per scene.  (Written by Claude.)

Goal: a human decides, for every estimated box of the base list (s3qbox_alt-door+rad-radiator, every score), which GT
object it is (several boxes on one GT = duplicates), whether its label is wrong, or that it has no GT.
  * GT boxes are moved into the box frame by a similarity fitted on the camera centres (cams <- gt_cams, with scale),
    so they line up with the keyframes; IoU numbers use the eval convention (estimated scale, k = 1, as eval_decisions).
  * GT views: keyframes where the GT box is visible = samples on its surface that project inside the image and are not
    behind the point map (depth test, 0.15 m). Greedy: most visible samples first, then the view that adds the most
    unseen samples (>= 40 deg apart, adds >= 5%), up to 3.
  * Estimated-box views: its own SAM 3 mask keyframes: the largest uncut mask, then the largest >= 45 deg away (<= 2).
  * Every rendered keyframe carries all overlays: each GT box's projected edges, each estimated box's mask contour
    (when it has a mask there) and projected edges; the page draws them as SVG.
  * Candidates of a GT: estimated boxes of the same label (anywhere in the scene), boxes whose mask lies >= 40% inside
    the GT's projection in one of its views, and boxes with IoU > 0.05.
  * Suggestion per box (GT matching as eval_decisions): TP / DUP / LOOSE -> that GT; WRONG -> the GT of other label it
    overlaps most; NOGT -> none.
Out: <OUT>/<scene>/{data.json, f/k<j>.jpg}

  /scr/xinyu/envs/vggt_slam/bin/python build_annot.py 41159504 f3685d06a9
"""
import os, sys, json, numpy as np, cv2
from shapely.geometry import Polygon
EXPD = '/scr/xinyu/projects/VGGT-SLAM/exps/vsibench_objects'; sys.path.insert(0, EXPD)
from slambox import umeyama
import s3_drop, cfg_paths
from PIL import Image
BC = f'{EXPD}/box_check'; OUT = os.environ.get('OUT', f'{EXPD}/box_annot'); PREFIX = 's3qbox_alt-door+rad-radiator'
SYN = {'trash can': 'trash bin', 'heater': 'radiator', 'whiteboard': 'blackboard', 'table lamp': 'lamp', 'exhaust fan': 'fan', 'washing machine': 'washer'}
can = lambda l: SYN.get(l, l)
CUBE = np.array([[a, e, f] for a in (-.5, .5) for e in (-.5, .5) for f in (-.5, .5)])
# GT camera poses registered into the neighbouring (identical) stall: keyframes [a, b] get the camera moved by d (GT
# frame, m). f3685d06a9 k53-k101: the camera jumps ~1 m through the partition at k53 and back at k102; d fitted so
# the toilet masks there match g0 (mean IoU 0.00 -> 0.64).
POSEFIX = {'f3685d06a9': [(53, 101, [-0.05, -1.10, 0.10])]}
EDGES = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count('1') == 1]


def corners(b):                                   # [cx, cy, cz, w, d, h, yaw] -> 8 x 3
    c, s = np.cos(b[6]), np.sin(b[6]); R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]); return CUBE * np.array(b[3:6]) @ R.T + b[:3]


def rigid(X, Y, scale):                           # Y ~ k R X + t (as eval_lists_3d.rigid)
    mx, my = X.mean(0), Y.mean(0); U, D, Vt = np.linalg.svd((Y - my).T @ (X - mx)); d = np.sign(np.linalg.det(U @ Vt)); R = U @ np.diag([1, 1, d]) @ Vt
    k = (D * [1, 1, d]).sum() / ((X - mx) ** 2).sum() if scale else 1.0; return k, R, my - k * R @ mx


def poly(b):
    return Polygon(corners(list(b[:3]) + list(b[3:6]) + [b[6]])[[0, 2, 6, 4], :2])


def iou(a, b):
    i2 = poly(a).intersection(poly(b)).area; z = max(0, min(a[2] + a[5] / 2, b[2] + b[5] / 2) - max(a[2] - a[5] / 2, b[2] - b[5] / 2)); i = i2 * z
    return i / (np.prod(a[3:6]) + np.prod(b[3:6]) - i + 1e-12)


def surface(b, n=14):                             # points on the six faces of a box
    g = (np.arange(n) + .5) / n - .5; u, v = [x.ravel() for x in np.meshgrid(g, g)]; P = []
    for ax in range(3):
        o = [a for a in range(3) if a != ax]
        for sgn in (-.5, .5):
            q = np.zeros((len(u), 3)); q[:, ax] = sgn; q[:, o[0]] = u; q[:, o[1]] = v; P.append(q)
    c, s = np.cos(b[6]), np.sin(b[6]); R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]); return np.vstack(P) * np.array(b[3:6]) @ R.T + b[:3]


def process(scene):
    od = f'{OUT}/{scene}'; os.makedirs(f'{od}/f', exist_ok=True)
    D = json.load(open(f'{BC}/{scene}/pred.json')); B = json.load(open(f'{EXPD}/all/{PREFIX}_{scene}.json'))
    assert len(D['pred']) == len(B['pred']), 'pred.json was dumped from another box file'
    C = np.array(D['cams']); v = VALID = np.array(D['valid']); GC = np.array(D['gt_cams'])
    for a, b, dv in POSEFIX.get(scene, []): GC[a:b + 1] += np.array(dv)
    F, dets = s3_drop.load_dets(scene); H, W = [int(x) for x in F['sam3q']['shape']]
    Z0 = np.load(f'{EXPD}/all/slam_{scene}.npz'); PT, OK, COL = Z0['points'], Z0['conf_ok'], Z0['colors']
    t_, l_, h_, w_ = [int(x) for x in Z0['pad']] if 'pad' in Z0.files else [0, 0, H, W]
    s, R, t = umeyama(Z0['cam_center'].astype(float), C)
    uu, vv = np.meshgrid(np.arange(W), np.arange(H)); cache = {}
    # GT cameras: GT frame -> keyframe pixels (GT pose, GT intrinsics, the keyframe's resize + centre crop)
    SC = cfg_paths.scenes(f'{EXPD}/scenes_all.json')[scene]; Kg = np.array(SC['K']); Ainv = np.linalg.inv(np.array(SC['axis_align']))
    T = Ainv @ np.r_[np.c_[np.eye(3), SC['rows_shift']], [[0, 0, 0, 1]]]; W0, H0 = Image.open(f"{SC['frames']}/{Z0['names'][0]}").size
    sc_ = w_ / W0; nh = int(round(H0 * sc_ / 14) * 14); crop = (nh - h_) // 2 if nh > h_ else 0
    Mres = np.array([[sc_, 0, l_], [0, nh / H0, t_ - crop], [0, 0, 1]]); PG, CG = {}, {}
    for j, n in enumerate(Z0['names']):
        c2w = np.loadtxt(f"{SC['frames']}/{n[:-4]}.txt")
        if np.isfinite(c2w).all() and (np.abs(c2w[:3, 3]) < 1e3).all():
            PG[j] = Mres @ Kg @ np.linalg.inv(c2w)[:3] @ T; CG[j] = (np.linalg.inv(T) @ np.r_[c2w[:3, 3], 1])[:3]
            for a, b, dv in POSEFIX.get(scene, []):
                if a <= j <= b:
                    PG[j] = PG[j] @ np.r_[np.c_[np.eye(3), -np.array(dv)], [[0, 0, 0, 1]]]; CG[j] = CG[j] + np.array(dv)

    def frame(j):                                 # point map in the box frame + camera (DLT), as build_inputs.py
        if j not in cache:
            X = PT[j].reshape(-1, 3).astype(float) @ (s * R).T + t; ok = OK[j].ravel()
            if ok.sum() < 100: cache[j] = None; return None
            sel = np.flatnonzero(ok)[::max(1, ok.sum() // 1500)]; xh = np.c_[X[sel], np.ones(len(sel))]; z = 0 * xh
            A = np.r_[np.c_[xh, z, -uu.ravel()[sel, None] * xh], np.c_[z, xh, -vv.ravel()[sel, None] * xh]]
            Pm = np.linalg.svd(A, full_matrices=False)[2][-1].reshape(3, 4)
            if (np.c_[X[sel[:50]], np.ones(min(50, len(sel)))] @ Pm[2]).mean() < 0: Pm = -Pm
            cache[j] = (X.reshape(H, W, 3), Pm)
        return cache[j]

    def mask(di):
        fk, rw, _, _, _ = dets[di]; return np.unpackbits(F[fk]['mask'][rw])[:H * W].reshape(H, W).astype(bool)

    # GT drawn with the GT cameras; GT in the box frame (similarity on the cameras) only for the top-down map;
    # the estimated boxes in the GT frame (eval convention) for IoU
    kd, Rd, td = rigid(GC[v], C[v], True); yd = np.arctan2(Rd[1, 0], Rd[0, 0])
    ke, Re, te = rigid(C[v], GC[v], False); ye = np.arctan2(Re[1, 0], Re[0, 0])
    GT = []
    # identical GT boxes (the GT list repeats some ScanNet printers) are one object: keep the first copy
    seen = set(); B['gt'] = [o for o in B['gt'] if not ((o['label'], tuple(np.round(o['box'], 3))) in seen or seen.add((o['label'], tuple(np.round(o['box'], 3)))))]
    for g, o in enumerate(B['gt']):
        b = np.array(o['box'] + [0] * (7 - len(o['box'])), float)
        GT.append(dict(id=g, label=can(o['label']), box_gt=b, corg=corners(b), cor=corners(b) @ (kd * Rd).T + td,
                       box=np.r_[kd * Rd @ b[:3] + td, kd * b[3:6], b[6] + yd]))
    P = []
    for i, p in enumerate(D['pred']):
        m = np.array(p['manh'][:7], float)
        P.append(dict(id=i, label=can(p['label']), score=p['score'], box=m, cor=corners(m), box_gt=np.r_[ke * Re @ m[:3] + te, ke * m[3:6], m[6] + ye],
                      dets=p['dets']))
    # masks per estimated box per keyframe
    PM = {}
    for p in P:
        V = {}
        for di, j, sc in p['dets']:
            M = mask(di); V[j] = V[j] | M if j in V else M
        PM[p['id']] = {j: M for j, M in V.items() if M.any()}

    def proj(Pm, X):
        h = np.c_[X, np.ones(len(X))] @ Pm.T; return h

    def edges2d(Pm, cor):
        h = proj(Pm, cor); out = []; eps = 1e-3 * np.abs(h[:, 2]).max()
        for a, b in EDGES:
            ha, hb = h[a], h[b]
            if ha[2] <= eps and hb[2] <= eps: continue
            if ha[2] <= eps: ha = ha + (hb - ha) * (eps - ha[2]) / (hb[2] - ha[2])
            if hb[2] <= eps: hb = hb + (ha - hb) * (eps - hb[2]) / (ha[2] - hb[2])
            out.append([round(float(ha[0] / ha[2]) - l_, 1), round(float(ha[1] / ha[2]) - t_, 1), round(float(hb[0] / hb[2]) - l_, 1), round(float(hb[1] / hb[2]) - t_, 1)])
        return out

    def hullmask(Pm, cor):
        h = proj(Pm, cor); m = np.zeros((H, W), np.uint8)
        if (h[:, 2] > 0).all(): cv2.fillPoly(m, [np.round(cv2.convexHull((h[:, :2] / h[:, 2:]).astype(np.float32))).astype(np.int32)], 1)
        return m.astype(bool)

    def azim(j, c):
        vec = c - C[j]; return float(np.degrees(np.arctan2(-vec[1], -vec[0])))
    dang = lambda a, b: abs((a - b + 180) % 360 - 180)

    def gazim(j, c):
        vec = c - CG[j]; return float(np.degrees(np.arctan2(-vec[1], -vec[0])))
    ratio = float(D['s_gt'] / D['s_cls']) if D.get('s_cls') else kd      # estimated metres per GT metre
    # GT views: GT surface samples inside the image and not behind the keyframe's own depth (SLAM point map, distance
    # from its camera, in GT metres; loose: x 1.3 + 0.2 m, since the scale is estimated)
    nK = len(PT); used = set(); GVIS = {}
    for G in GT:
        S = surface(G['box_gt']); vis = {}
        for j in PG:
            if frame(j) is None: continue
            X, Pm = frame(j); h = proj(PG[j], S); z = h[:, 2]; ok = z > 1e-9
            u = np.full(len(S), -1); w = np.full(len(S), -1); u[ok] = np.round(h[ok, 0] / z[ok]).astype(int); w[ok] = np.round(h[ok, 1] / z[ok]).astype(int)
            k = np.flatnonzero(ok & (u >= l_) & (u < l_ + w_) & (w >= t_) & (w < t_ + h_))
            if not len(k): continue
            dp = np.linalg.norm(S[k] - CG[j], axis=1); dm = np.linalg.norm(X[w[k], u[k]] - C[j], axis=1) / ratio; o = np.zeros(len(S), bool)
            o[k] = OK[j][w[k], u[k]] & (dp <= dm * 1.3 + 0.2)
            if o.sum() >= 0.03 * len(S): vis[j] = o
        GVIS[G['id']] = {j: float(o.mean()) for j, o in vis.items()}
        picks = []; seen = np.zeros(len(S), bool)
        while vis and len(picks) < 3:
            cand = [j for j in vis if all(dang(gazim(j, G['box_gt'][:3]), gazim(q, G['box_gt'][:3])) >= 40 for q in picks)]
            if not cand: break
            j = max(cand, key=lambda j: ((vis[j] & ~seen).sum(), vis[j].sum())); gain = (vis[j] & ~seen).mean()
            if picks and gain < 0.05: break
            picks.append(j); seen |= vis[j]
        G['views'] = [int(j) for j in picks]; G['visible_keyframes'] = len(vis); G['seen'] = round(float(seen.mean()), 2); used |= set(picks)
    # estimated-box views
    for p in P:
        V = {j: M for j, M in PM[p['id']].items() if frame(j) is not None}
        def edge(M):
            m = M[t_:t_ + h_, l_:l_ + w_]; return bool(m[:3].any() or m[-3:].any() or m[:, :3].any() or m[:, -3:].any())
        if not V: p['views'] = []; continue
        f = max(V, key=lambda j: (not edge(V[j]), V[j].sum())); picks = [f]
        far = [j for j in V if dang(azim(j, p['box'][:3]), azim(f, p['box'][:3])) >= 45 and V[j].sum() >= 0.3 * V[f].sum()]
        if far: picks.append(max(far, key=lambda j: (not edge(V[j]), V[j].sum())))
        p['views'] = [int(j) for j in picks]; used |= set(picks)
    # per-keyframe check: does the box's SAM 3 mask lie inside a GT box projected with the GT camera?
    def gthull(j, G):                             # region of the GT box in keyframe j (also when the camera is close / inside)
        S = np.r_[G['corg'], surface(G['box_gt'], 8)]; h = proj(PG[j], S); h = h[h[:, 2] > 1e-6]; m = np.zeros((H, W), np.uint8)
        if len(h) >= 3:
            uv = np.clip(h[:, :2] / h[:, 2:], -1e5, 1e5).astype(np.float32); cv2.fillPoly(m, [np.round(cv2.convexHull(uv)).astype(np.int32)], 1)
        return m.astype(bool)
    for p in P:
        checks = []
        for j in sorted(PM[p['id']]):
            M = PM[p['id']][j]; px = int(M.sum()); rec = dict(j=int(j), px=px)
            if j not in PG: checks.append(dict(rec, skip='no GT camera')); continue
            if frame(j) is None: checks.append(dict(rec, skip='no 3D points')); continue   # < 100 confident points: no point-map camera, no image
            if px < 150: checks.append(dict(rec, skip='tiny mask')); continue
            X, _ = frame(j); dd = np.linalg.norm(X[M & OK[j]] - C[j], axis=1) / ratio; dmed = float(np.median(dd)) if len(dd) >= 20 else None
            cand = []
            for G in GT:
                f = float((M & gthull(j, G)).sum() / px)
                if f < 0.1: continue
                dc = np.linalg.norm(G['corg'] - CG[j], axis=1)
                dok = dmed is None or dc.min() * 0.75 - 0.3 <= dmed <= dc.max() * 1.3 + 0.3
                cand.append(dict(gt=G['id'], inside=round(f, 2), depth_ok=bool(dok)))
            ok = [c for c in cand if c['depth_ok'] and c['inside'] >= 0.5]
            best = max(ok, key=lambda c: c['inside']) if ok else None
            checks.append(dict(rec, gt=best['gt'] if best else None, inside=best['inside'] if best else 0.0, mask_dist=round(dmed, 2) if dmed else None,
                               cand=sorted(cand, key=lambda c: -c['inside'])))
        votes = [c['gt'] for c in checks if 'skip' not in c]
        if not votes: st, g = 'unchecked', None
        elif len(set(votes)) > 1: st, g = 'conflict', None
        elif votes[0] is None: st, g = 'no_gt', None
        else:
            g = votes[0]; st = 'keep' if can(p['label']) == GT[g]['label'] else 'label_differs'
        p['check'] = dict(status=st, gt=g, frames=checks, votes={str(k): votes.count(k) for k in set(votes)})
        used |= set(PM[p['id']])
    # GT visibility confirmed by SAM 3: a detection of the GT's label whose mask lies inside the projected GT box
    # (>= 50% of the mask) at a consistent depth. A keyframe where a mask of that label overlaps the box only weakly
    # (>= 5% of the mask inside, or the depth off) is left to the annotator; with no overlapping mask it is dropped.
    DJ = {}
    for di, d_ in enumerate(dets):
        DJ.setdefault(d_[2], []).append(di)
    # each detection is scored against every GT box of its label; it confirms only the one it fits best (largest
    # fraction inside among those passing the 50% + depth test), so one mask over two adjacent panels counts once
    HULL = {}
    def ghull(j, G):
        if (j, G['id']) not in HULL: HULL[j, G['id']] = gthull(j, G)
        return HULL[j, G['id']]
    SCORE = {}                                    # (j, di) -> {gid: (inside, depth_ok, cover)}
    for j in sorted(DJ):
        if j not in PG or frame(j) is None: continue
        for di in DJ[j]:
            Gs = [G for G in GT if can(dets[di][3]) == G['label']]
            if not Gs: continue
            M = mask(di); px = M.sum()
            if px < 150: continue
            X, _ = frame(j); dd = np.linalg.norm(X[M & OK[j]] - C[j], axis=1) / ratio; dmed = float(np.median(dd)) if len(dd) >= 20 else None
            sc_ = {}
            for G in Gs:
                hull = ghull(j, G); hull_in = hull[t_:t_ + h_, l_:l_ + w_].sum()
                if not hull_in: continue
                f = float((M & hull).sum() / px)
                if f < 0.05: continue
                dc = np.linalg.norm(G['corg'] - CG[j], axis=1)
                sc_[G['id']] = (f, dmed is None or dc.min() * 0.75 - 0.3 <= dmed <= dc.max() * 1.3 + 0.3, float((M & hull).sum() / hull_in))
            if sc_: SCORE[j, di] = sc_
    OWNER = {}
    for k, sc_ in SCORE.items():
        good = [(v[0], g) for g, v in sc_.items() if v[0] >= 0.5 and v[1]]
        OWNER[k] = max(good)[1] if good else None
    for G in GT:
        av = {}
        for j in sorted(set(GVIS[G['id']]) | set(DJ)):
            if j not in PG or frame(j) is None: continue
            geo = GVIS[G['id']].get(j); best = None; weak = None
            for di in DJ.get(j, []):
                v = SCORE.get((j, di), {}).get(G['id'])
                if v is None: continue
                ow = OWNER[j, di]
                if ow is not None and ow != G['id']: continue      # the mask belongs to another GT box
                f, dok, cov = v
                if ow is None:
                    if weak is None or f > weak[0]: weak = (f, dok, di)
                    continue
                if best is None or f + cov > best[0] + best[1]: best = (f, cov, di)
            if best is None and weak is None: continue
            rec = dict(j=int(j), geo=round(float(geo or 0), 2))
            if best:
                own = [p['id'] for p in P if any(x[0] == best[2] for x in p['dets'])]
                rec.update(mask=True, inside=round(best[0], 2), cover=round(best[1], 2), box=own[0] if own else None)
            else:
                own = [p['id'] for p in P if any(x[0] == weak[2] for x in p['dets'])]
                rec.update(mask=False, inside=round(weak[0], 2), depth_ok=bool(weak[1]), box=own[0] if own else None)
            av[j] = rec
        G['all_views'] = [av[j] for j in sorted(av)]; used |= set(av)
        print(scene, 'g%d' % G['id'], G['label'], 'mask:', [r['j'] for r in G['all_views'] if r['mask']], 'weak:', [r['j'] for r in G['all_views'] if not r['mask']], flush=True)
    # ---------- binding graph: estimated boxes <-> GT boxes from per-keyframe visual evidence ----------
    # For a box p with a SAM 3 mask M in keyframe j and a GT box g projected with the GT camera (region R):
    #   iou_score   = sqrt(IoU(M, R) * |M & R| / |M|)   (R clipped to the image; plain IoU punishes a box cut by the
    #                 image edge or partly hidden, the inside share alone a small mask in a big box)
    #   depth_score = share of mask pixels inside R whose SLAM distance (scene scale, recalibrated on the scene's
    #                 good overlaps) lies where the pixel's GT-camera ray passes through g: between entering and
    #                 leaving the box, +- max(20%, 0.15 m)
    #   frame score = iou_score * (0.4 + 0.6 depth_score)   (depth unknown -> 0.5; SLAM depth is poor on white,
    #                 shiny surfaces, so depth lowers a match rather than vetoing it)
    def rays(j, uv):
        d = np.linalg.solve(PG[j][:, :3], np.c_[uv, np.ones(len(uv))].T).T; return d / np.linalg.norm(d, axis=1, keepdims=True)
    def entry(j, G, d):
        b = G['box_gt']; c, s_ = np.cos(-b[6]), np.sin(-b[6]); Rl = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
        o = Rl @ (CG[j] - b[:3]); dl = d @ Rl.T; hb = np.array(b[3:6]) / 2
        with np.errstate(divide='ignore', invalid='ignore'):
            t1 = (-hb - o) / dl; t2 = (hb - o) / dl
            tmin = np.nanmax(np.minimum(t1, t2), axis=1); tmax = np.nanmin(np.maximum(t1, t2), axis=1)
        hit = tmax >= np.maximum(tmin, 0); return np.where(hit, np.maximum(tmin, 0), np.nan), np.where(hit, tmax, np.nan)
    IMG = np.zeros((H, W), bool); IMG[t_:t_ + h_, l_:l_ + w_] = True
    RAW = {}                                      # (p, j, g) -> dict(iou, inside, dm, dg)
    for p in P:
        for j, M in PM[p['id']].items():
            if j not in PG or frame(j) is None or M.sum() < 150: continue
            X, _ = frame(j)
            for G in GT:
                R = ghull(j, G) & IMG; inter = M & R; ni = int(inter.sum())
                if ni == 0: continue
                rec = dict(iou=float(ni / (M | R).sum()), inside=float(ni / M.sum()), dm=None, dg=None)
                px = np.flatnonzero((inter & OK[j]).ravel())
                if len(px) >= 20:
                    px = px[:: max(1, len(px) // 600)]; vv_, uu_ = np.unravel_index(px, (H, W))
                    dg, dx = entry(j, G, rays(j, np.c_[uu_, vv_].astype(float))); dm = np.linalg.norm(X[vv_, uu_] - C[j], axis=1) / ratio
                    k = np.isfinite(dg) & (dx > 0.05)
                    if k.sum() >= 20: rec.update(dm=dm[k], dg=dg[k], dx=dx[k])
                RAW[p['id'], j, G['id']] = rec
    rr = [np.median(r['dm'] / ((r['dg'] + r['dx']) / 2)) for r in RAW.values() if r['dm'] is not None and r['iou'] >= 0.4]
    dscale = float(np.median(rr)) if len(rr) >= 3 else 1.0          # SLAM distance / GT distance, scene-wide
    EV = {}
    for (pi, j, gi), r in RAW.items():
        if r['dm'] is None: ds = None
        else:
            dm = r['dm'] / dscale; tol = np.maximum(0.2 * r['dg'], 0.15)
            ds = float(((dm >= r['dg'] - tol) & (dm <= r['dx'] + tol)).mean())
        io = float(np.sqrt(r['iou'] * r['inside']))
        EV[pi, j, gi] = dict(iou=round(io, 3), iou_raw=round(r['iou'], 3), inside=round(r['inside'], 3), depth=None if ds is None else round(ds, 3),
                             score=round(io * (0.7 if ds is None else 0.4 + 0.6 * ds), 3))
    TAU, CLEAR = 0.2, 1.5
    VOTE = {}                                     # (p, j) -> ('clear', g) | ('ambig', [g..]) | ('none', None)
    for p in P:
        for j in PM[p['id']]:
            if j not in PG or frame(j) is None or PM[p['id']][j].sum() < 150: continue
            sc_ = sorted(((EV[p['id'], j, G['id']]['score'], G['id']) for G in GT if (p['id'], j, G['id']) in EV), reverse=True)
            if not sc_ or sc_[0][0] < TAU: VOTE[p['id'], j] = ('none', None)
            elif len(sc_) == 1 or sc_[0][0] >= CLEAR * sc_[1][0]: VOTE[p['id'], j] = ('clear', sc_[0][1])
            else: VOTE[p['id'], j] = ('ambig', [g for x, g in sc_ if x >= sc_[0][0] / CLEAR])
    Wt = {}
    for (pi, j, gi), e in EV.items(): Wt[pi, gi] = Wt.get((pi, gi), 0) + e['score']
    GE = []                                       # graph edges
    for (pi, gi), w in Wt.items():
        fr = [j for j in PM[pi] if (pi, j, gi) in EV]
        ev = [EV[pi, j, gi] for j in fr]
        if w < 0.05: continue
        GE.append(dict(p=pi, g=gi, w=round(w, 3), frames=len(fr), clear=sum(1 for j in fr if VOTE.get((pi, j)) == ('clear', gi)),
                       iou=round(float(np.mean([e['iou'] for e in ev])), 3),
                       depth=round(float(np.mean([e['depth'] for e in ev if e['depth'] is not None])), 3) if any(e['depth'] is not None for e in ev) else None,
                       same_label=can(P[pi]['label']) == GT[gi]['label']))
    GE.sort(key=lambda e: -e['w'])
    BIND = {}
    def summary(pi):
        vs = [v for (q, j), v in VOTE.items() if q == pi]
        cl = {}
        for k_, g in vs:
            if k_ == 'clear': cl[g] = cl.get(g, 0) + 1
        return vs, cl, sum(1 for k_, _ in vs if k_ == 'none'), sum(1 for k_, _ in vs if k_ == 'ambig')
    # round 1, greedy by edge weight: clear evidence (>= 75% of the box's clear votes, no rival of its label)
    for e in GE:
        pi, gi = e['p'], e['g']
        if pi in BIND or not e['same_label'] or e['clear'] == 0: continue
        vs, cl, nn, na = summary(pi); tot = sum(cl.values())
        rival = max([x['w'] for x in GE if x['p'] == pi and x['g'] != gi and x['same_label']] or [0])
        if e['clear'] >= 0.75 * tot and e['w'] >= 2 * rival and nn <= 0.25 * len(vs):
            BIND[pi] = dict(g=gi, rule='clear', why=f"{e['clear']} of {len(vs)} keyframes clearly on g{gi}")
    # round 2, fix conflicts
    for p in P:
        pi = p['id']
        if pi in BIND: continue
        vs, cl, nn, na = summary(pi)
        if not vs: BIND[pi] = dict(g=None, rule='unchecked', why='no usable keyframe'); continue
        same = {g: n for g, n in cl.items() if GT[g]['label'] == can(p['label'])}
        other = {g: n for g, n in cl.items() if GT[g]['label'] != can(p['label'])}
        ws = {e['g']: e['w'] for e in GE if e['p'] == pi and e['same_label']}
        best = max(ws, key=ws.get) if ws else None; second = sorted(ws.values(), reverse=True)[1] if len(ws) > 1 else 0
        # ambiguous frames go to a candidate the box clearly supports elsewhere
        amb = [v[1] for v in vs if v[0] == 'ambig']
        if len(same) == 1:
            g = next(iter(same)); fixed = []
            if other: fixed.append(f"{sum(other.values())} keyframe(s) on other-label GT ignored")
            if amb and all(g in a for a in amb): fixed.append(f"{len(amb)} ambiguous keyframe(s) resolved to g{g}")
            elif amb: fixed = None
            if fixed is not None and nn <= max(1, len(vs) // 3) and same[g] >= 1 and ws.get(g, 0) >= 2 * max([w for h, w in ws.items() if h != g] or [0]):
                if nn: fixed.append(f"{nn} keyframe(s) with no GT match ignored")
                BIND[pi] = dict(g=g, rule='fixed', why=f"{same[g]} of {len(vs)} keyframes clearly on g{g}; " + '; '.join(fixed)); continue
        if len(same) >= 2 and best is not None and ws[best] >= 2 * second and same.get(best, 0) >= 2 * max(n for h, n in same.items() if h != best):
            BIND[pi] = dict(g=best, rule='fixed', why=f"split between {', '.join('g%d x%d' % kv for kv in same.items())}; g{best} carries {ws[best] / sum(ws.values()):.0%} of the evidence"); continue
        if not same and not amb and other:
            g = max(other, key=other.get); BIND[pi] = dict(g=None, rule='label_differs', gt=g, why=f"mask on g{g} ({GT[g]['label']}) in {other[g]} keyframe(s); no {can(p['label'])} GT matches"); continue
        if not cl and not amb:
            BIND[pi] = dict(g=None, rule='no_gt', why=f'in none of {len(vs)} keyframes is the mask on a GT box'); continue
        parts = [f"g{g} x{n}" for g, n in cl.items()] + ([f"ambiguous x{len(amb)}"] if amb else []) + ([f"no GT x{nn}"] if nn else [])
        BIND[pi] = dict(g=None, rule='conflict', cands=sorted({g for g in cl} | {g for a in amb for g in a}), why='keyframes: ' + ', '.join(parts))
    for p in P:
        b = BIND[p['id']]; b['votes'] = [dict(j=int(j), kind=VOTE[p['id'], j][0], g=VOTE[p['id'], j][1],
                                             ev={str(gi): EV[p['id'], j, gi] for gi in range(len(GT)) if (p['id'], j, gi) in EV}) for j in sorted(PM[p['id']]) if (p['id'], j) in VOTE]
        p['bind'] = b
    for G in GT:
        bound = sorted([p for p in P if p['bind']['g'] == G['id']], key=lambda p: -Wt.get((p['id'], G['id']), 0))
        G['bound'] = [p['id'] for p in bound]
        G['group'] = [dict(j=int(j), p=p['id'], **EV.get((p['id'], j, G['id']), dict(iou=0, inside=0, depth=None, score=0)),
                           vote=VOTE.get((p['id'], j), ('none', None))[0], on=VOTE.get((p['id'], j)) == ('clear', G['id']))
                      for p in bound for j in sorted(PM[p['id']]) if (p['id'], j) in VOTE]
        G['group'].sort(key=lambda r: (r['j'], r['p']))
        print(scene, f"g{G['id']} {G['label']}: bound {G['bound']}, {len(G['group'])} images", flush=True)
    for p in P: print(scene, f"#{p['id']} {p['label']}: {p['bind']['rule']} g{p['bind']['g']} | {p['bind']['why']}", flush=True)
    # candidates and suggestions
    for G in GT:
        cand = {}
        for p in P:
            why = []
            if can(p['label']) == G['label']: why.append('same label')
            best = max(((M & hullmask(PG[j], G['corg'])).sum() / M.sum(), j) for j, M in PM[p['id']].items() if GVIS[G['id']].get(j, 0) >= 0.15) \
                if any(GVIS[G['id']].get(j, 0) >= 0.15 for j in PM[p['id']]) else (0, None)
            if best[0] >= 0.4: why.append(f'mask {best[0]:.0%} inside the GT box in k{best[1]}')
            io = iou(p['box_gt'], G['box_gt'])
            if io > 0.05: why.append(f'IoU {io:.2f}')
            if why: cand[p['id']] = dict(id=p['id'], why=why, iou=round(io, 3))
        G['candidates'] = sorted(cand.values(), key=lambda c: (-c['iou'], c['id']))
    cat = {}
    for c in {can(p['label']) for p in P}:
        gs = [G for G in GT if G['label'] == c]; taken = set()
        for p in sorted([p for p in P if can(p['label']) == c], key=lambda p: -p['score']):
            v_ = sorted(((iou(p['box_gt'], G['box_gt']), G['id']) for G in gs), reverse=True); free = [x for x in v_ if x[1] not in taken]
            if free and free[0][0] >= 0.25: taken.add(free[0][1]); cat[p['id']] = ('TP', free[0][1], free[0][0])
            elif v_ and v_[0][0] >= 0.25: cat[p['id']] = ('DUP', v_[0][1], v_[0][0])
            elif v_ and v_[0][0] > 0.05: cat[p['id']] = ('LOOSE', v_[0][1], v_[0][0])
    for p in P:
        if p['id'] not in cat:
            ov = sorted(((iou(p['box_gt'], G['box_gt']), G['id']) for G in GT), reverse=True)
            cat[p['id']] = ('WRONG', ov[0][1], ov[0][0]) if ov and ov[0][0] > 0.05 else ('NOGT', None, 0.0)
        c, g, io = cat[p['id']]; p['suggest'] = dict(category=c, gt=g, iou=round(float(io), 3))
        p['ious'] = {G['id']: round(iou(p['box_gt'], G['box_gt']), 3) for G in GT if iou(p['box_gt'], G['box_gt']) > 0}
    # keyframe images and overlays
    frames = {}
    for j in sorted(used):
        if frame(j) is None: continue
        X, Pm = frame(j); img = cv2.cvtColor(COL[j], cv2.COLOR_RGB2BGR)[t_:t_ + h_, l_:l_ + w_]
        cv2.imwrite(f'{od}/f/k{j}.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        gts = []
        for G in GT:
            if j not in PG: continue
            hm = gthull(j, G)[t_:t_ + h_, l_:l_ + w_]   # also when part of the box is behind the camera (close doors)
            if hm.any(): gts.append(dict(id=G['id'], edges=edges2d(PG[j], G['corg']), visible=round(GVIS[G['id']].get(j, 0.0), 2)))
        prs = []
        for p in P:
            M = PM[p['id']].get(j); cont = []
            if M is not None:
                cs, _ = cv2.findContours(M[t_:t_ + h_, l_:l_ + w_].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cont = [cv2.approxPolyDP(c_, 1.5, True)[:, 0].tolist() for c_ in cs if cv2.contourArea(c_) >= 20]
            hm = hullmask(Pm, p['cor'])[t_:t_ + h_, l_:l_ + w_]
            if cont or hm.sum() > 0.002 * h_ * w_: prs.append(dict(id=p['id'], mask=cont, edges=edges2d(Pm, p['cor'])))
        frames[j] = dict(img=f'f/k{j}.jpg', w=w_, h=h_, gt=gts, pred=prs)
    cl = np.array(D['cloud'])[::4]
    out = dict(scene=scene, dataset=D['dataset'], box_list=PREFIX, keyframes=nK,
               align=dict(scale_cams=round(float(kd), 3), cam_residual_median=round(float(np.median(np.linalg.norm(GC[VALID] @ (kd * Rd).T + td - C[VALID], axis=1))), 2),
                         note='images: GT drawn with the GT cameras; top-down map: GT moved by a similarity fitted on the cameras; IoU in the eval frame (estimated scale)'),
               gt=[dict(id=G['id'], label=G['label'], center=[round(float(x), 2) for x in G['box'][:3]], size=[round(float(x), 2) for x in G['box'][3:6]],
                        foot=[[round(float(x), 3) for x in q[:2]] for q in G['cor'][[0, 2, 6, 4]]], views=G['views'], visible_keyframes=G['visible_keyframes'], all_views=G['all_views'], bound=G['bound'], group=G['group'],
                        seen=G['seen'], candidates=G['candidates']) for G in GT],
               pred=[dict(id=p['id'], label=p['label'], score=round(float(p['score']), 3), center=[round(float(x), 2) for x in p['box'][:3]],
                          size=[round(float(x), 2) for x in p['box'][3:6]], foot=[[round(float(x), 3) for x in q[:2]] for q in p['cor'][[0, 2, 6, 4]]],
                          views=p['views'], mask_keyframes=len(PM[p['id']]), suggest=p['suggest'], ious=p['ious'], check=p['check'], bind=p['bind']) for p in P],
               graph=dict(edges=GE, dscale=round(dscale, 3), tau=TAU, clear_ratio=CLEAR),
               frames=frames, cloud=[[round(float(a), 2), round(float(b), 2)] for a, b, _ in cl])
    json.dump(out, open(f'{od}/data.json', 'w'))
    return f"{scene}: {len(GT)} GT, {len(P)} boxes, {len(frames)} keyframes, GT views {[len(G['views']) for G in GT]}, scale {kd:.2f}"


if __name__ == '__main__':
    for sc in sys.argv[1:]: print(process(sc), flush=True)
