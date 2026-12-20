"""Image evidence for merging estimated boxes that a pose error split into two (and for spotting pose errors).

Run: /scr/xinyu/envs/vggt_slam/bin/python dup_match.py f3685d06a9

Three layers, from weak to strong, on keyframe pairs (i in box A's mask keyframes, j in box B's):
  L1  DINOv2 (ViT-B/14) cosine of the object crop (mask bbox) and of the context crop (bbox x2.5, object filled grey).
  L2  SIFT + mutual ratio test + fundamental-matrix RANSAC; inliers counted on the background only (outside both
      boxes' masks, dilated), since identical objects (two toilets) match each other.
  L3  PnP: background matches -> 3D points of keyframe i (SLAM point map) + 2D in keyframe j -> pose of j measured
      from i's geometry. Box A is projected with that pose into j and compared with B's mask there (IoU), next to the
      IoU with j's own SLAM pose. If A lands on B only with the measured pose, B is A seen through a wrong pose.
Labels for checking: boxes bound to the same GT box in box_annot (positives), to different ones (negatives).

Also (pose check): consecutive keyframes, camera motion measured by PnP vs the SLAM motion and the GT motion
(GT poses as shipped, without build_annot's POSEFIX), in GT metres.
"""
import os, sys, json, numpy as np, cv2, torch
EXPD = '/scr/xinyu/projects/VGGT-SLAM/exps/vsibench_objects'; sys.path.insert(0, EXPD)
from slambox import umeyama
import s3_drop, cfg_paths
from PIL import Image
from build_annot import corners, rigid
BC = f'{EXPD}/box_check'; ANN = os.environ.get('ANN', f'{EXPD}/box_annot'); UP = 2
torch.set_grad_enabled(False)


def load(scene):
    D = json.load(open(f'{BC}/{scene}/pred.json')); A = json.load(open(f'{ANN}/{scene}/data.json'))
    C = np.array(D['cams']); v = np.array(D['valid']); GC = np.array(D['gt_cams'])
    F, dets = s3_drop.load_dets(scene); H, W = [int(x) for x in F['sam3q']['shape']]
    Z = np.load(f'{EXPD}/all/slam_{scene}.npz'); PT, OK, COL = Z['points'], Z['conf_ok'], Z['colors']
    s, R, t = umeyama(Z['cam_center'].astype(float), C)
    SC = cfg_paths.scenes(f'{EXPD}/scenes_all.json')[scene]; Ainv = np.linalg.inv(np.array(SC['axis_align']))
    T = Ainv @ np.r_[np.c_[np.eye(3), SC['rows_shift']], [[0, 0, 0, 1]]]
    CG = {}
    for j, n in enumerate(Z['names']):
        c2w = np.loadtxt(f"{SC['frames']}/{n[:-4]}.txt")
        if np.isfinite(c2w).all() and (np.abs(c2w[:3, 3]) < 1e3).all(): CG[j] = (np.linalg.inv(T) @ np.r_[c2w[:3, 3], 1])[:3]
    kd, Rd, td = rigid(GC[v], C[v], True)          # GT frame -> box frame
    uu, vv = np.meshgrid(np.arange(W), np.arange(H)); cache = {}

    def frame(j):                                  # point map in the box frame + DLT camera (as build_annot)
        if j not in cache:
            X = PT[j].reshape(-1, 3).astype(float) @ (s * R).T + t; ok = OK[j].ravel()
            if ok.sum() < 100: cache[j] = None; return None
            sel = np.flatnonzero(ok)[::max(1, ok.sum() // 1500)]; xh = np.c_[X[sel], np.ones(len(sel))]; z = 0 * xh
            Am = np.r_[np.c_[xh, z, -uu.ravel()[sel, None] * xh], np.c_[z, xh, -vv.ravel()[sel, None] * xh]]
            Pm = np.linalg.svd(Am, full_matrices=False)[2][-1].reshape(3, 4)
            if (np.c_[X[sel[:50]], np.ones(min(50, len(sel)))] @ Pm[2]).mean() < 0: Pm = -Pm
            cache[j] = (X.reshape(H, W, 3), Pm)
        return cache[j]

    def mask(di):
        fk, rw, _, _, _ = dets[di]; return np.unpackbits(F[fk]['mask'][rw])[:H * W].reshape(H, W).astype(bool)
    P = []
    for i, p in enumerate(D['pred']):
        V = {}
        for di, j, sc in p['dets']:
            M = mask(di); V[j] = V[j] | M if j in V else M
        P.append(dict(id=i, label=p['label'], cor=corners(np.array(p['manh'][:7], float)), masks={j: M for j, M in V.items() if M.any()},
                      g=A['pred'][i]['bind'].get('g')))
    W0, H0 = Image.open(f"{SC['frames']}/{Z['names'][0]}").size; nh = int(round(H0 * W / W0 / 14) * 14); crop = (nh - H) // 2 if nh > H else 0
    hi = {}

    def big(j):                                    # keyframe j at UP x resolution, pixel (x, y) here = (x / UP, y / UP) in the keyframe
        if j not in hi:
            im = np.array(Image.open(f"{SC['frames']}/{Z['names'][j]}").convert('L').resize((W * UP, nh * UP), Image.BICUBIC))
            hi[j] = im[crop * UP:crop * UP + H * UP]
        return hi[j]
    return dict(scene=scene, C=C, CG=CG, kd=kd, Rd=Rd, COL=COL, OK=OK, H=H, W=W, frame=frame, P=P, big=big)


def KRt(Pm):                                       # DLT camera -> K, R, t, centre
    Kq, Rq = np.linalg.qr(np.linalg.inv(Pm[:, :3])); K = np.linalg.inv(Rq); Rc = Kq.T
    Sg = np.diag(np.sign(np.diag(K))); K, Rc = K @ Sg, Sg @ Rc
    tc = np.linalg.solve(K, Pm[:, 3]); K = K / K[2, 2]                         # K up to the DLT's scale
    if np.linalg.det(Rc) < 0: Rc, tc = -Rc, -tc
    return K, Rc, tc, -Rc.T @ tc


SIFT = cv2.SIFT_create(8000)
_kp = {}


def feats(S, j):
    if j not in _kp: _kp[j] = SIFT.detectAndCompute(S['big'](j), None)
    return _kp[j]


MATCH = os.environ.get('MATCH', 'lg')            # lg = SuperPoint + LightGlue (LG_PATH on sys.path), sift = OpenCV SIFT
_lg = {}


def lg_pairs(S, i, j):
    if not _lg:
        sys.path[:0] = os.environ['LG_PATH'].split(':')
        from lightglue import LightGlue, SuperPoint
        _lg['ext'] = SuperPoint(max_num_keypoints=4096).eval().cuda(); _lg['m'] = LightGlue(features='superpoint').eval().cuda(); _lg['f'] = {}
    for k in (i, j):
        if k not in _lg['f']: _lg['f'][k] = _lg['ext'].extract(torch.from_numpy(S['big'](k)).float().cuda()[None] / 255, resize=None)
    fi, fj = _lg['f'][i], _lg['f'][j]; mt = _lg['m']({'image0': fi, 'image1': fj})['matches'][0].cpu().numpy()
    return (fi['keypoints'][0].cpu().numpy()[mt[:, 0]] / UP).astype(np.float32), (fj['keypoints'][0].cpu().numpy()[mt[:, 1]] / UP).astype(np.float32)


def match(S, i, j, excl_i=None, excl_j=None):
    """Matches i -> j after F-RANSAC; background only when exclusion masks are given. Returns (pi, pj) N x 2."""
    if MATCH == 'lg':
        pi, pj = lg_pairs(S, i, j)
        if len(pi) < 8: return np.zeros((0, 2)), np.zeros((0, 2))
        return frans(S, pi, pj, excl_i, excl_j)
    ki, di = feats(S, i); kj, dj = feats(S, j)
    if di is None or dj is None or len(di) < 8 or len(dj) < 8: return np.zeros((0, 2)), np.zeros((0, 2))
    bf = cv2.BFMatcher(cv2.NORM_L2); m1 = bf.knnMatch(di, dj, 2); m2 = {m[0].queryIdx: m[0].trainIdx for m in bf.knnMatch(dj, di, 1)}
    good = [a for a, b in (m for m in m1 if len(m) == 2) if a.distance < 0.8 * b.distance and m2.get(a.trainIdx) == a.queryIdx]
    if len(good) < 8: return np.zeros((0, 2)), np.zeros((0, 2))
    pi = np.float32([ki[m.queryIdx].pt for m in good]) / UP; pj = np.float32([kj[m.trainIdx].pt for m in good]) / UP
    return frans(S, pi, pj, excl_i, excl_j)


def frans(S, pi, pj, excl_i, excl_j):
    Fm, inl = cv2.findFundamentalMat(pi, pj, cv2.FM_RANSAC, 1.0, 0.999)
    if Fm is None: return np.zeros((0, 2)), np.zeros((0, 2))
    k = inl.ravel().astype(bool)
    for ex, pp in ((excl_i, pi), (excl_j, pj)):
        if ex is not None:
            u = np.clip(pp[:, 0].round().astype(int), 0, S['W'] - 1); v = np.clip(pp[:, 1].round().astype(int), 0, S['H'] - 1); k &= ~ex[v, u]
    return pi[k], pj[k]


def pnp(S, i, j, pi, pj):
    """Pose of keyframe j from keyframe i's 3D points (box frame). Returns (3x4 camera, centre, inliers) or None."""
    fi = S['frame'](i); fj = S['frame'](j)
    if fi is None or fj is None or len(pi) < 12: return None
    X, _ = fi; u = pi[:, 0].round().astype(int); v = pi[:, 1].round().astype(int); ok = S['OK'][i][v, u]
    if ok.sum() < 12: return None
    K, _, _, _ = KRt(fj[1])
    r, rv, tv, inl = cv2.solvePnPRansac(X[v[ok], u[ok]].astype(np.float64), pj[ok].astype(np.float64), K, None,
                                        reprojectionError=4.0, iterationsCount=2000, flags=cv2.SOLVEPNP_EPNP)
    if not r or inl is None or len(inl) < 12: return None
    Rm = cv2.Rodrigues(rv)[0]; return K @ np.c_[Rm, tv], (-Rm.T @ tv).ravel(), len(inl)


def hull(S, Pm, cor):
    h = np.c_[cor, np.ones(8)] @ Pm.T; m = np.zeros((S['H'], S['W']), np.uint8)
    if (h[:, 2] > 0).all(): cv2.fillPoly(m, [np.round(cv2.convexHull((h[:, :2] / h[:, 2:]).astype(np.float32))).astype(np.int32)], 1)
    return m.astype(bool)


iou = lambda a, b: float((a & b).sum() / max(1, (a | b).sum()))
dil = lambda M: cv2.dilate(M.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)


class Dino:
    def __init__(self):
        self.m = torch.hub.load(os.path.expanduser('~/.cache/torch/hub/facebookresearch_dinov2_main'), 'dinov2_vitb14', source='local').cuda().eval()
        self.mu = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).cuda(); self.sd = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).cuda()

    def __call__(self, img):                     # H x W x 3 uint8 -> unit vector
        x = torch.from_numpy(cv2.resize(img, (224, 224))).cuda().permute(2, 0, 1).float() / 255; x = (x - self.mu) / self.sd
        f = self.m(x[None])[0]; return (f / f.norm()).cpu().numpy()


def crops(S, j, M):
    img = S['COL'][j]; ys, xs = np.nonzero(M); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    obj = img[y0:y1, x0:x1]; cy, cx, hh, ww = (y0 + y1) / 2, (x0 + x1) / 2, (y1 - y0) * 1.25, (x1 - x0) * 1.25
    Y0, Y1, X0, X1 = [int(np.clip(a, 0, b)) for a, b in ((cy - hh, S['H']), (cy + hh, S['H']), (cx - ww, S['W']), (cx + ww, S['W']))]
    ctx = img.copy(); ctx[dil(M)] = 128; return obj, ctx[Y0:Y1, X0:X1]


def pose_check(S):
    """Consecutive keyframes: camera motion by PnP (whole image) vs SLAM and vs GT, in GT metres."""
    rows = []; n = len(S['COL'])
    for j in range(n - 1):
        if S['frame'](j) is None or S['frame'](j + 1) is None: continue
        pi, pj = match(S, j, j + 1); r = pnp(S, j, j + 1, pi, pj)
        if r is None: rows.append(dict(j=j, n=len(pi))); continue
        _, cimg, ninl = r; c0 = KRt(S['frame'](j)[1])[3]; c1 = KRt(S['frame'](j + 1)[1])[3]
        m_img = (cimg - c0) / S['kd']; m_slam = (c1 - c0) / S['kd']
        rec = dict(j=j, n=len(pi), inl=ninl, img=float(np.linalg.norm(m_img)), err_slam=float(np.linalg.norm(m_img - m_slam)), v_img=m_img.round(4).tolist())
        if j in S['CG'] and j + 1 in S['CG']:
            m_gt = S['Rd'] @ (S['CG'][j + 1] - S['CG'][j])     # GT motion rotated into the box frame, GT metres
            rec.update(gt=float(np.linalg.norm(m_gt)), err_gt=float(np.linalg.norm(m_img - m_gt)), v_gt=m_gt.round(4).tolist())
        rows.append(rec)
    return rows


def pair_check(S, dino, A, B, nv=4):
    """Evidence that boxes A and B are one object, over up to nv x nv keyframe pairs (largest masks)."""
    big = lambda p: sorted([j for j in p['masks'] if S['frame'](j) is not None], key=lambda j: -p['masks'][j].sum())[:nv]
    ja, jb = big(A), big(B); out = []
    for i in ja:
        Ma = A['masks'][i]; oa, ca = crops(S, i, Ma); fo_a, fc_a = dino(oa), dino(ca)
        for j in jb:
            if i == j: continue
            Mb = B['masks'][j]; ob, cb = crops(S, j, Mb)
            rec = dict(i=i, j=j, obj=float(fo_a @ dino(ob)), ctx=float(fc_a @ dino(cb)))
            pi, pj = match(S, i, j, dil(Ma), dil(Mb)); rec['bg'] = len(pi)
            rec['iou_slam'] = iou(hull(S, S['frame'](j)[1], A['cor']), Mb)
            r = pnp(S, i, j, pi, pj)
            if r is not None:
                Pm, cimg, ninl = r; rec.update(pnp=ninl, iou_pnp=iou(hull(S, Pm, A['cor']), Mb),
                                              shift=float(np.linalg.norm(cimg - KRt(S['frame'](j)[1])[3]) / S['kd']))
            out.append(rec)
    if not out: return None
    top = lambda k: float(np.mean(sorted([r[k] for r in out], reverse=True)[:3]))
    good = [r for r in out if r.get('pnp', 0) >= 20]
    best = max(good, key=lambda r: r['iou_pnp']) if good else None
    return dict(A=A['id'], B=B['id'], label=A['label'], gA=A['g'], gB=B['g'], pairs=len(out), obj=top('obj'), ctx=top('ctx'),
                bg=max(r['bg'] for r in out), iou_slam=max(r['iou_slam'] for r in out),
                iou_pnp=best['iou_pnp'] if best else None, shift=best['shift'] if best else None,
                at=(best['i'], best['j'], best['pnp']) if best else None, rows=out)


if __name__ == '__main__':
    scene = sys.argv[1]; S = load(scene); out = dict(scene=scene)
    out['pose'] = pose_check(S)
    print('consecutive keyframes: camera motion (GT m) measured by PnP vs SLAM and GT; flagged = GT off by > 0.3 m')
    for r in out['pose']:
        if 'err_gt' in r and (r['err_gt'] > 0.3 or r['err_slam'] > 0.3):
            print(f"  k{r['j']}->k{r['j'] + 1}: matches {r['n']}, PnP inliers {r['inl']}, |move| img {r['img']:.2f} gt {r['gt']:.2f}; "
                  f"err vs SLAM {r['err_slam']:.2f}, vs GT {r['err_gt']:.2f}")
    dino = Dino(); P = [p for p in S['P'] if p['masks']]; res = []
    for a in range(len(P)):
        for b in range(a + 1, len(P)):
            A, B = P[a], P[b]
            if A['label'] != B['label'] or set(A['masks']) & set(B['masks']): continue   # co-visible: cannot-link
            r = pair_check(S, dino, A, B)
            if r: res.append(r)
    out['pairs'] = res
    print('\nsame-label pairs never seen in one keyframe (truth from box_annot binding: same / diff / ?)')
    print(f"{'pair':>9} {'label':6} {'truth':5} {'obj':>5} {'ctx':>5} {'bg':>4} {'IoU slam':>8} {'IoU pnp':>7} {'shift m':>7}  at")
    for r in sorted(res, key=lambda r: (r['label'], -(r['iou_pnp'] or 0))):
        tr = '?' if r['gA'] is None or r['gB'] is None else ('same' if r['gA'] == r['gB'] else 'diff')
        f = lambda x: '   -' if x is None else f'{x:.2f}'
        print(f"#{r['A']:>2}-#{r['B']:<3} {r['label']:6} {tr:5} {r['obj']:5.2f} {r['ctx']:5.2f} {r['bg']:4d} {r['iou_slam']:8.2f} {f(r['iou_pnp']):>7} {f(r['shift']):>7}  {r['at']}")
    os.makedirs(f'{ANN}/{scene}', exist_ok=True); json.dump(out, open(f'{ANN}/{scene}/dup_match.json', 'w'))
