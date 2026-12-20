"""(Written by Claude.) ESAM (EmbodiedSAM, ICLR 2025; the released parent of ESAM++) on VGGT-SLAM keyframes with SAM 3 masks as
its 2D superpoints, instead of the SAM / FastSAM "segment everything" masks ESAM was trained with.

    CUDA_VISIBLE_DEVICES=g /scr/xinyu/envs/esam/bin/python esam_s3.py <scene> [<scene> ...]      -> $OUT/esam_<scene>.json

Per scene (VSI-Bench, exps/vsibench_objects/all/):
  input     the keyframes SAM 3 ran on (sam3q_<scene>.npz frames_used, <= 100, in time order). Per keyframe: the VGGT-SLAM world
            points of its confident pixels, in the frame of sam3box.py (Manhattan axes RA, origin at the first camera, z up),
            times a metric scale (SCALE=gt: s_gt, the similarity fit to the GT cameras; SCALE=cls: s_cls, class size priors),
            sampled to 20k points, + colours. ESAM wants z up and metres (ScanNet; 2 cm voxels, trained with +-20% scale jitter).
  superpts  SAM 3 masks of that keyframe (question-name prompts), painted largest first (a smaller mask overwrites a larger one,
            as ESAM's FastSAM path); pixels without a mask -> 20 k-means clusters on xyz + rgb (as ESAM).
  model     ESAM class-agnostic online model (CKPT=ESAM_CA: SAM masks in training | ESAM-E_CA: FastSAM), stream mode: every keyframe
            is segmented on its own (the 3D memory is reset per frame); instances are merged across frames by the learned merger
            (query feature similarity x box IoU, Hungarian).
  label     each merged instance votes over the SAM 3 masks its points lie in (weight = SAM 3 score); label = the top class; kept when
            that class covers >= LABFRAC of the instance's points. views = keyframes where the instance has >= 30 such points.
  box       sam3box.boxes() on the instance's points of its 5 best views (same 2-98% min-max / DBSCAN / floor extension as the
            baseline), written in the sam3box.py frame and units (aligned x s_cls), so eval_lists_3d.py reads it as an s3 list.
  score     as sam3box.py: mean SAM 3 score of the 3 best supporting detections x (1 - exp(-views / 2)); 'esam' = ESAM's own score.
"""
import json, os, sys, time, numpy as np, torch
EXPD = '/scr/xinyu/projects/VGGT-SLAM/exps/vsibench_objects'; sys.path.insert(0, EXPD)
ESAM = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'third_party', '_ext', 'ESAM'); sys.path.insert(0, os.path.abspath(ESAM))
import sam3box as SB                                            # box fit, FLOOR, cls(), the frame helpers (env: QV unset -> reads nothing at import)
from slambox import umeyama, manhattan, S0
import cfg_paths as cfg

CK = os.environ.get('CKPT', 'ESAM_CA'); SCALE = os.environ.get('SCALE', 'gt'); LABFRAC = float(os.environ.get('LABFRAC', 0.3))
OUT = os.environ.get('OUT', f'{EXPD}/esam/{CK}_{SCALE}' + ('_t' + os.environ['TCFG'].replace(',', '-') if os.environ.get('TCFG') else '')); NPTS = 20000
CKF = f'/scr/xinyu/envs/esam_src/ckpt/{CK}_online_epoch_128.pth'


def load_model():
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmengine.runner import load_checkpoint
    from mmdet3d.registry import MODELS
    c = Config.fromfile(f'{ESAM}/configs/ESAM-E_CA/ESAM-E_online_stream.py')
    if CK == 'ESAM_CA': c.model.merge_head.norm = 'batch'           # ESAM_CA's merge head uses BatchNorm (configs/ESAM_CA/ESAM_online_scannet200_CA.py)
    # TCFG=topk,score,npts: per-frame caps of ESAM's post-processing (default 20,0.3,100: top-20 instances per frame, score >= 0.3, >= 100 of 20k points)
    if os.environ.get('TCFG'): k_, s_, n_ = os.environ['TCFG'].split(','); c.model.test_cfg.topk_insts = int(k_); c.model.test_cfg.inst_score_thr = float(s_); c.model.test_cfg.npoint_thr = int(n_)
    import numpy.core.multiarray as nm, mmengine.config.config as mc, mmengine.logging.history_buffer as hb
    SAFE = [mc.ConfigDict, getattr, np.dtype, nm.scalar, np.ndarray, nm._reconstruct, hb.HistoryBuffer] + [type(np.dtype(t)) for t in ('f4', 'f8', 'i4', 'i8', 'u1', 'b1')]   # the non-tensor globals of the ESAM checkpoints (torch.serialization.get_unsafe_globals_in_checkpoint)
    init_default_scope('mmdet3d'); m = MODELS.build(c.model)
    with torch.serialization.safe_globals(SAFE): load_checkpoint(m, CKF, map_location='cpu', revise_keys=[])
    m.cfg = c; m.map_to_rec_pcd = False; return m.cuda().eval(), np.array(c.color_mean), np.array(c.color_std)


def frame(scene, S, Z):
    """sam3box.py's frame: RA, CC0, floor (raw units) and s_gt."""
    A = np.array(S.get('axis_align', np.eye(4))); shift = np.array(S.get('rows_shift', np.zeros(3)))
    PTS, OK, CC = Z['points'], Z['conf_ok'], Z['cam_center'].astype(np.float64); Kn, H, W = PTS.shape[:3]
    c2w = np.array([np.loadtxt(f"{S['frames']}/{n[:-4]}.txt") for n in Z['names']]); gt_c = c2w[:, :3, 3] @ A[:3, :3].T + A[:3, 3] - shift
    valid = np.isfinite(c2w).all((1, 2)) & (np.abs(gt_c) < 1e3).all(1); s_gt, R, t = umeyama(CC[valid], gt_c[valid]); res = np.linalg.norm(CC @ (s_gt * R).T + t - gt_c, axis=1)
    for _ in range(2):
        k = valid & (res < max(3 * np.median(res[valid]), 0.05))
        if k.sum() >= 4: s_gt, R, t = umeyama(CC[k], gt_c[k]); res = np.linalg.norm(CC @ (s_gt * R).T + t - gt_c, axis=1)
    sub = PTS[:, ::3, ::3][OK[:, ::3, ::3]].astype(np.float64)
    ctr = PTS[:, H // 3:2 * H // 3:4, W // 3:2 * W // 3:4].reshape(Kn, -1, 3).astype(np.float64); F = np.median(ctr, 1) - CC; F /= np.linalg.norm(F, axis=1, keepdims=True) + 1e-9
    RA, _ = manhattan(sub, CC, F, 0.05 / S0, 0.2 / S0); CC0 = CC[0]; Ca = (CC - CC0) @ RA.T
    Xa = (sub - CC0) @ RA.T; zc = float(np.median(Ca[:, 2])); zz = Xa[:, 2][Xa[:, 2] < zc]
    hist, edges = np.histogram(zz, bins=np.arange(zz.min(), zc + 0.01, 0.01)) if len(zz) > 100 else (np.array([1]), np.array([zc - 0.6, zc])); floor = float(edges[np.argmax(hist)] + 0.005)
    return RA, CC0, Ca, floor, float(s_gt), gt_c, valid


def superpoints(dets, H, W, X, C):
    """group id per pixel from the SAM 3 masks (largest first) + det index per pixel (-1: no mask)."""
    from sklearn.cluster import KMeans
    gid = np.full(H * W, -1); did = np.full(H * W, -1)
    for g, (di, m) in enumerate(sorted(dets, key=lambda d: -d[1].sum())): gid[m.ravel()] = g; did[m.ravel()] = di
    return gid, did


def process(scene, model, cmean, cstd):
    from mmengine.dataset import pseudo_collate
    from mmdet3d.structures import Det3DDataSample, PointData
    from sklearn.cluster import KMeans
    S = cfg.scenes(f'{EXPD}/scenes_all.json')[scene]; t0 = time.time()
    Z = np.load(f'{EXPD}/all/slam_{scene}.npz'); D = np.load(f'{EXPD}/all/sam3q_{scene}.npz'); B = json.load(open(f'{EXPD}/all/s3qbox_{scene}.json'))
    PTS, OK, COL = Z['points'], Z['conf_ok'], Z['colors']; Kn, H, W = PTS.shape[:3]; vocab = [str(v) for v in D['vocab']]
    RA, CC0, Ca, floor, s_gt, gt_c, valid = frame(scene, S, Z); s_cls = B['s_cls']; s_in = s_gt if SCALE == 'gt' else s_cls
    masks = np.unpackbits(D['mask'], axis=1)[:, :H * W].reshape(-1, H, W).astype(bool)
    if hasattr(model, 'online_merger'): model.online_merger.clean(); model.online_merger.fi = 0
    rng = np.random.RandomState(0); XS, DID = [], []
    for j in sorted(int(x) for x in D['frames_used']):
        ok = OK[j].ravel(); idx = np.flatnonzero(ok)
        if len(idx) < 1000: continue
        X = ((PTS[j].reshape(-1, 3).astype(np.float64) - CC0) @ RA.T) * s_in; Cc = COL[j].reshape(-1, 3).astype(np.float64)
        dets = [(di, masks[di]) for di in np.flatnonzero(D['frame'] == j)]
        gid, did = superpoints(dets, H, W, X, Cc)
        sel = idx[rng.choice(len(idx), NPTS, replace=len(idx) < NPTS)]
        g = gid[sel].copy(); free = g == -1; base = g.max() + 1
        if free.sum() >= 20: g[free] = KMeans(n_clusters=20, n_init=3, random_state=0).fit(np.c_[X[sel][free], Cc[sel][free]]).labels_ + base
        else: g[free] = base
        g = np.unique(g, return_inverse=True)[1]
        pts = np.c_[X[sel], (Cc[sel] - cmean) / cstd].astype(np.float32)
        ds = Det3DDataSample(); ds.gt_pts_seg = PointData(); ds.gt_pts_seg['sp_pts_mask'] = torch.from_numpy(g).long().cuda()
        with torch.no_grad(): res = model.test_step(pseudo_collate([dict(inputs={'points': torch.from_numpy(pts).cuda()}, data_samples=ds)]))
        XS.append(X[sel]); DID.append(np.c_[np.full(NPTS, j), did[sel]])
    P = np.vstack(XS); DI = np.vstack(DID); r = res[0].pred_pts_seg
    M = np.asarray(r.pts_instance_mask[0]).astype(bool); SC = np.asarray(r.instance_scores)
    # label each instance by a SAM 3 vote
    lab_of = np.where(DI[:, 1] >= 0, D['label'][np.maximum(DI[:, 1], 0)], -1); sc_of = np.where(DI[:, 1] >= 0, D['score'][np.maximum(DI[:, 1], 0)], 0)
    out, raw = [], []
    for i in np.argsort(-SC):
        pi = np.flatnonzero(M[i])
        if len(pi) < 50: continue
        L = lab_of[pi]; w = np.bincount(L[L >= 0], weights=sc_of[pi][L >= 0], minlength=len(vocab)) if (L >= 0).any() else np.zeros(len(vocab))
        if w.sum() == 0: continue
        c = int(np.argmax(w)); on = pi[L == c]; frac = len(on) / len(pi)
        if frac < LABFRAC: continue
        dets = np.unique(DI[on, 1]); dsc = np.sort(D['score'][dets])[::-1]
        fr, cnt = np.unique(DI[on, 0], return_counts=True); views = int((cnt >= 30).sum())
        if views == 0: continue
        # points of the 5 best views (most labelled points), raw SLAM units -> sam3box.boxes
        best = fr[np.argsort(-cnt)[:5]]; Q = P[pi][np.isin(DI[pi, 0], best)]
        rawp = (Q / s_in) @ RA + CC0
        b = SB.boxes([rawp], CC0, RA)
        if not b: continue
        if SB.cls(vocab[c]) in SB.FLOOR:
            for t_ in ('manh', 'obb'):
                bx = b[t_]; bot, top = bx[2] - bx[5] / 2, bx[2] + bx[5] / 2
                if 0 < bot - floor < max(bx[3:6]) and top > floor: bx[2], bx[5] = (floor + top) / 2, top - floor
        sam = float(np.mean(dsc[:3])); score = sam * (1 - np.exp(-views / 2))
        out.append(dict(label=vocab[c], views=views, sam=sam, score=float(score), esam=float(SC[i]), labfrac=float(frac), npts=int(len(pi)),
                        manh=[v * s_cls for v in b['manh'][:6]] + [b['manh'][6]], obb=[v * s_cls for v in b['obb'][:6]] + [b['obb'][6]], frames=[int(x) for x in best]))
    # same-class duplicates the merger left (pose drift): sam3box's second merge rule (centre inside / IoU > 0.15), best score first
    def aiou(a, b):
        lo = np.maximum(np.array(a[:3]) - np.array(a[3:6]) / 2, np.array(b[:3]) - np.array(b[3:6]) / 2); hi = np.minimum(np.array(a[:3]) + np.array(a[3:6]) / 2, np.array(b[:3]) + np.array(b[3:6]) / 2)
        i = np.clip(hi - lo, 0, None).prod(); return i / (np.prod(a[3:6]) + np.prod(b[3:6]) - i + 1e-12)
    kept = []
    for e in sorted(out, key=lambda e: -e['score']):
        a = e['manh']
        if os.environ.get('DEDUP', '1') == '1' and any(SB.cls(q['label']) == SB.cls(e['label']) and (aiou(q['manh'], a) > 0.15 or (np.abs(np.array(a[:3]) - np.array(q['manh'][:3])) < np.array(q['manh'][3:6]) / 2).all()) for q in kept): continue
        kept.append(e)
    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(scene=scene, dataset=S['dataset'], ckpt=CK, scale_in=SCALE, s_gt=s_gt, s_cls=s_cls, n_inst_esam=int(M.shape[0]), n_labelled=len(out),
                   cams=(Ca * s_cls).tolist(), gt_cams=gt_c.tolist(), valid=valid.tolist(), pred=kept, gt=B['gt']), open(f'{OUT}/esam_{scene}.json', 'w'))
    return f'{scene} {S["dataset"]} esam instances {M.shape[0]} -> labelled {len(out)} -> kept {len(kept)} (s3qbox {len(B["pred"])}, GT {len(B["gt"])}) {time.time() - t0:.0f} s'


if __name__ == '__main__':
    model, cm, cs = load_model()
    for s in sys.argv[1:]:
        if os.path.exists(f'{OUT}/esam_{s}.json'): continue
        try: print(process(s, model, cm, cs), flush=True)
        except Exception as e:
            import traceback; traceback.print_exc(); print(s, 'FAILED', e, flush=True)
