"""Stage 1 of the whole-benchmark auto annotation: pred.json (build_inputs.dump_pred) + build_annot (binding, page data,
keyframe images) for every scene with a base list.  (Written by Claude.)
  OUT=<EXPD>/box_annot_all /scr/xinyu/envs/vggt_slam/bin/python run_annot_all.py [workers]     env FORCE=1 SCENES=<file>
"""
import os, sys, glob, json, traceback
from multiprocessing import Pool
EXPD = '/scr/xinyu/projects/VGGT-SLAM/exps/vsibench_objects'; PREFIX = 's3qbox_alt-door+rad-radiator'
OUT = os.environ.setdefault('OUT', f'{EXPD}/box_annot_all')


def one(scene):
    import io, contextlib
    if os.path.exists(f'{OUT}/{scene}/data.json') and not os.environ.get('FORCE'): return scene, 'done before'
    try:
        import build_inputs, build_annot
        od = f'{EXPD}/box_check/{scene}'; os.makedirs(od, exist_ok=True); build_inputs.dump_pred(scene, f'{od}/pred.json')
        log = io.StringIO()
        with contextlib.redirect_stdout(log): r = build_annot.process(scene)
        os.makedirs(f'{OUT}/{scene}', exist_ok=True); open(f'{OUT}/{scene}/build.log', 'w').write(log.getvalue())
        return scene, r
    except Exception:
        return scene, 'ERROR ' + traceback.format_exc()[-600:]


if __name__ == '__main__':
    scenes = sorted(os.path.basename(f)[len(PREFIX) + 1:-5] for f in glob.glob(f'{EXPD}/all/{PREFIX}_*.json'))
    scenes = [s for s in scenes if os.path.exists(f'{EXPD}/all/slam_{s}.npz')]
    if os.environ.get('SCENES'): keep = set(open(os.environ['SCENES']).read().split()); scenes = [s for s in scenes if s in keep]   # SCENES=<file>: only these (with FORCE=1: rebuild them)
    print(len(scenes), 'scenes', flush=True)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 24) as pool:
        for i, (s, r) in enumerate(pool.imap_unordered(one, scenes)):
            print(i + 1, s, r if not r.startswith('ERROR') else r.replace('\n', ' | '), flush=True)
