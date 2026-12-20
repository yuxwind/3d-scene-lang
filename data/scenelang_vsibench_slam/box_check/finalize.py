"""Final keep / drop / merge per estimated box: auto_decide.py's decisions + the human decisions from the review page
(VSI-Bench Box Review, db collection 'review', saved with ArtifactData out_dir).  (Written by Claude.)

A human decision wins. Boxes still open (uncertain, or category not in GT, with no human decision) stay 'pending'
with the page's suggestion, unless --use-suggestions applies the suggestion (uncertain boxes without one stay pending).
A human 'split' (one box covering several GT objects) is kept apart: split {id: [GT ids it covers]}.
Out: <ANN>/final.json  {scene: {keep: [ids], drop: [ids], merge: {id: into}, split: {id: [gt ids]}, pending: {id: suggestion}}, _counts: ...}
  ANN=<EXPD>/box_annot_all python finalize.py <saved review dir> [--use-suggestions]
"""
import os, sys, glob, json, collections
EXPD = '/scr/xinyu/projects/VGGT-SLAM/exps/vsibench_objects'; ANN = os.environ.get('ANN', f'{EXPD}/box_annot_all')


def human(d):
    H = {}
    for f in glob.glob(f'{d}/**/*.json', recursive=True):
        x = json.load(open(f)); x = x.get('data', x)
        if 'scene' in x and 'pred' in x: H[x['scene'], int(x['pred'])] = x
    return H


if __name__ == '__main__':
    H = human(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith('--') else {}
    use = '--use-suggestions' in sys.argv; out = {}; C = collections.Counter()
    for fn in sorted(glob.glob(f'{ANN}/*/decisions.json')):
        r = json.load(open(fn)); s = out[r['scene']] = dict(keep=[], drop=[], merge={}, split={}, pending={})
        for x in r['decisions']:
            h = H.get((r['scene'], x['id']))
            if h: dec, into, src = h['decision'], h.get('into', h.get('gts')), 'human'
            elif x.get('uncertain') or x.get('drop_reason') == 'category not in GT':
                sug = x.get('suggest') if x.get('uncertain') else ('keep' if x['score'] >= 0.5 else 'drop')
                if use and sug: dec, into, src = sug, x.get('into'), 'suggestion'
                else: s['pending'][x['id']] = sug; C['pending'] += 1; continue
            else: dec, into, src = x['decision'], x.get('into'), 'auto'
            if dec == 'merge': s['merge'][x['id']] = into
            elif dec == 'split': s['split'][x['id']] = into
            else: s[dec].append(x['id'])
            C[dec] += 1; C['from ' + src] += 1
    out['_counts'] = dict(C); json.dump(out, open(f'{ANN}/final.json', 'w'), indent=1); print(dict(C), f'{len(H)} human decisions')
