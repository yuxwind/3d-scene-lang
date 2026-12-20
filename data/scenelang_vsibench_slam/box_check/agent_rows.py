"""VSI-Bench rows with the box list after the box-check agent, for the questions of the checked scenes.  (Written by Claude.)

Lists (all from the base list s3qbox_alt-door+rad-radiator, estimated scale, the box file's own order of boxes):
  boxcheck     the agent's list: boxes with score >= 0.3 and verdict keep / relabel (relabel: the new label)
  boxcheck07   the agent's list and score >= 0.7
  in03         the agent's input: every box with score >= 0.3 (control)
  thr07        score >= 0.7 (check only: must equal the Exp1 threshold rows, rows_s3q_roomdoor_radiator_all5130_full.jsonl)
Label wording per question as s3_oracle_rows.py / s3_rows.py (question names first, then synonyms); the list is given on
every question (the "_full" rows). Only the rows of scenes with a decisions.json are written.

  python agent_rows.py            -> $SL/data/scenelang_vsibench_slam/rows_s3q_rr_<list>_boxpilot_full.jsonl
"""
import json, os, re, glob, collections
SL = '/scr/xinyu/projects/3d-scene-lang/'
EXPD = '/scr/xinyu/projects/VGGT-SLAM/exps/vsibench_objects'
BC = os.environ.get('BC', f'{EXPD}/box_check'); PRE = 's3qbox_alt-door+rad-radiator'
SYN = {'trash can': 'trash bin', 'heater': 'radiator', 'whiteboard': 'blackboard', 'table lamp': 'lamp', 'exhaust fan': 'fan', 'washing machine': 'washer'}
CAN = lambda l: SYN.get(l, l)
has = lambda name, q: re.search(r'\b' + re.escape(name) + r'(?:s|es)?\b', q) is not None

scenes = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(f'{BC}/*/decisions.json'))
det = collections.defaultdict(dict)   # list -> scene -> [(label, box6, score, names)]
for s in scenes:
    D = json.load(open(f'{EXPD}/all/{PRE}_{s}.json')); dec = {d['id']: d for d in json.load(open(f'{BC}/{s}/decisions.json'))['boxes']}
    def item(j, o, lab=None):
        return (lab or o['label'], [round(float(v), 2) for v in o['manh'][:6]], round(o['score'], 3), [lab] if lab else o.get('names', [o['label']]))
    for name in ('boxcheck', 'boxcheck07', 'in03', 'thr07'):
        L = []
        for j, o in enumerate(D['pred']):
            if name == 'thr07':
                if o['score'] >= 0.7: L.append(item(j, o))
                continue
            if o['score'] < 0.3: continue
            assert j in dec, (s, j, 'box >= 0.3 without a decision')
            d = dec[j]
            if name == 'in03': L.append(item(j, o)); continue
            if d['verdict'] not in ('keep', 'relabel') or (name == 'boxcheck07' and o['score'] < 0.7): continue
            L.append(item(j, o, d['label'] if d['verdict'] == 'relabel' and d['label'] != o['label'] else None))
        det[name][s] = sorted(L, key=lambda x: -x[2])

n = collections.Counter(); out = collections.defaultdict(list)
for line_ in open(SL + 'data/scenelang_vsibench_det_esl31/rows_det_all5130_mixv2.jsonl'):            # as s3_oracle_rows.py
    r = json.loads(line_)
    if r['scene_name'] not in scenes: continue
    q = r['question'].lower(); ren = {c: v for v, c in SYN.items() if re.search(r'\b' + re.escape(v), q)}
    if not re.search(r'\bdesks?\b', q): ren['desk'] = 'table'
    for name in det:
        objs = []
        for lab, b, sc, names in det[name][r['scene_name']]:
            hit = [x for x in sorted(names, key=len, reverse=True) if has(x, q)]
            l = hit[0] if hit else ren.get(CAN(lab), ren.get(lab, lab)) if not has(lab, q) else lab
            objs.append({'label': l, 'bbox_3d': b, 'score': sc})
        r2 = dict(r, scene_language='[\n' + ',\n'.join(json.dumps(o) for o in objs) + '\n]', use_scene=True)
        out[name].append(r2); n[name, 'boxes'] += len(objs)
for name, R in out.items():
    f = SL + f'data/scenelang_vsibench_slam/rows_s3q_rr_{name}_boxpilot_full.jsonl'
    with open(f, 'w') as fh:
        for r in R: fh.write(json.dumps(r) + '\n')
    print(f'{name}: {len(R)} rows, {n[name, "boxes"] / len(R):.1f} boxes per row -> {f}')
print(len(scenes), 'scenes')
