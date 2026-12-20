"""VSI-Bench on the questions of the box-check pilot scenes: Exp1 alone and code + Exp1, per box list.  (Written by Claude.)

code + Exp1 = Table tab:agent-code-answered's mix: the code solver answers counting, relative distance and relative
direction where every named object has a box; Exp1 (with the same list and the video) answers everything else.
All lists are scored on the same questions (the rows of rows_s3q_rr_boxcheck_boxpilot_full.jsonl).

  PYTHONPATH=/scr/xinyu/projects/3d-scene-lang /scr/xinyu/envs/sr_vggt/bin/python score_pilot.py
"""
import json, sys, collections
sys.path.insert(0, '/scr/xinyu/code/3d-scene-lang/scripts/analysis')
from vsibench_code_answered import load, score, T8
SL = '/scr/xinyu/projects/3d-scene-lang/'; DS = SL + 'data/scenelang_vsibench_slam/'; RUNS = SL + 'runs/eval_q35vs_gandalf/'
CODE_TASKS = ('object_counting', 'object_rel_distance', 'object_rel_direction')
IDS = {json.loads(l)['index'] for l in open(DS + 'rows_s3q_rr_boxcheck_boxpilot_full.jsonl')}
LISTS = [  # name, code answers, Exp1 run
    ('score >= 0.7 (Exp1 list)', 'oracle_code_est_thr.json', 'exp1_s3q_rr_full_rvs_question'),
    ('agent input, score >= 0.3', 'oracle_code_in03_boxpilot.json', 'exp1_s3q_rr_in03_boxpilot_full_rvs_question'),
    ('agent', 'oracle_code_boxcheck_boxpilot.json', 'exp1_s3q_rr_boxcheck_boxpilot_full_rvs_question'),
    ('agent and score >= 0.7', 'oracle_code_boxcheck07_boxpilot.json', 'exp1_s3q_rr_boxcheck07_boxpilot_full_rvs_question'),
    ('oraclecnt (uses GT)', 'oracle_code_oraclecnt.json', 'exp1_s3q_rr_oraclecnt_full_rvs_question'),
]
print(f'{len(IDS)} questions | code + Exp1: code for {", ".join(CODE_TASKS)} where it answers, Exp1 otherwise')
print(f"{'list':28} {'answered by':12} {'n':>4} {'overall':>7} {'deb.':>5} " + ' '.join(f'{c:>7}' for _, c in T8) + '  code')
for name, cf, run in LISTS:
    code = {r['index']: r for r in json.load(open(DS + cf)) if r['index'] in IDS}
    deb = {i for i, r in code.items() if r.get('debiased')}
    try: P = {i: r for i, r in load(RUNS + run).items() if i in IDS}
    except Exception as e: print(f'{name:28} Exp1 run not readable: {e}'); continue
    if len(P) < len(IDS): print(f'{name:28} Exp1 has {len(P)} of {len(IDS)} questions: skipped'); continue
    ok = {i for i, r in code.items() if str(r['prediction']).strip().lower() != 'none' and r['question_type'].startswith(CODE_TASKS)}
    mix = [dict(P[i], prediction=code[i]['prediction']) if i in ok else P[i] for i in P]
    for lab, rows in (('Exp1', list(P.values())), ('code + Exp1', mix)):
        s, sd = score(rows), score([r for r in rows if r['index'] in deb])
        print(f"{name if lab == 'Exp1' else '':28} {lab:12} {len(rows):4} {100 * s['vsibench/overall']:7.1f} {100 * sd['vsibench/overall']:5.1f} "
              + ' '.join(f"{100 * s.get('vsibench/' + k, float('nan')):7.1f}" for k, _ in T8) + (f'  {len(ok)}' if rows is mix else ''))
n = collections.Counter(json.loads(l)['question_type'].split('_easy')[0].split('_medium')[0].split('_hard')[0] for l in open(DS + 'rows_s3q_rr_boxcheck_boxpilot_full.jsonl'))
print('questions per task:', dict(sorted(n.items())))
