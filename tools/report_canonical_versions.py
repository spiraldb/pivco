#!/usr/bin/env python3
"""Compare E2E extrema with a same-executable control; never normalize candidate times."""
import argparse
import csv
import json
import math
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--tables', required=True, type=Path)
p.add_argument('--metadata', required=True, type=Path)
p.add_argument('--out', required=True, type=Path)
a = p.parse_args()
metadata = json.loads(a.metadata.read_text())
rows = []
for suite in ['bench_all', 'vs_c']:
    versions = {}
    for side in ['control', 'head', 'base']:
        table = list(csv.DictReader((a.tables/f'{side}-{suite}.tsv').open(), delimiter='\t'))
        assert table, (suite,side,'empty table')
        key = lambda r: (r.get('suite','bytes'),r['input'],r['mode'])
        versions[side] = {key(r): r for r in table}
        assert len(versions[side]) == len(table), (suite,side,'duplicate cases')
    assert versions['control'].keys() == versions['base'].keys() == versions['head'].keys()
    for key, base in versions['base'].items():
        head, control = versions['head'][key], versions['control'][key]
        assert base['bytes'] == head['bytes'] == control['bytes'], (suite,key,'input lengths differ')
        size = 'size' if suite == 'bench_all' else 'ours_size'
        assert base[size] == head[size] == control[size], (suite,key,'encoded sizes differ')
        for operation in ['encode','decode']:
            column = f'{operation}_ns' if suite == 'bench_all' else f'ours_{operation}_ns'
            bn, hn, cn = (float(r[column]) for r in [base,head,control])
            assert all(math.isfinite(x) and x>0 for x in [bn,hn,cn])
            rows.append({'measurement':suite, 'suite':key[0], 'input':key[1], 'mode':key[2],
                         'operation':operation, 'base_ns':bn, 'head_ns':hn,
                         'control_ns':cn, 'speedup':bn/hn, 'head_over_base':hn/bn,
                         'control_spread':max(bn/cn,cn/bn)})
control_failures = [r for r in rows if r['control_spread']>1.03]
candidate_failures = [r for r in rows if r['head_over_base']>1.03]
summary = {operation: {'measurements':len(group), 'min_speedup':min(r['speedup'] for r in group),
                       'max_speedup':max(r['speedup'] for r in group),
                       'wins_ge20pct':sum(r['speedup']>=1.2 for r in group)}
           for operation in ['encode','decode']
           for group in [[r for r in rows if r['operation']==operation]]}
result = {'metadata':metadata, 'summary':summary, 'rows':rows,
          'control_failures':control_failures, 'candidate_failures':candidate_failures,
          'cutoff_certified':not control_failures and not candidate_failures}
a.out.write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps({'summary':summary,'control_failures':control_failures,
                  'candidate_failures':candidate_failures},indent=2))
if control_failures:
    raise SystemExit('Same-executable control exceeds 3%; cutoff is uncertified')
if candidate_failures:
    raise SystemExit('Candidate exceeds the 3% elapsed-time limit')
