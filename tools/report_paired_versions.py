#!/usr/bin/env python3
"""Report all per-case extrema from the shared-buffer base/head executable."""
import argparse
import csv
import json
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('table', type=Path)
p.add_argument('--out', required=True, type=Path)
a = p.parse_args()
rows = list(csv.DictReader(a.table.open(), delimiter='\t'))
assert rows
for r in rows:
    assert r['equal_bytes'] == 'true'
    for key in ['bytes','encoded_bytes','samples','batch_ms','source_offset','output_offset']:
        r[key] = int(r[key])
    for key in ['base_ns','head_ns','speedup']:
        r[key] = float(r[key])
    r['head_over_base'] = r['head_ns'] / r['base_ns']
summary = {}
for op in ['encode','decode']:
    group = [r for r in rows if r['operation'] == op]
    assert len({(r['input'],r['mode'])for r in group}) == len(group)
    summary[op] = {'cases':len(group), 'wins_ge20pct':sum(r['speedup']>=1.2 for r in group),
                   'min_speedup':min(r['speedup']for r in group),
                   'max_speedup':max(r['speedup']for r in group),
                   'regressions_gt3pct':[r for r in group if r['head_over_base']>1.03]}
a.out.write_text(json.dumps({'summary':summary,'rows':rows},indent=2)+'\n')
print(json.dumps({op:{**{k:v for k,v in s.items()if k!='regressions_gt3pct'},
                        'regressions_gt3pct':[{'input':r['input'],'mode':r['mode'],'head_over_base':r['head_over_base']}for r in s['regressions_gt3pct']]}
                  for op,s in summary.items()},indent=2))
