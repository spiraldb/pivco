#!/usr/bin/env python3
"""Longer paired process runs of existing cases flagged in the full x86 sweep."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--base', required=True, type=Path)
p.add_argument('--head', required=True, type=Path)
p.add_argument('--out', required=True, type=Path)
p.add_argument('--head-table', type=Path)
p.add_argument('--base-table', type=Path)
a = p.parse_args()
assert not a.out.exists(), 'Use a fresh output directory'
a.out.mkdir(parents=True)
cases = [
    ('hits.Title', 'ph'), ('hits.Title', 'pha'),
    ('silesia.mr', 'ph'), ('silesia.nci', 'pha-exact'),
    ('silesia.dickens', 'pha'), ('silesia.samba', 'ph'),
    ('silesia.sao', 'ph'), ('silesia.sao', 'pha-auto'),
    ('ref.cat-image.jpg', 'pha-auto'), ('ref.cat-image.jpg', 'pha-exact'),
    ('ref.cat-wiki.html', 'pha-exact'), ('silesia.sao', 'pha-exact'),
    ('silesia.x-ray', 'pha-exact'),
]
shared = ['ph', 'pha', 'pha-auto', 'pha-exact']
if a.head_table or a.base_table:
    assert a.head_table and a.base_table
    tables = [{(r['input'], r['mode']): r for r in csv.DictReader(path.open(), delimiter='\t')}
              for path in [a.head_table, a.base_table]]
    assert tables[0].keys() == tables[1].keys()
    for key, head in tables[0].items():
        base = tables[1][key]
        flagged = any(float(head['ours_'+op+'_ns']) > 1.03 * float(base['ours_'+op+'_ns'])
                      or (key[1] in shared and float(head['ours_'+op+'_ns']) > 1.03 * float(head['c_'+op+'_ns']))
                      for op in ['encode', 'decode'])
        if flagged and key not in cases:
            cases.append(key)
results = []
for i, (corpus, mode) in enumerate(cases):
    pair = {}
    order = ['head', 'base'] if i % 2 == 0 else ['base', 'head']
    for side in order:
        wire = a.out / f'{corpus}-{mode}-{side}.wire'
        env = os.environ | {'PIVCO_VS_C_INPUTS': corpus, 'PIVCO_VS_C_MODES': mode,
                            'PIVCO_VS_C_SAMPLES': '11', 'PIVCO_VS_C_BATCH_MS': '25',
                            'PIVCO_VS_C_SRC_OFFSET': '0', 'PIVCO_VS_C_DST_OFFSET': '0',
                            'PIVCO_VS_C_WIRE_PATH': str(wire.resolve())}
        run = subprocess.run(['pivco-vs-c-confirm'], executable=str(getattr(a, side).resolve()),
                             env=env, text=True, capture_output=True, check=True)
        rows = list(csv.DictReader(io.StringIO(run.stdout), delimiter='\t'))
        assert len(rows) == 1 and rows[0]['input'] == corpus and rows[0]['mode'] == mode
        pair[side] = rows[0]
        (a.out / f'{corpus}-{mode}-{side}.tsv').write_text(run.stdout)
    assert pair['head']['ours_size'] == pair['base']['ours_size']
    wires = [(a.out / f'{corpus}-{mode}-{side}.wire').read_bytes() for side in ['head','base']]
    assert wires[0] == wires[1], f'{corpus}/{mode}: reader streams differ'
    digest = hashlib.sha256(wires[0]).hexdigest()
    for side in ['head', 'base']:
        (a.out / f'{corpus}-{mode}-{side}.wire').unlink()
    row = {'input': corpus, 'mode': mode, 'samples': 11, 'batch_ms': 25,
           'head': pair['head'], 'base': pair['base'], 'shared_c_policy': mode in shared,
           'equal_encoded_bytes': True, 'stream_sha256': digest}
    for op in ['encode', 'decode']:
        row[op+'_head_over_base'] = float(pair['head']['ours_'+op+'_ns']) / float(pair['base']['ours_'+op+'_ns'])
        row[op+'_head_over_c'] = float(pair['head']['ours_'+op+'_ns']) / float(pair['head']['c_'+op+'_ns'])
    results.append(row)
    print(json.dumps(row), flush=True)
(a.out / 'summary.json').write_text(json.dumps(results, indent=2)+'\n')
