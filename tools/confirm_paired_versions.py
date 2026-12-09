#!/usr/bin/env python3
"""Retest every flagged input and historical outliers on shared physical buffers."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--binary', required=True, type=Path)
p.add_argument('--table', required=True, type=Path)
p.add_argument('--data', required=True, type=Path)
p.add_argument('--out', required=True, type=Path)
a = p.parse_args()
assert not a.out.exists(), 'Use a fresh output directory'
a.out.mkdir(parents=True)
rows = list(csv.DictReader(a.table.open(), delimiter='\t'))
assert rows
inputs = {
    'hits.AdvEngineID.u8', 'hits.CounterID.u8', 'ref.cat-image.jpg',
    # Keep the confirmed flag encoder and six-bit flat decoder outliers in the
    # longer comparison even when the new full sweep puts them inside 3%.
    'hits.IsRefresh.u8', 'hits.OS.u8', 'ref.dna_fasta.fa', 'silesia.nci',
    'hits.MobilePhoneModel', 'hits.Robotness.u8',
}
inputs.update(r['input'] for r in rows if float(r['head_ns']) > 1.03 * float(r['base_ns']))
assert inputs <= {r['input'] for r in rows}
env = os.environ | {'PIVCO_VS_C_INPUTS': ','.join(sorted(inputs)),
                    'PIVCO_VS_C_SAMPLES': '15', 'PIVCO_VS_C_BATCH_MS': '50',
                    'PIVCO_PAIRED_RAW': '1',
                    'PIVCO_VS_C_MODES': ','.join(sorted({r['mode'] for r in rows}))}
# Preserve the measured policies, including ordered modes when present.
# Encoder construction costs remain distinct even when streams match.
with (a.out / 'paired.tsv').open('w') as table, (a.out / 'samples.tsv').open('w') as raw:
    subprocess.run([str(a.binary.resolve()), str(a.data.resolve())], env=env,
                   stdout=table, stderr=raw, check=True)
subprocess.run([sys.executable, str(Path(__file__).with_name('report_paired_versions.py')),
                str(a.out / 'paired.tsv'), '--out', str(a.out / 'summary.json')], check=True)
(a.out / 'selection.json').write_text(json.dumps({'inputs': sorted(inputs),
    'samples': 15, 'batch_ms': 50, 'selection': 'all flagged inputs plus nine historical outliers'},
    indent=2) + '\n')
