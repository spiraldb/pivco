#!/usr/bin/env python3
"""Sample both unchanged codecs in the same executable and physical buffers."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--binary', required=True, type=Path)
p.add_argument('--data', required=True, type=Path)
p.add_argument('--perf', required=True, type=Path)
p.add_argument('--out', required=True, type=Path)
a = p.parse_args()
assert not a.out.exists(), 'Use a fresh output directory'
a.out.mkdir(parents=True)
binary = a.binary.resolve()
shutil.copy2(binary, a.out / 'paired_versions')
(a.out / 'metadata.json').write_text(json.dumps({
    'binary_sha256': hashlib.sha256(binary.read_bytes()).hexdigest(),
    'perf': subprocess.check_output([str(a.perf), '--version'], text=True).strip(),
    'event': 'cpu-clock:u', 'frequency': 997, 'samples': 5, 'batch_ms': 300,
    'scope': 'same uninstrumented full-sweep executable; profiles are not headline timings',
}, indent=2) + '\n')
for corpus, mode in [('hits.AdvEngineID.u8', 'ph-sampled'),
                     ('hits.MobilePhoneModel', 'shallow-d3'),
                     ('hits.CounterID.u8', 'shallow-d0'),
                     ('hits.IsRefresh.u8', 'shallow-d3'),
                     ('hits.Robotness.u8', 'shallow-d3'),
                     ('hits.MobilePhoneModel', 'shallow-d1')]:
    stem = a.out / f'{corpus}-{mode}'
    env = os.environ | {'PIVCO_VS_C_INPUTS': corpus, 'PIVCO_VS_C_MODES': mode,
                        'PIVCO_VS_C_SAMPLES': '5', 'PIVCO_VS_C_BATCH_MS': '300',
                        'PIVCO_PAIRED_RAW': '1'}
    with Path(str(stem)+'.tsv').open('w') as table, Path(str(stem)+'.raw').open('w') as raw:
        subprocess.run([str(a.perf), 'record', '-q', '-e', 'cpu-clock:u', '-F', '997',
                        '-o', str(stem)+'.data', '--', str(binary), str(a.data.resolve())],
                       env=env, stdout=table, stderr=raw, check=True)
    report = subprocess.check_output([str(a.perf), 'report', '--stdio', '--no-children',
        '--call-graph', 'none', '--sort', 'symbol', '--percent-limit', '0.2',
        '-i', str(stem)+'.data'], text=True)
    Path(str(stem)+'.txt').write_text(report)
    print(corpus, mode)
    print('\n'.join(report.splitlines()[:65]), flush=True)
with (a.out / 'symbols.txt').open('w') as symbols:
    subprocess.run(['nm', '-C', '--print-size', str(binary)], stdout=symbols, check=True)
