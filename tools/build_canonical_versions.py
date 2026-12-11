#!/usr/bin/env python3
"""Build unchanged E2E benchmark drivers and codec revisions at one canonical path."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--base-source', required=True, type=Path)
p.add_argument('--head-source', required=True, type=Path)
p.add_argument('--base-id', required=True)
p.add_argument('--head-id', required=True)
p.add_argument('--out', required=True, type=Path)
a = p.parse_args()
a.out = a.out.resolve()
assert not a.out.exists(), 'Use a fresh build directory'
a.out.mkdir(parents=True)
slot = a.out / 'source'
target = a.out / 'target'
examples = ['bench_all', 'vs_c']
drivers = {name: (a.head_source/'pivco-bench/examples'/f'{name}.rs').read_bytes()
           for name in examples}
metadata = {'versions': {}, 'rustflags': os.environ.get('RUSTFLAGS', ''),
            'rustc': subprocess.check_output(['rustc', '--version'], text=True).strip(),
            'cargo': subprocess.check_output(['cargo', '--version'], text=True).strip(),
            'driver_sha256': {k: hashlib.sha256(v).hexdigest() for k,v in drivers.items()},
            'benchmark_environment': {k: os.environ[k] for k in [
                'PIVCO_BENCH_DATA', 'PIVCO_BENCH_INPUTS', 'PIVCO_BENCH_MAX_BYTES',
                'PIVCO_BENCH_MAX_ROWS', 'PIVCO_BENCH_ALL_SAMPLES', 'PIVCO_BENCH_ALL_BATCH_MS',
                'PIVCO_VS_C_SAMPLES', 'PIVCO_VS_C_BATCH_MS', 'PIVCO_PRIMS', 'BENCH_MAX_CPUS'
            ] if k in os.environ}}
for side in ['base', 'head']:
    source = getattr(a, side+'_source').resolve()
    if slot.exists():
        shutil.rmtree(slot)
    shutil.copytree(source, slot, ignore=shutil.ignore_patterns('.git', 'target', '.bench-data'))
    for name, contents in drivers.items():
        (slot/'pivco-bench/examples'/f'{name}.rs').write_bytes(contents)
    # Archive/copy mtimes can precede the previous Cargo fingerprint even when contents
    # changed. Touch every copied file so the second revision is always rechecked.
    for path in slot.rglob('*'):
        if path.is_file():
            path.touch()
    command = ['cargo', 'build', '--offline', '--locked', '--release', '-p', 'pivco-bench',
               '--example', 'bench_all', '--example', 'vs_c', '--manifest-path',
               str(slot/'Cargo.toml'), '--target-dir', str(target)]
    with (a.out/f'{side}-build.log').open('w') as log:
        subprocess.run(command, cwd=slot, check=True, stdout=log, stderr=subprocess.STDOUT)
    digest = hashlib.sha256()
    paths = sorted([*(p for p in (slot/'src').rglob('*') if p.is_file()),
                    *(p for p in (slot/'pivco-bench/src').rglob('*') if p.is_file()),
                    *(p for p in (slot/'.cargo').rglob('*') if p.is_file()),
                    *(p for p in [slot/'README.md',slot/'pivco-bench/README.md'] if p.is_file()),
                    slot/'Cargo.toml', slot/'Cargo.lock', slot/'pivco-bench/Cargo.toml',
                    slot/'pivco-bench/build.rs',
                    *(slot/'pivco-bench/examples'/f'{name}.rs' for name in examples)])
    for path in paths:
        digest.update(path.relative_to(slot).as_posix().encode())
        digest.update(path.read_bytes())
    record = {'revision': getattr(a, side+'_id'), 'source_sha256': digest.hexdigest(),
              'build_command': command, 'build_cwd': str(slot), 'binaries': {}}
    output = a.out/side
    output.mkdir()
    for name in examples:
        executable = output/name
        shutil.copy2(target/'release/examples'/name, executable)
        record['binaries'][name] = hashlib.sha256(executable.read_bytes()).hexdigest()
    metadata['versions'][side] = record
base, head = metadata['versions']['base'], metadata['versions']['head']
metadata['identical_sources'] = base['source_sha256'] == head['source_sha256']
metadata['identical_binaries'] = base['binaries'] == head['binaries']
(a.out/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
if metadata['identical_sources'] and not metadata['identical_binaries']:
    raise SystemExit('Identical sources produced different canonical executables')
print(json.dumps(metadata, indent=2))
