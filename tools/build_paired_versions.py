#!/usr/bin/env python3
"""Link unchanged base/head codec sources under distinct names for paired timing."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--base-source', required=True, type=Path)
p.add_argument('--head-source', required=True, type=Path)
p.add_argument('--out', required=True, type=Path)
p.add_argument('--base-id')
p.add_argument('--head-id')
a = p.parse_args()
assert not a.out.exists(), 'Use a fresh build directory'
a.out.mkdir(parents=True)
target = (a.out / 'target').resolve()
metadata = {'rustflags': os.environ.get('RUSTFLAGS', ''), 'versions': {},
            'rustc': subprocess.check_output(['rustc','--version'],text=True).strip(),
            'cargo': subprocess.check_output(['cargo','--version'],text=True).strip(),
            'driver_sha256': hashlib.sha256(Path(__file__).with_name('paired_versions.rs').read_bytes()).hexdigest()}
libraries = {}
dependency_paths = set()
for side in ['base', 'head']:
    source = getattr(a, side+'_source').resolve()
    alias = 'pivco_'+side
    dest = a.out / alias
    dest.mkdir()
    shutil.copytree(source / 'src', dest / 'src')
    shutil.copyfile(source / 'Cargo.lock', dest / 'Cargo.lock')
    manifest = (source / 'Cargo.toml').read_text()
    manifest = manifest.replace('name = "pivco"', f'name = "{alias}"', 1)
    manifest = re.sub(r'(?ms)^\[dev-dependencies\]\n.*?(?=^\[|\Z)', '', manifest)
    manifest = re.sub(r'(?ms)^\[\[bench\]\]\n.*?(?=^\[|\Z)', '', manifest)
    manifest = re.sub(r'(?ms)^\[workspace\]\n.*?(?=^\[|\Z)', '', manifest)
    manifest += '\n[workspace]\n'
    (dest / 'Cargo.toml').write_text(manifest)
    digest = hashlib.sha256()
    for path in sorted((dest / 'src').rglob('*.rs')):
        digest.update(path.relative_to(dest).as_posix().encode())
        digest.update(path.read_bytes())
        assert path.read_bytes() == (source / path.relative_to(dest)).read_bytes()
    command = ['cargo', 'build', '--offline', '--release', '--lib', '--manifest-path',
               str((dest / 'Cargo.toml').resolve()), '--target-dir', str(target),
               '--message-format=json-render-diagnostics']
    run = subprocess.run(command, text=True, capture_output=True)
    (a.out / f'{side}-build.log').write_text(run.stdout+run.stderr)
    if run.returncode:
        raise RuntimeError(run.stderr+'\n'+run.stdout[-4000:])
    for line in run.stdout.splitlines():
        if not line.startswith('{'):
            continue
        event = json.loads(line)
        for filename in event.get('filenames', []):
            path = Path(filename)
            if path.suffix == '.rlib':
                dependency_paths.add(path.parent)
                if event['target']['name'] == alias:
                    libraries[alias] = path
    metadata['versions'][side] = {'source_sha256': digest.hexdigest(), 'alias': alias,
                                 'revision': getattr(a, side+'_id'),
                                 'source': str(source), 'build_command': command}
assert len(libraries) == 2
metadata['identical_sources'] = (
    metadata['versions']['base']['source_sha256']
    == metadata['versions']['head']['source_sha256']
)
binary = (a.out / 'paired_versions').resolve()
command = ['rustc', '--edition=2024', '-O', '--crate-name', 'pivco_compare_versions',
           *shlex.split(os.environ.get('RUSTFLAGS', '')),
           str(Path(__file__).with_name('paired_versions.rs').resolve()), '-o', str(binary)]
for alias, path in libraries.items():
    command += ['--extern', f'{alias}={path}']
for path in sorted(dependency_paths):
    command += ['-L', f'dependency={path}']
subprocess.run(command, check=True)
metadata['binary_sha256'] = hashlib.sha256(binary.read_bytes()).hexdigest()
metadata['link_command'] = command
(a.out / 'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
print(json.dumps({'binary': str(binary), **metadata}))
