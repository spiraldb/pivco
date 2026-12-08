#!/usr/bin/env python3
"""Prepare the locally tested four-group variant in an isolated CI checkout."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('checkout', type=Path)
a = p.parse_args()
path = a.checkout / 'src/simd/x86.rs'
source = path.read_text()
start = source.index('/// AVX2 PSHUFB-complement')
end = source.index('    while idx + 32 <= k', start)
block = source[start:end]
assert all(f'let out{g} = group32!({g});' in block for g in range(8))
assert 'idx + 256 <= k && lc + 256 <= l_len && rc + 256 <= r_len' in block
block = block.replace('eight 32-byte groups', 'four 32-byte groups')
block = block.replace('idx + 256 <= k && lc + 256 <= l_len && rc + 256 <= r_len',
                      'idx + 128 <= k && lc + 128 <= l_len && rc + 128 <= r_len')
block = block.replace('idx += 256;', 'idx += 128;')
for g in range(4, 8):
    block = block.replace(f'            let out{g} = group32!({g});\n', '')
    block = block.replace(f'            _mm256_storeu_si256(out_ptr.add(idx + {32*g}).cast(), out{g});\n', '')
path.write_text(source[:start]+block+source[end:])
print(json.dumps({'base_commit': subprocess.check_output(['git','-C',str(a.checkout),'rev-parse','HEAD'],text=True).strip(),
                  'original_x86_sha256': hashlib.sha256(source.encode()).hexdigest(),
                  'variant_x86_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}))
