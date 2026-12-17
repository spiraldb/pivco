#!/usr/bin/env python3
"""Generate cdf_layout.json: offsets (in uint16 units) and dims of every CDF array field in
dav1d's CdfContext. Parses src/cdf.h for field declarations, then compiles a small C program
against the dav1d tree to evaluate offsetof() and the dimension expressions.
usage: gen_cdf_layout.py <dav1d_src> <dav1d_build_dir> <out.json>"""
import json, os, re, subprocess, sys, tempfile
src, bld, out = sys.argv[1:4]
txt = open(os.path.join(src, 'src/cdf.h')).read()
structs = {}
for m in re.finditer(r'typedef struct (\w+) \{(.*?)\} \1;', txt, re.S):
    fields = []
    for line in m.group(2).split('\n'):
        line = line.split('//')[0].split('/*')[0] if '/*5*/' not in line else line.replace('/*5*/', '')
        a = re.search(r'ALIGN\(uint16_t (\w+)((?:\[[^\]]+\])+),', line)
        if a:
            fields.append(('arr', a.group(1), re.findall(r'\[([^\]]+)\]', a.group(2))))
            continue
        b = re.search(r'^\s*(\w+) (\w+)(\[\d+\])?;', line)
        if b and b.group(1) in structs:
            fields.append(('sub', b.group(2), b.group(1), b.group(3)))
    structs[m.group(1)] = fields
entries = []  # (path_c, name, dims)
def walk(sname, cpath, npath):
    for f in structs[sname]:
        if f[0] == 'arr':
            entries.append((cpath + f[1], npath + f[1], f[2]))
        else:
            _, nm, st, arr = f
            if arr:
                for i in range(int(arr[1:-1])):
                    walk(st, f'{cpath}{nm}[{i}].', f'{npath}{nm}[{i}].')
            else:
                walk(st, f'{cpath}{nm}.', f'{npath}{nm}.')
walk('CdfContext', '', '')
c = ['#include "config.h"', '#include <stdio.h>', '#include <stddef.h>', '#include "src/cdf.h"',
     'int main(void){', 'printf("{\\"sizeof_u16\\":%d,\\"fields\\":[\\n", (int)(sizeof(CdfContext)/2));']
for i, (cp, nm, dims) in enumerate(entries):
    dfmt = ','.join(['%d'] * len(dims))
    dargs = ','.join(f'(int)({d})' for d in dims)
    sep = ',' if i + 1 < len(entries) else ''
    c.append(f'printf("{{\\"name\\":\\"{nm}\\",\\"off\\":%d,\\"dims\\":[{dfmt}]}}{sep}\\n",'
             f'(int)(offsetof(CdfContext,{cp})/2),{dargs});')
c += ['printf("]}\\n");', 'return 0;}']
with tempfile.TemporaryDirectory() as td:
    open(f'{td}/l.c', 'w').write('\n'.join(c))
    subprocess.check_call(['cc', '-std=gnu99', f'-I{bld}', f'-I{src}', f'-I{src}/include',
                           f'-I{bld}/include', f'-I{bld}/include/dav1d', f'-I{src}/include/dav1d',
                           f'{td}/l.c', '-o', f'{td}/l'])
    j = json.loads(subprocess.check_output([f'{td}/l']))
json.dump(j, open(out, 'w'), indent=0)
print(len(j['fields']), 'fields,', j['sizeof_u16'], 'u16')
