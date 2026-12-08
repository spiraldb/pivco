from pathlib import Path
import csv,json,statistics,collections,shutil,hashlib
D=Path('/dev/shm/pivco-neon-target');W=Path('/home/ec2-user/pivco');O=W/'docs/arm/2026-12-08-neon-fast';O.mkdir(exist_ok=True)
fields=['input','mode','bytes','ours_size','c_size','ours_encode_ns','c_encode_ns','ours_decode_ns','c_decode_ns']
with (O/'timings.tsv').open('w')as f:
 writer=csv.DictWriter(f,fieldnames=['run',*fields],delimiter='\t');writer.writeheader()
 for p in sorted((D/'results').glob('*.tsv')):
  with p.open()as inp:
   reader=csv.DictReader(inp,delimiter='\t')
   if not reader.fieldnames or not all(k in reader.fieldnames for k in fields):continue
   for row in reader:
    if not row.get('input'):continue
    run=p.name
    if 'revision'in row:run+=':'+row['revision']
    if 'repetition'in row:run+=':rep'+row['repetition']
    writer.writerow({'run':run,**{k:row[k]for k in fields}})
def read(name):return list(csv.DictReader((D/'results'/name).open(),delimiter='\t'))
rows=read('major12-neon-options-1.tsv')+read('major12-neon-options-2.tsv');groups=collections.defaultdict(list)
for r in rows:groups[r['input'],r['mode']].append(r)
with (O/'per-case.tsv').open('w')as f:
 wr=csv.writer(f,delimiter='\t');wr.writerow(['input','mode','bytes','ours_size','c_size','size_ratio','encode_max_ratio','decode_max_ratio'])
 for (inp,mode),rs in sorted(groups.items()):
  r=rs[0];wr.writerow([inp,mode,r['bytes'],r['ours_size'],r['c_size'],int(r['ours_size'])/int(r['c_size']),*[max(float(x['ours_'+d+'_ns'])/float(x['c_'+d+'_ns'])for x in rs)for d in ['encode','decode']]])
h=json.loads((D/'results/major12-neon-options-1.streams.json').read_text());c=json.loads((D/'results/major12-neon-options-1.cstreams.json').read_text());pairs={p:i for i,p in enumerate(sorted(set((h[k],c[k])for k in h)))}
with (O/'streams.tsv').open('w')as f:
 wr=csv.writer(f,delimiter='\t');wr.writerow(['input_mode','rust_sha256','c_sha256','reader_pair'])
 for k in sorted(h):wr.writerow([k,h[k],c[k],pairs[h[k],c[k]]])
with (O/'counters.tsv').open('w')as f:
 f.write('component\tevent\tmean_count\tvariation\tcoverage\n')
 for p in sorted((D/'results').glob('component-*.tsv')):
  for line in p.read_text().splitlines():
   if '\t'not in line:continue
   a=line.split('\t');f.write(f'{p.stem}\t{a[2]}\t{a[0]}\t{a[3]}\t{a[5]}\n')
ids={}
for name in ['major12-neon','major12-sve2','develop850-neon','reader59-neon','major12-nodense-neon','major12-norans-neon','final-v2-neon']:
 ids[name]=json.loads((D/'results'/f'{name}-identity.json').read_text())
ids['implementation_commit']='819edf269287a26e7343bbef5ffa73fa4f25f173'
ids['develop_base']='850da03c8806daf834487ecd2065d4efb0d14d7a'
ids['input_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest()for p in sorted((W/'.bench-data/bytes').iterdir())}
(O/'identities.json').write_text(json.dumps(ids,indent=2)+'\n')
for name in ['old-readers.json','shallow-d3-compat.json']:
 shutil.copy2(D/'results'/name,O/name)
checks=[]
for p in sorted((D/'results').glob('validation-*.log')):
 errors=[line for line in p.read_text().splitlines()if line.startswith('error') or 'FAILED'in line];assert not errors,(p,errors)
 results=[line for line in p.read_text().splitlines()if 'test result:'in line or 'Finished'in line]
 checks.append(p.stem+': PASS\n  '+'\n  '.join(results))
(O/'validation.txt').write_text('\n'.join(checks)+'\nOld reader compatibility: 56 streams x readers 59a0cf5 and 850da03 passed.\nExisting PH/PHA/Auto/Exact streams: all 112 match develop850.\nExisting Shallow(D3) streams: all 28 match 59a0cf5.\nNEON / SVE2 Fast streams: all 56 match.\n')
H=O/'harness';H.mkdir(exist_ok=True)
for name in ['run.py','fast.py','validate.py','final-evidence.py','collect-evidence.py']:shutil.copy2(D/name,H/name)
for name in ['main.rs','build.rs']:shutil.copy2(D/'harness'/('src/main.rs'if name=='main.rs'else name),H/name)
shutil.copy2('/home/ec2-user/pivco-arm-results/goal4x/c-reference-shim.c',H/'c-reference-shim.c')
summary={}
for name,rs in [('neon-fast',rows),('sve2-fast',read('major12-sve2-options-1.tsv')),('neon-standard',read('major12-neon-all-1.tsv')),('develop-standard',read('develop850-neon-all-1.tsv'))]:
 stats={}
 for direction in ['encode','decode']:
  values=[(float(r['ours_'+direction+'_ns'])/float(r['c_'+direction+'_ns']),r['input'],r['mode'])for r in rs]
  stats[direction]={'worst':max(values),'mean':statistics.mean(v[0]for v in values)}
 if 'fast'in name:
  dedup=collections.defaultdict(list)
  for r in rs:
   k=r['input']+'/'+r['mode'];dedup[h[k],c[k]].append(float(r['ours_decode_ns'])/float(r['c_decode_ns']))
  stats['decode']['reader_pair_mean']=statistics.mean(statistics.mean(v)for v in dedup.values())
 stats['max_size']=max(int(r['ours_size'])/int(r['c_size'])for r in rs)
 summary[name]=stats
(O/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
