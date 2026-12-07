from pathlib import Path
import csv,subprocess,math,statistics,json
D=Path('/tmp/pivco-worst');R=D/'results';W=Path('/home/ec2-user/pivco')
summary={}
for variant in ['neon','sve2']:
 rows={n:[{(r['input'],r['mode']):r for r in csv.DictReader((R/f'{n}-{variant}-all-{i}.tsv').open(),delimiter='\t')} for i in [1,2]] for n in ['control','final']}
 median=lambda n,key,op:statistics.median(float(t[key][f'ours_{op}_ns']) for t in rows[n])
 cases={(f,m,'encode') for f,m in [('silesia.sao','pha-exact'),('silesia.x-ray','pha-exact'),('ref.cat-wiki.html','pha-exact'),('silesia.x-ray','pha-auto')]}
 for k in rows['control'][0]:
  for op in ['encode','decode']:
   if median('final',k,op)>1.05*median('control',k,op):cases.add((*k,op))
 for f,m,op in sorted(cases):
  iters=max(10,math.ceil(1.5e9/median('control',(f,m),op)))
  names=['control','dp8','final'] if variant=='neon' and m=='pha-exact' and op=='encode' else ['control','final']
  case=f'{variant}-{f}-{m}-{op}';out={n:[]for n in names}
  for rep in range(3):
   for name in (names if rep%2==0 else names[::-1]):
    dest=R/f'paired-{case}-{name}-{rep}.csv'
    cmd=['perf','stat','-x,','-e','cycles:u,instructions:u','-o',str(dest),'--','taskset','-c','4',str(D/'bin'/f'{name}-{variant}'),str(W/'.bench-data/bytes'/f),m,op,str(iters)]
    subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    vals={}
    for r in csv.reader(dest.open()):
     if len(r)>2 and r[0] and not r[0].startswith('#'):
      try:vals[r[2].removesuffix(':u')]=float(r[0]);assert len(r)<5 or float(r[4])>=99.9,r
      except ValueError:pass
    out[name].append(vals)
  stats={n:{event:statistics.median(s[event] for s in out[n]) for event in out[n][0]}for n in names}
  ratios={n:{e:stats['control'][e]/stats[n][e] for e in stats[n] if stats[n][e]}for n in names if n!='control'}
  summary[case]={'iterations':iters,'raw':out,'medians':stats,'control_over_candidate':ratios}
  (R/'paired-summary.json').write_text(json.dumps(summary,indent=2))
  print(case, json.dumps(ratios),flush=True)
