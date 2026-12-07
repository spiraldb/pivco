from pathlib import Path
import json,subprocess,csv,math,hashlib,statistics as st,gzip,re
if not Path('/tmp/pivco-final/paired/summary.json').exists():subprocess.run(['python3','/tmp/pivco-next/paired.py'],check=True)
if not Path('/tmp/pivco-next/small/summary.json').exists():subprocess.run(['python3','/tmp/pivco-next/small.py'],check=True)
if not Path('/tmp/pivco-next/small/pmu.json').exists():subprocess.run(['python3','/tmp/pivco-next/small-prof.py'],check=True)
L=Path('/tmp/pivco-next');D=L/'profiles';D.mkdir(exist_ok=True);R=Path('/home/ec2-user/pivco-arm-results/goal4x');FG=R.parent/'FlameGraph';cache=L/'perf-buildids';perf=['perf','--buildid-dir',str(cache)]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
state={'method':'CPU4; fixed identical calls per paired input/op/build; three counter repetitions in alternating source order, user-space events in two-event groups. Process totals include one-time encode/decode correctness setup. Flame samples are diagnostic, not timing ratios.','records':[],'flames':[],'builds':[]}
if (D/'manifest.json').exists():state=json.loads((D/'manifest.json').read_text())
points={}
for root in [L,Path('/tmp/pivco-storage'),Path('/tmp/pivco-final')]:
 m=json.loads((root/'manifest.json').read_text())
 for run in m['runs']:
  if run['phase']!='run':continue
  for x in csv.DictReader(open(run['file']),delimiter='\t'):
   if x['choice']=='exact':points[(run['id'],run['variant'],x['input'],x['mode'])]=x
bins={b['id']+'-'+b['variant']:b for root in [L,Path('/tmp/pivco-storage'),Path('/tmp/pivco-final')]for b in json.loads((root/'manifest.json').read_text())['builds']}
def save():(D/'manifest.json').write_text(json.dumps(state,indent=2)+'\n')
cases=[('silesia.x-ray','ph','encode',['control','radix','storage','final'],True),('silesia.sao','pha','encode',['control','radix','storage','final'],False),('hits.MobilePhoneModel','pha','decode',['control','fusion','storage','final'],True),('silesia.dickens','pha','decode',['control','fusion','final'],False),('hits.AdvEngineID.u8','pha','decode',['control','fusion','final'],False)]
for variant in ['neon','sve2']:
 for inp,mode,op,ids,flames in cases:
  ns=float(points[('control',variant,inp,mode)][op+'_ns']);calls=max(100,math.ceil(150_000_000/ns))
  for ident in ids:
   b=bins[ident+'-'+variant];binary=Path(b['binary']);assert sha(binary)==b['binary_sha256']
   if not any(x['binary']==str(binary)for x in state['builds']):
    subprocess.run(perf+['buildid-cache','-a',str(binary)],check=True)
    state['builds'].append({'binary':str(binary),'sha256':sha(binary)})
  for group,events in [('main','cycles:u,instructions:u'),('branch','branches:u,branch-misses:u'),('l1','L1-dcache-loads:u,L1-dcache-load-misses:u')]:
   for repeat in range(3):
    for ident in (ids if repeat%2==0 else ids[::-1]):
     b=bins[ident+'-'+variant];stem=f'{ident}-{variant}-{inp}-{mode}-{op}-{group}-{repeat+1}';cmd=['taskset','-c','4',b['binary'],'--profile',str(R/'pr-inputs'/inp),mode,'exact',op,str(calls)]
     if any(r['stem']==stem for r in state['records']):continue
     with (D/(stem+'.log')).open('w')as f:subprocess.run(perf+['stat','-x',',','-o',str(D/(stem+'.csv')),'-e',events,'--',*cmd],stdout=f,stderr=f,check=True)
     counts={}
     for row in csv.reader((D/(stem+'.csv')).open()):
      if len(row)>5 and row[2].removesuffix(':u')in[e.removesuffix(':u')for e in events.split(',')]:
       assert float(row[4])>=99.9,row;counts[row[2]]={'count':float(row[0]),'running_percent':float(row[4])}
     assert len(counts)==2,(stem,counts)
     state['records'].append(dict(id=ident,variant=variant,input=inp,mode=mode,op=op,group=group,repeat=repeat+1,calls=calls,counts=counts,stem=stem));save()
  if flames:
   for ident in ids:
    b=bins[ident+'-'+variant];stem=f'{ident}-{variant}-{inp}-{mode}-{op}-flame';fc=max(100,math.ceil(1_000_000_000/float(points[(ident,variant,inp,mode)][op+'_ns'])))
    cmd=['taskset','-c','4',b['binary'],'--profile',str(R/'pr-inputs'/inp),mode,'exact',op,str(fc)]
    with (D/(stem+'.log')).open('w')as f:subprocess.run(perf+['record','-F','499','-g','--call-graph','fp','-e','cycles:u','-o',str(D/(stem+'.data')),'--',*cmd],stdout=f,stderr=f,check=True)
    bid=subprocess.check_output(perf+['buildid-list','-i',str(D/(stem+'.data'))],text=True);assert b['binary']in bid
    with (D/(stem+'.script')).open('w')as f:subprocess.run(perf+['script','-i',str(D/(stem+'.data'))],stdout=f,stderr=subprocess.DEVNULL,check=True)
    with (D/(stem+'.script')).open()as f,(D/(stem+'.folded')).open('w')as g:subprocess.run([str(FG/'stackcollapse-perf.pl')],stdin=f,stdout=g,check=True)
    with (D/(stem+'.folded')).open()as f,(D/(stem+'.svg')).open('w')as g:subprocess.run([str(FG/'flamegraph.pl'),'--title',stem],stdin=f,stdout=g,check=True)
    with (D/(stem+'-hotspots.txt')).open('w')as f:subprocess.run(perf+['report','--stdio','--no-children','--sort','symbol','-i',str(D/(stem+'.data'))],stdout=f,stderr=subprocess.DEVNULL,check=True)
    state['flames'].append(dict(id=ident,variant=variant,input=inp,mode=mode,op=op,calls=fc,stem=stem,binary_sha256=b['binary_sha256'],data_sha256=sha(D/(stem+'.data')),build_ids=bid));save()
  print(variant,inp,op,'complete',flush=True)
for name,b in bins.items():
 if b['variant'] not in ['neon','sve2']:continue
 if b['id'] not in ['control','radix','fusion','storage','final']:continue
 asm=subprocess.check_output(['objdump','-Cd',b['binary']])
 with gzip.open(D/(name+'.asm.gz'),'wb')as f:f.write(asm)
state['artifacts']={p.name:sha(p)for p in D.iterdir()if p.name!='manifest.json'};save()
