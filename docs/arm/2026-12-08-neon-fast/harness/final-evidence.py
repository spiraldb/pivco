from pathlib import Path
import subprocess,os,json,hashlib
D=Path('/dev/shm/pivco-neon-target');W=Path('/home/ec2-user/pivco');F=Path('/home/ec2-user/pivco-arm-results/FlameGraph');O=W/'docs/arm/2026-12-08-neon-fast';O.mkdir(parents=True,exist_ok=True)
subprocess.run(['python3',str(D/'run.py'),'run','major12','all'],env=os.environ|{'SAMPLES':'21'},check=True)
subprocess.run(['python3',str(D/'fast.py'),'run','major12','options'],env=os.environ|{'SAMPLES':'21','VARIANT':'sve2'},check=True)
jobs=[('scalar-dp','major12-nodense','ref.cat-wiki.html','fast-ph','encode',3000),('simd-dp','major12','ref.cat-wiki.html','fast-ph','encode',3000),('old-rans','major12-norans','hits.SearchEngineID.u8','fast-pha','decode',30000),('new-rans','major12','hits.SearchEngineID.u8','fast-pha','decode',30000),('four-stripe','final-v2','hits.Robotness.u8','fast-ph','encode',10000),('eight-stripe','major12','hits.Robotness.u8','fast-ph','encode',10000)]
for label,name,file,mode,direction,n in jobs:
 cmd=['taskset','-c','4',str(D/'bin'/f'{name}-neon'),str(W/'.bench-data/bytes'/file),mode,direction,str(n)]
 stream=D/(label+'.pivco')
 subprocess.run(['perf','stat','-r','5','-x','\t','-e','cycles,instructions','-o',str(D/'results'/f'component-{label}.tsv'),'--',*cmd],env=os.environ|{'STREAM':str(stream)},check=True)
 print(label,'counters',flush=True)
 if label in ['scalar-dp','simd-dp','old-rans','new-rans']:
  data=D/'results'/f'{label}.data';subprocess.run(['perf','record','-F','999','-g','-o',str(data),'--',*cmd],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
  script=subprocess.check_output(['perf','script','-i',str(data)],stderr=subprocess.DEVNULL)
  stacks=subprocess.check_output([str(F/'stackcollapse-perf.pl')],input=script)
  svg=subprocess.check_output([str(F/'flamegraph.pl'),'--title',label],input=stacks)
  (O/f'{label}.svg').write_bytes(svg)
  (O/f'{label}-hotspots.txt').write_bytes(subprocess.check_output(['perf','report','--stdio','--no-children','--call-graph','none','--percent-limit','1','-i',str(data)],stderr=subprocess.DEVNULL))
for before,after in [('scalar-dp','simd-dp'),('old-rans','new-rans'),('four-stripe','eight-stripe')]:assert (D/(before+'.pivco')).read_bytes()==(D/(after+'.pivco')).read_bytes()
for name,label in [('major12-norans','old'),('major12','new')]:
 binary=D/'bin'/f'{name}-neon';nm=subprocess.check_output(['nm','-S','-C',str(binary)],text=True)
 for line in nm.splitlines():
  if 'decode_byte_rans_neon' in line or 'shallow_cost_row_neon' in line:
   addr,size,kind,symbol=line.split(maxsplit=3);out=subprocess.check_output(['objdump','-d','-C','--start-address='+hex(int(addr,16)),'--stop-address='+hex(int(addr,16)+int(size,16)),str(binary)])
   (O/f'{label}-{symbol.split("::")[-1]}.asm').write_bytes(out)
# Final stream compatibility and identities.
manifest={}
for p in sorted((D/'saved-streams').glob('*.pivco')):
 for reader in ['reader59','develop850']:
  subprocess.run(['taskset','-c','8',str(D/'bin'/f'{reader}-neon'),str(W/'.bench-data/bytes'/p.name.rsplit('--',1)[0]),'ph'],env=os.environ|{'DECODE_STREAM':str(p)},check=True,stdout=subprocess.DEVNULL)
 manifest[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
(D/'results/old-readers.json').write_text(json.dumps({'writer':'major12','streams':len(manifest),'readers':['59a0cf5','850da03'],'result':'all decoded to input bytes','sha256':manifest},indent=2))
base=json.loads((D/'results/develop850-neon-all-1.streams.json').read_text());ours=json.loads((D/'results/major12-neon-all-1.streams.json').read_text());assert base==ours
neon=json.loads((D/'results/major12-neon-options-1.streams.json').read_text());sve=json.loads((D/'results/major12-sve2-options-1.streams.json').read_text());assert neon==sve
(D/'evidence.done').write_text('all streams and counter-ablation stream pairs verified\n')
print('evidence complete',flush=True)
