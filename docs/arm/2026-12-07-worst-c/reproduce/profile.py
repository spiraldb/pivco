from pathlib import Path
import subprocess,hashlib,json,re
D=Path('/tmp/pivco-worst');R=D/'results';W=Path('/home/ec2-user/pivco');FG=Path('/home/ec2-user/pivco-arm-results/FlameGraph');P=D/'profiles';P.mkdir(exist_ok=True)
perf=['perf','--buildid-dir','/dev/shm/pivco-worst-buildids'];manifest=[]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for name in ['control','final']:
 binary=D/'bin'/f'{name}-neon';subprocess.run(perf+['buildid-cache','-a',str(binary)],check=True)
 for inp,mode,op,iters in [('silesia.sao','pha-exact','encode',300),('hits.Title','ph','decode',2000)]:
  stem=f'{name}-{inp}-{mode}-{op}';raw=P/(stem+'.data')
  with (P/(stem+'.log')).open('w')as f:
   subprocess.run(perf+['record','-F','499','-g','--call-graph','fp','-e','cycles:u','-o',str(raw),'--','taskset','-c','4',str(binary),str(W/'.bench-data/bytes'/inp),mode,op,str(iters)],stdout=f,stderr=f,check=True)
  with (P/(stem+'.script')).open('w')as f:subprocess.run(perf+['script','-i',str(raw)],stdout=f,stderr=subprocess.DEVNULL,check=True)
  with (P/(stem+'.script')).open()as f,(P/(stem+'.folded')).open('w')as g:subprocess.run([str(FG/'stackcollapse-perf.pl')],stdin=f,stdout=g,check=True)
  with (P/(stem+'.folded')).open()as f,(P/(stem+'.svg')).open('w')as g:subprocess.run([str(FG/'flamegraph.pl'),'--title',stem],stdin=f,stdout=g,check=True)
  with (P/(stem+'-hotspots.txt')).open('w')as f:subprocess.run(perf+['report','--stdio','--no-children','--sort','symbol','-i',str(raw)],stdout=f,stderr=subprocess.DEVNULL,check=True)
  manifest.append(dict(name=name,input=inp,mode=mode,operation=op,iterations=iters,binary_sha256=sha(binary),data_sha256=sha(raw)))
 asm=subprocess.check_output(['objdump','-Cd',str(binary)],text=True)
 blocks=re.split(r'\n(?=[0-9a-f]+ <)',asm)
 chosen=[b for b in blocks if any(n in b.split('\n')[0]for n in ['dp_sweep_row_wide_neon','dp_sweep_row_neon_general','solve_slot_dp_inner'])]
 (P/f'{name}-dp.asm').write_text('\n'.join(chosen))
 manifest[-1]['elf_size']=subprocess.check_output(['size',str(binary)],text=True)
(P/'manifest.json').write_text(json.dumps(manifest,indent=2))
