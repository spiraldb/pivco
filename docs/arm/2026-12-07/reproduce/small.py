from pathlib import Path
import json,subprocess,csv,hashlib,shutil,statistics as st,math,collections
L=Path('/tmp/pivco-next/small');L.mkdir(exist_ok=True);I=L/'inputs';I.mkdir(exist_ok=True);R=Path('/home/ec2-user/pivco-arm-results/goal4x/pr-inputs');sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for name in ['silesia.mozilla','silesia.x-ray','silesia.dickens','hits.CounterID.u8','hits.AdvEngineID.u8']:(I/name).write_bytes((R/name).read_bytes()[:1024])
state={'scope':'1KiB prefixes, all existing options, separate storage trial versus rebased control; two opposite input/option/build orders, CPU4. Local-only construction-overhead experiment, no CI case added.','inputs':{p.name:{'bytes':p.stat().st_size,'sha256':sha(p)}for p in I.iterdir()},'runs':[]}
builds=[b for root in ['/tmp/pivco-next','/tmp/pivco-storage']for b in json.loads(Path(root+'/manifest.json').read_text())['builds']if b['id']in['control','storage']]
for rep in [1,2]:
 for b in builds if rep==1 else builds[::-1]:
  stem=f"{b['id']}-{b['variant']}-{rep}";streams=L/'streams';streams.mkdir(exist_ok=True);out=L/(stem+'.tsv');log=L/(stem+'.log')
  with out.open('w')as f,log.open('w')as g:subprocess.run(['taskset','-c','4',b['binary'],str(I),str(streams),*(['reverse']if rep==2 else[])],stdout=f,stderr=g,check=True)
  rows=list(csv.DictReader(out.open(),delimiter='\t'));assert len(rows)==570
  hashes={str(p.relative_to(streams)):sha(p)for p in streams.rglob('*.pivco')};state['runs'].append(dict(id=b['id'],variant=b['variant'],repeat=rep,file=str(out),sha256=sha(out),binary_sha256=b['binary_sha256'],streams=hashes));(L/'manifest.json').write_text(json.dumps(state,indent=2)+'\n');shutil.rmtree(streams)
  print('small',stem,'complete',flush=True)
groups=collections.defaultdict(list)
for r in state['runs']:
 for x in csv.DictReader(open(r['file']),delimiter='\t'):
  if x['mode'].startswith('c-'):continue
  key=(r['id'],r['variant'],x['input'],x['mode'],x['choice']);x['hash']=r['streams'][x['input']+'/'+x['mode']+'-'+x['choice']+'.pivco'];groups[key].append(x)
report=[]
for v in ['neon','sve2']:
 for op in ['encode','decode']:
  ratios=[];seen=set()
  for k,a in groups.items():
   if k[:2]!=('storage',v):continue
   b=groups[('control',*k[1:])];assert a[0]['hash']==b[0]['hash'];key=(k[2],a[0]['hash'])
   if op=='decode'and key in seen:continue
   seen.add(key);ratios.append((st.median(float(x[op+'_ns'])for x in b)/st.median(float(x[op+'_ns'])for x in a),k[2:]))
  report.append(dict(variant=v,op=op,cases=len(ratios),speedup=math.exp(st.mean(math.log(r)for r,k in ratios)),worst=sorted(ratios)[:6],best=sorted(ratios)[-6:]))
(L/'summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
