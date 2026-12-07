from pathlib import Path
import csv,json,statistics as st,collections,math,subprocess
L=Path('/tmp/pivco-final/paired');L.mkdir(exist_ok=True);groups=collections.defaultdict(list);manifests={}
for ident,root in [('control','/tmp/pivco-next'),('final','/tmp/pivco-final')]:
 m=json.loads(Path(root+'/manifest.json').read_text());manifests[ident]=m
 for r in m['runs']:
  if r['id']!=ident or r['variant']not in ['neon','sve2']:continue
  for p in csv.DictReader(open(r['file']),delimiter='\t'):
   if p['mode'].startswith('c-'):continue
   k=(ident,r['variant'],r['phase'],p['input'],p['mode'],p['choice']);p['hash']=r['stream_sha256'][p['input']+'/'+p['mode']+'-'+p['choice']+'.pivco'];groups[k].append(p)
points={k:{'encode':st.median(float(x['encode_ns'])for x in ps),'decode':st.median(float(x['decode_ns'])for x in ps),'hash':ps[0]['hash']}for k,ps in groups.items()}
cases={};seen=set()
for k,p in points.items():
 if k[0]!='final':continue
 q=points.get(('control',*k[1:]));assert q and q['hash']==p['hash']
 for op in ['encode','decode']:
  if q[op]/p[op]>=1/1.05:continue
  key=(*k[1:4],op,p['hash'])if op=='decode'else(*k[1:],op)
  if key in seen:continue
  seen.add(key);cases[(*k[1:],op)]='sweep loss over 5%'
for v in ['neon','sve2']:
 for inp,mode,choice,op in [('hits.MobilePhoneModel','pha','exact','decode'),('hits.AdvEngineID.u8','pha','exact','decode'),('hits.CounterID.u8','ph','exact','decode'),('ref.dna_fasta.fa','pha-shallow-d2','exact','decode'),('ref.dna_fasta.fa','pha-shallow-d2','develop','decode'),('silesia.x-ray','ph','exact','encode'),('silesia.sao','pha','exact','decode')]:cases[v,'run',inp,mode,choice,op]='target/guard check'
for inp,mode,op in [('silesia.x-ray.full','ph','encode'),('silesia.sao.full','pha','decode')]:cases['neon','tails',inp,mode,'exact',op]='full tail'
state={'method':'Same measured executables as sweep, CPU4, three alternating process pairs at fixed equal call count. User cycles/instructions include one-time Rust encode/decode setup. No component isolation claimed for the combined final candidate. Every candidate stream matches control. All >5% sweep regressions are checked; decode deduplicates actual stream hashes.','cases':[]}
for index,(k,reason)in enumerate(cases.items()):
 v,phase,inp,mode,choice,op=k;cp=points['control',v,phase,inp,mode,choice];fp=points['final',v,phase,inp,mode,choice];calls=max(100,math.ceil(100_000_000/cp[op]));rows=[]
 for rep in range(3):
  for ident in (['control','final']if rep%2==0 else['final','control']):
   b=next(b for b in manifests[ident]['builds']if b['id']==ident and b['variant']==v);input_path=manifests[ident]['inputs'][inp]['path'];stem=f'{index:03}-{ident}-{rep+1}';cmd=['taskset','-c','4',b['binary'],'--profile',input_path,mode,choice,op,str(calls)]
   with (L/(stem+'.log')).open('w')as f:subprocess.run(['perf','stat','-x',',','-e','cycles:u,instructions:u','-o',str(L/(stem+'.csv')),'--',*cmd],stdout=f,stderr=f,check=True)
   counters={}
   for row in csv.reader((L/(stem+'.csv')).open()):
    if len(row)>5 and row[2]in['cycles:u','instructions:u']:
     assert float(row[4])>=99.9; counters[row[2]]=float(row[0])
   assert len(counters)==2;rows.append(dict(id=ident,repeat=rep+1,counters=counters,stem=stem))
 ratios={event:st.median(x['counters'][event]for x in rows if x['id']=='control')/st.median(x['counters'][event]for x in rows if x['id']=='final')for event in ['cycles:u','instructions:u']}
 state['cases'].append(dict(variant=v,phase=phase,input=inp,mode=mode,choice=choice,op=op,reason=reason,calls=calls,stream_sha256=fp['hash'],sweep_speedup=cp[op]/fp[op],ratios=ratios,rows=rows));(L/'summary.json').write_text(json.dumps(state,indent=2)+'\n');print('paired',index+1,'/',len(cases),inp,mode,choice,op,ratios,flush=True)
