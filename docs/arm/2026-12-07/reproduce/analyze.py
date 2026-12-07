from pathlib import Path
import json,csv,statistics as st,math,hashlib,gzip,sys,collections
L=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True);m=json.loads((L/'manifest.json').read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();groups=collections.defaultdict(list);observations=[];stream_rows=[]
expected_runs = 2 * len(m['builds']) + 2 * sum(b['variant'] == 'neon' for b in m['builds'])
assert len(m['runs']) == expected_runs, (len(m['runs']), expected_runs)
for r in m['runs']:
 p=Path(r['file']);assert sha(p)==r['sha256'];rows=list(csv.DictReader(p.open(),delimiter='\t'));assert len(rows)==r['rows']
 for x in rows:
  x={**{k:r[k]for k in ['id','variant','repeat','phase']},**x};observations.append(x)
  if x['mode'].startswith('c-'):continue
  stream=x['input']+'/'+x['mode']+'-'+x['choice']+'.pivco';x['stream_sha256']=r['stream_sha256'][stream];groups[(r['id'],r['variant'],r['phase'],x['input'],x['mode'],x['choice'])].append(x)
 for name,h in r['stream_sha256'].items():stream_rows.append(dict(id=r['id'],variant=r['variant'],phase=r['phase'],repeat=r['repeat'],stream=name,sha256=h))
points=[]
for key,rows in groups.items():
 hashes={x['stream_sha256']for x in rows};sizes={int(x['encoded'])for x in rows};assert len(hashes)==len(sizes)==1
 p=dict(zip(['id','variant','phase','input','mode','choice'],key));p.update(encoded=sizes.pop(),bytes=int(rows[0]['bytes']),stream_sha256=hashes.pop(),observations=len(rows))
 for op in ['encode','decode']:
  vals=[float(x[op+'_ns'])for x in rows];p[op+'_ns']=st.median(vals);p[op+'_min_ns']=min(vals);p[op+'_max_ns']=max(vals)
 points.append(p)
def csvout(name,rows):
 with gzip.open(out/name,'wt')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',extrasaction='ignore');w.writeheader();w.writerows(rows)
csvout('observations.tsv.gz',observations);csvout('points.tsv.gz',points);csvout('streams.tsv.gz',stream_rows)
gm=lambda vs:math.exp(st.mean(math.log(v)for v in vs))
idx={(p['id'],p['variant'],p['phase'],p['input'],p['mode'],p['choice']):p for p in points};selected='selected'if any(p['id']=='selected'for p in points)else('control'if any(p['id']=='control'for p in points)else m['snapshot']['prs'][0]['reference_id']);refs=sorted({p['id']for p in points}-{selected});summary={'snapshot':m['snapshot'],'selected':selected,'rows':len(observations),'runs':len(m['runs']),'builds':len(m['builds']),'default_comparisons':[],'source_hashes':{b['id']+'-'+b['variant']:b['source_sha256']for b in m['builds']},'note':'Geometric mean of per-workload median ratios. Decode deduplicates actual stream pairs within each input. Repeats/min/max are observations, not confidence intervals. Native option differences do not isolate component effects.'}
for ref in refs:
 for variant in ['neon','sve2']:
  pairs=[]
  for p in points:
   if p['id']!=selected or p['variant']!=variant or p['phase']!='run' or p['mode']not in ['ph','pha']or p['choice']!='exact':continue
   q=idx.get((ref,variant,'run',p['input'],p['mode'],p['choice']))
   if q:pairs.append((p,q))
  if not pairs:continue
  seen=set();de=[]
  for p,q in pairs:
   k=(p['input'],p['stream_sha256'],q['stream_sha256'])
   if k not in seen:de.append(q['decode_ns']/p['decode_ns']);seen.add(k)
  summary['default_comparisons'].append(dict(reference=ref,variant=variant,encode_speedup=gm([q['encode_ns']/p['encode_ns']for p,q in pairs]),decode_speedup=gm(de),bytes_ratio=sum(p['encoded']for p,q in pairs)/sum(q['encoded']for p,q in pairs),encode_cases=len(pairs),reader_pairs=len(seen),identical_streams=sum(p['stream_sha256']==q['stream_sha256']for p,q in pairs)))
# Keep per-file encode/decode/size frontier for every native option from every source.
byinput=collections.defaultdict(list)
for p in points:byinput[(p['variant'],p['phase'],p['input'])].append(p)
pareto=[]
for ps in byinput.values():
 for p in ps:
  if not any(q['encoded']<=p['encoded']and q['encode_ns']<=p['encode_ns']and q['decode_ns']<=p['decode_ns']and(q['encoded'],q['encode_ns'],q['decode_ns'])!=(p['encoded'],p['encode_ns'],p['decode_ns'])for q in ps):pareto.append(p)
csvout('pareto.tsv.gz',pareto);summary['pareto_points']=len(pareto)
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
# Exact sources and binaries were built locally; audit their hashes as well as every timing file.
for b in m['builds']:
 assert sha(Path(b['binary']))==b['binary_sha256']
 S=L/'source'/b['id']
 assert {str(p.relative_to(S)):sha(p)for p in(S/'src').rglob('*.rs')}==b['source_sha256']
with gzip.open(out/'manifest.json.gz','wt')as f:json.dump(m,f)
print(json.dumps({k:v for k,v in summary.items()if k not in ['source_hashes']},indent=2))
