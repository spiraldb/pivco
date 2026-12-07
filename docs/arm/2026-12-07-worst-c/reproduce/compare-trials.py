from pathlib import Path
import csv,json,statistics as st,gzip,io,math,collections
D=Path('/tmp/pivco-worst');R=D/'results';E=Path('/home/ec2-user/pivco/docs/arm/2026-12-07-worst-c')
read=lambda p:{r['input']+'/'+r['mode']:r for r in csv.DictReader(p.open(),delimiter='\t')}
allrows=[];summary=[]
for name in ['control','dp8','dpcoeff','dp16','hist16','hist16word','mergeptr','mergetbl','final']:
 paths=list(R.glob(f'{name}-neon-all-*.tsv'))if name in ['control','final']else list(R.glob(f'{name}-neon-screen-*.tsv'))or list(R.glob(f'{name}-neon-tail-*.tsv'))
 ts=[read(p)for p in paths];h=json.loads(paths[0].with_suffix('.streams.json').read_text())
 for ref in ['develop','pr116','pr117','pr120','pr123','pr124','pr125']:
  rp=R/f'{ref}-neon-tail-1.tsv';rs=read(rp);rh=json.loads(rp.with_suffix('.streams.json').read_text());pairs=collections.defaultdict(list);es=[]
  for k,r in rs.items():
   et=st.median(float(t[k]['ours_encode_ns'])for t in ts);dt=st.median(float(t[k]['ours_decode_ns'])for t in ts);sz=st.median(float(t[k]['ours_size'])for t in ts)
   er=float(r['ours_encode_ns'])/et;dr=float(r['ours_decode_ns'])/dt;es.append(er);pairs[rh[k],h[k]].append(dr)
   allrows.append(dict(trial=name,reference=ref,case=k,encode_speedup=er,decode_speedup=dr,size_trial_over_reference=sz/float(r['ours_size']),reference_stream=rh[k],trial_stream=h[k]))
  summary.append(dict(trial=name,reference=ref,encode_cases=len(es),reader_pairs=len(pairs),encode_gm=math.exp(st.mean(map(math.log,es))),decode_unique_gm=math.exp(st.mean(math.log(st.median(x))for x in pairs.values()))))
s=io.StringIO();w=csv.DictWriter(s,fieldnames=list(allrows[0]),delimiter='\t');w.writeheader();w.writerows(allrows)
with gzip.GzipFile(filename=str(E/'trial-reference-rows.tsv.gz'),mode='wb',mtime=0)as f:f.write(s.getvalue().encode())
(E/'trial-reference-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
