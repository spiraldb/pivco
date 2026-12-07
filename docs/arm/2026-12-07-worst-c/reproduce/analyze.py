from pathlib import Path
import csv,json,statistics as st,math,collections
D=Path('/tmp/pivco-worst');R=D/'results'
gm=lambda xs:math.exp(st.mean(math.log(x)for x in xs))
summary={}
for v in ['neon','sve2']:
 tables={n:[{r['input']+'/'+r['mode']:r for r in csv.DictReader((R/f'{n}-{v}-all-{i}.tsv').open(),delimiter='\t')}for i in [1,2]]for n in ['control','final']}
 hashes=[json.loads((R/f'{n}-{v}-all-{i}.streams.json').read_text())for n in ['control','final']for i in [1,2]]
 assert all(len(t)==196 for ts in tables.values()for t in ts)
 assert all(h==hashes[0]for h in hashes)
 med={n:{k:{f:st.median(float(t[k][f])for t in ts)for f in ['bytes','ours_size','c_size','ours_encode_ns','c_encode_ns','ours_decode_ns','c_decode_ns']}for k in ts[0]}for n,ts in tables.items()}
 groups=collections.defaultdict(list)
 for k,h in hashes[0].items():groups[h].append(k)
 rows=[]
 for k in med['control']:
  a,b=med['control'][k],med['final'][k]
  rows.append(dict(case=k,encode_speedup=a['ours_encode_ns']/b['ours_encode_ns'],decode_speedup=a['ours_decode_ns']/b['ours_decode_ns'],control_encode_vs_c=a['ours_encode_ns']/a['c_encode_ns'],final_encode_vs_c=b['ours_encode_ns']/b['c_encode_ns'],control_decode_vs_c=a['ours_decode_ns']/a['c_decode_ns'],final_decode_vs_c=b['ours_decode_ns']/b['c_decode_ns']))
 enc=[x['encode_speedup']for x in rows]
 dectimes={n:{h:st.median(med[n][k]['ours_decode_ns']for k in ks)for h,ks in groups.items()}for n in med}
 dec=[dectimes['control'][h]/dectimes['final'][h]for h in groups]
 summary[v]={'counts':{'cases_per_run':196,'runs_per_build':4,'unique_rust_streams':len(groups),'matched_streams':784},'encode_gm':gm(enc),'decode_unique_gm':gm(dec),'encode_aggregate':sum(x['ours_encode_ns']for x in med['control'].values())/sum(x['ours_encode_ns']for x in med['final'].values()),'decode_unique_aggregate':sum(dectimes['control'].values())/sum(dectimes['final'].values()),'regressions':[x for x in rows if min(x['encode_speedup'],x['decode_speedup'])<1/1.05],'worst_encode_vs_c':sorted(rows,key=lambda x:-x['control_encode_vs_c'])[:12],'worst_decode_vs_c':sorted(rows,key=lambda x:-x['control_decode_vs_c'])[:12],'rows':rows}
 # Native reference streams: retain option names; dedup each reference/candidate reader pair.
 compare=[]
 fh=hashes[0]
 for name in ['develop','pr116','pr117','pr120','pr123','pr124','pr125']:
  if v!='neon':continue
  t={r['input']+'/'+r['mode']:r for r in csv.DictReader((R/f'{name}-{v}-tail-1.tsv').open(),delimiter='\t')}
  hs=json.loads((R/f'{name}-{v}-tail-1.streams.json').read_text());pairs=collections.defaultdict(list)
  er=[];sizes=[]
  for k,a in t.items():
   b=med['final'][k];er.append(float(a['ours_encode_ns'])/b['ours_encode_ns']);sizes.append(b['ours_size']/float(a['ours_size']))
   pairs[hs[k],fh[k]].append(float(a['ours_decode_ns'])/b['ours_decode_ns'])
  compare.append({'reference':name,'encode_cases':len(t),'reader_pairs':len(pairs),'encode_gm':gm(er),'decode_gm':gm([st.median(vals)for vals in pairs.values()]),'size_aggregate_final_over_reference':sum(med['final'][k]['ours_size']for k in t)/sum(float(a['ours_size'])for a in t.values()),'max_size_final_over_reference':max(sizes),'identical_streams':sum(hs[k]==fh[k]for k in t)})
 summary[v]['references']=compare
(R/'analysis.json').write_text(json.dumps(summary,indent=2))
for v,s in summary.items():
 print(v,{k:val for k,val in s.items()if k in ['counts','encode_gm','decode_unique_gm','encode_aggregate','decode_unique_aggregate']})
 print('regressions',[(x['case'],round(x['encode_speedup'],4),round(x['decode_speedup'],4))for x in s['regressions']])
 print('worst C decode',[(x['case'],round(x['control_decode_vs_c'],4),round(x['final_decode_vs_c'],4))for x in s['worst_decode_vs_c'][:4]])
 print('references',s['references'])
