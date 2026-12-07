from pathlib import Path
import csv,gzip,json,math,statistics as st,collections,hashlib
BASE=Path('/tmp/pivco-next');OUT=BASE/'combined';OUT.mkdir(exist_ok=True)
roots=[('upload',Path('/tmp/pivco-upload')),('next',BASE),('current',Path('/tmp/pivco-current-prs')),('storage',Path('/tmp/pivco-storage')),('final',Path('/tmp/pivco-final')),('pr121',Path('/tmp/pivco-pr121'))]
points=[];snapshots={}
for stage,root in roots:
 p=root/'evidence/points.tsv.gz'
 if not p.exists():continue
 snapshots[stage]=json.loads((root/'heads.json').read_text())
 with gzip.open(p,'rt')as f:
  for x in csv.DictReader(f,delimiter='\t'):
   x['stage']=stage
   for k in ['encoded','bytes','observations']:x[k]=int(x[k])
   for k in ['encode_ns','decode_ns']:x[k]=float(x[k])
   points.append(x)
idx={(x['stage'],x['id'],x['variant'],x['phase'],x['input'],x['mode'],x['choice']):x for x in points}
selected=[('next','control'),('next','radix'),('next','fusion'),('storage','storage')]+([('final','final')]if any(p['stage']=='final'for p in points)else[])
refs=[('next','develop'),('upload','pr116'),('upload','pr117'),('current','pr118-current'),('current','pr120'),('pr121','pr121')]
gm=lambda xs:math.exp(st.mean(math.log(x)for x in xs))
rows=[];summary=[]
for stage,ident in selected:
 for rs,ref in refs:
  for v in ['neon','sve2']:
   pairs=[]
   for p in points:
    if (p['stage'],p['id'],p['variant'])!=(stage,ident,v):continue
    q=idx.get((rs,ref,v,p['phase'],p['input'],p['mode'],p['choice']))
    if not q:continue
    pair={k:p[k]for k in ['variant','phase','input','mode','choice']};pair.update(candidate=ident,reference=ref,encoded=p['encoded'],reference_encoded=q['encoded'],candidate_hash=p['stream_sha256'],reference_hash=q['stream_sha256'],encode_speedup=q['encode_ns']/p['encode_ns'],decode_speedup=q['decode_ns']/p['decode_ns'],size_ratio=p['encoded']/q['encoded']);rows.append(pair);pairs.append(pair)
   for scope in ['default','shared-options']:
    ps=[p for p in pairs if p['phase']=='run'and(scope!='default'or p['mode']in['ph','pha']and p['choice']=='exact')]
    if not ps:continue
    readers={}
    for p in ps:readers[(p['input'],p['candidate_hash'],p['reference_hash'])]=p
    summary.append(dict(candidate=ident,reference=ref,variant=v,scope=scope,encode_cases=len(ps),reader_pairs=len(readers),encode_speedup=gm([p['encode_speedup']for p in ps]),decode_speedup=gm([p['decode_speedup']for p in readers.values()]),aggregate_size_ratio=sum(p['encoded']for p in ps)/sum(p['reference_encoded']for p in ps),same_streams=sum(p['candidate_hash']==p['reference_hash']for p in ps),encode_losses_over5=sum(p['encode_speedup']<1/1.05 for p in ps),decode_losses_over5=sum(p['decode_speedup']<1/1.05 for p in readers.values())))
def output(name,rs):
 if not rs:return
 with gzip.open(OUT/(name+'.tsv.gz'),'wt')as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]),delimiter='\t');w.writeheader();w.writerows(rs)
output('matched-options',rows)
# Per-input three-dimensional frontier across latest candidate and every open PR, with each
# candidate also compared with all native options at its own encoded-size ceiling.
chosen=selected[-1];pool=[p for p in points if (p['stage'],p['id'])in refs+[chosen]]
byinput=collections.defaultdict(list)
for p in pool:byinput[p['variant'],p['phase'],p['input']].append(p)
front=[];budgets=[]
for ps in byinput.values():
 for p in ps:
  if not any(q['encoded']<=p['encoded']and q['encode_ns']<=p['encode_ns']and q['decode_ns']<=p['decode_ns']and(q['encoded'],q['encode_ns'],q['decode_ns'])!=(p['encoded'],p['encode_ns'],p['decode_ns'])for q in ps):front.append(p)
  if (p['stage'],p['id'])!=chosen:continue
  for rs,ref in refs:
   available=[q for q in ps if(q['stage'],q['id'])==(rs,ref)and q['encoded']<=p['encoded']]
   if not available:continue
   best_en=min(available,key=lambda q:q['encode_ns']);best_de=min(available,key=lambda q:q['decode_ns'])
   budgets.append(dict(candidate=p['id'],reference=ref,variant=p['variant'],phase=p['phase'],input=p['input'],mode=p['mode'],choice=p['choice'],encoded=p['encoded'],reference_options_under_size=len(available),best_reference_encode_mode=best_en['mode'],best_reference_encode_choice=best_en['choice'],encode_speedup=best_en['encode_ns']/p['encode_ns'],best_reference_decode_mode=best_de['mode'],best_reference_decode_choice=best_de['choice'],decode_speedup=best_de['decode_ns']/p['decode_ns'],dominated=any(q['encode_ns']<=p['encode_ns']and q['decode_ns']<=p['decode_ns']and(q['encoded'],q['encode_ns'],q['decode_ns'])!=(p['encoded'],p['encode_ns'],p['decode_ns'])for q in available)))
output('pareto',front);output('size-ceiling-comparisons',budgets)
(OUT/'summary.json').write_text(json.dumps({'snapshots':snapshots,'selected_for_frontier':chosen,'comparisons':summary,'matched_options':len(rows),'pareto_points':len(front),'size_ceiling_rows':len(budgets),'method':'Per-input medians from two opposite-order sweeps; matched-option names do not imply identical layouts. Readers deduplicate actual stream pairs. Frontier includes every native encode/decode/size choice. Size-ceiling rows compare each selected option with every reference option no larger than it; fastest encode/decode references may be different options. Medians are not confidence intervals; small differences are noisy.'},indent=2)+'\n')
print(json.dumps(summary,indent=2))
