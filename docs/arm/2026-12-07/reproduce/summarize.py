from pathlib import Path
import json,csv,gzip,statistics as st,math,collections
L=Path('/tmp/pivco-final');D=L/'evidence';pts=list(csv.DictReader(gzip.open(D/'points.tsv.gz','rt'),delimiter='\t'));ctrl=list(csv.DictReader(gzip.open('/tmp/pivco-next/evidence/points.tsv.gz','rt'),delimiter='\t'));obs=list(csv.DictReader(gzip.open(D/'observations.tsv.gz','rt'),delimiter='\t'));gm=lambda a:math.exp(st.mean(math.log(x)for x in a));key=lambda x:(x['variant'],x['phase'],x['input'],x['mode'],x['choice']);ix={key(p):p for p in pts};ci={key(p):p for p in ctrl if p['id']=='control'};di={key(p):p for p in ctrl if p['id']=='develop'}
report={'control':'87120ffbafdb40c12138b4f430e9090343638bb3','develop':'20f63c1dc7fdc3f57972eeccbed5a88f039e9560','component_round':[],'isa':[],'c_choices':[],'named_tails':[],'stream_checks':{}}
def paired(ps,refs):
 pairs=[(p,refs[key(p)])for p in ps if key(p)in refs];readers={}
 for p,q in pairs:readers[p['input'],p['stream_sha256'],q['stream_sha256']]=(p,q)
 return dict(encode_cases=len(pairs),reader_pairs=len(readers),encode_speedup=gm([float(q['encode_ns'])/float(p['encode_ns'])for p,q in pairs]),decode_speedup=gm([float(q['decode_ns'])/float(p['decode_ns'])for p,q in readers.values()]),same_streams=sum(p['stream_sha256']==q['stream_sha256']for p,q in pairs),aggregate_size_ratio=sum(int(p['encoded'])for p,q in pairs)/sum(int(q['encoded'])for p,q in pairs))
for v in ['neon','sve2']:
 for scope in ['default','all-options']:
  ps=[p for p in pts if p['variant']==v and p['phase']=='run'and(scope!='default'or p['mode']in['ph','pha']and p['choice']=='exact')];report['component_round'].append(dict(variant=v,scope=scope,**paired(ps,ci)))
for a,b in [('neon','sve-only'),('sve-only','sve2-only'),('sve2-only','sve2')]:
 for scope in ['default','all-options']:
  ps=[p for p in pts if p['variant']==b and p['phase']=='run'and(scope!='default'or p['mode']in['ph','pha']and p['choice']=='exact')];refs={(b,*key(p)[1:]):p for p in pts if p['variant']==a};report['isa'].append(dict(control=a,candidate=b,scope=scope,**paired(ps,refs)))
for v in ['neon','sve2']:
 cs=collections.defaultdict(list)
 for p in obs:
  if p['variant']==v and p['phase']=='run'and p['mode'].startswith('c-'):cs[p['input'],p['mode'][2:]].append(p)
 for mode in ['ph','pha','ph-auto','pha-auto','pha-fast','pha-fastdecode','ph-shallow-d3','pha-shallow-d3','ph-shallow-d2','pha-shallow-d2']:
  for choice in ['exact','balanced']:
   ps=[p for p in pts if(p['variant'],p['phase'],p['mode'],p['choice'])==(v,'run',mode,choice)];en=[];de=[];sz=[];db=[]
   for p in ps:
    c=cs[p['input'],mode.split('-')[0]];en.append(st.median(float(x['encode_ns'])for x in c)/float(p['encode_ns']));de.append(st.median(float(x['decode_ns'])for x in c)/float(p['decode_ns']));sz.append((int(p['encoded']),int(c[0]['encoded'])));db.append(di[v,'run',p['input'],mode.split('-')[0],'exact'])
   report['c_choices'].append(dict(variant=v,mode=mode,choice=choice,cases=len(ps),encode_vs_C=gm(en),decode_vs_C=gm(de),aggregate_size_vs_C=sum(a for a,b in sz)/sum(b for a,b in sz),files_no_larger_than_C=sum(a<=b for a,b in sz),max_size_vs_C=max(a/b for a,b in sz),encode_vs_develop_plain_exact=gm([float(q['encode_ns'])/float(p['encode_ns'])for p,q in zip(ps,db)]),decode_vs_develop_plain_exact=gm([float(q['decode_ns'])/float(p['decode_ns'])for p,q in zip(ps,db)]),aggregate_size_vs_develop_plain_exact=sum(int(p['encoded'])for p in ps)/sum(int(p['encoded'])for p in db)))
for inp,mode,op in [('silesia.sao','pha','decode'),('silesia.sao.full','pha','decode'),('silesia.x-ray','ph','encode'),('silesia.x-ray.full','ph','encode')]:
 ratios=[]
 for rep in ['1','2']:
  ps=[p for p in obs if(p['variant'],p['phase'],p['input'],p['repeat'])==('neon','tails',inp,rep)];p=next(p for p in ps if p['mode']==mode and p['choice']=='exact');cs=[p for p in ps if p['mode']=='c-'+mode];ratios.append(float(p[op+'_ns'])/st.median(float(c[op+'_ns'])for c in cs))
 report['named_tails'].append(dict(input=inp,mode=mode,op=op,time_ratios_to_C=ratios))
for v in ['neon','sve2']:
 ps=[p for p in pts if p['variant']==v];assert all(p['stream_sha256']==ci[key(p)]['stream_sha256']for p in ps);report['stream_checks'][v]={'matched_options':len(ps),'all_identical_to_control':True}
# Also report aggregate throughput ratios: total baseline time / total candidate time.
def aggregate(ps,refs):
 pairs=[(p,refs[key(p)])for p in ps if key(p)in refs];readers={}
 for p,q in pairs:readers[p['input'],p['stream_sha256'],q['stream_sha256']]=(p,q)
 return {'aggregate_encode_speedup':sum(float(q['encode_ns'])for p,q in pairs)/sum(float(p['encode_ns'])for p,q in pairs),'aggregate_decode_speedup':sum(float(q['decode_ns'])for p,q in readers.values())/sum(float(p['decode_ns'])for p,q in readers.values())}
report['develop_default']=[]
for v in ['neon','sve2']:
 ps=[p for p in pts if p['variant']==v and p['phase']=='run'and p['mode']in['ph','pha']and p['choice']=='exact'];report['develop_default'].append(dict(variant=v,**paired(ps,di),**aggregate(ps,di)))
for row in report['component_round']:
 ps=[p for p in pts if p['variant']==row['variant']and p['phase']=='run'and(row['scope']!='default'or p['mode']in['ph','pha']and p['choice']=='exact')];row.update(aggregate(ps,ci))
for row in report['c_choices']:
 ps=[p for p in pts if(p['variant'],p['phase'],p['mode'],p['choice'])==(row['variant'],'run',row['mode'],row['choice'])];cs=collections.defaultdict(list)
 for p in obs:
  if p['variant']==row['variant']and p['phase']=='run'and p['mode']=='c-'+row['mode'].split('-')[0]:cs[p['input']].append(p)
 for op in ['encode','decode']:
  row['aggregate_'+op+'_vs_C']=sum(st.median(float(x[op+'_ns'])for x in cs[p['input']])for p in ps)/sum(float(p[op+'_ns'])for p in ps)
report['note']='C anchors bracket each input; their order sensitivity remains a limitation. Two sweep medians are not confidence intervals. ISA comparisons keep std off until the last row. New contributions are judged against rebased control; cumulative gains against develop include older retained work. Mode-changing comparisons preserve a Pareto range, not a per-file size guarantee.'
(D/'outcomes.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
