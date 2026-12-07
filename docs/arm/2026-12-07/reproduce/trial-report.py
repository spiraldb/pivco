from pathlib import Path
import json,csv,statistics as st,math,collections
L=Path('/tmp/pivco-next');m=json.loads((L/'manifest.json').read_text());groups=collections.defaultdict(list)
for r in m['runs']:
 for x in csv.DictReader(open(r['file']),delimiter='\t'):
  if x['mode'].startswith('c-'):continue
  key=(r['id'],r['variant'],r['phase'],x['input'],x['mode'],x['choice']);stream=x['input']+'/'+x['mode']+'-'+x['choice']+'.pivco';x['hash']=r['stream_sha256'][stream];groups[key].append(x)
for extra in ['storage']:
 root=Path('/tmp/pivco-'+extra)
 if not(root/'manifest.json').exists():continue
 for r in json.loads((root/'manifest.json').read_text())['runs']:
  for x in csv.DictReader(open(r['file']),delimiter='\t'):
   if x['mode'].startswith('c-'):continue
   key=(r['id'],r['variant'],r['phase'],x['input'],x['mode'],x['choice']);stream=x['input']+'/'+x['mode']+'-'+x['choice']+'.pivco';x['hash']=r['stream_sha256'][stream];groups[key].append(x)
gm=lambda a:math.exp(st.mean(math.log(x)for x in a))
for trial in ['radix','fusion','storage']:
 for v in ['neon','sve2']:
  pairs=[]
  for k,rows in groups.items():
   if k[:3]!=(trial,v,'run'):continue
   control=groups.get(('control',*k[1:]))
   if control and len(rows)==len(control)==2:
    pairs.append((k,rows,control))
  if not pairs:continue
  print(trial,v,'pairs',len(pairs),'identical',sum(a[0]['hash']==b[0]['hash']for _,a,b in pairs))
  for op in ['encode','decode']:
   ratios=[];seen=set()
   for k,a,b in pairs:
    key=(k[3],a[0]['hash'],b[0]['hash'])
    if op=='decode'and key in seen:continue
    seen.add(key);ratio=st.median(float(x[op+'_ns'])for x in b)/st.median(float(x[op+'_ns'])for x in a);ratios.append((ratio,k[3:]))
   print(op,gm([r for r,k in ratios]),'worst',sorted(ratios)[:6],'best',sorted(ratios)[-6:])
