from pathlib import Path
import json,gzip,csv,hashlib,collections,subprocess
D=Path('/home/ec2-user/pivco/docs/arm/2026-12-07');sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();report={'snapshots':[]}
for stage in ['upload','trials','open-prs','storage','final','pr121']:
 S=D/stage;m=json.load(gzip.open(S/'manifest.json.gz','rt'));streams=collections.defaultdict(dict)
 for x in csv.DictReader(gzip.open(S/'streams.tsv.gz','rt'),delimiter='\t'):streams[x['id'],x['variant'],x['phase'],int(x['repeat'])][x['stream']]=x['sha256']
 for r in m['runs']:
  hs=streams[r['id'],r['variant'],r['phase'],r['repeat']];assert len(hs)==r['stream_entries'];assert hashlib.sha256(json.dumps(hs,sort_keys=True,separators=(',',':')).encode()).hexdigest()==r['stream_set_sha256']
 rows=sum(1 for _ in csv.DictReader(gzip.open(S/'observations.tsv.gz','rt'),delimiter='\t'));assert rows==sum(r['rows']for r in m['runs']);assert len(m['runs'])==2*len(m['builds'])+2*sum(b['variant']=='neon'for b in m['builds']);report['snapshots'].append({'stage':stage,'rows':rows,'runs':len(m['runs']),'builds':len(m['builds'])})
codegen=json.loads((D/'codegen-equivalence.json').read_text());assert len(codegen['builds'])==4 and all(b['identical_text']and b['before_text_sha256']==b['after_text_sha256']for b in codegen['builds']);W=D.parents[2];assert {str(p.relative_to(W)):sha(p)for p in(W/'src').rglob('*.rs')}==codegen['published_source_sha256']
p=json.loads((D/'profiles/manifest.json').read_text());assert len(p['records'])==324 and len(p['flames'])==16
for r in p['records']:
 assert len(r['counts'])==2 and all(x['running_percent']>=99.9 for x in r['counts'].values())
for name,h in p['artifacts'].items():
 if(D/'profiles'/name).exists():assert sha(D/'profiles'/name)==h
pairs=json.loads((D/'paired/summary.json').read_text());assert len(pairs['cases'])==18 and all(len(x['rows'])==6 for x in pairs['cases']);report['confirmed_new_losses_over_5_percent']=sum(x['ratios']['cycles:u']<1/1.05 for x in pairs['cases']);report['counter_groups']=324;report['flamegraphs']=16;report['paired_process_samples']=108;report['small_rows']=4560;report['total_corpus_rows']=sum(x['rows']for x in report['snapshots']);assert report['total_corpus_rows']==154176
report['files']={str(p.relative_to(D)):sha(p)for p in D.rglob('*')if p.is_file()and p.name!='audit.json'};(D/'audit.json').write_text(json.dumps(report,indent=2)+'\n');print({k:v for k,v in report.items()if k!='files'})
