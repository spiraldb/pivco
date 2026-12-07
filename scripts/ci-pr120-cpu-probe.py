#!/usr/bin/env python3
"""Temporary paired CPU experiments; this file is confined to the validation branch."""
from pathlib import Path
import argparse,collections,hashlib,json,math,os,re,shutil,statistics,subprocess,types
R=Path(__file__).resolve().parents[1];D=R/'target/x86-prs'
p=argparse.ArgumentParser();p.add_argument('--tier',choices=['v3','v4'],required=True);p.add_argument('--phase',choices=['build','bench'],required=True);args=p.parse_args()
scope={'__file__':str(R/'scripts/compare-open-prs.py'),'__name__':'cpu_compare'}
source=(R/'scripts/compare-open-prs.py').read_text().replace('os.sched_setaffinity(0, {4})',"os.sched_setaffinity(0, {int(os.environ['PIVCO_PROBE_CPU'])})")
exec(compile(source,scope['__file__'],'exec'),scope);cmp=types.SimpleNamespace(**scope)
patches=json.loads((R/'scripts/ci-pr120-cpu-probe-patches.json').read_text());base='cpu-base'
variants=['broadcast','vv4','vv4-broadcast','vv2','vv2-broadcast','leaf-vector']if args.tier=='v3'else['leaf-masked','leaf-expand','leaf-bounded','memory-indexed','native-four']
labels=[base,*['cpu-'+v for v in variants]]
def digest(src):
 h=hashlib.sha256()
 for p in sorted(src.glob('src/**/*.rs')):h.update(str(p.relative_to(src)).encode());h.update(p.read_bytes())
 return h.hexdigest()
def apply_patch(src, patch):
 lines=patch.splitlines(keepends=True)
 assert lines[0].startswith('--- a/') and lines[1].startswith('+++ b/')
 path=src/lines[0][6:].strip();old=path.read_text().splitlines(keepends=True);out=[];cur=0;i=2
 while i<len(lines):
  match=re.match(r'@@ -(\d+)(?:,\d+)? \+\d+(?:,\d+)? @@',lines[i]);assert match,lines[i]
  start=int(match[1])-1;assert start>=cur;out.extend(old[cur:start]);cur=start;i+=1
  while i<len(lines)and not lines[i].startswith('@@'):
   line=lines[i];assert line[0]in ' +-'
   if line[0]in ' -':assert old[cur]==line[1:],(path,cur,old[cur],line);cur+=1
   if line[0]in ' +':out.append(line[1:])
   i+=1
 out.extend(old[cur:]);path.write_text(''.join(out))
if args.phase=='build':
 D.mkdir(parents=True,exist_ok=True);inventory=D/'empty-inventory.json';inventory.write_text('[]\n');cmp.prepare(base,inventory,None);versions=json.loads((D/'versions.json').read_text())
 for name,label in zip(variants,labels[1:]):
  src=D/'sources'/label;shutil.copytree(D/'sources'/base,src)
  for key in patches:
   if key==name or (key=='broadcast' and name.endswith('-broadcast')):
    apply_patch(src,patches[key])
  if name.startswith('vv'):
   groups=int(name[2]);p=src/'src/simd/x86.rs';s=p.read_text();a=s.index('pub(super) unsafe fn merge_vec_vec_avx2(');b=s.index('\n#[target_feature',a);part=s[a:b];u=part.index('    while idx + 256 <= k && lc + 256 <= l_len && rc + 256 <= r_len {');v=part.index('    while idx + 32 <= k',u);chunk=part[u:v]
   for g in range(groups,8):
    chunk=chunk.replace(f'            let out{g} = group32!({g});\n','');chunk=re.sub(r'            _mm256_storeu_si256\(out_ptr.add\(idx \+ '+str(32*g)+r'\).cast\(\), out'+str(g)+r'\);\n','',chunk)
   chunk=chunk.replace('256 <=',str(32*groups)+' <=').replace('idx += 256;',f'idx += {32*groups};');assert chunk.count('= group32!')==groups;part=part[:u]+chunk+part[v:];s=s[:a]+part+s[b:];p.write_text(s)
  versions[label]={'parent':base,'source_sha256':digest(src),'experiment':name}
 (D/'versions.json').write_text(json.dumps(versions,indent=2)+'\n');cmp.build(labels,[args.tier])
 # Exercise every implementation against the existing SIMD/corrupt-stream oracles before timing.
 for label in labels[1:]:
  src=D/'sources'/label;p=src/'Cargo.toml';s=p.read_text();s=s.replace('[workspace]','[dev-dependencies]\nrand = "0.9"\n\n[workspace]',1);p.write_text(s)
  env=os.environ|{'RUSTUP_TOOLCHAIN':'1.100.0','RUSTC':str(cmp.TOOLCHAIN/'rustc'),'RUSTDOC':str(cmp.TOOLCHAIN/'rustdoc'),'CARGO_TARGET_DIR':str(D/'tests'/label),'RUSTFLAGS':f'-C target-cpu=x86-64-{args.tier}'}
  with(D/(label+'-test.log')).open('w')as f:subprocess.run([str(cmp.TOOLCHAIN/'cargo'),'test','-p','pivco','--offline','--release','--lib','--features','std','--manifest-path',str(src/'Cargo.toml')],cwd=R,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
else:
 settings=dict(l.strip().split('=',1)for l in Path('/tmp/pivco-benchmark.env').read_text().splitlines()if '=' in l);cpu=int(settings['BENCH_CPUS'].strip('"\'').split(',')[0].split('-')[0]);os.environ['PIVCO_PROBE_CPU']=str(cpu);os.environ['PIVCO_BENCH_MAX_BYTES']='0'
 paths=['hits.URL','hits.SearchPhrase','hits.Title','silesia.sao','silesia.x-ray','silesia.mr','silesia.mozilla','ref.cat-wiki.html','ref.json_api.json','ref.log_apache.log'];cmp.bench(labels,[args.tier],'all',80,7,'cpu-screen',['ph','pha','pha-auto','pha-exact'],['decode'],paths)
 rows=[json.loads(l)for l in(D/'cpu-screen.jsonl').read_text().splitlines()];groups=collections.defaultdict(list);wire=collections.defaultdict(set)
 for r in rows:groups[r['version'],r['input'],r['mode']].append(r['ns']);wire[r['input'],r['mode']].add((r['hash'],r['encoded_bytes']))
 assert all(len(v)==1 for v in wire.values());summary={}
 for label in labels[1:]:
  cases=[{'input':i,'mode':m,'speedup':statistics.median(groups[base,i,m])/statistics.median(v)}for (l,i,m),v in groups.items()if l==label];summary[label]={'cases':cases,'geomean':math.exp(statistics.mean(math.log(r['speedup'])for r in cases)),'min':min(r['speedup']for r in cases)}
  print(label,summary[label]['geomean'],'worst',summary[label]['min'],flush=True)
 metadata={'tier':args.tier,'cpu':cpu,'head':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'lscpu':subprocess.check_output(['lscpu'],text=True),'compiler':subprocess.check_output([str(cmp.TOOLCHAIN/'rustc'),'--version','--verbose'],text=True),'source':json.loads((D/'versions.json').read_text()),'builds':json.loads((D/'builds.json').read_text()),'summary':summary}
 (D/'cpu-summary.json').write_text(json.dumps(metadata,indent=2)+'\n')
 for label in labels:
  binary=D/'bin'/f'{label}-{args.tier}';syms=subprocess.check_output(['nm',str(binary)],text=True)
  selected=[l.split()[-1]for l in syms.splitlines()if any(k in l for k in ['merge_vec_vec_avx2','merge_vec_vec_avx512','merge_cst_cstcst_avx512','merge_cst_cstcst_pdep_avx2'])];asm='\n'.join(subprocess.check_output(['objdump','-d','-Mintel','--disassemble='+s,str(binary)],text=True)for s in selected);(D/(label+'.asm')).write_text(asm)
 print(json.dumps({l:{k:v for k,v in x.items()if k!='cases'}for l,x in summary.items()},indent=2))
