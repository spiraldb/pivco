from pathlib import Path
import subprocess,os,json,hashlib,tarfile,io,shutil,gzip,csv,sys
R=Path('/home/ec2-user/pivco-arm-results/goal4x');W=Path('/home/ec2-user/pivco');D=Path('/tmp/pivco-final/results');D.mkdir(parents=True,exist_ok=True);L=Path('/tmp/pivco-final');L.mkdir(exist_ok=True);T=Path('/tmp/pivco-fusion-full-target');J=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();snapshot=J(L/'heads.json');manifest=L/'manifest.json';phase=sys.argv[1]
state=J(manifest)if manifest.exists()else dict(snapshot=snapshot,builds=[],runs=[],scope='Fresh local byte-codec rebase comparison. Four ARM builds; 28 <=512KiB corpus prefixes plus complete sao and x-ray. Every supported effort in PH/PHA plus ordered Plain, five selected histogram policies. Exact encoded bytes identify readers. C NEON effort 0 anchors bracket each file; not per-option alternating C pairs. Two opposing run orders.')
def save():manifest.write_text(json.dumps(state,indent=2)+'\n')
CFG=[('neon','-sve,-sve2',False),('sve-only','+sve,-sve2',False),('sve2','+sve,+sve2,+sve2-bitperm',True),('sve2-only','+sve,+sve2,+sve2-bitperm',False)]
if phase=='build':
 selected=subprocess.check_output(['git','rev-parse','HEAD'],cwd=W,text=True).strip();assert subprocess.call(['git','merge-base','--is-ancestor',snapshot['develop'],selected],cwd=W)==0
 refs=snapshot['prs']
 for ref in refs:
  ident=ref['reference_id'];S=L/'source'/ident
  if not S.exists():
   S.mkdir(parents=True);raw=subprocess.check_output(['git','archive',ref['head']],cwd=W)
   with tarfile.open(fileobj=io.BytesIO(raw))as t:t.extractall(S)
  bs=(S/'src/bytes/mod.rs'if(S/'src/bytes/mod.rs').exists()else S/'src/bytes.rs').read_text();joint=(S/'src/joint/mod.rs'if(S/'src/joint/mod.rs').exists()else S/'src/joint.rs').read_text();local='pub enum HistogramSampling'in(S/'src/tree.rs').read_text();native='pub const fn with_sampled_histograms'in bs
  efforts=['Plain','Coarse','Auto','Exact']+(['Fast','FastDecode']if '    FastDecode,'in joint else[])+(['Swift','Turbo','Hyper','Flat']if '    Swift,'in joint else[])
  modes=[(f if e=='Plain'else f+'-'+e.lower(),f'ByteOptions::{f}().with_joint_effort(JointEffort::{e})')for f in ['ph','pha']for e in efforts]+[('op-ph','ByteOptions::op_ph()'),('op-pha','ByteOptions::op_pha()')]
  if 'Shallow(ShallowDepth)'in joint:
   modes +=[(f+'-shallow-d'+str(d),f'ByteOptions::{f}().with_joint_effort(JointEffort::Shallow(pivco::ShallowDepth::D{d}))')for f in ['ph','pha']for d in range(4)]
  samples=['exact']+(['sample','balanced','fastsample']if local else[])+(['develop']if native else[])
  code=(R/'tail-harness.rs').read_text().replace('// EXTRA_IMPORTS','use pivco::HistogramSampling;'if local else'')
  setup='let base=vec!['+','.join('("'+name+'",'+expression+')'for name,expression in modes)+'];\nlet mut result=vec![];\n'
  for c in samples:
   options='base'+('.with_adaptive_block_size(true)'if local else'')+({'exact':'','sample':'.with_sample_histogram(true)','balanced':'.with_histogram_sampling(HistogramSampling::Balanced)','fastsample':'.with_histogram_sampling(HistogramSampling::Fast)','develop':'.with_sampled_histograms(true)'}[c]);setup+='for &(mode,base) in &base {result.push((mode.to_owned(),"'+c+'".to_owned(),'+options+'));}\n'
  code=code.replace('// MODES',setup+'result');H=L/'harness'/ident;(H/'src').mkdir(parents=True,exist_ok=True);(H/'src/main.rs').write_text(code);(H/'build.rs').write_bytes((R/'upstream466-ccompare/build.rs').read_bytes());(H/'Cargo.toml').write_text('[package]\nname="tail-matrix"\nversion="0.0.0"\nedition="2024"\n[workspace]\n[features]\nruntime=["pivco/std"]\n[dependencies]\npivco={path="'+str(S)+'",default-features=false}\n[profile.release]\ndebug=1\n')
  for v,features,runtime in CFG:
   if v not in ['neon','sve-only','sve2','sve2-only']:continue
   if any((b['id'],b['variant'])==(ident,v)for b in state['builds']):continue
   flags='-C target-cpu=neoverse-v2 -C force-frame-pointers=yes -C target-feature='+features;env=os.environ|{'RUSTUP_HOME':'/home/ec2-user/.rustup','RUSTFLAGS':flags,'CARGO_TARGET_DIR':str(T),'C_REFERENCE_LIBRARY':str(R/'c-reference-gcc-build')};log=D/(ident+'-'+v+'-build.log')
   with log.open('w')as f:subprocess.run(['taskset','-c','8-11','cargo','+1.99.1','build','--release','--offline','--manifest-path',str(H/'Cargo.toml'),*(['--features','runtime']if runtime else[])],stdout=f,stderr=f,check=True,env=env)
   binary=L/'bin'/(ident+'-'+v);binary.parent.mkdir(exist_ok=True);shutil.copy2(T/'release/tail-matrix',binary);archive=D/(ident+'-'+v+'.gz')
   with binary.open('rb')as f,gzip.open(archive,'wb')as g:shutil.copyfileobj(f,g)
   state['builds'].append(dict(id=ident,head=ref['head'],variant=v,binary=str(binary),binary_sha256=sha(binary),archive=str(archive),archive_sha256=sha(archive),source_sha256={str(p.relative_to(S)):sha(p)for p in(S/'src').rglob('*.rs')},harness=str(H/'src/main.rs'),harness_sha256=sha(H/'src/main.rs'),rustflags=flags,runtime=runtime,modes=[m[0]for m in modes],samples=samples));save();print('built',ident,v,flush=True)
 raise SystemExit(0)
assert phase in ['run','tails']
inputs=L/'inputs';inputs.mkdir(exist_ok=True)
for p in(R/'pr-inputs').iterdir():
 dest=inputs/p.name
 if p.is_file()and not dest.exists():dest.symlink_to(p)
for name in (['sao','x-ray']if phase=='tails'else[]):
 dest=inputs/('silesia.'+name+'.full')
 if not dest.exists():dest.symlink_to(W/'.bench-data/bytes'/('silesia.'+name))
state['scope']='Final candidate: uninitialized tree storage plus majority-constant rANS fusion; exact source hashes identify changes beyond control61a. NEON/no_std, SVE/no_std, SVE2/no_std and SVE2/std, all options, two orders, full NEON tails. No wire changes.';state['inputs']={p.name:dict(bytes=p.stat().st_size,sha256=sha(p),path=str(p.resolve()))for p in inputs.iterdir()};save()
for repeat in [1,2]:
 builds=state['builds']if repeat==1 else state['builds'][::-1]
 for b in builds:
  if phase=='tails'and b['variant']!='neon':continue
  if any((r['phase'],r['id'],r['variant'],r['repeat'])==(phase,b['id'],b['variant'],repeat)for r in state['runs']):continue
  stem=f"{phase}-{b['id']}-{b['variant']}-{repeat}";out=D/(stem+'.tsv');log=D/(stem+'.log');streams=L/'streams';streams.mkdir(exist_ok=True);env=os.environ.copy()
  if phase=='tails':env['TAIL_ONLY']='1'
  with out.open('w')as f,log.open('w')as g:subprocess.run(['taskset','-c','4',b['binary'],str(inputs),str(streams),*(['reverse']if repeat==2 else[])],env=env,stdout=f,stderr=g,check=True)
  rows=list(csv.DictReader(out.open(),delimiter='\t'));expected=(4 if phase=='tails'else 28)*(len(b['modes'])*len(b['samples'])+4);assert len(rows)==expected,(len(rows),expected)
  hashes={str(p.relative_to(streams)):sha(p)for p in streams.rglob('*.pivco')};prior=[r for r in state['runs']if r['phase']==phase and r['id']==b['id']]
  if prior:assert hashes==prior[0]['stream_sha256']
  normalized={}
  for p in streams.rglob('*.pivco'):
   if p.name.startswith('c-'):continue
   x=p.read_bytes();old=b['id']=='pre-rebase';hlen=18 if old else 24;features=x[5]if old else int.from_bytes(x[16:20],'little');tl=int.from_bytes(x[16:18]if old else x[20:22],'little');bs=int.from_bytes(x[6:8],'little');n=int.from_bytes(x[8:16],'little');nb=(n+bs-1)//bs;pos=hlen+tl
   if features&1:
    extra=int.from_bytes(x[pos:pos+2],'little');pos+=2
    for _ in range(extra):length=int.from_bytes(x[pos:pos+2],'little');pos+=2+length
    pos+=2*nb
   payload_start=pos if old or n==0 else (pos+3)&~3
   semantic=x[6:16]+features.to_bytes(4,'little')+tl.to_bytes(2,'little')+x[hlen:pos]+x[payload_start:]
   normalized[str(p.relative_to(streams))]=hashlib.sha256(semantic).hexdigest()
  state['runs'].append(dict(phase=phase,id=b['id'],variant=b['variant'],repeat=repeat,file=str(out),sha256=sha(out),log=str(log),log_sha256=sha(log),rows=len(rows),stream_sha256=hashes,normalized_format_sha256=normalized));save();shutil.rmtree(streams);print('complete',stem,len(rows),flush=True)

if phase=="run":subprocess.run([sys.executable,__file__,"tails"],check=True)
