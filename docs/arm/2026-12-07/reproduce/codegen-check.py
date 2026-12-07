from pathlib import Path
import json,subprocess,os,shutil,hashlib,gzip
L=Path('/tmp/pivco-final');D=L/'codegen';D.mkdir(exist_ok=True);S=L/'source/final';W=Path('/home/ec2-user/pivco');m=json.loads((L/'manifest.json').read_text());paths=['src/codec/plan.rs','src/simd/mod.rs'];original={p:(S/p).read_bytes()for p in paths};sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();out={'method':'Rebuild at the identical frozen source path with only CI lint spelling changes, same Rust 1.99.1, same Cargo manifest, features and target flags; compare ELF .text bytes. Frozen source restored after builds.','builds':[],'published_source_sha256':{str(p.relative_to(W)):sha(p)for p in(W/'src').rglob('*.rs')}}
try:
 for p in paths:(S/p).write_bytes((W/p).read_bytes())
 for b in m['builds']:
  v=b['variant'];env=os.environ|{'RUSTUP_HOME':'/home/ec2-user/.rustup','RUSTFLAGS':b['rustflags'],'CARGO_TARGET_DIR':'/tmp/pivco-ci-target','C_REFERENCE_LIBRARY':'/home/ec2-user/pivco-arm-results/goal4x/c-reference-gcc-build'}
  with(D/(v+'-build.log')).open('w')as f:subprocess.run(['taskset','-c','8-11','cargo','+1.99.1','build','--release','--offline','--manifest-path',str(L/'harness/final/Cargo.toml'),*(['--features','runtime']if b['runtime']else[])],stdout=f,stderr=f,check=True,env=env)
  new=D/(v+'.elf');shutil.copy2('/tmp/pivco-ci-target/release/tail-matrix',new)
  for label,path in [('before',b['binary']),('after',new)]:subprocess.run(['objcopy','--dump-section','.text='+str(D/(v+'-'+label+'.text')),str(path)],check=True)
  a=sha(D/(v+'-before.text'));z=sha(D/(v+'-after.text'));out['builds'].append(dict(variant=v,before_elf_sha256=b['binary_sha256'],after_elf_sha256=sha(new),before_text_sha256=a,after_text_sha256=z,identical_text=a==z));(D/'summary.json').write_text(json.dumps(out,indent=2)+'\n');print(v,'identical .text',a==z,flush=True)
finally:
 for p,contents in original.items():(S/p).write_bytes(contents)
