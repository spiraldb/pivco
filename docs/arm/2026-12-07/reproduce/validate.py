from pathlib import Path
import subprocess,os,json,time
W=Path('/tmp/pivco-final/source/final');D=Path('/tmp/pivco-final/validation');D.mkdir(exist_ok=True)
base=os.environ|{'RUSTUP_HOME':'/home/ec2-user/.rustup','CARGO_TARGET_DIR':'/tmp/pivco-pr-review-target','CARGO_PROFILE_DEV_DEBUG':'0','CARGO_PROFILE_TEST_DEBUG':'0'}
checks=[('fmt',['cargo','+1.99.1','fmt','--all','--check'],{}),('clippy',['cargo','+1.99.1','clippy','--workspace','--all-targets','--all-features','--','-D','warnings'],{}),('neon-tests',['cargo','+1.99.1','test','-p','pivco','--lib','--no-default-features'],{'RUSTFLAGS':'-C target-cpu=neoverse-v2 -C target-feature=-sve,-sve2'}),('sve-only-tests',['cargo','+1.99.1','test','-p','pivco','--lib','--no-default-features'],{'RUSTFLAGS':'-C target-cpu=neoverse-v2 -C target-feature=+sve,-sve2'}),('sve2-tests',['cargo','+1.99.1','test','-p','pivco','--lib','--all-features'],{'RUSTFLAGS':'-C target-cpu=neoverse-v2 -C target-feature=+sve,+sve2,+sve2-bitperm'}),('props',['cargo','+1.99.1','test','-p','pivco','--test','hegel_props','--all-features'],{'HEGEL_TEST_CASES':'2000'}),('msrv',['cargo','+1.91.0','check','-p','pivco','--all-features'],{}),('x86',['cargo','+1.99.1','check','-p','pivco','--all-features','--tests','--target','x86_64-unknown-linux-gnu'],{}),('wasm',['cargo','+1.99.1','check','-p','pivco','--all-features','--lib','--target','wasm32-unknown-unknown'],{}),('docs',['cargo','+1.99.1','doc','-p','pivco','--all-features','--no-deps'],{'RUSTDOCFLAGS':'-D warnings'}),('asan',['cargo','+nightly-2026-09-10','test','-p','pivco','--lib','--all-features','--target','aarch64-unknown-linux-gnu'],{'RUSTFLAGS':'-Zsanitizer=address -C target-cpu=neoverse-v2','ASAN_OPTIONS':'detect_leaks=1'})]
rows=[]
for name,cmd,extra in checks:
 log=D/(name+'.log')
 with log.open('w')as f:r=subprocess.run(['taskset','-c','12-15',*cmd],cwd=W,env=base|extra,stdout=f,stderr=f)
 rows.append({'name':name,'command':cmd,'env':extra,'exit_code':r.returncode,'log':str(log)})
 (D/'checks.json').write_text(json.dumps(rows,indent=2));print(name,r.returncode,flush=True)
 if r.returncode: print(log.read_text()[-4000:],flush=True)
