from pathlib import Path
import subprocess,os,time
D=Path('/dev/shm/pivco-neon-target');W=Path('/home/ec2-user/pivco')
env=os.environ|{'RUSTUP_HOME':'/home/ec2-user/.rustup','CARGO_TARGET_DIR':'/dev/shm/pivco-worst-check'}
checks=[
 ('clippy',['cargo','+stable','clippy','--workspace','--all-targets','--all-features','--offline','--','-D','warnings'],{}),
 ('clippy-no-std',['cargo','+stable','clippy','--workspace','--all-targets','--offline','--','-D','warnings'],{}),
 ('unit-std',['cargo','+stable','test','--workspace','--all-features','--offline'],{'HEGEL_TEST_CASES':'2000'}),
]
for v,flags in [('neon','-sve,-sve2'),('sve','+sve,-sve2'),('sve2','+sve,+sve2')]:
 checks.append(('unit-'+v,['cargo','+1.99.1','test','-p','pivco','--lib','--offline'],{'RUSTFLAGS':'-C target-cpu=neoverse-v2 -C target-feature='+flags}))
checks += [
 ('x86-check',['cargo','+1.99.1','clippy','-p','pivco','--all-targets','--all-features','--offline','--target','x86_64-unknown-linux-gnu','--','-D','warnings'],{}),
 ('wasm-check',['cargo','+1.99.1','clippy','-p','pivco','--lib','--offline','--target','wasm32-unknown-unknown','--','-D','warnings'],{}),
 ('msrv',['cargo','+1.91.0','check','-p','pivco','--all-features','--offline'],{}),
 ('asan',['cargo','+nightly-2026-09-10','test','-p','pivco','--target','aarch64-unknown-linux-gnu','--lib','--test','hegel_props','--features','std','--offline'],{'CARGO_TARGET_DIR':'/dev/shm/pivco-worst-asan','RUSTFLAGS':'-Zsanitizer=address -C target-cpu=neoverse-v2 -C target-feature=+sve,+sve2','ASAN_OPTIONS':'detect_leaks=0','HEGEL_TEST_CASES':'2000'}),
 ('fmt',['cargo','+stable','fmt','--all','--check'],{}),
]
failed=[]
for name,cmd,extra in checks:
 with (D/'results'/f'validation-{name}.log').open('w')as f:
  run=subprocess.run(['taskset','-c','8-11',*cmd],cwd=W,env=env|extra,stdout=f,stderr=f)
 print(name,run.returncode,flush=True)
 if run.returncode:failed.append(name)
(D/'validation.done').write_text(str(failed))
