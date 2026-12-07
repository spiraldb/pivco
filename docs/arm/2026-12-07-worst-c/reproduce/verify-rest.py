import subprocess,os
from pathlib import Path
D=Path('/tmp/pivco-worst');W=Path('/home/ec2-user/pivco')
base=os.environ|{'RUSTUP_HOME':'/home/ec2-user/.rustup','CARGO_TARGET_DIR':'/dev/shm/pivco-worst-check'}
checks=[
('unit-neon',['cargo','+stable','test','-p','pivco','--lib'],{'RUSTFLAGS':'-C target-cpu=neoverse-v2 -C target-feature=-sve,-sve2'}),
('clippy',['cargo','+stable','clippy','-p','pivco','--all-targets','--all-features','--','-D','warnings'],{}),
('unit-std',['cargo','+stable','test','-p','pivco','--all-features','--lib'],{}),
('properties',['cargo','+stable','test','-p','pivco','--all-features','--test','hegel_props'],{'HEGEL_TEST_CASES':'2000'}),
('doctests',['cargo','+stable','test','-p','pivco','--doc','--all-features'],{}),
('x86-check',['cargo','+1.99.1','clippy','-p','pivco','--all-targets','--all-features','--target','x86_64-unknown-linux-gnu','--','-D','warnings'],{}),
('wasm-check',['cargo','+1.99.1','clippy','-p','pivco','--lib','--target','wasm32-unknown-unknown','--','-D','warnings'],{}),
('msrv',['cargo','+1.91.0','check','-p','pivco','--all-features'],{}),
]
for name,cmd,env in checks[5:]:
 with (D/'results'/('validation-'+name+'.log')).open('w') as f:
  r=subprocess.run(['taskset','-c','8-11',*cmd],cwd=W,env=base|env,stdout=f,stderr=f)
 print(name,r.returncode,flush=True)
 if r.returncode:raise SystemExit(r.returncode)
