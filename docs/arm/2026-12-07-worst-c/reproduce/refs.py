import subprocess,os,json
from pathlib import Path
D=Path('/tmp/pivco-worst');W=Path('/home/ec2-user/pivco')
refs={'develop':'origin/develop',**{'pr'+str(n):'refs/benchmarks/worst/pr'+str(n) for n in [116,117,120,123,124,125]}}
heads={name:subprocess.check_output(['git','rev-parse',ref],cwd=W,text=True).strip()for name,ref in refs.items()}
(D/'heads.json').write_text(json.dumps(heads,indent=2))
for name,ref in refs.items():
 if name=='pr124':continue
 subprocess.run(['python3',str(D/'run.py'),'build',name,ref],check=True)
print('all reference builds completed',flush=True)
