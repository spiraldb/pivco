import subprocess,os
from pathlib import Path
D=Path('/tmp/pivco-worst')
for v,rep,names in [('neon',1,['control','final']),('neon',2,['final','control']),('sve2',1,['control','final']),('sve2',2,['final','control'])]:
 for name in names:
  subprocess.run(['python3',str(D/'run.py'),'run',name,'all'],env=os.environ|{'VARIANT':v,'REP':str(rep)},check=True)
for name in ['develop','pr116','pr117','pr120','pr123','pr124','pr125']:
 subprocess.run(['python3',str(D/'run.py'),'run',name,'tail'],check=True)
