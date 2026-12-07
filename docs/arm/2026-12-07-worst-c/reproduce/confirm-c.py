from pathlib import Path
import subprocess,os
D=Path('/tmp/pivco-worst');W=Path('/home/ec2-user/pivco')
header='input\tmode\tbytes\tours_size\tc_size\tours_encode_ns\tc_encode_ns\tours_decode_ns\tc_decode_ns\n'
for rep in [1,2]:
 for name in (['control','final']if rep==1 else ['final','control']):
  with (D/'results'/f'confirm-c-{name}-{rep}.tsv').open('w')as f:
   f.write(header);f.flush()
   for inp,mode in [('silesia.sao','pha-exact'),('silesia.x-ray','pha-exact'),('ref.cat-wiki.html','pha-exact'),('silesia.x-ray','pha-auto')]:
    subprocess.run(['taskset','-c','4',str(D/'bin'/f'{name}-neon'),str(W/'.bench-data/bytes'/inp),mode],env=os.environ|{'SAMPLES':'31'},stdout=f,check=True);f.flush()
