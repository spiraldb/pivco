from pathlib import Path
import subprocess,json,hashlib
D=Path('/tmp/pivco-worst');W=Path('/home/ec2-user/pivco');hashes={}
for p in sorted((W/'.bench-data/bytes').iterdir()):
 for mode,pha,effort in [('ph',0,0),('pha',1,0),('pha-auto',1,2),('pha-exact',1,3)]:
  out=D/'cstream.pivco'
  subprocess.run(['taskset','-c','4',str(D/'bin/cstreams'),str(p),str(out),str(pha),str(effort)],check=True)
  hashes[p.name+'/'+mode]=hashlib.sha256(out.read_bytes()).hexdigest();out.unlink()
 for mode,alias in [('ph-sampled','ph'),('pha-sampled','pha'),('shallow-d3','ph')]:hashes[p.name+'/'+mode]=hashes[p.name+'/'+alias]
(D/'results/c-streams.json').write_text(json.dumps(hashes,indent=2))
