from pathlib import Path
import subprocess,json,csv
D=Path('/tmp/pivco-next/small');rows=[]
for variant in ['neon','sve2']:
 for op in ['encode','decode']:
  for rep in range(3):
   for ident in (['control','storage']if rep%2==0 else['storage','control']):
    root='/tmp/pivco-next'if ident=='control'else'/tmp/pivco-storage';binary=f'{root}/bin/{ident}-{variant}';stem=f'pmu-{ident}-{variant}-{op}-{rep+1}';args=['perf','stat','-x',',','-e','cycles:u,instructions:u','-o',str(D/(stem+'.csv')),'--','taskset','-c','4',binary,'--profile',str(D/'inputs/hits.CounterID.u8'),'ph','exact',op,'1000000']
    with (D/(stem+'.log')).open('w')as f:subprocess.run(args,stdout=f,stderr=f,check=True)
    counts={}
    for row in csv.reader((D/(stem+'.csv')).open()):
     if len(row)>5 and row[2]in['cycles:u','instructions:u']:
      assert float(row[4])>=99.9;counts[row[2]]=float(row[0])
    assert len(counts)==2;rows.append(dict(id=ident,variant=variant,op=op,repeat=rep+1,calls=1000000,counts=counts,stem=stem))
    (D/'pmu.json').write_text(json.dumps(rows,indent=2)+'\n')
