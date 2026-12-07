from pathlib import Path
import subprocess,json,csv,gzip,shutil,hashlib,io
D=Path('/tmp/pivco-worst');R=D/'results';W=Path('/home/ec2-user/pivco');E=W/'docs/arm/2026-12-07-worst-c';E.mkdir(exist_ok=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def gz(p,s):
 with gzip.GzipFile(filename=str(p),mode='wb',mtime=0)as f:f.write(s.encode())
rows=[]
for p in sorted(R.glob('*.tsv')):
 for r in csv.DictReader(p.open(),delimiter='\t'):rows.append(dict(run=p.stem,**r))
out=io.StringIO();w=csv.DictWriter(out,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows);gz(E/'timings.tsv.gz',out.getvalue())
for pattern,name in [('*.streams.json','streams.json.gz'),('*-identity.json','builds.json.gz')]:gz(E/name,json.dumps({p.stem:json.loads(p.read_text())for p in sorted(R.glob(pattern))},indent=2))
for name in ['analysis.json','paired-summary.json','c-streams.json']:
 if (R/name).exists():shutil.copy2(R/name,E/name)
shutil.copy2(D/'heads.json',E/'heads.json')
(E/'source-aliases.json').write_text(json.dumps({'base':'03b1a9f252af10c8a68e890945386e37a891e531','previous_pr119':'d52ad46ccf77ea2925392e4f0494080b17c0611a','rebased_consolidation':{'local':'0522989','published':'f82bd53f45c451b42502485812541e070675c632','tree':'116866dfbcba29490d845746153fa10c2f2009be'},'control':{'local':'b1ae0ee','published':'f4caafddf31b0b132a6a87ad269c81403f0e6ef2','tree':'3d1fb431303276502e487b610ec6029181450c84'},'candidate':'control + patches/final.patch; exact source SHA256s in builds.json.gz'},indent=2)+'\n')
# All streams compared against the timed control, not whatever HEAD names later.
P=E/'patches';P.mkdir(exist_ok=True)
for trial in ['dp8','dpcoeff','dp16','hist16','hist16word','hist8sve','mergeptr','mergetbl','final']:
 a=D/'source/control/src';b=D/'source'/trial/'src'
 patch=subprocess.run(['git','diff','--no-index','--',str(a),str(b)],text=True,stdout=subprocess.PIPE).stdout
 patch=patch.replace(str(a),'/src').replace(str(b),'/src')
 (P/(trial+'.patch')).write_text(patch)
# Keep raw counter CSV columns (including scheduling %) together with their filename.
pmu=io.StringIO();out=csv.writer(pmu);out.writerow(['artifact','count','unit','event','runtime_ns','running_percent','metric','metric_unit'])
for p in sorted(R.glob('paired-*.csv')):
 for r in csv.reader(p.open()):
  if len(r)>=3 and r[0] and not r[0].startswith('#'):out.writerow([p.name,*r])
gz(E/'pmu.csv.gz',pmu.getvalue())
V=E/'validation';V.mkdir(exist_ok=True)
for p in R.glob('validation-*.log'):shutil.copy2(p,V/p.name)
F=E/'profiles';F.mkdir(exist_ok=True)
for p in (D/'profiles').iterdir():
 if p.suffix in ['.svg','.folded','.json'] or p.name.endswith('-hotspots.txt'):shutil.copy2(p,F/p.name)
 elif p.suffix=='.asm':gz(F/(p.name+'.gz'),p.read_text())
# Inputs, binaries and compiler/reference metadata are tied to this run.
inputs={p.name:dict(bytes=p.stat().st_size,sha256=sha(p))for p in sorted((W/'.bench-data/bytes').iterdir())}
C=Path('/home/ec2-user/pivco-arm-results/goal4x/c-reference-gcc-build')
meta={'input_total_bytes':sum(x['bytes']for x in inputs.values()),'inputs':inputs,'c_libraries':{p.name:sha(p)for p in C.glob('*.a')},'c_flags':(C/'CMakeFiles/pivco_huffman.dir/flags.make').read_text(),'c_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=W/'.bench-data/pivco-huffman',text=True).strip(),'perf':subprocess.check_output(['perf','--version'],text=True).strip(),'lscpu':subprocess.check_output(['lscpu'],text=True),'rustc':subprocess.check_output(['rustc','+1.99.1','-Vv'],text=True),'validation_rustc':subprocess.check_output(['rustc','+stable','-Vv'],text=True)}
(E/'environment.json').write_text(json.dumps(meta,indent=2)+'\n')
S=E/'reproduce';S.mkdir(exist_ok=True)
for name in ['run.py','matrix-final.py','paired.py','cstreams.py','cstreams.c','profile.py','analyze.py','confirm-c.py','verify.py','verify-rest.py','refs.py','export.py']:
 shutil.copy2(D/name,S/name)
for name in ['src/main.rs','build.rs']:
 shutil.copy2(D/'harness'/name,S/Path(name).name)
shutil.copy2(Path('/home/ec2-user/pivco-arm-results/goal4x/c-reference-shim.c'),S/'c-reference-shim.c')
print(E,len(rows),'timing rows',sum(p.stat().st_size for p in E.rglob('*')if p.is_file()),'bytes')
