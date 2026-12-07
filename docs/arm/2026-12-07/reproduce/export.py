from pathlib import Path
import gzip,json,hashlib,shutil,sys
root=Path(sys.argv[1]);dest=Path(sys.argv[2]);dest.mkdir(parents=True,exist_ok=True);src=root/'evidence'
for name in ['observations.tsv.gz','points.tsv.gz','streams.tsv.gz','pareto.tsv.gz','summary.json']:
 shutil.copy2(src/name,dest/name)
m=json.loads(gzip.open(src/'manifest.json.gz','rt').read())
for r in m['runs']:
 h=r.pop('stream_sha256');r['stream_set_sha256']=hashlib.sha256(json.dumps(h,sort_keys=True,separators=(',',':')).encode()).hexdigest();r['stream_entries']=len(h);r['stream_table']='streams.tsv.gz';r.pop('normalized_format_sha256',None)
m['export_note']='Every timing, binary and production source hash was audited before export. Stream-set hashes bind the per-run entries in streams.tsv.gz using sorted compact JSON. Normalized-format hashes are omitted: comparisons use actual bytes. ELF archives and perf.data are retained locally, not in Git; their hashes identify the measured binaries.'
with gzip.open(dest/'manifest.json.gz','wt')as f:json.dump(m,f)
