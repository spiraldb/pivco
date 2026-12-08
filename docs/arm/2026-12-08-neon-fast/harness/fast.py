from pathlib import Path
import subprocess,os,sys,shutil,tarfile,io,json,hashlib,csv
W=Path('/home/ec2-user/pivco'); D=Path('/dev/shm/pivco-neon-target'); R=Path('/home/ec2-user/pivco-arm-results/goal4x')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
cmd,ident=sys.argv[1:3]
variant=os.environ.get('VARIANT','neon')
flags='-C target-cpu=neoverse-v2 -C force-frame-pointers=yes -C target-feature='+('-sve,-sve2' if variant=='neon' else ('+sve,-sve2' if variant=='sve' else '+sve,+sve2,+sve2-bitperm'))
env=os.environ|{'RUSTUP_HOME':'/home/ec2-user/.rustup','RUSTFLAGS':flags,'CARGO_TARGET_DIR':str(D/'target'),'C_REFERENCE_LIBRARY':str(R/'c-reference-gcc-build')}
if cmd=='build':
    S=D/'source'/ident
    if not S.exists():
        S.mkdir()
        ref=sys.argv[3] if len(sys.argv)>3 else 'HEAD'
        raw=subprocess.check_output(['git','archive',ref,'src','Cargo.toml','Cargo.lock','README.md','pivco-bench','benches'],cwd=W)
        with tarfile.open(fileobj=io.BytesIO(raw)) as t:t.extractall(S)
        if ref=='HEAD':shutil.copytree(W/'src',S/'src',dirs_exist_ok=True)
    H=D/'harness'
    (H/'Cargo.toml').write_text('[package]\nname="worst-pair"\nversion="0.0.0"\nedition="2024"\n[workspace]\n[dependencies]\npivco={path="'+str(S)+'",default-features=false}\n[profile.release]\ndebug=1\n')
    with (D/'results'/f'{ident}-{variant}-build.log').open('w') as f:
        subprocess.run(['taskset','-c','8-11','cargo','+1.99.1','build','--release','--offline','--manifest-path',str(H/'Cargo.toml')],env=env,stdout=f,stderr=f,check=True)
    binary=D/'bin'/f'{ident}-{variant}';shutil.copy2(D/'target/release/worst-pair',binary)
    (D/'results'/f'{ident}-{variant}-identity.json').write_text(json.dumps(dict(binary_sha256=sha(binary),rustflags=flags,source={str(p.relative_to(S)):sha(p)for p in(S/'src').rglob('*.rs')}),indent=2))
    print('built',binary,flush=True)
else:
    phase=sys.argv[3] if len(sys.argv)>3 else 'screen'
    modes=['ph','pha','pha-auto','pha-exact'] if phase!='options' else ['fast-ph','fast-pha']
    files=sorted((W/'.bench-data/bytes').iterdir())
    if phase=='screen':files=[p for p in files if p.name in ['silesia.sao','silesia.x-ray','hits.Title','ref.cat-wiki.html','hits.CounterID.u8','ref.dna_fasta.fa','hits.MobilePhoneModel','silesia.mr','silesia.dickens','ref.mozilla']]
    elif phase=='tail':files=[p for p in files if p.name in ['silesia.sao','silesia.x-ray','hits.Title','ref.cat-wiki.html']]
    rep=os.environ.get('REP','1')
    if int(rep)%2==0:files.reverse();modes.reverse()
    out=D/'results'/f'{ident}-{variant}-{phase}-{rep}.tsv';hashes={};chashes={}
    with out.open('w') as f:
        f.write('input\tmode\tbytes\tours_size\tc_size\tours_encode_ns\tc_encode_ns\tours_decode_ns\tc_decode_ns\n');f.flush()
        for p in files:
            for mode in modes:
                stream=D/'stream.pivco'
                run=subprocess.run(['taskset','-c','4',str(D/'bin'/f'{ident}-{variant}'),str(p),mode],stdout=f,stderr=subprocess.PIPE,text=True,env=env|{'STREAM':str(stream),'CSTREAM':str(D/'cstream.pivco')})
                if run.returncode:raise RuntimeError(run.stderr)
                hashes[p.name+'/'+mode]=sha(stream)
                if os.environ.get('SAVE_STREAMS'): shutil.copy2(stream,D/'saved-streams'/f'{p.name}--{mode}.pivco')
                stream.unlink();chashes[p.name+'/'+mode]=sha(D/'cstream.pivco');(D/'cstream.pivco').unlink();f.flush()
            print(ident,variant,p.name,'complete',flush=True)
    out.with_suffix('.streams.json').write_text(json.dumps(hashes,indent=2))

    out.with_suffix('.cstreams.json').write_text(json.dumps(chashes,indent=2))
