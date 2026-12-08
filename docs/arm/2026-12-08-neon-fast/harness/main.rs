use std::{hint::black_box,path::Path,time::Instant,ffi::{c_char,c_int,CStr}};
use pivco::{ByteOptions,JointEffort};
// EXTRA_IMPORTS
unsafe extern "C" {
 fn c_ref_bound(n:usize)->usize;
 fn c_ref_encode(src:*const u8,n:usize,dst:*mut u8,out_len:*mut usize,pha:c_int,effort:c_int)->c_int;
 fn c_ref_decode(src:*const u8,n:usize,dst:*mut u8,out_len:*mut usize)->c_int;
 fn c_ref_prims()->*const c_char;
}
fn ce(src:&[u8],out:&mut[u8],pha:bool,effort:i32)->usize {let mut n=out.len();assert_eq!(unsafe{c_ref_encode(src.as_ptr(),src.len(),out.as_mut_ptr(),&mut n,pha as i32,effort)},0);n}
fn cd(src:&[u8],out:&mut[u8])->usize {let mut n=out.len();assert_eq!(unsafe{c_ref_decode(src.as_ptr(),src.len(),out.as_mut_ptr(),&mut n)},0);n}
fn batch(n:usize,f:&mut impl FnMut())->f64{let t=Instant::now();for _ in 0..n{f();}t.elapsed().as_nanos()as f64/n as f64}
fn measure(f:&mut impl FnMut())->f64{f();let mut n=1;while batch(n,f)*(n as f64)<750_000.{n*=2;}let mut s:Vec<_>=(0..7).map(|_|batch(n,f)).collect();s.sort_by(f64::total_cmp);s[3]}

fn mode(name:&str)->(ByteOptions,i32){match name {
 "ph"=>(ByteOptions::ph(),0),"pha"=>(ByteOptions::pha(),0),
 "pha-auto"=>(ByteOptions::pha().with_joint_effort(JointEffort::Auto),2),
 "pha-exact"=>(ByteOptions::pha().with_joint_effort(JointEffort::Exact),3),
 "ph-sampled"=>(ByteOptions::ph().with_sampled_histograms(true),0),
 "pha-sampled"=>(ByteOptions::pha().with_sampled_histograms(true),0),
 "shallow-d3"=>(ByteOptions::ph().with_sampled_histograms(true).with_joint_effort(JointEffort::Shallow(pivco::ShallowDepth::D3)),0),
 "fast-ph"=>(ByteOptions::fast(),0),
 "fast-pha"=>(ByteOptions::fast().with_pha(true),0),
 "fast-seg0"=>(ByteOptions::ph().with_sampled_histograms(true).with_joint_effort(JointEffort::Shallow(pivco::ShallowDepth::D3)).with_segment_blocks(0),0),
 "fast-seg16"=>(ByteOptions::ph().with_sampled_histograms(true).with_joint_effort(JointEffort::Shallow(pivco::ShallowDepth::D3)).with_segment_blocks(16),0),
 "fast-seg32"=>(ByteOptions::ph().with_sampled_histograms(true).with_joint_effort(JointEffort::Shallow(pivco::ShallowDepth::D3)).with_segment_blocks(32),0),
 "fast-seg64"=>(ByteOptions::ph().with_sampled_histograms(true).with_joint_effort(JointEffort::Shallow(pivco::ShallowDepth::D3)).with_segment_blocks(64),0),
 "op-ph"=>(ByteOptions::op_ph(),0),"op-pha"=>(ByteOptions::op_pha(),0),_=>panic!("mode")}}
fn pair(a:&mut impl FnMut(),b:&mut impl FnMut())->(f64,f64){
 let mut na=1;let mut nb=1;while batch(na,a)*(na as f64)<5e6{na*=2}while batch(nb,b)*(nb as f64)<5e6{nb*=2}
 let n=std::env::var("SAMPLES").unwrap_or("21".into()).parse().unwrap();let mut ta=Vec::new();let mut tb=Vec::new();
 for i in 0..n{if i%2==0{ta.push(batch(na,a));tb.push(batch(nb,b));}else{tb.push(batch(nb,b));ta.push(batch(na,a));}}
 ta.sort_by(f64::total_cmp);tb.sort_by(f64::total_cmp);(ta[n/2],tb[n/2])}
fn main(){
 let args:Vec<_>=std::env::args().collect();let data=std::fs::read(&args[1]).unwrap();if let Ok(stream)=std::env::var("DECODE_STREAM") { let encoded=std::fs::read(stream).unwrap();let mut decoded=vec![0;data.len()];assert_eq!(pivco::decompress_bytes_into(&encoded,&mut decoded).unwrap(),data.len());assert_eq!(decoded,data);return; }let mode_name=&args[2];let(opts,effort)=mode(mode_name);
 let enc=pivco::compress_bytes(&data,opts).unwrap();let mut dec=vec![0;data.len()];assert_eq!(pivco::decompress_bytes_into(&enc,&mut dec).unwrap(),data.len());assert_eq!(data,dec);
 if let Ok(dest)=std::env::var("STREAM"){std::fs::write(dest,&enc).unwrap();}
 let mut buf=Vec::new();
 if args.len()>4{let n=args[4].parse().unwrap();for _ in 0..n{if args[3]=="encode"{buf.clear();pivco::compress_bytes_into(black_box(&data),opts,black_box(&mut buf)).unwrap();black_box(&buf);}else{pivco::decompress_bytes_into(black_box(&enc),black_box(&mut dec)).unwrap();black_box(&dec);}}return;}
 assert_eq!(unsafe{CStr::from_ptr(c_ref_prims())}.to_str().unwrap(),"neon");
 let mut cenc=vec![0;unsafe{c_ref_bound(data.len())}];let size=ce(&data,&mut cenc,opts.pha_enabled,effort);cenc.truncate(size);if let Ok(dest)=std::env::var("CSTREAM"){std::fs::write(dest,&cenc).unwrap();}
 let mut cout=vec![0;unsafe{c_ref_bound(data.len())}];let mut cdec=vec![0;data.len()];assert_eq!(cd(&cenc,&mut cdec),data.len());assert_eq!(data,cdec);
 let(en,cen)=pair(&mut||{buf.clear();pivco::compress_bytes_into(black_box(&data),opts,black_box(&mut buf)).unwrap();black_box(&buf);},&mut||{black_box(ce(black_box(&data),black_box(&mut cout),opts.pha_enabled,effort));});
 let(de,cde)=pair(&mut||{pivco::decompress_bytes_into(black_box(&enc),black_box(&mut dec)).unwrap();black_box(&dec);},&mut||{black_box(cd(black_box(&cenc),black_box(&mut cdec)));});
 assert_eq!(buf,enc);assert_eq!(dec,data);assert_eq!(cdec,data);
 println!("{}\t{mode_name}\t{}\t{}\t{size}\t{en:.1}\t{cen:.1}\t{de:.1}\t{cde:.1}",Path::new(&args[1]).file_name().unwrap().to_str().unwrap(),data.len(),enc.len());}
