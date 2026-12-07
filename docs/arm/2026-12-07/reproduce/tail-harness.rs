use std::{hint::black_box,path::Path,time::Instant,ffi::{c_char,c_int,CStr}};
use pivco::{ByteOptions,JointEffort};
// EXTRA_IMPORTS
unsafe extern "C" {
 fn c_ref_bound(n:usize)->usize;
 fn c_ref_encode(src:*const u8,n:usize,dst:*mut u8,out_len:*mut usize,pha:c_int,effort:c_int)->c_int;
 fn c_ref_decode(src:*const u8,n:usize,dst:*mut u8,out_len:*mut usize)->c_int;
 fn c_ref_prims()->*const c_char;
}
fn ce(src:&[u8],out:&mut[u8],pha:bool)->usize {let mut n=out.len();assert_eq!(unsafe{c_ref_encode(src.as_ptr(),src.len(),out.as_mut_ptr(),&mut n,pha as i32,0)},0);n}
fn cd(src:&[u8],out:&mut[u8])->usize {let mut n=out.len();assert_eq!(unsafe{c_ref_decode(src.as_ptr(),src.len(),out.as_mut_ptr(),&mut n)},0);n}
fn batch(n:usize,f:&mut impl FnMut())->f64{let t=Instant::now();for _ in 0..n{f();}t.elapsed().as_nanos()as f64/n as f64}
fn measure(f:&mut impl FnMut())->f64{f();let mut n=1;while batch(n,f)*(n as f64)<750_000.{n*=2;}let mut s:Vec<_>=(0..7).map(|_|batch(n,f)).collect();s.sort_by(f64::total_cmp);s[3]}
fn modes()->Vec<(String,String,ByteOptions)> {
 // MODES
}
fn main(){
 let args:Vec<_>=std::env::args().collect();let all_modes=modes();
 if args[1]=="--profile" {
  let input=std::fs::read(&args[2]).unwrap();let options=all_modes.iter().find(|(m,c,_)|m==&args[3]&&c==&args[4]).unwrap().2;
  let encoded=pivco::compress_bytes(&input,options).unwrap();let mut out=vec![0;input.len()];pivco::decompress_bytes_into(&encoded,&mut out).unwrap();assert_eq!(out,input);
  let n=args[6].parse::<usize>().unwrap();let mut buf=Vec::new();for _ in 0..n {if args[5]=="encode" {buf.clear();pivco::compress_bytes_into(black_box(&input),options,black_box(&mut buf)).unwrap();black_box(&buf);}else{pivco::decompress_bytes_into(black_box(&encoded),black_box(&mut out)).unwrap();black_box(&out);}}
  println!("profile {} {} {} {} iterations={n} input={} encoded={}",args[2],args[3],args[4],args[5],input.len(),encoded.len());return;
 }
 let root=Path::new(&args[1]);let dest=Path::new(&args[2]);let reverse=args.get(3).is_some_and(|x|x=="reverse");
 assert_eq!(unsafe{CStr::from_ptr(c_ref_prims())}.to_str().unwrap(),"neon");
 let mut inputs:Vec<_>=std::fs::read_dir(root).unwrap().map(|x|x.unwrap().path()).filter(|x|x.is_file()).collect();inputs.sort();if reverse{inputs.reverse();}
 let mut modes=all_modes;if reverse{modes.reverse();}
 println!("input\tmode\tchoice\tbytes\tencoded\treader\tencode_ns\tdecode_ns");
 for path in inputs {
  let name=path.file_name().unwrap().to_str().unwrap();if std::env::var_os("TAIL_ONLY").is_some()&&!name.contains("silesia.sao")&&!name.contains("silesia.x-ray"){continue;}
  let input=std::fs::read(&path).unwrap();let dir=dest.join(name);std::fs::create_dir_all(&dir).unwrap();let mut readers:Vec<(Vec<u8>,f64)>=Vec::new();
  let c_anchor=|position:&str| { for pha in [false,true] {let mut encoded=vec![0;unsafe{c_ref_bound(input.len())}];let len=ce(&input,&mut encoded,pha);encoded.truncate(len);let mut output=vec![0;unsafe{c_ref_bound(input.len())}];let mut decoded=vec![0;input.len()];assert_eq!(cd(&encoded,&mut decoded),input.len());assert_eq!(input,decoded);
    let en=measure(&mut||{black_box(ce(black_box(&input),black_box(&mut output),pha));});let de=measure(&mut||{black_box(cd(black_box(&encoded),black_box(&mut decoded)));});assert_eq!(&output[..len],encoded);assert_eq!(decoded,input);
    std::fs::write(dir.join(format!("c-{}.pivco",if pha{"pha"}else{"ph"})),&encoded).unwrap();println!("{name}\tc-{}\t{position}\t{}\t{len}\t0\t{en:.1}\t{de:.1}",if pha{"pha"}else{"ph"},input.len());
  }};c_anchor("before");
  for (mode,choice,opts) in &modes {
   let encoded=pivco::compress_bytes(&input,*opts).unwrap();let mut decoded=vec![0;input.len()];assert_eq!(pivco::decompress_bytes_into(&encoded,&mut decoded).unwrap(),input.len());assert_eq!(decoded,input,"{name}/{mode}/{choice}");
   let (reader,de)=if let Some(i)=readers.iter().position(|(x,_)|x==&encoded){(i,readers[i].1)}else{let t=measure(&mut||{pivco::decompress_bytes_into(black_box(&encoded),black_box(&mut decoded)).unwrap();black_box(&decoded);});let i=readers.len();readers.push((encoded.clone(),t));(i,t)};
   let mut buf=Vec::new();let en=measure(&mut||{buf.clear();pivco::compress_bytes_into(black_box(&input),*opts,black_box(&mut buf)).unwrap();black_box(&buf);});assert_eq!(buf,encoded);assert_eq!(decoded,input);
   std::fs::write(dir.join(format!("{mode}-{choice}.pivco")),&encoded).unwrap();println!("{name}\t{mode}\t{choice}\t{}\t{}\t{reader}\t{en:.1}\t{de:.1}",input.len(),encoded.len());
  }
  c_anchor("after");
 }
}
