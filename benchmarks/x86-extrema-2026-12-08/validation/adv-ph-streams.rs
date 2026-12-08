use pivco_head as p;
fn main(){
 let data=std::fs::read(".bench-data/bytes/hits.AdvEngineID.u8").unwrap();
 let a=p::compress_bytes(&data,p::ByteOptions::ph()).unwrap();
 let b=p::compress_bytes(&data,p::ByteOptions::ph().with_sampled_histograms(true)).unwrap();
 assert_eq!(a,b);
 println!("AdvEngineID PH and PH-sampled have byte-for-byte identical {}-byte streams",a.len());
}
