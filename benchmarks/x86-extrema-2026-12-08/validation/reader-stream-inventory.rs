use pivco_head as head;
const MODES: [&str; 12] = [
    "ph",
    "pha",
    "pha-auto",
    "pha-exact",
    "ph-sampled",
    "pha-sampled",
    "shallow-d3",
    "shallow-d2",
    "shallow-d1",
    "shallow-d0",
    "op-ph",
    "op-pha",
];

macro_rules! options {
    ($p:ident, $mode:expr) => {
        match $mode {
            "ph" => $p::ByteOptions::ph(),
            "pha" => $p::ByteOptions::pha(),
            "pha-auto" => $p::ByteOptions::pha().with_joint_effort($p::JointEffort::Auto),
            "pha-exact" => $p::ByteOptions::pha().with_joint_effort($p::JointEffort::Exact),
            "op-ph" => $p::ByteOptions::op_ph(),
            "op-pha" => $p::ByteOptions::op_pha(),
            "ph-sampled" => $p::ByteOptions::ph().with_sampled_histograms(true),
            "pha-sampled" => $p::ByteOptions::pha().with_sampled_histograms(true),
            "shallow-d3" => $p::ByteOptions::ph()
                .with_sampled_histograms(true)
                .with_joint_effort($p::JointEffort::Shallow($p::ShallowDepth::D3)),
            "shallow-d2" => $p::ByteOptions::ph()
                .with_sampled_histograms(true)
                .with_joint_effort($p::JointEffort::Shallow($p::ShallowDepth::D2)),
            "shallow-d1" => $p::ByteOptions::ph()
                .with_sampled_histograms(true)
                .with_joint_effort($p::JointEffort::Shallow($p::ShallowDepth::D1)),
            "shallow-d0" => $p::ByteOptions::ph()
                .with_sampled_histograms(true)
                .with_joint_effort($p::JointEffort::Shallow($p::ShallowDepth::D0)),
            _ => unreachable!("unknown mode"),
        }
    };
}


fn hash(b:&[u8])->u64{b.iter().fold(0xCBF2_9CE4_8422_2325,|h,&v|(h^u64::from(v)).wrapping_mul(0x100000001B3))}
fn main(){
 println!("input\twire_fnv64\tencoded_bytes\taliases\tactual_bytes_compared");
 for name in std::env::args().skip(1){
  let data=std::fs::read(format!(".bench-data/bytes/{name}")).unwrap();
  let mut groups:Vec<(Vec<u8>,Vec<&str>)>=Vec::new();
  for mode in MODES {
   let wire=head::compress_bytes(&data,options!(head,mode)).unwrap();
   if let Some((_,aliases))=groups.iter_mut().find(|(old,_)|*old==wire){aliases.push(mode)}
   else {
    assert!(!groups.iter().any(|(old,_)|hash(old)==hash(&wire)),"hash collision");
    groups.push((wire,vec![mode]));
   }
  }
  for (wire,aliases)in groups{println!("{name}\t{:016x}\t{}\t{}\ttrue",hash(&wire),wire.len(),aliases.join(","));}
 }
}
