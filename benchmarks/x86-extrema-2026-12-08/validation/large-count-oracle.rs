use pivco_base as b;
use pivco_head as h;
fn main() {
    let mut seed = 0x87a5_93bd_c217_104fu64;
    for case in 0..2048usize {
        let active = 2 + case % 255;
        let mut counts = [0u64; 256];
        for i in 0..active {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let value = match case % 8 {
                0 => u64::MAX,
                1 => u64::MAX >> (i % 64),
                2 => (1u64 << 15).saturating_sub((i % 3) as u64),
                3 => seed.max(1),
                4 => 1,
                5 => 1u64 << (i % 64),
                6 => (seed & 0x7fff).max(1),
                _ => if i == 0 { u64::MAX } else { (i as u64).max(1) },
            };
            counts[(i * 73 + 19) & 255] = value;
        }
        let bt = b::PivcoTree::from_histogram_with_effort(&counts, b::PivcoTreeMode::Huffman, true,
            b::JointEffort::Shallow(b::ShallowDepth::D3), case & 1 == 0, 32768);
        let ht = h::PivcoTree::from_histogram_with_effort(&counts, h::PivcoTreeMode::Huffman, true,
            h::JointEffort::Shallow(h::ShallowDepth::D3), case & 1 == 0, 32768);
        assert_eq!(bt.code_lens(), ht.code_lens(), "case {case}, active {active}");
        assert_eq!(format!("{:?}", b::inspect::tree_nodes(&bt)), format!("{:?}", h::inspect::tree_nodes(&ht)), "tree case {case}");
    }
    println!("2048 adversarial histograms match old code lengths and complete tree shapes, including u64::MAX and scaling boundaries");
}
