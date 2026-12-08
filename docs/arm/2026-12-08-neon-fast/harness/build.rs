fn main(){
 println!("cargo:rerun-if-env-changed=C_REFERENCE_LIBRARY");
 println!("cargo:rustc-link-search=native={}",std::env::var("C_REFERENCE_LIBRARY").unwrap());
 println!("cargo:rustc-link-lib=static=c_reference_shim");
 println!("cargo:rustc-link-lib=static=pivco_huffman");
 println!("cargo:rustc-link-lib=m");println!("cargo:rustc-link-lib=pthread");
}
