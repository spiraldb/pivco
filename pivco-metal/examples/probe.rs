// SPDX-License-Identifier: Apache-2.0
#[cfg(all(feature = "metal", target_os = "macos"))]
fn main() -> pivco::Result<()> {
    let Some(device) = pivco_metal::MetalDevice::system_default()? else {
        eprintln!("SKIP: this host exposes no Metal device");
        std::process::exit(77);
    };
    device.check_abi()?;
    println!(
        "Metal device and descriptor ABI verified on {}",
        device.name()
    );
    Ok(())
}
#[cfg(not(all(feature = "metal", target_os = "macos")))]
fn main() {
    eprintln!("Enable metal on macOS");
    std::process::exit(77);
}
