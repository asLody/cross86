#![allow(missing_docs)]

fn main() {
    println!("cargo:rustc-link-arg-bin=loader-linux=-nostdlib");
    println!("cargo:rustc-link-arg-bin=loader-linux=-static");
    println!("cargo:rustc-link-arg-bin=loader-linux=-no-pie");
    println!("cargo:rustc-link-arg-bin=loader-linux=-Wl,-Ttext-segment=0x10000000000");
    println!("cargo:rustc-link-arg-bin=loader-linux=-Wl,-e,_start");
}
