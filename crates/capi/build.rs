fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    // Clients linked to a file by absolute path must not record the build directory.
    let name = match std::env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("linux") => "-soname,libeqfind_c.so",
        Ok("macos") => "-install_name,@rpath/libeqfind_c.dylib",
        _ => return,
    };
    println!("cargo::rustc-link-arg-cdylib=-Wl,{name}");
}
