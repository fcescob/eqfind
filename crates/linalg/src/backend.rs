pub const SYSTEM_BLAS: bool = cfg!(all(target_os = "macos", feature = "accelerate"));

#[cfg(all(target_os = "macos", feature = "accelerate"))]
thread_local! {
    static PURE_RUST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(all(target_os = "macos", feature = "accelerate"))]
struct Restore(bool);

#[cfg(all(target_os = "macos", feature = "accelerate"))]
impl Drop for Restore {
    fn drop(&mut self) {
        PURE_RUST.set(self.0);
    }
}

#[cfg(all(target_os = "macos", feature = "accelerate"))]
pub(crate) fn system() -> bool {
    !PURE_RUST.get()
}

pub fn with_pure_rust<T>(f: impl FnOnce() -> T) -> T {
    #[cfg(all(target_os = "macos", feature = "accelerate"))]
    let _restore = Restore(PURE_RUST.replace(true));
    f()
}
