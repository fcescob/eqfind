use eqfind_core::linalg::argsort_quick;

pub fn argsort(v: &[f64]) -> Vec<u32> {
    argsort_quick(v).into_iter().map(|i| i as u32).collect()
}
