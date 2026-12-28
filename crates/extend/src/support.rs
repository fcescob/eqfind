use std::collections::HashMap;
use std::collections::hash_map::Entry;

use eqfind_core::Mat;

pub(crate) fn distinct(x: &Mat, y: &[f64]) -> Option<Vec<usize>> {
    let mut seen: HashMap<Vec<u64>, usize> = HashMap::with_capacity(x.rows());
    let mut first = Vec::with_capacity(x.rows());
    for (i, row) in x.row_iter().enumerate() {
        match seen.entry(row.iter().map(|v| (v + 0.0).to_bits()).collect()) {
            Entry::Occupied(slot) => {
                if y[*slot.get()] != y[i] {
                    return None;
                }
            }
            Entry::Vacant(slot) => {
                slot.insert(i);
                first.push(i);
            }
        }
    }
    Some(first)
}

pub(crate) fn select(values: &[f64], rows: &[usize]) -> Vec<f64> {
    rows.iter().map(|&i| values[i]).collect()
}
