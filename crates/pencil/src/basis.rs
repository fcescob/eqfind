use std::collections::HashMap;

use eqfind_core::iter::combinations_with_replacement;
use eqfind_npyrand::Generator;

use crate::qr::{Cols, Pivoted};
use crate::support::column_norm_pairwise;

pub(crate) struct Basis {
    pub words: Vec<Vec<usize>>,
    pub raw: Cols,
    pub scale: Vec<f64>,
    pub transform: Pivoted,
    pub m: Cols,
}

fn words(d: usize, width: usize, degree: usize, window: usize) -> Vec<Vec<usize>> {
    let mut words: Vec<Vec<usize>> = vec![Vec::new()];
    for k in 1..=degree {
        let layer = combinations_with_replacement(d, k);
        if words.len() + layer.len() > width {
            let (pure, mixed): (Vec<_>, Vec<_>) = layer.into_iter().partition(|word| word[0] == word[k - 1]);
            if words.len() + pure.len() <= width {
                words.extend(pure);
                let indices = Generator::new(632).permutation(mixed.len());
                let slots = width - words.len();
                words.extend((0..slots).map(|s| mixed[indices[(s + window * slots) % mixed.len()]].clone()));
            }
            break;
        }
        words.extend(layer);
    }
    words
}

impl Basis {
    pub fn new(unit: &Cols, width: usize, degree: usize, window: usize) -> Basis {
        let n = unit.rows();
        let words = words(unit.cols(), width, degree, window);
        let mut raw = Cols::zeros(n, words.len());
        raw.col_mut(0).fill(1.);
        let mut index: HashMap<&[usize], usize> = HashMap::with_capacity(words.len());
        index.insert(&words[0], 0);
        let mut column = vec![0.; n];
        for (j, word) in words.iter().enumerate().skip(1) {
            let (last, prefix) = word.split_last().expect("monomials past the first have a factor");
            let source = raw.col(index[prefix]);
            for ((c, s), x) in column.iter_mut().zip(source).zip(unit.col(*last)) {
                *c = s * x;
            }
            raw.col_mut(j).copy_from_slice(&column);
            index.insert(word, j);
        }
        let mut squares = Vec::with_capacity(n);
        let mut scale = Vec::with_capacity(words.len());
        for col in raw.columns_mut() {
            let length = column_norm_pairwise(col, &mut squares);
            let length = if length == 0. { 1. } else { length };
            col.iter_mut().for_each(|v| *v /= length);
            scale.push(length);
        }
        let transform = Pivoted::new(raw.clone());
        let m = transform.basis();
        Basis { words, raw, scale, transform, m }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_layers_come_in_lexicographic_order() {
        assert_eq!(words(2, 6, 2, 0), [vec![], vec![0], vec![1], vec![0, 0], vec![0, 1], vec![1, 1]]);
        assert_eq!(words(2, 10, 1, 0), [vec![], vec![0], vec![1]]);
        assert_eq!(words(3, 5, 2, 0), [vec![], vec![0], vec![1], vec![2]]);
    }

    #[test]
    fn a_partial_layer_keeps_pure_powers_and_windows_the_mixed_terms() {
        let first = words(3, 8, 2, 0);
        assert_eq!(first[..7], [vec![], vec![0], vec![1], vec![2], vec![0, 0], vec![1, 1], vec![2, 2]]);
        let second = words(3, 8, 2, 1);
        let third = words(3, 8, 2, 2);
        let picked: Vec<&Vec<usize>> = [&first, &second, &third].iter().map(|w| &w[7]).collect();
        assert_eq!(picked, [&vec![0, 1], &vec![1, 2], &vec![0, 2]]);
    }

    #[test]
    fn columns_are_unit_monomials_with_an_orthonormal_span() {
        let n = 30;
        let mut unit = Cols::zeros(n, 2);
        for t in 0..n {
            unit.col_mut(0)[t] = 0.5 + 0.01 * t as f64;
            unit.col_mut(1)[t] = 1. / (1. + t as f64);
        }
        let basis = Basis::new(&unit, 10, 3, 0);
        assert_eq!(basis.words.len(), 10);
        let j = basis.words.iter().position(|w| w == &[0, 1, 1]).unwrap();
        for t in 0..n {
            let value = unit.col(0)[t] * unit.col(1)[t] * unit.col(1)[t];
            assert!((basis.raw.col(j)[t] * basis.scale[j] - value).abs() < 1e-15);
        }
        assert_eq!(basis.m.cols(), basis.transform.rank);
        for a in 0..basis.m.cols() {
            for b in 0..=a {
                let dot = eqfind_core::linalg::dot(basis.m.col(a), basis.m.col(b));
                assert!((dot - f64::from(u8::from(a == b))).abs() < 1e-12);
            }
        }
    }
}
