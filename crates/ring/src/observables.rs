use eqfind_core::Mat;
use eqfind_core::iter::combinations_with_replacement;

pub(crate) fn words(k: usize, order: usize) -> Vec<Vec<usize>> {
    (0..=order).flat_map(|j| combinations_with_replacement(k, j)).collect()
}

pub(crate) fn monomial_plan(k: usize, degree: usize) -> Vec<(usize, usize)> {
    let terms = words(k, degree);
    let mut starts = vec![0; degree + 2];
    for w in &terms {
        starts[w.len() + 1] += 1;
    }
    for j in 0..=degree {
        starts[j + 1] += starts[j];
    }
    terms[1..]
        .iter()
        .map(|w| {
            let (prefix, last) = w.split_at(w.len() - 1);
            let shorter = &terms[starts[prefix.len()]..starts[prefix.len() + 1]];
            let at = shorter.binary_search_by(|v| v.as_slice().cmp(prefix)).expect("prefix of a sorted word is a word");
            (starts[prefix.len()] + at, last[0])
        })
        .collect()
}

#[inline]
pub(crate) fn monomial_row(plan: &[(usize, usize)], u: &[f64], out: &mut [f64]) {
    out[0] = 1.;
    for (i, &(prefix, last)) in plan.iter().enumerate() {
        out[i + 1] = out[prefix] * u[last];
    }
}

pub(crate) fn monomials(u: &Mat, degree: usize) -> Mat {
    let plan = monomial_plan(u.cols(), degree);
    let mut h = Mat::zeros(u.rows(), plan.len() + 1);
    for i in 0..u.rows() {
        monomial_row(&plan, u.row(i), h.row_mut(i));
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_follow_lexicographic_order() {
        assert_eq!(words(2, 2), [vec![], vec![0], vec![1], vec![0, 0], vec![0, 1], vec![1, 1]]);
        assert_eq!(words(3, 0), [Vec::<usize>::new()]);
        assert_eq!(words(0, 2), [Vec::<usize>::new()]);
        assert_eq!(words(8, 2).len(), 45);
    }

    #[test]
    fn monomials_multiply_prefixes() {
        let u = Mat::from_rows(&[[2., 3., 5.], [-1., 0.5, 4.]]);
        let h = monomials(&u, 3);
        for (j, w) in words(3, 3).iter().enumerate() {
            for i in 0..2 {
                let value: f64 = w.iter().map(|&c| u[(i, c)]).product();
                assert_eq!(h[(i, j)], value, "{w:?}");
            }
        }
    }
}
