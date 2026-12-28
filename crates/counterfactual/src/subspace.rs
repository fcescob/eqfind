use eqfind_core::Mat;
use eqfind_core::iter::combinations_with_replacement;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Partial {
    pub(crate) column: usize,
    pub(crate) variable: usize,
    pub(crate) factor: f64,
    pub(crate) lower: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Terms {
    pub(crate) rank: usize,
    pub(crate) products: Vec<(usize, usize)>,
    pub(crate) partials: Vec<Partial>,
}

impl Terms {
    pub(crate) fn new(rank: usize, degree: usize) -> Terms {
        let mut columns: Vec<Vec<usize>> = vec![Vec::new()];
        let mut products = Vec::new();
        let mut partials = Vec::new();
        for k in 1..=degree {
            for term in combinations_with_replacement(rank, k) {
                let index = columns.len();
                let find = |t: &[usize]| columns.iter().position(|c| c == t).expect("a shorter monomial precedes");
                products.push((find(&term[..k - 1]), term[k - 1]));
                let mut at = 0;
                while at < k {
                    let j = term[at];
                    let count = term[at..].iter().take_while(|&&v| v == j).count();
                    let mut lower = term.clone();
                    lower.remove(at);
                    partials.push(Partial { column: index, variable: j, factor: count as f64, lower: find(&lower) });
                    at += count;
                }
                columns.push(term);
            }
        }
        Terms { rank, products, partials }
    }

    pub(crate) fn width(&self) -> usize {
        self.products.len() + 1
    }
}

#[cfg(test)]
fn design(z: &Mat, terms: &Terms) -> Mat {
    debug_assert_eq!(z.cols(), terms.rank);
    let mut a = Mat::zeros(z.rows(), terms.width());
    for i in 0..z.rows() {
        design_row(z.row(i), terms, a.row_mut(i));
    }
    a
}

#[inline]
pub(crate) fn design_row(z: &[f64], terms: &Terms, out: &mut [f64]) {
    out[0] = 1.;
    for (i, &(p, j)) in terms.products.iter().enumerate() {
        out[i + 1] = out[p] * z[j];
    }
}

pub(crate) fn gradient(terms: &Terms, a: &Mat, beta: &Mat) -> Mat {
    let n = a.rows();
    let mut g = Mat::zeros(n, terms.rank);
    for row in 0..n {
        let (ar, br) = (a.row(row), beta.row(row));
        let out = g.row_mut(row);
        for p in &terms.partials {
            out[p.variable] += (p.factor * br[p.column]) * ar[p.lower];
        }
    }
    g
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recurrence_matches_monomial_layout() {
        let t = Terms::new(2, 2);
        assert_eq!(t.products, [(0, 0), (0, 1), (1, 0), (1, 1), (2, 1)]);
        let p: Vec<_> = t.partials.iter().map(|p| (p.column, p.variable, p.factor as usize, p.lower)).collect();
        assert_eq!(p, [(1, 0, 1, 0), (2, 1, 1, 0), (3, 0, 2, 1), (4, 0, 1, 2), (4, 1, 1, 1), (5, 1, 2, 2)]);
    }

    #[test]
    fn gradient_differentiates_the_design() {
        let terms = Terms::new(3, 3);
        let z = Mat::from_rows(&[[0.3, -0.7, 1.1], [0.9, 0.2, -0.4]]);
        let a = design(&z, &terms);
        let coef: Vec<f64> = (0..terms.width()).map(|i| 0.1 * (i as f64 + 1.)).collect();
        let beta = Mat::from_fn(2, terms.width(), |_, i| coef[i]);
        let g = gradient(&terms, &a, &beta);
        let h = 1e-6;
        for row in 0..2 {
            for j in 0..3 {
                let mut up = z.row(row).to_vec();
                let mut down = up.clone();
                up[j] += h;
                down[j] -= h;
                let value = |p: &[f64]| {
                    let mut out = vec![0.; terms.width()];
                    design_row(p, &terms, &mut out);
                    out.iter().zip(&coef).map(|(a, c)| a * c).sum::<f64>()
                };
                let numeric = (value(&up) - value(&down)) / (2. * h);
                assert!((g[(row, j)] - numeric).abs() < 1e-8, "{} vs {numeric}", g[(row, j)]);
            }
        }
    }
}
