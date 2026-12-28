//! A free pair of coordinates generates the whole square-free product
//! basis. Search for a linear dependence between it and its image under
//! multiplication by the response. Both the support and all coefficients
//! are unknown. Only an algebraically unique relation is considered.
use super::Words;
use eqfind_core::{
    Columns, Expr, Mat,
    check::{fvu, predict},
    constants::coefficient,
    linalg::{QrFactor, axpy, median, norm},
};
use std::array::from_fn;

const PIVOTS: usize = 4;
const N: usize = 4 * PIVOTS;
type Row = [f64; PIVOTS];
type Trace = [f64; N];

struct Hinge {
    p: [Row; N],
    perm: [usize; N],
}

#[inline]
fn exterior(p: Row, q: Row) -> [f64; 6] {
    [
        p[0] * q[1] - p[1] * q[0],
        p[0] * q[2] - p[2] * q[0],
        p[0] * q[3] - p[3] * q[0],
        p[1] * q[2] - p[2] * q[1],
        p[1] * q[3] - p[3] * q[1],
        p[2] * q[3] - p[3] * q[2],
    ]
}

impl Hinge {
    // Write B=[1,a,y,ay]. After pivoting on four rows B0, store -B B0^-1
    // below them. The updated pivot columns hold the elimination multipliers;
    // no inverse matrix or augmented panel is materialized.
    fn new(a: &Trace, t: &Trace) -> Option<Self> {
        let mut p: [Row; N] = from_fn(|i| [1., a[i], t[i], a[i] * t[i]]);
        let mut perm = from_fn(|k| k);
        for j in 0..PIVOTS {
            let k = (j..N).max_by(|&k, &l| p[k][j].abs().total_cmp(&p[l][j].abs()))?;
            p.swap(k, j);
            perm.swap(k, j);
            let slope = p[j][j].recip();
            if !slope.is_finite() {
                return None;
            }
            p[j][j] = 1.;
            let row = p[j].map(|v| v * slope);
            for w in &mut p[j + 1..] {
                let h = w[j];
                w[j] = 0.;
                for k in 0..PIVOTS {
                    w[k] -= row[k] * h;
                }
            }
        }
        Some(Self { p, perm })
    }

    // The Schur complement of [B, diag(b) B] has entries
    // p_ij (b_i - b_j) in pivot coordinates. Any surviving support must
    // vanish on three separate four-row minors. Expand each determinant
    // through the exterior products of two pairs of rows.
    #[inline]
    fn compatible(&self, b: &Trace) -> bool {
        let f: Row = from_fn(|j| b[self.perm[j]]);
        let row = |i: usize| {
            let v = b[self.perm[i]];
            from_fn(|j| self.p[i][j] * (v - f[j]))
        };
        let mut informative = false;
        for k in (PIVOTS..N).step_by(PIVOTS) {
            let a = exterior(row(k), row(k + 1));
            let c = exterior(row(k + 2), row(k + 3));
            let v = [a[0] * c[5], -a[1] * c[4], a[2] * c[3], a[3] * c[2], -a[4] * c[1], a[5] * c[0]];
            let sum = v.iter().sum::<f64>();
            let mass = v.iter().map(|t| t.abs()).sum::<f64>();
            informative |= mass > 0.;
            if !(sum.abs() <= 1e-8 * mass) {
                return false;
            }
        }
        informative
    }
}

struct Field<'a> {
    y: &'a [f64],
    cols: Columns,
    scale: f64,
}

impl Field<'_> {
    // Rescale each equation by the response before factoring, so a pole
    // cannot make every non-pole observation disappear. A second null
    // direction would leave the readout undetermined.
    fn relation(&self, u: &Expr, v: &Expr) -> Option<([f64; 8], [f64; 8])> {
        let n = self.y.len().min(64);
        let a = predict(u, &self.cols)?;
        let b = predict(v, &self.cols)?;
        let mut terms = Mat::from_fn(8, n, |j, i| {
            let q = if j < 4 { self.scale } else { -self.y[i] };
            let d = self.scale.max(self.y[i].abs());
            let x = if j & 1 != 0 { a[i] } else { 1. };
            let z = if j & 2 != 0 { b[i] } else { 1. };
            q / d * x * z
        });
        let sizes: [f64; 8] = from_fn(|j| norm(terms.row(j)));
        for (j, r) in terms.as_mut_slice().chunks_exact_mut(n).enumerate() {
            let f = sizes[j].recip();
            if !f.is_normal() {
                return None;
            }
            for t in r {
                *t *= f;
            }
        }
        let qr = QrFactor::pivoted_rows(&terms);
        let rank = (0..8).take_while(|&j| qr.r_col(j)[j].abs() > 1e-11).count();
        if rank != 7 {
            return None;
        }
        let mut c = [0.; 8];
        let order = qr.perm();
        let mut rhs: [f64; 7] = from_fn(|i| qr.r_col(rank)[i]);
        for j in (0..rank).rev() {
            let r = qr.r_col(j);
            let h = rhs[j] / r[j];
            c[order[j]] = h;
            axpy(-h, &r[..j], &mut rhs[..j]);
        }
        c[order[rank]] = -1.;
        let top = norm(&c[..4]);
        let bottom = norm(&c[4..]);
        (bottom > 1e-10 * top && top > 1e-10 * bottom).then_some((c, sizes))
    }

    fn recover(&self, u: Expr, v: Expr) -> Option<Expr> {
        let (c, sizes) = self.relation(&u, &v)?;
        let anchor = (4..8).max_by(|&i, &j| (c[i] / sizes[i]).abs().total_cmp(&(c[j] / sizes[j]).abs()))?;
        let unit = c[anchor] / sizes[anchor];
        for drop in [1e-10, 0.] {
            let polynomial = |j: usize| {
                let mut out = Vec::with_capacity(4);
                for k in 0..4 {
                    let i = 4 * j + k;
                    if c[i].abs() <= drop {
                        continue;
                    }
                    let coeff = c[i] / sizes[i] / unit * if j == 0 { self.scale } else { 1. };
                    if !coeff.is_finite() {
                        return None;
                    }
                    let q = if drop > 0. { coefficient(coeff).unwrap_or_else(|| Expr::float(coeff)) } else { Expr::float(coeff) };
                    out.push(match k {
                        0 => q,
                        1 => q * u.clone(),
                        2 => q * v.clone(),
                        _ => q * u.clone() * v.clone(),
                    })
                }
                (!out.is_empty()).then(|| Expr::sum(out))
            };
            let (Some(p), Some(q)) = (polynomial(0), polynomial(1)) else { continue };
            let e = p / q;
            let Some(pred) = predict(&e, &self.cols) else { continue };
            if fvu(&pred, self.y).is_some_and(|z| z < 1e-20) && pred.iter().zip(self.y).all(|(p, y)| (p - y).abs() <= 2e-8 * (y.abs() + self.scale)) {
                return Some(e);
            }
        }
        None
    }

    fn visit(&self, words: &Words<N>, t: &Trace, left: std::ops::Range<usize>, start: usize) -> Option<Expr> {
        let b = &words.book;
        for i in left {
            let Some(beam) = Hinge::new(&b.v[i], t) else { continue };
            for j in start.max(i + 1)..b.len() {
                if beam.compatible(&b.v[j])
                    && let Some(e) = self.recover(b.expr(i), b.expr(j))
                {
                    return Some(e);
                }
            }
        }
        None
    }
}

pub(crate) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if y.len() < 48 || x.cols() > 9 {
        return None;
    }
    let ids: [usize; N] = from_fn(|i| i * y.len() / N);
    let t = ids.map(|i| y[i]);
    let scale = median(&t.map(f64::abs));
    if !scale.is_normal() {
        return None;
    }
    let p = Field { y, cols: Columns::new(x), scale };
    let t = t.map(|u| u / scale);
    let mut words = Words::<N>::new(&x.select_rows(&ids));
    let d = words.book.len();
    words.grow();
    let w = words.book.len();
    if let Some(model) = p.visit(&words, &t, 1..w, 1) {
        return Some(model);
    }
    // The same total operation budget also permits an unmodified input
    // paired with a longer expression. Generate it only when needed.
    words.grow();
    p.visit(&words, &t, 1..d, w)
}
