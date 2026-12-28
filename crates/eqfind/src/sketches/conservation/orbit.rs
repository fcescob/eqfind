//! If the observed gain is affine up to a free bias, dividing an
//! oscillatory trace into the measurements and into a unit column
//! gives collinear projections off the axes. Test the short directions
//! before assembling a full nonlinear design.
use super::*;
pub(super) struct Orbit<'a> {
    x: &'a Mat,
    y: &'a [f64],
    q: [[f64; 18]; 4],
    book: Dictionary<18>,
}
impl<'a> Orbit<'a> {
    pub(super) fn new(x: &'a Mat, y: &'a [f64]) -> Self {
        let b = Dictionary::new(x);
        let m = b.len();
        let a = Mat::from_fn(m, 18, |i, j| b.v[i][j]);
        let qr = QrFactor::pivoted_rows(&a);
        let q = from_fn(|i| {
            let mut v = [0.; 18];
            v[m + i] = 1.;
            qr.apply_q(&mut v);
            v
        });
        Self { x, y, q, book: b }
    }
    fn fit_clock(&self, z: &[f64], clock: Expr) -> Option<Expr> {
        let cols = Columns::new(self.x);
        let a = predict(&clock, &cols)?;
        let d = self.x.cols();
        let m = Mat::from_fn(z.len(), d + 2, |i, j| {
            if j == d + 1 {
                1.
            } else if j == d {
                a[i]
            } else {
                a[i] * self.x[(i, j)]
            }
        });
        let c = sparse(&m, z)?;
        let mut bias = Expr::zero();
        let mut terms = vec![];
        for (i, w) in c {
            if i == d + 1 {
                bias = coeff(w)
            } else if i == d {
                terms.push(coeff(w))
            } else {
                terms.push(coeff(w) * Expr::sym(i))
            }
        }
        if terms.is_empty() {
            return None;
        }
        let law = Expr::sum(terms) * clock + bias;
        Some(law)
    }
    fn test(&self, z: &[f64], h: usize) -> Option<Expr> {
        let b = &self.book;
        let u = &b.v[h];
        let r = from_fn::<_, 18, _>(|i| u[i].recip());
        let v = from_fn::<_, 18, _>(|i| r[i] * z[i]);
        let p = from_fn::<_, 4, _>(|i| dot(&self.q[i], &v));
        let q = from_fn::<_, 4, _>(|i| dot(&self.q[i], &r));
        let fit = dot(&q, &p) / dot(&q, &q);
        let scale = 1e-7 * (norm(&v) + fit.abs() * norm(&r));
        if !fit.is_finite() || p.iter().zip(q).any(|(x, y)| (x - fit * y).abs() > scale) {
            return None;
        }
        let clock = b.expr(h);
        self.fit_clock(z, clock.clone()).or_else(|| self.fit_clock(z, crate::contact::rounded_powers(&clock)?))
    }
    fn visit(&mut self, z: &[f64], id: usize, level: usize) -> Option<Expr> {
        for op in [Sin, Cos, Exp, Tan] {
            let Some(k) = self.book.unary(id, op) else { continue };
            if let Some(e) = self.test(z, k) {
                return Some(e);
            }
            if level > 1
                && let Some(e) = self.visit(z, k, level - 1)
            {
                return Some(e);
            }
            self.book.nodes.truncate(k);
            self.book.v.truncate(k);
        }
        None
    }
    pub(super) fn fit(&mut self, p: &Exposure) -> Option<Expr> {
        let d = self.x.cols();
        let z = &p.signal;
        let wide = !p.stack.is_empty();
        for i in 1..=d {
            let start = self.book.len();
            for op in [Inv, Square, Cube, Root, Log, Exp, Sin, Cos] {
                self.book.unary(i, op);
            }
            let end = self.book.len();
            for h in std::iter::once(i).chain(start..end) {
                for j in 1..=d {
                    if h == j {
                        continue;
                    }
                    for op in [Mul, Div, Sum, Diff] {
                        if h != i && op != Mul && op != Div {
                            continue;
                        }
                        let Some(a) = self.book.append(op, h, j) else { continue };
                        let depth = if h == i && wide { 3 } else { 1 };
                        if let Some(rhs) = self.visit(z, a, depth)
                            && let Some(e) = p.check(self.x, self.y, rhs)
                        {
                            return Some(e);
                        }
                        self.book.nodes.truncate(a);
                        self.book.v.truncate(a);
                    }
                }
            }
            self.book.nodes.truncate(start);
            self.book.v.truncate(start);
        }
        None
    }
}
