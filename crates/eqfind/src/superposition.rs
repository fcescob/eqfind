use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::linalg::{all_finite, dot, lstsq, lstsq_gelsy, max_abs, norm, qr_complete};
use eqfind_core::{Columns, Expr, Mat};

use crate::descent::screen::misses;

const CHECKS: usize = 8;

struct Space<'a> {
    cols: Columns,
    y: &'a [f64],
    square: Vec<f64>,
    terms: Vec<Expr>,
    design: Mat,
    contrasts: Mat,
}

impl<'a> Space<'a> {
    fn new(x: &Mat, y: &'a [f64]) -> Option<Self> {
        let cols = Columns::new(x);
        let axes = Expr::inputs(x.cols());
        let mut terms = vec![Expr::one()];
        terms.extend(axes.iter().cloned());
        for (i, u) in axes.iter().enumerate() {
            for v in &axes[..=i] {
                terms.push(u * v);
            }
            terms.extend([u.sin(), u.cos()]);
            if cols.col(i).iter().all(|v| *v >= 0.) {
                terms.push(u.sqrt());
            }
            if !cols.col(i).contains(&0.) {
                terms.push(u.abs().log());
            }
            if max_abs(cols.col(i)) < 30. {
                terms.push(u.exp());
            }
        }
        let p = terms.len();
        let width = p + x.cols() + 1;
        if width + CHECKS + 1 > y.len() {
            return None;
        }
        let square: Vec<_> = y.iter().map(|t| t * t).collect();
        let mut design = Mat::zeros(y.len(), width + 1);
        for (j, term) in terms.iter().enumerate() {
            let v = predict(term, &cols)?;
            design.set_col(j, &v);
            if j <= x.cols() {
                for i in 0..y.len() {
                    design[(i, p + j)] = y[i] * v[i];
                }
            }
        }
        design.set_col(width, &square);
        if !design.is_finite() {
            return None;
        }
        let q = qr_complete(&design).0;
        let contrasts = Mat::from_fn(y.len() - p, y.len(), |i, j| q[(j, p + i)]);
        Some(Self { cols, y, square, terms, design, contrasts })
    }

    fn read(&self, extra: &[Expr], root: bool) -> Option<Expr> {
        let p = self.terms.len();
        let h = self.cols.dimension() + 1;
        let width = p + extra.len();
        let mut a = Mat::from_fn(self.y.len(), width + if root { h } else { 0 }, |i, j| {
            if j < p {
                self.design[(i, j)]
            } else if j >= width {
                self.design[(i, j - extra.len())]
            } else {
                0.
            }
        });
        for (j, t) in extra.iter().enumerate() {
            a.set_col(p + j, &predict(t, &self.cols)?);
        }
        let mut base = Expr::zero();
        let mut sign = 1i64;
        let mut rhs = self.y.to_vec();
        if root {
            let coeff = sparse(&a, &self.square)?;
            let mut pieces = Vec::new();
            for (j, c) in coeff {
                if j >= width {
                    pieces.push(constant(c * 0.5) * &self.terms[j - width]);
                }
            }
            base = Expr::sum(pieces);
            let b = predict(&base, &self.cols)?;
            for (t, v) in rhs.iter_mut().zip(b) {
                *t -= v;
            }
            if rhs.iter().all(|t| *t <= 0.) {
                sign = -1;
            } else if rhs.iter().any(|t| *t < 0.) {
                return None;
            }
            for t in &mut rhs {
                *t *= *t;
            }
            a = a.select_cols(&(0..width).collect::<Vec<_>>());
        }
        let coefficients = sparse(&a, &rhs)?;
        if !coefficients.iter().any(|(i, _)| *i >= p) {
            return None;
        }
        let term = |i: usize| if i < p { &self.terms[i] } else { &extra[i - p] };
        for number in [constant as fn(f64) -> Expr, Expr::float] {
            let inner = Expr::sum(coefficients.iter().map(|&(i, c)| number(c) * term(i)));
            let law = if root { &base + &(sign * &inner.sqrt()) } else { inner };
            if predict(&law, &self.cols).and_then(|v| fvu(&v, self.y)).is_some_and(|e| e <= 1e-22) {
                return Some(law);
            }
        }
        None
    }

    fn pairs(&self) -> Option<Expr> {
        let d = self.cols.dimension();
        let mut lines = [Vec::new(), Vec::new()];
        let mut buffer = vec![0.; self.y.len()];
        let mut sketches = vec![0.; d + CHECKS + 2];
        for word in words(d) {
            word.fill(&self.cols, &mut buffer);
            if !buffer.iter().all(|t| t.is_finite()) {
                continue;
            }
            let scale = norm(&buffer);
            if !scale.is_finite() || scale == 0. {
                continue;
            }
            for (v, q) in sketches.iter_mut().zip(self.contrasts.row_iter()) {
                *v = dot(q, &buffer);
            }
            for (k, offset) in [0, d + 1].into_iter().enumerate() {
                let a = sketches[offset];
                let v = &sketches[offset + 1..][..CHECKS];
                let peak = max_abs(v);
                if peak < 1e-9 * scale {
                    if a.abs() > 1e-8 * scale
                        && let Some(law) = self.read(&[word.expr()], k == 1)
                    {
                        return Some(law);
                    }
                    continue;
                }
                let pivot = v.iter().position(|t| t.abs() == peak)?;
                let unit = v[pivot];
                let trace = std::array::from_fn(|i| v[i] / unit);
                lines[k].push(Line { pivot, trace, along: a / unit, word });
            }
        }
        for (k, list) in lines.iter_mut().enumerate() {
            list.sort_unstable_by(|a, b| a.pivot.cmp(&b.pivot).then_with(|| a.key().total_cmp(&b.key())));
            for (i, a) in list.iter().enumerate() {
                for b in &list[i + 1..] {
                    if b.pivot != a.pivot || b.key() - a.key() > 1e-7 {
                        break;
                    }
                    if (a.along - b.along).abs() < 1e-9 || !a.trace.iter().zip(b.trace).all(|(u, v)| (u - v).abs() < 1e-7) {
                        continue;
                    }
                    if let Some(law) = self.read(&[a.word.expr(), b.word.expr()], k == 1) {
                        return Some(law);
                    }
                }
            }
        }
        None
    }

    fn modules(&self) -> Option<Expr> {
        let d = self.cols.dimension();
        let rows = 3 * d + 12;
        if self.contrasts.rows() < rows + d + 1 {
            return None;
        }
        let projection = self.contrasts.slice_rows(0, rows + d + 1);
        let targets = [self.contrasts.slice_rows(0, rows).matvec(self.y), self.contrasts.slice_rows(d + 1, rows + d + 1).matvec(&self.square)];
        let axes = Expr::inputs(d);
        let regular: Vec<_> = (0..d).filter(|&i| !self.cols.col(i).contains(&0.)).collect();
        let map = |i: usize, f: fn(f64) -> f64| self.cols.col(i).iter().map(|&t| f(t)).collect::<Vec<_>>();
        let waves: Vec<_> = (0..d).flat_map(|i| [map(i, f64::sin), map(i, f64::cos)]).collect();
        let logs: Vec<_> = regular.iter().map(|&i| map(i, |t| t.abs().ln())).collect();
        let sums: [fn(f64, f64) -> f64; 6] = [|u, v| u + v, |u, v| u - v, |u, v| u * u + v, |u, v| u * u - v, |u, v| u + v * v, |u, v| u - v * v];
        for (i, u) in axes.iter().enumerate() {
            for (j, v) in axes.iter().enumerate() {
                if i == j || self.cols.col(j).contains(&0.) {
                    continue;
                }
                let (a, b) = (self.cols.col(i), self.cols.col(j));
                let terms = || {
                    let carrier = u / v;
                    let mut terms: Vec<_> = axes.iter().flat_map(|x| [u * &x.sin(), u * &x.cos()]).collect();
                    terms.extend(regular.iter().map(|&k| &carrier * &axes[k].abs().log()));
                    for t in [u + v, u - v, &u.powi(2) + v, &u.powi(2) - v, u + &v.powi(2), u - &v.powi(2)] {
                        terms.push(&carrier * &t.abs().log());
                    }
                    terms
                };
                let count = waves.len() + logs.len() + sums.len();
                let mut block = Mat::zeros(count, self.y.len());
                let mut kept = Vec::new();
                for k in 0..count {
                    let row = block.row_mut(kept.len());
                    for (r, w) in row.iter_mut().enumerate() {
                        *w = if k < waves.len() {
                            a[r] * waves[k][r]
                        } else {
                            let k = k - waves.len();
                            a[r] / b[r] * if k < logs.len() { logs[k][r] } else { sums[k - logs.len()](a[r], b[r]).abs().ln() }
                        };
                    }
                    let size = norm(row);
                    if all_finite(row) && size > 0. && size.is_finite() {
                        row.iter_mut().for_each(|w| *w /= size);
                        kept.push(k);
                    }
                }
                for k in kept.len()..count {
                    block.row_mut(k).fill(0.);
                }
                let block = block.t();
                let signatures = projection.matmul(&block);
                for (offset, observed, rhs) in [(0, self.y, &targets[0]), (d + 1, self.square.as_slice(), &targets[1])] {
                    if norm(rhs) < 1e-10 * norm(observed) {
                        continue;
                    }
                    let a = signatures.slice_rows(offset, offset + rows);
                    let columns = a.select_cols(&(0..kept.len()).collect::<Vec<_>>());
                    if misses(&columns, rhs, 1e-8 * norm(rhs)) {
                        continue;
                    }
                    let Ok(fit) = lstsq_gelsy(&a, rhs, Some(1e-11)) else { continue };
                    let defect: Vec<_> = a.matvec(&fit.x).iter().zip(rhs).map(|(p, t)| p - t).collect();
                    if norm(&defect) < 1e-8 * norm(rhs)
                        && let Some(law) = self.read(&kept.iter().map(|&k| terms()[k].clone()).collect::<Vec<_>>(), offset != 0)
                    {
                        return Some(law);
                    }
                }
            }
        }
        None
    }
}

fn sparse(a: &Mat, y: &[f64]) -> Option<Vec<(usize, f64)>> {
    let scales = a.col_norms();
    if scales.iter().any(|v| !v.is_finite() || *v == 0.) {
        return None;
    }
    let normalized = Mat::from_fn(a.rows(), a.cols(), |i, j| a[(i, j)] / scales[j]);
    let coefficients = lstsq(&normalized, y, Some(1e-12)).ok()?.x;
    let cutoff = max_abs(&coefficients) * 1e-8;
    let ids: Vec<_> = (0..coefficients.len()).filter(|&j| coefficients[j].abs() > cutoff).collect();
    if ids.is_empty() || ids.len() > 24 {
        return None;
    }
    let fit = lstsq(&normalized.select_cols(&ids), y, Some(1e-12)).ok()?;
    Some(ids.into_iter().zip(fit.x).map(|(j, c)| (j, c / scales[j])).collect())
}

struct Line {
    pivot: usize,
    trace: [f64; CHECKS],
    along: f64,
    word: Word,
}

impl Line {
    fn key(&self) -> f64 {
        self.trace[(self.pivot + 1) % CHECKS]
    }
}

#[derive(Clone, Copy)]
enum Word {
    Wave(usize, usize, usize, i64, i64, bool),
    Gate(usize, usize, usize, bool),
    Mix(usize, usize, bool),
}

fn words(d: usize) -> Vec<Word> {
    let mut out = Vec::new();
    for i in 0..d {
        for j in 0..d {
            for cosine in [false, true] {
                out.push(Word::Mix(i, j, cosine));
                for k in 0..d {
                    out.push(Word::Gate(i, j, k, cosine));
                    if k >= i {
                        continue;
                    }
                    for a in [-1, 1] {
                        for b in [-1, 1] {
                            out.push(Word::Wave(i, j, k, a, b, cosine));
                        }
                    }
                }
            }
        }
    }
    out
}

impl Word {
    fn fill(self, cols: &Columns, out: &mut [f64]) {
        let x = |j| cols.col(j);
        let wave = |t: f64, cosine| if cosine { t.cos() } else { t.sin() };
        match self {
            Self::Wave(i, j, k, a, b, c) => {
                for (r, v) in out.iter_mut().enumerate() {
                    *v = wave(x(i)[r] + a as f64 * x(j)[r].sqrt() + b as f64 * x(k)[r], c);
                }
            }
            Self::Gate(i, j, k, c) => {
                for (r, v) in out.iter_mut().enumerate() {
                    *v = x(i)[r] * wave(x(j)[r] / x(k)[r], c);
                }
            }
            Self::Mix(i, j, c) => {
                for (r, v) in out.iter_mut().enumerate() {
                    *v = x(i)[r] * wave(x(j)[r], c);
                }
            }
        }
    }

    fn expr(self) -> Expr {
        let x = Expr::sym;
        let wave = |t: Expr, cosine| if cosine { t.cos() } else { t.sin() };
        match self {
            Self::Wave(i, j, k, a, b, c) => wave(x(i) + a * &x(j).sqrt() + b * &x(k), c),
            Self::Gate(i, j, k, c) => x(i) * wave(x(j) / x(k), c),
            Self::Mix(i, j, c) => x(i) * wave(x(j), c),
        }
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let space = Space::new(x, y)?;
    space.pairs().or_else(|| space.modules())
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn draw(seed: u64) -> Mat {
        Mat::from_vec(128, 5, Generator::new(seed).uniform_vec(0.65, 4.7, 640))
    }

    #[test]
    fn overlapping_components_and_unknown_outer_weights() {
        let x = draw(456);
        let fresh = Columns::new(&draw(963));
        for text in [
            "1.7*x0*x1-0.8*sin(x2)+0.91*x4*cos(x0/x3)-1.21*sin(x3+sqrt(x0)-x2)",
            "1.43*x0-x2+sqrt(20+x4+0.53*x1*sin(x0)+0.25*x1*log((x2*x4)/(x1**2+x3))/x3)",
            "x2-0.7*cos(x1+sqrt(x2)-x0)-0.93*x3*sin(x0/x4)+0.47*log(x0)",
        ] {
            let law = parse(text).unwrap();
            let y = Columns::new(&x).eval(&law);
            let recovered = propose(&x, &y).unwrap_or_else(|| panic!("no mixture for {text}"));
            assert!(fvu(&fresh.eval(&recovered), &fresh.eval(&law)).unwrap() < 1e-17, "{recovered}");
        }
    }
}
