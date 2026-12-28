//! A rational relation is a dependence among columns `a(x)` and `y a(x)`.
//! Quotient out the low-degree polynomial columns on both sides. A single
//! remaining term vanishes; two remaining terms have the same direction.
//! Only those collisions need a solve, and only the support of a verified
//! dependence is used to fit the original observations.
use super::{Dictionary, Op::*};
use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::linalg::{QrFactor, axpy, dot, median, norm};
use eqfind_core::{Columns, Expr, Mat};
use std::array::from_fn;
use std::ops::Range;

const MOMENTS: usize = 4;
const RESERVE: usize = 2 * MOMENTS;

// A product of two dictionary columns, either bare or multiplied by y.
#[derive(Clone, Copy)]
struct Term(usize, usize, bool);

fn base(j: usize) -> Term {
    Term(j / 2, 0, j % 2 == 1)
}

// Balance the implicit equation without letting samples near a pole
// dominate either the projection or the coefficient fit.
fn weight(y: f64, unit: f64, loaded: bool) -> f64 {
    (if loaded { y } else { unit }) / y.abs().max(unit)
}

fn solve(qr: &QrFactor, c: &mut [f64]) {
    for j in (0..c.len()).rev() {
        let r = qr.r_col(j);
        c[j] /= r[j];
        axpy(-c[j], &r[..j], &mut c[..j]);
    }
}

struct Problem<'a, const N: usize> {
    x: &'a Mat,
    y: &'a [f64],
    unit: f64,
    w: [[f64; N]; 2],
    bank: Dictionary<N>,
    design: Mat,
    qr: QrFactor,
}

impl<const N: usize> Problem<'_, N> {
    fn column(&self, Term(a, b, loaded): Term) -> [f64; N] {
        from_fn(|i| self.w[loaded as usize][i] * self.bank.v[a][i] * self.bank.v[b][i])
    }

    fn fit(&self, terms: &[Term]) -> Option<Expr> {
        let cols = Columns::new(self.x);
        let mut names = Vec::with_capacity(terms.len());
        let mut scales = Vec::with_capacity(terms.len());
        let mut design = Mat::zeros(terms.len(), self.y.len());
        for (&Term(a, b, loaded), row) in terms.iter().zip(design.as_mut_slice().chunks_exact_mut(self.y.len())) {
            let mut expr = self.bank.expr(a);
            if b != 0 {
                expr = expr * self.bank.expr(b);
            }
            let values = predict(&expr, &cols)?;
            for ((v, t), &y) in row.iter_mut().zip(values).zip(self.y) {
                *v = t * weight(y, self.unit, loaded);
            }
            let s = norm(row);
            if !s.is_normal() {
                return None;
            }
            row.iter_mut().for_each(|v| *v /= s);
            scales.push(s);
            names.push(expr);
        }
        // A unique null direction must remain on the full table. Use the
        // last pivot as the dependent column, not a prescribed intercept.
        let qr = QrFactor::pivoted_rows(&design);
        let n = terms.len() - 1;
        if qr.r_col(n - 1)[n - 1].abs() < 1e-12 || qr.r_col(n)[n].abs() > 1e-10 {
            return None;
        }
        let mut c = qr.r_col(n).to_vec();
        solve(&qr, &mut c[..n]);
        c[n] = -1.;
        // A pole can amplify even the small backward error of the QR
        // solve. Correct it once in the original sample coordinates.
        let mut residual = vec![0.; self.y.len()];
        for (&j, &v) in qr.perm().iter().zip(&c) {
            for (r, &a) in residual.iter_mut().zip(design.row(j)) {
                *r = v.mul_add(a, *r);
            }
        }
        qr.apply_qt(&mut residual);
        solve(&qr, &mut residual[..n]);
        axpy(-1., &residual[..n], &mut c[..n]);
        let mut weights = vec![0.; terms.len()];
        for (&j, v) in qr.perm().iter().zip(c) {
            weights[j] = v / scales[j];
        }
        let anchor = (0..terms.len()).filter(|&j| terms[j].2).max_by(|&i, &j| weights[i].abs().total_cmp(&weights[j].abs()))?;
        let divisor = weights[anchor];
        for (w, term) in weights.iter_mut().zip(terms) {
            *w = (*w / divisor) * if term.2 { 1. } else { -self.unit };
            if !w.is_finite() {
                return None;
            }
        }
        for coefficient in [constant, Expr::float] {
            let side = |den| Expr::sum((0..terms.len()).filter(|&j| terms[j].2 == den).map(|j| coefficient(weights[j]) * &names[j]));
            let law = side(false) / side(true);
            if let Some(pred) = predict(&law, &cols)
                && fvu(&pred, self.y).is_some_and(|e| e < 1e-23)
                && pred.iter().zip(self.y).all(|(p, y)| (p - y).abs() < 2e-10 * (y.abs() + 1e-4))
            {
                return Some(law);
            }
        }
        None
    }

    fn recover(&self, a: Term, other: Option<(Term, f64)>) -> Option<Expr> {
        let mut v = self.column(a);
        let mut scale = norm(&v);
        if let Some((b, f)) = other {
            let u = self.column(b);
            scale += f.abs() * norm(&u);
            axpy(-f, &u, &mut v);
            if norm(&v) < 1e-12 * scale {
                return None;
            }
        }
        let rank = self.qr.k();
        self.qr.apply_qt(&mut v);
        let error = norm(&v[rank..]);
        if !scale.is_normal() || error > 1e-10 * scale {
            return None;
        }
        solve(&self.qr, &mut v[..rank]);

        // A dependence within just one side (e.g. on nearly constant
        // inputs) says nothing about y. Test the actual opposite-side
        // signal: large coefficients can cancel in a narrow data range.
        let mut opposite = [0.; N];
        if let Some((b, f)) = other
            && b.2 != a.2
        {
            axpy(f, &self.column(b), &mut opposite);
        }
        for (&j, &c) in self.qr.perm().iter().zip(&v[..rank]) {
            scale += c.abs();
            if base(j).2 != a.2 {
                axpy(c, self.design.row(j), &mut opposite);
            }
        }
        let signal = norm(&opposite);
        if signal < 1e-11 * scale || error > 1e-6 * signal {
            return None;
        }

        // The basis columns were normalized, so cut on actual contribution
        // rather than the units of any particular input. Try a sparser
        // support first to exclude roundoff from nearly dependent columns.
        let mut previous = 0;
        let mut terms = Vec::with_capacity(rank + 2);
        for threshold in [1e-8, 1e-12] {
            terms.clear();
            terms.push(a);
            if let Some((b, _)) = other {
                terms.push(b);
            }
            for (&j, &c) in self.qr.perm().iter().zip(&v[..rank]) {
                if c.abs() > threshold * scale {
                    terms.push(base(j));
                }
            }
            if terms.len() != previous
                && terms.iter().any(|t| t.2 != a.2)
                && let Some(law) = self.fit(&terms)
            {
                return Some(law);
            }
            previous = terms.len();
        }
        None
    }

    // Product moments are Lᵀ diag(probe) R and Lᵀ diag(y probe) R.
    // A block multiplication gives both without materializing a table
    // column or expression tree for every pair of factors.
    fn biquotient(&self, probes: &Mat, left: Range<usize>, right: &[usize], rays: &mut Rays) -> Option<Expr> {
        if left.is_empty() || right.is_empty() {
            return None;
        }
        let b = &self.bank;
        rays.norms.extend(b.v[rays.norms.len()..].iter().map(|v| dot(v, v)));
        let tests = Mat::from_fn(N, 2 * MOMENTS * right.len(), |i, j| {
            let k = j / MOMENTS;
            b.v[right[k / 2]][i] * self.w[k % 2][i] * probes[(j % MOMENTS, i)]
        });
        let moments = Mat::from_rows(&b.v[left.clone()]).matmul(&tests);
        for (a, row) in left.zip(moments.row_iter()) {
            for (j, p) in row.as_chunks::<MOMENTS>().0.iter().enumerate() {
                let t = Term(a, right[j / 2], j % 2 == 1);
                if t.1 > a || (t.1 == 0 && 2 * a < self.qr.cols()) {
                    continue;
                }
                let ss = dot(p, p);
                // The product of raw norms only bounds the weighted
                // column. Near a pole even a small packet can carry a
                // direction, so a failed singleton still enters the join.
                if ss <= 1e-22 * rays.norms[a] * rays.norms[t.1]
                    && let Some(e) = self.recover(t, None)
                {
                    return Some(e);
                }
                if ss.is_normal()
                    && let Some(hit) = rays.join(t, *p, ss)
                    && let Some(e) = self.recover(t, Some(hit))
                {
                    return Some(e);
                }
            }
        }
        None
    }

    // Close the polynomial dictionary under signed two-term contrasts.
    // Grade by total leaf count, with the unit counting as one leaf. For
    // every split of the budget, index the homogeneous Laurent powers
    // A^p B^-p. Neither factor nor the side of the equation is fixed.
    fn laurent(&mut self, probes: &Mat, end: usize, depth: usize, rays: &mut Rays) -> Option<Expr> {
        let linear = self.x.cols() + 1;
        let mut forms = [(0..linear).collect::<Vec<_>>(), (linear..end).collect(), Vec::new()];
        let stop = if depth == 3 { end } else { linear };
        for i in 0..linear {
            for j in i + 1..stop {
                for op in [Sum, Diff] {
                    if let Some(k) = self.bank.append(op, i, j) {
                        forms[if j < linear { 1 } else { 2 }].push(k);
                    }
                }
            }
        }
        let mut powers = Vec::new();
        for power in [None, Some(Square), Some(Cube)] {
            let mut ends = [0; 4];
            powers.clear();
            for (i, group) in forms.iter().enumerate() {
                for &j in group {
                    powers.extend(match power {
                        None => Some(j),
                        Some(op) => self.bank.unary(j, op),
                    });
                }
                ends[i + 1] = powers.len();
            }
            for i in 0..depth {
                let start = self.bank.len();
                for &j in &powers[ends[i]..ends[i + 1]] {
                    self.bank.unary(j, Inv);
                }
                if let Some(law) = self.biquotient(probes, start..self.bank.len(), &powers[..ends[depth - i]], rays) {
                    return Some(law);
                }
            }
        }
        None
    }

    fn search(mut self) -> Option<Expr> {
        let rank = self.qr.k();
        for &j in &self.qr.perm()[rank..] {
            if let Some(e) = self.recover(base(j), None) {
                return Some(e);
            }
        }
        // Spread the probes over the complement: isolated coordinate
        // rows can all vanish on data with repeated measurements.
        let mut probes = Mat::from_fn(MOMENTS, N, |k, j| {
            if j < rank { 0. } else if (j & k).count_ones() % 2 == 0 { 1. } else { -1. }
        });
        self.qr.apply_q_rows(&mut probes);

        // Grade one is the coordinates. Grade two adds all quadratics
        // and scalar primitives. Grade three applies a primitive to each
        // grade-two atom or binary coordinate operation. Form products
        // through total grade four, with the same closure on both sides.
        let d = self.x.cols();
        let b = &mut self.bank;
        let quadratic = b.len();
        let unary = [Sin, Cos, Tan, Exp, Log, Root, Inv];
        for i in 1..=d {
            for op in unary {
                b.unary(i, op);
            }
        }
        let second = b.len();
        for i in 1..=d {
            for j in 1..=d {
                if i <= j {
                    b.append(Sum, i, j);
                }
                if i != j {
                    b.append(Diff, i, j);
                    b.append(Div, i, j);
                }
            }
        }
        let start = b.len();
        // Budget two MiB for extra Laurent entries. On wider tables
        // reduce the whole grade rather than pruning variables or powers.
        let linear = d + 1;
        let pairs = quadratic - linear + d * linear;
        let triples = 2 * linear * (quadratic - linear);
        // Both sides, for powers one through three.
        let through_three = 6 * linear * (linear + 2 * pairs);
        let through_four = through_three + 6 * (pairs * pairs + 2 * linear * triples);
        let (depth, extra) = if through_four * size_of::<Ray>() <= 2 * 1024 * 1024 {
            (3, through_four)
        } else {
            (2, through_three)
        };
        let count = second * (second + 1) + 2 * (start - linear) * unary.len() * linear + extra;
        let mut rays = Rays {
            norms: Vec::new(),
            heads: vec![usize::MAX; count.next_power_of_two()],
            entries: Vec::with_capacity(count),
        };
        let ids = (0..second).collect::<Vec<_>>();
        if let Some(e) = self.biquotient(&probes, linear..second, &ids, &mut rays) {
            return Some(e);
        }

        // Defer the more expensive unary closure until smaller products
        // are exhausted. Keep their rays so the two grades can meet.
        for i in linear..start {
            for op in unary {
                self.bank.unary(i, op);
            }
        }
        self.biquotient(&probes, start..self.bank.len(), &ids[..linear], &mut rays)
            .or_else(|| self.laurent(&probes, quadratic, depth, &mut rays))
    }
}

struct Ray {
    p: [f64; MOMENTS],
    term: Term,
    next: usize,
}

struct Rays {
    norms: Vec<f64>,
    heads: Vec<usize>,
    entries: Vec<Ray>,
}

impl Rays {
    fn join(&mut self, term: Term, p: [f64; MOMENTS], ss: f64) -> Option<(Term, f64)> {
        // A continuous, sign- and scale-invariant coordinate. Insert at
        // the nearest grid point and check both neighbors to avoid a miss
        // when roundoff puts equal directions on opposite sides of a bin.
        let key = (1. + 2. * p[0] * p[1] / ss) * 1e6;
        let mask = self.heads.len() - 1;
        for cell in [key as usize, key as usize + 1] {
            let mut i = self.heads[cell & mask];
            while let Some(ray) = self.entries.get(i) {
                let f = dot(&p, &ray.p) / dot(&ray.p, &ray.p);
                if p.iter().zip(ray.p).all(|(v, u)| (v - f * u).powi(2) <= 1e-16 * ss) {
                    return Some((ray.term, f));
                }
                i = ray.next;
            }
        }
        let slot = &mut self.heads[(key.round() as usize) & mask];
        self.entries.push(Ray { p, term, next: *slot });
        *slot = self.entries.len() - 1;
        None
    }
}

fn project<const N: usize>(x: &Mat, y: &[f64]) -> Option<Expr> {
    let d = x.cols();
    if 2 * (d + 1) + RESERVE > N {
        return None;
    }
    // Vary the offset in each stratum by bit reversal to avoid sampling
    // only one phase of a periodic table.
    let indices: [usize; N] = from_fn(|i| {
        let start = i * y.len() / N;
        let width = (i + 1) * y.len() / N - start;
        start + ((i.reverse_bits() as u128 * width as u128) >> usize::BITS) as usize
    });
    if indices.iter().all(|&i| y[i] == y[indices[0]]) {
        return None;
    }
    let mut bank = Dictionary::<N>::new(&x.select_rows(&indices));
    for i in 1..=d {
        for j in i..=d {
            bank.product(i, j);
        }
    }
    let unit = median(&indices.map(|i| y[i].abs()));
    let unit = if unit == 0. { indices.iter().map(|&i| y[i].abs()).fold(0., f64::max) } else { unit };
    if !unit.is_normal() {
        return None;
    }
    let w: [[f64; N]; 2] = from_fn(|j| indices.map(|i| weight(y[i], unit, j == 1)));
    let width = if 2 * bank.len() + RESERVE <= N { bank.len() } else { d + 1 };
    let mut design = Mat::from_fn(width * 2, N, |j, i| bank.v[j / 2][i] * w[j % 2][i]);
    for row in design.as_mut_slice().chunks_exact_mut(N) {
        let s = norm(row);
        if s.is_normal() {
            row.iter_mut().for_each(|v| *v /= s);
        }
    }
    let mut qr = QrFactor::pivoted_rows(&design);
    let rank = (0..qr.cols()).take_while(|&j| qr.r_col(j)[j].abs() > 1e-11).count();
    qr.truncate(rank);
    Problem { x, y, unit, w, bank, design, qr }.search()
}

pub(crate) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let d = x.cols();
    let needed = (d + 1) * (d + 2) + RESERVE;
    if d == 0 || needed > 128 || y.len() < 24 || y.len() != x.rows() {
        return None;
    }
    if needed <= 24 || y.len() < 48 {
        project::<24>(x, y)
    } else if needed <= 48 || y.len() < 80 {
        project::<48>(x, y)
    } else if needed <= 80 || y.len() < 128 {
        project::<80>(x, y)
    } else {
        project::<128>(x, y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    #[test]
    fn repeated_rows_cannot_hide_a_contradictory_measurement() {
        let mut rng = Generator::new(9471);
        let mut x = Mat::from_vec(192, 4, rng.uniform_vec(-1., 1., 192 * 4));
        for i in (2..192).step_by(4) {
            x.row_mut(i).fill(0.);
        }
        let mut y: Vec<_> = x.row_iter().map(|r| (r[1] + r[0].sin() * r[3]) / (1. + r[2] * r[2])).collect();
        let law = propose(&x, &y).unwrap();
        assert!(fvu(&predict(&law, &Columns::new(&x)).unwrap(), &y).unwrap() < 1e-20);
        y[2] += 0.01;
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn a_shifted_quotient_transfers_when_a_nuisance_column_changes() {
        let mut rng = Generator::new(718651);
        let mut measure = |n, d, scale| {
            let x = Mat::from_vec(n, d, rng.uniform_vec(0.33, scale, n * d));
            let y = x.row_iter().map(|t| t[1] - 2.3 * t[4] + (1.7 * t[2] * t[5].sin() + t[3] * t[2] * t[5].sin()) / (t[0] + 3.)).collect::<Vec<_>>();
            (x, y)
        };
        let (x, y) = measure(333, 7, 3.8);
        let law = propose(&x, &y).unwrap();
        let (u, v) = measure(240, 7, 6.1);
        assert!(fvu(&predict(&law, &Columns::new(&u)).unwrap(), &v).unwrap() < 1e-20);
    }
}
