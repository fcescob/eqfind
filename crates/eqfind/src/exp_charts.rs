//! A pole or a fast carrier can leave very few useful rows in an ordinary
//! least-squares fit. Change coordinates first. In each chart find sparse
//! linear dependencies between features and features times the response.
//! Use the same row weights on both blocks, then test in the original units.
use eqfind_core::check::fvu;
use eqfind_core::constants::constant;
use eqfind_core::linalg::{all_finite, axpy, dot, lstsq_gelsy, max_abs, mean, median, norm};
use eqfind_core::{Expr, Mat, values};
use eqfind_linalg::QrFactor;

struct Feature {
    name: Expr,
    v: Vec<f64>,
}

impl Feature {
    fn map(&self, name: Expr, f: impl Fn(f64) -> f64) -> Self {
        Self { name, v: self.v.iter().copied().map(f).collect() }
    }

    fn product(&self, b: &Self) -> Self {
        Self { name: &self.name * &b.name, v: self.v.iter().zip(&b.v).map(|(x, y)| x * y).collect() }
    }

    fn inverse(&self) -> Self {
        self.map(self.name.powi(-1), f64::recip)
    }

    fn magnitude(&self) -> Expr {
        if self.v.iter().any(|&v| v < 0.) { self.name.abs() } else { self.name.clone() }
    }
}

// Only use a relative floor to keep a near-zero observation from owning a
// column. In particular a very large pole must not set the floor elsewhere.
fn weights(y: &[f64]) -> Vec<f64> {
    let mut w = y.iter().map(|t| t.abs()).collect::<Vec<_>>();
    let floor = (median(&w) * 1e-8).max(f64::MIN_POSITIVE);
    for t in &mut w {
        *t = t.max(floor).recip();
    }
    w
}

fn scale(a: &mut Mat) -> Option<Vec<f64>> {
    let mut scales = Vec::with_capacity(a.rows());
    for j in 0..a.rows() {
        let col = a.row_mut(j);
        let s = max_abs(col);
        if !s.is_normal() || !all_finite(col) {
            return None;
        }
        for v in col {
            *v /= s;
        }
        scales.push(s);
    }
    Some(scales)
}

fn backsolve(qr: &QrFactor, rhs: &mut [f64], homogeneous: bool) -> Option<Vec<f64>> {
    let mut c = vec![0.; qr.cols()];
    for (j, &idx) in qr.perm().iter().enumerate().rev() {
        let col = qr.r_col(j);
        let t = if homogeneous && j + 1 == qr.cols() {
            1.
        } else {
            if col[j].abs() < 1e-11 {
                return None;
            }
            rhs[j] / col[j]
        };
        c[idx] = t;
        axpy(-t, &col[..j], &mut rhs[..j]);
    }
    all_finite(&c).then_some(c)
}

// Find a unique projective direction, rather than fixing (say) the
// denominator's constant term. It need not even have a constant term.
// A second QR on the support prevents nearly coincident inactive features
// from determining the last few digits of a pole location.
fn relation(mut a: Mat, split: usize) -> Option<Vec<f64>> {
    let scales = scale(&mut a)?;
    let mut ids = (0..a.rows()).collect::<Vec<_>>();
    loop {
        let qr = QrFactor::pivoted_rows(&a);
        let last = a.rows() - 1;
        if qr.r_col(last)[last].abs() > 1e-8 {
            return None;
        }
        let c = backsolve(&qr, &mut vec![0.; a.rows()], true)?;
        let cut = 2e-8 * max_abs(&c);
        let live = (0..a.rows()).filter(|&j| c[j].abs() > cut).collect::<Vec<_>>();
        if live.len() < 2 || live.len() > 20 || ids[live[0]] >= split || ids[*live.last()?] < split {
            return None;
        }
        if live.len() == a.rows() {
            let anchor = (0..a.rows()).filter(|&j| ids[j] >= split).max_by(|&j, &k| c[j].abs().total_cmp(&c[k].abs()))?;
            let mut out = vec![0.; scales.len()];
            for (j, &id) in ids.iter().enumerate() {
                // A rare column can explain a single corrupted observation
                // with an arbitrary coefficient. Require independent signal
                // at more than one or two points, even after row scaling.
                if a.row(j).iter().filter(|v| v.abs() > f64::EPSILON.sqrt()).nth(2).is_none() {
                    return None;
                }
                out[id] = (c[j] / c[anchor]) * (scales[ids[anchor]] / scales[id]);
            }
            return all_finite(&out).then_some(out);
        }
        a = a.select_rows(&live);
        ids = live.into_iter().map(|j| ids[j]).collect();
    }
}

fn pencil(z: &[f64], w: &[f64], p: &[&Feature], q: &[&Feature]) -> Option<Mat> {
    let width = p.len() + q.len();
    if z.len() < width + 12 {
        return None;
    }
    let mut a = Mat::zeros(width, z.len());
    for (j, t) in p.iter().enumerate() {
        for ((a, v), w) in a.row_mut(j).iter_mut().zip(&t.v).zip(w) {
            *a = v * w;
        }
    }
    for (j, t) in q.iter().enumerate() {
        for (((a, v), w), z) in a.row_mut(j + p.len()).iter_mut().zip(&t.v).zip(w).zip(z) {
            *a = -(w * z) * v;
        }
    }
    Some(a)
}

fn balance(z: &[f64], w: &[f64], p: &[&Feature], q: &[&Feature]) -> Option<Vec<f64>> {
    relation(pencil(z, w, p, q)?, p.len())
}

// In both exponential charts exactly one column moves with the rate.
// Find its direction in the fixed span. Normalizing the moving column
// prevents a spurious optimum at zero amplitude. The derivative of that
// normalization subtracts the centroid under the squared column weights.
fn profile(mut a: Mat, axis: &[f64], at_seed: &[f64], seed: f64) -> Option<f64> {
    scale(&mut a)?;
    let qr = QrFactor::pivoted_rows(&a);
    let start = a.rows();
    let origin = mean(axis);
    let mut v = vec![0.; axis.len()];
    let mut d = vec![0.; axis.len()];
    let mut rate = seed;
    let mut previous = f64::INFINITY;
    for _ in 0..16 {
        let mut moment = 0.;
        for i in 0..axis.len() {
            v[i] = at_seed[i] * ((rate - seed) * (axis[i] - origin)).exp();
            moment += axis[i] * v[i].powi(2);
        }
        let size = dot(&v, &v);
        if !size.is_normal() {
            return None;
        }
        let center = moment / size;
        for i in 0..axis.len() {
            d[i] = (axis[i] - center) * v[i];
        }
        qr.apply_qt(&mut v);
        let r = &v[start..];
        let error = norm(r) / size.sqrt();
        if error < 1e-14 || (error < 256. * f64::EPSILON && error > 0.5 * previous) {
            return (rate.abs() * max_abs(axis) > f64::EPSILON.sqrt()).then_some(rate);
        }
        if error >= previous {
            return None;
        }
        previous = error;
        qr.apply_qt(&mut d);
        let derivative = &d[start..];
        rate -= dot(r, derivative) / dot(derivative, derivative);
    }
    None
}

// A fitted number can lie just inside the name tolerance for an
// unrelated algebraic constant. The accepted law may subtract quantities
// on very different scales, so preserve all but roundoff-size corrections.
fn gain(v: f64) -> Expr {
    let named = constant(v);
    if (named.to_f64() - v).abs() <= 64. * f64::EPSILON * v.abs() { named } else { Expr::float(v) }
}

fn linear(terms: &[&Feature], c: &[f64]) -> Expr {
    Expr::sum(terms.iter().zip(c).filter(|&(_, &a)| a != 0.).map(|(t, &a)| gain(a) * &t.name))
}

fn quotient(p: &[&Feature], q: &[&Feature], c: &[f64]) -> Expr {
    linear(p, c) / linear(q, &c[p.len()..])
}

struct Panel<'a> {
    x: &'a Mat,
    y: &'a [f64],
    one: Feature,
    axes: Vec<Feature>,
    roots: Vec<Feature>,
    logs: Vec<Feature>,
    waves: Vec<Feature>,
}

impl<'a> Panel<'a> {
    fn new(x: &'a Mat, y: &'a [f64]) -> Self {
        let one = Feature { name: Expr::one(), v: vec![1.; y.len()] };
        let axes = x.columns().into_iter().enumerate().map(|(j, v)| Feature { name: Expr::sym(j), v }).collect::<Vec<_>>();
        let roots = axes.iter().map(|x| x.map(x.magnitude().sqrt(), |v| v.abs().sqrt())).collect();
        let logs = axes.iter().filter(|x| !x.v.contains(&0.)).map(|x| x.map(x.magnitude().log(), |v| v.abs().ln())).collect();
        let mut waves = Vec::new();
        for x in &axes {
            let (s, c) = x.v.iter().map(|v| v.sin_cos()).unzip();
            waves.push(Feature { name: x.name.sin(), v: s });
            waves.push(Feature { name: x.name.cos(), v: c });
        }
        Self { x, y, one, axes, roots, logs, waves }
    }

    fn accept(&self, law: Expr) -> Option<Expr> {
        // A multivariate chart whose active columns collapse to a single
        // axis can be a high-order local rational approximant.
        if law.free_symbols().len() < 2 {
            return None;
        }
        let y = values(&law, self.x);
        if fvu(&y, self.y)? > 1e-24 {
            return None;
        }
        y.iter().zip(self.y).all(|(p, t)| (p - t).abs() <= 3e-11 * t.abs()).then_some(law)
    }

    fn affine(&self) -> Vec<&Feature> {
        std::iter::once(&self.one).chain(&self.axes).collect()
    }

    // Peel off an affine component before taking logs. Vanishing residuals
    // indicate little about the exponent, and taking their logs would fit
    // roundoff. On the informative rows the Jacobian of exp supplies the
    // weights. The suppressed rows still have a veto in accept().
    fn tail(&self) -> Option<Expr> {
        let q = self.affine();
        let a = Mat::from_fn(self.y.len(), q.len(), |i, j| q[j].v[i]);
        let fit = lstsq_gelsy(&a, self.y, Some(1e-12)).ok()?;
        if fit.rank < q.len() {
            return None;
        }
        let mut c = fit.x;
        let mut residual = vec![0.; self.y.len()];
        let mut ids = (0..self.y.len()).collect::<Vec<_>>();
        let size = norm(self.y);
        for iter in 0..=24 {
            for ((r, v), y) in residual.iter_mut().zip(a.row_iter()).zip(self.y) {
                *r = y - dot(v, &c);
            }
            if iter == 0 && norm(&residual) > 0.25 * size {
                return None;
            }
            ids.select_nth_unstable_by(self.y.len() / 2, |&i, &j| residual[i].abs().total_cmp(&residual[j].abs()));
            let sample = &ids[..self.y.len() / 2];
            let exact = residual[ids[self.y.len() / 2]].abs() < 1e-13 * size;
            if exact || iter == 0 {
                let mut background = c.clone();
                // Try a low-complexity background directly. If it is not
                // supported, keep trimming using the unconstrained fit.
                for (u, t) in background.iter_mut().zip(&q) {
                    if !exact || (*u - u.round()).abs() * norm(&t.v) < 1e-12 * size {
                        *u = u.round();
                    }
                }
                for ((r, v), y) in residual.iter_mut().zip(a.row_iter()).zip(self.y) {
                    *r = y - dot(v, &background);
                }
                if let Some(law) = self.log_tail(&q, &background, &residual) {
                    return Some(law);
                }
                if exact {
                    break;
                }
            }
            let sub = a.select_rows(sample);
            let y = sample.iter().map(|&i| self.y[i]).collect::<Vec<_>>();
            c = lstsq_gelsy(&sub, &y, Some(1e-12)).ok()?.x;
            if iter == 0
                && let Some(law) = self.faces(&q, &a, &mut ids, &mut residual)
            {
                return Some(law);
            }
        }
        None
    }

    // A one-sided correction may never dominate globally. At a saturated
    // face it vanishes even in relative units; any independent collection
    // there recovers the *same* affine background. Only a genuine plane
    // can vote, and the recovered correction must explain the whole panel.
    fn faces(&self, q: &[&Feature], a: &Mat, ids: &mut [usize], residual: &mut [f64]) -> Option<Expr> {
        let count = (ids.len() / 8).max(q.len() * 2 + 3);
        let size = max_abs(self.y);
        for axis in &self.axes {
            for upper in [true, false] {
                ids.select_nth_unstable_by(count, |&i, &j| if upper { axis.v[j].total_cmp(&axis.v[i]) } else { axis.v[i].total_cmp(&axis.v[j]) });
                let sample = &ids[..count];
                let values = sample.iter().map(|&i| self.y[i]).collect::<Vec<_>>();
                let sub = a.select_rows(sample);
                let Ok(mut fit) = lstsq_gelsy(&sub, &values, Some(1e-12)) else { continue };
                if fit.rank < q.len() || sub.row_iter().zip(&values).any(|(v, t)| (dot(v, &fit.x) - t).abs() > 1e-13 * size) {
                    continue;
                }
                for (u, t) in fit.x.iter_mut().zip(q) {
                    if (*u - u.round()).abs() * max_abs(&t.v) < 1e-12 * size {
                        *u = u.round();
                    }
                }
                for ((r, v), t) in residual.iter_mut().zip(a.row_iter()).zip(self.y) {
                    *r = t - dot(v, &fit.x);
                }
                if let Some(law) = self.log_tail(q, &fit.x, residual) {
                    return Some(law);
                }
            }
        }
        None
    }

    fn log_tail(&self, q: &[&Feature], c: &[f64], residual: &[f64]) -> Option<Expr> {
        let peak = max_abs(residual);
        if peak < 1e-10 * max_abs(self.y) {
            return None;
        }
        let mut z = vec![0.; residual.len()];
        let mut w = vec![0.; residual.len()];
        let mut sign = 0.;
        let mut n = 0;
        for (i, &r) in residual.iter().enumerate() {
            if r.abs() > 1e-9 * peak {
                if sign * r < 0. {
                    return None;
                }
                sign = r.signum();
                z[i] = r.abs().ln();
                w[i] = r.abs() / peak;
                n += 1;
            }
        }
        if n < 4 * q.len() + 8 {
            return None;
        }
        for t in self.axes.iter().map(|x| x.map(x.name.exp(), f64::exp)) {
            let p = q.iter().copied().chain([&t]).collect::<Vec<_>>();
            if let Some(b) = balance(&z, &w, &p, q)
                && b[p.len() - 1] != 0.
                && let Some(law) = self.accept(linear(q, c) + constant(sign) * quotient(&p, q, &b).exp())
            {
                return Some(law);
            }
        }
        None
    }

    // If h carries a pole, moving it across the equality leaves a pencil
    // in the smoother coordinate h*y. Permit a further Laurent order in h.
    fn poles(&self, log_y: &[f64]) -> Option<Expr> {
        let mut q = self.affine();
        q.extend(self.roots.iter().chain(&self.logs).chain(&self.waves));
        for h in self.waves.iter().chain(&self.logs).chain(&self.axes) {
            if h.v.contains(&0.) {
                continue;
            }
            let l = h.v.iter().map(|t| t.abs().ln()).collect::<Vec<_>>();
            if trend(&l, log_y).1 > -0.3 {
                continue;
            }
            let z = h.v.iter().zip(self.y).map(|(a, y)| a * y).collect::<Vec<_>>();
            let reciprocal = h.inverse();
            let mut p = q.clone();
            p.push(&reciprocal);
            if let Some(c) = balance(&z, &weights(&z), &p, &q)
                && (c[p.len() - 1] != 0. || c[p.len()..].iter().filter(|&&c| c != 0.).count() > 1)
                && let Some(law) = self.accept(quotient(&p, &q, &c) / &h.name)
            {
                return Some(law);
            }
        }
        None
    }

    // Demodulation exposes small Laurent terms. Enumerate differences of
    // monomial degrees, not rational functions with individual shifts.
    fn laurent(&self, u: &Feature, rate: f64) -> Option<Expr> {
        let mut words = Vec::new();
        for (j, a) in self.axes.iter().enumerate() {
            for b in &self.axes[..=j] {
                words.push(a.product(b));
            }
        }
        let inverses = self.axes.iter().map(|x| (!x.v.contains(&0.)).then(|| x.inverse())).collect::<Vec<_>>();
        let base = self.affine();
        for (j, inv) in inverses.iter().enumerate() {
            let Some(inv) = inv else { continue };
            for (i, b) in base.iter().enumerate() {
                if i == j + 1 {
                    continue;
                }
                let ratio = b.product(inv);
                for (k, h) in inverses[..j].iter().enumerate() {
                    if i != k + 1
                        && let Some(h) = h
                    {
                        words.push(ratio.product(h));
                    }
                }
                words.push(ratio);
            }
        }
        let mut p = base;
        p.extend(self.logs.iter().chain(&words));
        let demodulate = |r: f64| self.y.iter().zip(&u.v).map(|(y, x)| y * (-r * x).exp()).collect::<Vec<_>>();
        let fit = |r: f64| {
            let z = demodulate(r);
            let c = balance(&z, &weights(&z), &p, &[&self.one])?;
            self.accept(linear(&p, &c) * (constant(r) * &u.name).exp())
        };
        fit(rate.signum()).or_else(|| {
            let mut z = demodulate(rate);
            let w = weights(&z);
            let a = pencil(&z, &w, &p, &[])?;
            for (v, s) in z.iter_mut().zip(w) {
                *v *= s;
            }
            fit(-profile(a, &u.v, &z, -rate)?)
        })
    }

    // Additive rather than multiplicative carrier. Clearing an affine
    // divisor lifts an affine background to a quadratic. Include both
    // ordinary and square-root coordinates in that polynomial space.
    fn additive(&self, u: &Feature, rate: f64) -> Option<Expr> {
        let mut q = self.affine();
        q.extend(&self.roots);
        let mut products = Vec::new();
        for (j, a) in q.iter().enumerate().skip(1) {
            let end = if j <= self.axes.len() { j + 1 } else { j };
            for b in &q[1..end] {
                products.push(a.product(b));
            }
        }
        let mut p = q.clone();
        p.extend(&products);
        let w = weights(self.y);
        let fit = |r: f64| {
            let carrier = u.map((constant(r) * &u.name).exp(), |v| (v * r).exp());
            let mut cols = p.clone();
            cols.push(&carrier);
            self.separate(&carrier, &cols, &q, &w)
        };
        fit(rate.signum()).or_else(|| {
            let z = u.v.iter().zip(&w).map(|(x, w)| (rate * x).exp() * w).collect::<Vec<_>>();
            fit(profile(pencil(self.y, &w, &p, &q)?, &u.v, &z, rate)?)
        })
    }

    fn separate(&self, carrier: &Feature, p: &[&Feature], q: &[&Feature], w: &[f64]) -> Option<Expr> {
        let c = balance(self.y, w, p, q)?;
        let amplitude = c[p.len() - 1];
        if amplitude == 0. {
            return None;
        }
        let d = linear(q, &c[p.len()..]);
        let pole = constant(amplitude) * &carrier.name / d;
        if c[..p.len() - 1].iter().all(|&a| a == 0.) {
            return self.accept(pole);
        }
        // The quadratic lift also contains local rational approximants
        // to an exponential with the wrong rate. Only accept it if the
        // remaining numerator really divides by the inferred denominator.
        let r = values(&pole, self.x).into_iter().zip(self.y).map(|(v, y)| y - v).collect::<Vec<_>>();
        let b = balance(&r, w, q, &[&self.one])?;
        self.polish(carrier, q, w, &b, &c[p.len()..], amplitude).or_else(|| self.accept(pole + linear(q, &b)))
    }

    // The projected polynomial can be many orders smaller than the
    // carrier. Correct the coefficients once on the true Jacobian of
    // B + E/D, instead of subtracting two almost equal large quantities.
    fn polish(&self, carrier: &Feature, basis: &[&Feature], w: &[f64], b: &[f64], d: &[f64], amplitude: f64) -> Option<Expr> {
        let mut bases = Vec::new();
        let mut coef = Vec::new();
        let mut block = |c: &[f64], divisor: f64| {
            for (&t, &v) in basis.iter().zip(c) {
                if v != 0. {
                    bases.push(t);
                    coef.push(v / divisor);
                }
            }
            bases.len()
        };
        let mid = block(b, 1.);
        let n = block(d, amplitude);
        let mut a = Mat::zeros(n, self.y.len());
        let mut rhs = vec![0.; self.y.len()];
        for i in 0..rhs.len() {
            let eval = |terms: &[&Feature], c: &[f64]| terms.iter().zip(c).map(|(t, &v)| t.v[i] * v).sum::<f64>();
            let den = eval(&bases[mid..], &coef[mid..]);
            let pole = carrier.v[i] / den;
            rhs[i] = (self.y[i] - (pole + eval(&bases[..mid], &coef[..mid]))) * w[i];
            for (j, t) in bases.iter().enumerate() {
                a[(j, i)] = t.v[i] * w[i] * if j < mid { 1. } else { -pole / den };
            }
        }
        let scales = scale(&mut a)?;
        let qr = QrFactor::pivoted_rows(&a);
        qr.apply_qt(&mut rhs);
        for ((u, s), v) in coef.iter_mut().zip(scales).zip(backsolve(&qr, &mut rhs, false)?) {
            *u += v / s;
        }
        self.accept(linear(&bases[..mid], &coef) + &carrier.name / linear(&bases[mid..], &coef[mid..]))
    }
}

fn trend(u: &[f64], y: &[f64]) -> (f64, f64) {
    let (a, b) = (mean(u), mean(y));
    let (mut uu, mut uy, mut yy) = (0., 0., 0.);
    for (&x, &y) in u.iter().zip(y) {
        uu += (x - a).powi(2);
        uy += (x - a) * (y - b);
        yy += (y - b).powi(2);
    }
    if uu > 0. && yy > 0. { (uy / uu, uy / uu.sqrt() / yy.sqrt()) } else { (0., 0.) }
}

// When one carrier buries the other over half the domain, a global
// log-slope underestimates the rate. Check the growing end independently.
fn initial_rates(u: &[f64], log_y: &[f64], rate: f64, correlation: f64) -> (f64, Option<f64>) {
    let mut ids = (0..u.len()).collect::<Vec<_>>();
    ids.select_nth_unstable_by(u.len() / 3, |&i, &j| if rate > 0. { u[j].total_cmp(&u[i]) } else { u[i].total_cmp(&u[j]) });
    let (end, mut response): (Vec<_>, Vec<_>) = ids[..u.len() / 3].iter().map(|&j| (u[j], log_y[j])).unzip();
    let (slope, strength) = trend(&end, &response);
    let mixed = if strength.abs() > 0.6 && slope / rate > 1.35 { Some(slope) } else { (correlation.abs() > 0.8).then_some(rate) };
    // An affine divisor contributes approximately -log|u| on this end.
    for (r, x) in response.iter_mut().zip(&end) {
        *r += x.abs().ln();
    }
    let adjusted = trend(&end, &response).0;
    let additive = if adjusted.is_finite() && adjusted / rate > 0. { adjusted } else { rate };
    (additive, mixed)
}

// Variable projection on a translated coordinate. The translation itself
// is a second carrier; fit independent affine amplitudes, optionally in
// reciprocal units. Only the rate is nonlinear. Projecting its derivative
// out of the amplitude span matters when almost all the signal lies on one
// carrier and only a few rows resolve the other.
struct Translation<'a> {
    coordinate: &'a Feature,
    axis: &'a Feature,
    shift: &'a Feature,
    weight: &'a [f64],
    target: &'a [f64],
}

impl Translation<'_> {
    fn fit(&self, mut rate: f64, divide: [bool; 2]) -> Option<Expr> {
        let n = self.target.len();
        let t = &self.coordinate.v;
        let x = &self.axis.v;
        let mut a = Mat::zeros(6, n);
        let mut rhs = vec![0.; n];
        let mut deriv = vec![0.; n];
        let mut previous = f64::INFINITY;
        for _ in 0..12 {
            for i in 0..n {
                let carriers = [(rate * t[i]).exp(), self.shift.v[i]];
                for j in 0..2 {
                    let v = carriers[j] * self.weight[i] / if divide[j] { x[i] } else { 1. };
                    a[(j * 3, i)] = v;
                    a[(j * 3 + 1, i)] = v * x[i];
                    a[(j * 3 + 2, i)] = v * t[i];
                }
            }
            let scales = scale(&mut a)?;
            let qr = QrFactor::pivoted_rows(&a);
            rhs.copy_from_slice(self.target);
            qr.apply_qt(&mut rhs);
            let residual = &rhs[6..];
            let error = norm(residual);
            let converged = error < 4e-14 || (error < 1e-12 && error > 0.5 * previous);
            if !converged && error >= previous {
                return None;
            }
            previous = error;
            let mut c = backsolve(&qr, &mut rhs[..6], false)?;
            if converged {
                let cut = max_abs(&c) * 1e-10;
                for (u, s) in c.iter_mut().zip(scales) {
                    *u = if u.abs() < cut { 0. } else { *u / s };
                }
                if c.chunks_exact(3).any(|a| a.iter().all(|&u| u == 0.)) {
                    return None;
                }
                for v in &mut c {
                    if (*v - rate).abs() < 1e-11 * rate.abs() {
                        *v = rate;
                    }
                }
                let arg = &self.coordinate.name;
                let x = &self.axis.name;
                let amplitude = |j: usize| constant(c[j * 3]) + constant(c[j * 3 + 1]) * x + constant(c[j * 3 + 2]) * arg;
                let units = |v: Expr, j: usize| if divide[j] { v / x } else { v };
                let e = units((constant(rate) * arg).exp(), 0);
                let h = units(self.shift.name.clone(), 1);
                let (a, b) = (amplitude(0), amplitude(1));
                return Some(if a == b { a * (e + h) } else { a * e + b * h });
            }
            for i in 0..n {
                deriv[i] = t[i] * (c[0] * a[(0, i)] + c[1] * a[(1, i)] + c[2] * a[(2, i)]);
            }
            qr.apply_qt(&mut deriv);
            let d = &deriv[6..];
            let step = dot(d, &rhs[6..]) / dot(d, d);
            if !step.is_finite() || step.abs() > rate.abs() {
                return None;
            }
            rate += step;
        }
        None
    }
}

impl Panel<'_> {
    fn translated(&self, u: &Feature, rate: f64) -> Option<Expr> {
        let weight = weights(self.y);
        let target = self.y.iter().zip(&weight).map(|(t, w)| t * w).collect::<Vec<_>>();
        for (j, x) in self.axes.iter().enumerate() {
            if x.name == u.name {
                continue;
            }
            let exponential = x.map(x.name.exp(), f64::exp);
            for g in [&exponential, &self.roots[j], &self.waves[j * 2], &self.waves[j * 2 + 1], x] {
                if rate.abs() * max_abs(&g.v) > 650. {
                    continue;
                }
                for sign in [1., -1.] {
                    let coordinate = Feature { name: &u.name + constant(sign) * &g.name, v: u.v.iter().zip(&g.v).map(|(a, b)| a + sign * b).collect() };
                    let model = Translation { coordinate: &coordinate, axis: x, shift: g, weight: &weight, target: &target };
                    for divide in [[false, false], [true, false], [false, true], [true, true]] {
                        if let Some(law) = model.fit(rate, divide)
                            && let Some(law) = self.accept(law)
                        {
                            return Some(law);
                        }
                    }
                }
            }
        }
        None
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(2..=6).contains(&x.cols()) || y.len() < 72 || y.len() != x.rows() || !x.is_finite() || !all_finite(y) {
        return None;
    }
    let panel = Panel::new(x, y);
    if let Some(law) = panel.tail() {
        return Some(law);
    }
    if y.contains(&0.) {
        return None;
    }
    let log_y = y.iter().map(|v| v.abs().ln()).collect::<Vec<_>>();
    if let Some(law) = panel.poles(&log_y) {
        return Some(law);
    }
    for u in &panel.axes {
        let (rate, correlation) = trend(&u.v, &log_y);
        if !rate.is_finite() || !correlation.is_finite() || correlation.abs() < 0.4 {
            continue;
        }
        let (additive, mixed) = initial_rates(&u.v, &log_y, rate, correlation);
        if let Some(law) = panel.laurent(u, rate).or_else(|| panel.additive(u, additive)) {
            return Some(law);
        }
        if let Some(seed) = mixed
            && let Some(law) = panel.translated(u, seed)
        {
            return Some(law);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    #[test]
    fn a_single_saturated_face_separates_a_free_affine_background() {
        let mut rng = Generator::new(91243);
        let mut draw = |lo, hi| {
            let x = Mat::from_cols(&[rng.uniform_vec(1., 3., 420), rng.uniform_vec(0.5, 4., 420), rng.uniform_vec(lo, hi, 420)]);
            let y = x
                .row_iter()
                .map(|r| {
                    let (a, b, c) = (r[2], r[1], r[0]);
                    1.05 - 1.6 * a + 0.945646842883 * b - 0.72 * c - ((1.1 - 0.65 * a.exp() - 0.82 * b) / c).exp()
                })
                .collect::<Vec<_>>();
            (x, y)
        };
        let (x, mut y) = draw(-12., 10.);
        let law = propose(&x, &y).unwrap();
        let (test, actual) = draw(-18., 35.);
        assert!(fvu(&values(&law, &test), &actual).unwrap() < 1e-20, "{law}");
        y[302] += 0.002;
        assert!(propose(&x, &y).is_none());
    }
}
