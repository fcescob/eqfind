//! Separate a weak transient from a polynomial background by projecting
//! both the signal and the candidate curve off the same QR basis. In log
//! coordinates the background is a power law times an exponential and a
//! second rate produces a log-sum-exp correction, not another linear term.
use super::*;

#[derive(Clone, Copy)]
struct Curve {
    axis: Term,
    anchor: f64,
    slope: f64,
    bend: f64,
}

fn axis_values(sample: &Sample<'_>, axis: Term, out: &mut [f64]) {
    for (v, &i) in out.iter_mut().zip(&sample.rows) {
        let x = sample.x.row(i);
        *v = axis.0.value(x, 0.) * axis.1.value(x, 0.);
    }
}

fn half_power(v: f64) -> f64 {
    let half = (v * 2.).round() * 0.5;
    if (half - v).abs() < 1e-5 * v.abs() { half } else { v }
}

impl Curve {
    fn emit(&self, sample: &Sample<'_>, qr: &Span, log: bool, b: &[f64], scale: f64, resolved: bool) -> Option<Expr> {
        let coefficient = |j| b[j] * scale / qr.scales[j];
        let shift = self.slope * self.anchor;
        let centered = shift.abs() > 100.;
        let mut gain = coefficient(b.len() - 1);
        let power = if self.bend == 0. { 0. } else { gain / self.bend };
        if !power.is_finite() || !gain.is_finite() {
            return None;
        }
        let mut combined = false;
        let mut polynomial = Vec::new();
        let mut sign = sample.y[sample.rows[0]].signum();
        let mut amplitude = Expr::one();
        for (j, &v) in b[..b.len() - 1].iter().enumerate() {
            if v.abs() < 1e-12 {
                continue;
            }
            let term = qr.names[j];
            let value = coefficient(j);
            if !value.is_finite() {
                return None;
            }
            if let Log(i) = term.0 {
                // |x|^q (1+c |x|^r)^p = (|x|^-r + c)^p if q + rp = 0.
                // Test the reduced model on the data, not just its exponents.
                if self.bend != 0. && self.axis.0 == Log(i) && !centered && (value + self.slope * power).abs() < 1e-5 {
                    combined = true;
                } else {
                    amplitude = amplitude * sample.power(i, constant(value), &mut sign);
                }
            } else {
                polynomial.push(constant(value) * term.expr(&Expr::one()));
            }
        }
        // An unresolved bend is admissible only after eliminating the
        // free power via an algebraic cancellation, checked on every row.
        let algebraic = combined && (2. * half_power(power)).fract() == 0.;
        if polynomial.len() > SPARSE || !resolved && !algebraic {
            return None;
        }
        let background = Expr::sum(polynomial);
        let mut bend = self.bend;
        if !centered {
            let scale = (-shift).exp();
            gain *= scale;
            bend *= scale;
        }
        let transient = if let Log(i) = self.axis.0
            && !centered
        {
            let x = if sample.rows.iter().all(|&row| sample.x[(row, i)] > 0.) { Expr::sym(i) } else { Expr::sym(i).abs() };
            if combined {
                let part = (x.pow(&constant(half_power(-self.slope))) + constant(half_power(bend))).pow(&constant(half_power(power)));
                return sample.verify(times_exp(constant(sign) * amplitude * part, background));
            }
            x.pow(&constant(self.slope))
        } else if centered {
            centered_product(self.slope, self.axis.expr(&Expr::one()), self.anchor).exp()
        } else {
            (constant(self.slope) * self.axis.expr(&Expr::one())).exp()
        };
        let expr = if !log {
            background + constant(gain) * transient
        } else {
            let correction = if bend == 0. { (constant(gain) * transient).exp() } else { (Expr::one() + constant(bend) * transient).pow(&constant(power)) };
            times_exp(constant(sign) * amplitude * correction, background)
        };
        sample.verify(expr)
    }

    // h = log(1 + c exp(t))/c is regular at c = 0. The columns for a
    // log-rate step and a curvature step are assembled alongside h. Only
    // fit c when the residual is resolved and cannot be removed by rate.
    fn solve(mut self, sample: &Sample<'_>, qr: &mut Span, y: &[f64], log: bool, initial: f64) -> Option<Expr> {
        let base = qr.rank;
        let mut axis = [0.; ROWS];
        let mut slope = [0.; ROWS];
        let mut bend = [0.; ROWS];
        axis_values(sample, self.axis, &mut axis);
        let mut previous = initial;
        let mut snapped = false;
        for _ in 0..12 {
            qr.rank = base;
            let mut active = 0;
            for (i, v) in qr.work().iter_mut().enumerate() {
                let t = self.slope * (axis[i] - self.anchor);
                let e = t.exp();
                active += usize::from(e > 1e-8);
                let c = self.bend;
                if c == 0. {
                    *v = e;
                    slope[i] = e * t;
                    if log {
                        bend[i] = -0.5 * e * e;
                    }
                } else {
                    *v = (c * e).ln_1p() / c;
                    let dt = e / (1. + c * e);
                    slope[i] = dt * t;
                    bend[i] = if c.abs() < 1e-8 { -0.5 * e * e } else { (dt - *v) / c };
                }
            }
            if active < 6 || !(1e-7..=1.001).contains(&qr.project(self.axis)) {
                return None;
            }
            qr.rank += 1;
            qr.work().copy_from_slice(y);
            let miss = qr.project(RHS);
            let exact = miss < 8e-15 && miss < initial * 1e-5;
            // A weak power can borrow coefficients from the background.
            // Test a nearby half-power by refitting the *whole* projection.
            if exact && !log && !snapped && matches!(self.axis.0, Log(_)) {
                let half = half_power(self.slope);
                if half != self.slope {
                    self.slope = half;
                    previous = initial;
                    snapped = true;
                    continue;
                }
            }
            let fitted = exact.then(|| qr.weights());
            let scale = qr.scales[base + 1];
            let amplitude = qr.r[(base + 1) * WIDTH + base] / qr.r[base * WIDTH + base];
            if !exact && miss > 0.98 * previous {
                return None;
            }
            previous = miss;
            qr.work().copy_from_slice(&slope[..y.len()]);
            qr.insert(RHS);
            if qr.rank != base + 2 {
                return None;
            }
            qr.work().copy_from_slice(y);
            let mut remaining = qr.project(RHS);
            if log && (self.bend != 0. || !exact && remaining > 0.4 * miss) {
                qr.work().copy_from_slice(&bend[..y.len()]);
                qr.insert(RHS);
                if qr.rank != base + 3 {
                    return None;
                }
                qr.work().copy_from_slice(y);
                remaining = qr.project(RHS);
            }
            if let Some(b) = fitted
                && (snapped || miss < 5e-16 || remaining >= 0.2 * miss)
            {
                // Demand a visible component in the last tangent orthogonal
                // to all the others. A saturated tail can otherwise appear
                // to identify an arbitrary bend and power.
                let j = qr.rank - 1;
                let sensitivity = b[base].abs() * qr.scales[j] * qr.r[j * WIDTH + j] / qr.scales[base];
                let resolved = sensitivity * if j == base + 2 { self.bend.abs() } else { 1. } > 1e-11;
                return self.emit(sample, qr, log, &b[..base + 1], scale, resolved);
            }
            if remaining > 0.7 * miss {
                return None;
            }
            let b = qr.weights();
            // Use the joint amplitude correction for the log-sum-exp
            // chart; otherwise take a projected step in log-rate.
            let denom = if log { b[base] } else { amplitude };
            let step = |j| b[j] / denom * (qr.scales[base] / qr.scales[j]);
            let dr = step(base + 1);
            self.slope *= if log { (1. + dr).clamp(0.5, 2.) } else { dr.clamp(-0.7, 0.7).exp() };
            if qr.rank == base + 3 {
                self.bend += step(base + 2);
                if self.bend <= -1. || !self.bend.is_finite() {
                    return None;
                }
            }
        }
        None
    }
}

fn search(sample: &Sample<'_>, qr: &mut Span, y: &[f64], log: bool) -> Option<Expr> {
    let n = qr.n;
    if n < 4 * (qr.rank + 3) {
        return None;
    }
    qr.work().copy_from_slice(y);
    let miss = qr.project(RHS);
    if !(1e-11..0.1).contains(&miss) {
        return None;
    }
    let mut residual = [0.; ROWS];
    residual[..n].copy_from_slice(qr.work());
    let quotient = (log && sample.log_ss > 4. * n as f64 && n >= 4 * (2 + 5 * sample.x.cols())).then(|| Sample::log_seed(qr));
    let d = sample.x.cols();
    let mut best = [(0.9, None); 2];
    let axes = (0..d).flat_map(|i| {
        [Term(X(i), One, Main), Term(Log(i), One, Main)].into_iter().chain((0..d).filter(move |&j| j != i).map(move |j| Term(X(i), Inv(j), Main)))
    });
    let mut g = [0.; ROWS];
    let mut wave = [0.; ROWS];
    for axis in axes {
        axis_values(sample, axis, &mut g);
        let lo = g[..n].iter().copied().fold(f64::INFINITY, f64::min);
        let hi = g[..n].iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if !(hi - lo).is_normal() {
            continue;
        }
        let mut candidate = best[1].0;
        let mut choice = None;
        for (anchor, mut slope) in [(hi, 1. / (hi - lo)), (lo, -1. / (hi - lo))] {
            for (v, &x) in wave[..n].iter_mut().zip(&g) {
                *v = ((x - anchor) * slope).exp();
            }
            // Repeated squaring scans length scales without evaluating the
            // exponential again. Stop before a lone peak can win the scan.
            for _ in 0..11 {
                // The residual is already orthogonal to the background.
                // Only the denominator of its cosine needs projecting.
                let v = &wave[..n];
                let ss = dot(v, v);
                let left = ss - qr.q[..qr.rank * n].chunks_exact(n).map(|q| dot(q, v).powi(2)).sum::<f64>();
                if left > 1e-10 * ss {
                    let score = dot(v, &residual[..n]).abs() / left.sqrt();
                    if score > candidate {
                        candidate = score;
                        choice = Some(Curve { axis, anchor, slope, bend: 0. });
                    }
                }
                let mut active = 0;
                for v in &mut wave[..n] {
                    *v *= *v;
                    active += usize::from(*v > 1e-8);
                }
                if active < 6 {
                    break;
                }
                slope *= 2.;
            }
        }
        if choice.is_some() {
            best[1] = (candidate, choice);
            if candidate > best[0].0 {
                best.swap(0, 1);
            }
        }
    }
    let base = qr.rank;
    for curve in best.into_iter().filter_map(|(_, curve)| curve) {
        if let Some(expr) = curve.solve(sample, qr, y, log, miss) {
            return Some(expr);
        }
        qr.rank = base;
    }
    let (rate, carrier) = quotient?;
    let (rate, _) = sample.active(rate)?;
    refine(sample, qr, rate, Model::Quotient(carrier))
}

// For y = P exp(r·x), affine P, d²log|y|/dx_i² = -(P_i/P)². If this
// accounts for a fitted slope there is no need to initialize a rate there.
// Otherwise the Newton step starts at an almost constant amplitude, with
// rate tangents nearly collinear with the fitted affine part.
fn separate(sample: &Sample<'_>, qr: &mut Span, affine: usize) -> Option<Rate> {
    qr.work().copy_from_slice(&sample.log_y);
    let miss = qr.project(RHS);
    if miss * qr.scales[qr.rank] > 0.05 * sample.log_ss.sqrt() {
        return None;
    }
    let mut curvature = [0.; DIM];
    for (j, &v) in qr.weights()[affine..qr.rank].iter().enumerate() {
        let k = j + affine;
        if let Term(X(i), X(l), _) = qr.names[k]
            && i == l
        {
            curvature[i] = -2. * v * qr.scales[qr.rank] / qr.scales[k];
        }
    }
    qr.rank = affine;
    qr.work().copy_from_slice(&sample.log_y);
    qr.project(RHS);
    let (mut rate, _) = Sample::log_seed(qr);
    let mut separated = false;
    for (a, &c) in rate.iter_mut().zip(&curvature) {
        if c > 0.5 * *a * *a {
            *a = 0.;
            separated = true;
        }
    }
    (separated && rate.iter().any(|&v| v != 0.)).then_some(rate)
}

pub(super) fn project(sample: &Sample<'_>) -> Option<Expr> {
    let d = sample.x.cols();
    let n = sample.rows.len();
    if n < 32 {
        return None;
    }
    let mut qr = Span::new(n, 5 + 5 * d);
    let mut target = [0.; ROWS];
    for (u, &i) in target.iter_mut().zip(&sample.rows) {
        *u = sample.y[i];
    }
    let add = |qr: &mut Span, term| {
        axis_values(sample, term, qr.work());
        qr.insert(term);
    };
    add(&mut qr, Term(One, One, Main));
    for i in 0..d {
        add(&mut qr, Term(X(i), One, Main));
    }
    let affine = qr.rank;
    if let Some(e) = search(sample, &mut qr, &target[..n], false) {
        return Some(e);
    }
    let mut rate = None;
    if n >= 4 * (affine + (d + 1) * d / 2 + 3) {
        for i in 0..d {
            for j in 0..=i {
                add(&mut qr, Term(X(i), X(j), Main));
            }
        }
        if let Some(e) = search(sample, &mut qr, &target[..n], false) {
            return Some(e);
        }
        rate = separate(sample, &mut qr, affine);
    }
    qr.rank = affine;
    if let Some(e) = pencil::project(sample, &mut qr, &target[..n]) {
        return Some(e);
    }
    sample.add_logs(&mut qr);
    search(sample, &mut qr, &sample.log_y, true).or_else(|| refine(sample, &mut qr, rate?, Model::Affine))
}
