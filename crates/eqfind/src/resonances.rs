//! Estimate a carrier common to two polynomial envelopes, on either side
//! of a quotient. At a resonance the oblique projection onto the denominator
//! along the numerator becomes singular. Its norm measures the *relative*
//! defect of the implicit equation, even on a short arc where sine, cosine
//! and low order powers are almost collinear.
//! The reciprocal of the operator norm is the smallest attainable
//! ||P - yD|| / ||yD||. No constant or other coefficient of D is fixed
//! until an actual dependence identifies a safe pivot.

use eqfind_core::check::{fvu, predict};
use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::{axpy, dot, median, norm, std};
use eqfind_core::{Columns, Expr, Mat};

mod joint;

const PILOT: usize = 184;

#[derive(Clone, Copy)]
struct Term {
    poly: usize,
    den: bool,
    wave: usize,
}

struct Bank<'a> {
    x: &'a Mat,
    y: &'a [f64],
    n: usize,
    scale: f64,
    center: f64,
    axes: Vec<Vec<f64>>,
    widths: Vec<f64>,
    factors: Vec<[usize; 3]>,
    lengths: [usize; 4],
    base: Vec<f64>,
}

impl<'a> Bank<'a> {
    fn new(x: &'a Mat, y: &'a [f64]) -> Option<Self> {
        let d = x.cols();
        let n = y.len().min(PILOT);
        let center = median(&y[..n]);
        let mad = median(&y[..n].iter().map(|t| (t - center).abs()).collect::<Vec<_>>());
        let scale = mad.max(center.abs());
        if !scale.is_normal() || mad < 1e-10 * scale {
            return None;
        }
        let axes: Vec<Vec<f64>> = (0..d).map(|j| x.col_iter(j).take(n).collect()).collect();
        let widths: Vec<_> = axes.iter().map(|a| std(a)).collect();
        // Avoid ill-conditioned uncentered powers on a narrow extrapolation
        // arc. There the polynomial and carrier are not separately identifiable.
        if !widths.iter().zip(&axes).all(|(&w, col)| (1e-16..1e16).contains(&w) && col.iter().all(|v| v.abs() < 5. * w)) {
            return None;
        }
        let count = (d + 1) * (d + 2) * (d + 3) / 6;
        let mut factors = Vec::with_capacity(count);
        factors.push([0; 3]);
        let mut base = Vec::with_capacity(n * (count + (d + 1) * (d + 2) / 2));
        base.extend(y[..n].iter().map(|t| mad / mad.hypot(*t - center)));
        let mut lengths = [1; 4];
        let mut start = 0;
        for degree in 1..=3 {
            let end = factors.len();
            for i in start..end {
                let t = factors[i];
                for j in t[0].max(1)..=d {
                    factors.push([j, t[0], t[1]]);
                    let inv = widths[j - 1].recip();
                    for (r, &z) in axes[j - 1].iter().enumerate() {
                        base.push(base[i * n + r] * (z * inv));
                    }
                }
            }
            lengths[degree] = factors.len();
            start = end;
        }
        for poly in 0..lengths[2] {
            for (r, z) in y[..n].iter().enumerate() {
                base.push(base[poly * n + r] * (z / scale));
            }
        }
        Some(Self { x, y, n, scale, center, axes, widths, factors, lengths, base })
    }

    fn column(&self, t: Term) -> &[f64] {
        let offset = (t.poly + usize::from(t.den) * self.lengths[3]) * self.n;
        &self.base[offset..offset + self.n]
    }

    fn frame(&self, degree: usize) -> Option<Frame> {
        let extra = if degree == 1 { 4 } else { 2 * (self.lengths[2] + self.lengths[1]) };
        let width = self.lengths[degree] + self.lengths[degree.min(2)] + extra;
        let mut f = Frame::new(self.n, width);
        for den in [false, true] {
            for poly in 0..self.lengths[if den { degree.min(2) } else { degree }] {
                let t = Term { poly, den, wave: 0 };
                f.push(t, self.column(t), None)?;
            }
        }
        Some(f)
    }

    // Whiten the residuals of the possible divisors after removing the
    // polynomial trend. A peak in either channel can reveal the carrier:
    // one is a numerator wave, the other a denominator wave.
    fn peaks(&self, f: &Frame) -> Vec<Peak> {
        const BINS: usize = 48;
        let n = self.n;
        let unit = &self.base[..n];
        let mut signal = self.base[n * self.lengths[3]..][..n].to_vec();
        axpy(-self.center / self.scale, unit, &mut signal);
        let mut channels = Vec::with_capacity(2 * n * self.lengths[2]);
        for v in [unit, &signal] {
            let scale = norm(v).recip();
            for q in f.q[n * self.lengths[3]..n * f.terms.len()].chunks_exact(n) {
                channels.extend(v.iter().zip(q).map(|(a, b)| a * b * scale));
            }
        }
        let mut peaks = Vec::new();
        let mut rot = vec![(0., 0.); n];
        let mut s = vec![0.; n];
        let mut c = vec![0.; n];
        for (axis, x) in self.axes.iter().enumerate() {
            let step = 0.8 / self.widths[axis];
            for (p, z) in rot.iter_mut().zip(x) {
                *p = (step * z).sin_cos();
            }
            s.fill(0.);
            c.fill(1.);
            let mut profile = [0.; BINS + 1];
            for score in &mut profile[1..] {
                for ((sn, cs), &(a, b)) in s.iter_mut().zip(&mut c).zip(&rot) {
                    (*sn, *cs) = (*sn * b + *cs * a, *cs * b - *sn * a);
                }
                for block in channels.chunks_exact(self.lengths[2] * n) {
                    // Twice the leading eigenvalue of the two-quadrature
                    // Gram matrix. This optimizes phase and is independent
                    // of the ordering of the possible divisors.
                    let (mut ss, mut cc, mut sc) = (0., 0., 0.);
                    for v in block.chunks_exact(n) {
                        let (u, w) = (dot(&s, v), dot(&c, v));
                        ss += u * u;
                        cc += w * w;
                        sc += u * w;
                    }
                    *score += ss + cc + ((ss - cc).powi(2) + 4. * sc * sc).sqrt();
                }
            }
            for k in 2..BINS {
                let a = profile[k - 1];
                let b = profile[k];
                let c = profile[k + 1];
                // Incoherent power grows with the dimension of the quotient.
                let noise = (self.lengths[2] as f64 + 6.) * 3. / n as f64;
                if b > noise && b > a && b >= c {
                    let offset = 0.5 * (c - a) / (2. * b - a - c);
                    peaks.push(Peak { axis, w: (k as f64 + offset) * step, step, score: b });
                }
            }
        }
        peaks.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
        peaks
    }

    fn search(&self, f: &mut Frame, p: Peak, max_order: usize, scratch: &mut [f64]) -> Option<Expr> {
        let base = f.terms.len();
        let init = f.gain();
        let (sin, rest) = scratch.split_at_mut(self.n);
        let (cos, rest) = rest.split_at_mut(self.n);
        let (grad, weights) = rest.split_at_mut(self.n);
        let x = &self.axes[p.axis];
        // The envelope spaces nest: retain the previous columns when a
        // pilot did not move the frequency. Only track a mode when its
        // projection grows faster than the dimension of the new space.
        for order in 0..=max_order {
            let mut last = init;
            let mut w = p.w;
            for it in 0..12 {
                let start = if f.terms.len() == base {
                    for ((s, c), z) in sin.iter_mut().zip(&mut *cos).zip(x) {
                        (*s, *c) = (w * z).sin_cos();
                    }
                    0
                } else {
                    self.lengths[order - 1]
                };
                'terms: for poly in start..self.lengths[order] {
                    for den in [false, true] {
                        if den && poly >= self.lengths[1] {
                            continue;
                        }
                        for wave in 1..=2 {
                            let t = Term { poly, den, wave };
                            let r = f.push(t, self.column(t), Some(if wave == 1 { sin } else { cos }))?;
                            if r < 1e-13 {
                                break 'terms;
                            }
                        }
                    }
                }
                let gain = f.gain();
                if it == 0 && order == 1 && gain < 1.34 * init {
                    return None;
                }
                if gain < last * if it == 0 { 1.24 + 0.36 * order as f64 } else { 1.15 } {
                    if it > 0 && order == 0 && gain > 2. * init && w > 4. * p.step && p.score > 0.5 {
                        if let Some(law) = self.folded(f, base, p.axis, w) {
                            return Some(law);
                        }
                        f.terms.truncate(base);
                    }
                    break;
                }
                last = gain;
                let strength = f.direction(weights)?;
                if strength > 1e12 {
                    return self.finish(&f.terms, &weights[..f.terms.len()], p.axis, w, None);
                }
                // Variable projection leaves one residual direction within Q,
                // plus the component of the derivative perpendicular to Q.
                grad.fill(0.);
                let mut shift = 0.;
                for (j, &t) in f.terms.iter().enumerate().skip(base) {
                    let (s, a) = if t.wave == 1 { (&*cos, weights[j]) } else { (&*sin, -weights[j]) };
                    for (((g, z), u), v) in grad.iter_mut().zip(x).zip(s).zip(self.column(t)) {
                        *g += a * z * u * v;
                    }
                }
                for (q, a) in f.q.chunks_exact(self.n).zip(&f.vector[..f.terms.len()]) {
                    let proj = dot(q, grad);
                    shift += a * proj;
                    axpy(-proj, q, grad);
                }
                let dw = -shift / (shift * shift + dot(grad, grad));
                if !(dw.abs() < 1.6 * p.step && w + dw > 0.04 * p.step) {
                    break;
                }
                w += dw;
                f.terms.truncate(base);
            }
            if w != p.w {
                f.terms.truncate(base);
            }
        }
        None
    }

    // A genuine second harmonic need not be a second clock. For an even
    // fold cos(h sin(t/2)), the first two phasors are proportional to
    // J2(h) exp(i phi) and J4(h) exp(2i phi). Their ratio fixes the
    // orientation and gives the small-depth seed J4/J2 ~ h²/48.
    fn folded(&self, f: &mut Frame, base: usize, axis: usize, mut w: f64) -> Option<Expr> {
        f.terms.truncate(base);
        let term = Term { poly: 0, den: false, wave: 1 };
        let unit = self.column(term);
        let x = &self.axes[axis];
        let mut cols = vec![0.; 4 * self.n];
        for (i, &z) in x.iter().enumerate() {
            let (s, c) = (w * z).sin_cos();
            cols[i] = s;
            cols[self.n + i] = c;
            cols[2 * self.n + i] = 2. * s * c;
            cols[3 * self.n + i] = c * c - s * s;
        }
        for v in cols.chunks_exact(self.n) {
            f.push(term, unit, Some(v))?;
        }
        let mut weights = vec![0.; base + 4];
        f.direction(&mut weights)?;
        let [s, c, u, v] = weights[base..] else { unreachable!() };
        let mut phase = (-s).atan2(c);
        let (a, b) = (2. * phase).sin_cos();
        let ratio = (b * v - a * u) / s.hypot(c);
        if ratio < 0. {
            phase += std::f64::consts::PI;
        }
        let mut depth = (48. * ratio.abs()).sqrt();
        let last = base + 3;
        for _ in 0..10 {
            if !(0.05..5.).contains(&depth) {
                return None;
            }
            for (i, &z) in x.iter().enumerate() {
                let (s, c) = (0.5 * (w * z + phase)).sin_cos();
                let (u, v) = (depth * s).sin_cos();
                cols[self.n + i] = -0.5 * depth * c * u;
                cols[i] = z * cols[self.n + i];
                // Differentiate the defect divided by depth². Otherwise
                // zero depth would make every table look resonant.
                cols[2 * self.n + i] = -s * u - 2. * (v - 1.) / depth;
                cols[3 * self.n + i] = v;
            }
            f.terms.truncate(base);
            for v in cols.chunks_exact(self.n) {
                f.push(term, unit, Some(v))?;
            }
            weights.fill(0.);
            let defect = f.r[last * f.width + last];
            weights[last] = defect;
            f.solve(&mut weights);
            let delta = &weights[base..last];
            if defect < 1e-12 && norm(delta) < 1e-11 {
                weights[base..last].fill(0.);
                return self.finish(&f.terms, &weights, axis, w, Some((phase, depth)));
            }
            w += delta[0];
            phase += delta[1];
            depth += delta[2];
        }
        None
    }

    fn finish(&self, terms: &[Term], weights: &[f64], axis: usize, w: f64, folded: Option<(f64, f64)>) -> Option<Expr> {
        let peak = weights.iter().fold(0f64, |m, v| m.max(v.abs()));
        let mut support: Vec<_> = terms.iter().copied().zip(weights).filter(|(_, a)| a.abs() > 1e-7 * peak).collect();
        if support.len() > 32 || !support.iter().any(|(t, _)| t.wave != 0) || !support.iter().any(|(t, _)| t.poly != 0) {
            return None;
        }
        let anchor = support.iter().enumerate().filter(|(_, (t, _))| t.den).max_by(|(_, a), (_, b)| a.1.abs().total_cmp(&b.1.abs()))?.0;
        let last = support.len() - 1;
        support.swap(anchor, last);
        let n = self.y.len();
        let mut f = Frame::new(n, support.len());
        let mut col = vec![0.; n];
        let mut widths = Vec::with_capacity(support.len());
        let mut trig = vec![[1., 0., 0.]; n];
        let mut beta = vec![0.; support.len()];
        let mut freq = w;
        if folded.is_none()
            && let Some(q) = limit_denominator(w, 4096)
            && (q.to_f64() - w).abs() < 2e-10 * w
        {
            freq = q.to_f64();
        }
        for _ in 0..5 {
            f.terms.clear();
            widths.clear();
            for (t, row) in trig.iter_mut().zip(self.x.row_iter()) {
                let z = freq * row[axis];
                if let Some((phase, depth)) = folded {
                    t[1] = (depth * (0.5 * (z + phase)).sin()).cos();
                } else {
                    (t[1], t[2]) = z.sin_cos();
                }
            }
            for &(term, _) in &support {
                for (((v, tr), row), &y) in col.iter_mut().zip(&trig).zip(self.x.row_iter()).zip(self.y) {
                    *v = tr[term.wave] * if term.den { y } else { 1. };
                    for &j in &self.factors[term.poly] {
                        if j != 0 {
                            *v *= row[j - 1];
                        }
                    }
                }
                let width = norm(&col);
                widths.push(width);
                for v in &mut col {
                    *v /= width;
                }
                f.push(term, &col, None)?;
            }
            beta.fill(0.);
            beta[last] = f.r[last * f.width + last];
            f.solve(&mut beta);
            for (a, v) in beta.iter_mut().zip(&widths) {
                *a *= widths[last] / v;
            }
            if f.r[last * f.width + last] < 1e-10 {
                let side = |den| {
                    let theta = Expr::float(freq) * Expr::sym(axis);
                    Expr::sum((0..=2).map(|k| {
                        let poly = Expr::sum(support.iter().zip(&beta).filter(|((t, _), _)| t.den == den && t.wave == k).map(|((t, _), &a)| {
                            Expr::float(if den { a } else { -a })
                                * Expr::product(self.factors[t.poly].into_iter().filter(|j| *j != 0).map(|j| Expr::sym(j - 1)))
                        }));
                        match (k, folded) {
                            (1, Some((phase, depth))) => poly * (Expr::float(depth) * (Expr::float(0.5) * (&theta + Expr::float(phase))).sin()).cos(),
                            (1, None) => poly * theta.sin(),
                            (2, _) => poly * theta.cos(),
                            _ => poly,
                        }
                    }))
                };
                let law = side(false) / side(true);
                let pred = predict(&law, &Columns::new(self.x))?;
                let floor = 1e-12 * median(&self.y.iter().map(|t| t.abs()).collect::<Vec<_>>()).min(1.);
                if fvu(&pred, self.y)? <= 1e-22
                    && pred.iter().zip(self.y).all(|(&a, &b)| (b == 0. || (a != 0. && a.signum() == b.signum())) && (a - b).abs() <= 1e-10 * b.abs() + floor)
                {
                    return Some(law);
                }
            }
            if folded.is_some() {
                break;
            }
            col.fill(0.);
            for ((t, _), &a) in support.iter().zip(&beta) {
                if t.wave == 0 {
                    continue;
                }
                for (((v, tr), row), &y) in col.iter_mut().zip(&trig).zip(self.x.row_iter()).zip(self.y) {
                    let mut g = a * row[axis] * if t.wave == 1 { tr[2] } else { -tr[1] };
                    for &j in &self.factors[t.poly] {
                        if j != 0 {
                            g *= row[j - 1];
                        }
                    }
                    *v += g * if t.den { y } else { 1. };
                }
            }
            for q in f.q[..last * n].chunks_exact(n) {
                axpy(-dot(&col, q), q, &mut col);
            }
            let step = -dot(&col, &f.q[last * n..]) * f.r[last * f.width + last] * widths[last] / dot(&col, &col);
            if !(step.abs() < 0.01 * w) || freq + step == freq {
                break;
            }
            freq += step;
        }
        None
    }
}

#[derive(Clone, Copy)]
struct Peak {
    axis: usize,
    w: f64,
    step: f64,
    score: f64,
}

// A = Q R is the weighted implicit design, H selects denominator columns.
// J = R H R^-1 maps a residual in Q coordinates to the corresponding
// denominator contribution. Build J one column at a time from JR = RH.
struct Frame {
    n: usize,
    width: usize,
    terms: Vec<Term>,
    q: Vec<f64>,
    r: Vec<f64>,
    j: Vec<f64>,
    vector: Vec<f64>,
}

impl Frame {
    fn new(n: usize, width: usize) -> Self {
        Self {
            n,
            width,
            terms: Vec::with_capacity(width),
            q: vec![0.; n * width],
            r: vec![0.; width * width],
            j: vec![0.; width * width],
            vector: vec![0.; width],
        }
    }
    fn push(&mut self, term: Term, col: &[f64], wave: Option<&[f64]>) -> Option<f64> {
        let k = self.terms.len();
        let (q, v) = self.q.split_at_mut(self.n * k);
        let v = &mut v[..self.n];
        if let Some(w) = wave {
            for ((t, u), z) in v.iter_mut().zip(col).zip(w) {
                *t = u * z;
            }
        } else {
            v.copy_from_slice(col);
        }
        let r = &mut self.r[k * self.width..][..=k];
        for (a, u) in r.iter_mut().zip(q.chunks_exact(self.n)) {
            *a = dot(u, v);
            axpy(-*a, u, v);
        }
        let mut size = norm(v);
        if size < 1e-4 {
            for (a, u) in r.iter_mut().zip(q.chunks_exact(self.n)) {
                let b = dot(u, v);
                *a += b;
                axpy(-b, u, v);
            }
            size = norm(v);
        }
        if !size.is_normal() {
            return None;
        }
        r[k] = size;
        let inv = size.recip();
        for t in v {
            *t *= inv;
        }
        let (prev, z) = self.j.split_at_mut(k * self.width);
        let z = &mut z[..=k];
        if term.den {
            z.copy_from_slice(r);
        } else {
            z.fill(0.);
        }
        for (i, (a, u)) in r.iter().zip(prev.chunks_exact(self.width)).enumerate() {
            axpy(-*a, &u[..=i], &mut z[..=i]);
        }
        for t in z {
            *t *= inv;
        }
        self.terms.push(term);
        Some(size)
    }
    fn gain(&self) -> f64 {
        self.j.chunks_exact(self.width).take(self.terms.len()).enumerate().map(|(i, z)| dot(&z[..=i], &z[..=i])).sum::<f64>().sqrt()
    }
    fn solve(&self, v: &mut [f64]) {
        for (i, r) in self.r.chunks_exact(self.width).take(v.len()).enumerate().rev() {
            v[i] /= r[i];
            axpy(-v[i], &r[..i], &mut v[..i]);
        }
    }
    // Power iteration on JᵀJ, seeded by its largest diagonal entry.
    fn direction(&mut self, weights: &mut [f64]) -> Option<f64> {
        let k = self.terms.len();
        let x = &mut self.vector[..k];
        let y = &mut weights[..k];
        let mut best = 0.;
        for (i, z) in self.j.chunks_exact(self.width).take(k).enumerate() {
            let v = dot(&z[..=i], &z[..=i]);
            if v > best {
                best = v;
                x.fill(0.);
                x[i] = 1.;
            }
        }
        let mut gain = 0.;
        for _ in 0..4 {
            y.fill(0.);
            for (i, (&a, z)) in x.iter().zip(self.j.chunks_exact(self.width)).enumerate() {
                axpy(a, &z[..=i], &mut y[..=i]);
            }
            for (i, (a, z)) in x.iter_mut().zip(self.j.chunks_exact(self.width)).enumerate() {
                *a = dot(&y[..=i], &z[..=i]);
            }
            gain = norm(x);
            if !gain.is_normal() {
                return None;
            }
            let inv = gain.recip();
            for a in &mut *x {
                *a *= inv;
            }
        }
        y.copy_from_slice(x);
        self.solve(y);
        Some(gain.sqrt())
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(2..=4).contains(&x.cols()) || !(112..=512).contains(&y.len()) || x.rows() != y.len() {
        return None;
    }
    let bank = Bank::new(x, y)?;
    let mut f = bank.frame(3)?;
    if f.gain() > 1e10 {
        return None;
    }
    let mut scratch = vec![0.; 3 * bank.n + f.width];
    // On partial turns even a cubic trend may absorb most of the wave.
    // Try the smallest rational space before entering the spectrum.
    let mut short = bank.frame(1)?;
    if short.gain() > 5. {
        let base = short.terms.len();
        for (axis, &width) in bank.widths.iter().enumerate() {
            let step = 0.8 / width;
            short.terms.truncate(base);
            if let Some(law) = bank.search(&mut short, Peak { axis, w: step, step, score: 0. }, 0, &mut scratch) {
                return Some(law);
            }
        }
    }
    let peaks = bank.peaks(&f);
    let base = f.terms.len();
    for &p in peaks.iter().take(2) {
        f.terms.truncate(base);
        if let Some(law) = bank.search(&mut f, p, 2, &mut scratch) {
            return Some(law);
        }
        // On an incomplete cycle the first peak can be displaced by the
        // fitted polynomial. Probe the other half of the same interval.
        if p.w < 2.5 * p.step && p.score > 0.5 {
            f.terms.truncate(base);
            if let Some(law) = bank.search(&mut f, Peak { w: p.w - 0.5 * p.step, ..p }, 2, &mut scratch) {
                return Some(law);
            }
        }
    }
    peaks.into_iter().take(2).find_map(|p| joint::project(&bank, p))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    fn transfer(d: usize, seed: u64, law: impl Fn(&[f64]) -> f64) {
        let mut rng = Generator::new(seed);
        let mut draw = |n, r| {
            let x = Mat::from_vec(n, d, rng.uniform_vec(-r, r, n * d));
            let y = x.row_iter().map(&law).collect::<Vec<_>>();
            (x, y)
        };
        let (x, mut y) = draw(384, 1.9f64);
        let e = propose(&x, &y).expect("carrier lost");
        let (test, truth) = draw(192, 3.8);
        assert!(fvu(&Columns::new(&test).eval(&e), &truth).unwrap() < 1e-20, "{e}");
        y[357] += 0.01;
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn an_independent_second_phase_crosses_a_slanted_pole() {
        transfer(3, 8571, |x| {
            let q = x[1] + 0.047 * x[2] - 0.038 * x[0];
            0.05 * x[0] + 3.1 * (13.7 * x[2]).sin() + 0.89 * (0.53 * x[0] / q).sin()
        });
    }

    #[test]
    fn locked_second_harmonic_over_polynomial_background() {
        transfer(3, 7183, |x| (x[0] * x[0] - 0.73 * x[2] + 2.16 * (1.73 * (7.284 * x[1] + 0.39).sin()).cos()) / (1.8 - 0.18 * x[2]));
    }

    #[test]
    fn tilted_divisor_and_free_phase() {
        transfer(3, 1803, |x| {
            let (s, c) = (17.416237 * x[1]).sin_cos();
            (0.32 + x[1] * x[2] - 0.21 * x[0] + (1.7 + x[2]) * s + (0.43 - x[0]) * c) / (x[0] - 0.48 * x[2] + 0.72)
        });
    }

    #[test]
    fn both_quadratures_cross_the_divisor() {
        transfer(2, 450, |x| {
            let (s, c) = (7.203741 * x[0]).sin_cos();
            (2.1 + x[0] * x[1] - 0.48 * s + x[1] * c) / (x[1] + 0.44 + (0.26 * x[1] - 0.72) * s + 0.93 * c)
        });
    }

    #[test]
    fn partial_arc_inside_the_divisor() {
        transfer(3, 729, |x| (x[2] + 1.28 * x[1] - 0.79) / (0.3 * x[0] + 0.81 * x[2] + 1.9 + (0.56143 * x[0] - 0.3915).cos()));
    }

    #[test]
    fn cubic_background_with_a_bilinear_divisor() {
        transfer(4, 3781, |x| {
            let (s, c) = (11.17065 * x[3]).sin_cos();
            (1.14 + x[0] * x[1] * x[2] - 0.46 * s + 1.23 * c) / (x[0] * x[1] + 0.39 * x[2] - 0.65)
        });
    }
}
