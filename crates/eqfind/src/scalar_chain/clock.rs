//! A regular arc supplies a local phase, up to reflection and translation.
//! Eliminate those gauges on the arc before continuing a law through folds.
use super::*;

const M: usize = 48;

// A two-term polynomial clock is a plane after centring. For a fractional
// clock t = k/(x-c) + f use xt = c*t + f*x + (k-c*f) instead. Only the
// initial estimate is in homogeneous coordinates: all fits and vetoes below
// are performed on the actual signal.
fn project(chart: &[Row], phase: &[f64], law: &mut Chain) -> f64 {
    let mut best = f64::INFINITY;
    for (q, m) in [(1, 2), (1, 3), (2, 3), (0, 0)] {
        let values = |r: &Row, t: f64| {
            if q == 0 { (t, r.x, r.x * t) } else { (power(r.x, q), power(r.x, m), t) }
        };
        let (mut a, mut b, mut y) = (0., 0., 0.);
        for (r, &t) in chart.iter().zip(phase) {
            let (u, v, w) = values(r, t);
            a += u;
            b += v;
            y += w;
        }
        let n = chart.len() as f64;
        let (a, b, y) = (a / n, b / n, y / n);
        let mut reg = Plane::default();
        for (r, &t) in chart.iter().zip(phase) {
            let (u, v, w) = values(r, t);
            reg.add(u - a, v - b, w - y);
        }
        let (u, v, _) = reg.fit();
        let w = y - u * a - v * b;
        let (drive, k, c, f) = if q == 0 { (Drive::Fraction, w + u * v, u, v) } else { (Drive::Polynomial(q, m), u, v, w) };
        let mut err = 0.;
        for (r, &t) in chart.iter().zip(phase) {
            err += (drive.jet(r.x, k, c, f).0 - t).powi(2);
        }
        if err < best {
            best = err;
            law.drive = drive;
            law.p[0] = k;
            law.p[2] = c;
            law.p[3] = f;
        }
    }
    best
}

// The slope of log|phase| against log|x| estimates the order of its zero.
// Remove this power before projecting. The fit remains two-dimensional even
// when raising a short polynomial to that power would create many terms.
fn root(chart: &[Row], angle: &[f64], mut law: Chain) -> Option<Chain> {
    let mut order = Plane::default();
    let zero = angle[0];
    let edge = angle[..chart.len()].iter().map(|t| t - zero).max_by(|a, b| a.abs().total_cmp(&b.abs()))?;
    // At a high-order zero the smallest radii lose nearly all significant
    // digits to the unknown DC level. Use relative excursions instead.
    let visible = || chart.iter().zip(angle).map(|(r, t)| (r.x, t - zero)).filter(|&(_, v)| v.abs() > 0.005 * edge.abs());
    for (x, v) in visible() {
        order.add(x.abs().ln(), 1., v.abs().ln());
    }
    let q = order.fit().0.round();
    if order.bb < 5. || !(2.0..=8.0).contains(&q) {
        return None;
    }
    let mut reg = Plane::default();
    for (x, v) in visible() {
        let sign = if q % 2. == 0. { x } else { v };
        reg.add(x, x * x, v.abs().powf(q.recip()).copysign(sign));
    }
    let (a, b, e) = reg.fit();
    if e > 1e-5 {
        return None;
    }
    law.drive = Drive::Ramified(q as u8);
    law.p[0] = a;
    law.p[2] = b;
    if q % 2. == 0. && law.carrier == Sin && law.inner == Id {
        law.p[5] = law.p[5].copysign(edge);
    }
    law.fit(chart, 18);
    Some(law)
}

fn polynomial(rows: &[Row], n: usize, floor: f64, op: Op, amp: f64, bias: f64) -> Option<Chain> {
    let chart = &rows[..n];
    let mut angle = [0.; M];
    let mut phase = [0.; M];
    for (t, r) in angle.iter_mut().zip(chart) {
        let u = (r.y - bias) / amp;
        *t = match op {
            Tan => u.atan(),
            Cos => u.clamp(-1., 1.).acos().copysign(r.x),
            Exp => ((r.y.abs().ln() - bias) / amp).clamp(-1., 1.).asin(),
            _ => u.clamp(-1., 1.).asin(),
        };
    }
    if op == Tan {
        // A tangent pole is a regular point on the projective line. Walk
        // outwards on each ray independently so the two sides of the
        // origin never have to agree on a global winding count.
        let mut last = [angle[0]; 2];
        for (t, r) in angle.iter_mut().zip(chart) {
            let prev = &mut last[usize::from(r.x < 0.)];
            *t += PI * ((*prev - *t) / PI).round();
            *prev = *t;
        }
    }
    let (lo, hi) = angle[..n].iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &t| (l.min(t), h.max(t)));
    if hi - lo < 1e-5 {
        return None;
    }
    let span = (hi - lo).powi(2) * n as f64;
    let mut direct = if op == Exp {
        let mut law = Chain::new(Sin, Exp, Id);
        law.p[1] = amp;
        law.p[5] = bias.exp().copysign(rows[0].y);
        law
    } else {
        let mut law = Chain::new(op, Id, Id);
        law.p[5] = amp;
        law.p[6] = bias;
        law.offset = true;
        law
    };
    if n >= 12
        && angle[0].abs() < 0.05
        && let Some(law) = root(chart, &angle, direct)
        && let Some(model) = law.transport(rows, n, floor)
    {
        return Some(model);
    }
    let score = project(chart, &angle, &mut direct) / span;
    if score < 0.0004 {
        direct.fit(chart, 18);
        if let Some(model) = direct.transport(rows, n, floor) {
            return Some(model);
        }
    }
    // Another periodic link compresses the observed angles. The gain is
    // unknown but must bound them. Profile it in inverse coordinates, where
    // almost linear and strongly compressed arcs share an error scale.
    if score > 0.004 || matches!(op, Cos | Exp) {
        return None;
    }
    let peak = hi.abs().max(lo.abs());
    let mut best = 0.00002;
    let mut seed = None;
    for ratio in [1.01, 1.1, 1.25, 1.55, 2., 3., 5.] {
        let g = ratio * peak;
        for (v, &t) in phase.iter_mut().zip(&angle).take(n) {
            *v = (t / g).asin();
        }
        let mut law = Chain::new(Sin, op, Id);
        law.offset = bias != 0.;
        law.p[1] = g;
        law.p[5] = amp;
        law.p[6] = bias;
        let score = project(chart, &phase, &mut law) * g * g / span;
        if score < best {
            seed = Some(law);
            best = score;
        }
    }
    let mut law = seed?;
    law.fit(chart, 32);
    law.transport(rows, n, floor)
}

// Project modulated angles on a carrier and a low-degree drift, or on a
// product of two independently wound carriers. The absolute-value ordering
// isolates the central lobe even for a chirp with unresolved outer turns.
fn modulated(rows: &[Row], n: usize, floor: f64, base: Chain, angle: &[f64]) -> Option<Chain> {
    let chart = &rows[..n];
    let radius = rows[n - 1].x.abs();
    let limit = if base.inner == Id { 0.003 } else { 0.0002 };
    for carrier in [Sin, Cos, Tan] {
        let mut law = base;
        let mut best = limit;
        let mut product = law;
        let mut product_cost = 0.0002;
        for j in 1..=12 {
            let k = (if carrier == Tan { 1.46 } else { 3. }) * (j as f64 / 12.) / radius;
            let mut u = [0.; M];
            let mut reg = [Plane::default(); 5];
            for ((v, r), &t) in u.iter_mut().zip(chart).zip(angle) {
                *v = carrier.jet(k * r.x).0;
                for (p, x) in reg.iter_mut().zip([1., r.x, r.x * r.x]) {
                    p.add(x * *v, x, t);
                }
                reg[3].add(*v, r.x, t);
                reg[4].add(*v, r.x * r.x, t);
            }
            for (i, (p, term)) in reg.iter().zip([Term::One, Term::X, Term::Square, Term::X, Term::Square]).enumerate() {
                let (g, c, score) = p.fit();
                if score < best {
                    law.carrier = carrier;
                    law.gate = if i < 3 { term } else { Term::One };
                    law.phase = term;
                    law.p[..4].copy_from_slice(&[k, g, c, 0.]);
                    best = score;
                }
            }
            if law.outer != Id {
                continue;
            }
            for q in [1, 2] {
                // Fit the first two nonzero Taylor coefficients of the
                // multiplier, rather than a second frequency grid. Their
                // ratio gives the squared frequency, independently of gain.
                let mut reg = [Plane::default(); 2];
                for ((&v, r), &t) in u.iter().zip(chart).zip(angle) {
                    let z = power(r.x, q);
                    reg[0].add(v, v * z * z, t);
                    reg[1].add(v * z, v * z * z * z, t);
                }
                for (p, op) in reg.iter().zip([Cos, Sin]) {
                    let (a, b, score) = p.fit();
                    if score < product_cost && a * b < 0. {
                        let f = (if op == Cos { -2. } else { -6. } * b / a).sqrt();
                        let g = if op == Cos { a } else { a / f };
                        product.carrier = carrier;
                        product.gate = Term::Harmonic(op, q);
                        product.p[..4].copy_from_slice(&[k, g, 0., f]);
                        product_cost = score;
                    }
                }
            }
        }
        if best < limit {
            law.fit(chart, if law.inner == Id { 18 } else { 30 });
            if let Some(model) = law.transport(rows, n, floor) {
                return Some(model);
            }
        }
        if product_cost < 0.0002 {
            product.fit(chart, 30);
            if let Some(model) = product.transport(rows, n, floor) {
                return Some(model);
            }
        }
    }
    None
}

pub(super) fn recover(rows: &[Row], lo: f64, hi: f64, floor: f64) -> Option<Chain> {
    let range = hi - lo;
    let bounded = range < 8. * floor;
    let bias = if (hi + lo).abs() < 0.015 * range { 0. } else { (lo + hi) / 2. };
    let amp = if bounded { (hi - bias).max(bias - lo) } else { 1. };
    let link = if bounded { Sin } else { Tan };
    for n in [M.min(rows.len()), 24, 10] {
        if rows[0].x.abs() > 0.45 * rows[n - 1].x.abs() {
            continue;
        }
        if let Some(law) = polynomial(rows, n, floor, link, amp, if bounded { bias } else { 0. }) {
            return Some(law);
        }
        if !bounded
            && lo < 0.
            && hi > 0.
            && let Some(law) = polynomial(rows, n, floor, Tan, floor, 0.)
        {
            return Some(law);
        }
        if bounded
            && (rows[0].y - bias).abs() > 0.96 * amp
            && let Some(law) = polynomial(rows, n, floor, Cos, amp.copysign(rows[0].y - bias), bias)
        {
            return Some(law);
        }
        if lo * hi > 0. && range > 0.2 * floor {
            let (a, b) = (lo.abs().ln(), hi.abs().ln());
            if let Some(law) = polynomial(rows, n, floor, Exp, 0.5 * (b - a).abs(), 0.5 * (a + b)) {
                return Some(law);
            }
        }
        if n > 24 {
            continue;
        }
        let mut angle = [0.; M];
        if rows[0].y.abs() < 0.1 * floor {
            for (t, r) in angle.iter_mut().zip(rows) {
                *t = r.y;
            }
            if let Some(model) = modulated(rows, n, floor, Chain::new(Id, Id, Id), &angle) {
                return Some(model);
            }
        }
        let near_peak = (rows[0].y - bias).abs() > 0.88 * amp;
        if bounded && !near_peak && (rows[0].y - bias).abs() > 0.15 * amp {
            continue;
        }
        for outer in [Id, Tan] {
            if outer == Tan && !bounded {
                continue;
            }
            let inner = if bounded && near_peak { Cos } else { link };
            let mut law = Chain::new(Id, inner, outer);
            if bounded {
                law.offset = bias != 0.;
                law.p[6] = bias;
                law.p[5] = if inner == Cos { amp.copysign(rows[0].y - bias) } else { amp };
                if outer == Tan {
                    law.p[4] = law.p[5].abs().atan();
                    law.p[5] = law.p[5].signum();
                }
            }
            for (t, r) in angle.iter_mut().zip(rows) {
                let mut z = (r.y - law.p[6]) / law.p[5];
                if outer == Tan {
                    z = z.atan() / law.p[4];
                }
                *t = match inner {
                    Cos => z.clamp(-1., 1.).acos().copysign(r.x),
                    Sin => z.clamp(-1., 1.).asin(),
                    _ => z.atan(),
                };
            }
            if let Some(law) = modulated(rows, n, floor, law, &angle) {
                return Some(law);
            }
            if outer == Id && bounded && rows[0].x != 0. {
                // The envelope can multiply a link rather than its
                // argument. On the first lobe its gain is bounded below
                // by the largest de-enveloped angle.
                for q in [1, 2] {
                    let mut lifted = [0.; M];
                    let mut h = 0_f64;
                    for ((z, t), r) in lifted.iter_mut().zip(&angle).zip(rows) {
                        *z = t / power(r.x, q);
                        h = h.max(z.abs());
                    }
                    if lifted[0].abs() >= 0.99 * h {
                        continue;
                    }
                    for v in &mut lifted[..n] {
                        *v = (*v / h).asin();
                    }
                    let mut nested = law;
                    nested.after = q;
                    nested.outer = inner;
                    nested.inner = Sin;
                    nested.p[4] = h;
                    if let Some(model) = modulated(rows, n, floor, nested, &lifted) {
                        return Some(model);
                    }
                }
            }
        }
    }
    None
}
