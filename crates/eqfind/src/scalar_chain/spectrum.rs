//! A nonlinear periodic link need not show its fundamental. Profile the
//! strongest Fourier line and its subharmonics, with a possible Laurent
//! background removed before computing the periodogram.
use super::*;

const M: usize = 64;

// Absorb an integer quadrant into the carrier to free a frequency
// coordinate for a second line or to remove an unneeded phase shift.
fn align(law: &mut Chain) {
    let quadrant = (law.p[3] / (PI / 2.)).round().rem_euclid(4.) as i32;
    law.carrier = if quadrant % 2 == 0 { Cos } else { Sin };
    if matches!(quadrant, 1 | 2) {
        law.p[if law.inner == Id { 5 } else { 1 }] *= -1.;
    }
    law.drive = Drive::Power(1);
}

// Remove the level, then eliminate inner phase and amplitude using the
// sine and cosine quadratures. The same projection works for any clock.
pub(super) fn project(chart: &[Row], drive: &[f64], mean: f64, mut law: Chain, mut best: f64) -> Option<Chain> {
    let n = chart.len() as f64;
    let mut found = false;
    let mut bank = [(Plane::default(), 0., 0.); 12];
    for (r, &v) in chart.iter().zip(drive) {
        let y = r.y - mean - law.p[7] * law.trend.jet(*r, 0.).0;
        bank[0].0.add(v, 0., y);
        bank[0].1 += v;
        let (sn, cs) = (0.5 * v).sin_cos();
        let (mut a, mut b) = (sn, cs);
        for (reg, s, c) in &mut bank[1..] {
            *s += a;
            *c += b;
            reg.add(a, b, y);
            (a, b) = (a * cs + b * sn, b * cs - a * sn);
        }
    }
    for (i, (mut p, s, c)) in bank.into_iter().enumerate() {
        if i == 0 && law.drive != Drive::Fraction {
            continue;
        }
        p.aa -= s * s / n;
        p.ab -= s * c / n;
        p.bb -= c * c / n;
        let (a, b, e) = p.fit();
        if e < best {
            law.p[6] = mean - (a * s + b * c) / n;
            law.p[5] = a;
            if i != 0 {
                law.inner = Sin;
                law.shift = true;
                law.p[1] = i as f64 * 0.5;
                law.p[4] = b.atan2(a);
                law.p[5] = a.hypot(b);
            }
            best = e;
            found = true;
        }
    }
    found.then_some(law)
}

// A constant step in angular frequency permits complex rotation instead of
// evaluating trigonometric functions for every row and frequency. Fit both
// quadratures: a large phase offset must not bias the frequency estimate.
fn line(rows: &[Row], turns: usize) -> Option<(f64, f64)> {
    let mut basis = [(0., 0., 0., 0.); M];
    let start = rows[0].x;
    let delta = 1.2 / (rows.last()?.x - start);
    let mean = rows.iter().map(|r| r.y).sum::<f64>() / rows.len() as f64;
    for (b, r) in basis.iter_mut().zip(rows) {
        let (s, c) = (delta * (r.x - start)).sin_cos();
        *b = (s, c, s, c);
    }
    let mut score = 0.68;
    let mut best = None;
    for j in 1..=(4 * turns + 8).min(768) {
        let mut reg = Plane::default();
        for (b, r) in basis.iter_mut().zip(rows) {
            let (s, c, u, v) = *b;
            if j >= 4 {
                reg.add(c, s, r.y - mean);
            }
            b.0 = u * c + v * s;
            b.1 = v * c - u * s;
        }
        let (a, b, e) = reg.fit();
        if e < score {
            let k = j as f64 * delta;
            best = Some((k, (-b).atan2(a) - k * start));
            score = e;
        }
    }
    best
}

pub(super) fn recover(rows: &[Row], turns: usize, floor: f64) -> Option<Chain> {
    let n = rows.len();
    let pivot = rows.partition_point(|r| r.x < 0.);
    let mut trend = Term::None;
    let mut d = 0.;
    if pivot != 0 && pivot < n && rows[pivot].x != 0. {
        let l = rows[pivot - 1];
        let r = rows[pivot];
        if l.y * r.y < 0. && l.y.abs().max(r.y.abs()) > 4. * floor {
            trend = Term::Inverse;
            d = (r.y - l.y) / (r.x.recip() - l.x.recip());
        }
    }
    let mut buf = [Row::default(); M];
    let m = M.min(n);
    let sample = &mut buf[..m];
    for (i, r) in sample.iter_mut().enumerate() {
        *r = rows[i * (n - 1) / (m - 1)];
        r.y -= d * trend.jet(*r, 0.).0;
    }
    let (k, phase) = line(sample, turns)?;
    let mean = sample.iter().map(|r| r.y).sum::<f64>() / sample.len() as f64;
    let energy = sample.iter().map(|r| (r.y - mean).powi(2)).sum::<f64>();
    for (i, r) in sample.iter_mut().enumerate() {
        r.y = rows[i * (n - 1) / (m - 1)].y;
    }
    let mut strong = None;
    let mut threshold = 0.61 * energy;
    // Even links fold the frequency twice; when the first folded line
    // cancels, the second is often the observable one. Signs on a line are
    // ambiguous up to pi, hence the distinct roots of the measured phase.
    for order in [1, 2, 4] {
        let w = k / f64::from(order);
        if w * (rows[n - 1].x - rows[0].x) < PI {
            break;
        }
        let near = |x: f64| x - PI * (x / PI).round();
        let base = near(phase);
        for root in 0..order {
            let shift = near((base + PI * f64::from(root)) / f64::from(order));
            let mut u = [0.; M];
            for (v, r) in u.iter_mut().zip(sample.iter()) {
                *v = (w * r.x + shift).cos();
            }
            let links: &[Op] = if order == 1 { &[Id, Exp, Tan, Sin] } else { &[Cos, Sin] };
            for &inner in links {
                let limit = if inner == Id && trend == Term::None { 0.65 } else { 0.21 };
                let mut best = limit;
                let mut law = Chain::new(Cos, inner, Id);
                law.drive = Drive::Polynomial(1, 0);
                law.offset = true;
                law.trend = trend;
                law.p = [w, 1., 0., shift, 1., 1., 0., d];
                if inner == Sin {
                    law.inner = Id;
                    let Some(seed) = project(sample, &u, mean, law, best) else { continue };
                    law = seed;
                } else {
                    let gains: &[f64] = match inner {
                        Id => &[1.],
                        Exp => &[-4., -1., 1., 4.],
                        Cos => &[0.75, 1.5, 2.5, 3.5, 4.5, 5.5],
                        _ => &[0.8, 1.37],
                    };
                    for &g in gains {
                        let mut reg = Plane::default();
                        for (&v, r) in u.iter().zip(sample.iter()) {
                            reg.add(inner.jet(g * v).0, 1., r.y - mean - d * trend.jet(*r, 0.).0);
                        }
                        let (a, b, e) = reg.fit();
                        if e < best {
                            best = e;
                            law.p = [w, g, 0., shift, 1., a, b + mean, d];
                        }
                    }
                    if best == limit {
                        continue;
                    }
                }
                let cost = law.fit(sample, 18);
                if cost < 1e-14 * energy {
                    // Restore an unshifted carrier if the phase is just a
                    // quadrant. This is important on long, off-centre arcs.
                    let mut aligned = law;
                    if law.shift {
                        let q = (law.p[4] / (PI / 2.)).round();
                        if (law.p[4] - q * (PI / 2.)).abs() < 1e-7 {
                            aligned.shift = false;
                            aligned.inner = if q % 2. == 0. { Sin } else { Cos };
                            aligned.p[4] = 1.;
                            if q.rem_euclid(4.) >= 2. {
                                aligned.p[5] *= -1.;
                            }
                        }
                    }
                    if near(2. * law.p[3]).abs() < 2e-7 {
                        align(&mut aligned);
                    }
                    if aligned.drive != law.drive || aligned.shift != law.shift {
                        aligned.fit(sample, 5);
                        if let Some(model) = aligned.transport(rows, n, floor) {
                            return Some(model);
                        }
                    }
                    if let Some(model) = law.transport(rows, n, floor) {
                        return Some(model);
                    }
                }
                if cost < threshold && trend == Term::None && near(2. * law.p[3]).abs() < 0.55 {
                    align(&mut law);
                    let error = law.fit(sample, 6);
                    if error < threshold {
                        threshold = error;
                        strong = Some(law);
                    }
                }
            }
        }
    }
    // Separate a second line in the residual, without a two-dimensional
    // frequency scan.
    let mut law = strong?;
    for r in sample.iter_mut() {
        r.y -= law.jet(*r).0;
    }
    let (w, phase) = line(sample, turns + 24)?;
    let (s, c) = phase.sin_cos();
    let op = if s.abs() > c.abs() { Sin } else { Cos };
    let mut reg = Plane::default();
    for (i, r) in sample.iter_mut().enumerate() {
        reg.add(op.jet(w * r.x).0, 0., r.y);
        r.y = rows[i * (n - 1) / (m - 1)].y;
    }
    law.trend = Term::Harmonic(op, 1);
    law.p[3] = w;
    law.p[7] = reg.fit().0;
    law.fit(sample, 22);
    law.transport(rows, n, floor)
}
