//! At a reflection point of y = F(t(x)), F' and F''' vanish. Thus
//! y'''/y'' = 3 t''/t', independent of the waveform and its amplitude. A
//! fractional clock gives -6/(x-c): two separate turns can identify both
//! the pole c and a half period without counting any intervening windings.
use super::*;

// Newton interpolation on the local stencil. Differentiate by Horner, then
// refine the sampled extremum without leaving its two bracketing points.
pub(super) fn stationary(arc: &[Row]) -> Option<(f64, f64, f64)> {
    if arc.windows(3).enumerate().any(|(i, r)| i != 3 && (r[1].y - r[0].y) * (r[1].y - r[2].y) > 0.) {
        return None;
    }
    let mut a = [0.; 9];
    for (v, r) in a.iter_mut().zip(arc) {
        *v = r.y;
    }
    for d in 1..a.len() {
        for i in (d..a.len()).rev() {
            a[i] = (a[i] - a[i - 1]) / (arc[i].x - arc[i - d].x);
        }
    }
    let mut x = arc[4].x;
    for _ in 0..6 {
        let (mut y, mut dy, mut d2, mut d3) = (a[8], 0., 0., 0.);
        for i in (0..8).rev() {
            let t = x - arc[i].x;
            d3 = d3 * t + d2;
            d2 = d2 * t + dy;
            dy = dy * t + y;
            y = y * t + a[i];
        }
        let next = x - dy / (2. * d2);
        if !(arc[3].x..=arc[5].x).contains(&next) {
            return None;
        }
        let h = arc[5].x - arc[3].x;
        if (next - x).abs() < 1e-7 * h {
            let radius = 2. * d2 / d3;
            return (radius.abs() > 3. * h).then_some((next, y, next + radius));
        }
        x = next;
    }
    None
}

fn fit(rows: &[Row], floor: f64, pole: f64, k: f64, f: f64) -> Option<Chain> {
    let mut chart = [Row::default(); 64];
    let mut drive = [0.; 64];
    let mut n = 0;
    for i in 0..rows.len().min(64) {
        let r = rows[i * rows.len() / rows.len().min(64)];
        let t = k / (r.x - pole);
        if t.abs() < 4. * PI {
            drive[n] = (t + f).cos();
            chart[n] = r;
            n += 1;
        }
    }
    if n < 16 {
        return None;
    }
    let chart = &chart[..n];
    let mean = chart.iter().map(|r| r.y).sum::<f64>() / n as f64;
    let mut law = Chain::new(Cos, Id, Id);
    law.drive = Drive::Fraction;
    law.offset = true;
    law.p = [k, 1., pole, f, 1., 1., 0., 0.];
    let mut law = spectrum::project(chart, &drive, mean, law, 0.025)?;
    law.fit(chart, 25);
    if !law.agrees(chart, 1e-8, floor) {
        return None;
    }
    law.fit(rows, 5);
    law.transport(rows, rows.len(), floor)
}

pub(super) fn recover(rows: &[Row], floor: f64) -> Option<Chain> {
    let mut turns = [(0., 0.); 16];
    let mut n = 0;
    let range = rows[0].x..=rows.last()?.x;
    for arc in rows.windows(9) {
        if (arc[4].y - arc[3].y) * (arc[4].y - arc[5].y) <= 0. {
            continue;
        }
        let Some((x, _, c)) = stationary(arc) else { continue };
        if !range.contains(&c) {
            continue;
        }
        for &(z, d) in &turns[..n] {
            if (c - d).abs() > 0.012 * (x - c).abs().min((z - d).abs()) {
                continue;
            }
            let pole = (c + d) / 2.;
            let k = PI / ((x - pole).recip() - (z - pole).recip());
            for m in [1., 2., 3.] {
                if let Some(model) = fit(rows, floor, pole, m * k, -m * k / (x - pole)) {
                    return Some(model);
                }
            }
        }
        turns[n] = (x, c);
        n += 1;
        if n == turns.len() {
            break;
        }
    }
    None
}
