//! A common factor in a linear numerator disappears from the real-valued
//! model, but folding it into two f64 slopes rounds both. Estimate the two
//! discarded fractions of a unit in the last place from the regular arc.
//! Only slow oscillations determine slopes. Replay the resulting arithmetic
//! on the whole fitting panel before the independent caller-side veto.
use super::*;

fn ulp(x: f64) -> f64 {
    x.abs().next_up() - x.abs()
}

struct Bin {
    u: f64,
    v: f64,
    lo: f64,
    hi: f64,
}

// A logistic rounding error gives an interval likelihood proportional to
// sigmoid(d - lo) * sigmoid(hi - d). Use a damped Newton step for its two
// linear coefficients, limiting curvature loss far outside the interval.
fn fractions(bins: &[Bin]) -> Option<[f64; 2]> {
    let (mut a, mut b) = (0., 0.);
    for _ in 0..24 {
        let (mut aa, mut ab, mut bb, mut at, mut bt) = (0., 0., 0., 0., 0.);
        for &Bin { u, v, lo, hi } in bins {
            let d = a * u + b * v;
            let l = 1. / (1. + (d - lo).exp());
            let r = 1. / (1. + (hi - d).exp());
            let w = (l * (1. - l) + r * (1. - r)).max(0.15);
            aa += w * u * u;
            ab += w * u * v;
            bb += w * v * v;
            at += (l - r) * u;
            bt += (l - r) * v;
        }
        let det = aa * bb - ab * ab;
        if !(det > 1e-12 * aa * bb) {
            return None;
        }
        let da = (at * bb - bt * ab) / det;
        let db = (bt * aa - at * ab) / det;
        a += da;
        b += db;
        if da.abs().max(db.abs()) < 1e-5 {
            break;
        }
    }
    (a.abs().max(b.abs()) < 8.).then_some([a, b])
}

pub(super) fn refine(x: &Mat, y: &[f64], [i, j, k]: [usize; 3], f: Fun, [a, b, g, h]: [f64; 4]) -> Option<Expr> {
    if !a.is_normal() || !b.is_normal() {
        return None;
    }
    let mut regular = Vec::with_capacity(y.len());
    let mut votes = [[0; 5]; 5];
    let (rates, heights) = (nearby(g), nearby(h));
    for (n, row) in x.row_iter().enumerate() {
        let clock = ((a * row[i] + b * row[j]) / row[k]).exp();
        if !(1e-7..=1e4).contains(&(g * clock)) {
            continue;
        }
        regular.push(n);
        for (rate, counts) in rates.iter().zip(&mut votes) {
            let value = f.apply(rate * clock);
            for (height, count) in heights.iter().zip(counts) {
                *count += usize::from(height * value == y[n]);
            }
        }
    }
    let (mut count, mut gain, mut amplitude) = (0, g, h);
    for (rate, counts) in rates.into_iter().zip(votes) {
        for (height, hits) in heights.into_iter().zip(counts) {
            if hits > count {
                (count, gain, amplitude) = (hits, rate, height);
            }
        }
    }
    if count < 24 {
        return None;
    }
    let mut bins = Vec::with_capacity(regular.len());
    for &n in &regular {
        let row = x.row(n);
        let (u, v, z) = (row[i], row[j], row[k]);
        let (p, q) = (a * u, b * v);
        let t = p + q;
        let unit = ulp(t);
        // Invert the quantized forward map, including the final division.
        // A clipped or flat interval supplies no two-sided constraint.
        const BAND: i32 = 16;
        let (mut lo, mut hi) = (BAND, -BAND);
        for step in -BAND..=BAND {
            let clock = ((t + f64::from(step) * unit) / z).exp();
            if amplitude * f.apply(gain * clock) == y[n] {
                lo = lo.min(step);
                hi = hi.max(step);
            }
        }
        if lo > hi || lo == -BAND || hi == BAND {
            continue;
        }
        // FastTwoSum and the product remainders give the displacement of
        // the exact dot product from t. Match logistic variance to three
        // independent uniform roundings of the products and their sum.
        let tail = if p.abs() >= q.abs() { (p - t) + q } else { (q - t) + p };
        let bias = tail + a.mul_add(u, -p) + b.mul_add(v, -q);
        let scale = std::f64::consts::TAU / ulp(p).hypot(ulp(q)).hypot(unit);
        bins.push(Bin {
            u: scale * ulp(a) * u,
            v: scale * ulp(b) * v,
            lo: scale * ((f64::from(lo) - 0.5) * unit - bias),
            hi: scale * ((f64::from(hi) + 0.5) * unit - bias),
        });
    }
    if bins.len() < 24 {
        return None;
    }
    let [da, db] = fractions(&bins)?;
    let (da, db) = (da * ulp(a), db * ulp(b));
    let cols = Columns::new(x);
    let mut best = None;
    let mut bound = f64::INFINITY;
    let quotient = |p| div(p, axis(k));
    let mut offer = |argument| {
        if bound == 0. {
            return;
        }
        let expr = scale(amplitude, function(f, scale(gain, function(Fun::Exp, argument))));
        let pred = cols.eval(&expr);
        if regular.iter().filter(|&&n| pred[n] == y[n]).count() <= regular.len() / 2 {
            return;
        }
        // Independent rounding cells can disagree by several ulps. Use a
        // logarithmic loss to break near ties without letting one rapid
        // oscillation compensate for a bad fit on the regular part.
        let mut cost = 0.;
        for (row, (&v, &t)) in x.row_iter().zip(pred.iter().zip(y)) {
            let delta = (v - t).abs();
            if delta == 0. {
                continue;
            }
            if !delta.is_finite() || (t != 0. && v.signum() != t.signum()) {
                return;
            }
            let (p, q) = (a * row[i], b * row[j]);
            let phase = gain * ((p + q) / row[k]).exp();
            let conditioning = 1. + (p.abs() + q.abs()) / row[k].abs();
            let roundoff = 32. * f64::EPSILON * (t.abs() + amplitude.abs() * phase * conditioning);
            if delta > roundoff.min(1e-7 * (amplitude.abs() + t.abs())) {
                return;
            }
            cost += (delta / ulp(t)).ln_1p();
            if cost >= bound {
                return;
            }
        }
        if fvu(&pred, y).is_some_and(|e| e < 1e-16) {
            bound = cost;
            best = Some(expr);
        }
    };
    // Keep the identifiable orders too: division need not be the last
    // operation even when the real-valued slopes share a denominator.
    let (left, right) = (scale(a + da, axis(i)), scale(b + db, axis(j)));
    offer(quotient(add(left.clone(), right.clone())));
    offer(add(quotient(left), quotient(right)));
    offer(add(scale(a + da, quotient(axis(i))), scale(b + db, quotient(axis(j)))));
    for (i, j, a, b, da, db) in [(i, j, a, b, da, db), (j, i, b, a, db, da)] {
        let r = b / a;
        let ratio = r + ((-r).mul_add(a, b) + db - r * da) / a;
        let inv = a.recip();
        let divisor = inv + ((-inv).mul_add(a, 1.) - inv * da) / a;
        // A ratio of two estimated slopes can straddle a rounding boundary
        // even when both slopes separately round to the correct floats.
        for &s in &nearby(ratio)[..3] {
            if s.is_finite() {
                let top = add(axis(i), scale(s, axis(j)));
                offer(quotient(scale(a + da, top.clone())));
                offer(scale(a + da, quotient(top.clone())));
                if divisor.is_normal() {
                    offer(div(top.clone(), scale(divisor, axis(k))));
                    offer(quotient(div(top, Expr::float(divisor))));
                }
            }
        }
    }
    // Multiplication by the leading power of two is exact. The two
    // remainders then encode sub-ulp slope information without introducing
    // a free normalization. Try summing the corrections together and
    // adding back the leading terms in either order.
    let lead = |s: f64| s.abs().log2().round().exp2().copysign(s);
    let (l, r) = (lead(a), lead(b));
    let correction = add(scale((a - l) + da, axis(i)), scale((b - r) + db, axis(j)));
    let (u, v) = (scale(l, axis(i)), scale(r, axis(j)));
    let head = add(u.clone(), v.clone());
    offer(quotient(add(head.clone(), correction.clone())));
    for (p, q) in [(&u, &v), (&v, &u)] {
        offer(quotient(add(p.clone(), add(q.clone(), correction.clone()))));
        // FastTwoSum recovers the rounding of the leading sum whenever
        // p dominates. Keep one fixed order, not a row-dependent branch.
        let tail = add(add(p.clone(), scale(-1., head.clone())), q.clone());
        offer(quotient(add(head.clone(), add(tail, correction.clone()))));
    }
    for angle in compensate::dot_ratio(axis(i), axis(j), axis(k), [a, da], [b, db]) {
        offer(angle);
    }
    best
}
