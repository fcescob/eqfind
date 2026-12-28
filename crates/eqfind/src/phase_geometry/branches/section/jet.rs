use super::{Link, Mat, Section, dot, norm, solve};

const DEGREE: usize = 18;

fn evaluate(c: &[f64], t: f64) -> [f64; 3] {
    let mut prev = [1., 0., 0.];
    let mut v = [t, 1., 0.];
    let mut sum = [c[0] + c[1] * t, c[1], 0.];
    for &w in &c[2..] {
        let [a, b, d] = v;
        let next = [2. * t * a - prev[0], 2. * (a + t * b) - prev[1], 2. * (2. * b + t * d) - prev[2]];
        for (z, e) in sum.iter_mut().zip(next) {
            *z += w * e;
        }
        prev = v;
        v = next;
    }
    sum
}

pub(super) fn identify(section: &Section<'_>, t: &[f64]) -> Option<Link> {
    let lo = t[section.order[0]];
    let hi = t[*section.order.last()?];
    let radius = 0.5 * (hi - lo);
    let mu = lo + radius;
    let n = t.len().min(128);
    let k = DEGREE + 1;
    let mut a = Mat::zeros(n, k + section.siblings().count());
    let mut rhs = vec![0.; n];
    for (j, b) in rhs.iter_mut().enumerate() {
        let i = section.order[j * (t.len() - 1) / (n - 1)];
        let s = (t[i] - mu) / radius;
        *b = section.y[i];
        let row = a.row_mut(j);
        row[0] = section.w(i);
        row[1] = row[0] * s;
        for p in 2..k {
            row[p] = 2. * s * row[p - 1] - row[p - 2];
        }
        for (v, q) in row[k..].iter_mut().zip(section.siblings()) {
            *v = section.basis(i, q);
        }
    }
    let c = solve(&mut a, &rhs)?;
    if !(norm(&c[k - 3..k]) < 0.003 * norm(&c[1..k])) {
        return None;
    }
    let mut jet = Mat::zeros(24, 3);
    let mut b = [0.; 24];
    let (mut gg, mut gh, mut hh) = (0., 0., 0.);
    for (i, v) in b.iter_mut().enumerate() {
        let s = 1.7 * (i as f64 / 23. - 0.5);
        let [f, g, h] = evaluate(&c[..k], s);
        gg += g * g;
        gh += g * h;
        hh += h * h;
        jet.row_mut(i).copy_from_slice(&[4. * h, -f, 1.]);
        *v = 4. * s * h + 2. * g;
    }
    if gg > 0. && hh > 0. && (gg * hh - gh * gh).abs() < 1e-10 * gg * hh {
        return Some(Link::Exp(gh / (gg * radius)));
    }
    let p = super::lstsq_gelsy(&jet, &b, Some(1e-12)).ok()?;
    let tolerance = 0.01 * norm(&b);
    if p.rank != 3 || !jet.row_iter().zip(b).all(|(r, v)| (dot(r, &p.x) - v).abs() <= tolerance) {
        return None;
    }
    let rate = p.x[1] / radius;
    let offset = -rate * (mu + p.x[0] * radius);
    (rate.is_normal() && offset.is_finite()).then_some(Link::Radical(rate, offset))
}
