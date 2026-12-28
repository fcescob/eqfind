use super::super::super::{dot, fit, lstsq_gelsy, median, ptp, spectrum};
use super::{Atom, Data, Expr, Feature, Line, Mat, PI, System, max_abs};

fn center(z: &mut [f64]) {
    let mean = z.iter().sum::<f64>() / z.len() as f64;
    for t in z {
        *t -= mean;
    }
}

fn line<const N: usize>(atom: Atom, t: &[f64], z: &[f64]) -> Option<Line> {
    let radius = max_abs(t);
    let energy = dot(z, z);
    if !radius.is_normal() || !energy.is_normal() {
        return None;
    }
    let h = spectrum::strongest_real::<N>(PI / (4. * radius), 2, t.iter().zip(z).map(|(&t, &v)| (t, v)))?;
    let score = 2. * h.strength * h.strength * t.len() as f64 / energy;
    Some(Line { atom, rate: h.rate.abs(), score, radius })
}

fn rank(x: &Mat, z: &[f64]) -> Vec<(usize, Line)> {
    let mut peaks: Vec<_> = (0..x.cols()).filter_map(|j| Some((j, line::<81>(Atom::Axis(j), &x.col(j), z)?))).collect();
    peaks.sort_unstable_by(|a, b| b.1.score.total_cmp(&a.1.score));
    peaks
}

fn envelopes(data: &Data<'_>, signed: &[f64]) -> Option<Expr> {
    let x = data.x;
    let mut z = vec![0.; signed.len()];
    let mut left = Vec::new();
    for j in 0..x.cols() {
        for ((r, v), &p) in z.iter_mut().zip(x.col_iter(j)).zip(signed) {
            *r = v.signum() * p;
        }
        center(&mut z);
        if let Some(l) = line::<81>(Atom::Axis(j), &x.col(j), &z)
            && l.score > 0.055
        {
            left.push((j, l));
        }
    }
    if left.is_empty() {
        return None;
    }
    let mut log: Vec<_> = data.y.iter().map(|t| t.abs().ln()).collect();
    center(&mut log);
    let mut right = Vec::new();
    for w in 0..x.cols() {
        for ((r, v), &p) in z.iter_mut().zip(x.col_iter(w)).zip(&log) {
            *r = v * p;
        }
        center(&mut z);
        for (i, l) in rank(x, &z) {
            if i != w && l.score > 0.04 {
                right.push((i, w, l));
            }
        }
    }
    right.sort_unstable_by(|a, b| b.2.score.total_cmp(&a.2.score));
    left.sort_unstable_by(|a, b| b.1.score.total_cmp(&a.1.score));
    for &(i, w, a) in right.iter().take(2) {
        for &(j, b) in left.iter().filter(|(j, _)| *j != i && *j != w).take(2) {
            let lines = [a, b];
            let mut model = System::new(data, &lines);
            model.weight(1, w);
            model.weight(3, j);
            if let Some(law) = model.locate() {
                return Some(law);
            }
        }
    }
    None
}

fn product(data: &Data<'_>, signed: &[f64], w: usize) -> Option<Expr> {
    let x = data.x;
    let z: Vec<_> = signed.iter().zip(x.col_iter(w)).map(|(r, v)| r * v).collect();
    let n = z.len();
    let mut best = 0.13;
    let mut chosen = None;
    let mut t = vec![0.; n];
    for i in 0..x.cols() {
        for j in i + 1..x.cols() {
            if i == w || j == w {
                continue;
            }
            let atom = Atom::Product(i, j);
            for (p, r) in t.iter_mut().zip(x.row_iter()) {
                *p = atom.value(r);
            }
            if let Some(l) = line::<241>(atom, &t, &z)
                && l.score > best
            {
                best = l.score;
                chosen = Some((l, i, j));
            }
        }
    }
    let (a, i, j) = chosen?;
    let mut h = Mat::zeros(n, 5);
    let mut y = vec![0.; n];
    for (l, r) in x.row_iter().enumerate() {
        let t = a.atom.value(r);
        let (s, c) = (a.rate * t).sin_cos();
        let scale = data.size.hypot(data.y[l]);
        let v = data.y[l] / scale;
        let (s, c) = (s * data.size / scale, c * data.size / scale);
        h.row_mut(l).copy_from_slice(&[v, s, c, t * s, t * c]);
        y[l] = r[w] * v;
    }
    let b = lstsq_gelsy(&h, &y, Some(1e-11)).ok()?.x;
    for (r, ys) in h.row_iter().zip(&mut y) {
        *ys = (*ys - dot(r, &b)) * r[0];
    }
    center(&mut y);
    for u in [i, j] {
        let Some(b) = line::<81>(Atom::Axis(u), &x.col(u), &y) else { continue };
        if b.score < 0.18 {
            continue;
        }
        let lines = [a, b];
        let mut model = System::new(data, &lines);
        model.terms.push(Feature { a: 0, b: 0, weight: Some(w) });
        if let Some(law) = model.locate() {
            return Some(law);
        }
    }
    None
}

fn factors(data: &Data<'_>) -> Option<Expr> {
    let mid = median(data.y);
    let mut z: Vec<_> = data.y.iter().map(|v| (v - mid).abs()).collect();
    let floor = 0.01 * median(&z);
    for p in &mut z {
        *p = p.max(floor).ln();
    }
    center(&mut z);
    let mut peaks = rank(data.x, &z);
    for (_, l) in &mut peaks {
        l.rate *= 0.5;
    }
    let &(_, a) = peaks.first()?;
    if a.score < 0.14 {
        return None;
    }
    for &(j, b) in peaks.iter().skip(1).take(2) {
        if b.score < 0.04 {
            break;
        }
        let lines = [a, b];
        let mut model = System::new(data, &lines);
        if let Some(law) = model.locate() {
            return Some(law);
        }
        if a.score < 0.19 {
            continue;
        }
        if let Some(&(w, _)) = peaks.iter().skip(1).find(|(i, _)| *i != j) {
            model.terms.retain(|f| f.a == 1 || f.a == 2);
            model.weight(1, w);
            model.cross();
            if let Some(law) = model.locate() {
                return Some(law);
            }
        }
    }
    None
}

fn tangent(x: &Mat, y: &[f64], skip: Option<usize>) -> Option<(usize, Line, f64, f64, f64)> {
    let c = median(y);
    let g = median(&y.iter().map(|v| (v - c).abs()).collect::<Vec<_>>());
    if !g.is_normal() {
        return None;
    }
    let phasors: Vec<_> = y
        .iter()
        .map(|v| {
            let z = (v - c) / g;
            let w = 2. / (1. + z * z);
            (w - 1., w * z)
        })
        .collect();
    let mut best = 0.36;
    let mut winner = None;
    for axis in 0..x.cols() {
        if skip == Some(axis) {
            continue;
        }
        let u = x.col(axis);
        let step = PI / ptp(&u);
        let h = spectrum::strongest::<144>(step, 1, u.iter().zip(&phasors).map(|(&t, &(a, b))| (t, a, b)))?;
        if h.strength > best {
            best = h.strength;
            winner = Some((axis, Line { atom: Atom::Axis(axis), rate: h.rate / 2., radius: max_abs(&u), score: best }, h.phase / 2., c, g));
        }
    }
    winner
}

fn double_pole(data: &Data<'_>) -> Option<Expr> {
    let (x, y) = (data.x, data.y);
    let (i, mut a, d, c, g) = tangent(x, y, None)?;
    let [c, g, k, d] = fit(y.len(), 10, [c, g, a.rate, d], |l, [c, g, k, d]| {
        let u = x[(l, i)];
        let (s, t) = (k * u + d).sin_cos();
        let v = y[l] - c;
        let r = v * t - g * s;
        let w = (0.15 * g.hypot(v)).hypot(r).recip();
        let p = w * (v * s + g * t);
        (w * r, [w * t, w * s, p * u, p])
    })?;
    let residual: Vec<_> = x.col_iter(i).zip(y).map(|(u, &v)| v - c - g * (k * u + d).tan()).collect();
    let (_, b, _, _, _) = tangent(x, &residual, Some(i))?;
    a.rate = k;
    let lines = [a, b];
    let mut model = System::new(data, &lines);
    model.terms.clear();
    model.cross();
    model.locate()
}

pub(super) fn recover(data: &Data<'_>) -> Option<Expr> {
    let (x, y) = (data.x, data.y);
    if x.cols() < 2 || y.len() < 128 {
        return None;
    }
    let mut z: Vec<_> = y.iter().map(|v| v / v.hypot(data.size)).collect();
    let mut energy: Vec<_> = z.iter().map(|v| v * v).collect();
    center(&mut z);
    center(&mut energy);
    let e = rank(x, &energy);
    if max_abs(y) < 12. * data.size {
        let mut raw = y.to_vec();
        center(&mut raw);
        let p = rank(x, &raw);
        if p.len() >= 2 && p[0].1.score + p[1].1.score > 0.45 && p[1].1.score > 0.06 {
            if p.len() >= 3
                && p[2].1.score > 0.028
                && let Some(law) = System::new(data, &[p[0].1, p[1].1, p[2].1]).locate()
            {
                return Some(law);
            }
            let lines = [p[0].1, p[1].1];
            let mut model = System::new(data, &lines);
            model.cross();
            if let Some(law) = model.locate() {
                return Some(law);
            }
        }
    }
    if x.cols() >= 3 {
        let l = rank(x, &z);
        if l.len() >= 2 && l[0].1.score > 0.15 && l[1].1.score > 0.035 {
            for &(j, h) in e.iter().filter(|(_, h)| h.score > 0.04) {
                if j == l[0].0 || j == l[1].0 {
                    continue;
                }
                if let Some(law) = System::new(data, &[l[0].1, l[1].1, h]).locate() {
                    return Some(law);
                }
                break;
            }
        }
    }
    if max_abs(y) < 4. * data.size {
        return None;
    }
    if let Some(law) = factors(data) {
        return Some(law);
    }
    if let Some(law) = double_pole(data) {
        return Some(law);
    }
    if x.cols() < 3 || x.cols() > 5 {
        return None;
    }
    for (v, &r) in z.iter_mut().zip(y) {
        let h = r.hypot(data.size);
        *v = 2. * (r / h) * (data.size / h);
    }
    center(&mut z);
    if let Some(&(w, l)) = e.first()
        && l.score > 0.19
        && l.radius * l.rate < 6.
        && let Some(law) = product(data, &z, w)
    {
        return Some(law);
    }
    envelopes(data, &z)
}
