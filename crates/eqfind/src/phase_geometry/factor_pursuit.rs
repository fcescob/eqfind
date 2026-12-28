use rustc_hash::FxHashSet;

use super::{Columns, Expr, Mat, axpy, dot, fvu, median, norm, spectrum};

type Term = u64;
type Poly = Vec<(Term, f64)>;

fn axis(j: usize) -> Term {
    1 << (4 * j)
}

fn powers(mut t: Term) -> impl Iterator<Item = (usize, i64)> {
    std::iter::from_fn(move || {
        if t == 0 {
            return None;
        }
        let j = t.trailing_zeros() as usize / 4;
        let p = (t / axis(j)) & 15;
        t -= p * axis(j);
        Some((j, p as i64))
    })
}

fn multiply(dst: &mut [f64], x: &[f64]) {
    for (a, b) in dst.iter_mut().zip(x) {
        *a *= b;
    }
}

struct Data<'a> {
    x: &'a Mat,
    y: &'a [f64],
    scale: Vec<f64>,
    cols: Vec<Vec<f64>>,
    target: Vec<f64>,
    sd: f64,
    typical: f64,
    quadratic: bool,
    folded: Option<usize>,
}

impl<'a> Data<'a> {
    fn new(x: &'a Mat, y: &'a [f64], prediction: bool) -> Option<Self> {
        let n = y.len();
        if !(4..=12).contains(&x.cols()) || !(128..=512).contains(&n) {
            return None;
        }
        let mean = y.iter().sum::<f64>() / n as f64;
        let sd = (dot(y, y) / n as f64 - mean * mean).sqrt();
        if !sd.is_normal() || prediction && mean.abs() > sd {
            return None;
        }
        let typical = median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>());
        if !typical.is_normal() || prediction && typical > 0.85 * sd {
            return None;
        }
        let mut cols = Vec::new();
        let mut scale = Vec::new();
        for j in 0..x.cols() {
            let mut col: Vec<_> = x.col_iter(j).collect();
            let s = norm(&col) / (n as f64).sqrt();
            if !s.is_normal() {
                return None;
            }
            for v in &mut col {
                *v /= s;
            }
            scale.push(s);
            cols.push(col);
        }
        let quadratic = !prediction
            && cols.iter().any(|z| {
                let mut cross = 0.;
                let mut size = 0.;
                let mut linear = 0.;
                let mut sum = 0.;
                for (&u, &v) in z.iter().zip(y) {
                    let a = u * u - 1.;
                    cross += a * (v - mean);
                    linear += u * (v - mean);
                    sum += u;
                    size += a * a;
                }
                let scale = sd * ((n as f64).powi(2) - sum * sum).sqrt();
                cross.abs() > 0.75 * sd * (n as f64 * size).sqrt() || (0.999..0.9999999999).contains(&(linear.abs() / scale))
            });
        if !prediction && !quadratic && typical > 0.48 * sd {
            return None;
        }
        Some(Self { x, y, scale, cols, sd, typical, quadratic, folded: None, target: y.iter().map(|v| v / sd).collect() })
    }

    fn times(&self, mut t: Term, dst: &mut [f64]) {
        while t != 0 {
            let j = t.trailing_zeros() as usize / 4;
            t -= axis(j);
            multiply(dst, &self.cols[j]);
        }
    }

    fn polynomial(&self, p: &Poly, tmp: &mut [f64]) -> Vec<f64> {
        let mut v = vec![0.; tmp.len()];
        for &(t, c) in p {
            tmp.fill(c);
            self.times(t, tmp);
            axpy(1., tmp, &mut v);
        }
        v
    }
}

#[derive(Clone, Copy)]
struct Root {
    j: usize,
    shift: f64,
    power: usize,
    gain: f64,
}

fn roots(data: &Data) -> Option<Vec<Root>> {
    let n = data.y.len().min(192);
    let center = |a: &mut [f64]| {
        let mean = a.iter().sum::<f64>() / n as f64;
        for v in a {
            *v -= mean;
        }
    };
    let mut r: Vec<_> = data.y[..n].iter().map(|t| (t.abs() + 0.01 * data.typical).ln()).collect();
    center(&mut r);
    let total = dot(&r, &r);
    let shifts: Vec<_> = (-14..=14).map(|k| k as f64 / 8.).chain([-2., 2., -3., 3., -4., 4., -8., 8., -20., 20.]).collect();
    let width = shifts.len();
    let mut bank = Vec::with_capacity(data.cols.len() * width * n);
    let mut sizes = Vec::with_capacity(data.cols.len() * width);
    for x in &data.cols {
        for &b in &shifts {
            let start = bank.len();
            bank.extend(x[..n].iter().map(|&a| 0.5 * ((a + b).powi(2) + 0.0009).ln()));
            let v = &mut bank[start..];
            center(v);
            sizes.push(dot(v, v));
        }
    }
    let mut chosen: Vec<Option<(usize, Root)>> = vec![None; data.cols.len()];
    for _ in 0..3 {
        for (j, profiles) in bank.chunks_exact(width * n).enumerate() {
            let profile = |k: usize| &profiles[k * n..(k + 1) * n];
            if let Some((k, Root { power, .. })) = chosen[j] {
                axpy(power as f64, profile(k), &mut r);
            }
            let mut high = 0.;
            chosen[j] = None;
            for (k, &shift) in shifts.iter().enumerate() {
                let size = sizes[j * width + k];
                let a = dot(&r, profile(k));
                let m = (a / size).round().clamp(0., 3.);
                let gain = m * (2. * a - m * size);
                if gain > high {
                    high = gain;
                    chosen[j] = Some((k, Root { j, shift, power: m as usize, gain: gain / total }));
                }
            }
            if let Some((k, root)) = chosen[j] {
                axpy(-(root.power as f64), profile(k), &mut r);
            }
        }
    }
    if dot(&r, &r) > 0.22 * total {
        return None;
    }
    let mut active: Vec<_> = chosen.into_iter().flatten().map(|(_, r)| r).filter(|r| r.gain > 0.035 && r.shift.abs() <= 2.).collect();
    active.sort_unstable_by(|a, b| b.gain.total_cmp(&a.gain));
    let first = *active.first()?;
    let mut votes = [0i32; 2];
    for (i, &v) in data.y.iter().enumerate() {
        let mut s = v.signum() as i32;
        for a in &active {
            if a.power % 2 == 1 && data.cols[a.j][i] + a.shift < 0. {
                s = -s;
            }
        }
        votes[0] += s;
        votes[1] += if data.cols[first.j][i] + first.shift < 0. { -s } else { s };
    }
    if votes[1].abs() > votes[0].abs() {
        active[0].power = if first.power == 2 { 3 } else { 2 };
    }
    (votes[0].abs().max(votes[1].abs()) as f64 > 0.52 * data.y.len() as f64).then_some(active)
}

#[derive(Default)]
struct Frame {
    q: Vec<Vec<f64>>,
    r: Vec<Vec<f64>>,
}

impl Frame {
    fn truncate(&mut self, n: usize) {
        self.q.truncate(n);
        self.r.truncate(n);
    }

    fn push(&mut self, mut v: Vec<f64>) -> Option<()> {
        let mut col = Vec::with_capacity(self.q.len() + 1);
        let size = norm(&v);
        for q in &self.q {
            let a = dot(q, &v);
            col.push(a);
            axpy(-a, q, &mut v);
        }
        let s = norm(&v);
        if !s.is_normal() || s < 1e-8 * size {
            return None;
        }
        for x in &mut v {
            *x /= s;
        }
        col.push(s);
        self.q.push(v);
        self.r.push(col);
        Some(())
    }

    fn step(&self, residual: &mut [f64]) -> Vec<f64> {
        let mut p: Vec<_> = self
            .q
            .iter()
            .map(|q| {
                let a = dot(q, residual);
                axpy(-a, q, residual);
                a
            })
            .collect();
        for j in (0..p.len()).rev() {
            let a = p[j] / self.r[j][j];
            p[j] = a;
            axpy(-a, &self.r[j][..j], &mut p[..j]);
        }
        p
    }
}

struct Tangent {
    frame: Frame,
    values: Vec<Vec<f64>>,
    loads: Vec<Vec<f64>>,
    residual: Vec<f64>,
}

struct Wave {
    j: usize,
    rate: f64,
    slot: usize,
}

struct Bend {
    j: usize,
    slope: f64,
}

struct Model {
    parts: Vec<Poly>,
    wave: Option<Wave>,
    bend: Option<Bend>,
}

impl Model {
    fn seed(data: &Data, roots: &[Root]) -> Option<Self> {
        let mut parts = vec![vec![(0, 0.)]];
        if roots.len() == 1 {
            parts[0].clear();
            parts.push(vec![(0, 1.)]);
        }
        for &Root { j, power, shift, .. } in roots.iter().rev() {
            let a = axis(j);
            let mut p = vec![(a * power as u64, 1.)];
            for k in 1..=power {
                let binomial = if k == power { 1. } else { power as f64 };
                p.push((a * (power - k) as u64, binomial * shift.powi(k as i32)));
            }
            parts.push(p);
        }
        let mut tmp = vec![0.; data.y.len()];
        let mut product = vec![1.; tmp.len()];
        for p in &parts[1..] {
            multiply(&mut product, &data.polynomial(p, &mut tmp));
        }
        let gain = dot(&product, &data.target) / dot(&product, &product);
        if !gain.is_normal() {
            return None;
        }
        for (_, c) in &mut parts[1] {
            *c *= gain;
        }
        Some(Self { parts, wave: None, bend: None })
    }

    fn tangent(&mut self, data: &mut Data, weights: Option<&[f64]>) -> Option<Tangent> {
        let n = data.y.len();
        let d = data.x.cols();
        if let Some(b) = &self.bend {
            for (v, x) in data.cols[b.j].iter_mut().zip(data.x.col_iter(b.j)) {
                let z = x / data.scale[b.j];
                *v = z / (1. + b.slope * z);
            }
        }
        if let Some(w) = &self.wave {
            let (cols, trig) = data.cols.split_at_mut(d);
            for (i, &x) in cols[w.j].iter().enumerate() {
                (trig[0][i], trig[1][i]) = (w.rate * x).sin_cos();
            }
        }
        let mut tmp = vec![0.; n];
        let values: Vec<_> = self.parts.iter().map(|p| data.polynomial(p, &mut tmp)).collect();
        let mut product = vec![1.; n];
        let mut loads = vec![product.clone()];
        for f in &values[1..] {
            loads.push(product.clone());
            multiply(&mut product, f);
        }
        tmp.fill(1.);
        for j in (1..values.len()).rev() {
            multiply(&mut loads[j], &tmp);
            multiply(&mut tmp, &values[j]);
        }
        let mut residual = data.target.clone();
        axpy(-1., &product, &mut residual);
        axpy(-1., &values[0], &mut residual);
        if let Some(w) = weights {
            multiply(&mut residual, w);
            for l in &mut loads {
                multiply(l, w);
            }
        }
        let mut frame = Frame::default();
        for (i, p) in self.parts.iter().enumerate() {
            for &(t, _) in &p[usize::from(i > 1)..] {
                let mut v = loads[i].clone();
                data.times(t, &mut v);
                frame.push(v)?;
            }
        }
        if let Some(b) = &self.bend {
            let a = axis(b.j);
            let mut derivative = vec![0.; n];
            for &(t, c) in &self.parts[1] {
                if t & (15 * a) != 0 {
                    tmp.copy_from_slice(&loads[1]);
                    data.times(t + a, &mut tmp);
                    axpy(-c, &tmp, &mut derivative);
                }
            }
            frame.push(derivative)?;
        }
        let refine_rate = if let Some(w) = &self.wave {
            let mut derivative = vec![0.; n];
            let sin = axis(d);
            let cos = axis(d + 1);
            for &(t, c) in &self.parts[w.slot] {
                if t >= sin && c != 0. {
                    let (u, a) = if t >= cos { (t - cos + sin, -c) } else { (t - sin + cos, c) };
                    tmp.copy_from_slice(&loads[w.slot]);
                    data.times(u + axis(w.j), &mut tmp);
                    axpy(a, &tmp, &mut derivative);
                }
            }
            if norm(&derivative) > 0. {
                frame.push(derivative)?;
                true
            } else {
                false
            }
        } else {
            false
        };
        let mut step = frame.step(&mut residual).into_iter();
        for (i, p) in self.parts.iter_mut().enumerate() {
            for (_, c) in &mut p[usize::from(i > 1)..] {
                *c += step.next()?;
            }
        }
        if let Some(b) = &mut self.bend {
            b.slope += step.next()?;
        }
        if refine_rate && let Some(w) = &mut self.wave {
            w.rate += step.next()?.clamp(-0.5, 0.5);
        }
        Some(Tangent { frame, values, loads, residual })
    }

    fn render(&self, data: &Data) -> Expr {
        let d = data.x.cols();
        let factor = |j| {
            if j < d {
                let z = Expr::sym(j) / Expr::float(data.scale[j]);
                if let Some(b) = &self.bend
                    && b.j == j
                {
                    z.clone() / (Expr::one() + Expr::float(b.slope) * z)
                } else {
                    z
                }
            } else if let Some(axis) = data.folded {
                (Expr::sym(axis) / Expr::float(data.scale[axis])).abs()
            } else {
                let w = self.wave.as_ref().unwrap();
                let t = Expr::float(w.rate / data.scale[w.j]) * Expr::sym(w.j);
                if j == d { t.sin() } else { t.cos() }
            }
        };
        let poly = |p: &Poly| Expr::sum(p.iter().map(|&(t, c)| Expr::float(c) * Expr::product(powers(t).map(|(j, k)| factor(j).powi(k)))));
        Expr::float(data.sd) * (poly(&self.parts[0]) + Expr::product(self.parts[1..].iter().map(poly)))
    }
}

#[derive(Default)]
struct Choice {
    score: f64,
    slot: usize,
    join: Option<usize>,
    term: Term,
}

impl Choice {
    fn consider(&mut self, tan: &Tangent, col: &[f64], slot: usize, join: Option<usize>, term: Term) {
        let size = dot(col, col);
        let a = dot(&tan.residual, col);
        if a * a < 0.004 * self.score * size {
            return;
        }
        let mut rem = size;
        for q in &tan.frame.q {
            rem -= dot(q, col).powi(2);
        }
        let score = a * a / rem;
        if rem > 1e-8 * size && score > self.score {
            *self = Self { score, slot, join, term };
        }
    }
}

impl Model {
    fn demodulate(&mut self, data: &mut Data, tan: &Tangent, err: f64) -> bool {
        let d = data.x.cols();
        let n = data.y.len();
        let m = n.min(160);
        let mut high = 0.27 * norm(&tan.residual[..m]) / (m as f64).sqrt();
        let mut carrier = None;
        let mut r = tan.residual.clone();
        for slot in 0..=2 {
            if slot > 0 {
                let load = if slot == 1 { &tan.loads[1] } else { &tan.values[1] };
                if load[..m].iter().all(|v| v.signum() == load[0].signum()) {
                    continue;
                }
                for (v, a) in r[..m].iter_mut().zip(load) {
                    *v *= a.signum();
                }
            }
            for (j, z) in data.cols.iter().enumerate() {
                if self.parts[2..].iter().any(|p| p[0].0 & (15 * axis(j)) != 0) {
                    continue;
                }
                if let Some(pk) = spectrum::strongest_real::<128>(1., 3, z[..m].iter().zip(&r).map(|(&x, &a)| (x, a)))
                    && pk.strength > high
                {
                    high = pk.strength;
                    carrier = Some((j, pk.rate.abs()));
                }
            }
        }
        let Some((j, rate)) = carrier else { return false };
        let (sin, cos): (Vec<_>, Vec<_>) = data.cols[j].iter().map(|&x| (rate * x).sin_cos()).unzip();
        let mut best = Choice::default();
        let lead = self.parts[1][0].0;
        for &(slot, term) in &[(0, 0), (1, 0), (1, lead)][..if lead == 0 { 2 } else { 3 }] {
            for trig in [&sin, &cos] {
                r.copy_from_slice(trig);
                multiply(&mut r, &tan.loads[slot]);
                data.times(term, &mut r);
                best.consider(tan, &r, slot, None, term);
            }
        }
        if best.score < 0.08 * err * err {
            return false;
        }
        data.cols.extend([sin, cos]);
        self.parts[best.slot].extend([(axis(d), 0.), (axis(d + 1), 0.)]);
        if best.term != 0 {
            self.parts[best.slot].extend([(axis(d) + best.term, 0.), (axis(d + 1) + best.term, 0.)]);
        }
        self.wave = Some(Wave { j, rate, slot: best.slot });
        true
    }

    fn grow(&mut self, data: &mut Data, tan: &Tangent, deep: bool, error: f64, scan: &mut bool) -> Option<()> {
        let d = data.x.cols();
        let mut col = vec![0.; data.y.len()];
        let mut best = Choice::default();
        let mut visited = FxHashSet::default();
        let mut axes = Vec::new();
        for j in 0..d {
            let u = axis(j);
            if deep || self.parts[2..].iter().all(|p| p[0].0 & (15 * u) == 0) {
                axes.push(u);
            }
        }
        for (slot, p) in self.parts.iter().enumerate() {
            if !deep && slot == 0 && self.wave.as_ref().is_some_and(|w| w.slot == 0) {
                for &(t, _) in p {
                    if t >= axis(d) {
                        for j in 0..d {
                            let a = axis(j);
                            if t & (15 * a) == 0 && !p.iter().any(|&(u, _)| u == t + a) {
                                col.copy_from_slice(&tan.loads[slot]);
                                data.times(t + a, &mut col);
                                best.consider(tan, &col, slot, None, t + a);
                            }
                        }
                    }
                }
                continue;
            }
            if !deep && slot != 1 {
                continue;
            }
            visited.clear();
            visited.extend(p.iter().map(|(t, _)| *t));
            let mut try_term = |t| {
                if visited.insert(t) && self.bend.as_ref().is_none_or(|b| (t / axis(b.j)) & 15 <= 1) {
                    col.copy_from_slice(&tan.loads[slot]);
                    data.times(t, &mut col);
                    best.consider(tan, &col, slot, None, t);
                }
            };
            for (i, &a) in axes.iter().enumerate() {
                try_term(a);
                for &b in &axes[..=i] {
                    try_term(a + b);
                }
                for &(t, _) in p {
                    if (t / a) & 15 < 7 {
                        try_term(t + a);
                    }
                }
            }
        }
        if deep && best.score < 0.75 * error * error {
            let mut load = vec![1.; col.len()];
            for i in 1..self.parts.len() {
                for j in i + 1..self.parts.len() {
                    if self.parts[i].len() * self.parts[j].len() > 12 {
                        continue;
                    }
                    load.fill(1.);
                    for (k, p) in tan.values.iter().enumerate().skip(1) {
                        if k != i && k != j {
                            multiply(&mut load, p);
                        }
                    }
                    best.consider(tan, &load, i, Some(j), 0);
                    for &t in &axes {
                        col.copy_from_slice(&load);
                        data.times(t, &mut col);
                        best.consider(tan, &col, i, Some(j), t);
                    }
                }
            }
        }
        if deep && data.folded.is_none() && best.score < 0.95 * error * error {
            let mut folded = None;
            for (j, z) in data.cols.iter().enumerate() {
                for (i, load) in tan.loads.iter().enumerate() {
                    for ((v, a), b) in col.iter_mut().zip(z).zip(load) {
                        *v = a.abs() * b;
                    }
                    let old = best.score;
                    best.consider(tan, &col, i, None, axis(d));
                    if best.score > old {
                        folded = Some(j);
                    }
                }
            }
            if let Some(j) = folded {
                data.folded = Some(j);
                data.cols.push(data.cols[j].iter().map(|v| v.abs()).collect());
            }
        }
        let Choice { score, slot, join, term } = best;
        if *scan && self.parts[1].len() >= 4 && error < 0.005 * (data.y.len() as f64).sqrt() && score < 0.25 * error * error {
            *scan = false;
            if self.demodulate(data, tan, error) {
                return Some(());
            }
        }
        if score < 0.06 * error * error || !score.is_normal() {
            return None;
        }
        if let Some(j) = join {
            let a = self.parts.remove(j);
            let b = &mut self.parts[slot];
            let mut next = Vec::new();
            for &(t, c) in b.iter() {
                for &(u, v) in &a {
                    let m = t + u;
                    if let Some((_, w)) = next.iter_mut().find(|(k, _)| *k == m) {
                        *w += c * v;
                    } else {
                        next.push((m, c * v));
                    }
                }
            }
            *b = next;
        }
        self.parts[slot].push((term, 0.));
        if deep && slot == 0 && error < 1e-8 && powers(term).map(|(_, p)| p).sum::<i64>() <= 3 {
            let mut k = self.parts[0].len() - 1;
            while k < self.parts[0].len() {
                let t = self.parts[0][k].0;
                k += 1;
                for (j, _) in powers(t) {
                    let face = t - axis(j);
                    if !self.parts[0].iter().any(|&(t, _)| t == face) {
                        self.parts[0].push((face, 0.));
                    }
                }
            }
        }
        if self.parts.len() > 2 && self.parts[0].is_empty() && self.parts[1].len() > 2 {
            self.parts[0].push((0, 0.));
        }
        Some(())
    }
}

fn bent_load(data: &mut Data) -> Option<Expr> {
    let d = data.x.cols();
    let unit = (data.y.len() as f64).sqrt();
    let mut load = vec![(0, 0.)];
    load.extend((0..d).map(|j| (axis(j), 0.)));
    let mut model = Model { parts: vec![vec![], load], wave: None, bend: None };
    for k in 0..=18 {
        let tan = model.tangent(data, None)?;
        let err = norm(&tan.residual);
        if (k == 0 && err < 0.2 * unit) || (k == 1 && err > 0.05 * unit) || (k == 10 && model.bend.is_none()) {
            return None;
        }
        let p = &mut model.parts[1];
        let coeff = |t| p.iter().find(|&&(u, _)| u == t).map(|&(_, c)| c);
        if model.bend.is_none() {
            let bend = p.iter().find_map(|&(t, c)| {
                let (j, _) = powers(t).find(|&(_, n)| n == 3)?;
                let x = axis(j);
                let a = coeff(t - 2 * x)?;
                let b = coeff(t - x)?;
                let slope = -b / a;
                ((0.65..1.45).contains(&(a * c / (b * b))) && slope.abs() < 0.25).then_some(Bend { j, slope })
            });
            if let Some(b) = bend {
                p.retain(|&(t, _)| (t / axis(b.j)) & 15 <= 1);
                model.bend = Some(b);
                model.tangent(data, None)?;
                continue;
            }
        } else if err < 1e-7 * unit {
            let wave = (0..d).find_map(|j| {
                let u = axis(j);
                let a = coeff(u)?;
                let b = coeff(2 * u)?;
                let w = (-6. * coeff(3 * u)? / a).sqrt();
                ((1e-3..0.4).contains(&w) && p.iter().all(|&(t, _)| t & (15 * u) == 0 || t % u == 0 && t / u < 16)).then_some((j, w, a / w, -2. * b / (w * w)))
            });
            if let Some((j, rate, a, b)) = wave {
                p.retain(|&(t, _)| t & (15 * axis(j)) == 0);
                p[0].1 -= b;
                p.extend([(axis(d), a), (axis(d + 1), b)]);
                data.cols.extend([vec![0.; data.y.len()], vec![0.; data.y.len()]]);
                model.wave = Some(Wave { j, rate, slot: 1 });
                for _ in 0..5 {
                    model.tangent(data, None)?;
                }
                return replay(data, model.render(data));
            }
        }
        model.grow(data, &tan, false, err, &mut false)?;
    }
    None
}

fn phase_residual(data: &Data) -> Option<Expr> {
    let d = data.x.cols();
    let n = data.y.len();
    let mut terms = vec![0];
    for j in 0..d {
        terms.push(axis(j));
        terms.extend((0..=j).map(|k| axis(j) + axis(k)));
    }
    if terms.len() + 6 > n / 3 {
        return None;
    }
    let span = |terms: &[Term]| {
        let mut frame = Frame::default();
        for &t in terms {
            let mut v = vec![1.; n];
            data.times(t, &mut v);
            frame.push(v)?;
        }
        Some(frame)
    };
    let mut frame = span(&terms)?;
    let mut r = data.target.clone();
    frame.step(&mut r);
    let base = norm(&r);
    if !(1e-8..0.1).contains(&(base / (n as f64).sqrt())) {
        return None;
    }
    let mut best = 0.55 * base;
    let mut jet = None;
    for (j, z) in data.cols.iter().enumerate() {
        frame.truncate(terms.len());
        let mut v = z.clone();
        multiply(&mut v, z);
        for _ in 3..=8 {
            multiply(&mut v, z);
            frame.push(v.clone())?;
        }
        let mut r = data.target.clone();
        let c = frame.step(&mut r);
        let size = norm(&r);
        if size < best {
            best = size;
            jet = Some((j, c, r));
        }
    }
    let Some((slow, c, mut r)) = jet else {
        return affine_envelope(data, &terms, frame, r);
    };
    let z = &data.cols[slow];
    let a = axis(slow);
    let u = c[terms.iter().position(|&t| t == a)?];
    let v = c[terms.iter().position(|&t| t == 2 * a)?];
    let mut w = if v.abs() >= u.abs() { -12. * c[terms.len() + 1] / v } else { -6. * c[terms.len()] / u }.sqrt();
    if !(0.15..3.).contains(&w) {
        return None;
    }
    let (mut cos, mut sin) = (-2. * v / (w * w), u / w);
    for (v, &z) in r.iter_mut().zip(z) {
        let (s, c) = (w * z).sin_cos();
        *v *= (sin * c - cos * s).signum();
    }
    let (fast, peak) = data
        .cols
        .iter()
        .enumerate()
        .filter(|(j, _)| *j != slow)
        .filter_map(|(j, x)| Some((j, spectrum::strongest_real::<256>(0.5, 6, x.iter().zip(&r).map(|(&x, &y)| (x, y)))?)))
        .max_by(|a, b| a.1.strength.total_cmp(&b.1.strength))?;
    if peak.strength < 0.28 * best / (n as f64).sqrt() {
        return None;
    }
    let t = &data.cols[fast];
    let (mut rate, mut p, mut q) = (peak.rate.abs(), 0., 0.);
    terms.retain(|t| t & (15 * a) == 0);
    frame = span(&terms)?;
    let k = terms.len();
    for pass in 0..10 {
        frame.truncate(k);
        let mut columns = vec![vec![0.; n]; if pass == 0 { 5 } else { 6 }];
        for i in 0..n {
            let (s, c) = (rate * t[i]).sin_cos();
            let (h, v) = (w * z[i] + p * c + q * s).sin_cos();
            let g = sin * v - cos * h;
            columns[0][i] = v;
            columns[1][i] = h;
            columns[2][i] = g * z[i];
            columns[3][i] = g * c;
            columns[4][i] = g * s;
            if pass != 0 {
                columns[5][i] = g * t[i] * (q * c - p * s);
            }
        }
        for v in columns {
            frame.push(v)?;
        }
        r.copy_from_slice(&data.target);
        let beta = frame.step(&mut r);
        cos = beta[k];
        sin = beta[k + 1];
        w += beta[k + 2];
        p += beta[k + 3];
        q += beta[k + 4];
        if pass != 0 {
            rate += beta[k + 5];
        }
        if pass > 1 && norm(&beta[k + 2..]) < 1e-11 {
            let x = |j| Expr::sym(j) / Expr::float(data.scale[j]);
            let carrier = Expr::float(rate) * x(fast);
            let phase = Expr::float(w) * x(slow) + Expr::float(p) * carrier.cos() + Expr::float(q) * carrier.sin();
            let trend = background(data, &terms, &beta);
            return replay(data, Expr::float(data.sd) * (trend + Expr::float(cos) * phase.cos() + Expr::float(sin) * phase.sin()));
        }
    }
    None
}

fn background(data: &Data, terms: &[Term], beta: &[f64]) -> Expr {
    let x = |j| Expr::sym(j) / Expr::float(data.scale[j]);
    Expr::sum(terms.iter().zip(beta).filter(|(_, b)| b.abs() > 1e-14).map(|(&t, &b)| Expr::float(b) * Expr::product(powers(t).map(|(j, k)| x(j).powi(k)))))
}

fn affine_envelope(data: &Data, terms: &[Term], mut frame: Frame, mut r: Vec<f64>) -> Option<Expr> {
    let n = r.len();
    let energy: Vec<_> = r.iter().map(|v| v * v).collect();
    let mean = dot(&r, &r) / n as f64;
    let total = dot(&energy, &energy);
    if total > 6. * mean * mean * n as f64 {
        return None;
    }
    let mut best = 0.86 * (total - mean * mean * n as f64);
    let mut axis_shift = None;
    for (j, z) in data.cols.iter().enumerate() {
        let mut moments = Frame::default();
        moments.push(vec![1.; n])?;
        moments.push(z.clone())?;
        moments.push(z.iter().map(|v| v * v).collect())?;
        let mut err = energy.clone();
        let b = moments.step(&mut err);
        let loss = dot(&err, &err);
        if b[2] > 0. && loss < best {
            best = loss;
            axis_shift = Some((j, b[1] / (2. * b[2])));
        }
    }
    let (j, shift) = axis_shift?;
    let z = &data.cols[j];
    let m = n.min(128);
    for (v, &a) in r[..m].iter_mut().zip(z) {
        *v *= (a + shift).signum();
    }
    let (fast, peak) = data
        .cols
        .iter()
        .enumerate()
        .filter_map(|(j, x)| Some((j, spectrum::strongest_real::<1024>(1., 4, x.iter().zip(&r[..m]).map(|(&x, &y)| (x, y)))?)))
        .max_by(|a, b| a.1.strength.total_cmp(&b.1.strength))?;
    if peak.strength < 0.34 * norm(&r[..m]) / (m as f64).sqrt() {
        return None;
    }
    let mut rate = vec![0.; data.x.cols()];
    rate[fast] = peak.rate.abs();
    let k = terms.len();
    for _ in 0..9 {
        frame.truncate(k);
        let mut phase = vec![0.; n];
        for (&a, col) in rate.iter().zip(&data.cols) {
            axpy(a, col, &mut phase);
        }
        let (sin, cos): (Vec<_>, Vec<_>) = phase.iter().map(|t| t.sin_cos()).unzip();
        for col in [&cos, &sin] {
            frame.push(col.clone())?;
            frame.push(col.iter().zip(z).map(|(v, a)| v * a).collect())?;
        }
        r.copy_from_slice(&data.target);
        let b = frame.step(&mut r);
        if norm(&r) < 1e-13 * (n as f64).sqrt() {
            let x = |j| Expr::sym(j) / Expr::float(data.scale[j]);
            let angle = Expr::sum(rate.iter().enumerate().filter(|(_, a)| a.abs() > 1e-12).map(|(i, &a)| Expr::float(a) * x(i)));
            let amplitude = |i: usize| Expr::float(b[i]) + Expr::float(b[i + 1]) * x(j);
            let law = background(data, terms, &b) + amplitude(k) * angle.cos() + amplitude(k + 2) * angle.sin();
            return replay(data, Expr::float(data.sd) * law);
        }
        for i in 0..n {
            phase[i] = (b[k + 2] + b[k + 3] * z[i]) * cos[i] - (b[k] + b[k + 1] * z[i]) * sin[i];
        }
        for x in &data.cols {
            frame.push(phase.iter().zip(x).map(|(a, x)| a * x).collect())?;
        }
        let step = frame.step(&mut r);
        axpy(1., &step[k + 4..], &mut rate);
    }
    None
}

fn replay(data: &Data, law: Expr) -> Option<Expr> {
    let pred = Columns::new(data.x).eval(&law);
    let floor = data.typical.min(1.);
    (fvu(&pred, data.y)? <= 1e-22 && pred.iter().zip(data.y).all(|(p, t)| (p - t).abs() <= 1e-10 * t.abs() + 1e-12 * floor)).then_some(law)
}

fn search(x: &Mat, y: &[f64], prediction: bool) -> Option<Expr> {
    let mut data = Data::new(x, y, prediction)?;
    if data.quadratic {
        if let Some(law) = phase_residual(&data) {
            return Some(law);
        }
        if data.typical > 0.48 * data.sd {
            return None;
        }
    }
    let Some(mut active) = roots(&data) else {
        return if prediction { None } else { bent_load(&mut data) };
    };
    let deep = active.len() >= 4;
    if prediction == deep {
        return None;
    }
    let mut scan = prediction;
    if !deep && active.len() == 3 {
        active.swap(1, 2);
    }
    let mut model = Model::seed(&data, &active)?;
    let mut progress = f64::INFINITY;
    let unit = (y.len() as f64).sqrt();
    for k in 0..=32 {
        let mut tan = model.tangent(&mut data, None)?;
        for _ in 1..if k == 0 {
            6
        } else if deep {
            3
        } else {
            1
        } {
            tan = model.tangent(&mut data, None)?;
        }
        let err = norm(&tan.residual);
        let ratio = err / unit;
        if ratio > 0.42 || (k >= 6 && ratio > 0.09) || (k >= 14 && ratio > 0.01) {
            return None;
        }
        if prediction && ratio < 4e-5 {
            model.tangent(&mut data, None)?;
            return Some(model.render(&data));
        }
        if !prediction && ratio < 3e-15 {
            let weights: Vec<_> = data.target.iter().map(|t| 1. / (t.abs() + 1e-9).sqrt()).collect();
            for _ in 0..2 {
                model.tangent(&mut data, Some(&weights))?;
            }
            return replay(&data, model.render(&data));
        }
        if k % 5 == 0 {
            if err > 0.72 * progress {
                return None;
            }
            progress = err;
        }
        if k == 32 {
            return (prediction && ratio < 1.1e-4).then(|| model.render(&data));
        }
        model.grow(&mut data, &tan, deep, err, &mut scan)?;
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    search(x, y, false)
}

pub(super) fn predict(x: &Mat, y: &[f64]) -> Option<Expr> {
    search(x, y, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn draw(d: usize, seed: u64, radius: f64) -> Mat {
        let n = 371;
        let mut rng = Generator::new(seed);
        let mut v = rng.uniform_vec(-radius, radius, n * d);
        for (u, a) in v.iter_mut().zip(rng.uniform_vec(-radius, radius, n * d)) {
            *u += a;
        }
        Mat::from_vec(n, d, v)
    }

    fn transfer(d: usize, formula: &str, prediction: bool) {
        let truth = parse(formula).unwrap();
        let x = draw(d, 782, 1.2);
        let mut y = Columns::new(&x).eval(&truth);
        let found = search(&x, &y, prediction).unwrap_or_else(|| panic!("lost {truth}"));
        let independent = Columns::new(&draw(d, 915, 1.56));
        let loss = fvu(&independent.eval(&found), &independent.eval(&truth)).unwrap();
        assert!(loss < if prediction { 5e-8 } else { 1e-22 }, "{found}: {loss}");
        if !prediction {
            y[92] += norm(&y) * 0.0001;
            assert!(propose(&x, &y).is_none());
        }
    }

    #[test]
    fn contracted_pair_and_folded_loading() {
        transfer(9, "(x8-0.7)*(x4+0.12)*(x7-0.17)*(x5+0.2)*(x2+0.15+0.025*Abs(x3))*(x6*x1+0.001*x0)-0.00000004*x7", false);
    }

    #[test]
    fn slow_harmonic_and_shared_bend() {
        transfer(8, "(x1-0.19)*(64*x5+0.84*x6/(1-0.13*x6))+9*x3-1.6*x4-0.18*x0*x0+0.006*cos(0.092*x7+1.3)", false);
    }

    #[test]
    fn phase_drift_under_independent_quadratic() {
        transfer(6, "12*(x4+0.25)**2+2*x0*x1-1.3*x3+0.54*cos(1.48*x2-0.35+0.24*sin(49.36*x5-0.7))", false);
    }

    #[test]
    fn oblique_carrier_with_a_sign_reversing_envelope() {
        transfer(6, "430*x2-0.8*x3*x4+1.6*x0+(x5-0.14)*cos(281.6*x3+0.32*x4-0.41)", false);
    }

    #[test]
    fn signed_wave_on_a_product() {
        transfer(7, "(x1+0.05)*(7-0.87*x6+0.14*x3*x4-0.05*x2+0.016*sin(67.2*x0-1.2))", true);
        transfer(6, "(x4-0.18)*(x1+0.9)*(1+0.27*x3+0.027*x2*x5-0.031*x2*x2)", true);
    }
}
