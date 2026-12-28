use super::{Columns, Expr, Mat, axpy, dot, fvu, norm, solve, spectrum};

#[derive(Clone, Copy)]
struct Zero {
    j: usize,
    at: f64,
    score: f64,
}

struct Data<'a> {
    x: &'a Mat,
    y: Vec<f64>,
    scale: f64,
    zero: Zero,
}

fn locate(x: &Mat, log: &[f64], j: usize) -> Zero {
    let mut col: Vec<_> = x.col_iter(j).collect();
    col.sort_unstable_by(f64::total_cmp);
    let width = col[col.len() - 1] - col[0];
    let mut best = Zero { j, at: 0., score: 0. };
    let mut center = 0usize;
    let step = (col.len() / 32).max(1);
    for coarse in [true, false] {
        let (lo, hi, stride) = if coarse { (0, col.len() - 1, step) } else { (center.saturating_sub(step), (center + step + 1).min(col.len() - 1), 1) };
        for k in (lo..hi).step_by(stride) {
            if col[k] == col[k + 1] {
                continue;
            }
            let at = (col[k] + col[k + 1]) * 0.5;
            let (mut a, mut b, mut c) = (0., 0., 0.);
            for (u, &v) in x.col_iter(j).zip(log) {
                let t = (u - at).abs().max(1e-6 * width).ln();
                a += t;
                b += t * t;
                c += t * v;
            }
            let score = c / (b - a * a / log.len() as f64).sqrt();
            if score > best.score {
                best = Zero { j, at, score };
                center = k;
            }
        }
    }
    best
}

fn data<'a>(x: &'a Mat, y: &[f64]) -> Option<(Data<'a>, Zero)> {
    if !(4..=10).contains(&x.cols()) || y.len() < 160 || y.len() != x.rows() {
        return None;
    }
    let n = y.len() as f64;
    let scale = norm(y) / n.sqrt();
    if !scale.is_normal() {
        return None;
    }
    let y: Vec<_> = y.iter().map(|a| a / scale).collect();
    let mut log: Vec<_> = y.iter().map(|a| a.abs().max(1e-8).ln()).collect();
    let avg = log.iter().sum::<f64>() / n;
    for a in &mut log {
        *a -= avg
    }
    let size = norm(&log);
    if size < 0.25 * n.sqrt() {
        return None;
    }
    for a in &mut log {
        *a /= size
    }
    let mut roots: Vec<_> = (0..x.cols()).map(|j| locate(x, &log, j)).collect();
    roots.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
    (roots[0].score > 0.58).then(|| (Data { x, y, scale, zero: roots[0] }, roots[1]))
}

fn refine(data: &Data, p: &mut [f64], steps: usize, eval: impl Fn(&[f64], &[f64], &mut [f64]) -> f64) -> Option<(Vec<f64>, Mat)> {
    let mut jac = Mat::zeros(data.y.len(), p.len());
    let mut r = vec![0.; data.y.len()];
    let mut done = false;
    for k in 0..=steps {
        for (i, t) in r.iter_mut().enumerate() {
            *t = data.y[i] - eval(data.x.row(i), p, jac.row_mut(i));
        }
        if done || k == steps {
            break;
        }
        let h = solve(&mut jac, &r)?;
        done = norm(&h) < 1e-15;
        for (a, b) in p.iter_mut().zip(h) {
            *a += b
        }
    }
    Some((r, jac))
}

fn bits(mut mask: usize) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let j = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        Some(j)
    })
}

struct Crease {
    axis: usize,
    i: usize,
    j: usize,
    groups: Vec<usize>,
    extras: Vec<(usize, usize)>,
}

fn tangent(jac: &Mat) -> Option<Vec<Vec<f64>>> {
    let mut q: Vec<Vec<f64>> = Vec::with_capacity(jac.cols());
    for j in 0..jac.cols() {
        let mut u: Vec<_> = jac.col_iter(j).collect();
        for b in &q {
            axpy(-dot(b, &u), b, &mut u)
        }
        let s = norm(&u);
        if !s.is_normal() {
            return None;
        }
        for a in &mut u {
            *a /= s
        }
        q.push(u);
    }
    Some(q)
}

impl Crease {
    fn blocks(&self, x: &[f64], p: &[f64]) -> [f64; 12] {
        let mut f = [1.; 12];
        f[0] = x[self.axis] + p[0];
        f[1] = (x[self.i] + p[1] * x[self.j] + p[2]).abs();
        for (k, &m) in self.groups.iter().enumerate() {
            for j in bits(m) {
                f[k + 2] += x[j] * p[4 + j]
            }
        }
        f
    }

    fn eval(&self, x: &[f64], p: &[f64], jac: &mut [f64]) -> f64 {
        let f = self.blocks(x, p);
        let mut grad = [0.; 12];
        let mut y = 0.;
        let full = (1 << (self.groups.len() + 2)) - 1;
        let terms = std::iter::once((full, x.len())).chain(self.extras.iter().copied());
        for (t, (mask, j)) in terms.enumerate() {
            let k = if t == 0 { 3 } else { x.len() + 3 + t };
            let mut v = x.get(j).copied().unwrap_or(1.);
            for h in bits(mask) {
                v *= f[h]
            }
            jac[k] = v;
            let a = p[k] * v;
            y += a;
            for h in bits(mask) {
                grad[h] += if f[h] != 0. { a / f[h] } else { bits(mask ^ (1 << h)).fold(p[k] * x.get(j).copied().unwrap_or(1.), |b, i| b * f[i]) };
            }
        }
        jac[0] = grad[0];
        jac[2] = grad[1] * (x[self.i] + p[1] * x[self.j] + p[2]).signum();
        jac[1] = jac[2] * x[self.j];
        for (k, &m) in self.groups.iter().enumerate() {
            for j in bits(m) {
                jac[4 + j] = grad[k + 2] * x[j]
            }
        }
        y
    }

    fn merge(&mut self, data: &Data, p: &[f64], r: &[f64]) -> bool {
        let mut best = 0.8 * dot(r, r);
        let mut pair = None;
        let blocks: Vec<_> = data.x.row_iter().map(|x| self.blocks(x, p)).collect();
        for i in 0..self.groups.len() {
            for j in 0..i {
                let mut loss = 0.;
                for ((f, &y), &e) in blocks.iter().zip(&data.y).zip(r) {
                    let (u, v) = (f[i + 2], f[j + 2]);
                    loss += (e + (y - e) * (u - 1.) * (v - 1.) / (u * v)).powi(2);
                    if loss >= best {
                        break;
                    }
                }
                if loss < best {
                    best = loss;
                    pair = Some((i, j))
                }
            }
        }
        if let Some((i, j)) = pair {
            let m = self.groups.remove(i);
            self.groups[j] |= m;
            return true;
        }
        false
    }

    fn extend(&mut self, data: &Data, p: &[f64], r: &[f64], jac: &Mat) -> Option<()> {
        let q = tangent(jac)?;
        let mut active = 3usize;
        for (k, &m) in self.groups.iter().enumerate() {
            if bits(m).any(|j| p[4 + j].abs() > 1e-4) {
                active |= 1 << (k + 2)
            }
        }
        if active.count_ones() > 7 {
            return None;
        }
        let blocks: Vec<_> = data.x.row_iter().map(|x| self.blocks(x, p)).collect();
        let mut v = vec![0.; r.len()];
        let mut best = 0.2 * norm(r);
        let mut choice = None;
        let mut m = active;
        let mut base = vec![0.; r.len()];
        loop {
            m = m.wrapping_sub(1) & active;
            for (a, f) in base.iter_mut().zip(&blocks) {
                *a = bits(m).fold(1., |v, i| v * f[i])
            }
            for j in 0..=data.x.cols() {
                if j == data.x.cols() {
                    std::mem::swap(&mut v, &mut base)
                } else {
                    for (i, t) in v.iter_mut().enumerate() {
                        *t = base[i] * data.x[(i, j)]
                    }
                }
                let energy = dot(&v, &v);
                let outside = energy - q.iter().map(|b| dot(b, &v).powi(2)).sum::<f64>();
                if outside < 1e-7 * energy {
                    continue;
                }
                let gain = dot(r, &v).abs() / outside.sqrt();
                if gain > best {
                    best = gain;
                    choice = Some((m, j))
                }
            }
            if m == 0 {
                break;
            }
        }
        self.extras.push(choice?);
        Some(())
    }

    fn low_faces(&self, x: &Mat, y: &[f64], p: &[f64], law: &Expr, v: &[f64]) -> Option<Expr> {
        let d = x.cols();
        let residual: Vec<_> = y.iter().zip(v).map(|(a, b)| a - b).collect();
        let size = norm(&residual);
        if size < 6. * f64::EPSILON * norm(y) {
            return None;
        }
        let mut a = Mat::zeros(y.len(), 3 * d + 2);
        for (i, row) in x.row_iter().enumerate() {
            let u = row[self.axis] + p[0];
            let h = (row[self.i] + p[1] * row[self.j] + p[2]).abs();
            let out = a.row_mut(i);
            out[0] = 1.;
            out[1] = h;
            for (j, &z) in row.iter().enumerate() {
                out[j + 2] = z;
                out[j + d + 2] = z * u;
                out[j + 2 * d + 2] = z * h;
            }
        }
        let b = solve(&mut a, &residual)?;
        let sym = Expr::sym;
        let c = Expr::float;
        let linear = |i: usize| Expr::sum((0..d).map(|j| c(b[2 + i * d + j]) * sym(j)));
        let u = sym(self.axis) + c(p[0]);
        let h = (sym(self.i) + c(p[1]) * sym(self.j) + c(p[2])).abs();
        let corrected = law + c(b[0]) + linear(0) + u * linear(1) + h * (c(b[1]) + linear(2));
        let pred = super::predict(&corrected, &Columns::new(x))?;
        let error = pred.iter().zip(y).map(|(v, t)| (v - t).powi(2)).sum::<f64>();
        (error <= 0.125 * size * size && pred.iter().zip(y).all(|(v, t)| (v - t).abs() <= 1e-10 * t.abs() + 1e-12)).then_some(corrected)
    }

    fn emit(&self, data: &Data, p: &[f64]) -> Expr {
        let x = Expr::sym;
        let n = Expr::float;
        let mut f = vec![x(self.axis) + n(p[0]), (x(self.i) + n(p[1]) * x(self.j) + n(p[2])).abs()];
        for &m in &self.groups {
            f.push(bits(m).filter(|&j| p[4 + j].abs() > 1e-14).fold(Expr::one(), |s, j| s + n(p[4 + j]) * x(j)))
        }
        let mut y = f.iter().fold(n(p[3]), |a, b| a * b);
        for (&(m, j), &a) in self.extras.iter().zip(&p[data.x.cols() + 4..]) {
            let term = if j < data.x.cols() { n(a) * x(j) } else { n(a) };
            y = y + bits(m).fold(term, |s, k| s * &f[k]);
        }
        n(data.scale) * y
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (data, _) = data(x, y)?;
    let root = data.zero;
    let mut seed = None;
    let mut best = 0.88 * dot(&data.y, &data.y);
    for i in 0..x.cols() {
        for j in i + 1..x.cols() {
            for s in [-1., 1.] {
                let (mut c, mut h) = (0., 0.);
                for (row, &v) in x.row_iter().zip(&data.y) {
                    let a = (row[root.j] - root.at) * (row[i] + s * row[j]).abs();
                    c += a * v;
                    h += a * a;
                }
                if c * c / h > best {
                    best = c * c / h;
                    seed = Some((i, j, s, c / h))
                }
            }
        }
    }
    let (i, j, s, a) = seed?;
    let mut model = Crease { axis: root.j, i, j, groups: (0..x.cols()).map(|j| 1 << j).collect(), extras: Vec::new() };
    let mut p = vec![-root.at, s, 0., a];
    p.resize(4 + x.cols(), 0.);
    let scale = norm(&data.y);
    for _ in 0..16 {
        let (r, jac) = refine(&data, &mut p, if model.extras.is_empty() { 8 } else { 4 }, |x, p, j| model.eval(x, p, j))?;
        let err = norm(&r) / scale;
        if err < 2e-12 {
            let e = model.emit(&data, &p);
            let v = super::predict(&e, &Columns::new(x))?;
            if fvu(&v, y)? <= 1e-22 && v.iter().zip(y).all(|(a, b)| (a - b).abs() <= 1e-10 * b.abs() + 1e-12 * data.scale.min(1.)) {
                return Some(model.low_faces(x, y, &p, &e, &v).unwrap_or(e));
            }
        }
        if model.extras.is_empty() && model.merge(&data, &p, &r) {
            continue;
        }
        if err > 1e-3 || model.extend(&data, &p, &r, &jac).is_none() {
            break;
        }
        p.push(0.);
    }
    None
}

struct Wave {
    roots: Vec<usize>,
    axis: usize,
    rank_one: bool,
    terms: Vec<(usize, usize)>,
    pole: Option<usize>,
}

fn feature(x: &[f64], (a, b): (usize, usize)) -> f64 {
    x[a] * x.get(b).copied().unwrap_or(1.)
}

impl Wave {
    fn sheet(&self, x: &[f64], p: &[f64]) -> f64 {
        self.roots.iter().zip(p).map(|(&j, &c)| x[j] + c).product()
    }

    fn eval(&self, x: &[f64], p: &[f64], jac: &mut [f64]) -> f64 {
        let m = self.roots.len();
        let g = self.sheet(x, p);
        let (s, c) = (x[self.axis] * p[m]).sin_cos();
        let w = p[m + 1] + p[m + 2] * s + p[m + 3] * c;
        let mut a = if self.rank_one { 1. } else { 0. };
        let gain = if self.rank_one { w } else { 1. };
        for (k, &term) in self.terms.iter().enumerate() {
            let f = feature(x, term);
            jac[m + 4 + k] = g * f * gain;
            a += p[m + 4 + k] * f;
        }
        if let Some(j) = self.pole {
            let k = p.len() - 2;
            let d = 1. / (x[j] - p[k]);
            jac[k] = g * gain * p[k + 1] * d * d;
            jac[k + 1] = g * gain * d;
            a += p[k + 1] * d;
        }
        let load = if self.rank_one { w * a } else { w + a };
        for k in 0..m {
            jac[k] = if m == 1 { load } else { load * (x[self.roots[1 - k]] + p[1 - k]) };
        }
        let t = if self.rank_one { g * a } else { g };
        jac[m] = t * x[self.axis] * (p[m + 2] * c - p[m + 3] * s);
        jac[m + 1] = t;
        jac[m + 2] = t * s;
        jac[m + 3] = t * c;
        load * g
    }

    fn render(&self, data: &Data, p: &[f64]) -> Expr {
        let m = self.roots.len();
        let n = Expr::float;
        let x = Expr::sym;
        let g = self.roots.iter().zip(p).fold(n(data.scale), |v, (&j, &c)| v * (x(j) + n(c)));
        let t = n(p[m]) * x(self.axis);
        let w = n(p[m + 1]) + n(p[m + 2]) * t.sin() + n(p[m + 3]) * t.cos();
        let mut a = if self.rank_one { Expr::one() } else { Expr::zero() };
        for (k, &(i, j)) in self.terms.iter().enumerate() {
            let v = n(p[m + 4 + k]) * x(i);
            a = a + if j == data.x.cols() { v } else { v * x(j) };
        }
        if let Some(j) = self.pole {
            let k = p.len() - 2;
            a = a + n(p[k + 1]) / (x(j) - n(p[k]));
        }
        g * if self.rank_one { w * a } else { w + a }
    }
}

fn residue(data: &Data, g: &[f64], r: &[f64], jac: &Mat) -> Option<(usize, f64, f64)> {
    let q = tangent(jac)?;
    let mut col = vec![0.; r.len()];
    let mut order: Vec<_> = (0..r.len()).collect();
    order.select_nth_unstable_by(10, |&a, &b| r[b].abs().total_cmp(&r[a].abs()));
    let mut score = 0.8 * norm(r);
    let mut pick = None;
    for j in 0..data.x.cols() {
        for (i, &a) in order[..10].iter().enumerate() {
            for &b in &order[..i] {
                let (u, v) = (g[b] * r[a], g[a] * r[b]);
                let c = (u * data.x[(a, j)] - v * data.x[(b, j)]) / (u - v);
                let (mut h, mut s, mut largest) = (0., 0., 0f64);
                for (k, x) in data.x.col_iter(j).enumerate() {
                    let f = g[k] / (x - c);
                    col[k] = f;
                    h += f * f;
                    s += f * r[k];
                    largest = largest.max(f.abs());
                }
                if largest * largest >= 0.98 * h {
                    continue;
                }
                h -= q.iter().map(|u| dot(u, &col).powi(2)).sum::<f64>();
                let merit = s.abs() / h.sqrt();
                if merit > score {
                    score = merit;
                    pick = Some((j, c, s / h));
                }
            }
        }
    }
    pick
}

fn clock(data: &Data, wave: &Wave, p: &[f64]) -> Option<(usize, f64)> {
    let g: Vec<_> = data.x.row_iter().map(|x| wave.sheet(x, p)).collect();
    let floor = 0.15 * g.iter().map(|x| x.abs()).sum::<f64>() / g.len() as f64;
    let mut ids: Vec<_> = (0..g.len()).filter(|&i| g[i].abs() > floor).collect();
    if ids.len() < 96.max(2 * wave.terms.len()) {
        return None;
    }
    ids.sort_unstable_by(|&a, &b| g[a].abs().total_cmp(&g[b].abs()));
    let mut r: Vec<_> = ids.iter().map(|&i| data.y[i] / g[i]).collect();
    let mut a = Mat::from_fn(ids.len(), wave.terms.len() + 1, |i, j| if j == 0 { 1. } else { feature(data.x.row(ids[i]), wave.terms[j - 1]) });
    let coef = solve(&mut a, &r)?;
    for (v, &i) in r.iter_mut().zip(&ids) {
        *v -= coef[0] + wave.terms.iter().zip(&coef[1..]).map(|(&t, &c)| c * feature(data.x.row(i), t)).sum::<f64>();
    }
    let rows: [usize; 96] = std::array::from_fn(|i| i * ids.len() / 96);
    let mut best = 0.4 * (rows.iter().map(|&i| r[i] * r[i]).sum::<f64>() / 96.).sqrt();
    let mut winner = None;
    for (j, h) in data.x.col_norms().into_iter().enumerate() {
        let step = (data.y.len() as f64).sqrt() / h;
        let Some(peak) = spectrum::strongest_real::<1024>(step, 5, rows.iter().map(|&i| (data.x[(ids[i], j)], r[i]))) else { continue };
        if peak.strength > best {
            best = peak.strength;
            winner = Some((j, peak.rate.abs()))
        }
    }
    winner
}

struct Rectangle {
    root: usize,
    terms: Vec<Vec<usize>>,
    pole: Option<usize>,
    modulator: Option<usize>,
}

fn monomial(row: &[f64], t: &[usize]) -> f64 {
    t.iter().map(|&j| row[j]).product()
}

impl Rectangle {
    fn eval(&self, x: &[f64], p: &[f64], jac: &mut [f64]) -> f64 {
        let g = x[self.root] + p[0];
        let mut v = 0.;
        let mut tail = 0.;
        let center = self.terms.len() + 1;
        let multiplier = self.modulator.map_or(1., |j| 1. + x[j] * p[center + 1]);
        for (k, t) in self.terms.iter().enumerate() {
            let mut u = monomial(x, t);
            if let Some(j) = self.pole
                && k + 4 >= self.terms.len()
            {
                u /= x[j] - p[center];
                tail += u * p[k + 1];
                u *= multiplier;
            }
            v += u * p[k + 1];
            jac[k + 1] = g * u;
        }
        jac[0] = v;
        if let Some(j) = self.pole {
            jac[center] = g * tail * multiplier / (x[j] - p[center]);
            if let Some(t) = self.modulator {
                jac[center + 1] = g * tail * x[t];
            }
        }
        g * v
    }

    fn render(&self, data: &Data, p: &[f64]) -> Expr {
        let n = Expr::float;
        let x = Expr::sym;
        let mut head = Expr::zero();
        let mut tail = Expr::zero();
        for (k, t) in self.terms.iter().enumerate() {
            let e = t.iter().fold(n(p[k + 1]), |s, &j| s * x(j));
            if self.pole.is_some() && k + 4 >= self.terms.len() { tail = tail + e } else { head = head + e }
        }
        if let Some(j) = self.pole {
            let center = self.terms.len() + 1;
            if let Some(t) = self.modulator {
                tail = tail * (Expr::one() + n(p[center + 1]) * x(t));
            }
            head = head + tail / (x(j) - n(p[center]));
        }
        n(data.scale) * (x(self.root) + n(p[0])) * head
    }

    fn modulation(&self, x: &Mat, p: &[f64], jac: &Mat, residual: &[f64]) -> Option<usize> {
        let j = self.pole?;
        let center = self.terms.len() + 1;
        let q = tangent(jac)?;
        let mut best = 0.5 * norm(residual);
        let mut winner = None;
        let mut dir = vec![0.; x.rows()];
        for k in 0..x.cols() {
            if k == j || k == self.root {
                continue;
            }
            for (i, z) in dir.iter_mut().enumerate() {
                *z = jac[(i, center)] * (x[(i, j)] - p[center]) * x[(i, k)];
            }
            let size = norm(&dir);
            for b in &q {
                axpy(-dot(b, &dir), b, &mut dir);
            }
            let remaining = norm(&dir);
            if remaining <= 1e-7 * size {
                continue;
            }
            let gain = dot(&dir, residual).abs() / remaining;
            if gain > best {
                best = gain;
                winner = Some(k);
            }
        }
        winner
    }
}

fn rectangle(data: &Data, (root, at): (usize, f64), (z, inner): (usize, f64)) -> Option<Expr> {
    let x = data.x;
    let g: Vec<_> = x.row_iter().map(|r| (r[root] - at) * (r[z] - inner)).collect();
    let mut m = Mat::from_fn(x.rows(), x.cols() + 1, |i, j| g[i] * x.row(i).get(j).copied().unwrap_or(1.));
    let c = solve(&mut m, &data.y)?;
    let h = (0..x.cols()).filter(|&j| j != z && j != root).max_by(|&i, &j| c[i].abs().total_cmp(&c[j].abs()))?;
    let mut terms = vec![vec![z, z]];
    let face = [vec![], vec![h], vec![z], vec![z, h]];
    for mut t in face.iter().cloned().chain([vec![h, h], vec![z, h, h]]) {
        terms.push(t.clone());
        for j in 0..x.cols() {
            if [z, h, root].contains(&j) {
                continue;
            }
            t.push(j);
            terms.push(t.clone());
            t.pop();
        }
    }
    let mut model = Rectangle { root, terms, pole: None, modulator: None };
    let mut m = Mat::from_fn(x.rows(), model.terms.len(), |i, j| (x[(i, root)] - at) * monomial(x.row(i), &model.terms[j]));
    let mut p = vec![-at];
    p.extend(solve(&mut m, &data.y)?);
    for step in 0..4 {
        let (r, jac) = refine(data, &mut p, if model.pole.is_some() { 7 } else { 3 }, |x, p, j| model.eval(x, p, j))?;
        let energy = norm(&r);
        let err = energy / norm(&data.y);
        if err > 0.15 {
            return None;
        }
        if err > 1e-8
            && model.modulator.is_none()
            && let Some(j) = model.modulation(x, &p, &jac, &r)
        {
            model.modulator = Some(j);
            p.push(0.);
            continue;
        }
        if err < 2e-4 {
            return Some(model.render(data, &p));
        }
        if step == 0 {
            let q = tangent(&jac)?;
            let mut best = 0.4 * energy;
            let mut jet = None;
            for j in 0..x.cols() {
                if [root, h, z].contains(&j) {
                    continue;
                }
                for t in &face {
                    let a: Vec<_> = x.row_iter().map(|v| (v[root] + p[0]) * monomial(v, t) * v[j] * v[j]).collect();
                    let outside = dot(&a, &a) - q.iter().map(|b| dot(&a, b).powi(2)).sum::<f64>();
                    let gain = dot(&a, &r).abs() / outside.sqrt();
                    if gain > best {
                        best = gain;
                        jet = Some(j)
                    }
                }
            }
            if let Some(j) = jet {
                for t in &face {
                    for degree in 2..=4 {
                        let mut a = vec![j; degree];
                        a.extend(t);
                        model.terms.push(a);
                        p.push(0.);
                    }
                }
                continue;
            }
        }
        if model.pole.is_some() {
            return None;
        }
        let (j, c, gain) = residue(data, &g, &r, &jac)?;
        model.pole = Some(j);
        model.terms.extend_from_slice(&face);
        p.extend([-inner * gain, 0., gain, 0., c]);
    }
    None
}

pub(super) fn predict(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (data, second) = data(x, y)?;
    let mut p = vec![-data.zero.at];
    let mut roots = vec![data.zero.j];
    if second.score > 0.3 {
        let mut log: Vec<_> = x.col_iter(data.zero.j).zip(&data.y).map(|(z, t)| (t / (z - data.zero.at)).abs().max(1e-8).ln()).collect();
        let mean = log.iter().sum::<f64>() / log.len() as f64;
        for v in &mut log {
            *v -= mean
        }
        let size = norm(&log);
        for v in &mut log {
            *v /= size
        }
        let u = locate(x, &log, second.j);
        if u.score > 0.55 {
            roots.push(u.j);
            p.push(-u.at)
        }
    }
    let terms: Vec<_> = (0..x.cols()).flat_map(|i| (i..=x.cols()).map(move |j| (i, j))).collect();
    let mut wave = Wave { roots, axis: 0, rank_one: false, terms, pole: None };
    let m = p.len();
    let Some((j, w)) = clock(&data, &wave, &p) else {
        if m != 2 {
            return None;
        }
        let a = (wave.roots[0], -p[0]);
        let b = (wave.roots[1], -p[1]);
        return rectangle(&data, b, a).or_else(|| rectangle(&data, a, b));
    };
    wave.axis = j;
    let mut a = Mat::from_fn(y.len(), 3, |i, k| {
        let t = w * x[(i, j)];
        wave.sheet(x.row(i), &p)
            * match k {
                0 => 1.,
                1 => t.sin(),
                _ => t.cos(),
            }
    });
    p.push(w);
    p.extend(solve(&mut a, &data.y)?);
    let size = norm(&data.y);
    let terms = std::mem::take(&mut wave.terms);
    let mut probe = p.clone();
    let (r, _) = refine(&data, &mut probe, 4, |x, p, j| wave.eval(x, p, j))?;
    if norm(&r) < 0.15 * size {
        p = probe;
        wave.rank_one = true
    }
    wave.terms = terms;
    p.resize(m + 4 + wave.terms.len(), 0.);
    for pass in 0..3 {
        let (r, jac) = refine(&data, &mut p, 6, |x, p, j| wave.eval(x, p, j))?;
        let err = norm(&r) / size;
        if err > 0.02 {
            return None;
        }
        if pass == 0 {
            let norms = jac.col_norms();
            let floor = norm(&r) * 1.5;
            let mut k = m + 4;
            let mut keep = m + 4;
            wave.terms.retain(|_| {
                let good = p[k].abs() * norms[k] > floor;
                if good {
                    p[keep] = p[k];
                    keep += 1
                }
                k += 1;
                good
            });
            p.truncate(keep);
            continue;
        }
        if err < 2e-4 {
            return Some(wave.render(&data, &p));
        }
        if wave.pole.is_some() || wave.rank_one {
            return None;
        }
        let g: Vec<_> = x.row_iter().map(|row| wave.sheet(row, &p)).collect();
        let (j, c, gain) = residue(&data, &g, &r, &jac)?;
        wave.pole = Some(j);
        p.extend([c, gain]);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    fn transfer(f: impl Fn(&[f64]) -> f64, fit: fn(&Mat, &[f64]) -> Option<Expr>, bound: f64) {
        let mut rng = Generator::new(28311);
        let mut draw = |n, r: f64| {
            let x = Mat::from_vec(n, 6, rng.uniform_vec(-r, r, 6 * n));
            let y = x.row_iter().map(&f).collect::<Vec<_>>();
            (x, y)
        };
        let (x, mut y) = draw(326, 1.5);
        let e = fit(&x, &y).expect("missing product");
        let (out, truth) = draw(207, 2.1);
        let p = Columns::new(&out).eval(&e);
        assert!(fvu(&p, &truth).unwrap() < bound, "{e}");
        y[7] += 2.;
        assert!(fit(&x, &y).is_none());
    }

    #[test]
    fn signed_loads_are_visible_even_at_a_zero_of_the_sheet() {
        let x = Mat::from_vec(387, 6, Generator::new(207).uniform_vec(-1.6, 1.6, 6 * 387));
        let law = |r: &[f64]| {
            let h = (r[3] - 0.92 * r[2] + 0.07).abs();
            1.2e14 * (r[0] + 0.15) * (1. + 0.08 * r[1]) * h + 8. * r[5] - 6. * r[4] + 3. * h
        };
        let y: Vec<_> = x.row_iter().map(law).collect();
        let fit = propose(&x, &y).expect("hidden low faces");
        for t in [-1.4, 1.5] {
            let v = [-0.15, 0.2, 0.4, 0.71, -0.6, t];
            assert!((fit.eval_at(&v) - law(&v)).abs() < 1., "{fit}");
        }
    }

    #[test]
    fn pole_strength_moves_with_a_transverse_coordinate() {
        let f = |r: &[f64]| {
            let a = r[1] + 0.42;
            (r[5] - 0.11) * (a * (1. + 0.29 * r[3]) + 0.003 * r[1] * r[1] + 3e-5 * a * (1. + 0.22 * r[4]) / (r[2] - 0.16))
        };
        let train = Mat::from_vec(360, 6, Generator::new(54).uniform_vec(-1.5, 1.5, 6 * 360));
        let y: Vec<_> = train.row_iter().map(f).collect();
        let (panel, _) = data(&train, &y).unwrap();
        let law = rectangle(&panel, (5, 0.11), (1, -0.42)).expect("shared pole");
        let test = Mat::from_vec(150, 6, Generator::new(17).uniform_vec(-2., 2., 6 * 150));
        let target: Vec<_> = test.row_iter().map(f).collect();
        assert!(fvu(&Columns::new(&test).eval(&law), &target).unwrap() < 1e-15, "{law}");
    }

    #[test]
    fn shared_affine_blocks_and_oblique_crease() {
        transfer(
            |x| {
                let u = x[4] + 0.12;
                let v = 1. + 0.08 * x[1] - 0.055 * x[5];
                u * v * ((1. - 0.064 * x[2]) * (x[3] - 0.8 * x[0] + 0.08).abs() + 1.7e-5 * x[2]) + 3e-8 * v
            },
            propose,
            1e-22,
        );
    }

    #[test]
    fn high_rate_multiplicative_load() {
        transfer(|x| (x[2] - 0.19) * (1. + 0.054 * x[3] + 0.01 * x[4] * x[5]) * ((339.71 * x[0] + 0.72).sin() + 0.13), predict, 1e-12);
    }

    #[test]
    fn one_zero_is_not_a_factor() {
        transfer(
            |x| {
                let a = x[2] + 0.3;
                (x[5] - 0.2) * (a * (1. + 0.24 * x[1] + 0.06 * x[3].powi(2)) + 0.02 * x[2].powi(2))
            },
            predict,
            1e-12,
        );
    }

    #[test]
    fn additive_wave_under_two_factors() {
        transfer(|x| (x[0] + 0.35) * (x[2] - 0.21) * (0.4 + x[3] * x[4] + (91.21 * x[5] - 1.2).cos()), predict, 1e-12);
    }
}
