use super::{Columns, Expr, Mat, dot, fvu, lstsq_gelsy, max_abs, median, norm, predict, solve};

struct Data<'a> {
    x: &'a Mat,
    y: &'a [f64],
    spread: f64,
}

impl Data<'_> {
    fn checked(&self, law: Expr) -> Option<Expr> {
        let p = predict(&law, &Columns::new(self.x))?;
        let floor = median(&self.y.iter().map(|t| t.abs()).collect::<Vec<_>>()).min(1.);
        (fvu(&p, self.y)? <= 1e-22 && p.iter().zip(self.y).all(|(p, t)| (p - t).abs() <= 1e-10 * t.abs() + 1e-12 * floor)).then_some(law)
    }

    fn thin(&self, r: &[f64], skip: &[usize], max_width: f64) -> Option<usize> {
        let mut best = max_width * max_width;
        let mut axis = None;
        let energy = dot(r, r);
        for j in 0..self.x.cols() {
            if skip.contains(&j) {
                continue;
            }
            let (mut a, mut b, mut size) = (0., 0., 0.);
            for (z, &v) in self.x.col_iter(j).zip(r) {
                let m = v * v * z;
                a += m;
                b += m * z;
                size += z * z;
            }
            let center = a / energy;
            let width = (b / energy - center * center) / (size / r.len() as f64 + center * center);
            if width < best {
                best = width;
                axis = Some(j);
            }
        }
        axis
    }

    fn initial(&self) -> Option<(usize, usize, Mat, Vec<f64>)> {
        let d = self.x.cols();
        let mut affine = Mat::zeros(self.y.len(), d + 1);
        for (row, a) in self.x.row_iter().zip(affine.as_mut_slice().chunks_exact_mut(d + 1)) {
            a[0] = 1.;
            a[1..].copy_from_slice(row);
        }
        let p = lstsq_gelsy(&affine, self.y, Some(1e-11)).ok()?;
        if p.rank != d + 1 {
            return None;
        }
        let r: Vec<_> = affine.row_iter().zip(self.y).map(|(row, t)| t - dot(row, &p.x)).collect();
        let size = norm(&r);
        if size < 1e-11 * self.spread {
            return None;
        }
        let i = self.thin(&r, &[], 0.28)?;
        let width = 2 * d + 2;
        let mut a = Mat::zeros(r.len(), width);
        let mut rhs = Vec::with_capacity(r.len());
        for (k, (&t, row)) in r.iter().zip(affine.row_iter()).enumerate() {
            let v = a.row_mut(k);
            v[..=d].copy_from_slice(row);
            let u = row[i + 1];
            for (c, x) in v[d + 1..].iter_mut().zip(&row[1..]) {
                *c = x * u;
            }
            v[width - 1] = -t;
            rhs.push(u * t);
        }
        let fit = lstsq_gelsy(&a, &rhs, Some(1e-11)).ok()?;
        if fit.rank != width {
            return None;
        }
        for (t, row) in rhs.iter_mut().zip(a.row_iter()) {
            *t -= dot(row, &fit.x);
        }
        let err = norm(&rhs);
        let scale = self.x.col_iter(i).map(|v| v * v).sum::<f64>() / r.len() as f64;
        if err > 0.24 * size * (scale + fit.x[width - 1].powi(2)).sqrt() {
            return None;
        }
        let j = self.thin(&rhs, &[i], 0.55)?;
        Some((i, j, affine, r))
    }

    fn pencil(&self, s: &Mat, r: &[f64], i: usize, j: usize) -> Option<[f64; 3]> {
        let m = 4 * s.cols();
        if (m + 3) * 2 > r.len() {
            return None;
        }
        let mut a = Mat::zeros(r.len(), m + 3);
        let mut rhs = Vec::with_capacity(r.len());
        for (k, (row, &t)) in s.row_iter().zip(r).enumerate() {
            let (u, v) = (self.x[(k, i)], self.x[(k, j)]);
            let dest = a.row_mut(k);
            for (chunk, factor) in dest[..m].chunks_exact_mut(s.cols()).zip([1., u, v, u * v]) {
                for (p, x) in chunk.iter_mut().zip(row) {
                    *p = factor * x;
                }
            }
            dest[m..].copy_from_slice(&[-v * t, -u * t, -t]);
            rhs.push(u * v * t);
        }
        let scales = a.col_norms();
        if scales.iter().any(|s| !s.is_normal()) {
            return None;
        }
        for row in a.as_mut_slice().chunks_exact_mut(m + 3) {
            for (x, s) in row.iter_mut().zip(&scales) {
                *x /= s;
            }
        }
        let p = lstsq_gelsy(&a, &rhs, Some(1e-11)).ok()?.x;
        let error = a.row_iter().zip(&rhs).map(|(row, t)| (t - dot(row, &p)).powi(2)).sum::<f64>();
        if error > 1e-4 * dot(&rhs, &rhs) {
            return None;
        }
        let (a, b) = (p[m] / scales[m], p[m + 1] / scales[m + 1]);
        Some([a, b, p[m + 2] / scales[m + 2] - a * b])
    }
}

#[derive(Clone, Copy)]
enum Divisor {
    Plane,
    Axis(usize),
    Conic(usize, usize),
}

struct Block {
    divisor: Divisor,
    terms: Vec<(usize, usize)>,
}

impl Block {
    fn new(divisor: Divisor, d: usize) -> Self {
        let mut terms = Vec::new();
        for k in 0..=d {
            match divisor {
                Divisor::Plane => terms.push((k, d)),
                Divisor::Axis(i) if k != i => terms.push((k, d)),
                Divisor::Conic(i, j) if k != i && k != j => terms.extend([(k, d), (k, i), (k, j)]),
                _ => {}
            }
        }
        Self { divisor, terms }
    }
}

struct Model {
    blocks: Vec<Block>,
    shifts: Vec<f64>,
    root: Option<usize>,
}

struct Fit {
    beta: Vec<f64>,
    residual: Vec<f64>,
    tangent: Mat,
}

impl Model {
    fn fit(&mut self, data: &Data<'_>) -> Option<Fit> {
        let n = data.y.len();
        let m: usize = self.blocks.iter().map(|b| b.terms.len()).sum();
        let width = m + self.shifts.len();
        if width * 2 > n {
            return None;
        }
        let mut jac = Mat::zeros(n, width);
        let mut e = vec![0.; n];
        let mut beta = vec![0.; m];
        let mut coords = vec![1.; data.x.cols() + 1];
        let mut last = f64::INFINITY;
        for iter in 0..12 {
            for (k, (row, &target)) in data.x.row_iter().zip(data.y).enumerate() {
                coords[..row.len()].copy_from_slice(row);
                if let Some(j) = self.root {
                    coords[j] = (1. + self.shifts[self.shifts.len() - 1] * row[j]).sqrt();
                }
                let a = jac.row_mut(k);
                let (mut start, mut shift, mut root_grad) = (0, 0, 0.);
                let mut pred = 0.;
                for block in &self.blocks {
                    let q = &self.shifts[shift..];
                    let (u, v, den) = match block.divisor {
                        Divisor::Plane => (0., 0., 1.),
                        Divisor::Axis(i) => (0., 0., row[i] + q[0]),
                        Divisor::Conic(i, j) => {
                            let (u, v) = (row[i] + q[0], row[j] + q[1]);
                            (u, v, u * v + q[2])
                        }
                    };
                    let inv = 1. / den;
                    let mut value = 0.;
                    for &(i, j) in &block.terms {
                        a[start] = coords[i] * coords[j] * inv;
                        let term = beta[start] * a[start];
                        value += term;
                        if self.root == Some(i) {
                            root_grad += term;
                        }
                        start += 1;
                    }
                    pred += value;
                    let dv = -value * inv;
                    match block.divisor {
                        Divisor::Plane => {}
                        Divisor::Axis(_) => {
                            a[m + shift] = dv;
                            shift += 1;
                        }
                        Divisor::Conic(..) => {
                            a[m + shift..m + shift + 3].copy_from_slice(&[dv * v, dv * u, dv]);
                            shift += 3;
                        }
                    }
                }
                if let Some(j) = self.root {
                    a[width - 1] = root_grad * 0.5 * row[j] / coords[j].powi(2);
                }
                e[k] = target - pred;
            }
            let loss = norm(&e);
            if !loss.is_finite() {
                return None;
            }
            if iter > 1 && (loss >= last * (1. - 1e-10) || loss < 2e-15 * data.spread || iter == 11) {
                return Some(Fit { beta, residual: e, tangent: jac });
            }
            last = loss;
            if iter == 0 {
                let mut a = Mat::zeros(n, m);
                for (dest, row) in a.as_mut_slice().chunks_exact_mut(m).zip(jac.row_iter()) {
                    dest.copy_from_slice(&row[..m]);
                }
                beta = solve(&mut a, &e)?;
            } else {
                let delta = solve(&mut jac, &e)?;
                for (v, step) in beta.iter_mut().chain(&mut self.shifts).zip(delta) {
                    *v += step;
                }
            }
        }
        None
    }

    fn finish(&mut self, data: &Data<'_>, fit: Fit) -> Option<Expr> {
        if norm(&fit.residual) > 2e-11 * data.spread {
            return None;
        }
        let mut index = 0;
        let scales = fit.tangent.col_norms();
        for block in &mut self.blocks {
            block.terms.retain(|_| {
                let keep = fit.beta[index].abs() * scales[index] > 1e-11 * data.spread;
                index += 1;
                keep
            });
        }
        let fit = if self.blocks.iter().map(|b| b.terms.len()).sum::<usize>() == index { fit } else { self.fit(data)? };
        let d = data.x.cols();
        let coord = |i| {
            if i == d {
                Expr::one()
            } else if self.root == Some(i) {
                (Expr::one() + Expr::float(self.shifts[self.shifts.len() - 1]) * Expr::sym(i)).sqrt()
            } else {
                Expr::sym(i)
            }
        };
        let mut beta = fit.beta.into_iter();
        let mut shift = self.shifts.iter().copied().map(Expr::float);
        let law = Expr::sum(self.blocks.iter().map(|b| {
            let num = Expr::sum(b.terms.iter().map(|&(i, j)| Expr::float(beta.next().unwrap()) * coord(i) * coord(j)));
            match b.divisor {
                Divisor::Plane => num,
                Divisor::Axis(i) => num / (coord(i) + shift.next().unwrap()),
                Divisor::Conic(i, j) => num / ((coord(i) + shift.next().unwrap()) * (coord(j) + shift.next().unwrap()) + shift.next().unwrap()),
            }
        }));
        data.checked(law)
    }
}

fn hidden(data: &Data<'_>, mut model: Model, fit: Fit, poles: &[usize]) -> Option<Expr> {
    let x = data.x;
    let d = x.cols();
    let e = &fit.residual;
    let size = norm(e);
    if size < 2e-11 * data.spread {
        return model.finish(data, fit);
    }
    if size > 1e-3 * data.spread {
        return None;
    }
    let mut best = 0.25 * size;
    let mut pair = None;
    for i in 0..d {
        if poles.contains(&i) {
            continue;
        }
        for j in 0..=i {
            if poles.contains(&j) {
                continue;
            }
            let (mut a, mut b) = (0., 0.);
            for (row, t) in x.row_iter().zip(e) {
                let v = row[i] * row[j];
                a += v * t;
                b += v * v;
            }
            let score = a.abs() / b.sqrt();
            if score > best {
                best = score;
                pair = Some((i, j));
            }
        }
    }
    let (i, j) = pair?;
    let m = fit.tangent.cols();
    let mut a = Mat::zeros(e.len(), m + 1);
    for (k, row) in fit.tangent.row_iter().enumerate() {
        a.row_mut(k)[..m].copy_from_slice(row);
        a[(k, m)] = x[(k, i)] * x[(k, j)];
    }
    let p = lstsq_gelsy(&a, e, Some(1e-12)).ok()?.x;
    let r: Vec<_> = a.row_iter().zip(e).map(|(row, t)| t - dot(row, &p)).collect();
    if norm(&r) > 0.6 * size {
        return None;
    }
    if i == j {
        let b = -4. * p[m] / fit.beta[i];
        if x.col_iter(i).any(|z| b * z <= -1.) {
            return None;
        }
        model.root = Some(i);
        model.shifts.push(b);
        let fit = model.fit(data)?;
        return model.finish(data, fit);
    }
    let z = data.thin(&r, poles, 0.65)?;
    for u in [j, i] {
        if u == z {
            continue;
        }
        if let Some(q) = data.pencil(&fit.tangent, e, z, u) {
            model.blocks.push(Block::new(Divisor::Conic(z, u), d));
            model.shifts.extend(q);
            let fit = model.fit(data)?;
            return model.finish(data, fit);
        }
    }
    None
}

fn residues(data: &Data<'_>) -> Option<Expr> {
    let (i, j, affine, e) = data.initial()?;
    let q = data.pencil(&affine, &e, i, j)?;
    let d = data.x.cols();
    let mut model = Model { blocks: vec![Block::new(Divisor::Plane, d)], shifts: Vec::new(), root: None };
    let scale = |k| data.x.col_iter(k).map(|v| v * v).sum::<f64>().sqrt();
    if q[2].abs() * e.len() as f64 > 1e-4 * scale(i) * scale(j) {
        model.blocks.push(Block::new(Divisor::Conic(i, j), d));
        model.shifts.extend(q);
    } else {
        model.blocks.extend([Block::new(Divisor::Axis(i), d), Block::new(Divisor::Axis(j), d)]);
        model.shifts.extend_from_slice(&q[..2]);
    }
    let fit = model.fit(data)?;
    hidden(data, model, fit, &[i, j])
}

fn repeated_axes(data: &Data<'_>) -> Option<(usize, usize)> {
    let n = data.y.len() as f64;
    let mean = data.y.iter().sum::<f64>() / n;
    let peak = data.y.iter().map(|t| (t - mean).abs()).fold(0., f64::max);
    if peak * n.sqrt() < 6. * data.spread {
        return None;
    }
    let mut log = data.y.to_vec();
    log.sort_unstable_by(f64::total_cmp);
    let span = log.len() / 6;
    let window = log.windows(span + 1).min_by(|a, b| (a[span] - a[0]).total_cmp(&(b[span] - b[0])))?;
    let offset = 0.5 * (window[span] + window[0]);
    for (v, t) in log.iter_mut().zip(data.y) {
        *v = ((t - offset).abs() + 1e-15 * data.spread).ln();
    }
    let center = log.iter().sum::<f64>() / n;
    for v in &mut log {
        *v -= center;
    }
    let size = norm(&log);
    let mut top = [(0., 0); 2];
    for i in 0..data.x.cols() {
        let (mut a, mut b, mut c) = (0., 0., 0.);
        for (u, t) in data.x.col_iter(i).zip(&log) {
            let z = u.abs().max(f64::MIN_POSITIVE).ln();
            a += z;
            b += z * z;
            c += z * t;
        }
        let score = c / (size * (b - a * a / n).sqrt());
        if score > top[1].0 {
            top[1] = (score, i);
            if score > top[0].0 {
                top.swap(0, 1);
            }
        }
    }
    (top[0].0 > 0.25 && top[1].0 > 0.15).then_some((top[0].1, top[1].1))
}

fn oblique(data: &Data<'_>) -> Option<Expr> {
    let x = data.x;
    let n = data.y.len();
    let d = x.cols();
    let width = 15 * (d - 1) + 2;
    if width * 3 > n || width > 96 {
        return None;
    }
    let (i, j) = repeated_axes(data)?;
    let axes: Vec<_> = (0..=d).filter(|&k| k != i && k != j).collect();
    let scale = median(&data.y.iter().map(|v| v.abs()).collect::<Vec<_>>());
    if !scale.is_normal() {
        return None;
    }
    let coord = |row: &[f64], k: usize| if k == d { 1. } else { row[k] };
    let mut design = Mat::zeros(n, width);
    let mut rhs = Vec::with_capacity(n);
    for (k, (row, t)) in x.row_iter().zip(data.y).enumerate() {
        let (u, v) = (row[i], row[j]);
        let w = 1. / (scale + t.abs());
        let a = design.row_mut(k);
        for (block, &axis) in a.as_chunks_mut::<15>().0.iter_mut().zip(&axes) {
            let z = w * scale * coord(row, axis);
            for (p, powers) in block.chunks_mut(4).enumerate() {
                let mut value = z * u.powi(p as i32);
                for c in powers {
                    *c = value;
                    value *= v;
                }
            }
        }
        a[width - 2] = -t * w;
        a[width - 1] = -t * w * v;
        rhs.push(t * w * u);
    }
    let p = lstsq_gelsy(&design, &rhs, Some(1e-11)).ok()?;
    if p.rank != width || design.row_iter().zip(&rhs).any(|(row, t)| (dot(row, &p.x) - t).abs() > 1e-8 * (1. + t.abs())) {
        return None;
    }
    let peak = (0..width - 2).filter(|k| !matches!(k % 15, 0 | 1 | 4)).max_by(|&a, &b| p.x[a].abs().total_cmp(&p.x[b].abs()))?;
    let pivot = peak / 15;
    let slice = &p.x[pivot * 15..pivot * 15 + 15];
    let tol = max_abs(slice) * 1e-10;
    let m = (0..15).filter(|&k| slice[k].abs() > tol).map(|k| k / 4).max()?;
    let l = (0..15).filter(|&k| slice[k].abs() > tol).map(|k| k % 4).max()?;
    if m < 2 || l < 2 {
        return None;
    }
    let (a, b) = (m - 1, l - 1);
    let (hu, hv) = (slice[4 * m + b], slice[4 * a + l]);
    if hu.abs() <= tol || hv.abs() <= tol {
        return None;
    }
    let mut params: Vec<_> = (0..a).map(|r| slice[4 * r + l] / hv).collect();
    params.extend((0..b).map(|s| slice[4 * m + s] / hu));
    let h = a + b;
    let h0 = slice[4 * a + b] - hu * params[a - 1] - hv * params[h - 1];
    params.extend([h0, hu, hv, p.x[width - 2], p.x[width - 1], 0.]);
    let transverse: Vec<_> = axes
        .iter()
        .enumerate()
        .filter(|&(k, _)| k != pivot)
        .map(|(k, &axis)| {
            params.push(p.x[15 * k + peak % 15] / p.x[peak]);
            axis
        })
        .collect();
    let mut jac = Mat::zeros(n, params.len());
    let eval = |c: &[f64], z: f64| c.iter().rev().fold(1., |p, t| p * z + t);
    for _ in 0..4 {
        for (k, (row, t)) in x.row_iter().zip(data.y).enumerate() {
            let (u, v) = (row[i], row[j]);
            let f = eval(&params[..a], u);
            let g = eval(&params[a..h], v);
            let linear = params[h] + params[h + 1] * u + params[h + 2] * v;
            let q = u + params[h + 3] + params[h + 4] * v;
            let w = coord(row, axes[pivot]) + transverse.iter().zip(&params[h + 6..]).map(|(&axis, c)| c * coord(row, axis)).sum::<f64>();
            let pred = f * g * linear * w / q;
            let weight = 1. / (pred.abs() + 1e-12);
            rhs[k] = (t / scale - params[h + 5] - pred) * weight;
            let grad = jac.row_mut(k);
            let z = w * weight / q;
            for (k, c) in grad[..a].iter_mut().enumerate() {
                *c = u.powi(k as i32) * g * linear * z;
            }
            for (k, c) in grad[a..h].iter_mut().enumerate() {
                *c = v.powi(k as i32) * f * linear * z;
            }
            let dl = f * g * z;
            let dq = -pred * weight / q;
            grad[h..h + 6].copy_from_slice(&[dl, u * dl, v * dl, dq, dq * v, weight]);
            for (c, &axis) in grad[h + 6..].iter_mut().zip(&transverse) {
                *c = coord(row, axis) * f * g * linear * weight / q;
            }
        }
        if max_abs(&rhs) < 1e-11 {
            break;
        }
        for (c, step) in params.iter_mut().zip(solve(&mut jac, &rhs)?) {
            *c += step;
        }
    }
    let num = Expr::float;
    let sym = |k| if k == d { Expr::one() } else { Expr::sym(k) };
    let monic = |c: &[f64], k| c.iter().rev().fold(Expr::one(), |p, &t| p * sym(k) + num(t));
    let w = sym(axes[pivot]) + Expr::sum(transverse.iter().zip(&params[h + 6..]).map(|(&axis, &c)| num(c) * sym(axis)));
    let linear = num(scale * params[h]) + num(scale * params[h + 1]) * sym(i) + num(scale * params[h + 2]) * sym(j);
    let q = sym(i) + num(params[h + 3]) + num(params[h + 4]) * sym(j);
    data.checked(num(scale * params[h + 5]) + w * monic(&params[..a], i) * monic(&params[a..h], j) * linear / q)
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(2..=10).contains(&x.cols()) || y.len() < (8 * x.cols() + 16).max(40) {
        return None;
    }
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    let spread = y.iter().map(|t| (t - mean).powi(2)).sum::<f64>().sqrt();
    if !spread.is_normal() {
        return None;
    }
    let data = Data { x, y, spread };
    residues(&data).or_else(|| oblique(&data))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn draw(seed: u64, d: usize, radius: f64) -> Mat {
        Mat::from_vec(400, d, Generator::new(seed).uniform_vec(-radius, radius, 400 * d))
    }

    fn transfer(d: usize, text: &str) {
        let law = parse(text).unwrap();
        let x = draw(0, d, 1.5);
        let y = Columns::new(&x).eval(&law);
        let inferred = propose(&x, &y).unwrap_or_else(|| panic!("no law for {law}"));
        let test = Columns::new(&draw(30, d, 2.1));
        let actual = test.eval(&inferred);
        let expected = test.eval(&law);
        assert!(fvu(&actual, &expected).unwrap() < 1e-22, "{inferred}");
        assert!(actual.iter().zip(&expected).all(|(p, t)| (p - t).abs() <= 1e-10 * t.abs() + 1e-12), "{inferred}");
    }

    #[test]
    fn recovers_a_buried_conic_after_two_dominant_poles() {
        transfer(7, "300*x1+1.5+(1.6+0.07*x0)/(x3+0.04)+(0.02*x0-0.003)/(x1-0.007)+(0.004+0.002*x4)*(x5+0.2)/((x5+0.2)*(x2+20)+0.006)");
    }

    #[test]
    fn identifies_a_shared_radical_in_a_regular_part_and_residue() {
        transfer(4, "100*x1+5+(0.2+0.003*sqrt(1-0.02*x3))/(x0-0.044)+6/(x2+0.24)+12*sqrt(1-0.02*x3)");
    }

    #[test]
    fn separates_shifted_numerator_factors_from_an_oblique_pole() {
        transfer(5, "-3.1+(1.6*x2+0.5*x3+0.2)*(x4+0.2)*(x4-0.05)*(x0-0.03)*(x0-0.12)*(1.3*x4+x0-4)/(x4-0.3*x0+0.1)");
    }

    #[test]
    fn rejects_a_wrong_sign_away_from_the_dominant_pole() {
        let x = draw(0, 4, 1.5);
        let mut y = Columns::new(&x).eval(&parse("11.7*x0+3+(1+x2+0.15*x1)/((x3-0.25)*(x0-0.5)+0.001)").unwrap());
        assert!(propose(&x, &y).is_some());
        let index = (0..y.len()).min_by(|&i, &j| y[i].abs().total_cmp(&y[j].abs())).unwrap();
        y[index] = -y[index];
        assert!(propose(&x, &y).is_none());
    }
}
