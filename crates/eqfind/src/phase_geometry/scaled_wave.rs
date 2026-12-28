use super::{Columns, Expr, Mat, all_finite, constant, dot, fit, fvu, max_abs, median, norm, predict, solve, spectrum};

struct Axis {
    id: usize,
    x: Vec<f64>,
    s: Vec<f64>,
    c: Vec<f64>,
    l: Vec<f64>,
}

impl Axis {
    fn new(x: &Mat, id: usize, rows: &[usize]) -> Self {
        let x: Vec<_> = rows.iter().map(|&i| x[(i, id)]).collect();
        let (s, c) = x.iter().map(|t| t.sin_cos()).unzip();
        let l = x.iter().map(|t| t.abs().ln()).collect();
        Self { id, x, s, c, l }
    }

    fn var(&self) -> Expr {
        Expr::sym(self.id)
    }

    fn log(&self) -> Expr {
        self.var().abs().log()
    }
}

struct Data<'a> {
    x: &'a Mat,
    y: &'a [f64],
    pilot: &'a [f64],
}

fn short(t: f64) -> Expr {
    let mut scale = 1.;
    for _ in 0..=6 {
        let q = (t * scale).round() / scale;
        if (q - t).abs() <= 1e-8 * t.abs().max(1.) {
            return constant(q);
        }
        scale *= 10.;
    }
    constant(t)
}

impl Data<'_> {
    fn replay(&self, law: impl Fn(fn(f64) -> Expr) -> Expr) -> Option<Expr> {
        let cols = Columns::new(self.x);
        for number in [short as fn(f64) -> Expr, constant, Expr::float] {
            let expr = law(number);
            let Some(p) = predict(&expr, &cols) else { continue };
            if fvu(&p, self.y).is_none_or(|e| e > 1e-22) {
                continue;
            }
            let floor = median(&self.y.iter().map(|t| t.abs()).collect::<Vec<_>>()).min(1.);
            if p.iter().zip(self.y).all(|(p, t)| (p - t).abs() <= 1e-10 * t.abs() + 1e-12 * floor) {
                return Some(expr);
            }
        }
        None
    }
}

fn correlation(x: &[f64], y: &[f64]) -> f64 {
    let center = |u: &[f64]| u.iter().sum::<f64>() / u.len() as f64;
    let (a, b) = (center(x), center(y));
    let (mut xx, mut xy, mut yy) = (0., 0., 0.);
    for (&u, &v) in x.iter().zip(y) {
        xx += (u - a).powi(2);
        xy += (u - a) * (v - b);
        yy += (v - b).powi(2);
    }
    xy / (xx * yy).sqrt()
}

struct Plane {
    u: usize,
    v: usize,
    i: usize,
    j: usize,
    inv: f64,
}

struct Planes<'a> {
    cols: &'a [&'a [f64]],
    planes: Vec<Plane>,
}

impl<'a> Planes<'a> {
    fn new(cols: &'a [&'a [f64]]) -> Self {
        let mut planes = Vec::with_capacity(cols.len() * (cols.len() - 1) / 2);
        for (u, &a) in cols.iter().enumerate() {
            let largest = |f: &dyn Fn(usize) -> f64| (0..a.len()).max_by(|&i, &j| f(i).abs().total_cmp(&f(j).abs())).unwrap();
            let i = largest(&|k| a[k]);
            for (v, &b) in cols.iter().enumerate().skip(u + 1) {
                let det = |j| a[i] * b[j] - b[i] * a[j];
                let j = largest(&det);
                let inv = det(j).recip();
                if inv.is_normal() {
                    planes.push(Plane { u, v, i, j, inv });
                }
            }
        }
        Self { cols, planes }
    }

    fn find(&self, z: &[f64], emit: impl Fn(usize, usize, f64, f64) -> Option<Expr>) -> Option<Expr> {
        let tol = max_abs(z) * 1e-10;
        if !tol.is_normal() || !all_finite(z) {
            return None;
        }
        for &Plane { u, v, i, j, inv } in &self.planes {
            let (a, b) = (self.cols[u], self.cols[v]);
            let p = (z[i] * b[j] - z[j] * b[i]) * inv;
            let q = (a[i] * z[j] - a[j] * z[i]) * inv;
            if (0..z.len()).any(|k| (p * a[k] + q * b[k] - z[k]).abs() > tol) {
                continue;
            }
            let mut m = Mat::from_fn(z.len(), 2, |k, l| if l == 0 { a[k] } else { b[k] });
            if let Some(c) = solve(&mut m, z)
                && let Some(law) = emit(u, v, c[0], c[1])
            {
                return Some(law);
            }
        }
        None
    }
}

fn folded_product(data: &Data<'_>, a: &Axis, w: &Expr, z: &[f64]) -> Option<Expr> {
    let n = z.len();
    let one = vec![1.; n];
    let xs: Vec<_> = (0..n).map(|i| a.x[i] * a.s[i]).collect();
    let xc: Vec<_> = (0..n).map(|i| a.x[i] * a.c[i]).collect();
    let xx: Vec<_> = a.x.iter().map(|x| x * x).collect();
    let sc: Vec<_> = (0..n).map(|i| a.s[i] * a.c[i]).collect();
    let cols: [&[f64]; 9] = [&one, &a.x, &a.s, &a.c, &a.l, &xs, &xc, &xx, &sc];
    let quadratic = |i: usize| [xx[i], xs[i], xc[i], a.s[i].powi(2), sc[i], a.c[i].powi(2)];
    let term = |i| match i {
        0 => Expr::one(),
        1 => a.var(),
        2 => a.var().sin(),
        3 => a.var().cos(),
        4 => a.log(),
        5 => a.var() * a.var().sin(),
        6 => a.var() * a.var().cos(),
        7 => a.var().powi(2),
        _ => a.var().sin() * a.var().cos(),
    };
    let tol = max_abs(z) * 1e-10;
    let mut m = Mat::zeros(n, 12);
    for (j, &f) in cols.iter().enumerate() {
        for (k, &g) in cols.iter().enumerate().take(j) {
            let linear = |i| (1..=3).contains(&i);
            if j != 4 && k != 4 && linear(j) == linear(k) {
                continue;
            }
            for i in 0..n {
                for (l, value) in quadratic(i).into_iter().enumerate() {
                    m[(i, l)] = f[i] * value;
                    m[(i, l + 6)] = g[i] * value;
                }
            }
            let Some(beta) = solve(&mut m, z) else { continue };
            if (0..n).any(|i| {
                let h = quadratic(i);
                (f[i] * dot(&h, &beta[..6]) + g[i] * dot(&h, &beta[6..]) - z[i]).abs() > tol
            }) {
                continue;
            }
            let (p, q) = (beta[0], beta[6]);
            let h = if p.abs() * norm(f) > q.abs() * norm(g) { &beta[..6] } else { &beta[6..] };
            let (s, c) = (h[1] / h[0], h[2] / h[0]);
            let (ss, sc, cc) = (s * s - 4. * h[3] / h[0], s * c - 2. * h[4] / h[0], c * c - 4. * h[5] / h[0]);
            if ss.max(cc) <= 0. {
                continue;
            }
            let (ds, dc) = if ss > cc { (ss.sqrt(), sc / ss.sqrt()) } else { (sc / cc.sqrt(), cc.sqrt()) };
            let init = [0.5 * (s + ds), 0.5 * (c + dc), 0.5 * (s - ds), 0.5 * (c - dc), p, q];
            let Some([h, l, r, t, p, q]) = fit(n, 4, init, |i, [h, l, r, t, p, q]| {
                let (s, c) = (a.s[i], a.c[i]);
                let (u, v) = (a.x[i] + h * s + l * c, a.x[i] + r * s + t * c);
                let w = p * f[i] + q * g[i];
                (z[i] - u * v * w, [s * v * w, c * v * w, s * u * w, c * u * w, u * v * f[i], u * v * g[i]])
            }) else {
                continue;
            };
            if let Some(law) = data.replay(|number| {
                let factor = |s, c| a.var() + number(s) * a.var().sin() + number(c) * a.var().cos();
                w.clone() * factor(h, l) * factor(r, t) * (number(p) * term(j) + number(q) * term(k))
            }) {
                return Some(law);
            }
        }
    }
    None
}

fn laurent(data: &Data<'_>, a: &Axis, b: &Axis, wave: &Expr, z: &[f64]) -> Option<Expr> {
    let n = z.len();
    let one = vec![1.; n];
    let ab: Vec<_> = (0..n).map(|i| a.x[i] / b.x[i]).collect();
    let ba: Vec<_> = ab.iter().map(|v| v.recip()).collect();
    let cols: [&[f64]; 7] = [&one, &a.x, &b.x, &a.l, &b.l, &ab, &ba];
    let bank = Planes::new(&cols);
    let term = |i| match i {
        0 => Expr::one(),
        1 => a.var(),
        2 => b.var(),
        3 => a.log(),
        4 => b.log(),
        5 => a.var() / b.var(),
        _ => b.var() / a.var(),
    };
    let mut y = vec![0.; n];
    let mut v = vec![0.; n];
    for p in -3..=3 {
        for i in 0..n {
            y[i] = z[i] / a.x[i].powi(p);
        }
        for q in -3..=3 {
            for i in 0..n {
                v[i] = y[i] / b.x[i].powi(q);
            }
            for inverse in [false, true] {
                if inverse {
                    for t in &mut v {
                        *t = t.recip();
                    }
                }
                if let Some(law) = bank.find(&v, |j, k, u, v| {
                    data.replay(|number| {
                        let m = wave.clone() * a.var().powi(p.into()) * b.var().powi(q.into());
                        let f = number(u) * term(j) + number(v) * term(k);
                        if inverse { m / f } else { m * f }
                    })
                }) {
                    return Some(law);
                }
            }
        }
    }
    None
}

fn log_product(data: &Data<'_>, a: &Axis, b: &Axis, z: &[f64], restore: impl Fn(Expr) -> Expr) -> Option<Expr> {
    const K: usize = 15;
    let n = z.len();
    let words = Mat::from_fn(n, K, |i, j| {
        let (x, y) = (a.x[i], b.x[i]);
        match j {
            0 => 1.,
            1 => x,
            2 => y,
            3 => a.s[i],
            4 => a.c[i],
            5 => b.s[i],
            6 => b.c[i],
            7 => x * a.s[i],
            8 => x * a.c[i],
            9 => y * b.s[i],
            10 => y * b.c[i],
            11 => x / (y * y),
            12 => y / (x * x),
            13 => x / y,
            _ => y / x,
        }
    });
    let mut m = Mat::from_fn(n, 2 * K, |i, j| words[(i, j % K)] * if j < K { a.l[i] } else { b.l[i] });
    let sizes = m.col_norms();
    let c = solve(&mut m, z)?;
    if (0..n).any(|i| ((a.l[i] * dot(words.row(i), &c[..K]) + b.l[i] * dot(words.row(i), &c[K..])) - z[i]).abs() > 1e-8 * z[i].abs().max(1.)) {
        return None;
    }
    let strength = |j: usize| (c[j] * sizes[j]).abs() + (c[j + K] * sizes[j + K]).abs();
    let j = (0..K).max_by(|&i, &j| strength(i).total_cmp(&strength(j)))?;
    let ids: Vec<_> = (0..K).filter(|&i| strength(i) > 1e-9 * strength(j)).collect();
    if ids.is_empty() || c[j] == 0. {
        return None;
    }
    let mut ratio = c[j + K] / c[j];
    let mut beta: Vec<_> = ids.iter().map(|&i| c[i]).collect();
    let mut jac = Mat::zeros(n, ids.len() + 1);
    let mut r = vec![0.; n];
    for _ in 0..3 {
        for i in 0..n {
            let f = a.l[i] + ratio * b.l[i];
            let mut v = 0.;
            for (k, &j) in ids.iter().enumerate() {
                v += beta[k] * words[(i, j)];
                jac[(i, k)] = f * words[(i, j)];
            }
            jac[(i, ids.len())] = v * b.l[i];
            r[i] = z[i] - v * f;
        }
        let step = solve(&mut jac, &r)?;
        for (v, h) in beta.iter_mut().zip(&step) {
            *v += h;
        }
        ratio += step[ids.len()];
    }
    let term = |&j: &usize| match j {
        0 => Expr::one(),
        1 => a.var(),
        2 => b.var(),
        3 => a.var().sin(),
        4 => a.var().cos(),
        5 => b.var().sin(),
        6 => b.var().cos(),
        7 => a.var() * a.var().sin(),
        8 => a.var() * a.var().cos(),
        9 => b.var() * b.var().sin(),
        10 => b.var() * b.var().cos(),
        11 => a.var() / b.var().powi(2),
        12 => b.var() / a.var().powi(2),
        13 => a.var() / b.var(),
        _ => b.var() / a.var(),
    };
    data.replay(|number| restore((a.log() + number(ratio) * b.log()) * Expr::sum(ids.iter().zip(&beta).map(|(j, &v)| number(v) * term(j)))))
}

fn square(data: &Data<'_>, a: &Axis, b: &Axis, g: &[f64], carrier: impl Fn() -> Expr) -> Option<Expr> {
    let n = g.len();
    let row = |i: usize| {
        let (x, t) = (a.x[i], b.x[i]);
        [g[i], g[i] * x, g[i] * x * x, 1., x, t, x * t]
    };
    let mut m = Mat::from_fn(n, 7, |i, j| row(i)[j]);
    let z: Vec<_> = g.iter().zip(data.pilot).map(|(v, y)| y / v).collect();
    let c = solve(&mut m, &z)?;
    let tol = 1e-10 * max_abs(&z);
    if c[2] == 0. || (0..n).any(|i| (dot(&row(i), &c) - z[i]).abs() > tol) {
        return None;
    }
    let [h, p, q, r] = fit(n, 4, [0.5 * c[1] / c[2], c[2], c[4], c[6]], |i, [h, p, q, r]| {
        let v = (a.x[i] + h) * g[i];
        let t = q + r * b.x[i];
        (data.pilot[i] - v * (p * v + t), [g[i] * (2. * p * v + t), v * v, v, v * b.x[i]])
    })?;
    data.replay(|number| {
        let v = (a.var() + number(h)) * carrier();
        v.clone() * (number(p) * v + number(q) + number(r) * b.var())
    })
}

mod residue;

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if x.cols() < 2 || x.rows() != y.len() {
        return None;
    }
    let mut rows = [0; 96];
    let mut values = [0.; 96];
    let mut n = 0;
    for (slot, (i, &v)) in y.iter().enumerate().filter(|&(_, v)| *v != 0.).take(rows.len()).enumerate() {
        rows[slot] = i;
        values[slot] = v;
        n = slot + 1;
    }
    if n < 64 {
        return None;
    }
    let data = Data { x, y, pilot: &values[..n] };
    let ly: Vec<_> = data.pilot.iter().map(|t| t.abs().ln()).collect();
    let axes: Vec<_> = (0..x.cols()).map(|j| Axis::new(x, j, &rows[..n])).collect();
    let mut log = vec![0.; n];
    let mut z = vec![0.; n];
    for a in &axes {
        for (sine, wave) in [(true, &a.s), (false, &a.c)] {
            for (t, v) in log.iter_mut().zip(wave) {
                *t = v.abs().ln();
            }
            let score = correlation(&log, &ly);
            if !score.is_finite() || score.abs() < 0.44 {
                continue;
            }
            let w = if sine { a.var().sin() } else { a.var().cos() };
            for i in 0..n {
                z[i] = if score > 0. { data.pilot[i] / wave[i] } else { data.pilot[i] * wave[i] };
            }
            if score > 0.6
                && let Some(law) = folded_product(&data, a, &w, &z)
            {
                return Some(law);
            }
            for b in axes.iter().filter(|b| b.id != a.id) {
                if score < -0.65
                    && let Some(law) = residue::identify(&data, b, wave, &w)
                {
                    return Some(law);
                }
                if score > 0.
                    && let Some(law) = laurent(&data, a, b, &w, &z)
                {
                    return Some(law);
                }
                if let Some(law) = log_product(&data, a, b, &z, |f| if score > 0. { f * w.clone() } else { f / w.clone() }) {
                    return Some(law);
                }
            }
        }
    }
    for a in axes.iter().filter(|a| correlation(&a.l, &ly).abs() > 0.75) {
        for b in axes.iter().filter(|b| b.id != a.id) {
            for root in [true, false] {
                for (v, &t) in z.iter_mut().zip(&b.x) {
                    *v = if root { t.sqrt() } else { t }.exp();
                }
                if all_finite(&z)
                    && let Some(law) = square(&data, a, b, &z, || if root { b.var().sqrt().exp() } else { b.var().exp() })
                {
                    return Some(law);
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::{Columns, check::fvu, expr::parse};
    use eqfind_npyrand::Generator;

    fn transfer(law: &str, ranges: [(f64, f64); 3]) {
        let draw = |seed, offset| {
            let u = Generator::new(seed).uniform_vec(0., 1., 3 * 233);
            Mat::from_fn(233, 3, |i, j| ranges[j].0 + ranges[j].1 * (u[3 * i + j] + offset))
        };
        let truth = parse(law).unwrap();
        let x = draw(97031, 0.);
        let mut y = Columns::new(&x).eval(&truth);
        let answer = propose(&x, &y).unwrap_or_else(|| panic!("lost {law}"));
        let test = Columns::new(&draw(13087, 1.2));
        let e = fvu(&test.eval(&answer), &test.eval(&truth)).unwrap();
        assert!(e < 1e-19, "{answer}: {e}");
        y[179] *= -1.;
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn divided_sections_with_nuisance_axes() {
        let ranges = [(44., 22.), (3., 8.), (30., 22.)];
        transfer("sin(x2)*(x2+0.93*cos(x2))*(x2-1.42*sin(x2)+0.87*cos(x2))*(2.5*x2*sin(x2)-1.9*log(x2))", ranges);
        transfer("x2*sin(x2)/(x0**2*(1.31*log(x0)+0.4*x2/x0))", ranges);
        transfer("(log(x0)+0.57*log(x1))*(2.3*x0+0.18*x0*cos(x0)-0.8*cos(x1)+0.73*x0/x1**2)/sin(x0)", ranges);
    }

    #[test]
    fn shifted_square_and_independent_residue_frequency() {
        transfer("(x2-1.42)*exp(sqrt(x0))*(0.39*(x2-1.42)*exp(sqrt(x0))+1.2-0.84*x0)", [(4., 0.6), (0., 7.), (-43., 12.)]);
        transfer("1/(2.91*x1*cos(x2)+(0.33+1.21*cos(1.71*x1)+0.72*sin(1.71*x1))/(x1+2.3))", [(0., 7.), (18., 78.), (2., 84.)]);
    }
}
