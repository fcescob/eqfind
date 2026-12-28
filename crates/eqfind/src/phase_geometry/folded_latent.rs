use super::{Atom, Expr, Mat, PI, all_finite, finish, max_abs, median, solve, spectrum};

#[derive(Clone, Copy, Default)]
struct Line {
    rate: f64,
    strength: f64,
}

fn lines(t: &[f64], z: &[f64], bins: usize) -> [Line; 2] {
    let n = t.len() as f64;
    let mean = z.iter().sum::<f64>() / n;
    let step = 2. / max_abs(t);
    if !step.is_finite() {
        return [Line::default(); 2];
    }
    let mut total = 0.;
    let rows = t.iter().zip(z).map(|(&x, &y)| {
        let v = y - mean;
        total += v * v;
        (step * x, v)
    });
    let trace = spectrum::trace(bins, rows);
    let bands: Vec<_> = (1..=bins).map(|k| trace.bin(k)).map(|(c, s)| [c, s]).collect();
    let size = (n * total / 2.).sqrt();
    [0, 1].map(|j| {
        let (i, peak) = bands.iter().enumerate().max_by(|a, b| a.1[j].abs().total_cmp(&b.1[j].abs())).unwrap();
        let mut line = Line { rate: (i + 1) as f64 * step, strength: peak[j] / size };
        if line.strength.abs() > 0.23 {
            for _ in 0..4 {
                let (mut value, mut slope, mut curvature) = (0., 0., 0.);
                for (&x, &y) in t.iter().zip(z) {
                    let (s, c) = (line.rate * x).sin_cos();
                    let (u, du) = if j == 0 { (c, -s) } else { (s, c) };
                    value += (y - mean) * u;
                    slope += (y - mean) * du * x;
                    curvature += (y - mean) * u * x * x;
                }
                line.strength = value / size;
                let delta = slope / curvature;
                if !(delta.abs() < step && curvature * value > 0.) {
                    break;
                }
                line.rate += delta;
            }
        }
        line
    })
}

#[derive(Clone, Copy)]
enum Envelope {
    Unit,
    Axis(usize),
    Wave(usize, bool),
}

impl Envelope {
    fn value(self, row: &[f64], rate: f64) -> (f64, f64) {
        match self {
            Self::Unit => (1., 0.),
            Self::Axis(i) => (row[i], 0.),
            Self::Wave(i, sine) => {
                let (s, c) = (rate * row[i]).sin_cos();
                if sine { (s, c * row[i]) } else { (c, -s * row[i]) }
            }
        }
    }

    fn expr(self, rate: Expr) -> Expr {
        match self {
            Self::Unit => Expr::one(),
            Self::Axis(i) => Expr::sym(i),
            Self::Wave(i, sine) => {
                let phase = rate * Expr::sym(i);
                if sine { phase.sin() } else { phase.cos() }
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Fold {
    Projective { sine: bool },
    Bounded { sine: bool },
}

impl Fold {
    fn projective(self) -> bool {
        matches!(self, Self::Projective { .. })
    }

    fn clock(self, angle: f64, y: f64, scale: f64) -> (f64, f64, f64) {
        match self {
            Self::Projective { sine } => {
                let (s, c) = angle.sin_cos();
                let w = y.hypot(scale).recip();
                if sine { (s, c, w) } else { (c, -s, w) }
            }
            Self::Bounded { .. } => {
                let t = angle.tan();
                let slope = 1. + t * t;
                (t, slope, slope.recip())
            }
        }
    }

    fn section(self, s: f64, c: f64) -> (f64, f64, f64, f64) {
        match self {
            Self::Projective { .. } => (s, c, c, -s),
            Self::Bounded { sine: true } => (s, 1., c, 0.),
            Self::Bounded { sine: false } => (c, 1., -s, 0.),
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Section([[f64; 4]; 4]);

impl Section {
    fn add(&mut self, z: [f64; 4], n: usize) {
        for i in 0..=n {
            for j in i..=n {
                self.0[i][j] += z[i] * z[j];
            }
        }
    }

    fn profile(self, n: usize) -> Option<(f64, [f64; 3])> {
        let mut g = self.0;
        let mut baseline = 0.;
        for i in 0..n {
            if !(g[i][i] > 0.) {
                return None;
            }
            for j in i + 1..=n {
                let ratio = g[i][j] / g[i][i];
                for k in j..=n {
                    g[j][k] -= ratio * g[i][k];
                }
            }
            if i == 0 {
                baseline = g[n][n];
            }
        }
        let mut coef = [0.; 3];
        for i in (0..n).rev() {
            let mut r = g[i][n];
            for j in i + 1..n {
                r -= g[i][j] * coef[j];
            }
            coef[i] = r / g[i][i];
        }
        (baseline > 0.).then_some((g[n][n] / baseline, coef))
    }
}

struct Data<'a> {
    x: &'a Mat,
    y: &'a [f64],
    scale: f64,
}

#[derive(Clone, Copy)]
struct Chart {
    atom: Atom,
    envelope: Envelope,
    fold: Fold,
}

impl Chart {
    fn angle(self, row: &[f64], rate: f64) -> f64 {
        match self.atom {
            Atom::Product(i, j) => rate * row[i] * row[j],
            _ => rate * self.atom.value(row),
        }
    }

    fn start(self, data: &Data<'_>, k: f64, envelope_rate: f64) -> Option<[f64; 5]> {
        const STEP: f64 = PI / 8.;
        let mut grid = [Section::default(); 48];
        let n = if self.fold.projective() { 3 } else { 2 };
        for (row, &y) in data.x.row_iter().zip(data.y).take(192) {
            let (f, _, w) = self.fold.clock(self.angle(row, k), y, data.scale);
            let m = self.envelope.value(row, envelope_rate).0 * w;
            let r = y * w;
            let (ds, dc) = (STEP * f).sin_cos();
            let (mut s, mut c) = (0., 1.);
            for entry in &mut grid {
                (s, c) = (s * dc + c * ds, c * dc - s * ds);
                let (u, v, _, _) = self.fold.section(s, c);
                let z = if n == 3 { [m * v, m * u, -r * u, r * v] } else { [m, m * u, r, 0.] };
                entry.add(z, n);
            }
        }
        let mut best = 0.32;
        let mut seed = None;
        for (i, entry) in grid.into_iter().enumerate() {
            if let Some((cost, [a, b, c])) = entry.profile(n)
                && cost < best
            {
                best = cost;
                let tail = if n == 3 { c } else { envelope_rate };
                seed = Some([a, b, k, STEP * (i + 1) as f64, tail]);
            }
        }
        seed
    }

    fn refine(self, data: &Data<'_>, mut p: [f64; 5]) -> Option<Expr> {
        let projective = self.fold.projective();
        let width = if projective || matches!(self.envelope, Envelope::Wave(..)) { 5 } else { 4 };
        let mut jac = Mat::zeros(data.y.len(), width);
        let mut rhs = vec![0.; data.y.len()];
        let mut previous = f64::INFINITY;
        for _ in 0..18 {
            let [a, b, k, g, tail] = p;
            let c = if projective { tail } else { 0. };
            let mut loss = 0.;
            for (i, (row, &y)) in data.x.row_iter().zip(data.y).enumerate() {
                let (f, df, w) = self.fold.clock(self.angle(row, k), y, data.scale);
                let (s, h) = (g * f).sin_cos();
                let (u, v, du, dv) = self.fold.section(s, h);
                let (m, dm) = self.envelope.value(row, tail);
                let num = a * v + b * u;
                let slope = w * ((m * a - y) * dv + (m * b - c * y) * du);
                let last = if projective { -y * u } else { dm * num };
                let grad = [w * m * v, w * m * u, slope * g * df * self.atom.value(row), slope * f, w * last];
                jac.row_mut(i).copy_from_slice(&grad[..width]);
                rhs[i] = w * (y * (v + c * u) - m * num);
                loss += rhs[i] * rhs[i];
            }
            if loss >= previous {
                break;
            }
            previous = loss;
            let step = solve(&mut jac, &rhs)?;
            let before = p;
            for (t, d) in p.iter_mut().zip(step) {
                *t += d;
            }
            if p == before {
                break;
            }
        }
        if !all_finite(&p) {
            return None;
        }
        finish(data.x, data.y, data.scale, |number| {
            let [a, b, k, g, tail] = p.map(number);
            let a = if p[0].abs() <= 8. * f64::EPSILON * p[1].abs() { Expr::zero() } else { a };
            let angle = k * self.atom.expr();
            match self.fold {
                Fold::Projective { sine } => {
                    let t = (g * if sine { angle.sin() } else { angle.cos() }).tan();
                    (a + b * &t) / (Expr::one() + tail * t)
                }
                Fold::Bounded { sine } => {
                    let angle = g * angle.tan();
                    self.envelope.expr(tail) * (a + b * if sine { angle.sin() } else { angle.cos() })
                }
            }
        })
    }
}

impl Data<'_> {
    fn comb(&self, atom: Atom, z: &[f64], env: Envelope, rate: f64, projective: bool) -> Option<Expr> {
        let t: Vec<_> = self.x.row_iter().take(z.len()).map(|r| atom.value(r)).collect();
        let bins = if matches!(atom, Atom::Product(..)) { 8 * z.len() } else { z.len() };
        if projective {
            let mut order: Vec<_> = (0..t.len()).collect();
            order.sort_unstable_by(|&i, &j| t[i].total_cmp(&t[j]));
            let jumps = order.windows(2).map(|p| (z[p[1]] - z[p[0]]).powi(2)).sum::<f64>();
            let mean = z.iter().sum::<f64>() / z.len() as f64;
            let scatter = z.iter().map(|v| (v - mean).powi(2)).sum::<f64>();
            if jumps > 1.6 * scatter {
                return None;
            }
        }
        let spectrum = lines(&t, z, bins);
        let radius = max_abs(&t);
        for sine in [true, false] {
            let line = spectrum[sine as usize];
            if !(line.strength.abs() > 0.33) {
                continue;
            }
            let root = if projective { line.rate } else { line.rate / 2. };
            for j in 1..=16 {
                let k = root / j as f64;
                if k * radius < PI / 2. {
                    break;
                }
                let orientations = if projective && !sine && j % 2 == 0 { &[false, true][..] } else { std::slice::from_ref(&sine) };
                for &sine in orientations {
                    let fold = if projective { Fold::Projective { sine } } else { Fold::Bounded { sine } };
                    let chart = Chart { atom, envelope: env, fold };
                    if let Some(start) = chart.start(self, k, rate)
                        && let Some(law) = chart.refine(self, start)
                    {
                        return Some(law);
                    }
                }
            }
        }
        None
    }

    fn bounded(&self, env: Envelope, rate: f64, z: &[f64]) -> Option<Expr> {
        for j in 0..self.x.cols() {
            if let Some(law) = self.comb(Atom::Axis(j), z, env, rate, false) {
                return Some(law);
            }
            if let Envelope::Axis(i) = env
                && i != j
                && let Some(law) = self.comb(Atom::Product(i.min(j), i.max(j)), z, env, rate, false)
            {
                return Some(law);
            }
        }
        None
    }
}

fn compact(z: &[f64]) -> bool {
    let mean = z.iter().sum::<f64>() / z.len() as f64;
    let (mut lo, mut hi, mut var) = (mean, mean, 0.);
    for &v in z {
        lo = lo.min(v);
        hi = hi.max(v);
        var += (v - mean).powi(2);
    }
    (hi - lo).powi(2) * (z.len() as f64) < 20. * var
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(1..=9).contains(&x.cols()) || y.len() != x.rows() || y.len() < 80 {
        return None;
    }
    let scale = median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>());
    if !scale.is_normal() {
        return None;
    }
    let data = Data { x, y, scale };
    let trace = &y[..y.len().min(448)];
    let center = median(trace);
    let mut z: Vec<_> = trace.iter().map(|v| (v - center).abs()).collect();
    let mad = median(&z);
    if mad > 0. {
        for (v, &y) in z.iter_mut().zip(trace) {
            *v = (y - center) / v.hypot(mad);
        }
        for i in 0..x.cols() {
            if let Some(law) = data.comb(Atom::Axis(i), &z, Envelope::Unit, 0., true) {
                return Some(law);
            }
        }
    }
    for i in 0..x.cols() {
        for (k, &v) in trace.iter().enumerate() {
            z[k] = if x[(k, i)] == 0. && v == 0. { 0. } else { v / x[(k, i)] };
        }
        if compact(&z)
            && let Some(law) = data.bounded(Envelope::Axis(i), 0., &z)
        {
            return Some(law);
        }
    }
    let power: Vec<_> = trace.iter().map(|v| v * v).collect();
    if max_abs(&power) * (trace.len() as f64) < 16. * power.iter().sum::<f64>() {
        for i in 0..x.cols() {
            let t: Vec<_> = x.col_iter(i).take(trace.len()).collect();
            let line = lines(&t, &power, trace.len())[0];
            if line.strength.abs() > 0.44 {
                let env = Envelope::Wave(i, line.strength < 0.);
                let rate = line.rate / 2.;
                for (j, &v) in trace.iter().enumerate() {
                    z[j] = v * env.value(x.row(j), rate).0;
                }
                if let Some(law) = data.bounded(env, rate, &z) {
                    return Some(law);
                }
            }
        }
    }
    if compact(trace) { data.bounded(Envelope::Unit, 0., trace) } else { None }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::{Columns, check::predict};

    fn sample(n: usize, mut seed: u64, span: f64) -> Mat {
        Mat::from_fn(n, 4, |_, _| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 11) as f64 / (1_u64 << 52) as f64 - 1.) * span
        })
    }

    fn transfer(f: impl Fn(&[f64]) -> f64) {
        let x = sample(384, 701, 6.);
        let y: Vec<_> = x.row_iter().map(&f).collect();
        let law = propose(&x, &y).unwrap();
        let fresh = sample(97, 91, 11.);
        let pred = predict(&law, &Columns::new(&fresh)).unwrap();
        for (r, v) in fresh.row_iter().zip(pred) {
            let t = f(r);
            assert!((v - t).abs() < 1e-9 * (1. + t.abs()), "{law}: {v} != {t}");
        }
    }

    #[test]
    fn projective_clock_and_unknown_envelopes_extrapolate() {
        transfer(|r| {
            let t = (3.15 * (2.31 * r[2]).cos()).tan();
            (1.73 - 2.23 * t) / (1. + 0.52 * t)
        });
        transfer(|r| {
            let t = (1.72 * (1.93 * r[3]).sin()).tan();
            (2.31 + 1.53 * t) / (1. - 0.41 * t)
        });
        transfer(|r| r[3] * (1.41 - 2.29 * (2.7 * (4.11 * r[1] * r[3]).tan()).sin()));
        transfer(|r| (2.62 * r[2]).sin() * (0.32 + 3.73 * (1.35 * (1.83 * r[0]).tan()).sin()));
        transfer(|r| -1.32 + 0.8 * (2.6 * (2.05 * r[1]).tan()).cos());
    }

    #[test]
    fn one_wrong_sign_beside_a_pole_vetoes_the_fit() {
        let mut x = sample(380, 414, 5.);
        x[(0, 3)] = (PI / 2. + 1e-5) / 2.7;
        let mut y: Vec<_> = x.row_iter().map(|r| (1.24 * (2.7 * r[3]).tan()).sin() * (3.2 * r[1]).cos()).collect();
        assert!(propose(&x, &y).is_some());
        y[0] = -y[0];
        assert!(propose(&x, &y).is_none());
    }
}
