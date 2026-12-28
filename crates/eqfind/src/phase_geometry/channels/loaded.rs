use super::super::spectrum::strongest_real;
use super::{Atom, Data, Expr, Mat, PI, all_finite, axpy, dot, max_abs, norm, solve, with_trend};

fn carrier(x: &Mat, y: &[f64]) -> Option<(f64, Option<Atom>)> {
    let mut best = (0., None);
    let mut rank = |atom: Option<Atom>| {
        let mut sum = 0.;
        let mut energy = 0.;
        for (r, &v) in x.row_iter().zip(y) {
            let z = atom.map_or(v, |a| a.value(r) * v);
            sum += z.abs();
            energy += z * z;
        }
        let score = sum / (energy * y.len() as f64).sqrt();
        if score > best.0 {
            best = (score, atom);
        }
    };
    rank(None);
    for i in 0..x.cols() {
        rank(Some(Atom::Axis(i)));
        for j in 0..x.cols() {
            if i != j {
                rank(Some(Atom::Ratio(i, j)));
            }
        }
    }
    (best.0 >= 0.58 || best.1.is_none() && best.0 >= 0.36).then_some(best)
}

#[derive(Clone, Copy)]
enum Envelope {
    Polynomial(Atom),
    Growth(usize, f64),
}

impl Envelope {
    fn value(self, x: &[f64]) -> f64 {
        match self {
            Self::Polynomial(w) => w.value(x),
            Self::Growth(j, rate) => (rate * x[j]).exp(),
        }
    }

    fn expr(self, num: fn(f64) -> Expr) -> Expr {
        match self {
            Self::Polynomial(w) => w.expr(),
            Self::Growth(j, rate) => (num(rate) * Expr::sym(j)).exp(),
        }
    }
}

#[derive(Clone, Copy)]
struct Wave {
    axis: usize,
    k: f64,
    weight: Option<Envelope>,
}

impl Wave {
    fn width(&self) -> usize {
        if self.weight.is_some() { 4 } else { 2 }
    }

    fn columns(&self, x: &[f64], dest: &mut [f64]) {
        let (s, c) = (self.k * x[self.axis]).sin_cos();
        dest[0] = s;
        dest[1] = c;
        if let Some(weight) = self.weight {
            let v = weight.value(x);
            dest[2] = s * v;
            dest[3] = c * v;
        }
    }
}

struct Block<'a> {
    data: &'a Data<'a>,
    multiplier: Option<Atom>,
    z: Vec<f64>,
    size: f64,
}

impl Block<'_> {
    fn line(&self, err: &[f64], threshold: f64) -> Option<Wave> {
        let x = self.data.x;
        let energy = dot(err, err);
        if !energy.is_normal() || energy < 1e-25 * self.size * self.size {
            return None;
        }
        let mut best = threshold;
        let mut winner = None;
        let mut lifted = vec![0.; err.len()];
        let mut inspect = |weight: Option<Atom>| {
            let mut sq = 0.;
            for ((p, &r), row) in lifted.iter_mut().zip(err).zip(x.row_iter()) {
                let a = weight.map_or(1., |w| w.value(row));
                *p = r * a;
                sq += a * a;
            }
            for axis in 0..x.cols() {
                let radius = x.col_iter(axis).map(f64::abs).fold(0., f64::max);
                if !radius.is_normal() {
                    continue;
                }
                let samples = x.col_iter(axis).zip(&lifted).map(|(t, &w)| (t, w));
                let Some(peak) = strongest_real::<73>(PI / (4. * radius), 2, samples) else { continue };
                let score = 2. * (peak.strength * err.len() as f64).powi(2) / (energy * sq);
                if score > best {
                    best = score;
                    winner = Some(Wave { axis, k: peak.rate.abs(), weight: weight.map(Envelope::Polynomial) });
                }
            }
        };
        inspect(None);
        for j in 0..x.cols() {
            inspect(Some(Atom::Axis(j)));
            if let Some(Atom::Axis(i)) = self.multiplier {
                inspect(Some(Atom::Product(i, j)));
            }
        }
        winner
    }

    fn design(&self, waves: &[Wave], n: usize) -> Mat {
        let x = self.data.x;
        let d = x.cols();
        let mut a = Mat::zeros(n, d + 1 + waves.iter().map(Wave::width).sum::<usize>());
        for (i, r) in x.row_iter().take(n).enumerate() {
            let row = a.row_mut(i);
            row[..d].copy_from_slice(r);
            row[d] = 1.;
            let mut j = d + 1;
            for wave in waves {
                wave.columns(r, &mut row[j..]);
                j += wave.width();
            }
        }
        a
    }

    fn refine(&self, waves: &mut [Wave], n: usize, iterations: usize) -> Option<(Vec<f64>, Vec<f64>)> {
        let x = self.data.x;
        let mut design = self.design(waves, n);
        let mut beta = solve(&mut design, &self.z[..n])?;
        let size = beta.len();
        let rates = waves.len() + waves.iter().filter(|w| matches!(w.weight, Some(Envelope::Growth(..)))).count();
        let mut system = Mat::zeros(n, size + rates);
        let mut residual = vec![0.; n];
        let mut last = f64::INFINITY;
        let split = waves.len() == 2 && waves[0].axis == waves[1].axis;
        for step in 0..=iterations {
            for (i, r) in x.row_iter().take(n).enumerate() {
                let row = system.row_mut(i);
                let mut j = x.cols() + 1;
                row[..x.cols()].copy_from_slice(r);
                row[x.cols()] = 1.;
                let mut p = size;
                for wave in waves.iter() {
                    wave.columns(r, &mut row[j..]);
                    let mut slope = 0.;
                    for h in (j..j + wave.width()).step_by(2) {
                        slope += row[h + 1] * beta[h] - row[h] * beta[h + 1];
                    }
                    row[p] = slope * r[wave.axis];
                    p += 1;
                    if let Some(Envelope::Growth(axis, _)) = wave.weight {
                        row[p] = r[axis] * (row[j + 2] * beta[j + 2] + row[j + 3] * beta[j + 3]);
                        p += 1;
                    }
                    j += wave.width();
                }
                residual[i] = self.z[i] - dot(&row[..size], &beta);
            }
            let loss = dot(&residual, &residual);
            if step == iterations || loss < 1e-29 * self.size.powi(2) || (!split && rates == waves.len() && step >= 3 && loss >= last) {
                break;
            }
            last = loss;
            let h = solve(&mut system, &residual)?;
            axpy(1., &h[..size], &mut beta);
            let mut p = size;
            for wave in waves.iter_mut() {
                wave.k += h[p];
                p += 1;
                if let Some(Envelope::Growth(_, rate)) = &mut wave.weight {
                    *rate += h[p];
                    p += 1;
                }
            }
        }
        Some((beta, residual))
    }

    fn emit(&self, waves: &[Wave], beta: &[f64]) -> Option<Expr> {
        let x = self.data.x;
        let d = x.cols();
        let size = self.size / (x.rows() as f64).sqrt();
        self.data.finish(|num| {
            let mut sum = Expr::zero();
            let mut j = d + 1;
            for wave in waves {
                let angle = num(wave.k) * Expr::sym(wave.axis);
                for weight in std::iter::once(None).chain(wave.weight.map(Some)) {
                    let scale = weight.map_or(1., |w| x.row_iter().map(|r| w.value(r).abs()).fold(0., f64::max));
                    let small = |v: f64| if v.abs() * scale < 1e-11 * size { Expr::zero() } else { num(v) };
                    let trace = small(beta[j]) * angle.sin() + small(beta[j + 1]) * angle.cos();
                    sum = sum + weight.map_or_else(Expr::one, |w| w.expr(num)) * trace;
                    j += 2;
                }
            }
            with_trend(sum, x, &beta[..=d], size, num) / self.multiplier.map_or_else(Expr::one, Atom::expr)
        })
    }

    fn joint<const N: usize>(&self, mut pair: [Wave; N]) -> Option<Expr> {
        let n = self.z.len();
        let (_, err) = self.refine(&mut pair, n.min(160), 15)?;
        if norm(&err) > 1e-7 * self.size {
            return None;
        }
        let (beta, err) = self.refine(&mut pair, n, 5)?;
        if norm(&err) > 1e-10 * self.size {
            return None;
        }
        self.emit(&pair, &beta)
    }

    fn growth(&self, wave: Wave, err: &[f64]) -> Option<Expr> {
        let x = self.data.x;
        let level = err.iter().map(|t| t.abs()).sum::<f64>() / err.len() as f64;
        let mut best = 0.;
        let mut direction = None;
        for i in 0..x.cols() {
            if i == wave.axis {
                continue;
            }
            let mean = x.col_iter(i).sum::<f64>() / x.rows() as f64;
            let mut v = 0.;
            let mut h = 0.;
            for (&y, t) in err.iter().zip(x.col_iter(i)) {
                v += (t - mean) * (y.abs() - level);
                h += (t - mean).powi(2);
            }
            let score = v * v / h;
            let loaded = matches!(wave.weight, Some(Envelope::Polynomial(Atom::Axis(j))) if i == j);
            if loaded || score > best {
                direction = Some((i, v.signum()));
                best = score;
            }
            if loaded {
                break;
            }
        }
        let (axis, sign) = direction?;
        if wave.weight.is_none() && best < 0.05 * dot(err, err) {
            return None;
        }
        let radius = x.col_iter(axis).map(f64::abs).fold(0., f64::max);
        for scale in [1.6, 4.8] {
            let weight = Some(Envelope::Growth(axis, sign * scale / radius));
            if let Some(law) = self.joint([Wave { weight, ..wave }]) {
                return Some(law);
            }
        }
        None
    }

    fn discover(&self, retry: &mut Option<Atom>) -> Option<Expr> {
        let x = self.data.x;
        let n = x.rows();
        let mut a = self.design(&[], n);
        let beta = solve(&mut a, &self.z)?;
        let err: Vec<_> = x.row_iter().zip(&self.z).map(|(r, &y)| y - dot(r, &beta[..x.cols()]) - beta[x.cols()]).collect();
        let seed = self.line(&err, 0.245)?;
        let mut one = [seed];
        let (beta, e) = self.refine(&mut one, n, 5)?;
        if norm(&e) < 1e-11 * self.size {
            return self.emit(&one, &beta);
        }
        if self.multiplier.is_none()
            && let Some((_, Some(w))) = carrier(x, &e)
        {
            *retry = Some(w);
        }
        let Some(mut second) = self.line(&e, 0.19) else {
            return if self.multiplier.is_none() { self.growth(seed, &err) } else { None };
        };
        let mut first = one[0];
        if first.axis != second.axis {
            return self.joint([first, second]).or_else(|| if self.multiplier.is_none() { self.growth(seed, &err) } else { None });
        }
        first.weight = None;
        second.weight = None;
        if let Some(law) = self.joint([first, second]) {
            return Some(law);
        }
        let radius = max_abs(&x.col(first.axis));
        for gap in [0.25, 2.8] {
            let delta = gap / radius;
            if let Some(law) = self.joint([Wave { k: first.k - delta, ..first }, Wave { k: first.k + delta, ..first }]) {
                return Some(law);
            }
        }
        if self.multiplier.is_none() { self.growth(seed, &err) } else { None }
    }
}

pub(super) fn recover(data: &Data<'_>) -> Option<Expr> {
    let x = data.x;
    if !(2..=6).contains(&x.cols()) {
        return None;
    }
    let (_, mut multiplier) = carrier(x, data.y)?;
    for _ in 0..2 {
        let z: Vec<_> = x.row_iter().zip(data.y).map(|(row, &v)| multiplier.map_or(v, |a| v * a.value(row))).collect();
        let size = norm(&z);
        if !size.is_normal() || !all_finite(&z) {
            return None;
        }
        let mut next = None;
        let block = Block { data, multiplier, z, size };
        if let Some(law) = block.discover(&mut next) {
            return Some(law);
        }
        multiplier = Some(next?);
    }
    None
}
