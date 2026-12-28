//! Recover a continuous wave vector on a dictionary of phase coordinates.
//! Subtracting one observation leaves Z w = s theta + k in turns, with a
//! binary orientation per ordinate and an integer winding per row. Integer
//! contrasts that nearly cancel Z let us solve for both before regression.

use eqfind_core::{Columns, Expr, Mat, Node, check::fvu, linalg::lstsq_gelsy};
use std::f64::consts::TAU;

const DIRECTIONS: usize = 10;
const ROWS: usize = 20;
type Vector = [f64; ROWS];

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn project(v: &mut [f64], q: &[f64]) -> f64 {
    let h = dot(v, q);
    for (x, y) in v.iter_mut().zip(q) {
        *x -= h * y;
    }
    h
}

struct Relations<const N: usize> {
    u: [[f64; N]; N],
    dual: [[f64; N]; N],
    mu: [[f64; N]; N],
    norm2: [f64; N],
}

impl<const N: usize> Relations<N> {
    // LLL on [Z | lambda I]. For an integer contrast u the two blocks
    // measure the baseline left over after cancellation and the amount of
    // angular noise it amplifies. Maintain U and U^-T by elementary integer
    // operations rather than inverting the ill-conditioned contrasts.
    fn reduce(rows: &[Vector], d: usize, lambda: f64) -> Option<Self> {
        let m = rows.len();
        let mut u = [[0.; N]; N];
        let mut dual = u;
        let mut mu = u;
        let mut norm2 = [0.; N];
        let mut gs = [[0.; ROWS + DIRECTIONS]; N];
        for (i, row) in rows.iter().enumerate() {
            u[i][i] = 1.;
            dual[i][i] = 1.;
            gs[i][..d].copy_from_slice(&row[..d]);
            gs[i][d + i] = lambda;
            for j in 0..i {
                let a = dot(&gs[i][..d + i], &gs[j]) / norm2[j];
                mu[i][j] = a;
                for k in 0..d + i {
                    gs[i][k] -= a * gs[j][k];
                }
            }
            norm2[i] = dot(&gs[i][..d + i + 1], &gs[i]);
        }
        let mut i = 1;
        for _ in 0..12 * m * m {
            if i == m {
                return Some(Self { u, dual, mu, norm2 });
            }
            let p = i - 1;
            let adjacent = mu[i][p] - mu[i][p].round_ties_even();
            let width = norm2[i] + adjacent * adjacent * norm2[p];
            if !width.is_normal() {
                return None;
            }
            // Before a swap only the adjacent reduction is needed.
            let swap = width < 0.72 * norm2[p];
            let first = if swap { p } else { 0 };
            for j in (first..i).rev() {
                let a = mu[i][j].round_ties_even();
                if a == 0. {
                    continue;
                }
                mu[i][j] -= a;
                for k in 0..j {
                    mu[i][k] -= a * mu[j][k];
                }
                for k in 0..N {
                    u[i][k] -= a * u[j][k];
                    dual[j][k] += a * dual[i][k];
                }
            }
            if !swap {
                i += 1;
                continue;
            }
            let b = adjacent * norm2[p] / width;
            norm2[i] *= norm2[p] / width;
            norm2[p] = width;
            mu[i][p] = b;
            for j in 0..p {
                let old = mu[i][j];
                mu[i][j] = mu[p][j];
                mu[p][j] = old;
            }
            for row in &mut mu[i + 1..m] {
                let t = row[p] - adjacent * row[i];
                row[p] = row[i] + b * t;
                row[i] = t;
            }
            u.swap(i, p);
            dual.swap(i, p);
            i = p.max(1);
        }
        None
    }

    fn decode(&self, angles: &[f64], mut emit: impl FnMut(&[f64]) -> Option<Expr>) -> Option<Expr> {
        let m = angles.len() - 1;
        let mut v = [0u32; N];
        let mut delta = [[0u32; N]; N];
        let mut windows = [[0u64; 32]; N];
        // One machine word represents the first six sign decisions. A bit
        // survives a contrast if it cancels the rest to within a quarter
        // turn. Quantization is used only here, never to estimate a slope.
        let bits = m.min(6);
        let quant = |x: f64| ((x - x.round_ties_even()) * 4294967296.) as i32 as u32;
        for i in 0..m {
            let mut a = 0.;
            for j in 0..m {
                a += self.u[i][j] * (angles[j + 1] - angles[0]);
                delta[j][i] = quant(2. * self.u[i][j] * angles[j + 1]);
            }
            v[i] = quant(a);
            let mut bins = [0u64; 32];
            let mut phase = [0u32; 64];
            bins[0] = 1;
            for s in 1..1usize << bits {
                phase[s] = phase[s & (s - 1)].wrapping_add(delta[s.trailing_zeros() as usize][i]);
                bins[(phase[s] >> 27) as usize] |= 1 << s;
            }
            let mut mask = bins[..17].iter().fold(0, |x, y| x | y);
            for j in 0..32 {
                windows[i][(j + 8) & 31] = mask;
                mask ^= bins[j] ^ bins[(j + 17) & 31];
            }
        }
        let mut q = [0.; N];
        let mut z = [0.; N];
        let mut weight = [0.; N];
        let scale = (self.norm2[0] * self.norm2[m - 1]).sqrt();
        for i in 0..m {
            weight[i] = (scale / self.norm2[i]).clamp(0.35, 3.);
        }
        let mut upper = 0;
        for s in 0..1usize << (m - bits) {
            if s > 0 {
                let j = bits + s.trailing_zeros() as usize;
                upper ^= 1 << j;
                if upper & (1 << j) != 0 {
                    for i in 0..N {
                        v[i] = v[i].wrapping_sub(delta[j][i]);
                    }
                } else {
                    for i in 0..N {
                        v[i] = v[i].wrapping_add(delta[j][i]);
                    }
                }
            }
            let mut pass = !0u64;
            for i in 0..m {
                pass &= windows[i][(v[i] >> 27) as usize];
                if pass == 0 {
                    break;
                }
            }
            'candidate: while pass != 0 {
                let mask = upper | pass.trailing_zeros() as usize;
                pass &= pass - 1;
                let mut obs = [0.; N];
                for j in 0..m {
                    obs[j] = (if mask & (1 << j) != 0 { -angles[j + 1] } else { angles[j + 1] }) - angles[0];
                }
                // Subtract the predictions of earlier orthogonal contrasts
                // before rounding. This matters when U has nearly parallel
                // rows. The common sign is immaterial for a cosine.
                let mut loss = 0.;
                for i in 0..m {
                    let h = dot(&self.u[i][..m], &obs) - dot(&self.mu[i][..i], &z);
                    q[i] = h.round_ties_even();
                    z[i] = h - q[i];
                    loss += weight[i] * z[i] * z[i];
                    if loss > 0.235 {
                        continue 'candidate;
                    }
                }
                for i in 0..m {
                    for j in 0..m {
                        obs[j] -= self.dual[i][j] * q[i];
                    }
                }
                if let Some(e) = emit(&obs[..m]) {
                    return Some(e);
                }
            }
        }
        None
    }
}

struct Column {
    z: Vec<f64>,
    center: f64,
    scale: f64,
    expr: Expr,
}

impl Column {
    fn new(expr: Expr, mut z: Vec<f64>) -> Option<Self> {
        if z.iter().all(|v| *v == z[0]) {
            return None;
        }
        let center = z.iter().sum::<f64>() / z.len() as f64;
        for a in &mut z {
            *a -= center;
        }
        let scale = (dot(&z, &z) / z.len() as f64).sqrt();
        if !scale.is_normal() {
            return None;
        }
        for a in &mut z {
            *a /= scale;
        }
        Some(Self { z, center, scale, expr })
    }
}

struct Wave<'a> {
    x: Columns,
    y: &'a [f64],
    off: f64,
    gain: f64,
    phase: Vec<f64>,
    weight: Vec<f64>,
}

impl<'a> Wave<'a> {
    fn new(x: &'a Mat, y: &'a [f64]) -> Option<Self> {
        let n = y.len();
        let lo = y.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let off = lo.midpoint(hi);
        let gain = hi - off;
        if !gain.is_normal() {
            return None;
        }
        // A folded wave typically has half its rows near the extrema.
        // If too few are there, the envelope estimate is unreliable.
        let central = y.iter().filter(|&&t| (t - off).abs() <= gain * std::f64::consts::FRAC_1_SQRT_2).count();
        if central as f64 > n as f64 / 2. + 2. * (n as f64).sqrt() {
            return None;
        }
        let mut phase = Vec::with_capacity(n);
        let mut weight = Vec::with_capacity(n);
        for &t in y {
            let v = ((t - off) / gain).clamp(-1., 1.);
            phase.push(v.acos() / TAU);
            weight.push((1. - v * v).powi(2).recip());
        }
        Some(Self { x: Columns::new(x), y, off, gain, phase, weight })
    }

    fn search(&self, cols: &[&Column], pool: &mut [(f64, usize)]) -> Option<Expr> {
        let d = cols.len();
        // A word of orientation masks covers six rows; additional
        // contrasts cost exponentially more as the dimension rises.
        let m = (2 * d + 2).clamp(6, ROWS);
        // Short baselines limit winding counts. Favour the steep part
        // of the wave where the inverse amplifies endpoint errors least.
        for (score, i) in &mut *pool {
            *score = cols.iter().map(|col| col.z[*i].powi(2)).sum::<f64>() * self.weight[*i];
        }
        pool.select_nth_unstable_by_key(m, |v| v.0.to_bits());
        let pool = &mut pool[..=m];
        let origin = pool.iter().enumerate().min_by_key(|(_, p)| p.0.to_bits())?.0;
        pool.swap(origin, 0);
        let mut angles = [0.; ROWS + 1];
        let mut data = [[0.; ROWS]; ROWS];
        let first = pool[0].1;
        angles[0] = self.phase[first];
        for i in 0..m {
            let a = pool[i + 1].1;
            angles[i + 1] = self.phase[a];
            for j in 0..d {
                data[i][j] = cols[j].z[a] - cols[j].z[first];
            }
        }
        // QR on the physical directions, for testing decoded lifts and
        // mapping successful ones back into coefficients.
        let mut qr = [[0.; ROWS]; DIRECTIONS];
        let mut r = [[0.; DIRECTIONS]; DIRECTIONS];
        for j in 0..d {
            for i in 0..m {
                qr[j][i] = data[i][j];
            }
            let (before, current) = qr.split_at_mut(j);
            for (k, q) in before.iter().enumerate() {
                r[j][k] = project(&mut current[0][..m], q);
            }
            let norm = dot(&qr[j][..m], &qr[j]).sqrt();
            if !(norm > 1e-14) {
                return None;
            }
            r[j][j] = 1. / norm;
            for t in &mut qr[j][..m] {
                *t /= norm;
            }
        }
        // Extrema of a mixed clock approach the envelope as n^-2.
        // Use the corresponding angular uncertainty relative to a long
        // baseline; this balances the two blocks of the contrast metric.
        let lambda = 0.012 / (self.y.len() as f64).powi(2);
        let emit = |target: &[f64]| {
            let mut residual = [0.; ROWS];
            residual[..m].copy_from_slice(target);
            let mut beta = [0.; ROWS];
            for j in 0..d {
                beta[j] = project(&mut residual[..m], &qr[j]);
            }
            // The nearest crest is typically O(1/n) radians away, hence
            // O(1/n²) in the ordinate. Allow the tails of that spacing
            // distribution; the forward fit still has to explain every row.
            if dot(&residual[..m], &residual) > m as f64 * (16. / (self.y.len() as f64).powi(2)).powi(2) {
                return None;
            }
            beta[d] = angles[0];
            for j in (0..d).rev() {
                beta[j] *= r[j][j];
                for k in 0..j {
                    beta[k] -= r[j][k] * beta[j];
                }
                beta[d] -= cols[j].z[first] * beta[j];
            }
            self.fit(cols, beta, pool)
        };
        // The many sparse spans need only a single word of orientations.
        if m <= 6 {
            Relations::<6>::reduce(&data[..m], d, lambda)?.decode(&angles[..=m], emit)
        } else {
            Relations::<ROWS>::reduce(&data[..m], d, lambda)?.decode(&angles[..=m], emit)
        }
    }

    // Refine all slopes, the phase origin and both envelope parameters in
    // measurement space. First remove the small endpoint bias on the pilot:
    // the same bias extrapolated to a long baseline can span many periods.
    fn fit(&self, cols: &[&Column], mut beta: Vector, pool: &[(f64, usize)]) -> Option<Expr> {
        let d = cols.len();
        for b in &mut beta[..=d] {
            *b *= TAU;
        }
        beta[d + 2] = 1.;
        let n = self.y.len();
        let p = d + 3;
        let mut best = f64::INFINITY;
        let mut output = beta;
        for pilot in [true, false] {
            let m = if pilot { pool.len() } else { n };
            let mut a = Mat::zeros(m, p);
            let mut rhs = vec![0.; m];
            for _ in 0..if pilot { 3 } else { 7 } {
                let mut error = 0.;
                let mut scale = [0f64; ROWS];
                for h in 0..m {
                    let i = if pilot { pool[h].1 } else { h };
                    let arg = beta[d] + (0..d).map(|j| cols[j].z[i] * beta[j]).sum::<f64>();
                    let (s, c) = arg.sin_cos();
                    let amp = beta[d + 2];
                    let err = (self.y[i] - self.off) / self.gain - beta[d + 1] - amp * c;
                    error += err * err;
                    if error > 0.05 {
                        return None;
                    }
                    rhs[h] = err;
                    for j in 0..d {
                        a[(h, j)] = -s * amp * cols[j].z[i];
                    }
                    a[(h, d)] = -s * amp;
                    a[(h, d + 1)] = 1.;
                    a[(h, d + 2)] = c;
                    for j in 0..p {
                        scale[j] = scale[j].max(a[(h, j)].abs());
                    }
                }
                if !pilot {
                    if error >= best {
                        break;
                    }
                    best = error;
                    output = beta;
                }
                if scale[..p].iter().any(|v| !v.is_normal()) {
                    return None;
                }
                for h in 0..m {
                    for j in 0..p {
                        a[(h, j)] /= scale[j];
                    }
                }
                let fit = lstsq_gelsy(&a, &rhs, Some(1e-11)).ok()?;
                if fit.rank != p {
                    return None;
                }
                for j in 0..p {
                    beta[j] += fit.x[j] / scale[j];
                }
            }
        }
        if best / n as f64 > 1e-17 {
            return None;
        }
        let mut sum = Expr::zero();
        let mut offset = output[d];
        for (j, col) in cols.iter().enumerate() {
            if output[j].abs() > 1e-11 {
                let rate = output[j] / col.scale;
                // Keep the subtraction explicit if folding a large input
                // origin into the phase would cost significant angle bits.
                let origin = rate * col.center;
                sum = sum + if origin.abs() * f64::EPSILON > 1e-10 {
                    // The ordinary multiplication builder distributes
                    // constants over sums, undoing the centering.
                    let centered = &col.expr - Expr::float(col.center);
                    Expr::raw(Node::Mul(Box::new([Expr::float(rate), centered])))
                } else {
                    offset -= origin;
                    Expr::float(rate) * &col.expr
                };
            }
        }
        let phase = sum + Expr::float(offset % TAU);
        let law = Expr::float(self.off + self.gain * output[d + 1]) + Expr::float(output[d + 2] * self.gain) * phase.cos();
        (fvu(&self.x.eval(&law), self.y)? < 1e-17).then_some(law)
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if y.len() < 32 || x.rows() != y.len() {
        return None;
    }
    let wave = Wave::new(x, y)?;
    let mut pool: Vec<_> = wave.weight.iter().enumerate().filter(|(_, s)| s.is_finite()).map(|(i, &s)| (s, i)).collect();
    if pool.len() <= ROWS {
        return None;
    }
    // Keep the work per subspace independent of the full table size.
    const PILOT: usize = 64;
    if pool.len() > PILOT {
        pool.select_nth_unstable_by_key(PILOT, |p| p.0.to_bits());
        pool.truncate(PILOT);
    }
    let mut search = |span: &[&Column]| wave.search(span, &mut pool);
    let mut bank: Vec<_> = (0..x.cols()).filter_map(|j| Column::new(Expr::sym(j), wave.x.col(j).to_vec())).collect();
    let d = bank.len();
    if d == 0 {
        return None;
    }
    if d <= DIRECTIONS && let Some(law) = search(&bank.iter().collect::<Vec<_>>()) {
        return Some(law);
    }

    // Add complete layers, never a prefix selected by input order. Dense
    // spans allow unused axes; sparse spans mix arbitrary dictionary atoms.
    const MAX_ATOMS: usize = 96;
    let coordinate = |expr: Expr| {
        let z = wave.x.eval(&expr);
        Column::new(expr, z)
    };
    if d + d * (d + 1) / 2 <= MAX_ATOMS {
        for j in 0..d {
            for k in 0..=j {
                let expr = &bank[j].expr * &bank[k].expr;
                bank.extend(coordinate(expr));
            }
        }
        if bank.len() > d.max(2) && bank.len() <= DIRECTIONS && let Some(law) = search(&bank.iter().collect::<Vec<_>>()) {
            return Some(law);
        }
    }
    const UNARY: [fn(&Expr) -> Expr; 8] =
        [|a| a.powi(3), Expr::recip, Expr::sin, Expr::cos, Expr::tan, Expr::exp, |a| a.abs().log(), |a| a.abs().sqrt()];
    if bank.len() + UNARY.len() * d <= MAX_ATOMS {
        for j in 0..d {
            let atoms = UNARY.map(|f| f(&bank[j].expr));
            bank.extend(atoms.into_iter().filter_map(coordinate));
        }
    }
    if bank.len() + d * (d - 1) <= MAX_ATOMS {
        for j in 0..d {
            for k in 0..d {
                if j != k {
                    let expr = &bank[j].expr / &bank[k].expr;
                    bank.extend(coordinate(expr));
                }
            }
        }
    }
    for a in bank.iter().skip(usize::from(d == 1)) {
        if let Some(law) = search(&[a]) {
            return Some(law);
        }
    }
    if bank.len() <= MAX_ATOMS {
        for (j, a) in bank.iter().enumerate().skip(if d == 2 { 2 } else { 1 }) {
            for b in &bank[..j] {
                if let Some(law) = search(&[a, b]) {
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
    use eqfind_core::values;

    #[test]
    fn distant_origin_and_mixed_units() {
        let mut seed = 0x3dcc_1f29_a89b_35b7u64;
        let mut sample = |n| {
            Mat::from_fn(n, 5, |_, j| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let v = seed as f64 / u64::MAX as f64;
                match j {
                    1 => 1e10 + v,
                    2 => 1.,
                    4 => 1e-5 * (1. + v),
                    _ => v,
                }
            })
        };
        let response = |x: &Mat| {
            x.row_iter()
                .map(|r| 8.13 - 0.79 * (347.6 * (r[1] - 1e10) - 53.8 * r[4].ln() + 1.91).sin())
                .collect::<Vec<_>>()
        };
        let train = sample(320);
        let held = sample(73);
        let law = propose(&train, &response(&train)).unwrap();
        assert!(fvu(&values(&law, &held), &response(&held)).unwrap() < 1e-17);
    }
}
