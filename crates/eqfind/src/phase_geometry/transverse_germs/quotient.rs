use super::{Expr, K, Letters, Section, Trace, dot, plus, size, times};

#[derive(Clone, Copy)]
struct Ratio {
    pair: (usize, usize),
    single: usize,
    invert: bool,
}

impl Ratio {
    fn trace(self, bank: &Letters) -> Trace {
        let (i, j) = self.pair;
        let p = times(bank.v[i], bank.v[j]);
        let q = bank.v[self.single];
        std::array::from_fn(|k| if self.invert { q[k] / p[k] } else { p[k] / q[k] })
    }

    fn expr(self, bank: &Letters) -> Expr {
        let (i, j) = self.pair;
        let p = bank.expr(i) * bank.expr(j);
        let q = bank.expr(self.single);
        if self.invert { q / p } else { p / q }
    }
}

// A pencil z = a + b u + c z v has two unknown directions, not one
// repeated regressor. Modulo span{1,z}, u and z v must be parallel.
// Two coordinates in that quotient give a projective hash; the other
// rows determine the coefficients and reject accidental collisions.
struct Projection {
    z: Trace,
    lo: usize,
    hi: usize,
    probe: [usize; 2],
    t: Trace,
}

const BINS: usize = 4096;

impl Projection {
    fn new(z: Trace) -> Self {
        let lo = (0..K).min_by(|&i, &j| z[i].total_cmp(&z[j])).unwrap();
        let hi = (0..K).max_by(|&i, &j| z[i].total_cmp(&z[j])).unwrap();
        let t = z.map(|v| (v - z[lo]) / (z[hi] - z[lo]));
        let mut other = (0..K).map(|k| (k * (K / 2 - 1) + K / 4) % K).filter(|&k| k != lo && k != hi);
        Self { z, lo, hi, probe: [other.next().unwrap(), other.next().unwrap()], t }
    }

    fn direction(&self, x: &Trace) -> f64 {
        let d = x[self.hi] - x[self.lo];
        let [a, b] = self.probe.map(|i| x[i] - x[self.lo] - d * self.t[i]);
        // Piecewise linear angle modulo pi, with wrap at the vertical direction.
        let s = if a.is_sign_negative() { -b } else { b } / (a.abs() + b.abs());
        (1. + s) * (BINS / 2) as f64
    }

    fn affine(&self, x: Trace) -> Option<(f64, f64)> {
        let d = x[self.hi] - x[self.lo];
        let slope = (self.z[self.hi] - self.z[self.lo]) / d;
        let offset = self.z[self.lo] - slope * x[self.lo];
        (0..K).all(|k| (self.z[k] - (offset + slope * x[k])).abs() < 5e-14).then_some((offset, slope))
    }

    fn fit(&self, u: Trace, v: Trace) -> Option<[f64; 3]> {
        let center = |x: Trace| {
            let mean = x.iter().sum::<f64>() / K as f64;
            x.map(|a| a - mean)
        };
        let z = center(self.z);
        let p = center(u);
        let q = center(v);
        let qq = dot(q, q);
        let r = plus(p, q, -dot(p, q) / qq);
        let rr = dot(r, r);
        if rr < 1e-18 * dot(p, p) {
            return None;
        }
        let b = dot(r, z) / rr;
        let c = dot(q, plus(z, p, -b)) / qq;
        let a = plus(plus(self.z, u, -b), v, -c);
        let mean = a.iter().sum::<f64>() / K as f64;
        // A null vector annihilating the denominator is not a quotient.
        if !(0..K).all(|i| (a[i] - mean).abs() / (1. - c * v[i] / self.z[i]).abs() <= 2e-13) {
            return None;
        }
        Some([mean, b, c])
    }
}

struct Entry {
    term: Ratio,
    lifted: f64,
    direction: f64,
    next: usize,
}

fn regress(
    panel: &Section,
    bank: &Letters,
    atoms: &[usize],
    products: &[((usize, usize), Trace)],
    lead: impl Fn() -> Expr,
    gain: f64,
    z: Trace,
) -> Option<Expr> {
    let proj = Projection::new(z);
    let inverse = Projection::new(z.map(f64::recip));
    let mut index = [usize::MAX; BINS];
    let mut entries = Vec::with_capacity(products.len() * atoms.len() * 2);
    for &(pair, p) in products {
        for &single in atoms {
            if single != 0 && (single == pair.0 || single == pair.1) {
                continue;
            }
            for invert in [false, true] {
                if invert && pair.1 == 0 {
                    continue;
                }
                let q = bank.v[single];
                let v = std::array::from_fn(|k| if invert { q[k] / p[k] } else { p[k] / q[k] });
                if v.iter().all(|&x| x == v[0]) {
                    continue;
                }
                let term = Ratio { pair, single, invert };
                if let Some((a, b)) = proj.affine(v)
                    && let Some(e) = panel.replay(lead() * (Expr::float(gain * a) + Expr::float(gain * b) * term.expr(bank)))
                {
                    return Some(e);
                }
                if let Some((a, b)) = inverse.affine(v)
                    && let Some(e) = panel.replay(lead() / (Expr::float(a / gain) + Expr::float(b / gain) * term.expr(bank)))
                {
                    return Some(e);
                }
                let direction = proj.direction(&v);
                let key = direction as usize & (BINS - 1);
                let next = std::mem::replace(&mut index[key], entries.len());
                entries.push(Entry { term, lifted: proj.direction(&times(z, v)), direction, next });
            }
        }
    }
    for den in &entries {
        let direction = den.lifted;
        let key = direction as usize & (BINS - 1);
        let neighbors = usize::from(direction.fract() < 0.01 || direction.fract() > 0.99);
        let adjacent = if direction.fract() < 0.5 { (key + BINS - 1) % BINS } else { (key + 1) % BINS };
        for &h in &[key, adjacent][..=neighbors] {
            let mut j = index[h];
            while let Some(num) = entries.get(j) {
                let delta = (num.direction - direction).abs();
                if (delta < 0.01 || delta > BINS as f64 - 0.01)
                    && let Some([a, b, c]) = proj.fit(num.term.trace(bank), times(z, den.term.trace(bank)))
                {
                    let top = Expr::float(gain * a) + Expr::float(gain * b) * num.term.expr(bank);
                    let bot = Expr::one() - Expr::float(c) * den.term.expr(bank);
                    if let Some(e) = panel.replay(lead() * (top / bot)) {
                        return Some(e);
                    }
                }
                j = num.next;
            }
        }
    }
    None
}

pub(super) fn recover(panel: &Section, bank: &Letters, atoms: &[usize]) -> Option<Expr> {
    let mut products = Vec::with_capacity(atoms.len() * (atoms.len() + 1) / 2);
    for (i, &a) in atoms.iter().enumerate() {
        for &b in &atoms[..=i] {
            products.push(((a, b), times(bank.v[a], bank.v[b])));
        }
    }
    // Search for a leading ray in projective coordinates. Check two
    // distant rows before spending a division on every row.
    let mut best = 0.12 * (K as f64).sqrt();
    let mut selected = None;
    for &(den, d) in &products {
        let w = times(panel.t, d);
        for &(num, ref p) in &products {
            let l = w[0] * p[K - 1];
            let r = w[K - 1] * p[0];
            if (l - r).abs() > 0.25 * (l.abs() + r.abs()) {
                continue;
            }
            let ratios: Trace = std::array::from_fn(|i| w[i] / p[i]);
            let scale = ratios.iter().sum::<f64>() / K as f64;
            let err = size(ratios.map(|x| x - scale)) / scale.abs();
            if err < best {
                best = err;
                selected = Some((num, den, scale, ratios));
            }
        }
    }
    let ((a, b), (c, d), scale, ratios) = selected?;
    let lead = || (bank.expr(a) * bank.expr(b)) / (bank.expr(c) * bank.expr(d));
    if best < 1e-13 {
        return panel.replay(Expr::float(scale) * lead());
    }
    regress(panel, bank, atoms, &products, lead, scale, ratios.map(|x| x / scale))
}
