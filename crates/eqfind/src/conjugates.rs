use eqfind_core::check::agrees;
use eqfind_core::constants::{coefficient, constant};
use eqfind_core::expr::{add_all, mul_all};
use eqfind_core::linalg::{all_finite, axpy, dot, mean, solve_pos};
use eqfind_core::{Columns, Expr, Mat};

const DIM: usize = 8;

struct Atom {
    power: [i8; DIM],
    chart: Option<usize>,
    v: Vec<f64>,
}

impl Atom {
    fn expr(&self, c: f64) -> Expr {
        let factors = self.power.iter().enumerate().filter(|&(_, &p)| p != 0).map(|(i, &p)| Expr::sym(i).pow(&Expr::rat(p.into(), 2)));
        coefficient(c).unwrap_or_else(|| constant(c)) * mul_all(factors)
    }
}

fn dictionary(x: &Mat) -> Vec<Atom> {
    let mut atoms = Vec::new();
    let d = x.cols();
    let mut push = |power: [i8; DIM], chart| {
        let mut v = vec![1.; x.rows()];
        for (i, &p) in power.iter().enumerate().filter(|&(_, &p)| p != 0) {
            for (z, row) in v.iter_mut().zip(x.row_iter()) {
                let a = row[i];
                *z *= match p {
                    -2 => 1. / a,
                    -1 => 1. / a.sqrt(),
                    1 => a.sqrt(),
                    2 => a,
                    4 => a * a,
                    _ => unreachable!(),
                };
            }
        }
        if all_finite(&v) && dot(&v, &v) > 0. {
            atoms.push(Atom { power, chart, v });
        }
    };
    push([0; DIM], None);
    for i in 0..d {
        let mut p = [0; DIM];
        p[i] = 2;
        push(p, None);
        for j in i..d {
            let mut q = p;
            q[j] += 2;
            push(q, Some(DIM));
        }
        p[i] = 1;
        push(p, Some(DIM));
        for pole in [-2, -1] {
            p[i] = pole;
            push(p, Some(i));
            for j in 0..d {
                if j == i {
                    continue;
                }
                let mut q = p;
                q[j] = 2;
                push(q, Some(i));
                if pole == -2 {
                    for k in j + 1..d {
                        if k != i {
                            let mut product = q;
                            product[k] = 2;
                            push(product, Some(i));
                        }
                    }
                }
            }
        }
    }
    atoms
}

struct Seed {
    pair: [usize; 2],
    trend: Option<usize>,
    loss: f64,
    spread: f64,
}

fn seeds(atoms: &[Atom], y: &[f64]) -> Vec<Seed> {
    let center = mean(y);
    let yc: Vec<_> = y.iter().map(|v| v - center).collect();
    let spread = dot(&yc, &yc);
    let mut best = 0.45 * spread;
    let mut trend = None;
    let mut roots = Vec::new();
    for (j, a) in atoms.iter().enumerate().skip(1) {
        if a.power.iter().any(|e| e % 2 != 0) {
            continue;
        }
        if a.power.iter().filter(|&&e| e != 0).count() == 1 && a.power.iter().any(|&e| e > 0) {
            let mu = mean(&a.v);
            let gain = dot(&yc, &a.v).powi(2) / a.v.iter().map(|v| (v - mu).powi(2)).sum::<f64>();
            if gain > best {
                best = gain;
                trend = Some(j);
            }
        }
        if a.v.iter().all(|&v| v > 0.) {
            roots.push(j);
        }
    }
    let target = roots.len();
    let mut design = Mat::from_fn(y.len(), target + 1 + usize::from(trend.is_some()), |i, j| {
        if j < target {
            atoms[roots[j]].v[i].sqrt()
        } else if j == target {
            yc[i]
        } else {
            atoms[trend.unwrap()].v[i]
        }
    });
    let mut sums = vec![0.; design.cols()];
    for row in design.row_iter() {
        axpy(1., row, &mut sums);
    }
    for i in 0..design.rows() {
        axpy(-1. / y.len() as f64, &sums, design.row_mut(i));
    }
    let gram = design.gram();
    let mut out = Vec::new();
    for bypass in trend.into_iter().map(Some).chain([None]) {
        let mut top: Vec<Seed> = Vec::with_capacity(6);
        let g = |i, j| {
            let h = target + 1;
            gram[(i, j)] - if bypass.is_some() { gram[(i, h)] * gram[(j, h)] / gram[(h, h)] } else { 0. }
        };
        let spread = g(target, target);
        for i in 0..target {
            let a = g(i, i);
            let u = g(i, target);
            for j in 0..i {
                let b = g(j, j);
                let c = g(i, j);
                let det = a * b - c * c;
                if !(det > 1e-9 * a * b) {
                    continue;
                }
                let v = g(j, target);
                let gain = (u * u * b + v * v * a - 2. * u * v * c) / det;
                let loss = 1. - gain / spread;
                if !(loss < 0.16 && gain - (u * u / a).max(v * v / b) > 1e-4 * spread) {
                    continue;
                }
                let index = top.partition_point(|s| s.loss <= loss);
                if index < 5 {
                    top.insert(index, Seed { pair: [roots[i], roots[j]], trend: bypass, loss, spread });
                    top.truncate(5);
                }
            }
        }
        out.extend(top);
    }
    out
}

fn support(x: &Mat, atoms: &[Atom], seed: &Seed) -> [Vec<usize>; 2] {
    let [a, b] = seed.pair.map(|i| &atoms[i]);
    [a, b].map(|root| {
        atoms
            .iter()
            .enumerate()
            .filter_map(|(j, term)| {
                if term.chart.is_some_and(|p| p != root.chart.unwrap_or(DIM)) {
                    return None;
                }
                if x.cols() > 4
                    && term.power.iter().filter(|&&p| p == 2).count() == 2
                    && (0..x.cols()).any(|i| term.power[i] == 2 && a.power[i] == 0 && b.power[i] == 0)
                {
                    return None;
                }
                Some(j)
            })
            .collect()
    })
}

struct Split {
    r: f64,
    s: f64,
    p: f64,
    q: f64,
}

fn recover(x: &Mat, y: &[f64], atoms: &[Atom], seed: Seed) -> Option<Expr> {
    let [left, right] = support(x, atoms, &seed);
    let k = left.len();
    let m = k + right.len();
    let width = m + usize::from(seed.trend.is_some());
    if width * 2 > y.len() {
        return None;
    }
    let trend = |i| seed.trend.map_or(0., |j| atoms[j].v[i]);
    let start = Mat::from_fn(y.len(), width - m + 2, |i, j| if j < 2 { atoms[seed.pair[j]].v[i].sqrt() } else { trend(i) });
    let scales = solve_pos(&start.gram(), &start.tmatvec(y)).ok()?;
    let mut beta = vec![0.; width];
    beta[left.iter().position(|&i| i == seed.pair[0])?] = scales[0].powi(2);
    beta[k + right.iter().position(|&i| i == seed.pair[1])?] = scales[1].powi(2);
    if seed.trend.is_some() {
        beta[m] = scales[2];
    }
    let mut split = Vec::with_capacity(y.len());
    for (row, &v) in start.row_iter().zip(y) {
        let r = scales[0] * row[0];
        let s = scales[1] * row[1];
        let t = v - scales.get(2).copied().unwrap_or(0.) * row.get(2).copied().unwrap_or(0.);
        let first = r + (t - r - s) * r.abs() / (r.abs() + s.abs());
        split.push(Split { r: first, s: t - first, p: r * r, q: s * s });
    }
    let basis = Mat::from_fn(y.len(), m, |i, j| atoms[if j < k { left[j] } else { right[j - k] }].v[i]);
    let mut jac = Mat::zeros(y.len(), width);
    let mut rhs = vec![0.; y.len()];
    let mut damping: f64 = 1e-3;
    for iteration in 0..24 {
        for (i, &Split { r, s, p, q }) in split.iter().enumerate() {
            let d = (r * r + s * s).sqrt();
            if !(d > 0.) {
                return None;
            }
            let (u, v) = (r / d, s / d);
            let row = jac.row_mut(i);
            for (j, &a) in basis.row(i).iter().enumerate() {
                row[j] = a * if j < k { v } else { u };
            }
            if seed.trend.is_some() {
                row[m] = 2. * r * v * trend(i);
            }
            rhs[i] = v * (r * r - p) + u * (s * s - q);
        }
        let mut gram = jac.gram();
        for j in 0..width {
            gram[(j, j)] *= 1. + damping;
        }
        let step = solve_pos(&gram, &jac.tmatvec(&rhs)).ok()?;
        axpy(1., &step, &mut beta);
        damping = (0.2 * damping).max(1e-12);
        let mut loss = 0.;
        for (i, z) in split.iter_mut().enumerate() {
            let (r, s) = (z.r, z.s);
            let dt = step.get(m).copied().unwrap_or(0.) * trend(i);
            let (a, b) = basis.row(i).split_at(k);
            z.p = dot(a, &beta[..k]);
            z.q = dot(b, &beta[k..m]);
            let dr = (r * (z.p - r * r) - s * (z.q - s * s + 2. * s * dt)) / (2. * (r * r + s * s));
            z.r += dr;
            z.s -= dr + dt;
            loss += ((z.r * z.r - z.p).powi(2) + (z.s * z.s - z.q).powi(2)) / (z.r * z.r + z.s * z.s);
        }
        loss /= seed.spread;
        if !loss.is_finite() || (iteration >= 3 && loss > 0.015) || (iteration >= 7 && loss > 3e-4) || (iteration >= 12 && loss > 1e-6) {
            return None;
        }
        if loss < 1e-24 {
            let root = |indices: &[usize], c: &[f64], read: fn(&Split) -> f64| {
                let sign = split.iter().map(read).sum::<f64>().signum();
                if split.iter().any(|z| sign * read(z) < 0.) {
                    return None;
                }
                let scale = split.iter().map(|z| read(z).powi(4)).sum::<f64>();
                let terms = indices
                    .iter()
                    .zip(c)
                    .filter(|&(&j, &v)| v * v * dot(&atoms[j].v, &atoms[j].v) > 1e-14 * scale)
                    .map(|(&j, &v)| (&atoms[j], v))
                    .collect::<Vec<_>>();
                (1..=8).contains(&terms.len()).then_some(Radical { sign, terms })
            };
            let roots = [root(&left, &beta[..k], |z| z.r)?, root(&right, &beta[k..m], |z| z.s)?];
            return readout(x, y, roots, seed.trend.map(|j| (&atoms[j], beta[m])));
        }
    }
    None
}

struct Radical<'a> {
    sign: f64,
    terms: Vec<(&'a Atom, f64)>,
}

fn readout<'a>(x: &Mat, y: &[f64], mut roots: [Radical<'a>; 2], mut trend: Option<(&'a Atom, f64)>) -> Option<Expr> {
    let m = roots[0].terms.len() + roots[1].terms.len();
    let mut jac = Mat::zeros(y.len(), m + usize::from(trend.is_some()));
    let mut residual = vec![0.; y.len()];
    for _ in 0..2 {
        for (i, &v) in y.iter().enumerate() {
            let mut j = 0;
            let row = jac.row_mut(i);
            residual[i] = v;
            if let Some((h, c)) = trend {
                row[m] = h.v[i];
                residual[i] -= c * row[m];
            }
            for root in &roots {
                let p = root.terms.iter().map(|(a, c)| a.v[i] * c).sum::<f64>();
                let r = root.sign * p.sqrt();
                if !r.is_finite() {
                    return None;
                }
                residual[i] -= r;
                for (a, _) in &root.terms {
                    row[j] = if r == 0. { 0. } else { a.v[i] / (2. * r) };
                    j += 1;
                }
            }
        }
        let step = solve_pos(&jac.gram(), &jac.tmatvec(&residual)).ok()?;
        for ((_, c), inc) in roots.iter_mut().flat_map(|r| &mut r.terms).chain(trend.iter_mut()).zip(step) {
            *c += inc;
        }
    }
    let cols = Columns::new(x);
    let mut expr = trend.map_or_else(Expr::zero, |(h, c)| h.expr(c));
    for root in roots {
        let p = add_all(root.terms.into_iter().map(|(a, c)| a.expr(c)));
        if !p.has_symbols() || !cols.eval(&p).iter().all(|&v| v.is_finite() && v >= 0.) {
            return None;
        }
        expr = expr + if root.sign < 0. { -p.sqrt() } else { p.sqrt() };
    }
    agrees(&expr, &cols, y, 1e-12, 1e-13).then_some(expr)
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(2..=DIM).contains(&x.cols()) || x.rows() != y.len() || y.len() < 32 {
        return None;
    }
    let atoms = dictionary(x);
    seeds(&atoms, y).into_iter().find_map(|seed| recover(x, y, &atoms, seed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;

    fn sample(seed: u64, d: usize, law: fn(&[f64]) -> f64) -> (Mat, Vec<f64>) {
        let mut rng = Generator::new(seed);
        let mut rows = Vec::new();
        let mut y = Vec::new();
        while y.len() < 128 {
            let row = rng.uniform_vec(0.3, 6., d);
            let v = law(&row);
            if v.is_finite() {
                rows.extend(row);
                y.push(v);
            }
        }
        (Mat::from_vec(y.len(), d, rows), y)
    }

    #[test]
    fn coupled_laurent_roots_with_a_quadratic_bypass() {
        let law = |x: &[f64]| {
            let (a, b, c, d, h) = (x[0], x[1], x[2], x[3], x[4]);
            (2. * a + (a * d + 0.7 * d - 0.5 * b) / c).sqrt() + (c * (1.5 * a / b + 1.25 - 0.8 / b.sqrt())).sqrt() - 1.5 * h * h
        };
        let (x, y) = sample(0, 5, law);
        let expr = propose(&x, &y).unwrap();
        let (test, expected) = sample(71, 5, law);
        assert!(agrees(&expr, &Columns::new(&test), &expected, 1e-12, 1e-13));
    }

    #[test]
    fn shared_products_change_order_but_not_branch() {
        let law = |x: &[f64]| {
            let (a, b, c) = (x[0], x[1], x[2]);
            (2. + a * b + b).sqrt() - (1.5 + a * c + 2. * b).sqrt()
        };
        let (x, mut y) = sample(0, 3, law);
        let expr = propose(&x, &y).unwrap();
        let (test, expected) = sample(43, 3, law);
        assert!(agrees(&expr, &Columns::new(&test), &expected, 1e-12, 1e-13));
        y[37] = -y[37];
        assert!(propose(&x, &y).is_none());
    }
}
