use super::{Columns, Expr, Mat, all_finite, dot, fvu, max_abs, predict, solve};
use eqfind_core::constants::constant;
use eqfind_core::linalg::qr_complete;

const N: usize = 48;
const K: usize = 6;
type Trace = [f64; K];
type Word = [u16; 3];

#[derive(Clone, Copy)]
struct Pole {
    axis: u16,
    offset: u16,
}

struct Atom {
    values: [f64; N],
    expr: Expr,
}

struct Line {
    word: Word,
    trace: Trace,
    length: f64,
}

struct Mesh<'a> {
    y: &'a [f64],
    cols: Columns,
    nuisance: Vec<Expr>,
    atoms: Vec<Atom>,
    contrasts: Mat,
    bank: Vec<Line>,
    scale: f64,
    eps: f64,
}

impl<'a> Mesh<'a> {
    fn new(x: &Mat, y: &'a [f64]) -> Option<Self> {
        let cols = Columns::new(x);
        let mut nuisance = vec![0];
        let mut atoms = vec![Atom { values: [1.; N], expr: Expr::one() }];
        let mut poles = Vec::new();
        for j in 0..x.cols() {
            let axis = Expr::sym(j);
            let u = cols.col(j);
            let v: [f64; N] = u[..N].try_into().ok()?;
            let abs = if u.iter().all(|&t| t > 0.) {
                axis.clone()
            } else if u.iter().all(|&t| t < 0.) {
                -&axis
            } else {
                axis.abs()
            };
            let root = abs.sqrt();
            let log = axis.abs().log();
            let sin = axis.sin();
            let cos = axis.cos();
            let axis_id = atoms.len() as u16;
            for (kind, (expr, values)) in
                [(axis.clone(), v), (root.clone(), v.map(|t| t.abs().sqrt())), (log, v.map(|t| t.abs().ln())), (sin, v.map(f64::sin)), (cos, v.map(f64::cos))]
                    .into_iter()
                    .enumerate()
            {
                if !all_finite(&values) || (kind == 2 && u.contains(&0.)) {
                    continue;
                }
                let id = atoms.len();
                if kind < 3 {
                    nuisance.push(id);
                }
                atoms.push(Atom { values, expr: expr.clone() });
                if kind == 0 {
                    atoms.push(Atom { values: values.map(|t| t * t), expr: expr.powi(2) });
                }
                if !values.contains(&0.) {
                    let inv = values.map(f64::recip);
                    atoms.push(Atom { values: inv, expr: expr.powi(-1) });
                    if kind != 1 {
                        atoms.push(Atom { values: inv.map(|t| t * t), expr: expr.powi(-2) });
                    }
                    if kind != 0 {
                        for offset in id..=id + 1 {
                            poles.push(Pole { axis: axis_id, offset: offset as u16 });
                        }
                    }
                }
            }
        }
        let size = nuisance.len();
        let mut h = Mat::zeros(N, size);
        for (j, &idx) in nuisance.iter().enumerate() {
            h.set_col(j, &atoms[idx].values);
        }
        let q = qr_complete(&h).0;
        let contrasts = Mat::from_fn(K, N, |i, j| q[(j, size + i)]);
        let scale = max_abs(&y[..N]);
        let nuisance = nuisance.into_iter().map(|i| atoms[i].expr.clone()).collect();
        let mut mesh = Self { y, cols, nuisance, atoms, contrasts, bank: vec![], scale, eps: scale * 2e-14 };
        if max_abs(&mesh.sketch(&y[..N])) <= mesh.eps {
            return None;
        }
        mesh.populate(poles);
        Some(mesh)
    }

    fn sketch(&self, v: &[f64]) -> Trace {
        std::array::from_fn(|i| dot(self.contrasts.row(i), v))
    }

    fn insert(&mut self, word: Word, v: &[f64]) {
        let trace = self.sketch(v);
        let length = max_abs(&trace);
        if length > self.eps && length < 32. * self.scale && all_finite(&trace) {
            self.bank.push(Line { word, trace, length });
        }
    }

    fn populate(&mut self, poles: Vec<Pole>) {
        let n = self.atoms.len();
        for a in 1..n {
            for b in 0..=a {
                let ab: [f64; N] = std::array::from_fn(|i| self.atoms[a].values[i] * self.atoms[b].values[i]);
                for c in 0..=b {
                    let v: [f64; N] = std::array::from_fn(|i| ab[i] * self.atoms[c].values[i]);
                    self.insert([a as u16, b as u16, c as u16], &v);
                }
            }
        }
        for Pole { axis, offset } in poles {
            for sign in [1, -1] {
                let (x, f) = (&self.atoms[axis as usize], &self.atoms[offset as usize]);
                let t: [f64; N] = std::array::from_fn(|i| (x.values[i] + sign as f64 * f.values[i]).recip());
                if !all_finite(&t) {
                    continue;
                }
                let arg = &x.expr + &(sign * &f.expr);
                for power in [1, 2] {
                    let id = self.atoms.len() as u16;
                    let values = if power == 1 { t } else { t.map(|z| z * z) };
                    self.atoms.push(Atom { values, expr: arg.powi(-power) });
                    for j in 0..n {
                        let v: [f64; N] = std::array::from_fn(|i| values[i] * self.atoms[j].values[i]);
                        self.insert([id, j as u16, 0], &v);
                    }
                }
            }
        }
        self.bank.sort_unstable_by(|a, b| a.length.total_cmp(&b.length));
    }

    fn read(&self, terms: &[(i64, Word)]) -> Option<Expr> {
        let sum = Expr::sum(terms.iter().map(|(s, word)| {
            let product = Expr::product(word.iter().filter(|&&id| id != 0).map(|&id| self.atoms[id as usize].expr.clone()));
            *s * product
        }));
        let good = |v: &[f64]| fvu(v, self.y).is_some_and(|e| e < 1e-23) && v.iter().zip(self.y).all(|(p, t)| (p - t).abs() <= 1e-11 * (1. + t.abs()));
        let mut rhs = predict(&sum, &self.cols)?;
        if good(&rhs) {
            return Some(sum);
        }
        for (v, t) in rhs.iter_mut().zip(self.y) {
            *v = t - *v;
        }
        let mut basis: Vec<_> = (0..self.nuisance.len()).collect();
        for _ in 0..3 {
            let mut design = Mat::zeros(self.y.len(), basis.len());
            for (i, &j) in basis.iter().enumerate() {
                design.set_col(i, &predict(&self.nuisance[j], &self.cols)?);
            }
            let scales = design.col_norms();
            let beta = solve(&mut design, &rhs)?;
            let terms = beta.iter().zip(&basis).filter_map(|(&v, &k)| {
                let c = if (v - v.round()).abs() < 1e-5 { v.round() } else { v };
                (c != 0.).then(|| constant(c) * &self.nuisance[k])
            });
            let law = &sum + &Expr::sum(terms);
            if predict(&law, &self.cols).is_some_and(|v| good(&v)) {
                return Some(law);
            }
            let limit = 1e-8 * self.scale * (rhs.len() as f64).sqrt();
            let old = basis.len();
            basis = basis.into_iter().zip(beta.iter().zip(&scales)).filter_map(|(j, (v, w))| ((v * w).abs() > limit).then_some(j)).collect();
            if basis.is_empty() || basis.len() == old {
                break;
            }
        }
        None
    }

    fn find(&self, target: Trace, lead: Option<(i64, Word)>) -> Option<Expr> {
        let axis = (0..K).max_by(|&i, &j| target[i].abs().total_cmp(&target[j].abs()))?;
        let peak = target[axis].abs();
        if peak <= self.eps {
            return None;
        }
        let mut attempts = 0;
        for a in self.bank.iter().rev().take_while(|a| a.length >= 0.5 * peak - self.eps) {
            if a.trace[axis].abs() < 0.5 * peak - self.eps {
                continue;
            }
            let s = if a.trace[axis].is_sign_negative() == target[axis].is_sign_negative() { 1 } else { -1 };
            let residual: Trace = std::array::from_fn(|i| target[i] - s as f64 * a.trace[i]);
            let seek = max_abs(&residual);
            let prefix = [lead.unwrap_or((0, [0; 3])), (s, a.word)];
            let start = usize::from(lead.is_none());
            if seek <= self.eps {
                if let Some(law) = self.read(&prefix[start..]) {
                    return Some(law);
                }
                continue;
            }
            let at = self.bank.partition_point(|b| b.length < seek - self.eps);
            for b in self.bank[at..].iter().take_while(|b| b.length <= seek + self.eps) {
                for sign in [1, -1] {
                    if residual.iter().zip(b.trace).all(|(v, u)| (v - sign as f64 * u).abs() <= self.eps) {
                        let all = [prefix[0], prefix[1], (sign, b.word)];
                        if let Some(law) = self.read(&all[start..]) {
                            return Some(law);
                        }
                        attempts += 1;
                        if attempts == 12 {
                            return None;
                        }
                    }
                }
            }
        }
        None
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(1..=4).contains(&x.cols()) || y.len() < 2 * N || max_abs(y) > 1e30 {
        return None;
    }
    let mesh = Mesh::new(x, y)?;
    let target = mesh.sketch(&y[..N]);
    if let Some(e) = mesh.find(target, None) {
        return Some(e);
    }
    let mut best = 0.02 * dot(&target, &target);
    let mut lead = None;
    for a in &mesh.bank {
        let s = if dot(&a.trace, &target) >= 0. { 1 } else { -1 };
        let residual: Trace = std::array::from_fn(|i| target[i] - s as f64 * a.trace[i]);
        let e = dot(&residual, &residual);
        if e < best {
            best = e;
            lead = Some((residual, (s, a.word)));
        }
    }
    let (residual, first) = lead?;
    mesh.find(residual, Some(first))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    #[test]
    fn cancellation_survives_reordering_and_a_change_of_scale() {
        let draw = |seed, lo, hi| Mat::from_vec(240, 3, Generator::new(seed).uniform_vec(lo, hi, 720));
        let x = draw(24171, 16., 40.);
        let outside = Columns::new(&draw(841, 0.1, 0.97));
        for source in ["x2*log(x0)/x1**2 - x0*x2 + 0.75*sqrt(x1)", "x2*x1**2*sqrt(x0) + x2*x1**2 - x1/x2", "x1 - x2 + log(x0)/x1 - 1/(x1*(x2+sin(x2))**2)"] {
            let f = parse(source).unwrap();
            let mut y = Columns::new(&x).eval(&f);
            let law = propose(&x, &y).unwrap_or_else(|| panic!("lost {f}"));
            let err = fvu(&outside.eval(&law), &outside.eval(&f)).unwrap();
            assert!(err < 1e-18, "{law}: {err}");
            y[183] *= 1.03;
            assert!(propose(&x, &y).is_none());
        }
    }
}
