use super::*;
use eqfind_core::linalg::lstsq_gelsy;

#[derive(Clone, Copy)]
struct Term {
    a: usize,
    b: usize,
}

fn input(x: &[f64], i: usize) -> f64 {
    x.get(i).copied().unwrap_or(1.)
}

impl Term {
    fn expr(self, pivot: usize, d: usize, c: f64) -> Expr {
        let mut factors = [self.a, self.b, pivot];
        factors.sort_unstable();
        let [a, b, k] = factors;
        let mut term = Expr::float(c);
        if a == k && a != d {
            return mul(term, Expr::raw(Node::Pow(axis(a), Expr::float(3.))));
        }
        if a == b && a != d {
            term = mul(term, axis(a).powi(2));
            if k != d {
                term = mul(term, axis(k));
            }
        } else if b == k && b != d {
            term = mul(mul(term, axis(b).powi(2)), axis(a));
        } else {
            for i in factors {
                if i != d {
                    term = mul(term, axis(i));
                }
            }
        }
        term
    }
}

pub(super) struct Column {
    kernel: Kernel,
    weight: Atom,
    values: Vec<f64>,
}

struct Design<'a> {
    matrix: Mat,
    atoms: &'a [Term],
    panel: &'a [(usize, f64)],
    numerators: &'a [Column],
}

impl Design<'_> {
    fn recover(&self, x: &Mat, pivot: usize, left: usize, right: Option<usize>, cols: &Columns, w: &Wave) -> Option<Expr> {
        let a = &self.numerators[left];
        let b = right.map(|i| &self.numerators[i]);
        let d = x.cols();
        let rhs: Vec<_> = self.panel.iter().map(|&(i, _)| a.values[i]).collect();
        let solve = |terms: &[usize]| {
            let m = Mat::from_fn(rhs.len(), terms.len() + usize::from(b.is_some()), |r, j| {
                let i = self.panel[r].0;
                if j == terms.len() { -b.unwrap().values[i] } else { self.matrix[(r, terms[j])] * input(x.row(i), pivot) }
            });
            let fit = lstsq_gelsy(&m, &rhs, Some(1e-11)).ok()?;
            (fit.rank == m.cols()).then_some(fit.x)
        };
        let coeff = solve(&(0..self.atoms.len()).collect::<Vec<_>>())?;
        let size = coeff[..self.atoms.len()].iter().fold(0.0_f64, |s, t| s.max(t.abs()));
        let active: Vec<_> = (0..self.atoms.len()).filter(|&j| coeff[j].abs() > 1e-8 * size).collect();
        if active.is_empty() || active.len() > 6 {
            return None;
        }
        let fit = solve(&active)?;
        let mut num = weighted(1., a.weight, a.kernel.expr());
        if let Some(b) = b {
            num = add(num, weighted(coefficient(fit[active.len()]), b.weight, b.kernel.expr()));
        }
        let parts: Vec<_> = active.iter().zip(fit).map(|(&j, c)| self.atoms[j].expr(pivot, d, coefficient(c))).collect();
        replay(w, cols, num, &parts)
    }

    // A single large sample shared by two columns can make their
    // projections spuriously parallel. Eliminate it first: subtracting
    // a multiple of either column cannot change rank in the quotient.
    fn parallel(a: &[f64], b: &[f64], factors: &[f64], dual: &Mat, direction: [f64; 4]) -> bool {
        let peak = (0..b.len()).max_by(|&i, &j| b[i].abs().total_cmp(&b[j].abs())).unwrap();
        let c = a[peak] / b[peak];
        let (v, size) = project(dual, a.iter().zip(b).zip(factors).map(|((&a, &b), &p)| (a - c * b) / p));
        let j = (0..4).max_by(|&i, &j| direction[i].abs().total_cmp(&direction[j].abs())).unwrap();
        let gain = v[j] / direction[j];
        (0..4).all(|k| (v[k] - gain * direction[k]).abs() <= 1e-6 * size)
    }

    fn solve(&self, x: &Mat, cols: &Columns, w: &Wave) -> Option<Expr> {
        // On the principal sheet, p D = N. Eliminate all denominator
        // coefficients at once. Sparse numerators are either zero or
        // collinear in the orthogonal complement of the denominator span.
        let n = self.panel.len();
        let dual = complement(&self.matrix)?;
        // Every pivot uses the same denominator span. Scale the four
        // tests rather than every numerator, and project the panel once.
        let pivots: Vec<_> = (0..=x.cols()).filter(|&j| j == x.cols() || !cols.col(j).contains(&0.)).collect();
        let values = Mat::from_fn(self.numerators.len(), n, |j, i| self.numerators[j].values[self.panel[i].0]);
        let sizes: Vec<_> = values.row_iter().map(|r| r.iter().map(|t| t.abs()).sum::<f64>()).collect();
        let tests = Mat::from_fn(n, 4 * pivots.len(), |i, j| dual[(i, j % 4)] / input(x.row(self.panel[i].0), pivots[j / 4]));
        let projections = values.matmul(&tests);
        let mut projected = Rays::new(self.numerators.len());
        let mut factors = Vec::with_capacity(n);
        for (k, &pivot) in pivots.iter().enumerate() {
            factors.clear();
            factors.extend(self.panel.iter().map(|&(i, _)| input(x.row(i), pivot)));
            let min = factors.iter().fold(f64::INFINITY, |s, t| s.min(t.abs()));
            let scale = self.panel.iter().zip(&factors).map(|((_, t), p)| (t * p).powi(2)).sum::<f64>().sqrt();
            projected.clear();
            for (j, row) in projections.row_iter().enumerate() {
                let v: [f64; 4] = row[4 * k..4 * k + 4].try_into().unwrap();
                let norm = v.iter().fold(0.0_f64, |m, t| m.max(t.abs()));
                if norm == 0. || !norm.is_finite() {
                    continue;
                }
                if norm * min < 1e-9 * sizes[j] && norm < 1e-9 * values.row(j).iter().zip(&factors).map(|(a, p)| (a / p).abs()).sum::<f64>() {
                    if let Some(law) = self.recover(x, pivot, j, None, cols, w) {
                        return Some(law);
                    }
                    continue;
                }
                // The added column must be resolvable at the requested
                // rank tolerance even against the constant monomial.
                let v = v.map(|t| t / norm);
                if let Some(law) = projected.join(j, v, |k, u| {
                    if values.row(j).iter().any(|t| t.abs() * 1e-11 > scale) || !Self::parallel(values.row(j), values.row(k), &factors, &dual, u) {
                        return None;
                    }
                    self.recover(x, pivot, k, Some(j), cols, w)
                }) {
                    return Some(law);
                }
            }
        }
        None
    }
}

fn replay(w: &Wave, cols: &Columns, num: Expr, parts: &[Expr]) -> Option<Expr> {
    for i in 0..parts.len() {
        let den = parts.iter().cycle().skip(i).take(parts.len()).cloned().reduce(add)?;
        let t = div(num.clone(), den);
        let phase = cols.eval(&t);
        if phase.iter().zip(&w.z).all(|(&u, &z)| (u.sin() - z).abs() < 2e-8) {
            return Some(w.render(t, Fun::Sin, 1.));
        }
    }
    None
}

pub(super) fn propose(w: &Wave, x: &Mat, cols: &Columns, numerators: &mut Vec<Column>) -> Option<Expr> {
    if w.squared || w.z.iter().filter(|z| z.abs() < 0.3).count() < x.rows() / 4 {
        return None;
    }
    let d = x.cols();
    let atoms: Vec<_> = (0..=d).flat_map(|a| (a..=d).map(move |b| Term { a, b })).collect();
    let n = atoms.len() + 5;
    let mut candidates: Vec<_> = w.z.iter().enumerate().filter(|(_, z)| (1e-5..0.5).contains(&z.abs())).map(|(i, z)| (i, z.asin())).collect();
    candidates.sort_unstable_by(|a, b| a.1.abs().total_cmp(&b.1.abs()));
    if candidates.len() < n {
        return None;
    }
    // Additional principal sheets are worthwhile only with a pile-up at
    // zero (a large denominator), or repeated visits to a turning point.
    let visits = w.z.iter().filter(|v| v.abs() > 0.97).count();
    let concentrated = candidates.iter().take_while(|r| r.1.abs() < 0.01).count() * 8 > candidates.len() || visits * 40 > w.z.len();
    let limit = if concentrated || visits >= 3 { 4 * n } else { n };
    if numerators.is_empty() {
        populate(x, cols, numerators);
    }
    let mut panels = Vec::new();
    for column in numerators.iter().filter(|a| a.weight == Atom::Unit) {
        if !concentrated && !panels.is_empty() {
            break;
        }
        // Very large coordinates can wrap to an arbitrarily small arc.
        // Equal finite-row masks share one projector.
        let valid: Vec<_> = candidates.iter().copied().filter(|&(i, _)| column.values[i].abs() < 50.).take(limit).collect();
        for panel in valid.chunks_exact(n) {
            if !panels.iter().any(|p: &Vec<_>| p == panel) {
                panels.push(panel.to_vec());
            }
        }
    }
    for panel in &panels {
        let matrix = Mat::from_fn(n, atoms.len(), |i, j| {
            let (k, p) = panel[i];
            let r = x.row(k);
            p * input(r, atoms[j].a) * input(r, atoms[j].b)
        });
        let design = Design { matrix, atoms: &atoms, panel, numerators };
        if let Some(law) = design.solve(x, cols, w) {
            return Some(law);
        }
    }
    None
}

fn populate(x: &Mat, cols: &Columns, numerators: &mut Vec<Column>) {
    let d = x.cols();
    for kernel in std::iter::once(Kernel { arg: Atom::Unit, op: None }).chain(Kernel::bank(cols)) {
        let values = cols.eval(&kernel.expr());
        if values.iter().any(|t| !t.is_finite()) {
            continue;
        }
        let base = numerators.len();
        numerators.push(Column { kernel, weight: Atom::Unit, values });
        let start = match (kernel.arg, kernel.op) {
            (Atom::Unit, None) => continue,
            (Atom::Axis(i), None) => i,
            _ => 0,
        };
        for j in start..d {
            let values = cols.col(j).iter().zip(&numerators[base].values).map(|(x, t)| t * x).collect();
            numerators.push(Column { kernel, weight: Atom::Axis(j), values });
        }
    }
}
