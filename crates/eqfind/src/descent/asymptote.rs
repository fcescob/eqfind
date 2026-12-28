use super::{Join, Op, rational};
use eqfind_core::linalg::{dot, lstsq, norm, qr_complete};
use eqfind_core::{Expr, Mat};

fn read(a: &Mat, y: &[f64], terms: &[Expr]) -> Option<Vec<(usize, Expr)>> {
    let scales = a.col_norms();
    let fit = lstsq(a, y, Some(1e-12)).ok()?;
    if fit.rank < a.cols() {
        return None;
    }
    let floor = norm(y) * 1e-8;
    let support: Vec<_> = (0..terms.len()).filter(|&j| scales[j] * fit.x[j].abs() > floor).collect();
    if support.is_empty() || support.len() > 10 {
        return None;
    }
    let small = a.select_cols(&support);
    let fit = lstsq(&small, y, Some(1e-12)).ok()?;
    if small.row_iter().zip(y).any(|(row, v)| (dot(row, &fit.x) - v).abs() > 1e-8 * (1. + v.abs())) {
        return None;
    }
    Some(support.into_iter().zip(fit.x).map(|(i, c)| (i, rational(c) * &terms[i])).collect())
}

impl Join<'_> {
    fn complete_log(&self, phase: usize, base: Expr, gain: Expr) -> Option<Expr> {
        let p = &self.pool;
        let d = self.cols.dimension();
        let a = self.cols.eval(&base);
        let b = self.cols.eval(&gain);
        let mut rows = Vec::new();
        let mut y = Vec::new();
        for (i, &t) in p.row(phase).iter().enumerate() {
            if t > 11. || b[i].abs() < 1e-5 {
                continue;
            }
            let delta = (self.y[i] - a[i]) / b[i] - t;
            let value = t.exp() * delta.exp_m1();
            if value.is_finite() {
                rows.push(i);
                y.push(value);
            }
        }
        if rows.len() < 2 * d + 6 {
            return None;
        }
        let ids: Vec<_> = p.core.iter().copied().filter(|&j| matches!(p.nodes[j].op, Op::One | Op::X(_) | Op::Pow(-1, 1) | Op::Log | Op::Pow(1, 2))).collect();
        let ids = &ids[..ids.len().min(rows.len() - 5)];
        let names = ids.iter().map(|&id| p.expr(id)).collect::<Vec<_>>();
        let design = Mat::from_fn(rows.len(), ids.len(), |i, j| p.row(ids[j])[rows[i]]);
        let coeff = read(&design, &y, &names)?;
        let correction = Expr::sum(coeff.into_iter().map(|(_, e)| e));
        let candidate = base + gain * (p.expr(phase).exp() + correction).log();
        self.accepts(&candidate).then_some(candidate)
    }

    pub(super) fn asymptote(&self) -> Option<Expr> {
        let d = self.cols.dimension();
        let p = &self.pool;
        let mut extras = None;
        for &phase in &p.core {
            if !matches!(p.nodes[phase].op, Op::Mul | Op::X(_)) {
                continue;
            }
            let growth = p.row(phase);
            let mut rows: Vec<_> = (0..self.y.len()).filter(|&i| growth[i] > 26.).collect();
            if rows.len() < 2 * d + 7 || self.y.len() - rows.len() < 2 * d + 6 {
                continue;
            }
            rows.sort_unstable_by(|&i, &j| growth[j].total_cmp(&growth[i]));
            rows.truncate(3 * d + 10);
            let target: Vec<_> = rows.iter().map(|&i| self.y[i]).collect();
            let size = norm(&target);
            if !(size > 0.) {
                continue;
            }
            let extras = extras.get_or_insert_with(|| p.extras.iter().copied().filter(|&id| matches!(p.nodes[id].op, Op::Div | Op::Mul)).collect::<Vec<_>>());
            let columns = Mat::from_fn(rows.len(), extras.len(), |i, j| p.nodes[extras[j]].v[rows[i]]);
            let lengths = columns.col_norms();
            for m in 0..=d {
                let width = d + 2 + if m == 0 { 0 } else { d };
                let design = Mat::from_fn(rows.len(), width, |i, j| {
                    let k = rows[i];
                    if j == 0 {
                        growth[k] * p.row(m)[k]
                    } else if j <= d + 1 {
                        p.row(j - 1)[k]
                    } else {
                        p.row(m)[k] * p.row(j - d - 1)[k]
                    }
                });
                let q = qr_complete(&design).0;
                let contrasts = Mat::from_fn(5, rows.len(), |i, j| q[(j, rows.len() - 1 - i)]);
                let t = contrasts.matvec(&target);
                let decode = |a: &Mat, extra: Option<usize>| {
                    let mut names = vec![p.expr(m) * p.expr(phase), Expr::one()];
                    names.extend(Expr::inputs(d));
                    if m != 0 {
                        names.extend((1..=d).map(|j| p.expr(m) * p.expr(j)));
                    }
                    names.extend(extra.map(|id| p.expr(id)));
                    let mut coeff = read(a, &target, &names)?.into_iter();
                    let (0, high) = coeff.next()? else { return None };
                    let base = Expr::sum(coeff.map(|(_, term)| term));
                    self.complete_log(phase, base, high / p.expr(phase))
                };
                if norm(&t) < 1e-9 * size {
                    if let Some(law) = decode(&design, None) {
                        return Some(law);
                    }
                    continue;
                }
                let direction = dot(&t, &t);
                let traces = contrasts.matmul(&columns);
                for (e, &id) in extras.iter().enumerate() {
                    let s: [f64; 5] = std::array::from_fn(|i| traces[(i, e)]);
                    if dot(&s, &t).powi(2) < (1. - 1e-12) * direction * dot(&s, &s) || norm(&s) < 1e-10 * lengths[e] {
                        continue;
                    }
                    let a = Mat::from_fn(rows.len(), width + 1, |i, j| if j == width { columns[(i, e)] } else { design[(i, j)] });
                    if let Some(law) = decode(&a, Some(id)) {
                        return Some(law);
                    }
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use eqfind_core::check::agrees;
    use eqfind_core::expr::parse;
    use eqfind_core::{Columns, Mat};
    use eqfind_npyrand::Generator;

    #[test]
    fn an_asymptote_identifies_the_change_of_coordinates_not_the_whole_law() {
        let panel = |seed| {
            let mut x = Mat::from_vec(128, 4, Generator::new(seed).uniform_vec(-9., 9., 512));
            for i in 0..x.rows() {
                x[(i, 1)] = x[(i, 1)].abs() + 0.3;
            }
            x
        };
        let truth = parse("1.71*x1*log(exp(x2**2)+11+x3+0.38/x1)-x2*x1+0.23*x3/(x0*x1)").unwrap();
        let x = panel(381);
        let mut y = Columns::new(&x).eval(&truth);
        let got = super::super::propose(&x, &y).unwrap();
        let fresh = Columns::new(&panel(148));
        assert!(agrees(&got, &fresh, &fresh.eval(&truth), 1e-11, 1e-11), "{got}");
        let i = x.col_iter(2).position(|v| v.abs() < 1.).unwrap();
        y[i] += 0.01;
        assert!(super::super::propose(&x, &y).is_none());
    }
}
