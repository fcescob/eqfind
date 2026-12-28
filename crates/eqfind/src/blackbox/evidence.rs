use super::{Scale, div, fun, mul, shift, sum};
use eqfind_core::check::predict;
use eqfind_core::linalg::{all_finite, dot, eigh, max_abs};
use eqfind_core::{Columns, Expr, Fun, Mat, Node};
use eqfind_npyrand::Generator;

#[derive(Clone, Copy)]
enum Shape {
    Linear,
    Power(i128, i128),
    Saturating,
    Log,
}

impl Shape {
    fn value(self, t: f64) -> f64 {
        match self {
            Self::Linear => t,
            Self::Power(p, q) => t.abs().powf(p as f64 / q as f64).copysign(t),
            Self::Saturating => t / (1. + 8. * t.abs()),
            Self::Log => (40. * t.abs()).ln_1p().copysign(t),
        }
    }

    fn emit(self, t: Expr) -> Expr {
        let c = Expr::float;
        let a = || fun(Fun::Abs, t.clone());
        let sign = || fun(Fun::Sign, t.clone());
        match self {
            Self::Linear => t,
            Self::Power(p, q) => mul(sign(), Expr::raw(Node::Pow(a(), Expr::rat(p, q)))),
            Self::Saturating => div(t.clone(), shift(mul(a(), c(8.)), 1.)),
            Self::Log => mul(sign(), fun(Fun::Log, shift(mul(a(), c(40.)), 1.))),
        }
    }
}

struct Component {
    shape: Shape,
    log_mass: f64,
    intercept: f64,
    slopes: Vec<f64>,
}

fn estimate(x: &Mat, y: &[f64], shape: Shape) -> Option<Component> {
    let (n, d) = x.shape();
    let mut z = x.map(|t| shape.value(t));
    let mut stats = Vec::with_capacity(d);
    for j in 0..d {
        let loc = z.col_iter(j).sum::<f64>() / n as f64;
        let length = (z.col_iter(j).map(|t| (t - loc).powi(2)).sum::<f64>() / n as f64).sqrt();
        let scale = if length > 1e-12 { 1. / length } else { 0. };
        for i in 0..n {
            z[(i, j)] = (z[(i, j)] - loc) * scale;
        }
        stats.push((loc, scale));
    }
    let (mut variance, axes) = eigh(&z.gram()).ok()?;
    for v in &mut variance {
        *v = v.max(0.);
    }
    let rhs = axes.tmatvec(&z.tmatvec(y));
    let total = dot(y, y);
    const RIDGES: [f64; 7] = [0.25, 1., 3., 9., 27., 81., 243.];
    let mut scores = [0.; RIDGES.len()];
    for (s, ridge) in scores.iter_mut().zip(RIDGES) {
        let mut rss = total;
        let mut logdet = 0.;
        for (&v, &b) in variance.iter().zip(&rhs) {
            rss -= b * b / (ridge + v);
            logdet += (v / ridge).ln_1p();
        }
        if !(rss > 0.) {
            return None;
        }
        *s = -0.5 * ((n - 1) as f64 * rss.ln() + logdet);
    }
    let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let probs = scores.map(|t| (t - peak).exp());
    let mass = probs.iter().sum::<f64>();
    let mut beta = rhs;
    for (b, &v) in beta.iter_mut().zip(&variance) {
        *b *= probs.iter().zip(RIDGES).map(|(w, r)| w / (v + r)).sum::<f64>() / mass;
    }
    let mut slopes = axes.matvec(&beta);
    let mut intercept = 0.;
    for (s, (loc, scale)) in slopes.iter_mut().zip(stats) {
        *s *= scale;
        intercept -= *s * loc;
    }
    Some(Component { shape, log_mass: peak + mass.ln(), intercept, slopes })
}

fn model(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (target, values) = Scale::fit(y.to_vec());
    if target.sd == 0. {
        return Some(Expr::float(y[0]));
    }
    let units: Vec<_> = (0..x.cols()).map(|j| x.col_iter(j).map(f64::abs).fold(0., f64::max)).collect();
    let normalized = Mat::from_fn(x.rows(), x.cols(), |i, j| if units[j] == 0. { 0. } else { x[(i, j)] / units[j] });
    use Shape::*;
    let mut components: Vec<_> =
        [Linear, Power(1, 2), Power(1, 3), Log, Power(3, 2), Power(2, 1), Saturating].into_iter().filter_map(|s| estimate(&normalized, &values, s)).collect();
    components.sort_by(|a, b| b.log_mass.total_cmp(&a.log_mass));
    components.truncate(2);
    let peak = components.first()?.log_mass;
    let mass = components.iter().map(|s| (s.log_mass - peak).exp()).sum::<f64>();
    let mut offset = target.center;
    let mut terms = Vec::new();
    for component in components {
        let w = target.sd * (component.log_mass - peak).exp() / mass;
        offset += w * component.intercept;
        for (j, &s) in component.slopes.iter().enumerate() {
            if w * s == 0. {
                continue;
            }
            let x = Expr::sym(j);
            let denom = shift(mul(Expr::float(1e-40), fun(Fun::Abs, x.clone())), units[j]);
            let z = component.shape.emit(div(x, denom));
            terms.push(mul(Expr::float(w * s), z));
        }
    }
    if terms.is_empty() {
        return Some(Expr::float(target.restore(offset)));
    }
    let z = if terms.len() == 1 { terms.pop()? } else { Expr::raw(Node::Add(terms.into_boxed_slice())) };
    Some(target.bounded(sum(Expr::float(offset), z)))
}

pub(crate) fn fit(x: &Mat, y: &[f64]) -> Option<(Expr, Vec<f64>)> {
    let (n, d) = x.shape();
    if !(16..=128).contains(&n)
        || d > 32
        || !(1e-60..=1e60).contains(&max_abs(y))
        || x.as_slice().iter().any(|t| *t != 0. && !(1e-60..=1e60).contains(&t.abs()))
    {
        return None;
    }
    let order = Generator::new(7823).permutation(n);
    let mut oof = vec![0.; n];
    for k in 0..4 {
        let (start, end) = (n * k / 4, n * (k + 1) / 4);
        let build: Vec<_> = order[..start].iter().chain(&order[end..]).copied().collect();
        let law = model(&x.select_rows(&build), &build.iter().map(|&i| y[i]).collect::<Vec<_>>())?;
        let ids = &order[start..end];
        let pred = predict(&law, &Columns::new(&x.select_rows(ids)))?;
        for (&i, p) in ids.iter().zip(pred) {
            oof[i] = p;
        }
    }
    let law = model(x, y)?;
    if law.has_special() || !all_finite(&oof) {
        return None;
    }
    Some((law, oof))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::{check::fvu, values};

    #[test]
    fn posterior_survives_redundant_coordinates_and_unit_changes() {
        let mut rng = Generator::new(492);
        let mut panel = Mat::from_vec(179, 6, rng.uniform_vec(0.001, 4., 179 * 6));
        for r in panel.as_mut_slice().as_chunks_mut::<6>().0 {
            r[4] = r[0] * 1e-15;
            r[5] = 0.;
        }
        let law = |r: &[f64]| 0.5 * r[0].sqrt() + r[1].sqrt() - 1.6 * r[2].sqrt();
        let x = panel.slice_rows(0, 39);
        let y = x.row_iter().map(|r| law(r) + 0.04 * rng.standard_normal()).collect::<Vec<_>>();
        let (expr, pred) = fit(&x, &y).unwrap();
        assert!(fvu(&pred, &y).unwrap() < 0.035);
        let test = panel.slice_rows(39, 179);
        let goal = test.row_iter().map(law).collect::<Vec<_>>();
        assert!(fvu(&values(&expr, &test), &goal).unwrap() < 0.035);
        assert!(expr.eval_at(&[f64::MAX; 6]).is_finite());
    }
}
