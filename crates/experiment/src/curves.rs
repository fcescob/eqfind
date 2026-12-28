use eqfind_core::Expr;
use eqfind_core::linalg::{Mat, all_finite, max_abs, mean, median, norm};
use eqfind_native::libm::np_tanh;

use crate::Failure;
use crate::lapack::right_singular_vectors;
use crate::panel::{Panel, Reading};
use crate::support::{
    Layout, argsort, cheb2poly, chebroots, chebvander, divide, divided, linear, ls, max_first, miss, number, scale, slice_max, slice_min, span, sparse,
};

struct Stencil {
    ix: Vec<[usize; 5]>,
    weights: Vec<[f64; 5]>,
}

fn stencil(z: &[f64]) -> Option<Stencil> {
    let order = argsort(z);
    let mut out = Stencil { ix: Vec::new(), weights: Vec::new() };
    for window in order.windows(5) {
        let ix: [usize; 5] = [window[0], window[1], window[2], window[3], window[4]];
        let a = ix.map(|i| z[i]);
        if (0..4).all(|i| a[i + 1] != a[i]) {
            let span = a[4] - a[0];
            let a = a.map(|v| (v - a[0]) / span);
            let mut c = [0.; 5];
            for p in 0..5 {
                let mut product = if p == 0 { 1. } else { a[p] - a[0] };
                for q in 1..5 {
                    product *= if p == q { 1. } else { a[p] - a[q] };
                }
                c[p] = 1. / product;
            }
            let size = unit(&c);
            out.ix.push(ix);
            out.weights.push(c.map(|v| v / size));
        }
    }
    (out.ix.len() >= z.len() / 2).then_some(out)
}

fn unit(c: &[f64; 5]) -> f64 {
    let mut sum = c[0] * c[0];
    for v in &c[1..] {
        sum += v * v;
    }
    sum.sqrt()
}

pub(crate) fn curves(panel: &mut Panel, f: &Reading) -> Result<(), Failure> {
    let t = &f.t;
    let count = 32.min(t.len() / 5);
    let mut ids: Vec<usize> = vec![0];
    for i in panel.anchors(t, false)?.into_iter().chain(1..panel.simple) {
        if !ids.contains(&i) {
            ids.push(i);
        }
    }
    ids.truncate(count);
    let a = panel.select(&ids);
    let a = divided(&a, &scale(&a, Layout::Columns));
    let width = ids.len();
    let mut selections: Vec<(f64, usize, usize)> = Vec::new();
    for k in 1..panel.linear {
        let Some(stencil) = stencil(&panel.a[k]) else { continue };
        let coordinate = panel.terms[k].as_sym();
        let windows = stencil.ix.len();
        let root = (windows as f64).sqrt();
        for j in 0..panel.simple {
            let foreign = j == 0 || !panel.terms[j].free_symbols().iter().all(|s| Some(*s) == coordinate);
            let carrier = &panel.a[j];
            if !foreign || carrier.contains(&0.) {
                continue;
            }
            let mut c = stencil.weights.clone();
            for (c, ix) in c.iter_mut().zip(&stencil.ix) {
                for (v, &i) in c.iter_mut().zip(ix) {
                    *v /= carrier[i];
                }
                let size = unit(c);
                c.iter_mut().for_each(|v| *v /= size);
            }
            if !c.iter().all(|c| all_finite(c)) {
                continue;
            }
            let b: Vec<f64> = c
                .iter()
                .zip(&stencil.ix)
                .map(|(c, ix)| {
                    let mut sum = c[0] * t[ix[0]];
                    for p in 1..5 {
                        sum += c[p] * t[ix[p]];
                    }
                    sum
                })
                .collect();
            let mut m = Mat::zeros(windows, width);
            for (row, (c, ix)) in c.iter().zip(&stencil.ix).enumerate() {
                let out = m.row_mut(row);
                for (&weight, &i) in c.iter().zip(ix) {
                    for (o, &sample) in out.iter_mut().zip(a.row(i)) {
                        *o = weight.mul_add(sample, *o);
                    }
                }
            }
            let residual = |q: &[f64]| -> Vec<f64> { b.iter().zip(m.matvec(q)).map(|(b, fit)| b - fit).collect() };
            let spread = |r: &[f64]| median(&r.iter().map(|v| v.abs()).collect::<Vec<_>>());
            let mut r = residual(&ls(&m, &b)?);
            let start = norm(&b);
            if start == 0. || spread(&r) > 0.08 * start / root {
                continue;
            }
            for _ in 0..3 {
                let floor = max_first(spread(&r), 1e-13 * start);
                let w: Vec<f64> = r.iter().map(|v| 1. / v.hypot(floor)).collect();
                let weighted = Mat::from_fn(windows, width, |row, col| m[(row, col)] * w[row]);
                let target: Vec<f64> = b.iter().zip(&w).map(|(b, w)| b * w).collect();
                r = residual(&ls(&weighted, &target)?);
            }
            let err = spread(&r) * root / start;
            if err < 0.003 {
                selections.push((err, k, j));
            }
        }
    }
    selections.sort_by(|p, q| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1)).then(p.2.cmp(&q.2)));
    for &(_, k, j) in selections.iter().take(2) {
        recover_curve(panel, f, &ids, k, j)?;
        if panel.limit < 1e-11 {
            break;
        }
    }
    Ok(())
}

type Law = (fn(f64) -> f64, fn(&Expr) -> Expr);

const LAWS: [Law; 9] = [
    (f64::sin, |u| u.sin()),
    (f64::cos, |u| u.cos()),
    (
        |z| {
            let c = z.cos();
            c * c
        },
        |u| u.cos().powi(2),
    ),
    (np_tanh, |u| u.tanh()),
    (f64::sqrt, |u| u.sqrt()),
    (f64::ln, |u| u.log()),
    (|z| 1. / z, |u| u.recip()),
    (f64::exp, |u| u.exp()),
    (|z| (-z).exp(), |u| (-u).exp()),
];

const CLOCKS: [Law; 3] = [(|z| z, |u| u.clone()), (f64::sqrt, |u| u.sqrt()), (f64::ln, |u| u.log())];

struct Rational {
    clock: fn(&Expr) -> Expr,
    mid: f64,
    width: f64,
    a: Vec<f64>,
    den: Vec<f64>,
}

fn recover_curve(panel: &mut Panel, f: &Reading, ids: &[usize], k: usize, j: usize) -> Result<(), Failure> {
    let t = &f.t;
    let n = t.len();
    let z = panel.a[k].clone();
    let u = panel.terms[k].clone();
    let w = panel.a[j].clone();
    let a = panel.select(ids);
    let base: Vec<Expr> = ids.iter().map(|&i| panel.terms[i].clone()).collect();
    let size_t = norm(t);
    let with = |extra: &dyn Fn(usize) -> f64| Mat::from_fn(n, ids.len() + 1, |row, col| if col < ids.len() { a[(row, col)] } else { extra(row) });
    for (g, e) in LAWS {
        let v: Vec<f64> = z.iter().map(|&z| g(z)).collect();
        if max_abs(&v) < 1e55 {
            let design = with(&|row| w[row] * v[row]);
            if let Some(c) = sparse(&design, Layout::Columns, t, 2e-9)?
                && miss(&design, &c, t) < 1e-9 * size_t
            {
                let envelope = &panel.terms[j] * e(&u);
                panel.offer(f.lift(&linear(base.iter().chain(std::iter::once(&envelope)), &c)?));
                if panel.limit < 1e-11 {
                    return Ok(());
                }
            }
        }
    }
    let mut candidate: Option<Rational> = None;
    let center = mean(t);
    let mut loss = norm(&t.iter().map(|v| v - center).collect::<Vec<_>>()) * 2e-4;
    for (g, clock) in CLOCKS {
        let x: Vec<f64> = z.iter().map(|&z| g(z)).collect();
        if !all_finite(&x) {
            continue;
        }
        let (low, high) = (slice_min(&x), slice_max(&x));
        let mid = (high + low) * 0.5;
        let width = (high - low) * 0.5;
        for degree in [4usize, 8, 14] {
            let m = 4.min(degree / 2);
            if ((m + 1) * ids.len() + degree + 2) as f64 > 0.72 * n as f64 {
                continue;
            }
            let mut series = Mat::zeros(n, degree + 1);
            for (row, &x) in x.iter().enumerate() {
                chebvander((x - mid) / width, series.row_mut(row));
            }
            let numerator = Mat::from_fn(n, degree + 1, |row, col| series[(row, col)] * w[row]);
            let mut design = Mat::zeros(n, degree + 1 + (m + 1) * ids.len());
            for row in 0..n {
                let out = design.row_mut(row);
                out[..degree + 1].copy_from_slice(numerator.row(row));
                for d in 0..=m {
                    for (o, &value) in out[degree + 1 + d * ids.len()..].iter_mut().zip(a.row(row)) {
                        *o = series[(row, d)] * value;
                    }
                }
            }
            let units = scale(&design, Layout::Columns);
            divide(&mut design, &units);
            let q = span(&design);
            let moments = Mat::from_fn(n, m + 1, |row, d| series[(row, d)] * t[row]);
            let vt = right_singular_vectors(&q.reject(&moments))?;
            for den in [vec![1.], vt.row(m).to_vec()] {
                if den.len() > 1 && chebroots(&den)?.iter().any(|root| root.im.abs() < 1e-6 && root.re.abs() < 1.02) {
                    continue;
                }
                let scaling: Vec<f64> = (0..n).map(|row| eqfind_core::linalg::dot(&series.row(row)[..den.len()], &den)).collect();
                let magnitudes: Vec<f64> = scaling.iter().map(|v| v.abs()).collect();
                if slice_min(&magnitudes) < 1e-7 * slice_max(&magnitudes) {
                    continue;
                }
                let fitted =
                    Mat::from_fn(
                        n,
                        ids.len() + degree + 1,
                        |row, col| if col < ids.len() { a[(row, col)] } else { numerator[(row, col - ids.len())] / scaling[row] },
                    );
                let Some(coefficients) = sparse(&fitted, Layout::Columns, t, 2e-10)? else { continue };
                let err = miss(&fitted, &coefficients, t);
                if err < loss {
                    loss = err;
                    candidate = Some(Rational { clock, mid, width, a: coefficients, den });
                }
            }
        }
    }
    let Some(Rational { clock, mid, width, a, den }) = candidate else { return Ok(()) };
    let x0 = (clock(&u) - number(mid)?) / number(width)?;
    let poly = |series: &[f64]| -> Result<Expr, Failure> {
        let mut terms = Vec::new();
        for (power, &b) in cheb2poly(series).iter().enumerate() {
            if b != 0. {
                terms.push(number(b)? * x0.powi(power as i64));
            }
        }
        Ok(Expr::sum(terms))
    };
    let law = poly(&a[ids.len()..])? / poly(&den)?;
    panel.offer(f.lift(&(linear(&base, &a[..ids.len()])? + &panel.terms[j] * law)));
    Ok(())
}
