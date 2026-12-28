use eqfind_core::expr::add_all;
use eqfind_core::iter::combinations_with_replacement;
use eqfind_core::linalg::{max_abs, ptp, std, svd};
use eqfind_core::{Expr, Mat};
use eqfind_repair::numeric::{dot, norm};

use crate::Failure;
use crate::panel::Panel;
use crate::support::{all_nonzero, difference, ls_mat, min_max, norms, unit_columns, valid};

type Axis = (Vec<f64>, Expr);

fn center(v: &[f64], e: &Expr) -> Axis {
    let radius = ptp(v) / 2.;
    let mid = min_max(v).0 + radius;
    (v.iter().map(|v| (v - mid) / radius).collect(), (e - Expr::float(mid)) / Expr::float(radius))
}

fn channel(panel: &mut Panel, u: &[f64], letter: &Expr, axes: &[Axis]) -> Result<(), Failure> {
    let n = panel.y.len();
    let scale = std(panel.y);
    let t: Vec<f64> = panel.y.iter().map(|v| v / scale).collect();
    let mut columns: Vec<Vec<f64>> = vec![vec![1.; n]];
    let mut words: Vec<Vec<usize>> = vec![Vec::new()];
    for degree in 1..=10 {
        for word in combinations_with_replacement(axes.len(), degree) {
            let mut v = axes[word[0]].0.clone();
            for &i in &word[1..] {
                v.iter_mut().zip(&axes[i].0).for_each(|(v, a)| *v *= a);
            }
            columns.push(v);
            words.push(word);
        }
        let width = words.len();
        if width > 20.min(n / 10) {
            return Ok(());
        }
        let f = Mat::from_cols(&columns);
        let g = Mat::from_fn(n, 2 * width, |r, c| if c < width { f[(r, c)] } else { u[r] * f[(r, c - width)] });
        let both = (degree == 1).then(|| Mat::from_fn(n, 4 * width, |r, c| if c < 2 * width { g[(r, c)] } else { t[r] * g[(r, c - 2 * width)] }));
        let mut blocks: Vec<(&Mat, &Mat, i32)> = vec![(&g, &f, 1), (&f, &g, 2)];
        if let Some(both) = &both {
            blocks.push((both, &g, 2));
        }
        for (a, b, power) in blocks {
            let l = Mat::from_fn(n, b.cols(), |r, c| (if power == 2 { t[r] * t[r] } else { t[r] }) * b[(r, c)]);
            let (sizes, d) = (norms(a), norms(&l));
            let (unit, image) = (unit_columns(a, &sizes), unit_columns(&l, &d));
            let c = ls_mat(&unit, &image)?;
            let relation = svd(&difference(&image, &unit.matmul(&c)))?;
            let sv = &relation.s;
            let last = sv.len() - 1;
            if sv[last] > 1e-8 || sv[last] * 10. > sv[last - 1] {
                continue;
            }
            let null = relation.vt.row(last);
            let q: Vec<f64> = null.iter().zip(&d).map(|(v, d)| v / d).collect();
            let p: Vec<f64> = c.row_iter().zip(&sizes).map(|(row, size)| dot(row, null) / size).collect();
            let den = b.matvec(&q);
            if !all_nonzero(&den) {
                continue;
            }
            let mixed = a.cols() > g.cols();
            let split = p.len().min(g.cols());
            let (shift, mut root): (Vec<f64>, Vec<f64>) = if mixed {
                let shift: Vec<f64> = g.matvec(&p[split..]).iter().zip(&den).map(|(v, den)| v / (2. * den)).collect();
                let root = g.matvec(&p[..split]).iter().zip(&den).zip(&shift).map(|((v, den), a)| v / den + a * a).collect();
                (shift, root)
            } else {
                (vec![0.; n], a.matvec(&p).iter().zip(&den).map(|(v, den)| v / den).collect())
            };
            let mut side: i64 = 1;
            if power == 2 {
                let (lo, hi) = min_max(&t.iter().zip(&shift).map(|(t, a)| t - a).collect::<Vec<_>>());
                if min_max(&root).0 < 0. || (lo < 0. && 0. < hi) {
                    continue;
                }
                side = if hi > 0. { 1 } else { -1 };
                root.iter_mut().for_each(|v| *v = side as f64 * v.sqrt());
            }
            let miss = norm(&root.iter().zip(&shift).zip(&t).map(|((root, a), t)| root + a - t).collect::<Vec<_>>());
            if !(miss < 1e-10 * (n as f64).sqrt()) {
                continue;
            }
            let terms: Vec<Expr> = words.iter().map(|word| Expr::product(word.iter().map(|&i| axes[i].1.clone()))).collect();
            let expansion = |values: &[f64]| add_all(values.iter().zip(&terms).filter(|(k, _)| **k != 0.).map(|(k, x)| Expr::float(*k) * x));
            let polynomial = |c: &[f64]| -> Expr {
                let v = expansion(&c[..width]);
                if c.len() > width { v + letter * expansion(&c[width..]) } else { v }
            };
            let bottom = polynomial(&q);
            let mut top = polynomial(&p[..split]) / &bottom;
            if power == 2 {
                top = if mixed {
                    let shift = polynomial(&p[split..]) / (2 * &bottom);
                    &shift + side * (top + shift.powi(2)).sqrt()
                } else {
                    side * top.sqrt()
                };
            }
            panel.offer(&(Expr::float(scale) * top));
            if panel.limit < 1e-10 {
                return Ok(());
            }
        }
    }
    Ok(())
}

pub(crate) fn channels(panel: &mut Panel) -> Result<(), Failure> {
    let d = panel.symbols.len();
    if !(2..=4).contains(&d) {
        return Ok(());
    }
    for (e, v) in panel.letters.entries().to_vec() {
        let free = e.free_symbols();
        if free.len() != 1 || !(e.is_fun() || (e.is_sym() && ptp(&v) < 0.02 * max_abs(&v))) {
            continue;
        }
        let others: Vec<usize> = (0..d).filter(|&j| free[0].input() != Some(j)).collect();
        let (u, letter) = center(&v, &e);
        if let [other] = others[..]
            && e.is_sym()
        {
            let gap: Vec<f64> = panel.columns[other].iter().zip(v.iter()).map(|(w, v)| w - v).collect();
            if min_max(&gap).0 >= 0. && valid(&gap) {
                let depth: Vec<f64> = gap.iter().map(|v| v.sqrt()).collect();
                let axis = center(&depth, &(&panel.symbols[other] - &e).sqrt());
                channel(panel, &u, &letter, &[axis])?;
                if panel.limit < 1e-10 {
                    return Ok(());
                }
            }
        }
        let axes: Vec<Axis> = others.iter().map(|&j| center(&panel.columns[j], &panel.symbols[j])).collect();
        channel(panel, &u, &letter, &axes)?;
        if panel.limit < 1e-10 {
            return Ok(());
        }
    }
    Ok(())
}
