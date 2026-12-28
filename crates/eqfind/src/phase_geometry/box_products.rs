use eqfind_core::linalg::{cho_factor, std};

use super::{Columns, Expr, Mat, all_finite, axpy, constant, dot, fvu, max_abs, predict};

fn masks(d: usize, n: usize) -> Option<Vec<usize>> {
    let mut width = 1 + d;
    let mut layer = 1;
    let mut degree = 0;
    for k in 1..=d {
        layer = layer * (d + 1 - k) / k;
        if width + layer > (n - 16).min(288) {
            break;
        }
        width += layer;
        degree = k;
    }
    if degree < 2 {
        return None;
    }
    let mut masks = Vec::with_capacity(width - d);
    masks.extend((0..1_usize << d).filter(|m| m.count_ones() as usize <= degree));
    Some(masks)
}

fn interpolate(x: &Mat, y: &[f64], masks: &[usize], center: &mut [f64], scale: &mut [f64]) -> Option<Vec<f64>> {
    let d = x.cols();
    let cols = masks.len() + d;
    let n = x.rows().min(cols + 32);
    let y = &y[..n];
    for row in x.row_iter().take(n) {
        axpy(1., row, center);
    }
    for t in center.iter_mut() {
        *t /= n as f64;
    }
    for row in x.row_iter().take(n) {
        for j in 0..d {
            scale[j] += (row[j] - center[j]).powi(2);
        }
    }
    for t in scale.iter_mut() {
        *t = (*t / n as f64).sqrt();
        if !t.is_normal() {
            return None;
        }
    }
    let mut index = vec![0; 1 << d];
    let mut steps = Vec::with_capacity(masks.len() - 1);
    for (i, &m) in masks.iter().enumerate().skip(1) {
        index[m] = i;
        steps.push((index[m & (m - 1)], m.trailing_zeros() as usize));
    }
    let mut design = Mat::zeros(n, cols);
    let mut z = vec![0.; d];
    for (row, dst) in x.row_iter().zip(design.as_mut_slice().chunks_exact_mut(cols)) {
        dst[0] = 1.;
        for j in 0..d {
            z[j] = (row[j] - center[j]) / scale[j];
            dst[masks.len() + j] = z[j] * z[j];
        }
        for (i, &(parent, j)) in steps.iter().enumerate() {
            dst[i + 1] = dst[parent] * z[j];
        }
    }
    let gram = design.gram();
    let factor = cho_factor(&gram, false).ok()?;
    let mut c = factor.solve(&design.tmatvec(y));
    let mut err = design.matvec(&c);
    axpy(-1., y, &mut err);
    let error = dot(&err, &err);
    if !error.is_finite() || error > f64::EPSILON * dot(y, y) {
        return None;
    }
    let size = gram.row_iter().map(|r| r.iter().map(|v| v.abs()).sum::<f64>()).fold(0., f64::max);
    if factor.rcond(size) <= cols as f64 * f64::EPSILON {
        return None;
    }
    axpy(-1., &factor.solve(&design.tmatvec(&err)), &mut c);
    all_finite(&c).then_some(c)
}

struct Block {
    shift: f64,
    slopes: Vec<(usize, f64)>,
}

fn subtract(c: &mut [f64], blocks: &[Block], m: usize, a: f64) {
    if let Some((b, rest)) = blocks.split_first() {
        subtract(c, rest, m, a * b.shift);
        for &(j, slope) in &b.slopes {
            subtract(c, rest, m | (1 << j), a * slope);
        }
    } else {
        c[m] -= a;
    }
}

fn contract(c: &mut [f64], masks: &[usize], d: usize, tol: f64) -> Option<(f64, Vec<Block>)> {
    let &pivot = masks
        .iter()
        .filter(|&&m| m.count_ones() >= 2 && c[m].abs() > tol)
        .max_by(|&&i, &&j| i.count_ones().cmp(&j.count_ones()).then_with(|| c[i].abs().total_cmp(&c[j].abs())))?;
    let amplitude = c[pivot];
    let mut used = pivot;
    let mut blocks = Vec::with_capacity(pivot.count_ones() as usize);
    for j in 0..d {
        if pivot & (1 << j) == 0 {
            continue;
        }
        let face = pivot ^ (1 << j);
        let mut slopes = vec![(j, 1.)];
        for i in 0..d {
            let bit = 1 << i;
            if pivot & bit != 0 || c[face | bit].abs() <= tol {
                continue;
            }
            if used & bit != 0 {
                return None;
            }
            used |= bit;
            slopes.push((i, c[face | bit] / amplitude));
        }
        blocks.push(Block { shift: c[face] / amplitude, slopes });
    }
    subtract(c, &blocks, 0, amplitude);
    let degree = blocks.len().min(3);
    if masks.iter().any(|&m| m.count_ones() as usize >= degree && c[m].abs() > 32. * tol) {
        return None;
    }
    Some((amplitude, blocks))
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    if !(3..=10).contains(&d) || n < 40 || n != y.len() || !crate::ordinary_unit(y) || !x.is_finite() {
        return None;
    }
    let masks = masks(d, n)?;
    let mut center = vec![0.; d];
    let mut scale = vec![0.; d];
    let fit = interpolate(x, y, &masks, &mut center, &mut scale)?;
    let tol = 64. * f64::EPSILON * (fit.len() as f64).sqrt() * max_abs(&fit);
    let mut c = vec![0.; 1 << d];
    for (&m, &v) in masks.iter().zip(&fit) {
        c[m] = v;
    }
    let (mut amplitude, mut blocks) = contract(&mut c, &masks, d, tol)?;

    let shift_tol = tol / amplitude.abs();
    for block in &mut blocks {
        let unit = scale[block.slopes[0].0];
        amplitude /= unit;
        block.shift *= unit;
        for (j, slope) in &mut block.slopes {
            *slope *= unit / scale[*j];
            block.shift -= *slope * center[*j];
        }
        if block.shift.abs() <= unit * shift_tol {
            block.shift = 0.;
        }
    }
    let mut trend = Vec::new();
    for j in 0..d {
        c[0] -= c[1 << j] * center[j] / scale[j];
    }
    for i in 0..d {
        for j in 0..=i {
            let v = if i == j { fit[masks.len() + i] } else { c[(1 << i) | (1 << j)] };
            if v.abs() <= tol {
                continue;
            }
            let b = v / scale[i] / scale[j];
            trend.push((b, Expr::sym(i) * Expr::sym(j)));
            c[1 << i] -= b * center[j] * scale[i];
            c[1 << j] -= b * center[i] * scale[j];
            c[0] += b * center[i] * center[j];
        }
    }
    for j in 0..d {
        if c[1 << j].abs() > tol {
            trend.push((c[1 << j] / scale[j], Expr::sym(j)));
        }
    }
    if c[0].abs() > tol {
        trend.push((c[0], Expr::one()));
    }
    if !amplitude.is_normal()
        || blocks.iter().any(|b| !b.shift.is_finite() || b.slopes.iter().any(|(_, s)| !s.is_finite()))
        || trend.iter().any(|(b, _)| !b.is_finite())
    {
        return None;
    }
    let floor = 1e-12 * std(y);
    let cols = Columns::new(x);
    for number in [constant as fn(f64) -> Expr, Expr::float] {
        let mut law = number(amplitude);
        for block in &blocks {
            let mut form = number(block.shift);
            for &(j, slope) in &block.slopes {
                form = form + number(slope) * Expr::sym(j);
            }
            law = law * form;
        }
        for (b, term) in &trend {
            law = law + number(*b) * term.clone();
        }
        if let Some(v) = predict(&law, &cols)
            && fvu(&v, y).is_some_and(|e| e <= 1e-22)
            && v.iter().zip(y).all(|(p, t)| (p - t).abs() <= 1e-10 * t.abs() + floor)
        {
            return Some(law);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn transfer(d: usize, n: usize, formula: &str) {
        let truth = parse(formula).unwrap();
        let x = Mat::from_vec(n, d, Generator::new(718).uniform_vec(-1.4, 2.3, n * d));
        let mut y = Columns::new(&x).eval(&truth);
        let law = propose(&x, &y).unwrap();
        let test = Columns::new(&Mat::from_vec(97, d, Generator::new(113).uniform_vec(-4.2, 4.7, 97 * d)));
        assert!(fvu(&test.eval(&law), &test.eval(&truth)).unwrap() < 1e-22, "{law}");
        y[n - 1] += 0.1;
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn disjoint_forms_with_overlapping_quadratic_trend() {
        transfer(6, 167, "(1.7*x5-x2+0.421)*(x4+0.61)*(x3-0.8)*(x0-2.1*x1)+x4*x2-0.09*x3**2+1.93");
    }

    #[test]
    fn cubic_gauge_with_an_occupied_lower_face() {
        transfer(9, 203, "(x1+x7+0.7)*(x4-2*x2-0.23)*(x8+1.47) - 4.5*x2*x8 + 0.1*x5*x6 + x0");
    }
}
