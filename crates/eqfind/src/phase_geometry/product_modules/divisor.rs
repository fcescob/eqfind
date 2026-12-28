use super::{Border, Chart, Expr, Span, Term, axes, axis, axpy, dot, median, norm, polynomial};

fn lift(base: &[Term], factors: &[Term]) -> Vec<Term> {
    let mut terms = Vec::new();
    for &t in base {
        for &u in factors {
            if !terms.contains(&(t + u)) {
                terms.push(t + u);
            }
        }
    }
    terms
}

fn loaded(chart: &Chart, t: Term) -> Vec<f64> {
    let mut value = chart.column(t);
    for (a, y) in value.iter_mut().zip(&chart.data.target) {
        *a *= y;
    }
    value
}

fn nominate(chart: &Chart, base: &[Term]) -> Option<Vec<Term>> {
    let d = chart.data.cols.len();
    let linear: Vec<_> = std::iter::once(0).chain((0..d).map(axis)).collect();
    let terms = lift(base, &linear);
    if terms.len() > chart.data.y.len() / 2 {
        return None;
    }
    let mut span = Span::default();
    for t in terms {
        span.add(chart.column(t))?;
    }
    span.add(chart.data.target.clone())?;
    let reference = *span.r.last()?.last()?;
    let mut projected = Vec::with_capacity(d);
    for j in 0..d {
        let mut v = loaded(chart, axis(j));
        span.remove(&mut v);
        projected.push((dot(&v, &v), v));
    }
    let (j, (energy, col)) = projected.iter().enumerate().min_by(|a, b| a.1.0.total_cmp(&b.1.0))?;
    if *energy > (0.25 * reference).powi(2) {
        return None;
    }
    let mut divisor = vec![axis(j), 0];
    let mut best = 0.6 * energy;
    for (k, (size, v)) in projected.iter().enumerate() {
        let gain = dot(v, col).powi(2) / size;
        if k != j && gain > best {
            best = gain;
            divisor.truncate(2);
            divisor.push(axis(k));
        }
    }
    Some(divisor)
}

fn emit(chart: &Chart, span: &Span, terms: &[Term], divisor: &[Term], target: &[f64]) -> Option<Expr> {
    let mut c = span.coefficients(target);
    let mut residual = target.to_vec();
    let split = divisor.len() - 1;
    for (i, &v) in c.iter().enumerate() {
        let col = if i < split { loaded(chart, divisor[i + 1]) } else { chart.column(terms[i - split]) };
        axpy(-v, &col, &mut residual);
    }
    axpy(1., &span.coefficients(&residual), &mut c);
    let unscale = |t, value| (t, axes(t).fold(value, |v, j| v / chart.data.scales[j]));
    let denominator: Vec<_> = divisor.iter().zip(std::iter::once(1.).chain(c[..split].iter().map(|b| -b))).map(|(&t, v)| unscale(t, v)).collect();
    let numerator: Vec<_> = terms.iter().zip(&c[split..]).map(|(&t, &v)| unscale(t, v * chart.data.size)).collect();
    chart.checked(|tol| polynomial(&numerator, tol * chart.data.size) / polynomial(&denominator, 0.))
}

fn recover(chart: &Chart, mut terms: Vec<Term>, divisor: &[Term]) -> Option<Expr> {
    let mut span = Span::default();
    for &u in &divisor[1..] {
        span.add(loaded(chart, u))?;
    }
    for &t in &terms {
        span.add(chart.column(t))?;
    }
    let target = loaded(chart, divisor[0]);
    let mut r = target.clone();
    span.remove(&mut r);
    let mut border = Border::new(chart, &span, &terms);
    let mut last = f64::INFINITY;
    for step in 0..64 {
        let err = norm(&r);
        if err < 2e-15 {
            return emit(chart, &span, &terms, divisor, &target);
        }
        if step % 12 == 0 {
            if err > 0.78 * last || terms.len() >= chart.data.y.len() / 2 {
                return None;
            }
            last = err;
        }
        if divisor.len() == 2 && terms.len() == 24 {
            for (j, x) in chart.data.cols.iter().enumerate() {
                let u = axis(j);
                if u == divisor[0] {
                    continue;
                }
                let mean = r.iter().zip(x).map(|(r, x)| r * r * x).sum::<f64>() / (err * err);
                let spread = r.iter().zip(x).map(|(r, x)| (r * (x - mean)).powi(2)).sum::<f64>();
                if spread < 0.2 * err * err
                    && let Some(law) = recover(chart, lift(&terms, &[0, u]), &[u + divisor[0], u, divisor[0], 0])
                {
                    return Some(law);
                }
            }
        }
        border.grow(chart, &mut span, &mut terms, &mut r)?;
    }
    None
}

pub(super) fn propose(chart: &Chart, terms: &[Term], clip: bool) -> Option<Expr> {
    let mut base = if clip {
        let y = &chart.data.target;
        let limit = 3. * median(&y.iter().map(|v| v.abs()).collect::<Vec<_>>());
        let mut r: Vec<_> = y.iter().map(|v| v.clamp(-limit, limit)).collect();
        let mut span = Span::default();
        let mut border = Border::new(chart, &span, &[]);
        let mut base = Vec::new();
        for _ in 0..4 {
            border.grow(chart, &mut span, &mut base, &mut r)?;
        }
        base
    } else {
        terms.to_vec()
    };
    if !base.contains(&0) {
        base.push(0);
    }
    let divisor = nominate(chart, &base)?;
    recover(chart, lift(&base, &divisor), &divisor)
}
