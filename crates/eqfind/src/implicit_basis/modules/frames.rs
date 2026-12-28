//! Anisotropic product frames. Uniform total-degree spaces become singular
//! quickly on a narrow coordinate. Instead generate small tensor products
//! and test the response in each quotient before admitting more columns.
use super::super::project;
use super::{Atom, Bank, Expr, Fun, ONE, Span, Term, Y};
use eqfind_core::linalg::dot;

#[derive(Clone, Copy)]
struct Axis {
    raw: usize,
    inv: Option<usize>,
    root: Option<usize>,
    log: Option<usize>,
    phase: [Option<(usize, Option<usize>)>; 2],
}

fn append(mut a: Term, b: Term) -> Term {
    for &j in &b.ids[..b.degree as usize] {
        a = a.times(j as usize);
    }
    a
}

fn variable(axis: Axis) -> Term {
    ONE.times(axis.raw)
}

fn product(bank: &Bank, span: &mut Span, left: &[Term], right: &[Term]) {
    for &p in left {
        for &q in right {
            span.add(bank, append(p, q), false);
        }
    }
}

// A smooth response can have a low-dimensional coefficient matrix even if
// the independent coordinates have very different approximation degrees.
fn strips(bank: &Bank, span: &mut Span, axes: &[Axis]) -> Option<Expr> {
    let mut leaves = Vec::with_capacity(2 * axes.len());
    for &a in axes {
        let x = variable(a);
        if let Some(l) = a.log {
            let al = x.times(l);
            leaves.clear();
            leaves.push(ONE);
            for &b in axes {
                if a.raw != b.raw {
                    leaves.push(variable(b));
                    if let Some(t) = b.log {
                        leaves.push(ONE.times(t));
                    }
                }
            }
            if let Some(r) = a.root {
                span.truncate(0);
                let field = [ONE, x.times(a.raw), ONE.times(l), ONE.times(r).times(l), ONE.times(r), x];
                product(bank, span, &field, &leaves);
                for g in field {
                    if let Some(e) = is_member(bank, span, g.other()) {
                        return Some(e);
                    }
                }
            }
            // Pair a coordinate with its logarithmic moment. A second
            // curvature column along the same axis often destroys rank;
            // try both parabolic extensions from the same bilinear core.
            let moment = [ONE, x, al, append(al, x)];
            for &b in axes {
                if a.raw == b.raw {
                    continue;
                }
                let Some(t) = b.log else { continue };
                span.truncate(0);
                let leaf = [ONE, ONE.times(t), variable(b).times(t)];
                product(bank, span, &moment, &leaf);
                let rank = span.terms.len();
                for u in [al, x] {
                    span.truncate(rank);
                    let sq = append(u, u);
                    product(bank, span, &[sq], &leaf);
                    let end = span.terms.len();
                    for (p, q) in b.phase.into_iter().flatten() {
                        span.truncate(end);
                        span.add(bank, ONE.times(p), false);
                        if let Some(q) = q {
                            span.add(bank, ONE.times(q), false);
                        }
                        for g in moment.into_iter().chain([sq]) {
                            if let Some(e) = is_member(bank, span, g.other()) {
                                return Some(e);
                            }
                        }
                    }
                }
            }
        }
        // Clear all poles before fitting. At fixed homogeneity different
        // powers have comparable asymptotic size, even with half degrees.
        for &b in axes {
            if a.raw == b.raw {
                continue;
            }
            let Some(r) = b.root else {
                continue;
            };
            span.truncate(0);
            // Degree in half units, centered on the cubic denominator.
            for degree in 3..=9 {
                for p in 0..=3 {
                    if 2 * p > degree || degree > 2 * p + 6 {
                        continue;
                    }
                    let q = degree - 2 * p;
                    let mut t = Term::powers(a.raw, p, b.raw, q / 2);
                    if q % 2 != 0 {
                        t = t.times(r);
                    }
                    span.add(bank, t, false);
                }
                if degree >= 6 {
                    for p in 0..=3 {
                        let anchor = Term::powers(a.raw, p, b.raw, 3 - p).other();
                        if let Some(e) = is_member(bank, span, anchor) {
                            return Some(e);
                        }
                    }
                }
            }
        }
    }
    None
}

// Mixed generators multiply a common affine block. Solve for a combination
// in the denominator rather than committing to a single monomial.
fn pencil(bank: &Bank, span: &mut Span, axes: &[Axis], quadratic: &[Term]) -> Option<Expr> {
    let affine: Vec<_> = quadratic.iter().copied().filter(|t| t.degree <= 1).collect();
    span.truncate(0);
    for &t in quadratic {
        span.add(bank, t, false);
    }
    let base = span.terms.len();
    for &a in axes {
        let Some(l) = a.log else {
            continue;
        };
        let log = ONE.times(l);
        span.truncate(base);
        product(bank, span, &[log], &affine);
        let rank = span.terms.len();
        for g in [ONE, log, log.times(l)] {
            if let Some(e) = span.push(bank, g.other()) {
                return Some(e);
            }
        }
        for &b in axes {
            let Some(s) = b.root else {
                continue;
            };
            span.truncate(rank);
            product(bank, span, &[ONE.times(s)], &affine);
            for c in axes.iter().filter(|v| v.raw != b.raw) {
                if let Some(r) = c.root {
                    span.add(bank, ONE.times(r), false);
                }
            }
            for g in affine.iter().copied().chain([log, ONE.times(s)]).chain(axes.iter().filter(|v| v.raw != a.raw).filter_map(|v| v.log.map(|z| ONE.times(z))))
            {
                if let Some(e) = span.push(bank, g.other()) {
                    return Some(e);
                }
            }
            // On a thin interval x^(3/2) is almost in the span of
            // x, sqrt(x) and log(x). Admit its curvature only after
            // testing the lower-rank quotient, one direction at a time.
            if let Some(r) = a.root {
                let curvature = variable(a).times(r);
                for &t in &affine {
                    if let Some(e) = span.push(bank, append(t, curvature)) {
                        return Some(e);
                    }
                }
            }
        }
    }
    None
}

// The slopes of a moving pole may be invisible in the marginal average.
// Form h = f(x)/z before projection. A polynomial in a coordinate u is then
// tested against Y times the bilinear span {1, u, h, uh}. The same feature
// also transports an affine block between the charts x/z and z/x.
fn rays(bank: &Bank, span: &mut Span, axes: &[Axis]) -> Option<Expr> {
    for &a in axes {
        let links = a.phase.into_iter().flatten().map(|(f, _)| f).chain(a.log);
        for u in std::iter::once(a.raw).chain(a.root) {
            span.truncate(0);
            for i in 0..=2 {
                span.add(bank, Term::powers(u, i, 0, 0), false);
            }
            for t in [Y, Y.times(u)] {
                if let Some(e) = span.push(bank, t) {
                    return Some(e);
                }
            }
            let rank = span.terms.len();
            for inv in axes.iter().filter(|b| b.raw != a.raw).filter_map(|b| b.inv) {
                for f in links.clone() {
                    span.truncate(rank);
                    let h = Y.times(f).times(inv);
                    if let Some(e) = span.push(bank, h).or_else(|| span.push(bank, h.times(u))) {
                        return Some(e);
                    }
                }
            }
        }
    }
    let mut base = Vec::with_capacity(2 * axes.len() + 2);
    base.push(ONE);
    for &a in axes {
        base.push(variable(a));
        if let Some(r) = a.root {
            base.push(ONE.times(r));
        }
    }
    span.truncate(0);
    for &g in &base {
        span.add(bank, g, false);
    }
    let end = span.terms.len();
    for &a in axes {
        let Some(reverse) = a.inv else { continue };
        for f in a.phase.into_iter().flatten().map(|(f, _)| f).chain(a.log) {
            span.truncate(end);
            base.push(ONE.times(f));
            span.add(bank, ONE.times(f), false);
            let rank = span.terms.len();
            for &b in axes {
                if a.raw == b.raw {
                    continue;
                }
                let Some(inv) = b.inv else { continue };
                span.truncate(rank);
                let ray = variable(a).times(f).times(inv);
                product(bank, span, &[ray], &base);
                span.add(bank, variable(b).times(reverse), false);
                if let Some(e) = is_member(bank, span, Y).or_else(|| is_member(bank, span, ray.other())) {
                    return Some(e);
                }
            }
            base.pop();
        }
    }
    None
}

pub(super) fn search(bank: &mut Bank, span: &mut Span, quadratic: &[Term]) -> Option<Expr> {
    // Reuse the columns already lifted in the tower and graded spaces.
    let axes: Vec<_> = (0..bank.x.cols())
        .map(|i| {
            let raw = i + 1;
            let inv = bank.row(raw).iter().all(|v| v.is_normal()).then(|| {
                let id = bank.atoms.len();
                bank.atoms.push(Atom::Inverse(i));
                bank.data.extend(bank.x.col_iter(i).map(f64::recip));
                id
            });
            let find = |link, outer| bank.atoms.iter().position(|&a| matches!(a,Atom::Feature{axis,f,outer:g} if axis==i && f==link && g==outer));
            let root = bank.atoms.iter().position(|t| matches!(*t,Atom::Root(j) if j==i));
            let log = find(Fun::Log, None);
            let phase = [Fun::Sin, Fun::Cos].map(|f| Some((find(f, None)?, find(f, Some(Fun::Log)))));
            Axis { raw, inv, root, log, phase }
        })
        .collect();
    pencil(bank, span, &axes, quadratic).or_else(|| strips(bank, span, &axes)).or_else(|| rays(bank, span, &axes))
}

// A single column in the quotient can be tried without changing its span.
// Rank projected terms by their contribution, not bare coefficients: one
// digit of a dominant mode can hide an entire low-order Laurent term.
fn is_member(bank: &Bank, span: &mut Span, target: Term) -> Option<Expr> {
    let k = span.terms.len();
    span.residual(bank, target)?;
    if dot(&span.v, &span.v) > 1e-16 {
        return None;
    }
    project(&span.q, &mut span.v, &mut span.coeff[..k]);
    if dot(&span.v, &span.v) > 1e-24 {
        return None;
    }
    span.backsolve();
    let mut ranked = [(0., ONE); 12];
    for (&t, &v) in span.terms.iter().zip(&span.coeff) {
        let a = v.abs();
        let j = ranked.partition_point(|(w, _)| *w >= a);
        if j < ranked.len() {
            ranked[j..].rotate_right(1);
            ranked[j] = (a, t);
        }
    }
    let mut support = [ONE; 12];
    for i in 0..ranked.len() - 1 {
        let (w, t) = ranked[i];
        if w < ranked[0].0 * 1e-12 {
            break;
        }
        support[i] = t;
        support[i + 1] = target;
        if w > 2. * ranked[i + 1].0
            && let Some(law) = bank.refit(false, &support[..i + 2])
        {
            return Some(law);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::super::propose;
    use eqfind_core::{Mat, check::fvu, values};
    use eqfind_npyrand::Generator;

    #[test]
    fn narrow_training_keeps_the_small_cross_terms_out_of_band() {
        let mut rng = Generator::new(4135);
        let training = Mat::from_vec(347, 4, rng.uniform_vec(2.1, 2.9, 347 * 4));
        let fresh = Mat::from_vec(129, 4, rng.uniform_vec(0.55, 9., 129 * 4));
        let transfer = |f: fn(f64, f64, f64) -> f64| {
            let apply = |x: &Mat| x.row_iter().map(|r| f(r[3], r[0], r[1])).collect::<Vec<_>>();
            let y = apply(&training);
            let expr = propose(&training, &y).unwrap();
            let predicted = values(&expr, &fresh);
            assert!(fvu(&predicted, &apply(&fresh)).unwrap() < 1e-18, "{expr}");
        };
        transfer(|u, v, _| (1.3 * u - 0.7 * u.sqrt() + 0.3) / (3. + u.sqrt() + (0.4 + u.sqrt()) * u.sin() / v));
        transfer(|u, v, w| (u * v + 2. * u * w.ln() - v.sqrt() * w + 1.5 * w.sqrt()) / (1.2 + v.sqrt() + u + u.ln()));
        transfer(|u, v, _| 0.3 * u * u / v + 1.4 * v / u - 0.75 * u / (v * v) + 2. / (u * v.sqrt()) - 1. / (v * v.sqrt()) + v.sqrt());
    }
}
