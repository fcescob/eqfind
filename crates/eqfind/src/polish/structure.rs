use super::*;
use eqfind_core::expr::limit_denominator;
use std::collections::BTreeMap;
use std::f64::consts::FRAC_PI_2;

type Powers = [u8; 10];

fn term(e: &Expr) -> Option<(Powers, f64)> {
    let mut powers = [0_u8; 10];
    let mut value = 1.;
    for t in e.mul_args() {
        if t.is_constant() {
            value *= t.to_f64();
            continue;
        }
        let (axis, k) = match t.node() {
            Node::Pow(x, p) => (x.as_sym()?, u8::try_from(p.as_int()?).ok()?),
            Node::Sym(x) => (*x, 1),
            _ => return None,
        };
        let p = powers.get_mut(axis.input()?)?;
        *p = p.checked_add(k)?;
        if *p > 24 {
            return None;
        }
    }
    value.is_finite().then_some((powers, value))
}

fn key(p: Powers) -> (u16, Powers) {
    (p.iter().map(|&v| u16::from(v)).sum(), p)
}

fn monomial(p: Powers) -> Expr {
    Expr::product(p.iter().enumerate().filter(|(_, k)| **k > 0).map(|(i, &k)| Expr::sym(i).powi(k.into())))
}

fn square_root(p: &Expr) -> Option<Expr> {
    let mut rem = BTreeMap::new();
    for t in p.add_args() {
        let (a, c) = term(t)?;
        *rem.entry(key(a)).or_insert(0.) += c;
    }
    let ((_, a), c) = rem.pop_last()?;
    if !(c > 0.) || a.iter().any(|k| k % 2 != 0) {
        return None;
    }
    let lead = a.map(|k| k / 2);
    let mut root = vec![(lead, c.sqrt())];
    let tol = 1e-9 * rem.values().fold(c, |s, t| s.max(t.abs()));
    while let Some(((_, m), value)) = rem.pop_last() {
        if value.abs() <= tol {
            continue;
        }
        let mut next = [0; 10];
        for j in 0..next.len() {
            next[j] = m[j].checked_sub(lead[j])?;
        }
        if root.len() >= 16 || next.iter().any(|&v| v > 24) || key(next) >= key(root.last()?.0) {
            return None;
        }
        let w = value / (2. * root[0].1);
        for &(b, s) in &root[1..] {
            let k = std::array::from_fn(|i| b[i] + next[i]);
            *rem.entry(key(k)).or_insert(0.) -= 2. * s * w;
        }
        *rem.entry(key(next.map(|x| x * 2))).or_insert(0.) -= w * w;
        root.push((next, w));
    }
    let mut terms = Vec::new();
    for (p, c) in root {
        if p == [0; 10] {
            terms.push(Expr::float(c));
        } else {
            terms.push(coefficient(c)? * monomial(p));
        }
    }
    Some(Expr::sum(terms))
}

pub(crate) fn quartic(p: &Expr) -> Option<Expr> {
    use eqfind_core::constants::constant;
    let mut high = Vec::new();
    let mut low = Vec::new();
    let mut d = 0;
    for t in p.add_args() {
        let (a, c) = term(t)?;
        let degree = key(a).0 as usize;
        if degree > 4 {
            return None;
        }
        if degree < 3 {
            low.push(t.clone());
            continue;
        }
        let mut axes = [0; 4];
        let mut k = 0;
        for (i, &v) in a.iter().enumerate() {
            for _ in 0..v {
                axes[k] = i;
                d = d.max(i + 1);
                k += 1;
            }
        }
        high.push((axes, degree, c));
    }
    if !high.iter().any(|t| t.1 == 4) {
        return None;
    }
    let mut pivot = [0.; 10];
    let mut lead = 0.0_f64;
    for i in 0..d {
        for j in 0..=i {
            for &sign in if i == j { &[1.][..] } else { &[-1., 1.][..] } {
                let mut z = [0.; 10];
                z[i] = 1.;
                z[j] = sign;
                let value: f64 = high.iter().filter(|t| t.1 == 4).map(|(axes, _, c)| axes.iter().fold(*c, |v, &k| v * z[k])).sum();
                if value.abs() > lead.abs() {
                    pivot = z;
                    lead = value;
                }
            }
        }
    }
    if !lead.is_normal() {
        return None;
    }
    let (a, s) = (lead.abs().sqrt(), lead.signum());
    let mut grad = [0.; 10];
    let mut linear = [0.; 10];
    let mut hess = [[0.; 10]; 10];
    let mut b = 0.;
    for (axes, k, c) in high {
        let eval = |i, j| axes[..k].iter().enumerate().filter(|(l, _)| *l != i && *l != j).fold(c * s, |v, (_, &l)| v * pivot[l]);
        if k == 3 {
            b += eval(k, k) / (2. * a);
            for i in 0..k {
                linear[axes[i]] += eval(i, k);
            }
        } else {
            for i in 0..k {
                grad[axes[i]] += eval(i, k) / (2. * a);
                for j in 0..k {
                    if i != j {
                        hess[axes[i]][axes[j]] += eval(i, j);
                    }
                }
            }
        }
    }
    let mut square = Vec::new();
    let mut shift = Vec::new();
    for i in 0..d {
        let w = (0.5 * linear[i] - b * grad[i]) / a;
        if w.abs() > 1e-12 * a {
            shift.push(constant(w) * Expr::sym(i));
        }
        for j in 0..=i {
            let w = (0.5 * hess[i][j] - grad[i] * grad[j]) / a;
            if w.abs() > 1e-12 * a {
                square.push(constant(if i == j { w * 0.5 } else { w }) * Expr::sym(i) * Expr::sym(j));
            }
        }
    }
    let b = Expr::sum(shift);
    let sign = Expr::int(s as i128);
    let bypass = Expr::sum(low) - &sign * b.powi(2).expand();
    let tail = Expr::sum(bypass.add_args().iter().filter(|t| t.coeff_rest().0.to_f64().abs() > 1e-12 * lead.abs()).cloned());
    let chart = sign * (Expr::sum(square) + b).powi(2) + tail;
    (chart.count_ops() < p.count_ops() && !chart.has_special() && (p.has_float() || !chart.has_float())).then_some(chart)
}

fn rotate(f: Fun, arg: &Expr) -> Option<Expr> {
    let mut phase = 0.;
    let mut terms = Vec::new();
    for t in arg.add_args() {
        if t.is_constant() {
            phase += t.to_f64();
        } else {
            terms.push(t.clone());
        }
    }
    let offset = |k: i32| {
        let r = phase - f64::from(k) * FRAC_PI_2;
        let q = limit_denominator(r, 64)?;
        (q.numer().unsigned_abs() <= 512 && (q.to_f64() - r).abs() < 1e-9).then_some((k, q))
    };
    let (k, q) = (0..=8).find_map(|k| offset(k).or_else(|| offset(-k)))?;
    let angle = Expr::sum(terms) + Expr::num(Num::Rat(q));
    Some(match (k + i32::from(f == Fun::Cos)).rem_euclid(4) {
        0 => angle.sin(),
        1 => angle.cos(),
        2 => -angle.sin(),
        _ => -angle.cos(),
    })
}

fn collect(base: &Expr) -> Option<Expr> {
    if !base.is_add() || !base.has_float() {
        return None;
    }
    let mut terms = Vec::new();
    let mut changed = false;
    for t in base.add_args() {
        let factors = t.mul_args();
        if let Some((j, inner)) = factors.iter().enumerate().find(|(_, a)| a.is_add()) {
            let rest = Expr::product(factors.iter().enumerate().filter(|(i, _)| *i != j).map(|(_, a)| a.clone()));
            terms.extend(inner.add_args().iter().map(|a| a * &rest));
            changed = true;
        } else {
            terms.push(t.clone());
        }
    }
    changed.then(|| Expr::sum(terms))
}

pub(super) fn propose(e: &Expr) -> Option<Expr> {
    if let Node::Fun(f @ (Fun::Cos | Fun::Sin), u) = e.node()
        && u.has_float()
        && u.is_add()
        && let Some(chart) = quartic(u)
    {
        return Some(if *f == Fun::Cos { chart.cos() } else { chart.sin() });
    }
    let mut replacements = FxHashMap::default();
    for t in e.preorder() {
        let next = match t.node() {
            Node::Fun(f @ (Fun::Cos | Fun::Sin), u) => match u.node() {
                Node::Pow(p, r) if *f == Fun::Cos && *r == Expr::half() => square_root(p).and_then(|v| rotate(*f, &v)),
                Node::Fun(Fun::Abs, v) if *f == Fun::Cos => rotate(*f, v),
                _ if u.has_float() && u.is_add() => rotate(*f, u),
                _ => None,
            },
            Node::Add(_) => collect(&t),
            _ => None,
        };
        if let Some(new) = next
            && new != t
        {
            replacements.insert(t, new);
        }
    }
    if replacements.is_empty() {
        return None;
    }
    let e = e.xreplace(&replacements).map_floats(&coefficient);
    (!e.has_float() && !e.has_special() && !e.is_constant()).then_some(e)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;

    #[test]
    fn folds_are_unoriented_only_under_an_even_link() {
        let p = parse("(x1**2-2*x1*x0+x0-3/4)**2").unwrap().expand();
        let original = p.sqrt().cos();
        let shorter = propose(&original).unwrap();
        assert_eq!(shorter, parse("cos(x1**2-2*x1*x0+x0-3/4)").unwrap());
        assert!(propose(&p.sqrt().sin()).is_none());
        assert!(propose(&parse("cos(sqrt(x0**2+x0+2))").unwrap()).is_none());
    }

    #[test]
    fn quarter_turns_preserve_sign_and_other_carriers() {
        let f = parse("x0*sin(1.0707963267948966+x1)*cos(x2)").unwrap();
        let g = propose(&f).unwrap();
        assert_eq!(g, parse("x0*cos(x1-1/2)*cos(x2)").unwrap());
    }
}
