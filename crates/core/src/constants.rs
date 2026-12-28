use eqfind_expr::{Expr, Node, Num, Rat, limit_denominator};

fn rational(r: Rat) -> Expr {
    Expr::num(Num::Rat(r))
}

pub fn constant(x: f64) -> Expr {
    let pi = std::f64::consts::PI;
    for k in [0, 1, -1, 2, -2, 3, -3] {
        let scale = pi.powf(f64::from(k));
        if let Some(q) = limit_denominator(x / scale, 128)
            && (q.to_f64() * scale - x).abs() <= 1e-10 * x.abs()
        {
            return rational(q) * Expr::pi().powi(i64::from(k));
        }
    }
    for k in [0, 1, -1] {
        let scale = pi.powf(f64::from(k));
        if let Some(q) = limit_denominator(x * x / scale, 128)
            && q != Rat::ZERO
            && (q.to_f64() * scale - x * x).abs() <= 1e-10 * x * x
        {
            let root = (rational(q) * Expr::pi().powi(i64::from(k))).sqrt();
            return if x < 0. { -root } else { root };
        }
    }
    Expr::float(x)
}

pub fn powers(beta: &[f64]) -> Option<Vec<Rat>> {
    beta.iter()
        .map(|&b| {
            let q = limit_denominator(b, 6)?;
            ((b - q.to_f64()).abs() <= 1e-7 && q.abs() <= Rat::int(12)).then_some(q)
        })
        .collect()
}

pub fn coefficient(value: f64) -> Option<Expr> {
    if !value.is_finite() || value.abs() > 1024. {
        return None;
    }
    for power in [1, 2] {
        let z = value.abs().powi(power);
        if let Some(q) = limit_denominator(z, 64)
            && q.numer() <= 512
            && (q.to_f64() - z).abs() < 1e-7 * z
        {
            let c = if power == 1 { rational(q) } else { rational(q).sqrt() };
            return Some(if value < 0. { -c } else { c });
        }
    }
    let c = constant(value);
    let small = c.subexpressions().iter().all(|e| match e.node() {
        Node::Num(Num::Rat(r)) => r.numer().abs() <= 512,
        _ => true,
    });
    (!c.has_float() && small).then_some(c)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_expr::parse;

    #[test]
    fn recognises_rationals_pi_multiples_and_radicals() {
        let pi = std::f64::consts::PI;
        for (x, text) in [
            (0.75, "3/4"),
            (-2.5, "-5/2"),
            (2. * pi, "2*pi"),
            (1. / (4. * pi * pi), "1/(4*pi**2)"),
            (-3. * pi.powi(3) / 2., "-3*pi**3/2"),
            (2f64.sqrt(), "sqrt(2)"),
            (-(pi / 3.).sqrt(), "-sqrt(pi/3)"),
            (0., "0"),
        ] {
            assert_eq!(constant(x), parse(text).unwrap(), "{x}");
        }
        assert!(constant(0.123456789).is_float());
    }

    #[test]
    fn squaring_a_nonzero_coefficient_must_not_snap_it_to_zero() {
        for x in [1e-200, -1e-200, f64::from_bits(1)] {
            assert_eq!(constant(x).to_f64(), x);
            assert_eq!(coefficient(x), None);
        }
    }

    #[test]
    fn powers_reject_values_off_the_small_rational_grid() {
        assert_eq!(powers(&[2., -0.5, 1. / 3., 0.]), Some(vec![Rat::int(2), Rat::new(-1, 2).unwrap(), Rat::new(1, 3).unwrap(), Rat::ZERO]));
        assert_eq!(powers(&[0.14]), None);
        assert_eq!(powers(&[13.]), None);
        assert_eq!(powers(&[0.5 + 2e-7]), None);
    }

    #[test]
    fn coefficients_snap_only_within_tolerance_and_size() {
        assert_eq!(coefficient(-0.375), Some(parse("-3/8").unwrap()));
        assert_eq!(coefficient(3f64.sqrt() / 2.), Some(parse("sqrt(3)/2").unwrap()));
        assert_eq!(coefficient(std::f64::consts::PI), Some(Expr::pi()));
        assert_eq!(coefficient(0.3750001), None);
        assert_eq!(coefficient(2000.), None);
        assert_eq!(coefficient(f64::NAN), None);
        assert_eq!(coefficient(132.66492084114586), None);
    }
}
