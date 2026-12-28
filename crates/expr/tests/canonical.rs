use eqfind_expr::{Expr, Fun, parse};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

const CONSTANTS: [(i128, i128); 10] = [(1, 1), (2, 1), (3, 1), (-1, 1), (1, 2), (-1, 2), (3, 2), (1, 3), (2, 3), (-2, 1)];
const FUNCTIONS: [Fun; 10] = [Fun::Exp, Fun::Log, Fun::Sin, Fun::Cos, Fun::Tan, Fun::Sinh, Fun::Cosh, Fun::Tanh, Fun::Abs, Fun::Sign];

fn random(rng: &mut Rng, depth: u32, x: &[f64]) -> (Expr, f64, String) {
    if depth == 0 || rng.below(6) == 0 {
        return match rng.below(4) {
            0 => {
                let (p, q) = CONSTANTS[rng.below(CONSTANTS.len() as u64) as usize];
                (Expr::rat(p, q), p as f64 / q as f64, format!("({p}/{q})"))
            }
            _ => {
                let i = rng.below(x.len() as u64) as usize;
                (Expr::sym(i), x[i], format!("x{i}"))
            }
        };
    }
    let (a, va, sa) = random(rng, depth - 1, x);
    let (e, v, s) = match rng.below(9) {
        0 | 1 => {
            let (b, vb, sb) = random(rng, depth - 1, x);
            (&a + &b, va + vb, format!("({sa} + {sb})"))
        }
        2 => {
            let (b, vb, sb) = random(rng, depth - 1, x);
            (&a - &b, va - vb, format!("({sa} - {sb})"))
        }
        3 | 4 => {
            let (b, vb, sb) = random(rng, depth - 1, x);
            (&a * &b, va * vb, format!("({sa} * {sb})"))
        }
        5 => {
            let (b, vb, sb) = random(rng, depth - 1, x);
            (&a / &b, va / vb, format!("({sa} / {sb})"))
        }
        6 => {
            let (p, q) = [(2, 1), (3, 1), (-1, 1), (-2, 1), (1, 2), (-1, 2), (1, 3), (3, 2), (2, 3), (4, 1)][rng.below(10) as usize];
            (a.powr(p, q), va.powf(p as f64 / q as f64), format!("({sa} ^ ({p}/{q}))"))
        }
        _ => {
            let f = FUNCTIONS[rng.below(FUNCTIONS.len() as u64) as usize];
            (a.apply(f), f.apply(va), format!("{}({sa})", f.name()))
        }
    };
    (e, if v.abs() < 1e6 { v } else { f64::NAN }, s)
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1e-300) || (a - b).abs() < 1e-12
}

#[test]
fn a_nested_product_of_shifted_coordinates_round_trips() {
    use eqfind_expr::Node;
    let x = Expr::raw(Node::Mul([Expr::raw(Node::Add([Expr::sym(0), Expr::float(0.113)].into())), Expr::float(1.71)].into()));
    let mut model = x.clone();
    for i in 1..=24 {
        let c = Expr::float((i as f64).cos());
        let shifted = Expr::raw(Node::Add([x.clone(), c.clone()].into()));
        let product = Expr::raw(Node::Mul([model, shifted].into()));
        model = Expr::raw(Node::Add([product, c].into()));
    }
    let printed = parse(&model.to_string()).unwrap();
    for v in [-0.28, -0.06, 0.12, 0.35] {
        assert!(close(model.eval_at(&[v]), printed.eval_at(&[v])));
    }
}

#[test]
fn evaluated_form_computes_the_constructed_function() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut checked = 0;
    for case in 0..60_000 {
        let x: Vec<f64> = (0..3).map(|_| if case % 2 == 0 { 0.2 + 2.5 * rng.unit() } else { -2. + 4. * rng.unit() }).collect();
        let (expr, direct, built) = random(&mut rng, 4, &x);
        if !direct.is_finite() || direct.abs() > 1e12 || direct.abs() < 1e-9 {
            continue;
        }
        assert!(!expr.has_special(), "case {case}: {built} is {direct} at {x:?} but became {expr}");
        let value = expr.eval_at(&x);
        assert!(close(value, direct), "case {case}: {built} is {direct} at {x:?}, but {expr} gives {value}");
        checked += 1;
    }
    assert!(checked > 20_000, "only {checked} informative cases");
}

#[test]
fn tree_text_round_trips_and_plain_text_keeps_the_function() {
    let mut rng = Rng(0x0123_4567_89AB_CDEF);
    let (mut checked, mut identical) = (0, 0);
    for case in 0..40_000 {
        let x = [0.7, 1.3, 2.1];
        let (expr, value, _) = random(&mut rng, 4, &x);
        if expr.has_special() {
            continue;
        }
        let tree = format!("{expr:#}");
        let back = parse(&tree).unwrap_or_else(|e| panic!("case {case}: {tree}: {e}"));
        assert_eq!(back, expr, "case {case}: {tree} parsed as {back:#}");
        let text = expr.to_string();
        let reread = parse(&text).unwrap_or_else(|e| panic!("case {case}: {text}: {e}"));
        identical += usize::from(reread == expr);
        if value.is_finite() && value.abs() < 1e12 && value.abs() > 1e-9 {
            let (first, second) = (expr.eval_at(&x), reread.eval_at(&x));
            assert!(close(first, second), "case {case}: {text} is {first} but reads back as {reread} = {second}");
        }
        checked += 1;
    }
    assert!(checked > 30_000);
    assert!(identical * 10 > checked * 9, "{identical} of {checked} texts read back as the same tree");
}

#[test]
fn floats_round_trip_exactly_and_keep_the_formula_approximate() {
    for x in [0.1, 1e-7, 123456789.123, 1e21, 5e-324, 0.233397672499999, -2.5] {
        let e = &Expr::float(x) * &Expr::sym(0) + Expr::float(x);
        let back = parse(&e.to_string()).unwrap();
        assert_eq!(back, e, "{e}");
        assert!(back.has_float());
    }
    assert!(!parse("3*x0/2 + sqrt(2)").unwrap().has_float());
}

#[test]
fn automatic_evaluation_is_sympys() {
    let tree = |s: &str| parse(s).unwrap();
    let same = |a: &str, b: &str| assert_eq!(tree(a), tree(b), "{a} vs {b}");
    let apart = |a: &str, b: &str| assert_ne!(tree(a), tree(b), "{a} vs {b}");
    same("x0 + x1", "x1 + x0");
    same("x0*x0", "x0**2");
    same("sqrt(x0)*sqrt(x0)", "x0");
    same("x0/x0", "1");
    same("x0 - x0", "0");
    same("-(x0 - x1)", "x1 - x0");
    same("sin(-x0)", "-sin(x0)");
    same("cos(x1 - x0)", "cos(x0 - x1)");
    same("sin(x1 - x0)", "-sin(x0 - x1)");
    same("exp(log(x0))", "x0");
    same("exp(2*log(x0))", "x0**2");
    same("log(exp(x0))", "x0");
    same("sqrt(x0**2)", "Abs(x0)");
    same("Abs(x0)**2", "x0**2");
    same("(x0**2)**(3/2)", "x0**2*Abs(x0)");
    same("Abs(x0)**3", "x0**2*Abs(x0)");
    same("exp(x0)**2", "exp(2*x0)");
    same("exp(x0)*exp(2*x0)", "exp(3*x0)");
    same("sqrt(8)", "2*sqrt(2)");
    same("sqrt(2)*sqrt(2)", "2");
    same("sqrt(12)*sqrt(3)", "6");
    same("2**(-1/2)", "sqrt(2)/2");
    same("(4*x0)**(1/2)", "2*sqrt(x0)");
    same("(x0*x1)**2", "x0**2*x1**2");
    same("1/(1/x0)", "x0");
    same("x0**(1/2)*x0**(3/2)", "x0**2");
    same("E**x0", "exp(x0)");
    same("log(1/2)", "-log(2)");
    same("sin(pi/2) + cos(pi) + sin(pi/6)", "1/2");
    same("sin(asin(x0)) + tan(atan(x1))", "x0 + x1");
    same("cos(asin(x0))", "sqrt(1 - x0**2)");
    same("Abs(-3*x0)", "3*Abs(x0)");
    same("2*x0*3/x0", "6");
    same("0.5*x0 + 0.5*x0", "1.0*x0");
    same("(x0 + 1)*(x0 + 1)", "(x0 + 1)**2");
    same("3*(x0 + 1)/3", "x0 + 1");
    same("sqrt(x0)**2", "x0");
    same("(x0**4)**(1/2)", "x0**2");
    same("2*(x0 + x1)", "2*x0 + 2*x1");
    same("-(x0 + 1)", "-x0 - 1");
    same("1/(2*x0 + 2*x1)", "1/(2*(x0 + x1))");
    apart("x2*(2*x0 + 2*x1)", "2*x2*(x0 + x1)");
    apart("x0*(x1 + 1)", "x0*x1 + x0");
    apart("sqrt(4*x0 + 4)", "2*sqrt(x0 + 1)");
    apart("(x1 - x0)**2", "(x0 - x1)**2");
    apart("exp(x0)*exp(x1)", "exp(x0 + x1)");
    same("exp(2.5 + x0)", "exp(2.5)*exp(x0)");
    same("exp(log(x0) + x1)", "x0*exp(x1)");
    same("cos(x0 - pi/2)", "sin(x0)");
    same("sin(x0 + x1 + pi/2)", "cos(x0 + x1)");
    apart("(x0*x1)**(1/2)", "sqrt(x0)*sqrt(x1)");
    apart("log(x0**2)", "2*log(x0)");
    apart("log(2*x0)", "log(2) + log(x0)");
    apart("(x0**3)**(1/3)", "x0");
    apart("x0**2/Abs(x0)", "Abs(x0)");
    apart("sign(x0)**(-2)", "1");
    apart("2.0*x0", "2*x0");
    apart("x0**0.0", "1");
    apart("x0**1.0", "x0");
    apart("Abs(x0)**2.0", "x0**2");
    same("x0 + 0.0", "x0");
    same("0.0*x0", "0");
}

#[test]
fn text_is_sympys() {
    let shown = |s: &str| parse(s).unwrap().to_string();
    assert_eq!(shown("x0*x1**2*5*x2"), "5*x0*x1**2*x2");
    assert_eq!(shown("x0*x1*x4**2/(x2*x3**2*(1 - x4**2)**2)"), "x0*x1*x4**2/(x2*x3**2*(1 - x4**2)**2)");
    assert_eq!(shown("3*x0/2"), "3*x0/2");
    assert_eq!(shown("1/sqrt(x0)"), "1/sqrt(x0)");
    assert_eq!(shown("x0**(-2)"), "x0**(-2)");
    assert_eq!(shown("x1/x0**2"), "x1/x0**2");
    assert_eq!(shown("-x0 - x1"), "-x0 - x1");
    assert_eq!(shown("x0**2 + x0 + 1"), "x0**2 + x0 + 1");
    assert_eq!(shown("asin(sqrt(x0/(x1 + 1)))"), "asin(sqrt(x0/(x1 + 1)))");
    assert_eq!(shown("exp(-x0**2/2)/sqrt(2*pi)"), "sqrt(2)*exp(-x0**2/2)/(2*sqrt(pi))");
    assert_eq!(shown("(x0 + 1)**(1/3)"), "(x0 + 1)**(1/3)");
    assert_eq!(shown("2**x0"), "2**x0");
    assert_eq!(shown("x0 - (x1 - x2)"), "x0 - x1 + x2");
    assert_eq!(shown("-(x0 + x1)*x2"), "x2*(-x0 - x1)");
    assert_eq!(shown("(x0 - 1)/(x1 + 2) - 3/x0"), "(x0 - 1)/(x1 + 2) - 3/x0");
    assert_eq!(shown("x0**x1/2"), "x0**x1/2");
    assert_eq!(shown("-x0**2"), "-x0**2");
    assert_eq!(shown("(-x0)**2"), "x0**2");
    assert_eq!(shown("2*(x0 + x1)"), "2*x0 + 2*x1");
    assert_eq!(shown("x2*(2*x0 + 2*x1)"), "x2*(2*x0 + 2*x1)");
    assert_eq!(shown("sqrt(4*x0 + 4)"), "sqrt(4*x0 + 4)");
    assert_eq!(shown("exp(x0)*exp(x1)"), "exp(x0)*exp(x1)");
    assert_eq!(shown("(x0*x1)**(1/2)"), "sqrt(x0*x1)");
    assert_eq!(shown("0.25 - 1.5*x1 + 2.5*x0"), "2.5*x0 - 1.5*x1 + 0.25");
    assert_eq!(shown("x0**0.0"), "x0**0.0");
    assert_eq!(shown("1.0*x0"), "1.0*x0");
}

#[test]
fn integer_roots_share_one_base_per_exponent_as_in_sympy() {
    let shown = |s: &str| parse(s).unwrap().to_string();
    assert_eq!(shown("sqrt(2)*sqrt(3)"), "sqrt(6)");
    assert_eq!(shown("sqrt(6)*sqrt(2)"), "2*sqrt(3)");
    assert_eq!(shown("sqrt(3/5)"), "sqrt(15)/5");
    assert_eq!(shown("2**(1/3)*sqrt(2)"), "2**(5/6)");
    assert_eq!(shown("6**(1/3)*sqrt(6)"), "6**(5/6)");
    assert_eq!(shown("sqrt(12)"), "2*sqrt(3)");
    assert_eq!(shown("4**(1/3)"), "2**(2/3)");
    assert_eq!(shown("18**(1/3)*12**(1/3)"), "6");
    assert_eq!(shown("sqrt(5)*sqrt(17)*sqrt(23)*sqrt(199)"), "sqrt(389045)");
    assert_eq!(shown("sqrt(6*x0)"), "sqrt(6)*sqrt(x0)");
    assert_eq!(shown("sqrt(x0/6)"), "sqrt(6)*sqrt(x0)/6");
    assert_eq!(shown("(2/3)**(3/2)"), "2*sqrt(6)/9");
    assert_eq!(shown("6**(-1/3)"), "6**(2/3)/6");
    assert_eq!(shown("sqrt(2)*sqrt(3)*x0*sqrt(5)"), "sqrt(30)*x0");
    assert_eq!(shown("2**(1/4)*3**(1/4)*sqrt(5)"), "sqrt(5)*6**(1/4)");
    assert_eq!(parse("sqrt(2)*sqrt(3)").unwrap().count_ops(), 2);
}

#[test]
fn invalid_real_values_are_marked_not_hidden() {
    for text in ["1/0", "sqrt(-1)", "log(-2)", "0**(-1)", "x0 + zoo", "nan*x0"] {
        assert!(parse(text).unwrap().has_special(), "{text}");
    }
    let root = parse("(-8)**(1/3)").unwrap();
    assert_eq!(root.to_string(), "2*(-1)**(1/3)");
    assert!(root.eval_at(&[]).is_nan());
    let e = parse("log(x0) + sqrt(x1)").unwrap();
    assert!(!e.has_special());
    assert!(e.eval_at(&[-1., 1.]).is_nan());
    assert!(parse("sign(x0)").unwrap().eval_at(&[0.]) == 0.);
}

#[test]
fn derivative_agrees_with_central_differences() {
    let mut rng = Rng(77);
    let mut checked = 0;
    for _ in 0..4_000 {
        let x: Vec<f64> = (0..3).map(|_| 0.4 + 1.2 * rng.unit()).collect();
        let (expr, value, _) = random(&mut rng, 3, &x);
        if !value.is_finite() || value.abs() > 1e6 || expr.has_fun(Fun::Sign) || expr.has_fun(Fun::Abs) {
            continue;
        }
        let d = expr.diff(eqfind_expr::Sym(0));
        let h = 1e-6;
        let (mut hi, mut lo) = (x.clone(), x.clone());
        hi[0] += h;
        lo[0] -= h;
        let numeric = (expr.eval_at(&hi) - expr.eval_at(&lo)) / (2. * h);
        let exact = d.eval_at(&x);
        if !numeric.is_finite() || !exact.is_finite() || numeric.abs() > 1e6 {
            continue;
        }
        assert!((numeric - exact).abs() <= 1e-4 * (1. + exact.abs()), "d/dx0 {expr} = {d}: {exact} vs {numeric}");
        checked += 1;
    }
    assert!(checked > 1_000);
    for (text, expected) in [("asin(x0/2)", "1/(2*sqrt(1 - x0**2/4))"), ("atan(x0**2)", "2*x0/(x0**4 + 1)"), ("acos(x0)", "-1/sqrt(1 - x0**2)")] {
        let (d, want) = (parse(text).unwrap().diff(eqfind_expr::Sym(0)), parse(expected).unwrap());
        assert!((d.eval_at(&[0.3]) - want.eval_at(&[0.3])).abs() < 1e-14, "{text}: {d}");
    }
}

#[test]
fn expansion_and_fractions_preserve_values() {
    let e = parse("(x0 + 2*x1)**3*(x0 - 1)/(x1 + x0**2) + 1/x0").unwrap();
    let point = [0.7, 1.9];
    let expanded = e.expand();
    assert!((expanded.eval_at(&point) - e.eval_at(&point)).abs() < 1e-12);
    let (n, d) = e.numer_denom();
    assert!(((n.eval_at(&point) / d.eval_at(&point)) - e.eval_at(&point)).abs() < 1e-12);
    assert_eq!(parse("(x0 + 1)**2").unwrap().expand(), parse("x0**2 + 2*x0 + 1").unwrap());
    assert_eq!(parse("exp(x0 + x1)").unwrap().expand(), parse("exp(x0)*exp(x1)").unwrap());
    assert_eq!(parse("x0/x1 + 1/x1").unwrap().numer_denom(), (parse("x0 + 1").unwrap(), parse("x1").unwrap()));
    assert_eq!(parse("x0/x1 + 1/x1").unwrap().fraction(), (parse("x0/x1 + 1/x1").unwrap(), Expr::one()));
    assert_eq!(parse("exp(-x0)").unwrap().fraction(), (Expr::one(), parse("exp(x0)").unwrap()));
}

#[test]
fn columns_and_points_agree() {
    let e = parse("x0*sin(x1)/(1 + x0**2) - sqrt(x1) + 2.5*x0**3").unwrap();
    let (a, b): (Vec<f64>, Vec<f64>) = (0..64).map(|i| (0.1 * i as f64 - 2., 0.05 * i as f64 + 0.01)).unzip();
    let column = e.eval_cols(&[&a, &b], 64);
    for i in 0..64 {
        assert_eq!(column[i].to_bits(), e.eval_at(&[a[i], b[i]]).to_bits());
    }
    let (program, values) = eqfind_expr::Program::parametric(&e);
    assert_eq!(values, vec![2.5]);
    let moved = program.run(&[&a, &b], 64, &[3.5]);
    let direct = parse("x0*sin(x1)/(1 + x0**2) - sqrt(x1) + 3.5*x0**3").unwrap().eval_cols(&[&a, &b], 64);
    assert_eq!(moved, direct);
}

#[test]
fn parametric_columns_cross_tile_boundaries_without_losing_rows() {
    let e = parse("1.25*x0*sin(x1) + x1/(1+x0**2) - sqrt(x0+2)").unwrap();
    let (program, _) = eqfind_expr::Program::parametric(&e);
    let n = 13_003;
    let (x, y): (Vec<_>, Vec<_>) = (0..n).map(|i| ((i % 73) as f64 / 31. - 1., i as f64 / 750.)).unzip();
    let result = program.run(&[&x, &y], n, &[-0.75]);
    for (i, &v) in result.iter().enumerate() {
        assert_eq!(v.to_bits(), program.at(&[x[i], y[i]], &[-0.75]).to_bits());
    }
    assert_eq!(result.len(), n);
    assert!(program.run(&[&[], &[]], 0, &[-0.75]).is_empty());
    assert_eq!(Expr::sym(0).eval_cols(&[&x], n), x);
}

#[test]
fn column_kernels_keep_ieee_edges_and_power_order() {
    let xs = [-0., 0., -1., 1., 1.1, -2.7, 1e-26, 1e26, f64::MIN_POSITIVE, f64::MAX, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 0.1, 0.2, 0.3, -0., -1.1, 0.7];
    let check = |e: Expr, expected: &dyn Fn(f64) -> f64| {
        let ys = e.eval_cols(&[&xs], xs.len());
        for (i, &x) in xs.iter().enumerate() {
            let y = expected(x);
            assert!(ys[i].to_bits() == y.to_bits() || (ys[i].is_nan() && y.is_nan()), "{e} at {x}: {} != {y}", ys[i]);
        }
    };
    for f in Fun::ALL {
        check(Expr::raw(eqfind_expr::Node::Fun(f, Expr::sym(0))), &|x| f.apply(x));
    }
    for k in [13, -13] {
        check(Expr::raw(eqfind_expr::Node::Pow(Expr::sym(0), Expr::int(k))), &|x| {
            let x2 = x * x;
            let x4 = x2 * x2;
            let x8 = x4 * x4;
            let x13 = (x * x4) * x8;
            if k < 0 { 1. / x13 } else { x13 }
        });
    }
}

#[test]
fn column_loads_preserve_missing_inputs_and_signed_parameters() {
    let missing = Expr::sym(1).eval_cols(&[&[1., 2.]], 2);
    assert!(missing[0].is_nan() && missing[1].is_nan());
    let (p, _) = eqfind_expr::Program::parametric(&Expr::float(2.5));
    let out: [f64; 3] = p.run(&[], 3, &[-0.]).try_into().unwrap();
    assert_eq!(out.map(f64::to_bits), [(-0f64).to_bits(); 3]);
}

#[test]
fn subtractions_keep_parameter_order_and_left_association() {
    use eqfind_expr::{Node, Program};
    let neg = Expr::raw(Node::Mul([Expr::int(-1), Expr::sym(0)].into()));
    let sum = Expr::raw(Node::Add([neg, Expr::float(-2.5), Expr::sym(1), Expr::float(1.5)].into()));
    let (p, values) = Program::parametric(&sum);
    assert_eq!(values, [2.5, 1.5]);
    // At 1e17 the +2 rounds away before the two subtractions.
    let ys = p.run(&[&[1e17, 3.], &[1e17, 4.]], 2, &[1., 2.]);
    assert_eq!(ys, [-1., 2.]);
}
