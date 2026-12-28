use eqfind_evolve::{Data, Fit, Model, Op, Sums, Tree};

fn columns() -> Vec<Vec<f64>> {
    let a: Vec<f64> = (0..37).map(|i| 0.4 + 0.07 * i as f64).collect();
    let b: Vec<f64> = (0..37).map(|i| 2.9 - 0.05 * i as f64 + 0.3 * (i % 5) as f64).collect();
    vec![a, b]
}

type Unary = fn(f64, f64) -> f64;
type Binary = fn(f64, f64, f64) -> f64;

fn postfix(program: &[(Op, f64)]) -> Tree {
    Tree::from_postfix(program.iter().copied()).unwrap()
}

#[test]
fn every_instruction_evaluates_its_formula() {
    let x = columns();
    let y = vec![0.0; 37];
    let mut data = Data::new(&y, &x);
    let k = 1.75;
    let unary: [(Op, Unary); 13] = [
        (Op::Shift, |b, k| b + k),
        (Op::Gain, |b, k| b * k),
        (Op::Power, |b, k| b.powf(k)),
        (Op::Square, |b, _| b * b),
        (Op::Cube, |b, _| b * b * b),
        (Op::Inv, |b, _| 1.0 / b),
        (Op::Root, |b, _| b.sqrt()),
        (Op::Log, |b, _| b.ln()),
        (Op::Exp, |b, _| b.exp()),
        (Op::Sin, |b, _| b.sin()),
        (Op::Cos, |b, _| b.cos()),
        (Op::Tanh, |b, _| b.tanh()),
        (Op::Abs, |b, _| b.abs()),
    ];
    for (op, formula) in unary {
        data.eval(&postfix(&[(Op::Var, 1.0), (op, k)]));
        let expected: Vec<f64> = x[1].iter().map(|&b| formula(b, k)).collect();
        assert_eq!(data.value(1), expected, "{op:?}");
    }
    let binary: [(Op, Binary); 3] = [(Op::Add, |a, b, k| k.mul_add(b, a)), (Op::Mul, |a, b, _| a * b), (Op::Div, |a, b, _| a / b)];
    for (op, formula) in binary {
        data.eval(&postfix(&[(Op::Var, 0.0), (Op::Var, 1.0), (op, k)]));
        let expected: Vec<f64> = x[0].iter().zip(&x[1]).map(|(&a, &b)| formula(a, b, k)).collect();
        assert_eq!(data.value(2), expected, "{op:?}");
    }
}

#[test]
fn power_of_a_non_positive_base_is_nan() {
    let x = vec![vec![-1.0, 0.0, 4.0]];
    let y = [0.0; 3];
    let mut data = Data::new(&y, &x);
    data.eval(&postfix(&[(Op::Var, 0.0), (Op::Power, 0.5)]));
    let value = data.value(1);
    assert!(value[0].is_nan() && value[1].is_nan());
    assert_eq!(value[2], 2.0);
}

#[test]
fn adjoints_are_derivatives_of_the_result() {
    let x = columns();
    let y = vec![0.0; 37];
    let mut data = Data::new(&y, &x);
    let quotient = postfix(&[
        (Op::Var, 0.0),
        (Op::Tanh, 1.0),
        (Op::Power, 1.3),
        (Op::Var, 1.0),
        (Op::Gain, 2.0),
        (Op::Cos, 1.0),
        (Op::Mul, 1.0),
        (Op::Var, 0.0),
        (Op::Var, 1.0),
        (Op::Add, -3.0),
        (Op::Abs, 1.0),
        (Op::Var, 1.0),
        (Op::Root, 1.0),
        (Op::Add, 1.0),
        (Op::Div, 1.0),
    ]);
    let sum = postfix(&[
        (Op::Var, 0.0),
        (Op::Gain, -1.0),
        (Op::Exp, 1.0),
        (Op::Var, 1.0),
        (Op::Log, 1.0),
        (Op::Cube, 1.0),
        (Op::Add, 1.0),
        (Op::Var, 0.0),
        (Op::Inv, 1.0),
        (Op::Square, 1.0),
        (Op::Var, 1.0),
        (Op::Shift, 0.5),
        (Op::Sin, 1.0),
        (Op::Mul, 1.0),
        (Op::Add, 1.0),
    ]);
    for tree in [quotient, sum] {
        let root = tree.len() - 1;
        data.eval(&tree);
        data.reverse(&tree);
        let adjoints: Vec<Vec<f64>> = (0..root).map(|j| data.adjoint(j).to_vec()).collect();
        let step = 1e-6;
        for (j, adjoint) in adjoints.iter().enumerate() {
            let shifted = |h: f64, data: &mut Data| {
                let probe = tree.replace(j, &tree.branch(j).unary(Op::Shift, h));
                data.eval(&probe);
                data.value(root + 1).to_vec()
            };
            let (up, down) = (shifted(step, &mut data), shifted(-step, &mut data));
            for ((&u, &d), &a) in up.iter().zip(&down).zip(adjoint) {
                let slope = (u - d) / (2.0 * step);
                assert!((slope - a).abs() <= 1e-6 * (1.0 + a.abs()), "instruction {j}: {slope} vs {a}");
            }
        }
    }
}

#[test]
fn fit_projects_the_target_on_the_expression() {
    let x = columns();
    let centre = x[0].iter().sum::<f64>() / 37.0;
    let y: Vec<f64> = x[0].iter().map(|&a| -2.5 * (a - centre)).collect();
    let data = Data::new(&y, &x);
    for sums in [Sums::Blocked, Sums::Fused] {
        let fit = data.fit(&x[0], sums);
        assert!(fit.loss < 1e-28, "{}", fit.loss);
        assert!((fit.gain + 2.5).abs() < 1e-14 && (fit.bias - 2.5 * centre).abs() < 1e-14);
        let partial = data.fit(&x[1], sums);
        assert!(partial.loss > 1e-3 && partial.loss < 1.0);
        assert_eq!(data.fit(&[3.0; 37], sums), Fit::default());
    }
    assert_eq!(Fit::default().loss, 2.0);
}

#[test]
fn refine_recovers_constants_and_prune_drops_dead_branches() {
    let x = columns();
    let law: Vec<f64> = x[0].iter().zip(&x[1]).map(|(&a, &b)| (0.8 * a).sin() / (b + 1.5)).collect();
    let mean = law.iter().sum::<f64>() / 37.0;
    let y: Vec<f64> = law.iter().map(|&v| v - mean).collect();
    let mut data = Data::new(&y, &x);
    let start = postfix(&[(Op::Var, 0.0), (Op::Gain, 1.0), (Op::Sin, 1.0), (Op::Var, 1.0), (Op::Shift, 1.0), (Op::Div, 1.0)]);
    let mut model = Model::new(start);
    data.refine(&mut model, 60);
    let constants: Vec<f64> = model.tree.genes().iter().map(|gene| gene.k).collect();
    assert!(model.fit.loss < 1e-20, "{}", model.fit.loss);
    assert!((constants[1] - 0.8).abs() < 1e-8 && (constants[4] - 1.5).abs() < 1e-8);
    assert!((model.fit.gain - 1.0).abs() < 1e-8);

    let padded = model.tree.binary(&Tree::var(1).unary(Op::Exp, 1.0), Op::Add, 0.0);
    let mut padded = Model::new(padded);
    data.refine(&mut padded, 0);
    data.prune(&mut padded);
    assert_eq!(padded.tree.len(), model.tree.len());
    assert!(padded.fit.loss < 1e-20);
}
