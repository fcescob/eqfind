use eqfind_core::expr::parse;
use eqfind_core::schedule::Schedule;
use eqfind_core::{Columns, Mat};
use eqfind_graph::{Outcome, search, search_with};
use eqfind_npyrand::Generator;

fn table(law: &str, rows: usize, seed: u64) -> (Mat, Vec<f64>) {
    let expr = parse(law).unwrap();
    let d = expr.inputs_used().last().unwrap() + 1;
    let x = Mat::from_vec(rows, d, Generator::new(seed).uniform_vec(0.5, 2.5, rows * d));
    let y = Columns::new(&x).eval(&expr);
    (x, y)
}

fn printed(outcome: &Outcome) -> String {
    let shortlist: Vec<String> = outcome.posterior.iter().map(|h| format!("{} {} {:e}", h.method, h.expression, h.probability)).collect();
    format!("{} {} {:e}\n{}", outcome.method, outcome.expression, outcome.error, shortlist.join("\n"))
}

#[test]
fn a_concurrent_search_answers_as_the_sequential_one() {
    let laws = [
        "x0*x1 + 2*x2",
        "1.3*x0*exp(-0.7*x1) + 0.25",
        "sqrt(x0**2 + x1**2 - 0.4*x0*x1*cos(x2))",
        "log(x0 + x1**2)*x2 - x0/x1",
        "sin(3*x0*x1)/(1 + x2**2) + tanh(x3 - x0)",
        "floor(3*x0) + x1",
    ];
    for (seed, law) in laws.iter().enumerate() {
        let (x, y) = table(law, 96, 7 + seed as u64);
        let sequential = search_with(&x, &y, Schedule::Sequential).unwrap();
        let concurrent = search_with(&x, &y, Schedule::Concurrent).unwrap();
        assert_eq!(printed(&concurrent), printed(&sequential), "{law}");
        assert_eq!(printed(&search(&x, &y).unwrap()), printed(&sequential), "{law}");
    }
}

#[test]
fn a_law_in_the_shortlist_is_the_posterior_mode() {
    for law in ["x0*x1 + 2*x2", "1.3*x0*exp(-0.7*x1) + 0.25"] {
        let (x, y) = table(law, 96, 3);
        let outcome = search(&x, &y).unwrap();
        let truth = parse(law).unwrap();
        let (fresh, expected) = table(law, 64, 99);
        let cols = Columns::new(&fresh);
        for (found, wanted) in cols.eval(&outcome.expression).iter().zip(&expected) {
            assert!((found - wanted).abs() <= 1e-9 * wanted.abs().max(1.), "{law}: {} for {truth}", outcome.expression);
        }
        assert!(outcome.error <= 1e-9, "{law}: audit error {}", outcome.error);
        let total: f64 = outcome.posterior.iter().map(|h| h.probability).sum();
        assert!((total - 1.).abs() < 1e-9, "{law}: probabilities sum to {total}");
        assert_eq!(outcome.posterior[0].method, outcome.method, "{law}");
    }
}
