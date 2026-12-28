use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use eqfind::{Mat, Options, Program, Proposer, Request, parse_program};
use eqfind_core::check::matched;
use eqfind_core::corpus::Suite;

struct Bank {
    programs: Vec<Program>,
    calls: AtomicUsize,
}

impl Bank {
    fn new(programs: &[&str]) -> Arc<Bank> {
        let programs = programs.iter().map(|p| parse_program(&p.split_whitespace().collect::<Vec<_>>())).collect();
        Arc::new(Bank { programs, calls: AtomicUsize::new(0) })
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::Relaxed)
    }
}

impl Proposer for Bank {
    fn propose(&self, x: &Mat, _y: &[f64], request: &Request) -> Result<Vec<Program>, String> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        Ok(if x.cols() == 6 { self.programs[..self.programs.len().min(request.draws)].to_vec() } else { Vec::new() })
    }
}

fn with(bank: &Arc<Bank>) -> Options {
    Options { proposer: Some(bank.clone() as Arc<dyn Proposer + Send + Sync>), ..Options::default() }
}

#[test]
fn a_settled_table_never_reaches_the_proposer() {
    let bank = Bank::new(&["<add> x1 x2 </add>"]);
    let suite = Suite::load("feynman").unwrap();
    for index in [0, 7, 31] {
        let problem = suite.problem(index);
        let guided = eqfind::fit_with(&problem.x, &problem.y, &with(&bank)).unwrap();
        let plain = eqfind::fit(&problem.x, &problem.y).unwrap();
        assert_eq!(guided.expression, plain.expression, "{}", problem.meta.id);
    }
    assert_eq!(bank.calls(), 0, "an identity of the pipeline was put to the proposer");
}

#[test]
fn proposals_enter_the_search_once_the_algebra_fails() {
    let suite = Suite::load("phybench-sat1").unwrap();
    let problem = suite.problem(57);
    assert_eq!(problem.meta.id, "phybench_57");
    let x = &problem.x;
    let shifted: Vec<_> = problem.y.iter().zip(x.col_iter(2)).map(|(v, z)| v + z).collect();
    let y = &shifted;
    let template = "<add> x3 <mul> x1 exp <mul> <constant> x2 pow x3 2 x6 <div> x4 x5 </mul> </mul> </add>";
    let bank = Bank::new(&["<mul> <constant> x1 </mul>", template, "<add> x1 <mul> x2 x3 </mul> </add>"]);
    let guided = eqfind::fit_with(x, y, &with(&bank)).unwrap();
    assert!(bank.calls() > 0, "the proposer was never asked");
    assert_eq!(guided.method, "frontier:prior");
    assert!(matched(&guided.expression, &guided.method, x, y).is_some(), "the guided answer misses a reading: {}", guided.expression);

    let silent = Bank::new(&[]);
    let unguided = eqfind::fit_with(x, y, &with(&silent)).unwrap();
    let plain = eqfind::fit(x, y).unwrap();
    assert!(silent.calls() > 0);
    assert_eq!(unguided.expression, plain.expression);
    assert!(matched(&plain.expression, &plain.method, x, y).is_none(), "unexpected unguided match: {}", plain.expression);
}
