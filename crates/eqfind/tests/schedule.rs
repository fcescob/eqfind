use eqfind::{Options, Schedule, fit_with};
use eqfind_core::corpus::Suite;

fn printed(table: &str, options: &Options, x: &eqfind::Mat, y: &[f64]) -> String {
    let model = fit_with(x, y, options).unwrap_or_else(|e| panic!("{table}: {e}"));
    format!("{} {} {}", model.method, model.kind.name(), model.expression)
}

fn agree(suite: &str, tables: std::ops::Range<usize>, frontier: bool) {
    let suite = Suite::load(suite).unwrap();
    for i in tables {
        let problem = suite.problem(i);
        let table = &problem.meta.id;
        let sequential = printed(table, &Options { schedule: Schedule::Sequential, frontier, ..Options::default() }, &problem.x, &problem.y);
        let concurrent = printed(table, &Options { schedule: Schedule::Concurrent, frontier, ..Options::default() }, &problem.x, &problem.y);
        assert_eq!(concurrent, sequential, "{table}");
    }
    eqfind::schedule::settle();
}

#[test]
fn the_pipeline_answers_the_same_under_both_schedules() {
    agree("blind-tensor", 0..60, false);
    agree("bonus", 0..20, false);
}

#[test]
fn the_default_search_answers_the_same_under_both_schedules() {
    agree("blind-tensor", 20..32, true);
}
