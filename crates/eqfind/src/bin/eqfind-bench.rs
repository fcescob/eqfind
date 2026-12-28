use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use eqfind::{Neural, Options, Schedule};
use eqfind_core::corpus::{Problem, Suite};
use serde_json::json;

fn run_problem(name: &str, problem: &Problem<'_>, options: &Options, repeat: usize, robust: bool) -> serde_json::Value {
    let fit = if robust { eqfind::robust::fit_with } else { eqfind::fit_with };
    let (elapsed, result) = (0..repeat)
        .map(|_| {
            let clock = Instant::now();
            let result = fit(&problem.x, &problem.y, options);
            let elapsed = clock.elapsed();
            if options.schedule == Schedule::Concurrent {
                eqfind::schedule::settle();
            }
            (elapsed, result)
        })
        .min_by_key(|(elapsed, _)| *elapsed)
        .expect("at least one fit");
    let mut row = json!({"suite": name, "id": problem.meta.id, "seconds": elapsed.as_secs_f64()});
    match result {
        Ok(formula) => {
            if let Some((text, analytic)) = eqfind::prediction_text(&formula, robust) {
                row["equation"] = json!(text);
                if let Some(law) = analytic {
                    row["analytic_expression"] = json!(law);
                }
            } else {
                row["error"] = json!("cannot export prediction in the portable formula format");
            }
            row["method"] = json!(formula.method);
            row["kind"] = json!(formula.kind.name());
        }
        Err(e) => row["error"] = json!(e.to_string()),
    }
    row
}

fn side_by_side(jobs: usize, picked: &[usize], fit: impl Fn(usize) -> serde_json::Value + Sync) -> Result<Vec<serde_json::Value>, rayon::ThreadPoolBuildError> {
    let next = AtomicUsize::new(0);
    let work = || {
        let mut rows = Vec::new();
        while let Some(&i) = picked.get(next.fetch_add(1, Ordering::Relaxed)) {
            rows.push((i, fit(i)));
        }
        rows
    };
    let workers = jobs.min(picked.len()).max(1);
    let pools = (0..workers).map(|_| rayon::ThreadPoolBuilder::new().num_threads(1).build()).collect::<Result<Vec<_>, _>>()?;
    let mut rows: Vec<(usize, serde_json::Value)> = std::thread::scope(|scope| {
        let running: Vec<_> = pools.iter().map(|pool| scope.spawn(|| pool.install(work))).collect();
        running.into_iter().flat_map(|worker| worker.join().expect("a fit panicked")).collect()
    });
    rows.sort_unstable_by_key(|(i, _)| *i);
    Ok(rows.into_iter().map(|(_, row)| row).collect())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let (mut jobs, mut repeat, mut out, mut only, mut suites) = (1usize, 1usize, None, None, Vec::new());
    let mut weights: Option<PathBuf> = None;
    let mut options = Options::default();
    let mut robust = false;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--jobs" => jobs = args.next().ok_or("--jobs needs a number")?.parse()?,
            "--concurrent" => options.schedule = Schedule::Concurrent,
            "--robust" => robust = true,
            "--no-frontier" => options.frontier = false,
            "--no-extend" => options.extend = false,
            "--weights" => weights = Some(args.next().ok_or("--weights needs a file or directory")?.into()),
            "--repeat" => repeat = args.next().ok_or("--repeat needs a number")?.parse::<usize>()?.max(1),
            "--out" => out = Some(args.next().ok_or("--out needs a path")?),
            "--only" => only = Some(args.next().ok_or("--only needs a problem id")?),
            _ => suites.push(arg),
        }
    }
    if suites.is_empty() {
        return Err(
            "usage: eqfind-bench [--jobs N] [--repeat N] [--concurrent] [--no-frontier] [--no-extend] [--robust | --weights DIR] [--out FILE] [--only ID] SUITE [SUITE ...]"
                .into(),
        );
    }
    if robust && weights.is_some() {
        return Err("--robust cannot use --weights".into());
    }
    rayon::ThreadPoolBuilder::new().num_threads(jobs).build_global()?;
    if let Some(path) = weights {
        options.proposer = Some(Arc::new(Neural::open(&path)?));
    }
    let mut sink: Box<dyn Write> = match out {
        Some(path) => Box::new(std::io::BufWriter::new(std::fs::File::create(path)?)),
        None => Box::new(std::io::stdout().lock()),
    };
    for name in &suites {
        let suite = Suite::load(name)?;
        let picked: Vec<usize> = (0..suite.len()).filter(|&i| only.as_deref().is_none_or(|id| suite.meta(i).id == id)).collect();
        let started = Instant::now();
        let fit = |i: usize| run_problem(name, &suite.problem(i), &options, repeat, robust);
        let rows: Vec<serde_json::Value> = match options.schedule {
            Schedule::Sequential => side_by_side(jobs, &picked, fit)?,
            Schedule::Concurrent => picked.iter().map(|&i| fit(i)).collect(),
        };
        let total: f64 = rows.iter().map(|r| r["seconds"].as_f64().unwrap()).sum();
        for row in &rows {
            writeln!(sink, "{row}")?;
        }
        eprintln!("{name}: {} tables, fit time {total:.3}s, wall {:.3}s", rows.len(), started.elapsed().as_secs_f64());
    }
    Ok(())
}
