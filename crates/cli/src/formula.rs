//! Fit, save and evaluate a formula on a table.

use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::Arc;

use eqfind_core::check;
use eqfind_core::linalg::{allclose, mean};
use eqfind_core::{Columns, Mat};
use eqfind_npyrand::{Generator, SeedSequence};
use eqfind_weighted::blas::norm;
use eqfind_weighted::estimate;

use crate::cli::Options;
use crate::csvio::{Table, read_csv, read_output, rows_csv};
use crate::evaluate::{FIT_DEPTH, MAX_LENGTH, REPLAY_DEPTH, evaluate};
use crate::fault::{Fault, Outcome};
use crate::json::Value;
use crate::numpy::scalar_square;
use crate::pytext::{MAX_INT_DIGITS, is_identifier, is_word, number, printable, repr};
use crate::store;
use crate::sympy::Linear;

#[derive(Clone, Debug)]
pub(crate) struct Report {
    status: &'static str,
    pub(crate) title: String,
    pub(crate) lines: Vec<String>,
    pub(crate) rest: Vec<(String, Value)>,
}

impl Report {
    pub(crate) fn document(&self) -> Value {
        let mut members = vec![
            ("status".to_owned(), Value::str(self.status)),
            ("title".to_owned(), Value::str(&self.title)),
            ("lines".to_owned(), Value::List(self.lines.iter().map(Value::str).collect())),
        ];
        members.extend(self.rest.iter().cloned());
        Value::Dict(members)
    }

    pub(crate) fn get(&self, key: &str) -> Option<&Value> {
        self.rest.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
}

#[derive(Clone, Copy, Debug)]
struct Score {
    rows: usize,
    rmse: f64,
    max_error: f64,
    r2: Option<f64>,
}

impl Score {
    fn document(&self) -> Value {
        Value::Dict(vec![
            ("rows".into(), Value::int(self.rows)),
            ("rmse".into(), Value::Float(self.rmse)),
            ("max_error".into(), Value::Float(self.max_error)),
            ("r2".into(), Value::optional(self.r2)),
        ])
    }
}

fn score(pred: &[f64], y: &[f64]) -> Score {
    let peak = |v: &[f64]| v.iter().fold(0f64, |m, x| m.max(x.abs()));
    let scale = peak(y).max(peak(pred));
    let rows = y.len();
    if scale == 0. {
        return Score { rows, rmse: 0., max_error: 0., r2: None };
    }
    let mut observed: Vec<f64> = y.iter().map(|v| v / scale).collect();
    let residual: Vec<f64> = pred.iter().zip(&observed).map(|(p, o)| p / scale - o).collect();
    let root = (rows as f64).sqrt();
    let rms = norm(&residual) / root;
    let deviation = if y.iter().all(|v| *v == y[0]) {
        0.
    } else {
        let center = mean(&observed);
        for t in &mut observed {
            *t -= center;
        }
        norm(&observed) / root
    };
    let r2 = (deviation != 0.).then(|| 1. - scalar_square(rms / deviation)).filter(|r2| r2.is_finite());
    Score { rows, rmse: rms * scale, max_error: peak(&residual) * scale, r2 }
}

fn shown(value: &Value) -> Outcome<String> {
    value.to_float().map(number)
}

fn metrics(label: &str, score: &Value) -> Outcome<String> {
    let r2 = match score.item("r2")? {
        Value::Null => String::new(),
        value => format!("   R² {}", shown(value)?),
    };
    Ok(format!("{label} ({})   RMSE {}   max |error| {}{r2}", score.item("rows")?.text(), shown(score.item("rmse")?)?, shown(score.item("max_error")?)?))
}

fn display(expression: &str, names: &[String]) -> Outcome<String> {
    let chars: Vec<char> = expression.chars().collect();
    let mut out = String::with_capacity(expression.len());
    let mut at = 0;
    while at < chars.len() {
        let starts_token = chars[at] == 'x' && (at == 0 || !is_word(chars[at - 1]));
        let digits = chars[at + 1..].iter().take_while(|c| c.is_ascii_digit()).count();
        let end = at + 1 + digits;
        if !starts_token || digits == 0 || chars.get(end).is_some_and(|c| is_word(*c)) {
            out.push(chars[at]);
            at += 1;
            continue;
        }
        if digits > MAX_INT_DIGITS {
            return Err(Fault::value(format!("exceeds the limit ({MAX_INT_DIGITS} digits) for integer conversion: value has {digits} digits")));
        }
        let index: String = chars[at + 1..end].iter().collect();
        match index.parse::<usize>().ok().and_then(|i| names.get(i)) {
            Some(name) if is_identifier(name) => out.push_str(name),
            Some(name) => {
                out.push('`');
                out.push_str(&name.replace('`', "``"));
                out.push('`');
            }
            None => out.extend(&chars[at..end]),
        }
        at = end;
    }
    Ok(out)
}

fn schema(data: &Value) -> Outcome<(Vec<String>, String)> {
    let (inputs, target) = (data.item("inputs")?, data.item("target")?);
    let invalid = || Fault::value("invalid column schema in formula");
    let (Value::List(items), Value::Str(target)) = (inputs, target) else { return Err(invalid()) };
    let mut names: Vec<String> = Vec::with_capacity(items.len());
    for item in items {
        match item {
            Value::Str(name) if !name.is_empty() && printable(name) => names.push(name.clone()),
            _ => return Err(invalid()),
        }
    }
    let distinct = names.iter().enumerate().all(|(i, name)| !names[..i].contains(name));
    if !(1..=eqfind::blackbox::MAX_INPUTS).contains(&names.len()) || !distinct || target.is_empty() || !printable(target) || names.contains(target) {
        return Err(invalid());
    }
    Ok((names, target.clone()))
}

fn describe(data: &Value) -> Outcome<Report> {
    let (names, target) = schema(data)?;
    let executable = data.item("expression")?;
    let analytic = data.get("analytic_expression");
    let title = format!("{target} = {}", display(&analytic.unwrap_or(executable).text(), &names)?);
    let kind = data.item("kind")?.text();
    // The method is required model metadata. Keep it in the structured report.
    data.item("method")?;
    let summary = format!("{kind}   {} measurements", data.item("measurements")?.text());
    let mut lines = vec![summary, metrics("Training", data.item("training")?)?];
    if analytic.is_some() {
        lines.push("Analytic form shown. Predictions use the compensated expression in --json.".into());
    }
    if let Some(stats) = data.get("linear") {
        let weight = stats.item("weight")?;
        if weight.truthy() {
            lines.push(format!("Relative precision: {}. RMSE above is in unweighted response units.", weight.text()));
        }
        let gap = stats.item("runner_up_delta_bic")?;
        if *gap != Value::Null {
            lines.push(format!("{} subsets compared   ΔBIC to second: {}", stats.item("examined")?.text(), shown(gap)?));
        }
        lines.push("Coefficient ± formal SE, conditional on the selected terms:".into());
        let terms = match stats.item("terms")? {
            Value::List(items) => items,
            other => return Err(Fault::shape(format!("expected a list, got {}", other.type_name()))),
        };
        for term in terms {
            let input = term.item("input")?;
            let label = if input.truthy() { input.text() } else { "(intercept)".into() };
            lines.push(format!("  {label}   {} ± {}", shown(term.item("coefficient")?)?, shown(term.item("se")?)?));
        }
    }
    if let Some(validation) = data.get("validation") {
        lines.push(metrics("Held out", validation)?);
    } else {
        match data.get("estimated_rmse") {
            Some(estimate) if *estimate != Value::Null => lines.push(format!("Search estimate   RMSE {}", shown(estimate)?)),
            _ => lines.push("In-sample fit only. Use --test with separate data to check transfer.".into()),
        }
    }
    let Value::Dict(members) = data else { unreachable!("a payload is an object") };
    if let Some((key, _)) = members.iter().find(|(k, _)| matches!(k.as_str(), "status" | "title" | "lines")) {
        return Err(Fault::shape(format!("reserved key '{key}' in formula payload")));
    }
    Ok(Report { status: "fitted", title, lines, rest: members.clone() })
}

fn named_inputs(table: &Table, target: &str, inputs: Option<&[String]>, exclude: &[String]) -> Outcome<Vec<String>> {
    table.present(std::iter::once(target).chain(exclude.iter().map(String::as_str)))?;
    if exclude.iter().any(|name| name == target) {
        return Err(Fault::value("the target cannot also be excluded"));
    }
    let names: Vec<String> = match inputs {
        Some(inputs) => inputs.to_vec(),
        None => table.names().iter().filter(|k| *k != target && !exclude.contains(k)).cloned().collect(),
    };
    table.present(names.iter().map(String::as_str))?;
    let distinct = names.iter().enumerate().all(|(i, name)| !names[..i].contains(name));
    if names.is_empty() || names.iter().any(|k| k == target || exclude.contains(k)) || !distinct {
        return Err(Fault::value("choose distinct input columns, separate from the target and excluded names"));
    }
    Ok(names)
}

/// What a program answers for some rows: one column headed by the target. It
/// may be undefined at some, and the search does without them.
fn measure(program: &str, names: &[String], target: &str, rows: &Mat) -> Outcome<Vec<f64>> {
    let failed = |e: std::io::Error| Fault::os(&e, program);
    let mut child = Command::new(program).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().map_err(failed)?;
    let (mut stdin, request) = (child.stdin.take().expect("piped"), rows_csv(names, rows));
    // A program may answer before it has read everything, or not read at all.
    let writer = std::thread::spawn(move || stdin.write_all(request.as_bytes()));
    let done = child.wait_with_output().map_err(failed)?;
    let _ = writer.join();
    if !done.status.success() {
        let why: String = String::from_utf8_lossy(&done.stderr).trim().chars().take(300).collect();
        return Err(Fault::value(format!("{program} failed ({}): {why}", done.status)));
    }
    let table = read_output(program, done.stdout)?;
    if table.names() != [target] {
        return Err(Fault::value(format!("{program} must print a single CSV column headed {}", repr(target))));
    }
    let values = table.numbers(target)?;
    if values.len() != rows.rows() {
        return Err(Fault::value(format!("{program} printed {} values for {} rows", values.len(), rows.rows())));
    }
    Ok(values)
}

/// The law of the function behind a table, from rows a program is asked for.
fn ask(args: &Options, program: &str, names: &[String], x: &Mat, y: &[f64]) -> Outcome<Option<eqfind::Formula>> {
    let range = |name: &String| -> Outcome<(f64, f64)> {
        let wrong = || Fault::value("--measure needs --bounds with [low,high] for each input column");
        let (_, range) = args.bounds.as_deref().unwrap_or_default().iter().find(|(k, _)| k == name).ok_or_else(wrong)?;
        let Value::List(ends) = range else { return Err(wrong()) };
        let [lo, hi] = &ends[..] else { return Err(wrong()) };
        let (lo, hi) = (lo.to_float()?, hi.to_float()?);
        if lo.is_finite() && hi.is_finite() && lo < hi { Ok((lo, hi)) } else { Err(wrong()) }
    };
    let bounds = names.iter().map(range).collect::<Outcome<Vec<_>>>()?;
    let seed = args.seed.to_string().parse().map_err(|_| Fault::value("--seed must be a non-negative integer"))?;
    let mut fault = None;
    let mut sensor = |rows: &Mat| measure(program, names, &args.target, rows).map_err(|e| fault = Some(e)).ok();
    let law = eqfind::ask::ask(&mut sensor, &bounds, (x, y), args.budget.unwrap_or(eqfind::ask::BUDGET), seed);
    fault.map_or(Ok(law), Err)
}

/// A fitted model in the form the adapter needs: its text, how it was found
/// and the law itself.
struct Model {
    text: String,
    analytic: Option<String>,
    kind: &'static str,
    method: String,
    measurements: usize,
    estimated_rmse: Option<f64>,
    law: Law,
}

enum Law {
    Linear(Linear),
    Searched(eqfind_core::Expr),
}

impl Model {
    fn program(&self, x: &Mat) -> Outcome<Vec<f64>> {
        let outside = || Fault::value("prediction outside the real domain of the discovered formula");
        match &self.law {
            Law::Linear(law) => {
                let pred = law.predict(&x.columns(), x.rows());
                if pred.iter().all(|v| v.is_finite()) { Ok(pred) } else { Err(outside()) }
            }
            Law::Searched(expr) => check::predict(expr, &Columns::new(x)).ok_or_else(outside),
        }
    }

    fn replay(&self, x: &Mat) -> Outcome<Vec<f64>> {
        evaluate(&self.text, &x.columns(), x.rows(), FIT_DEPTH)
    }

    fn keep_order(&mut self, x: &Mat) -> Outcome<()> {
        let Law::Searched(law) = &self.law else { return Ok(()) };
        let program = self.program(x)?;
        let faithful = |replay: Outcome<Vec<f64>>| replay.is_ok_and(|replay| agree(&replay, &program));
        if self.analytic.is_some() || faithful(self.replay(x)) {
            return Ok(());
        }
        if let Some(ordered) = eqfind_core::Program::new(law).numeric_text(MAX_LENGTH)
            && faithful(evaluate(&ordered, &x.columns(), x.rows(), FIT_DEPTH))
        {
            self.analytic = Some(std::mem::replace(&mut self.text, ordered));
        }
        Ok(())
    }

    fn predict(&self, x: &Mat) -> Outcome<Vec<f64>> {
        let program = self.program(x)?;
        if let Law::Searched(_) = self.law
            && let Ok(replay) = self.replay(x)
            && agree(&replay, &program)
        {
            return Ok(replay);
        }
        Ok(program)
    }
}

fn agree(replay: &[f64], program: &[f64]) -> bool {
    let peak = program.iter().fold(0f64, |m, v| m.max(v.abs()));
    allclose(replay, program, 1e-10, 1e-12 * peak)
}

fn linear(args: &Options, names: &[String], x: &Mat, y: &[f64], weights: Option<&[f64]>) -> Outcome<(Model, Value)> {
    let d = names.len();
    let with_intercept = !args.no_intercept;
    let design = if with_intercept { Mat::hstack(&[x, &Mat::filled(x.rows(), 1, 1.)]) } else { x.clone() };
    let mandatory: &[usize] = if with_intercept { &[d] } else { &[] };
    let law = estimate(&design, y, weights, args.method == "sparse", mandatory).map_err(|e| Fault::value(e.to_string()))?;
    let terms = law.columns.iter().zip(&law.coefficients);
    let outside = || Fault::value("prediction outside the real domain of the discovered formula");
    if law.coefficients.iter().any(|c| !c.is_finite()) {
        return Err(outside());
    }
    let expression = Linear::new(terms.clone().filter(|(j, _)| **j < d).map(|(j, c)| (*j, *c)), terms.clone().find(|(j, _)| **j == d).map(|(_, c)| *c));
    let entries: Vec<Value> = terms
        .zip(&law.errors)
        .map(|((j, c), se)| {
            Value::Dict(vec![
                ("input".into(), names.get(*j).map_or(Value::Null, Value::str)),
                ("coefficient".into(), Value::Float(*c)),
                ("se".into(), Value::Float(*se)),
            ])
        })
        .collect();
    let stats = Value::Dict(vec![
        ("terms".into(), Value::List(entries)),
        ("weight".into(), args.weight_column.as_ref().map_or(Value::Null, Value::str)),
        ("rss".into(), Value::Float(law.rss)),
        ("df".into(), Value::int(law.df)),
        ("examined".into(), Value::int(law.examined)),
        ("runner_up_delta_bic".into(), Value::optional(law.delta_bic)),
    ]);
    let model = Model {
        text: expression.text(),
        analytic: None,
        kind: "approximate",
        method: args.method.clone(),
        measurements: y.len(),
        estimated_rmse: None,
        law: Law::Linear(expression),
    };
    Ok((model, stats))
}

fn has_duplicate_rows(x: &Mat) -> bool {
    let mut rows: Vec<Vec<u64>> = x.row_iter().map(|row| row.iter().map(|v| (v + 0.).to_bits()).collect()).collect();
    rows.sort_unstable();
    rows.windows(2).any(|pair| pair[0] == pair[1])
}

pub(crate) fn fit(args: &Options) -> Outcome<(Value, Report)> {
    let is_linear = matches!(args.method.as_str(), "linear" | "sparse");
    if !is_linear && (args.weight_column.is_some() || args.no_intercept) {
        return Err(Fault::value("--weight and --no-intercept require --method linear or sparse"));
    }
    if is_linear && args.fast {
        return Err(Fault::value("--fast requires --method auto or robust"));
    }
    if args.proposer.is_some() && (args.method != "auto" || args.fast) {
        return Err(Fault::value("--proposer guides the long search: it requires --method auto without --fast"));
    }
    let network = match &args.proposer {
        Some(path) => Some(Arc::new(eqfind::Neural::deferred(path).map_err(|e| Fault::value(format!("--proposer {path}: {e}")))?)),
        None => None,
    };
    let table = if args.command == "demo" { crate::csvio::demo_table()? } else { read_csv(&args.source)? };
    let column = args.weight_column.as_ref().filter(|_| is_linear);
    let mut exclude = args.exclude.clone();
    exclude.extend(column.cloned());
    let names = named_inputs(&table, &args.target, args.inputs.as_deref(), &exclude)?;
    let (x, y) = (table.matrix(&names)?, table.vector(&args.target)?);
    if is_linear && names.len() > 10 {
        return Err(Fault::value("choose at most 10 inputs for the linear search"));
    }
    let robust = args.method == "robust";
    let max_inputs = eqfind::blackbox::MAX_INPUTS;
    let (min_rows, search) = if robust { (6, "robust") } else { (24, "tensor") };
    if !is_linear && (y.len() < min_rows || names.len() > max_inputs) {
        return Err(Fault::value(format!(
            "got {} rows and {} inputs; {search} search needs at least {min_rows} rows and 1–{max_inputs} inputs",
            y.len(),
            names.len()
        )));
    }
    let mut weights = column.map(|name| table.vector(name)).transpose()?;
    let (mut train, mut test) = ((x, y), None);
    if let Some(path) = args.test.as_ref().filter(|path| !path.is_empty()) {
        if args.source != "-" && path != "-" && store::same_file(&args.source, path)? {
            return Err(Fault::value("training and --test must be separate files"));
        }
        let table = read_csv(path)?;
        test = Some((table.matrix(&names)?, table.vector(&args.target)?));
    } else if let Some(fraction) = args.holdout {
        if !(0. < fraction && fraction < 1.) {
            return Err(Fault::value("--holdout must be a fraction strictly between 0 and 1"));
        }
        let rows = train.1.len();
        let size = (rows as f64 * fraction).ceil() as usize;
        if !is_linear && rows - size < min_rows {
            return Err(Fault::value(format!("leave at least {min_rows} training rows after --holdout")));
        }
        if has_duplicate_rows(&train.0) {
            return Err(Fault::value("duplicate inputs can leak across a random split; use a separate --test table"));
        }
        if args.seed.is_negative() {
            return Err(Fault::value("expected non-negative integer"));
        }
        let seed = SeedSequence::from_words(&args.seed.limbs(), &[], 4, 0);
        let split = Generator::from_seed_sequence(&seed).permutation(rows);
        let (held, kept) = split.split_at(size);
        let take = |v: &[f64], rows: &[usize]| rows.iter().map(|&i| v[i]).collect::<Vec<f64>>();
        test = Some((train.0.select_rows(held), take(&train.1, held)));
        weights = weights.map(|w| take(&w, kept));
        train = (train.0.select_rows(kept), take(&train.1, kept));
    }
    if args.measure.is_none() && (args.bounds.is_some() || args.budget.is_some()) {
        return Err(Fault::value("fit requires --measure with --bounds or --budget"));
    }
    if args.measure.is_some() && args.method != "auto" {
        return Err(Fault::value("--measure requires --method auto"));
    }
    let (x, y) = (&train.0, &train.1);
    let asked = match &args.measure {
        Some(program) => ask(args, program, &names, x, y)?,
        None => None,
    };
    let (model, stats) = if is_linear {
        let (model, stats) = linear(args, &names, x, y, weights.as_deref())?;
        (model, Some(stats))
    } else {
        let effort = eqfind::Options {
            schedule: eqfind::Schedule::Concurrent,
            frontier: !args.fast,
            extend: !args.fast,
            proposer: network.clone().map(|network| network as Arc<dyn eqfind::Proposer + Send + Sync>),
        };
        let found = match asked {
            Some(law) => law,
            None if robust => eqfind::robust::fit_with(x, y, &effort).map_err(|e| Fault::value(e.to_string()))?,
            None => eqfind::fit_with(x, y, &effort).map_err(|e| Fault::value(e.to_string()))?,
        };
        if let (Some(path), Some(why)) = (&args.proposer, network.as_ref().and_then(|network| network.failure())) {
            return Err(Fault::value(format!("--proposer {path}: {why}")));
        }
        let (text, analytic) =
            eqfind::prediction_text(&found, robust).ok_or_else(|| Fault::value("cannot export prediction in the portable formula format"))?;
        let mut model = Model {
            text,
            analytic,
            kind: found.kind.name(),
            method: found.method,
            measurements: found.measurements,
            estimated_rmse: found.estimated_rmse,
            law: Law::Searched(found.expression),
        };
        model.keep_order(x)?;
        (model, None)
    };
    let pred = model.predict(x)?;
    let mut payload = vec![
        ("inputs".to_owned(), Value::List(names.iter().map(Value::str).collect())),
        ("target".to_owned(), Value::str(&args.target)),
        ("expression".to_owned(), Value::str(&model.text)),
        ("kind".to_owned(), Value::str(model.kind)),
        ("method".to_owned(), Value::str(&model.method)),
        ("measurements".to_owned(), Value::int(model.measurements)),
        ("training".to_owned(), score(&pred, y).document()),
        ("estimated_rmse".to_owned(), Value::optional(model.estimated_rmse)),
    ];
    if robust {
        payload.push(("search".into(), Value::str("robust")));
    }
    if let Some(analytic) = &model.analytic {
        payload.push(("analytic_expression".into(), Value::str(analytic)));
    }
    if let Some(stats) = stats {
        payload.push(("linear".into(), stats));
    }
    if let Some(fraction) = args.holdout {
        payload.push(("holdout".into(), Value::Float(fraction)));
        payload.push(("seed".into(), Value::Int(args.seed.clone())));
    }
    let saving = args.output.as_ref().is_some_and(|path| !path.is_empty());
    if saving && !agree(&model.replay(x)?, &model.program(x)?) {
        return Err(Fault::value("portable replay differs from the original program; model not saved"));
    }
    if let Some((x_test, y_test)) = &test {
        let proposal = if saving { model.replay(x_test)? } else { model.predict(x_test)? };
        payload.push(("validation".into(), score(&proposal, y_test).document()));
    }
    let payload = Value::Dict(payload);
    let report = describe(&payload)?;
    Ok((payload, report))
}

fn consensus_document(pool: eqfind::robust::Consensus) -> Value {
    Value::Dict(vec![
        ("weights".into(), Value::List(pool.weights.into_iter().map(Value::Float).collect())),
        ("lower_fvu".into(), Value::Float(pool.lower_fvu)),
        ("upper_fvu".into(), Value::Float(pool.upper_fvu)),
        ("member_fvu".into(), Value::Float(pool.member_fvu)),
    ])
}

fn sequential(args: &Options, target: &str, means: &Mat, noise: &[f64], cost: &[f64]) -> Outcome<Report> {
    let alpha = args.alpha.unwrap_or(0.05);
    let invalid = |e: eqfind::active::Error| Fault::value(e.to_string());
    let mut session = eqfind::active::Session::new(means, noise, cost, &[], alpha).map_err(invalid)?;
    let mut readings = 0;
    if let Some(path) = &args.given {
        let log = read_csv(path)?;
        for (row, value) in log.vector("row")?.into_iter().zip(log.vector("reading")?) {
            if row.fract() != 0. || row < 1. || row > means.rows() as f64 {
                return Err(Fault::value("reading row must be a one-based pool index"));
            }
            session.observe(row as usize - 1, value).map_err(invalid)?;
            readings += 1;
        }
    }
    let decision = session.decide(args.spend, args.target_fvu).map_err(invalid)?;
    let remaining = decision.retained.iter().map(|i| (i + 1).to_string()).collect::<Vec<_>>().join(", ");
    let mut lines = vec![format!("Fresh readings: {readings}   exclusion risk: {}", number(alpha))];
    if !remaining.is_empty() {
        lines.push(format!("Retained models: {remaining}"));
    }
    if let Some(c) = &decision.pool {
        lines.push(format!("Worst candidate FVU on this pool: {}", number(c.upper_fvu)));
    }
    let (status, title) = if let Some(next) = decision.next {
        lines.push(format!("One new reading costs {}   expected ambiguity reduction {}", number(next.cost), number(next.expected_drop)));
        ("proposed", format!("Measure {target} at pool row {}", next.setting + 1))
    } else if decision.retained.is_empty() {
        ("inconsistent", "No model survived all readings".into())
    } else if decision.retained.len() == 1 {
        ("identified", format!("Only model {remaining} remains"))
    } else if args.target_fvu.is_some_and(|t| decision.pool.as_ref().is_some_and(|c| c.upper_fvu <= t)) {
        ("resolved", "The pool prediction meets the requested tolerance".into())
    } else {
        ("unresolved", "No affordable setting distinguishes the remaining models".into())
    };
    let next = decision.next.map(|q| {
        Value::Dict(vec![
            ("row".into(), Value::int(q.setting + 1)),
            ("cost".into(), Value::Float(q.cost)),
            ("expected_drop".into(), Value::Float(q.expected_drop)),
        ])
    });
    Ok(Report {
        status,
        title,
        lines,
        rest: vec![
            ("target".into(), Value::str(target)),
            ("alpha".into(), Value::Float(alpha)),
            ("readings".into(), Value::int(readings)),
            ("retained".into(), Value::List(decision.retained.into_iter().map(|i| Value::int(i + 1)).collect())),
            ("posterior".into(), Value::List(decision.probabilities.into_iter().map(Value::Float).collect())),
            ("pool_consensus".into(), decision.pool.map_or(Value::Null, consensus_document)),
            ("next".into(), next.unwrap_or(Value::Null)),
        ],
    })
}

pub(crate) fn experiment(left: &Value, right: &Value, args: &Options) -> Outcome<Report> {
    let path = args.queries.as_deref().expect("required measurement pool");
    let budget = args.spend;
    let (a, target) = schema(left)?;
    let (b, other) = schema(right)?;
    if target != other {
        return Err(Fault::value("experiment requires two formulas for the same target"));
    }
    if a.iter().chain(&b).chain([&target]).any(|name| matches!(name.as_str(), "noise_sd" | "cost")) {
        return Err(Fault::value("noise_sd and cost are reserved measurement columns"));
    }
    let table = read_csv(path)?;
    let predict = |model: &Value, inputs: &[String]| -> Outcome<Vec<f64>> {
        let x = table.matrix(inputs)?;
        let Value::Str(expr) = model.item("expression")? else { return Err(Fault::value("expected a formula")) };
        evaluate(expr, &x.columns(), x.rows(), REPLAY_DEPTH)
    };
    let u = predict(left, &a)?;
    let v = predict(right, &b)?;
    let noise = table.vector("noise_sd")?;
    let cost = if table.contains("cost") { table.vector("cost")? } else { vec![1.; noise.len()] };
    if args.sequential || !args.also.is_empty() || args.given.is_some() || args.alpha.is_some() || args.target_fvu.is_some() {
        let mut columns = vec![u, v];
        for path in &args.also {
            let payload = store::load_model(path)?;
            let (inputs, response) = schema(&payload)?;
            if response != target {
                return Err(Fault::value("experiment requires formulas for the same target"));
            }
            if inputs.iter().any(|name| matches!(name.as_str(), "noise_sd" | "cost")) {
                return Err(Fault::value("noise_sd and cost are reserved measurement columns"));
            }
            columns.push(predict(&payload, &inputs)?);
        }
        return sequential(args, &target, &Mat::from_cols(&columns), &noise, &cost);
    }
    let invalid = |e: eqfind::discriminate::DesignError| Fault::value(e.to_string());
    let plan = eqfind::discriminate::two(&u, &v, &noise, &cost, budget).map_err(invalid)?;
    let whole = plan.round_up(&cost).map_err(invalid)?;
    let identified = plan.lower > 0.;
    let mut lines = vec![format!("Divisible budget {}   worst error bound {}", number(budget), number(plan.risk))];
    let consensus = eqfind::robust::consensus(&Mat::from_cols(&[&u, &v])).map(|pool| {
        lines.push(format!(
            "Before measuring: pool mixture {} / {}   worst candidate FVU {}",
            number(pool.weights[0]),
            number(pool.weights[1]),
            number(pool.upper_fvu)
        ));
        consensus_document(pool)
    });
    let mut settings = Vec::new();
    for (i, &effort) in plan.effort.iter().enumerate().filter(|(_, t)| identified && **t > 0.) {
        lines.push(format!("Pool row {}   {}: {} vs {}   cost {}", i + 1, target, number(u[i]), number(v[i]), number(effort)));
        settings.push(Value::Dict(vec![
            ("row".into(), Value::int(i + 1)),
            ("first".into(), Value::Float(u[i])),
            ("second".into(), Value::Float(v[i])),
            ("effort".into(), Value::Float(effort)),
            ("whole_readings".into(), Value::int(whole.counts[i] as usize)),
        ]));
    }
    if identified {
        lines.push(format!("Rounded up to whole readings: total cost {}", number(whole.cost)));
    }
    Ok(Report {
        status: if identified { "proposed" } else { "unresolved" },
        title: if identified { format!("Measure {target}") } else { "No separation at this budget".into() },
        lines,
        rest: vec![
            ("target".into(), Value::str(target)),
            ("settings".into(), Value::List(settings)),
            ("risk".into(), Value::Float(plan.risk)),
            ("risk_lower".into(), Value::Float(plan.risk_lower)),
            ("pool_consensus".into(), consensus.unwrap_or(Value::Null)),
            ("whole_cost".into(), Value::Float(if identified { whole.cost } else { 0. })),
        ],
    })
}

pub(crate) fn run(args: &Options, data: &Value) -> Outcome<Report> {
    let report = describe(data)?;
    if args.command == "show" {
        return Ok(report);
    }
    let table = match (&args.at, &args.queries) {
        (Some(row), _) => Table::single_row(row),
        (None, Some(path)) if !path.is_empty() => read_csv(path)?,
        _ => return Err(Fault::value("supply a CSV of new inputs and observed target values")),
    };
    let (names, target) = schema(data)?;
    let x = table.matrix(&names)?;
    let expression = match data.item("expression")? {
        Value::Str(text) => text.as_str(),
        _ => "",
    };
    let pred = evaluate(expression, &x.columns(), x.rows(), REPLAY_DEPTH)?;
    let count = pred.len();
    let mut report = Report {
        status: "predicted",
        title: format!("{target}   {count} prediction{}", if count == 1 { "" } else { "s" }),
        lines: Vec::new(),
        rest: vec![("target".into(), Value::str(&target)), ("predictions".into(), Value::List(pred.iter().map(|v| Value::Float(*v)).collect()))],
    };
    if table.contains(&target) {
        let scores = score(&pred, &table.vector(&target)?).document();
        report.lines.push(metrics("Observed", &scores)?);
        report.rest.push(("scores".into(), scores));
    } else if args.command == "challenge" {
        return Err(Fault::value(format!("challenge needs a {} column to score; use predict for inputs alone", repr(&target))));
    }
    for (i, value) in pred.iter().take(args.limit).enumerate() {
        let keys: Vec<String> = names.iter().zip(x.row(i)).map(|(name, v)| format!("{name}={}", number(*v))).collect();
        report.lines.push(format!("{:>3}   {}  →  {}", i + 1, keys.join(", "), number(*value)));
    }
    if count > args.limit {
        report.lines.push(format!("{} more; --json or --csv returns every prediction.", count - args.limit));
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_formula_whose_large_terms_cancel_is_saved_in_its_own_order() {
        let text = "-0.0335053976401892*x0 - 0.01481572263442428*x1 + 1.964080882678999*exp(3.3062390556411634*atan(6.03107933285181*x0 - 0.7713151988366743)) + 1.963326686847492*exp(3.3064911140398867*atan(6.031400760960918*x0 - 0.7713539885288967))*sin(0.011048615452279087*atan(1.2100429492523457*x1 - 0.40032586252675345) - 1.551945566895482) + 1183121.623255428*sin(0.00016980707558368488*atan(1.3438298155643371*x1 - 0.6759382931323703) + 1.5714750423602082) - 1183120.2472240657";
        let mut model = Model {
            text: text.into(),
            analytic: None,
            kind: "approximate",
            method: "latent+fit".into(),
            measurements: 400,
            estimated_rmse: None,
            law: Law::Searched(eqfind_core::expr::parse(text).unwrap()),
        };
        let x = Mat::from_fn(400, 2, |i, j| 0.01 + 3. * ((i * [37, 61][j]) % 400) as f64 / 400.);
        let program = model.program(&x).unwrap();
        assert!(!agree(&model.replay(&x).unwrap(), &program), "the plain text no longer reorders this sum");
        model.keep_order(&x).unwrap();
        assert!(agree(&model.replay(&x).unwrap(), &program));
        assert_eq!(model.analytic.as_deref(), Some(text));
    }
}
