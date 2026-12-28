use std::io::{self, Write};

use crate::argparse::{Action, Arg, Command, Namespace, Parsed, Parser, Refused, Spec};
use crate::csvio::predictions_csv;
use crate::fault::{Class, Fault, Outcome};
use crate::formula::{self, Report};
use crate::json::{self, Value};
use crate::pytext::{BigInt, parse_float, parse_int, path_text, sanitize};
use crate::store::{self, FORMAT};
use crate::terminal;
use crate::wrap;

pub const PROG: &str = "eqfind";

const GUIDE: &str = "Start here
  eqfind demo
  eqfind fit data.csv -y force --holdout .2 -o law.json
  eqfind predict law.json new.csv --csv

Use - to read from stdin. Add --json for structured output.
Run eqfind COMMAND --help for examples.";

type Converted = Result<Arg, Refused>;

fn refuse(message: impl Into<String>) -> Converted {
    Err(Refused::Because(message.into()))
}

fn names(text: &str) -> Converted {
    let names: Vec<String> = text.split(',').map(|k| crate::pytext::strip(k).to_owned()).collect();
    let distinct = names.iter().enumerate().all(|(i, name)| !names[..i].contains(name));
    if names.iter().any(String::is_empty) || !distinct {
        return refuse("use separate, nonempty column names, e.g. x,z");
    }
    Ok(Arg::Names(names))
}

fn object(text: &str) -> Converted {
    match json::decode(text, json::ARGUMENT_DEPTH) {
        Ok(Value::Dict(members)) => Ok(Arg::Object(members)),
        Ok(_) => refuse("expected a JSON object with named columns"),
        Err(fault) if fault.class == Class::Value => refuse(fault.message),
        Err(fault) => Err(Refused::Fault(fault)),
    }
}

fn integer(text: &str) -> Converted {
    parse_int(text).map(Arg::Int).ok_or(Refused::Invalid)
}

fn positive(text: &str) -> Converted {
    match parse_int(text) {
        Some(n) if n.is_negative() || n.is_zero() => refuse("expected a positive integer"),
        Some(n) => Ok(Arg::Int(n)),
        None => Err(Refused::Invalid),
    }
}

fn float(text: &str) -> Converted {
    parse_float(text).map(Arg::Float).ok_or(Refused::Invalid)
}

fn help_flag() -> Spec {
    Spec { action: Action::Help, default: None, ..Spec::flag("help", &["-h", "--help"], "show this help message and exit") }
}

fn json_flag() -> Spec {
    Spec::flag("json", &["--json"], "emit complete JSON, without styling").unset()
}

fn limit() -> Spec {
    Spec::option("limit", &["--limit"], "maximum entries shown in the terminal (default: 8)")
        .typed("positive integer", positive)
        .default(Arg::Int(BigInt::from_usize(8)))
}

fn command(name: &str, title: &str, epilog: &'static str, specs: Vec<Spec>, sections: Vec<&'static str>) -> Parser {
    let mut description: String = title.to_owned();
    if let Some(first) = description.get_mut(..1) {
        first.make_ascii_uppercase();
    }
    description.push('.');
    Parser { prog: format!("{PROG} {name}"), description, epilog, specs, sections, commands: Vec::new() }
}

const DEMO: &str = "fit a surface and test it on unseen points";
const FIT: &str = "find an equation in a CSV file";
const SHOW: &str = "inspect a saved model and its inputs";
const PREDICT: &str = "predict new rows without refitting";
const CHALLENGE: &str = "test a saved model on labeled rows";
const EXPERIMENT: &str = "choose the next measurement from a candidate pool";

fn output_option() -> Spec {
    Spec::option("output", &["-o", "--output"], "save the fitted model as JSON").metavar("MODEL")
}

fn demo_parser() -> Parser {
    let specs = vec![
        help_flag(),
        json_flag(),
        Spec { exclusive: Some(0), ..Spec::flag("csv_output", &["--csv"], "print the sample data instead of fitting") },
        Spec { exclusive: Some(0), ..output_option() },
    ];
    let epilog = "Try the built-in table with 49 rows. Ten are reserved for testing.
  eqfind demo -o surface.json
  eqfind predict surface.json --at '{\"x\":3,\"y\":4}'
  eqfind demo --csv | eqfind fit - -y z --holdout .2";
    command("demo", DEMO, epilog, specs, vec!["positional arguments", "options"])
}

fn fit_parser() -> Parser {
    let specs = vec![
        help_flag(),
        json_flag(),
        output_option(),
        Spec::flag("force", &["--force"], "allow replacing an existing output"),
        Spec::positional("source", "DATA", "training CSV"),
        Spec::option("target", &["-y", "--target"], "response column (default: y)").default(Arg::Text("y".into())),
        Spec::option("inputs", &["-x", "--inputs"], "input columns in order (default: all other columns)").metavar("X,Z").typed("column list", names),
        Spec {
            action: Action::Append,
            default: Some(Arg::List(Vec::new())),
            ..Spec::option("exclude", &["--exclude"], "omit an identifier or metadata column; repeatable").metavar("NAME")
        },
        Spec {
            choices: &["auto", "linear", "sparse", "robust"],
            ..Spec::option("method", &["--method"], "fit method (default: auto)").default(Arg::Text("auto".into()))
        },
        Spec::flag("fast", &["--fast"], "skip the longer search; with robust, fit only the baseline"),
        Spec::option("proposer", &["--proposer"], "load an optional proposal network for the longer search").metavar("DIR"),
        Spec::option("weight_column", &["--weight"], "relative inverse variance (linear/sparse only)").metavar("COLUMN"),
        Spec::flag("no_intercept", &["--no-intercept"], "fit through the origin (linear/sparse only)"),
        Spec { exclusive: Some(0), ..Spec::option("test", &["--test"], "evaluate once on a separate labeled table").metavar("CSV") },
        Spec {
            exclusive: Some(0),
            ..Spec::option("holdout", &["--holdout"], "reserve a fraction of rows for testing").metavar("FRACTION").typed("float", float)
        },
        Spec::option("seed", &["--seed"], "random split seed (default: 0)").typed("int", integer).default(Arg::Int(BigInt::from_usize(0))),
        Spec::option("measure", &["--measure"], "ask PROGRAM for new measurements (requires --bounds)").metavar("PROGRAM"),
        Spec::option("budget", &["--budget"], "maximum rows including DATA (default: 20000)").metavar("N").typed("_positive", positive),
        Spec::option("bounds", &["--bounds"], "input ranges for --measure").metavar("BOX").typed("_object", object),
    ];
    let epilog = "Auto needs 24+ training rows. For noisy data, robust needs 6+.
Both accept 1–128 inputs. Linear fits all terms and sparse selects a
subset. These two methods need more rows than coefficients.
An exact fit means numerical agreement, not proof of an identity.

  eqfind fit runs.csv -x mass,speed -y energy --test unseen.csv -o law.json

With --measure, PROGRAM reads input rows as CSV on stdin and returns
one column named after the target. Measurements must be exact.
  eqfind fit runs.csv --measure ./sensor --bounds '{\"x\":[0,1],\"z\":[0,2]}'";
    command("fit", FIT, epilog, specs, vec!["positional arguments", "options"])
}

fn show_parser() -> Parser {
    let specs = vec![help_flag(), json_flag(), Spec::positional("source", "MODEL", "JSON from fit or demo"), limit()];
    command("show", SHOW, "  eqfind show law.json", specs, vec!["positional arguments", "options"])
}

fn saved_parser(name: &str, title: &str, epilog: &'static str) -> Parser {
    let mut specs = vec![
        help_flag(),
        json_flag(),
        Spec::positional("source", "MODEL", "JSON from fit or demo"),
        Spec { optional: true, ..Spec::positional("queries", "POINTS", "CSV of new inputs or labeled test rows") },
    ];
    if name == "predict" {
        specs.push(Spec::option("at", &["--at"], "one named input row for a saved formula").metavar("ROW").typed("JSON object", object));
        specs.push(Spec::flag("csv_output", &["--csv"], "emit all predictions as one CSV column"));
    }
    specs.push(limit());
    command(name, title, epilog, specs, vec!["positional arguments", "options"])
}

fn predict_parser() -> Parser {
    saved_parser(
        "predict",
        PREDICT,
        "  eqfind predict law.json new.csv --csv
  eqfind predict surface.json --at '{\"x\":3,\"y\":4}'

Use the input names and units from the training table.",
    )
}

fn challenge_parser() -> Parser {
    saved_parser(
        "challenge",
        CHALLENGE,
        "  eqfind challenge law.json labeled.csv

Include both the original inputs and the observed target column.",
    )
}

fn experiment_parser() -> Parser {
    let specs = vec![
        help_flag(),
        json_flag(),
        Spec::positional("source", "MODEL", "first saved formula"),
        Spec::positional("rival", "RIVAL", "second saved formula for the same target"),
        Spec::positional("queries", "POOL", "CSV with inputs, noise_sd and optional cost per reading"),
        Spec::option("spend", &["--budget"], "additional budget; in sequential mode, max price of one reading (default: 1)")
            .metavar("COST")
            .typed("float", float)
            .default(Arg::Float(1.)),
        Spec::flag("sequential", &["--sequential"], "choose one whole reading; allow independent repeats"),
        Spec {
            action: Action::Append,
            default: Some(Arg::List(Vec::new())),
            ..Spec::option("also", &["--also"], "additional frozen formula, repeatable; enables sequential mode").metavar("MODEL")
        },
        Spec::option("given", &["--given"], "ordered CSV of fresh row,reading pairs; enables sequential mode").metavar("CSV"),
        Spec::option("alpha", &["--alpha"], "sequential exclusion risk (default: 0.05)").metavar("P").typed("float", float),
        Spec::option("target_fvu", &["--target-fvu"], "stop at this worst-case pool FVU; enables sequential mode").metavar("FVU").typed("float", float),
    ];
    command(
        "experiment",
        EXPERIMENT,
        "Assumes independent Gaussian errors with the specified standard deviations.\n  eqfind experiment first.json second.json pool.csv --budget 4",
        specs,
        vec!["positional arguments", "options"],
    )
}

fn parser() -> Parser {
    Parser {
        prog: PROG.into(),
        description: "Find an equation in a table of numbers.".into(),
        epilog: GUIDE,
        specs: vec![
            help_flag(),
            Spec::flag("json", &["--json"], "machine-readable output, including errors"),
            Spec { action: Action::Command, section: 2, help: None, ..Spec::positional("command", "COMMAND", "") },
        ],
        sections: vec!["positional arguments", "options", "Commands"],
        commands: vec![
            Command { name: "demo", title: DEMO, parser: demo_parser },
            Command { name: "fit", title: FIT, parser: fit_parser },
            Command { name: "show", title: SHOW, parser: show_parser },
            Command { name: "predict", title: PREDICT, parser: predict_parser },
            Command { name: "challenge", title: CHALLENGE, parser: challenge_parser },
            Command { name: "experiment", title: EXPERIMENT, parser: experiment_parser },
        ],
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Options {
    pub(crate) command: String,
    pub(crate) json: bool,
    pub(crate) csv_output: bool,
    pub(crate) source: String,
    pub(crate) rival: Option<String>,
    pub(crate) spend: f64,
    pub(crate) sequential: bool,
    pub(crate) also: Vec<String>,
    pub(crate) alpha: Option<f64>,
    pub(crate) target_fvu: Option<f64>,
    pub(crate) target: String,
    pub(crate) inputs: Option<Vec<String>>,
    pub(crate) exclude: Vec<String>,
    pub(crate) method: String,
    pub(crate) fast: bool,
    pub(crate) proposer: Option<String>,
    pub(crate) weight_column: Option<String>,
    pub(crate) no_intercept: bool,
    pub(crate) test: Option<String>,
    pub(crate) holdout: Option<f64>,
    pub(crate) seed: BigInt,
    pub(crate) measure: Option<String>,
    pub(crate) bounds: Option<Vec<(String, Value)>>,
    pub(crate) budget: Option<usize>,
    pub(crate) output: Option<String>,
    pub(crate) force: bool,
    pub(crate) queries: Option<String>,
    pub(crate) given: Option<String>,
    pub(crate) at: Option<Vec<(String, Value)>>,
    pub(crate) limit: usize,
}

impl Options {
    fn new(args: &Namespace) -> Options {
        let text = |dest: &str| args.text(dest).map(str::to_owned);
        Options {
            command: text("command").unwrap_or_default(),
            json: args.flag("json"),
            csv_output: args.flag("csv_output"),
            source: text("source").unwrap_or_default(),
            rival: text("rival"),
            spend: match args.get("spend") {
                Arg::Float(v) => *v,
                _ => 1.,
            },
            sequential: args.flag("sequential"),
            also: match args.get("also") {
                Arg::List(paths) => paths.clone(),
                _ => Vec::new(),
            },
            alpha: match args.get("alpha") {
                Arg::Float(p) => Some(*p),
                _ => None,
            },
            target_fvu: match args.get("target_fvu") {
                Arg::Float(r) => Some(*r),
                _ => None,
            },
            target: text("target").unwrap_or_else(|| "y".into()),
            inputs: match args.get("inputs") {
                Arg::Names(names) => Some(names.clone()),
                _ => None,
            },
            exclude: match args.get("exclude") {
                Arg::List(names) => names.clone(),
                _ => Vec::new(),
            },
            method: text("method").unwrap_or_default(),
            fast: args.flag("fast"),
            proposer: text("proposer"),
            weight_column: text("weight_column"),
            no_intercept: args.flag("no_intercept"),
            test: text("test"),
            holdout: match args.get("holdout") {
                Arg::Float(fraction) => Some(*fraction),
                _ => None,
            },
            seed: match args.get("seed") {
                Arg::Int(seed) => seed.clone(),
                _ => BigInt::from_usize(0),
            },
            measure: text("measure"),
            bounds: match args.get("bounds") {
                Arg::Object(ranges) => Some(ranges.clone()),
                _ => None,
            },
            budget: match args.get("budget") {
                Arg::Int(n) => Some(n.to_string().parse().unwrap_or(usize::MAX)),
                _ => None,
            },
            output: text("output"),
            force: args.flag("force"),
            queries: text("queries"),
            given: text("given"),
            at: match args.get("at") {
                Arg::Object(row) => Some(row.clone()),
                _ => None,
            },
            limit: match args.get("limit") {
                Arg::Int(limit) => limit.to_string().parse().unwrap_or(usize::MAX),
                _ => 8,
            },
        }
    }
}

fn train(args: &Options) -> Outcome<Report> {
    let output = args.output.as_deref().filter(|path| !path.is_empty());
    if let Some(output) = output {
        if output == "-" {
            return Err(Fault::value("use -o with a filename for the saved model; --json prints the report"));
        }
        for input in [Some(args.source.as_str()), args.test.as_deref()].into_iter().flatten() {
            if !input.is_empty() && input != "-" && store::resolve(input) == store::resolve(output) {
                return Err(Fault::value("the model cannot overwrite an input file"));
            }
        }
        if !args.force && store::exists(output)? {
            return Err(Fault::value(format!("{} already exists; choose a different name or pass --force", path_text(output))));
        }
    }
    let (payload, mut report) = formula::fit(args)?;
    if let Some(output) = output {
        let document = Value::Dict(vec![("format".into(), Value::str(FORMAT)), ("kind".into(), Value::str("formula")), ("payload".into(), payload)]);
        store::save_json(output, &document, args.force)?;
        report.rest.push(("saved".into(), Value::str(output)));
        report.lines.push(format!("Saved {output}"));
    }
    Ok(report)
}

fn run(args: &Options) -> Outcome<Report> {
    if matches!(args.command.as_str(), "fit" | "demo") {
        return train(args);
    }
    let payload = store::load_model(&args.source)?;
    if args.command == "predict" && args.queries.is_none() == args.at.is_none() {
        return Err(Fault::value("choose either a file of points or --at with one JSON row"));
    }
    let report = if let Some(path) = &args.rival {
        let second = store::load_model(path)?;
        formula::experiment(&payload, &second, args)
    } else {
        formula::run(args, &payload)
    };
    report.map_err(|fault| match fault.class {
        Class::Shape => Fault::value(format!("invalid formula model or query: {}", fault.message)),
        _ => fault,
    })
}

fn text(report: &Report) -> String {
    let colour = terminal::colour();
    let width = terminal::columns(92).saturating_sub(2).clamp(40, 108);
    let options = wrap::Options { width, subsequent_indent: "    ", break_long_words: false, break_on_hyphens: false };
    let mut out = String::new();
    for (i, raw) in std::iter::once(&report.title).chain(&report.lines).enumerate() {
        let wrapped = wrap::fill(&sanitize(raw), options);
        if i == 0 && colour {
            out.push_str(&format!("\x1b[1;36m{wrapped}\x1b[0m"));
        } else {
            out.push_str(&wrapped);
        }
        out.push('\n');
    }
    out
}

fn emit(mut stream: impl Write, text: &str) -> Outcome<bool> {
    match stream.write_all(text.as_bytes()).and_then(|()| stream.flush()) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => Ok(false),
        Err(e) => Err(Fault::os_bare(&e)),
    }
}

enum Done {
    Status(i32),
    Hangup,
}

fn execute(argv: &[String]) -> Outcome<Done> {
    let top = parser();
    let printed = |ok: bool, status: i32| if ok { Done::Status(status) } else { Done::Hangup };
    if argv.is_empty() {
        let guide = "EqFind   Find an equation in a table of numbers.

  eqfind demo                         Fit a sample surface
  eqfind fit data.csv -y force        Find a formula for force
  eqfind fit --help                   See input formats and options

Use eqfind --help for all commands.
";
        return Ok(printed(emit(io::stdout(), guide)?, 0));
    }
    if matches!(argv, [flag] if matches!(flag.as_str(), "--version" | "-V")) {
        return Ok(printed(emit(io::stdout(), concat!("eqfind ", env!("CARGO_PKG_VERSION"), "\n"))?, 0));
    }
    let namespace = match top.parse(argv)? {
        Parsed::Help(help) => return Ok(printed(emit(io::stdout(), &help)?, 0)),
        Parsed::Args(namespace, _) => namespace,
    };
    let mut args = Options::new(&namespace);
    if args.command.is_empty() {
        return Err(top.error("choose a command"));
    }
    if args.json && args.csv_output {
        return Err(top.error("choose --csv or --json, not both"));
    }
    if args.command == "demo" {
        if args.csv_output {
            return Ok(printed(emit(io::stdout(), crate::csvio::DEMO)?, 0));
        }
        args.target = "z".into();
        args.method = "auto".into();
        args.holdout = Some(0.2);
        args.fast = true;
    }
    if args.at.as_ref().is_some_and(|row| row.iter().any(|(_, v)| !matches!(v, Value::Int(_) | Value::Float(_)))) {
        return Err(top.error("--at requires one finite number per named input"));
    }
    let streams = [Some(&args.source), args.test.as_ref(), args.given.as_ref(), args.queries.as_ref(), args.rival.as_ref()];
    if streams.into_iter().flatten().chain(&args.also).filter(|path| *path == "-").count() > 1 {
        return Err(top.error("stdin can supply only one input at a time"));
    }
    let report = run(&args)?;
    let missing = args.command == "predict" && report.get("predictions").is_none();
    let status = if missing { 3 } else { 0 };
    let ok = if args.json {
        emit(io::stdout(), &format!("{}\n", json::encode(&report.document())?))?
    } else if args.csv_output {
        if missing {
            let lines: Vec<&str> = std::iter::once(&report.title).chain(&report.lines).map(String::as_str).collect();
            emit(io::stderr(), &format!("{}\n", lines.join("\n")))?
        } else {
            let predictions: Vec<f64> = match report.get("predictions") {
                Some(Value::List(values)) => values.iter().filter_map(|v| v.to_float().ok()).collect(),
                _ => Vec::new(),
            };
            let header = report.get("target").map_or_else(|| "prediction".to_owned(), Value::text);
            emit(io::stdout(), &predictions_csv(&header, &predictions))?
        }
    } else {
        emit(io::stdout(), &text(&report))?
    };
    Ok(printed(ok, status))
}

pub fn main(argv: &[String]) -> i32 {
    let structured = argv.iter().any(|arg| arg == "--json");
    match execute(argv) {
        Ok(Done::Status(status)) => status,
        Ok(Done::Hangup) => 0,
        Err(fault) => {
            let line = if structured { format!("{}\n", json::encode_error(&fault.message)) } else { format!("{PROG}: {}\n", sanitize(&fault.message)) };
            let _ = io::stderr().write_all(line.as_bytes());
            2
        }
    }
}
