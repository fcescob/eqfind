use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Scratch {
        let root = std::env::temp_dir().join(format!("eqfind-cli-deep-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        Scratch(root)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run(cwd: &Path, args: &[&str]) -> (i32, String, String) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_eqfind"));
    command.current_dir(cwd).args(args);
    for key in ["COLUMNS", "LINES", "NO_COLOR"] {
        command.env_remove(key);
    }
    let done = command.output().unwrap();
    (done.status.code().unwrap(), String::from_utf8(done.stdout).unwrap(), String::from_utf8(done.stderr).unwrap())
}

fn data(name: &str) -> String {
    fixtures().join("data").join(name).into_os_string().into_string().unwrap()
}

#[test]
fn a_solved_table_is_the_same_either_way() {
    let force = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/force.csv");
    let kepler = data("kepler.csv");
    for (table, target) in [(force, "force"), (kepler.as_str(), "ratio")] {
        for format in [&[][..], &["--json"][..]] {
            let (deep, fast) = (Scratch::new(&format!("{target}-deep")), Scratch::new(&format!("{target}-fast")));
            let mut args = vec!["fit", table, "-y", target, "-o", "law.json"];
            args.extend_from_slice(format);
            let by_default = run(&deep.0, &args);
            args.insert(1, "--fast");
            let stopped = run(&fast.0, &args);
            assert_eq!(by_default.0, 0, "{}", by_default.2);
            assert!(by_default.1.contains("exact   "), "{}", by_default.1);
            assert_eq!(by_default, stopped);
            assert_eq!(fs::read(deep.0.join("law.json")).unwrap(), fs::read(fast.0.join("law.json")).unwrap());
        }
    }
}

#[derive(Debug, PartialEq)]
struct Reported {
    title: String,
    kind: String,
    measurements: usize,
    held_out_rmse: f64,
}

fn reported(stdout: &str) -> Reported {
    let lines: Vec<&str> = stdout.lines().collect();
    let summary = lines.iter().position(|line| line.ends_with(" measurements")).expect("a summary line");
    let mut words = lines[summary].split_whitespace();
    let kind = words.next().unwrap().to_owned();
    let measurements = words.next().unwrap().parse().unwrap();
    let held = lines.iter().find(|line| line.starts_with("Held out (")).expect("held-out scores");
    let rmse = held.split("RMSE ").nth(1).unwrap().split_whitespace().next().unwrap();
    Reported { title: lines[..summary].join("\n"), kind, measurements, held_out_rmse: rmse.parse().unwrap() }
}

#[test]
fn an_unresolved_table_goes_deeper_unless_fast() {
    let scratch = Scratch::new("unresolved");
    let (table, test) = (data("deep.csv"), data("deep_test.csv"));
    let fit = ["fit", table.as_str(), "--test", test.as_str()];

    let (code, stdout, stderr) = run(&scratch.0, &[&fit[..], &["--fast", "-o", "fast.json"]].concat());
    assert_eq!((code, stderr.as_str()), (0, ""), "{stdout}");
    let fast = reported(&stdout);
    assert_eq!(fast.kind, "approximate");

    let (code, stdout, stderr) = run(&scratch.0, &[&fit[..], &["-o", "deep.json"]].concat());
    assert_eq!((code, stderr.as_str()), (0, ""), "{stdout}");
    let deep = reported(&stdout);
    assert_ne!(deep.title, fast.title);
    assert!(deep.held_out_rmse < fast.held_out_rmse, "{} against {}", deep.held_out_rmse, fast.held_out_rmse);
    assert!(deep.held_out_rmse < 1e-9, "{}", deep.held_out_rmse);

    let (code, shown, _) = run(&scratch.0, &["show", "deep.json"]);
    assert_eq!(code, 0);
    assert_eq!(reported(&shown), deep);
    let (code, challenged, _) = run(&scratch.0, &["challenge", "deep.json", test.as_str()]);
    assert_eq!(code, 0, "{challenged}");
    let observed = challenged.lines().find(|line| line.starts_with("Observed (")).expect("observed scores");
    let printed = eqfind_cli::number(deep.held_out_rmse);
    assert!(observed.contains(&format!("RMSE {printed}")), "{observed}");
}

#[test]
fn fast_is_for_the_automatic_search() {
    let table = data("lin.csv");
    for method in ["linear", "sparse"] {
        let outcome = run(Path::new("."), &["fit", table.as_str(), "--method", method, "--fast"]);
        assert_eq!(outcome, (2, String::new(), "eqfind: --fast requires --method auto or robust\n".to_owned()), "{method}");
    }
    let outcome = run(Path::new("."), &["fit", table.as_str(), "--method", "sparse", "--fast", "--json"]);
    let message = "{\"status\": \"error\", \"message\": \"--fast requires --method auto or robust\"}\n";
    assert_eq!(outcome, (2, String::new(), message.to_owned()));
    let outcome = run(Path::new("."), &["fit", table.as_str(), "--fast", "--no-intercept"]);
    let message = "eqfind: --weight and --no-intercept require --method linear or sparse\n";
    assert_eq!(outcome, (2, String::new(), message.to_owned()));
}

#[test]
fn the_proposer_is_for_the_long_search_and_read_on_demand() {
    let scratch = Scratch::new("proposer");
    let other = scratch.0.join("model.safetensors");
    fs::write(&other, b"not the published weights").unwrap();
    let folder = scratch.0.to_str().unwrap().to_owned();
    let refusal = "eqfind: --proposer guides the long search: it requires --method auto without --fast\n";
    let lin = data("lin.csv");
    for extra in [&["--fast"][..], &["--method", "linear"], &["--method", "sparse"], &["--method", "robust"]] {
        let outcome = run(Path::new("."), &[&["fit", lin.as_str(), "--proposer", folder.as_str()], extra].concat());
        assert_eq!(outcome, (2, String::new(), refusal.to_owned()), "{extra:?}");
    }
    let absent = scratch.0.join("absent");
    let (code, stdout, stderr) = run(Path::new("."), &["fit", data("kepler.csv").as_str(), "-y", "ratio", "--proposer", absent.to_str().unwrap()]);
    assert_eq!((code, stdout.as_str()), (2, ""));
    assert!(stderr.starts_with(&format!("eqfind: --proposer {}: cannot read the checkpoint: ", absent.display())), "{stderr}");
    let fit = ["fit", &data("kepler.csv"), "-y", "ratio"];
    let plain = run(&scratch.0, &fit);
    let guided = run(&scratch.0, &[&fit[..], &["--proposer", folder.as_str()]].concat());
    assert_eq!(plain.0, 0, "{}", plain.2);
    assert_eq!(guided, plain);
}

#[test]
fn noisy_model_round_trip_and_cost_sensitive_experiment() {
    let dir = Scratch::new("design");
    let train = (0..40).fold(String::from("x,y\n"), |mut s, i| {
        s.push_str(&format!("{i},{}\n", 2 * i + i % 3));
        s
    });
    fs::write(dir.0.join("train.csv"), train).unwrap();
    fs::write(dir.0.join("pool.csv"), "x,noise_sd,cost\n0,1,1\n1,1,2\n2,10,5\n").unwrap();
    let fit = run(&dir.0, &["fit", "train.csv", "--method", "robust", "--fast", "-o", "fit.json"]);
    assert_eq!(fit.0, 0, "{}", fit.2);
    let (code, stdout, stderr) = run(&dir.0, &["predict", "fit.json", "--at", r#"{"x":20}"#, "--json"]);
    assert_eq!(code, 0, "{stderr}");
    let result: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert!((result["predictions"][0].as_f64().unwrap() - 41.).abs() < 1.);
    for (name, expr) in [("a", "x0"), ("b", "2*x0")] {
        let model = serde_json::json!({"format":"discover/1","kind":"formula","payload":{"inputs":["x"],"target":"y","expression":expr}});
        fs::write(dir.0.join(name), model.to_string()).unwrap();
    }
    let (code, stdout, stderr) = run(&dir.0, &["experiment", "a", "b", "pool.csv", "--budget", "3", "--json"]);
    assert_eq!(code, 0, "{stderr}");
    let result: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(result["settings"][0]["row"], 2);
    assert_eq!(result["settings"][0]["whole_readings"], 2);
    assert_eq!(result["whole_cost"], 4.);
    let pool = &result["pool_consensus"];
    assert!((pool["weights"][0].as_f64().unwrap() - 2. / 3.).abs() < 1e-12);
    assert!((pool["upper_fvu"].as_f64().unwrap() - 5. / 18.).abs() < 1e-12);
    let (_, stdout, _) = run(&dir.0, &["experiment", "a", "a", "pool.csv", "--json"]);
    let same: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(same["status"], "unresolved");
    assert_eq!(same["settings"], serde_json::json!([]));
}

#[test]
fn wide_robust_prediction_uses_the_right_column_after_reload() {
    let dir = Scratch::new("wide");
    let mut train = (0..128).map(|i| format!("c{i}")).collect::<Vec<_>>().join(",");
    train.push_str(",y\n");
    for i in 0..96 {
        let x = (i * 37) % 97;
        train.push_str(&format!("{}{x},{}\n", "0,".repeat(127), 3 * x + 2));
    }
    fs::write(dir.0.join("train.csv"), train).unwrap();
    let (code, _, err) = run(&dir.0, &["fit", "train.csv", "--method", "robust", "--fast", "-o", "fit.json"]);
    assert_eq!(code, 0, "{err}");
    let row = serde_json::Value::Object((0..128).map(|i| (format!("c{i}"), serde_json::json!(if i == 127 { 42 } else { 0 }))).collect()).to_string();
    let (code, out, err) = run(&dir.0, &["predict", "fit.json", "--at", &row, "--json"]);
    assert_eq!(code, 0, "{err}");
    let result: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert!((result["predictions"][0].as_f64().unwrap() - 128.).abs() < 1e-6);
}

#[test]
fn fresh_readings_resolve_aliases_without_counting_a_pool_label() {
    let d = Scratch::new("sequential");
    for (path, e) in [("a", "x0"), ("b", "2*x0"), ("c", "x0**2")] {
        let doc = serde_json::json!({"format":"discover/1","kind":"formula","payload":{"inputs":["x"],"target":"y","expression":e}});
        fs::write(d.0.join(path), doc.to_string()).unwrap();
    }
    fs::write(d.0.join("pool"), "x,noise_sd,cost,y\n1,0,1,-1\n2,0,2,-1\n").unwrap();
    let args = ["experiment", "a", "b", "pool", "--also", "c", "--budget", "2", "--json"];
    let decision = |more: &[&str]| {
        let (code, out, err) = run(&d.0, &[&args[..], more].concat());
        assert_eq!(code, 0, "{err}");
        serde_json::from_str::<serde_json::Value>(&out).unwrap()
    };
    assert_eq!(decision(&[])["next"]["row"], 1);
    fs::write(d.0.join("log"), "row,reading\n1,1\n").unwrap();
    let next = decision(&["--given", "log"]);
    assert_eq!(next["retained"], serde_json::json!([1, 3]));
    assert_eq!(next["next"]["row"], 2);
    fs::write(d.0.join("log"), "row,reading\n1,1\n2,4\n").unwrap();
    let done = decision(&["--given", "log"]);
    assert_eq!(done["status"], "identified");
    assert_eq!(done["retained"], serde_json::json!([3]));
    assert!(done["next"].is_null());
}

#[test]
fn a_constant_response_has_no_r_squared_even_after_scaling() {
    let dir = Scratch::new("constant-observed");
    let rows = (0..24).map(|i| format!("{i},3\n")).collect::<String>();
    fs::write(dir.0.join("train.csv"), format!("x,y\n{rows}")).unwrap();
    let (code, _, err) = run(&dir.0, &["fit", "train.csv", "--fast", "-o", "model.json"]);
    assert_eq!(code, 0, "{err}");
    fs::write(dir.0.join("test.csv"), format!("x,y\n{}", "2,1\n".repeat(512))).unwrap();
    let (code, out, err) = run(&dir.0, &["challenge", "model.json", "test.csv", "--json"]);
    assert_eq!(code, 0, "{err}");
    let report: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert!(report["scores"]["r2"].is_null());
    assert!((report["scores"]["rmse"].as_f64().unwrap() - 2.).abs() < 1e-12);
    assert!(!report["lines"][0].as_str().unwrap().contains("R²"));
}
