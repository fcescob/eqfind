//! `fit --measure`: a program answers for rows of the search's own choice.
#![cfg(unix)]

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

/// A directory with a table of 30 rows and a program behind it.
struct Bench(PathBuf);

impl Bench {
    fn new(name: &str, program: &str) -> Bench {
        let dir = std::env::temp_dir().join(format!("eqfind-measure-{name}-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let rows = (0..30).map(|i| (f64::from(i) / 10., f64::from(i * 7 % 30) / 11.));
        let table: String = rows.map(|(x, z)| format!("{x:?},{z:?},{:?}\n", law(x, z))).collect();
        fs::write(dir.join("rows.csv"), format!("x,z,force\n{table}")).unwrap();
        fs::write(dir.join("sensor"), format!("#!/bin/sh\n{program}\n")).unwrap();
        fs::set_permissions(dir.join("sensor"), fs::Permissions::from_mode(0o755)).unwrap();
        Bench(dir)
    }

    /// Exit code, standard output and standard error of a fit.
    fn fit(&self, more: &[&str]) -> (i32, String, String) {
        let done = eqfind(&self.0, &[&["fit", "rows.csv", "-y", "force", "--fast"], more].concat());
        (done.status.code().unwrap(), String::from_utf8(done.stdout).unwrap(), String::from_utf8(done.stderr).unwrap())
    }
}

impl Drop for Bench {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn eqfind(dir: &Path, args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_eqfind")).current_dir(dir).args(args).output().unwrap()
}

fn law(x: f64, z: f64) -> f64 {
    (0.3 + 0.6 * z * z * (-0.41 * x).exp()) / (1. + 0.35 * x)
}

const LAW: &str = r#"awk -F, 'NR == 1 { print "force"; next } { printf "%.17g\n", (0.3 + 0.6*$2*$2*exp(-0.41*$1)) / (1 + 0.35*$1) }'"#;
const BOX: [&str; 4] = ["--measure", "./sensor", "--bounds", r#"{"x":[0,3],"z":[0,3]}"#];

#[test]
fn a_law_is_found_from_rows_the_search_asks_for() {
    let bench = Bench::new("law", LAW);
    let (code, _, stderr) = bench.fit(&[&BOX[..], &["-o", "law.json"]].concat());
    assert_eq!((code, stderr.as_str()), (0, ""));
    // Outside the box and off the table.
    let done = eqfind(&bench.0, &["predict", "law.json", "--at", r#"{"x":7.5,"z":5.25}"#, "--json"]);
    let answer: serde_json::Value = serde_json::from_slice(&done.stdout).unwrap();
    let error = answer["predictions"][0].as_f64().unwrap() / law(7.5, 5.25) - 1.;
    assert!(error.abs() < 1e-9, "{error:e}");
}

#[test]
fn a_budget_covers_the_table_and_what_is_asked_for() {
    let counted = format!("tee -a asked | {LAW}");
    let bench = Bench::new("budget", &counted);
    let (code, _, stderr) = bench.fit(&[&BOX[..], &["--budget", "900"]].concat());
    assert_eq!((code, stderr.as_str()), (0, ""));
    let asked = fs::read_to_string(bench.0.join("asked")).unwrap();
    assert!(asked.lines().filter(|line| !line.starts_with('x')).count() <= 870);
}

#[test]
fn a_program_may_be_undefined_at_the_edge_of_the_box() {
    let undefined = LAW.replace("{ printf", "$2 == 0 { print \"nan\"; next } { printf");
    let bench = Bench::new("undefined", &undefined);
    let (code, stdout, stderr) = bench.fit(&[&BOX[..], &["--json"]].concat());
    assert_eq!((code, stderr.as_str()), (0, ""));
    assert!(stdout.contains("\"ask\""), "{stdout}");
}

#[test]
fn what_goes_wrong_is_said() {
    let refused = |bench: &Bench, args: &[&str], message: &str| {
        let (code, stdout, stderr) = bench.fit(args);
        assert_eq!((code, stdout.as_str(), stderr.as_str()), (2, "", format!("eqfind: {message}\n").as_str()), "{args:?}");
    };
    let bench = Bench::new("requests", LAW);
    refused(&bench, &["--budget", "64"], "fit requires --measure with --bounds or --budget");
    let bounds = "--measure needs --bounds with [low,high] for each input column";
    refused(&bench, &["--measure", "./sensor"], bounds);
    refused(&bench, &["--measure", "./sensor", "--bounds", r#"{"x":[0,3]}"#], bounds);
    refused(&bench, &["--measure", "./sensor", "--bounds", r#"{"x":[0,3],"z":[3,0]}"#], bounds);
    refused(&Bench::new("failing", "echo 'no light' >&2; exit 3"), &BOX, "./sensor failed (exit status: 3): no light");
    refused(&Bench::new("header", "cat"), &BOX, "./sensor must print a single CSV column headed 'force'");
    refused(&Bench::new("short", "echo force; echo 1"), &BOX, "./sensor printed 1 values for 8 rows");
}
