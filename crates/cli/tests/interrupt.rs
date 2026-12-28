use std::io::Read;
use std::process::{Command, Stdio};
use std::time::Duration;

fn interrupted_after(delay: Duration) -> (Option<i32>, String, String) {
    let mut child =
        Command::new(env!("CARGO_BIN_EXE_eqfind")).args(["fit", "-"]).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    std::thread::sleep(delay);
    assert!(child.try_wait().unwrap().is_none());
    let signalled = Command::new("kill").args(["-INT", &child.id().to_string()]).status().unwrap();
    assert!(signalled.success());
    let status = child.wait().unwrap();
    let (mut stdout, mut stderr) = (String::new(), String::new());
    child.stdout.take().unwrap().read_to_string(&mut stdout).unwrap();
    child.stderr.take().unwrap().read_to_string(&mut stderr).unwrap();
    (status.code(), stdout, stderr)
}

#[test]
fn interrupted_while_reading_standard_input() {
    let mut delay = Duration::from_millis(250);
    let mut outcome = interrupted_after(delay);
    while outcome.0.is_none() && delay < Duration::from_secs(8) {
        delay *= 2;
        outcome = interrupted_after(delay);
    }
    assert_eq!(outcome, (Some(130), String::new(), String::new()));
}
