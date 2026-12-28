use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

const INTERRUPTED: i32 = 130;
const STACK_BYTES: usize = 256 << 20;

fn main() -> ExitCode {
    let _ = signal_hook::flag::register_conditional_shutdown(signal_hook::consts::SIGINT, INTERRUPTED, Arc::new(AtomicBool::new(true)));
    let argv: Vec<String> = std::env::args_os().skip(1).map(|arg| arg.to_string_lossy().into_owned()).collect();
    let run = move || eqfind_cli::main(&argv);
    let status = match std::thread::Builder::new().stack_size(STACK_BYTES).spawn(run) {
        Ok(worker) => match worker.join() {
            Ok(status) => status,
            Err(panic) => std::panic::resume_unwind(panic),
        },
        Err(error) => {
            eprintln!("{}: {error}", eqfind_cli::PROG);
            2
        }
    };
    ExitCode::from(status as u8)
}
