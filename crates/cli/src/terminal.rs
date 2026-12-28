use std::io::IsTerminal;

use crate::pytext::parse_int;

pub(crate) fn columns(fallback: usize) -> usize {
    let from_env = std::env::var("COLUMNS").ok().and_then(|text| parse_int(&text));
    if let Some(columns) = from_env
        && !columns.is_negative()
        && !columns.is_zero()
    {
        return columns.to_string().parse().unwrap_or(usize::MAX / 4);
    }
    match rustix::termios::tcgetwinsize(std::io::stdout()) {
        Ok(size) if size.ws_col > 0 => usize::from(size.ws_col),
        _ => fallback,
    }
}

pub(crate) fn colour() -> bool {
    std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none() && std::env::var_os("TERM").is_none_or(|term| term != "dumb")
}
