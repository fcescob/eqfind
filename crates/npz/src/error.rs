use std::fmt;
use std::io;

#[derive(Debug)]
pub enum NpzError {
    Io(io::Error),
    Zip(String),
    Checksum(String),
    Missing(String),
    Npy(String),
    Unsupported(String),
    Pickle,
    Type { wanted: &'static str, found: String },
}

impl fmt::Display for NpzError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NpzError::Io(e) => write!(f, "cannot read archive: {e}"),
            NpzError::Zip(what) => write!(f, "invalid zip archive: {what}"),
            NpzError::Checksum(name) => write!(f, "member {name:?} fails its CRC-32 check"),
            NpzError::Missing(name) => write!(f, "no member named {name:?}"),
            NpzError::Npy(what) => write!(f, "invalid npy data: {what}"),
            NpzError::Unsupported(what) => write!(f, "unsupported npy data: {what}"),
            NpzError::Pickle => write!(f, "object arrays are pickled and cannot be loaded (allow_pickle is not supported)"),
            NpzError::Type { wanted, found } => write!(f, "array of dtype {found} cannot be read as {wanted}"),
        }
    }
}

impl std::error::Error for NpzError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            NpzError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for NpzError {
    fn from(e: io::Error) -> Self {
        NpzError::Io(e)
    }
}
