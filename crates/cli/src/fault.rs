use std::fmt;
use std::io;

use crate::pytext::repr;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    Value,
    Shape,
    Arithmetic,
    Os,
    Csv,
    Recursion,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Fault {
    pub(crate) class: Class,
    pub(crate) message: String,
}

pub(crate) type Outcome<T> = Result<T, Fault>;

impl Fault {
    pub(crate) fn value(message: impl Into<String>) -> Fault {
        Fault { class: Class::Value, message: message.into() }
    }

    pub(crate) fn key(key: &str) -> Fault {
        Fault { class: Class::Shape, message: repr(key) }
    }

    pub(crate) fn shape(message: impl Into<String>) -> Fault {
        Fault { class: Class::Shape, message: message.into() }
    }

    pub(crate) fn overflow(message: impl Into<String>) -> Fault {
        Fault { class: Class::Arithmetic, message: message.into() }
    }

    pub(crate) fn csv(message: impl Into<String>) -> Fault {
        Fault { class: Class::Csv, message: message.into() }
    }

    pub(crate) fn recursion(message: impl Into<String>) -> Fault {
        Fault { class: Class::Recursion, message: message.into() }
    }

    pub(crate) fn os(error: &io::Error, path: &str) -> Fault {
        let bare = Fault::os_bare(error);
        match error.raw_os_error() {
            Some(_) => Fault { class: Class::Os, message: format!("{}: {}", bare.message, repr(path)) },
            None => bare,
        }
    }

    pub(crate) fn os_pair(error: &io::Error, from: &str, to: &str) -> Fault {
        let bare = Fault::os_bare(error);
        match error.raw_os_error() {
            Some(_) => Fault { class: Class::Os, message: format!("{}: {} -> {}", bare.message, repr(from), repr(to)) },
            None => bare,
        }
    }

    pub(crate) fn os_bare(error: &io::Error) -> Fault {
        let message = match error.raw_os_error() {
            Some(code) => {
                let text = error.to_string();
                let reason = text.strip_suffix(&format!(" (os error {code})")).unwrap_or(&text);
                format!("[Errno {code}] {reason}")
            }
            None => error.to_string(),
        };
        Fault { class: Class::Os, message }
    }

    pub(crate) fn tagged(self, prefix: &str) -> Fault {
        match self.class {
            Class::Value => Fault::value(format!("{prefix}: {}", self.message)),
            _ => self,
        }
    }
}

impl fmt::Display for Fault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Fault {}
