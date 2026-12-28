use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LinAlgError {
    Singular,
    NotConverged,
    NotPositiveDefinite,
    Shape,
    NonFinite,
}

impl fmt::Display for LinAlgError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Singular => "singular matrix",
            Self::NotConverged => "iteration did not converge",
            Self::NotPositiveDefinite => "matrix is not positive definite",
            Self::Shape => "incompatible shapes",
            Self::NonFinite => "array must not contain infs or NaNs",
        })
    }
}

impl std::error::Error for LinAlgError {}
