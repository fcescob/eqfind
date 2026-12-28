mod error;
mod npy;
mod zip;

pub use error::NpzError;
pub use npy::{Array, Data, read_npy};
pub use zip::{Npz, crc32};
