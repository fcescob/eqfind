use std::fs;
use std::io;
use std::path::PathBuf;

use eqfind_linalg::Mat;
use serde::Deserialize;

#[derive(Deserialize, Debug)]
pub struct Meta {
    pub id: String,
    pub d: usize,
    pub n: usize,
    offset: usize,
}

#[derive(Deserialize)]
struct Manifest {
    problems: Vec<Meta>,
}

pub struct Problem<'a> {
    pub meta: &'a Meta,
    pub x: Mat,
    pub y: Vec<f64>,
}

pub struct Suite {
    problems: Vec<Meta>,
    data: Vec<u8>,
}

impl Suite {
    pub fn load(name: &str) -> io::Result<Suite> {
        let dir = std::env::var_os("EQFIND_CORPUS").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures"));
        let manifest: Manifest =
            serde_json::from_slice(&fs::read(dir.join(format!("{name}.json")))?).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let data = fs::read(dir.join(format!("{name}.bin")))?;
        let (words, tail) = data.as_chunks::<8>();
        if !tail.is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "table file is not a whole number of doubles"));
        }
        for table in &manifest.problems {
            let size = table.n.saturating_mul(table.d.saturating_add(1));
            if table.offset.saturating_add(size) > words.len() {
                return Err(io::Error::new(io::ErrorKind::InvalidData, format!("incomplete table: {}", table.id)));
            }
        }
        Ok(Suite { problems: manifest.problems, data })
    }

    pub fn len(&self) -> usize {
        self.problems.len()
    }

    pub fn is_empty(&self) -> bool {
        self.problems.is_empty()
    }

    pub fn meta(&self, index: usize) -> &Meta {
        &self.problems[index]
    }

    pub fn problem(&self, index: usize) -> Problem<'_> {
        let meta = self.meta(index);
        // Decode only the chosen table, directly into its final buffers.
        let words = self.data.as_chunks::<8>().0;
        let split = meta.offset + meta.n * meta.d;
        let decode = |rows: &[[u8; 8]]| rows.iter().copied().map(f64::from_le_bytes).collect();
        let x = Mat::from_vec(meta.n, meta.d, decode(&words[meta.offset..split]));
        let y = decode(&words[split..split + meta.n]);
        Problem { meta, x, y }
    }
}
