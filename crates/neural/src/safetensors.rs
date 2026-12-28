use crate::LoadError;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

pub fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|byte| format!("{byte:02x}")).collect()
}

struct Entry {
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

pub struct Tensors<'a> {
    entries: BTreeMap<String, Entry>,
    data: &'a [u8],
}

#[derive(Clone, Copy)]
pub struct Tensor<'a> {
    bytes: &'a [u8],
}

impl Tensor<'_> {
    #[inline]
    pub fn get(self, index: usize) -> f32 {
        let at = 4 * index;
        f32::from_le_bytes([self.bytes[at], self.bytes[at + 1], self.bytes[at + 2], self.bytes[at + 3]])
    }

    pub fn to_vec(self) -> Vec<f32> {
        self.bytes.as_chunks::<4>().0.iter().map(|&word| f32::from_le_bytes(word)).collect()
    }
}

fn malformed(what: impl Into<String>) -> LoadError {
    LoadError::Format(what.into())
}

impl<'a> Tensors<'a> {
    pub fn parse(file: &'a [u8]) -> Result<Self, LoadError> {
        let Some((length, rest)) = file.split_first_chunk::<8>() else {
            return Err(malformed("file is shorter than its header length"));
        };
        let length = usize::try_from(u64::from_le_bytes(*length)).map_err(|_| malformed("header length does not fit in memory"))?;
        if length > rest.len() {
            return Err(malformed(format!("header of {length} bytes in a file of {}", file.len())));
        }
        let (header, data) = rest.split_at(length);
        let header: Value = serde_json::from_slice(header).map_err(|e| malformed(format!("header is not JSON: {e}")))?;
        let Value::Object(header) = header else {
            return Err(malformed("header is not a JSON object"));
        };
        let mut entries = BTreeMap::new();
        for (name, entry) in header {
            if name == "__metadata__" {
                continue;
            }
            let dtype = entry.get("dtype").and_then(Value::as_str).ok_or_else(|| malformed(format!("{name}: missing dtype")))?;
            if dtype != "F32" {
                return Err(malformed(format!("{name}: dtype {dtype}, expected F32")));
            }
            let integers = |key: &str| -> Result<Vec<usize>, LoadError> {
                let list = entry.get(key).and_then(Value::as_array).ok_or_else(|| malformed(format!("{name}: missing {key}")))?;
                list.iter()
                    .map(|v| v.as_u64().and_then(|v| usize::try_from(v).ok()).ok_or_else(|| malformed(format!("{name}: {key} is not a list of sizes"))))
                    .collect()
            };
            let shape = integers("shape")?;
            let offsets = integers("data_offsets")?;
            let &[start, end] = offsets.as_slice() else {
                return Err(malformed(format!("{name}: data_offsets is not a pair")));
            };
            let count = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d)).ok_or_else(|| malformed(format!("{name}: shape overflows")))?;
            if start > end || count.checked_mul(4) != Some(end - start) {
                return Err(malformed(format!("{name}: {} bytes for shape {shape:?}", end.wrapping_sub(start))));
            }
            if end > data.len() {
                return Err(malformed(format!("{name}: data ends at byte {end} of {}; the file is truncated", data.len())));
            }
            entries.insert(name, Entry { shape, start, end });
        }
        Ok(Self { entries, data })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    pub fn get(&self, name: &str, shape: &[usize]) -> Result<Tensor<'_>, LoadError> {
        let entry = self.entries.get(name).ok_or_else(|| malformed(format!("tensor {name} is missing")))?;
        if entry.shape != shape {
            return Err(malformed(format!("{name}: shape {:?}, expected {shape:?}", entry.shape)));
        }
        Ok(Tensor { bytes: &self.data[entry.start..entry.end] })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(tensors: &[(&str, &[usize], &[f32])]) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        header.insert("__metadata__".into(), serde_json::json!({"format": "pt"}));
        let mut data = Vec::new();
        for (name, shape, values) in tensors {
            let start = data.len();
            data.extend(values.iter().flat_map(|v| v.to_le_bytes()));
            header.insert((*name).into(), serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}));
        }
        let header = serde_json::to_vec(&header).unwrap();
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend(header);
        out.extend(data);
        out
    }

    #[test]
    fn reads_tensors_by_name_and_shape() {
        let bytes = file(&[("a.weight", &[2, 3], &[1., 2., 3., 4., 5., -6.5]), ("b", &[1, 1, 2], &[0.25, f32::MIN_POSITIVE])]);
        let tensors = Tensors::parse(&bytes).unwrap();
        let a = tensors.get("a.weight", &[2, 3]).unwrap();
        assert_eq!((a.get(0), a.get(5)), (1., -6.5));
        assert_eq!(tensors.get("b", &[1, 1, 2]).unwrap().to_vec(), [0.25, f32::MIN_POSITIVE]);
        assert!(tensors.contains("b") && !tensors.contains("c"));
        assert!(matches!(tensors.get("a.weight", &[3, 2]), Err(LoadError::Format(_))));
        assert!(matches!(tensors.get("c", &[1]), Err(LoadError::Format(_))));
    }

    #[test]
    fn rejects_a_truncated_file() {
        let bytes = file(&[("a", &[4], &[1., 2., 3., 4.]), ("b", &[2], &[5., 6.])]);
        assert!(Tensors::parse(&bytes).is_ok());
        for keep in [bytes.len() - 1, bytes.len() - 9, 40, 8, 5, 0] {
            let error = Tensors::parse(&bytes[..keep]).err().unwrap_or_else(|| panic!("{keep} bytes were accepted"));
            assert!(matches!(error, LoadError::Format(_)), "{keep}: {error}");
        }
    }

    #[test]
    fn rejects_inconsistent_headers() {
        let good = file(&[("a", &[2], &[1., 2.])]);
        let rewrite = |from: &str, to: &str| {
            let length = u64::from_le_bytes(good[..8].try_into().unwrap()) as usize;
            let header = String::from_utf8(good[8..8 + length].to_vec()).unwrap().replace(from, to);
            let mut out = (header.len() as u64).to_le_bytes().to_vec();
            out.extend(header.bytes());
            out.extend(&good[8 + length..]);
            out
        };
        assert!(Tensors::parse(&rewrite("F32", "F32")).is_ok());
        for (from, to) in [("F32", "F16"), ("[2]", "[3]"), ("[0,8]", "[8,0]"), ("[0,8]", "[0,8,16]"), ("\"shape\"", "\"form\""), ("\"a\":{", "\"a\":[")] {
            assert!(Tensors::parse(&rewrite(from, to)).is_err(), "{from} -> {to}");
        }
    }

    #[test]
    fn digest_is_lower_case_sha256() {
        assert_eq!(sha256(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }
}
