use crate::error::NpzError;

const MAGIC: &[u8] = b"\x93NUMPY";

#[derive(Clone, Debug, PartialEq)]
pub enum Data {
    Float(Vec<f64>),
    Int(Vec<i64>),
    Bool(Vec<bool>),
    Str(Vec<String>),
    Bytes(Vec<Vec<u8>>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Array {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data: Data,
}

impl Array {
    pub fn into_f64(self) -> Result<(Vec<usize>, Vec<f64>), NpzError> {
        let values = match self.data {
            Data::Float(v) => v,
            Data::Int(v) => v.into_iter().map(|x| x as f64).collect(),
            Data::Bool(v) => v.into_iter().map(|x| if x { 1. } else { 0. }).collect(),
            Data::Str(_) | Data::Bytes(_) => return Err(NpzError::Type { wanted: "f64", found: self.dtype }),
        };
        Ok((self.shape, values))
    }

    pub fn into_i64(self) -> Result<(Vec<usize>, Vec<i64>), NpzError> {
        let values = match self.data {
            Data::Int(v) => v,
            Data::Bool(v) => v.into_iter().map(i64::from).collect(),
            Data::Float(_) | Data::Str(_) | Data::Bytes(_) => {
                return Err(NpzError::Type { wanted: "i64", found: self.dtype });
            }
        };
        Ok((self.shape, values))
    }

    pub fn into_strings(self) -> Result<(Vec<usize>, Vec<String>), NpzError> {
        match self.data {
            Data::Str(v) => Ok((self.shape, v)),
            _ => Err(NpzError::Type { wanted: "strings", found: self.dtype }),
        }
    }
}

pub fn read_npy(bytes: &[u8]) -> Result<Array, NpzError> {
    let bad = |what: &str| NpzError::Npy(what.to_owned());
    if bytes.len() < 10 || &bytes[..6] != MAGIC {
        return Err(bad("missing \\x93NUMPY magic"));
    }
    let (major, minor) = (bytes[6], bytes[7]);
    let (length, start): (usize, usize) = match major {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10),
        2 | 3 => {
            let field = bytes.get(8..12).ok_or_else(|| bad("truncated header"))?;
            (u32::from_le_bytes(field.try_into().unwrap()) as usize, 12)
        }
        _ => return Err(NpzError::Unsupported(format!("npy format version {major}.{minor}"))),
    };
    let end = start.checked_add(length).filter(|&end| end <= bytes.len()).ok_or_else(|| bad("truncated header"))?;
    let header: String = match major {
        3 => String::from_utf8(bytes[start..end].to_vec()).map_err(|_| bad("header is not UTF-8"))?,
        _ => bytes[start..end].iter().map(|&b| b as char).collect(),
    };
    let dtype = descr(&header)?;
    let fortran = match value(&header, "fortran_order")? {
        v if v.starts_with("True") => true,
        v if v.starts_with("False") => false,
        _ => return Err(bad("fortran_order is neither True nor False")),
    };
    let shape = shape(&header)?;
    let count = shape.iter().try_fold(1usize, |n, &k| n.checked_mul(k)).ok_or_else(|| bad("shape overflows"))?;
    let element = Element::parse(dtype)?;
    let payload = count.checked_mul(element.width).and_then(|size| bytes[end..].get(..size)).ok_or_else(|| bad("fewer elements than the shape announces"))?;
    let mut data = element.decode(payload)?;
    if fortran && shape.len() > 1 {
        data = match data {
            Data::Float(v) => Data::Float(c_order(&v, &shape)),
            Data::Int(v) => Data::Int(c_order(&v, &shape)),
            Data::Bool(v) => Data::Bool(c_order(&v, &shape)),
            Data::Str(v) => Data::Str(c_order(&v, &shape)),
            Data::Bytes(v) => Data::Bytes(c_order(&v, &shape)),
        };
    }
    Ok(Array { dtype: dtype.to_owned(), shape, data })
}

fn value<'a>(header: &'a str, key: &str) -> Result<&'a str, NpzError> {
    let missing = || NpzError::Npy(format!("header has no {key:?} entry"));
    let at =
        [format!("'{key}'"), format!("\"{key}\"")].iter().find_map(|quoted| header.find(quoted.as_str()).map(|at| at + quoted.len())).ok_or_else(missing)?;
    header[at..].trim_start().strip_prefix(':').map(str::trim_start).ok_or_else(missing)
}

fn descr(header: &str) -> Result<&str, NpzError> {
    let text = value(header, "descr")?;
    let quote = match text.chars().next() {
        Some(q @ ('\'' | '"')) => q,
        _ => return Err(NpzError::Unsupported("structured dtypes".to_owned())),
    };
    let body = &text[1..];
    body.find(quote).map(|end| &body[..end]).ok_or_else(|| NpzError::Npy("unterminated descr".to_owned()))
}

fn shape(header: &str) -> Result<Vec<usize>, NpzError> {
    let bad = || NpzError::Npy("malformed shape".to_owned());
    let text = value(header, "shape")?.strip_prefix('(').ok_or_else(bad)?;
    let inner = &text[..text.find(')').ok_or_else(bad)?];
    inner.split(',').map(str::trim).filter(|item| !item.is_empty()).map(|item| item.trim_end_matches('L').parse().map_err(|_| bad())).collect()
}

#[derive(Clone, Copy)]
enum Kind {
    Float,
    Signed,
    Unsigned,
    Bool,
    Unicode,
    Bytes,
}

#[derive(Clone, Copy)]
struct Element {
    kind: Kind,
    width: usize,
    big_endian: bool,
}

impl Element {
    fn parse(dtype: &str) -> Result<Element, NpzError> {
        let unsupported = || NpzError::Unsupported(format!("dtype {dtype}"));
        let mut chars = dtype.chars();
        let big_endian = match chars.next() {
            Some('<' | '|' | '=') => false,
            Some('>') => true,
            _ => return Err(unsupported()),
        };
        let code = chars.next().ok_or_else(unsupported)?;
        if code == 'O' {
            return Err(NpzError::Pickle);
        }
        let size: usize = chars.as_str().parse().map_err(|_| unsupported())?;
        let (kind, width) = match (code, size) {
            ('f', 4 | 8) => (Kind::Float, size),
            ('i', 1 | 2 | 4 | 8) => (Kind::Signed, size),
            ('u', 1 | 2 | 4) => (Kind::Unsigned, size),
            ('b', 1) => (Kind::Bool, 1),
            ('U', _) => (Kind::Unicode, size.checked_mul(4).ok_or_else(unsupported)?),
            ('S', _) => (Kind::Bytes, size),
            _ => return Err(unsupported()),
        };
        Ok(Element { kind, width, big_endian })
    }

    fn decode(self, payload: &[u8]) -> Result<Data, NpzError> {
        let Element { kind, width, big_endian } = self;
        let items = || payload.chunks_exact(width);
        fn ordered<const N: usize>(chunk: &[u8], big_endian: bool) -> [u8; N] {
            let mut raw: [u8; N] = chunk.try_into().unwrap();
            if big_endian {
                raw.reverse();
            }
            raw
        }
        Ok(match (kind, width) {
            (Kind::Float, 4) => Data::Float(items().map(|c| f64::from(f32::from_le_bytes(ordered(c, big_endian)))).collect()),
            (Kind::Float, _) => Data::Float(items().map(|c| f64::from_le_bytes(ordered(c, big_endian))).collect()),
            (Kind::Signed, 1) => Data::Int(payload.iter().map(|&b| i64::from(b as i8)).collect()),
            (Kind::Signed, 2) => Data::Int(items().map(|c| i64::from(i16::from_le_bytes(ordered(c, big_endian)))).collect()),
            (Kind::Signed, 4) => Data::Int(items().map(|c| i64::from(i32::from_le_bytes(ordered(c, big_endian)))).collect()),
            (Kind::Signed, _) => Data::Int(items().map(|c| i64::from_le_bytes(ordered(c, big_endian))).collect()),
            (Kind::Unsigned, 1) => Data::Int(payload.iter().map(|&b| i64::from(b)).collect()),
            (Kind::Unsigned, 2) => Data::Int(items().map(|c| i64::from(u16::from_le_bytes(ordered(c, big_endian)))).collect()),
            (Kind::Unsigned, _) => Data::Int(items().map(|c| i64::from(u32::from_le_bytes(ordered(c, big_endian)))).collect()),
            (Kind::Bool, _) => Data::Bool(payload.iter().map(|&b| b != 0).collect()),
            (Kind::Bytes, 0) | (Kind::Unicode, 0) => {
                return Err(NpzError::Unsupported("zero-width strings".to_owned()));
            }
            (Kind::Bytes, _) => Data::Bytes(items().map(|c| c[..c.iter().rposition(|&b| b != 0).map_or(0, |last| last + 1)].to_vec()).collect()),
            (Kind::Unicode, _) => Data::Str(
                items()
                    .map(|c| {
                        let mut text = String::with_capacity(width / 4);
                        for point in c.as_chunks::<4>().0 {
                            let code = if big_endian { u32::from_be_bytes(*point) } else { u32::from_le_bytes(*point) };
                            text.push(char::from_u32(code).ok_or_else(|| NpzError::Npy("invalid code point".to_owned()))?);
                        }
                        text.truncate(text.trim_end_matches('\0').len());
                        Ok(text)
                    })
                    .collect::<Result<_, NpzError>>()?,
            ),
        })
    }
}

fn c_order<T: Clone>(data: &[T], shape: &[usize]) -> Vec<T> {
    let rank = shape.len();
    let mut strides = vec![1; rank];
    for axis in 1..rank {
        strides[axis] = strides[axis - 1] * shape[axis - 1];
    }
    let mut index = vec![0; rank];
    let mut offset = 0;
    let mut out = Vec::with_capacity(data.len());
    for _ in 0..data.len() {
        out.push(data[offset].clone());
        for axis in (0..rank).rev() {
            index[axis] += 1;
            offset += strides[axis];
            if index[axis] < shape[axis] {
                break;
            }
            offset -= strides[axis] * shape[axis];
            index[axis] = 0;
        }
    }
    out
}
