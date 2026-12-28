use std::borrow::Cow;
use std::fs;
use std::path::Path;

use crate::error::NpzError;
use crate::npy::{Array, read_npy};

const END: u32 = 0x0605_4b50;
const END64: u32 = 0x0606_4b50;
const END64_LOCATOR: u32 = 0x0706_4b50;
const CENTRAL: u32 = 0x0201_4b50;
const LOCAL: u32 = 0x0403_4b50;

struct Member {
    name: String,
    deflated: bool,
    crc: u32,
    packed: usize,
    size: usize,
    header: usize,
}

pub struct Npz<'a> {
    bytes: Cow<'a, [u8]>,
    members: Vec<Member>,
}

fn broken(what: &str) -> NpzError {
    NpzError::Zip(what.to_owned())
}

fn u16_at(bytes: &[u8], at: usize) -> Option<usize> {
    Some(u16::from_le_bytes(bytes.get(at..at.checked_add(2)?)?.try_into().unwrap()) as usize)
}

fn u32_at(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(at..at.checked_add(4)?)?.try_into().unwrap()))
}

fn u64_at(bytes: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(bytes.get(at..at.checked_add(8)?)?.try_into().unwrap()))
}

fn directory(bytes: &[u8]) -> Option<(u64, u64)> {
    let last = bytes.len().checked_sub(22)?;
    let end = (last.saturating_sub(0xffff)..=last).rev().find(|&at| u32_at(bytes, at) == Some(END))?;
    let (entries, offset) = (u16_at(bytes, end + 10)? as u64, u32_at(bytes, end + 16)? as u64);
    if entries != 0xffff && offset != 0xffff_ffff {
        return Some((entries, offset));
    }
    let locator = end.checked_sub(20)?;
    if u32_at(bytes, locator)? != END64_LOCATOR {
        return None;
    }
    let end64 = usize::try_from(u64_at(bytes, locator + 8)?).ok().filter(|&at| at <= bytes.len())?;
    if u32_at(bytes, end64)? != END64 {
        return None;
    }
    Some((u64_at(bytes, end64 + 32)?, u64_at(bytes, end64 + 48)?))
}

fn entry(bytes: &[u8], at: usize) -> Result<(Member, usize), NpzError> {
    let truncated = || broken("truncated central directory");
    if at > bytes.len() {
        return Err(truncated());
    }
    if u32_at(bytes, at) != Some(CENTRAL) {
        return Err(broken("central directory entry expected"));
    }
    let flags = u16_at(bytes, at + 8).ok_or_else(truncated)?;
    let method = u16_at(bytes, at + 10).ok_or_else(truncated)?;
    let crc = u32_at(bytes, at + 16).ok_or_else(truncated)?;
    let mut packed = u32_at(bytes, at + 20).ok_or_else(truncated)? as u64;
    let mut size = u32_at(bytes, at + 24).ok_or_else(truncated)? as u64;
    let name_len = u16_at(bytes, at + 28).ok_or_else(truncated)?;
    let extra_len = u16_at(bytes, at + 30).ok_or_else(truncated)?;
    let comment_len = u16_at(bytes, at + 32).ok_or_else(truncated)?;
    let mut header = u32_at(bytes, at + 42).ok_or_else(truncated)? as u64;
    let name_at = at + 46;
    let extra_at = name_at + name_len;
    let next = extra_at + extra_len + comment_len;
    let name = bytes.get(name_at..extra_at).ok_or_else(truncated)?;
    let extra = bytes.get(extra_at..extra_at + extra_len).ok_or_else(truncated)?;
    let name = String::from_utf8(name.to_vec()).map_err(|_| broken("member name is not UTF-8"))?;
    if flags & 1 != 0 {
        return Err(broken("encrypted member"));
    }
    let deflated = match method {
        0 => false,
        8 => true,
        _ => return Err(NpzError::Zip(format!("member {name:?} uses compression method {method}"))),
    };
    let mut field = 0;
    while let (Some(id), Some(len)) = (u16_at(extra, field), u16_at(extra, field + 2)) {
        if id == 1 {
            let mut at = field + 4;
            for slot in [&mut size, &mut packed, &mut header] {
                if *slot == 0xffff_ffff {
                    *slot = u64_at(extra, at).ok_or_else(|| broken("truncated zip64 record"))?;
                    at += 8;
                }
            }
            break;
        }
        field += 4 + len;
    }
    let fits = |v: u64| usize::try_from(v).map_err(|_| broken("member too large for this platform"));
    Ok((Member { name, deflated, crc, packed: fits(packed)?, size: fits(size)?, header: fits(header)? }, next))
}

impl<'a> Npz<'a> {
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, NpzError> {
        Self::index(Cow::Borrowed(bytes))
    }

    fn index(bytes: Cow<'a, [u8]>) -> Result<Self, NpzError> {
        let (entries, offset) = directory(&bytes).ok_or_else(|| broken("no end-of-central-directory record"))?;
        let mut at = usize::try_from(offset).map_err(|_| broken("central directory out of range"))?;
        let mut members = Vec::with_capacity(entries.min(bytes.len() as u64 / 46) as usize);
        for _ in 0..entries {
            let (member, next) = entry(&bytes, at)?;
            members.push(member);
            at = next;
        }
        Ok(Npz { bytes, members })
    }

    pub fn names(&self) -> impl ExactSizeIterator<Item = &str> + '_ {
        self.members.iter().map(|m| m.name.strip_suffix(".npy").unwrap_or(&m.name))
    }

    pub fn len(&self) -> usize {
        self.members.len()
    }

    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.find(name).is_some()
    }

    fn find(&self, name: &str) -> Option<&Member> {
        self.members.iter().find(|m| m.name == name).or_else(|| self.members.iter().find(|m| m.name.strip_suffix(".npy") == Some(name)))
    }

    pub fn member(&self, name: &str) -> Result<Cow<'_, [u8]>, NpzError> {
        let member = self.find(name).ok_or_else(|| NpzError::Missing(name.to_owned()))?;
        let truncated = || NpzError::Zip(format!("member {name:?} extends past the end of the archive"));
        let at = member.header;
        if at > self.bytes.len() || u32_at(&self.bytes, at) != Some(LOCAL) {
            return Err(NpzError::Zip(format!("member {name:?} has no local header")));
        }
        let name_len = u16_at(&self.bytes, at + 26).ok_or_else(truncated)?;
        let extra_len = u16_at(&self.bytes, at + 28).ok_or_else(truncated)?;
        let start = at + 30 + name_len + extra_len;
        let packed = start.checked_add(member.packed).and_then(|end| self.bytes.get(start..end)).ok_or_else(truncated)?;
        let data = if member.deflated {
            let inflated = miniz_oxide::inflate::decompress_to_vec_with_limit(packed, member.size)
                .map_err(|e| NpzError::Zip(format!("member {name:?} does not inflate: {e}")))?;
            Cow::Owned(inflated)
        } else {
            Cow::Borrowed(packed)
        };
        if data.len() != member.size || crc32(&data) != member.crc {
            return Err(NpzError::Checksum(name.to_owned()));
        }
        Ok(data)
    }

    pub fn array(&self, name: &str) -> Result<Array, NpzError> {
        read_npy(&self.member(name)?)
    }

    pub fn f64(&self, name: &str) -> Result<(Vec<usize>, Vec<f64>), NpzError> {
        self.array(name)?.into_f64()
    }

    pub fn i64(&self, name: &str) -> Result<(Vec<usize>, Vec<i64>), NpzError> {
        self.array(name)?.into_i64()
    }

    pub fn strings(&self, name: &str) -> Result<(Vec<usize>, Vec<String>), NpzError> {
        self.array(name)?.into_strings()
    }
}

impl Npz<'static> {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, NpzError> {
        Self::from_vec(fs::read(path)?)
    }

    pub fn from_vec(bytes: Vec<u8>) -> Result<Self, NpzError> {
        Self::index(Cow::Owned(bytes))
    }
}

const CRC_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 };
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

pub fn crc32(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(!0u32, |c, &b| CRC_TABLE[((c ^ b as u32) & 0xff) as usize] ^ (c >> 8))
}
