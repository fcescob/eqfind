use std::collections::hash_map::RandomState;
use std::fs::{self, OpenOptions};
use std::hash::{BuildHasher, Hasher};
use std::io::{self, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use rustix::io::Errno;

use crate::csvio::Source;
use crate::fault::{Fault, Outcome};
use crate::json::{self, Value};
use crate::pytext::path_text;

pub(crate) const FORMAT: &str = "discover/1";

fn read_json(path: &str) -> Outcome<Value> {
    let source = Source::open(path)?;
    source.read_text().and_then(|text| json::decode(&text, json::FILE_DEPTH)).map_err(|fault| fault.tagged(path))
}

pub(crate) fn load_model(path: &str) -> Outcome<Value> {
    let document = read_json(path)?;
    let tagged = document.get("format") == Some(&Value::str(FORMAT)) && document.get("kind") == Some(&Value::str("formula"));
    match document.get("payload") {
        Some(payload @ Value::Dict(_)) if tagged => Ok(payload.clone()),
        _ => Err(Fault::value(format!("{path}: expected a {FORMAT} formula model"))),
    }
}

pub(crate) fn exists(path: &str) -> Outcome<bool> {
    const ABSENT: [Errno; 4] = [Errno::NOENT, Errno::NOTDIR, Errno::BADF, Errno::LOOP];
    match fs::metadata(path) {
        Ok(_) => Ok(true),
        Err(e) if ABSENT.iter().any(|errno| e.raw_os_error() == Some(errno.raw_os_error())) => Ok(false),
        Err(e) => Err(Fault::os(&e, &path_text(path))),
    }
}

fn absolute(path: &str) -> String {
    let joined = if path.starts_with('/') {
        path.to_owned()
    } else {
        let cwd = std::env::current_dir().map_or_else(|_| "/".into(), |dir| dir.to_string_lossy().into_owned());
        format!("{cwd}/{path}")
    };
    let mut parts: Vec<&str> = Vec::new();
    for part in joined.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            part => parts.push(part),
        }
    }
    format!("/{}", parts.join("/"))
}

pub(crate) fn resolve(path: &str) -> PathBuf {
    fn join(mut resolved: PathBuf, rest: &Path, hops: &mut usize) -> PathBuf {
        if rest.is_absolute() {
            resolved = PathBuf::from("/");
        }
        for part in rest.to_string_lossy().split('/') {
            match part {
                "" | "." => {}
                ".." => {
                    resolved.pop();
                }
                name => {
                    let candidate = resolved.join(name);
                    match fs::read_link(&candidate) {
                        Ok(target) if *hops < 40 => {
                            *hops += 1;
                            resolved = join(resolved, &target, hops);
                        }
                        _ => resolved = candidate,
                    }
                }
            }
        }
        resolved
    }
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("/"));
    join(cwd, Path::new(path), &mut 0)
}

pub(crate) fn same_file(a: &str, b: &str) -> Outcome<bool> {
    let identity = |path: &str| fs::metadata(path).map(|meta| (meta.dev(), meta.ino())).map_err(|e| Fault::os(&e, &path_text(path)));
    Ok(identity(a)? == identity(b)?)
}

fn parent(path: &str) -> &str {
    match path.rfind('/') {
        Some(0) => "/",
        Some(at) => &path[..at],
        None => ".",
    }
}

fn temporary_name(attempt: u64) -> String {
    const ALPHABET: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789_";
    let mut hasher = RandomState::new().build_hasher();
    hasher.write_u64(attempt);
    hasher.write_u32(std::process::id());
    let mut bits = hasher.finish();
    let mut name = String::from("tmp");
    for _ in 0..8 {
        name.push(ALPHABET[(bits % ALPHABET.len() as u64) as usize] as char);
        bits /= ALPHABET.len() as u64;
    }
    name
}

pub(crate) fn save_json(path: &str, document: &Value, force: bool) -> Outcome<()> {
    let target = path_text(path);
    if !force && exists(path)? {
        return Err(Fault::value(format!("{target} already exists; choose a different name or pass --force")));
    }
    let directory = absolute(parent(&target));
    let mut attempt = 0;
    let (mut file, temporary) = loop {
        let candidate = format!("{}/{}", directory.trim_end_matches('/'), temporary_name(attempt));
        match OpenOptions::new().write(true).create_new(true).mode(0o600).open(&candidate) {
            Ok(file) => break (file, candidate),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists && attempt < 10_000 => attempt += 1,
            Err(e) => return Err(Fault::os(&e, &candidate)),
        }
    };
    let committed = json::encode(document).and_then(|mut text| {
        text.push('\n');
        file.write_all(text.as_bytes()).map_err(|e| Fault::os_bare(&e))?;
        drop(file);
        let placed = if force { fs::rename(&temporary, path) } else { fs::hard_link(&temporary, path) };
        placed.map_err(|e| Fault::os_pair(&e, &temporary, &target))
    });
    let _ = fs::remove_file(&temporary);
    committed
}
