use std::fs::File;
use std::io::{self, Read};

use eqfind_core::Mat;

use crate::fault::{Fault, Outcome};
use crate::json::Value;
use crate::pytext::{float_repr, parse_float, printable, repr, strip};

const CHUNK: usize = 8192;
const FIELD_LIMIT: usize = 131072;

pub(crate) struct Source {
    name: String,
    reader: Box<dyn Read>,
}

impl Source {
    pub(crate) fn open(name: &str) -> Outcome<Source> {
        if name == "-" {
            return Ok(Source { name: name.into(), reader: Box::new(io::stdin()) });
        }
        let file = File::open(name).map_err(|e| Fault::os(&e, name))?;
        if file.metadata().map_err(|e| Fault::os(&e, name))?.is_dir() {
            return Err(Fault::os(&io::Error::from_raw_os_error(21), name));
        }
        Ok(Source { name: name.into(), reader: Box::new(file) })
    }

    fn is_stdin(&self) -> bool {
        self.name == "-"
    }

    fn chunk(&mut self) -> Outcome<Vec<u8>> {
        let mut buffer = vec![0; CHUNK];
        loop {
            match self.reader.read(&mut buffer) {
                Ok(n) => {
                    buffer.truncate(n);
                    return Ok(buffer);
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(Fault::os(&e, &self.name)),
            }
        }
    }

    pub(crate) fn read_text(mut self) -> Outcome<String> {
        let mut bytes = Vec::new();
        self.reader.read_to_end(&mut bytes).map_err(|e| Fault::os(&e, &self.name))?;
        Utf8Stream::new(!self.is_stdin()).decode(&bytes, true)
    }
}

struct Utf8Stream {
    pending: Vec<u8>,
    signature: bool,
}

impl Utf8Stream {
    fn new(signature: bool) -> Utf8Stream {
        Utf8Stream { pending: Vec::new(), signature }
    }

    fn decode(&mut self, input: &[u8], last: bool) -> Outcome<String> {
        const BOM: &[u8] = b"\xef\xbb\xbf";
        let mut data = std::mem::take(&mut self.pending);
        data.extend_from_slice(input);
        let mut body = &data[..];
        if self.signature {
            if data.len() < 3 && BOM.starts_with(&data) {
                self.pending = data;
                return Ok(String::new());
            }
            self.signature = false;
            if data.starts_with(BOM) {
                body = &data[3..];
            }
        }
        match std::str::from_utf8(body) {
            Ok(text) => Ok(text.to_owned()),
            Err(error) => {
                let start = error.valid_up_to();
                let reason = match error.error_len() {
                    None if !last => {
                        let text = std::str::from_utf8(&body[..start]).expect("validated prefix").to_owned();
                        self.pending = body[start..].to_vec();
                        return Ok(text);
                    }
                    None => (body.len() - start, "unexpected end of data"),
                    Some(n) if matches!(body[start], 0xc2..=0xf4) => (n, "invalid continuation byte"),
                    Some(n) => (n, "invalid start byte"),
                };
                let (count, reason) = reason;
                Err(Fault::value(if count == 1 {
                    format!("'utf-8' codec can't decode byte 0x{:02x} in position {start}: {reason}", body[start])
                } else {
                    format!("'utf-8' codec can't decode bytes in position {start}-{}: {reason}", start + count - 1)
                }))
            }
        }
    }
}

struct Lines {
    source: Source,
    decoder: Utf8Stream,
    text: String,
    at: usize,
    done: bool,
}

impl Lines {
    fn new(source: Source) -> Lines {
        let decoder = Utf8Stream::new(!source.is_stdin());
        Lines { source, decoder, text: String::new(), at: 0, done: false }
    }

    fn terminator(&self) -> Option<usize> {
        let rest = &self.text.as_bytes()[self.at..];
        let carriage_returns = !self.source.is_stdin();
        let found = rest.iter().position(|b| *b == b'\n' || (carriage_returns && *b == b'\r'))?;
        if rest[found] == b'\n' {
            return Some(self.at + found + 1);
        }
        match rest.get(found + 1) {
            Some(b'\n') => Some(self.at + found + 2),
            Some(_) => Some(self.at + found + 1),
            None => self.done.then_some(self.at + found + 1),
        }
    }

    fn next(&mut self) -> Outcome<Option<String>> {
        loop {
            if let Some(end) = self.terminator() {
                let line = self.text[self.at..end].to_owned();
                self.at = end;
                return Ok(Some(line));
            }
            if self.done {
                let rest = self.text[self.at..].to_owned();
                self.at = self.text.len();
                return Ok((!rest.is_empty()).then_some(rest));
            }
            let bytes = self.source.chunk()?;
            self.done = bytes.is_empty();
            let fresh = self.decoder.decode(&bytes, self.done)?;
            self.text.drain(..self.at);
            self.at = 0;
            self.text.push_str(&fresh);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    StartRecord,
    StartField,
    InField,
    InQuotedField,
    QuoteInQuotedField,
    EatNewline,
}

struct Reader {
    lines: Lines,
    state: State,
    field: String,
    field_len: usize,
    fields: Vec<String>,
}

impl Reader {
    fn new(source: Source) -> Reader {
        Reader { lines: Lines::new(source), state: State::StartRecord, field: String::new(), field_len: 0, fields: Vec::new() }
    }

    fn save_field(&mut self) {
        self.fields.push(std::mem::take(&mut self.field));
        self.field_len = 0;
    }

    fn add(&mut self, c: char) -> Outcome<()> {
        if self.field_len >= FIELD_LIMIT {
            return Err(Fault::csv(format!("field larger than field limit ({FIELD_LIMIT})")));
        }
        self.field.push(c);
        self.field_len += 1;
        Ok(())
    }

    fn process(&mut self, c: Option<char>) -> Outcome<()> {
        let newline = matches!(c, Some('\n' | '\r'));
        let after_break = if c.is_none() { State::StartRecord } else { State::EatNewline };
        match self.state {
            State::StartRecord | State::StartField => {
                if self.state == State::StartRecord {
                    match c {
                        None => return Ok(()),
                        Some('\n' | '\r') => {
                            self.state = State::EatNewline;
                            return Ok(());
                        }
                        Some(_) => self.state = State::StartField,
                    }
                }
                match c {
                    None | Some('\n' | '\r') => {
                        self.save_field();
                        self.state = after_break;
                    }
                    Some('"') => self.state = State::InQuotedField,
                    Some(',') => self.save_field(),
                    Some(c) => {
                        self.add(c)?;
                        self.state = State::InField;
                    }
                }
            }
            State::InField => match c {
                None | Some('\n' | '\r') => {
                    self.save_field();
                    self.state = after_break;
                }
                Some(',') => {
                    self.save_field();
                    self.state = State::StartField;
                }
                Some(c) => self.add(c)?,
            },
            State::InQuotedField => match c {
                None => {}
                Some('"') => self.state = State::QuoteInQuotedField,
                Some(c) => self.add(c)?,
            },
            State::QuoteInQuotedField => match c {
                Some('"') => {
                    self.add('"')?;
                    self.state = State::InQuotedField;
                }
                Some(',') => {
                    self.save_field();
                    self.state = State::StartField;
                }
                None | Some('\n' | '\r') => {
                    self.save_field();
                    self.state = after_break;
                }
                Some(c) => {
                    self.add(c)?;
                    self.state = State::InField;
                }
            },
            State::EatNewline => {
                if c.is_none() {
                    self.state = State::StartRecord;
                } else if !newline {
                    return Err(Fault::csv("new-line character seen in unquoted field"));
                }
            }
        }
        Ok(())
    }

    fn record(&mut self) -> Outcome<Option<Vec<String>>> {
        loop {
            let Some(line) = self.lines.next()? else {
                if self.field_len != 0 || self.state == State::InQuotedField {
                    self.save_field();
                    self.state = State::StartRecord;
                    return Ok(Some(std::mem::take(&mut self.fields)));
                }
                return Ok(None);
            };
            for c in line.chars() {
                self.process(Some(c))?;
            }
            self.process(None)?;
            if self.state == State::StartRecord {
                return Ok(Some(std::mem::take(&mut self.fields)));
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Table {
    names: Vec<String>,
    columns: Vec<Vec<Cell>>,
}

#[derive(Clone, Debug)]
enum Cell {
    Text(String),
    Number(Value),
}

impl Cell {
    fn value(&self) -> Option<f64> {
        match self {
            Cell::Text(raw) => parse_float(raw),
            Cell::Number(value) => value.to_float().ok(),
        }
    }

    fn repr(&self) -> String {
        match self {
            Cell::Text(raw) => repr(raw),
            Cell::Number(value) => value.repr(),
        }
    }
}

impl Table {
    pub(crate) fn single_row(row: &[(String, Value)]) -> Table {
        Table { names: row.iter().map(|(k, _)| k.clone()).collect(), columns: row.iter().map(|(_, v)| vec![Cell::Number(v.clone())]).collect() }
    }

    pub(crate) fn names(&self) -> &[String] {
        &self.names
    }

    pub(crate) fn contains(&self, name: &str) -> bool {
        self.names.iter().any(|k| k == name)
    }

    pub(crate) fn present<'a>(&self, names: impl IntoIterator<Item = &'a str>) -> Outcome<()> {
        match names.into_iter().find(|name| !self.contains(name)) {
            Some(missing) => Err(Fault::value(format!("unknown column {}; available: {}", repr(missing), self.names.join(", ")))),
            None => Ok(()),
        }
    }

    /// `vector(table, name)`: one finite number per row.
    pub fn vector(&self, name: &str) -> Outcome<Vec<f64>> {
        let values = self.numbers(name)?;
        if let Some(i) = values.iter().position(|v| !v.is_finite()) {
            return Err(Fault::value(format!("row {}, column {}: expected a finite number", i + 2, repr(name))));
        }
        Ok(values)
    }

    /// One number per row, finite or not.
    pub fn numbers(&self, name: &str) -> Outcome<Vec<f64>> {
        self.present([name])?;
        let column = &self.columns[self.names.iter().position(|k| k == name).expect("present")];
        let mut values = Vec::with_capacity(column.len());
        for (i, cell) in column.iter().enumerate() {
            values.push(cell.value().ok_or_else(|| Fault::value(format!("row {}, column {}: expected a number, got {}", i + 2, repr(name), cell.repr())))?);
        }
        if values.is_empty() {
            return Err(Fault::value(format!("expected a nonempty numeric column {}", repr(name))));
        }
        Ok(values)
    }

    pub(crate) fn matrix(&self, names: &[String]) -> Outcome<Mat> {
        let columns = names.iter().map(|name| self.vector(name)).collect::<Outcome<Vec<_>>>()?;
        Ok(Mat::from_cols(&columns))
    }
}

fn parse(source: Source) -> Outcome<Table> {
    let mut reader = Reader::new(source);
    let header = reader.record()?.unwrap_or_default();
    let unique = header.iter().enumerate().all(|(i, name)| !name.is_empty() && !header[..i].contains(name));
    if header.is_empty() || !unique {
        return Err(Fault::value("a header of unique, nonempty column names is required"));
    }
    let mut columns: Vec<Vec<Cell>> = vec![Vec::new(); header.len()];
    let mut row = 2;
    while let Some(record) = reader.record()? {
        if record.len() != header.len() {
            return Err(Fault::value(format!("row {row}: expected {} fields", header.len())));
        }
        for (column, field) in columns.iter_mut().zip(record) {
            column.push(Cell::Text(field));
        }
        row += 1;
    }
    Ok(Table { names: header, columns })
}

pub(crate) const DEMO: &str = include_str!("surface.csv");

pub(crate) fn demo_table() -> Outcome<Table> {
    parse(Source { name: "surface.csv".into(), reader: Box::new(DEMO.as_bytes()) })
}

pub(crate) fn read_csv(path: &str) -> Outcome<Table> {
    let table = parse(Source::open(path)?).map_err(|fault| fault.tagged(path))?;
    if table.columns[0].is_empty() {
        return Err(Fault::value(format!("{path}: expected data below the CSV header")));
    }
    if table.names.iter().any(|name| strip(name).is_empty() || !printable(name)) {
        return Err(Fault::value(format!("{path}: use printable, nonblank column names")));
    }
    Ok(table)
}

/// A table that a program printed.
pub fn read_output(name: &str, output: Vec<u8>) -> Outcome<Table> {
    parse(Source { name: name.into(), reader: Box::new(io::Cursor::new(output)) }).map_err(|fault| fault.tagged(name))
}

/// Rows of numbers below their names.
pub fn rows_csv(names: &[String], rows: &Mat) -> String {
    let mut out = names.iter().map(|name| field(name, names.len() == 1)).collect::<Vec<_>>().join(",");
    out.push('\n');
    for row in rows.row_iter() {
        out.push_str(&row.iter().map(|v| float_repr(*v)).collect::<Vec<_>>().join(","));
        out.push('\n');
    }
    out
}

/// A field as `csv.writer` emits it under minimal quoting.
fn field(text: &str, only: bool) -> String {
    let quote = text.contains([',', '"', '\n', '\r']) || (only && text.is_empty());
    if quote { format!("\"{}\"", text.replace('"', "\"\"")) } else { text.to_owned() }
}

pub(crate) fn predictions_csv(header: &str, predictions: &[f64]) -> String {
    let mut out = field(header, true);
    out.push('\n');
    for value in predictions {
        out.push_str(&float_repr(*value));
        out.push('\n');
    }
    out
}
