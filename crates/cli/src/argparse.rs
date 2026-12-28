use crate::fault::{Fault, Outcome};
use crate::json::Value;
use crate::pytext::{BigInt, decimal_digit, repr};
use crate::wrap::{self, Options};

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Arg {
    None,
    Flag(bool),
    Text(String),
    Int(BigInt),
    Float(f64),
    Names(Vec<String>),
    Object(Vec<(String, Value)>),
    List(Vec<String>),
}

pub(crate) enum Refused {
    Invalid,
    Because(String),
    Fault(Fault),
}

pub(crate) type Convert = fn(&str) -> Result<Arg, Refused>;

fn text(value: &str) -> Result<Arg, Refused> {
    Ok(Arg::Text(value.to_owned()))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Action {
    Help,
    StoreTrue,
    Store,
    Append,
    Command,
}

#[derive(Clone)]
pub(crate) struct Spec {
    pub(crate) dest: &'static str,
    pub(crate) flags: &'static [&'static str],
    pub(crate) action: Action,
    pub(crate) metavar: Option<&'static str>,
    pub(crate) help: Option<&'static str>,
    pub(crate) convert: Convert,
    pub(crate) type_name: &'static str,
    pub(crate) choices: &'static [&'static str],
    pub(crate) optional: bool,
    pub(crate) default: Option<Arg>,
    pub(crate) exclusive: Option<u8>,
    pub(crate) section: usize,
}

impl Spec {
    const BASE: Spec = Spec {
        dest: "",
        flags: &[],
        action: Action::Store,
        metavar: None,
        help: None,
        convert: text,
        type_name: "str",
        choices: &[],
        optional: false,
        default: Some(Arg::None),
        exclusive: None,
        section: 1,
    };

    pub(crate) fn option(dest: &'static str, flags: &'static [&'static str], help: &'static str) -> Spec {
        Spec { dest, flags, help: Some(help), ..Spec::BASE }
    }

    pub(crate) fn flag(dest: &'static str, flags: &'static [&'static str], help: &'static str) -> Spec {
        Spec { action: Action::StoreTrue, default: Some(Arg::Flag(false)), ..Spec::option(dest, flags, help) }
    }

    pub(crate) fn positional(dest: &'static str, metavar: &'static str, help: &'static str) -> Spec {
        Spec { dest, metavar: Some(metavar), help: Some(help), section: 0, ..Spec::BASE }
    }

    pub(crate) fn metavar(self, metavar: &'static str) -> Spec {
        Spec { metavar: Some(metavar), ..self }
    }

    pub(crate) fn typed(self, type_name: &'static str, convert: Convert) -> Spec {
        Spec { type_name, convert, ..self }
    }

    pub(crate) fn default(self, default: Arg) -> Spec {
        Spec { default: Some(default), ..self }
    }

    pub(crate) fn unset(self) -> Spec {
        Spec { default: None, ..self }
    }

    fn is_option(&self) -> bool {
        !self.flags.is_empty()
    }

    fn takes_value(&self) -> bool {
        matches!(self.action, Action::Store | Action::Append)
    }

    fn name(&self) -> String {
        if self.is_option() { self.flags.join("/") } else { self.metavar.unwrap_or(self.dest).to_owned() }
    }

    fn value_name(&self) -> String {
        match self.metavar {
            Some(metavar) => metavar.to_owned(),
            None if !self.choices.is_empty() => format!("{{{}}}", self.choices.join(",")),
            None if self.is_option() => self.dest.to_uppercase(),
            None => self.dest.to_owned(),
        }
    }
}

pub(crate) struct Command {
    pub(crate) name: &'static str,
    pub(crate) title: &'static str,
    pub(crate) parser: fn() -> Parser,
}

pub(crate) struct Parser {
    pub(crate) prog: String,
    pub(crate) description: String,
    pub(crate) epilog: &'static str,
    pub(crate) specs: Vec<Spec>,
    pub(crate) sections: Vec<&'static str>,
    pub(crate) commands: Vec<Command>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Namespace(Vec<(&'static str, Arg)>);

impl Namespace {
    fn set(&mut self, dest: &'static str, value: Arg) {
        match self.0.iter_mut().find(|(k, _)| *k == dest) {
            Some(slot) => slot.1 = value,
            None => self.0.push((dest, value)),
        }
    }

    fn has(&self, dest: &str) -> bool {
        self.0.iter().any(|(k, _)| *k == dest)
    }

    pub(crate) fn get(&self, dest: &str) -> &Arg {
        self.0.iter().find(|(k, _)| *k == dest).map_or(&Arg::None, |(_, v)| v)
    }

    pub(crate) fn text(&self, dest: &str) -> Option<&str> {
        match self.get(dest) {
            Arg::Text(s) => Some(s),
            _ => None,
        }
    }

    pub(crate) fn flag(&self, dest: &str) -> bool {
        matches!(self.get(dest), Arg::Flag(true))
    }

    fn update(&mut self, other: Namespace) {
        for (dest, value) in other.0 {
            self.set(dest, value);
        }
    }
}

pub(crate) enum Parsed {
    Args(Namespace, Vec<String>),
    Help(String),
}

struct Complaint {
    argument: Option<String>,
    message: String,
}

impl Complaint {
    fn about(spec: &Spec, message: impl Into<String>) -> Complaint {
        Complaint { argument: Some(spec.name()), message: message.into() }
    }

    fn general(message: impl Into<String>) -> Complaint {
        Complaint { argument: None, message: message.into() }
    }
}

enum Stop {
    Complaint(Complaint),
    Fault(Fault),
    Help(String),
}

impl From<Complaint> for Stop {
    fn from(c: Complaint) -> Stop {
        Stop::Complaint(c)
    }
}

struct OptionUse {
    spec: Option<usize>,
    flag: String,
    separator: Option<&'static str>,
    attached: Option<String>,
}

impl Parser {
    fn option(&self, flag: &str) -> Option<usize> {
        self.specs.iter().position(|spec| spec.flags.contains(&flag))
    }

    fn positionals(&self) -> Vec<usize> {
        (0..self.specs.len()).filter(|&i| !self.specs[i].is_option()).collect()
    }

    fn classify(&self, arg: &str) -> Option<OptionUse> {
        if !arg.starts_with('-') {
            return None;
        }
        let known = |flag: &str, separator, attached: Option<&str>| {
            Some(OptionUse { spec: self.option(flag), flag: flag.to_owned(), separator, attached: attached.map(str::to_owned) })
        };
        if self.option(arg).is_some() {
            return known(arg, None, None);
        }
        if arg.chars().count() == 1 {
            return None;
        }
        if let Some((flag, value)) = arg.split_once('=')
            && self.option(flag).is_some()
        {
            return known(flag, Some("="), Some(value));
        }
        if !arg.starts_with("--") {
            let mut chars = arg.char_indices();
            chars.next();
            let end = chars.nth(1).map_or(arg.len(), |(i, _)| i);
            let (short, rest) = arg.split_at(end);
            if self.option(short).is_some() {
                return known(short, Some(""), Some(rest));
            }
        }
        let digits = |s: &str| !s.is_empty() && s.chars().all(|c| decimal_digit(c).is_some());
        let body = &arg[1..];
        let negative = digits(body) || body.split_once('.').is_some_and(|(whole, fraction)| digits(fraction) && (whole.is_empty() || digits(whole)));
        if negative || arg.contains(' ') {
            return None;
        }
        Some(OptionUse { spec: None, flag: arg.to_owned(), separator: None, attached: None })
    }

    fn parse_known(&self, args: &[String]) -> Outcome<Parsed> {
        match self.parse_inner(args) {
            Ok(parsed) => Ok(parsed),
            Err(Stop::Help(text)) => Ok(Parsed::Help(text)),
            Err(Stop::Fault(fault)) => Err(fault),
            Err(Stop::Complaint(complaint)) => {
                let message = match complaint.argument {
                    Some(name) => format!("argument {name}: {}", complaint.message),
                    None => complaint.message,
                };
                Err(self.error(&message))
            }
        }
    }

    pub(crate) fn parse(&self, args: &[String]) -> Outcome<Parsed> {
        match self.parse_known(args)? {
            Parsed::Args(_, extras) if !extras.is_empty() => Err(self.error(&format!("unrecognized arguments: {}", extras.join(" ")))),
            parsed => Ok(parsed),
        }
    }

    pub(crate) fn error(&self, message: &str) -> Fault {
        Fault::value(format!("{message}  See {} --help.", self.prog))
    }

    fn convert(&self, spec: &Spec, value: &str) -> Result<Arg, Stop> {
        let converted = (spec.convert)(value).map_err(|refused| match refused {
            Refused::Because(message) => Stop::Complaint(Complaint::about(spec, message)),
            Refused::Invalid => Stop::Complaint(Complaint::about(spec, format!("invalid {} value: {}", spec.type_name, repr(value)))),
            Refused::Fault(fault) => Stop::Fault(fault),
        })?;
        if !spec.choices.is_empty() && !spec.choices.contains(&value) {
            let message = format!("invalid choice: {} (choose from {})", repr(value), spec.choices.join(", "));
            return Err(Complaint::about(spec, message).into());
        }
        Ok(converted)
    }

    fn parse_inner(&self, args: &[String]) -> Result<Parsed, Stop> {
        let mut pattern: Vec<u8> = Vec::with_capacity(args.len());
        let mut uses: Vec<Option<OptionUse>> = Vec::with_capacity(args.len());
        let mut literal = false;
        for arg in args {
            if literal {
                pattern.push(b'A');
                uses.push(None);
            } else if arg == "--" {
                literal = true;
                pattern.push(b'-');
                uses.push(None);
            } else {
                let option = self.classify(arg);
                pattern.push(if option.is_some() { b'O' } else { b'A' });
                uses.push(option);
            }
        }
        let mut namespace = Namespace::default();
        for spec in &self.specs {
            if let Some(default) = &spec.default
                && !namespace.has(spec.dest)
            {
                namespace.set(spec.dest, default.clone());
            }
        }
        let mut state = State { parser: self, args, namespace, seen: vec![false; self.specs.len()], given: vec![false; self.specs.len()], extras: Vec::new() };
        let mut positionals = self.positionals();
        let last_option = uses.iter().rposition(Option::is_some);
        let mut at = 0;
        while last_option.is_some_and(|last| at <= last) {
            let next_option = (at..args.len()).find(|&i| uses[i].is_some()).expect("an option remains");
            if at != next_option {
                let end = state.consume_positionals(&mut positionals, &pattern, at)?;
                if end > at {
                    at = end;
                    continue;
                }
            }
            if uses[at].is_none() {
                state.extras.extend(args[at..next_option].iter().cloned());
                at = next_option;
            }
            at = state.consume_option(uses[at].as_ref().expect("classified as an option"), &pattern, at)?;
        }
        let stop = state.consume_positionals(&mut positionals, &pattern, at)?;
        state.extras.extend(args[stop..].iter().cloned());
        let required: Vec<String> = (0..self.specs.len())
            .filter(|&i| !state.seen[i] && !self.specs[i].is_option() && !self.specs[i].optional && self.specs[i].action != Action::Command)
            .map(|i| self.specs[i].name())
            .collect();
        if !required.is_empty() {
            return Err(Complaint::general(format!("the following arguments are required: {}", required.join(", "))).into());
        }
        Ok(Parsed::Args(state.namespace, state.extras))
    }
}

struct State<'a> {
    parser: &'a Parser,
    args: &'a [String],
    namespace: Namespace,
    seen: Vec<bool>,
    given: Vec<bool>,
    extras: Vec<String>,
}

#[derive(Clone, Copy)]
enum Share {
    One,
    Optional,
    Rest,
}

fn match_shares(shares: &[Share], pattern: &[u8]) -> Option<Vec<usize>> {
    let Some((share, rest)) = shares.split_first() else { return Some(Vec::new()) };
    let dashes = |from: usize| pattern[from..].iter().take_while(|c| **c == b'-').count();
    let lead = dashes(0);
    for skipped in (0..=lead).rev() {
        let mut candidates = Vec::new();
        let has_argument = pattern.get(skipped) == Some(&b'A');
        match share {
            Share::Rest if has_argument => {
                let tail = pattern.len();
                candidates.extend((skipped + 1..=tail).rev());
            }
            Share::Rest => {}
            Share::One | Share::Optional => {
                if has_argument {
                    let trail = dashes(skipped + 1);
                    candidates.extend((0..=trail).rev().map(|k| skipped + 1 + k));
                }
                if matches!(share, Share::Optional) {
                    let trail = dashes(skipped);
                    candidates.extend((0..=trail).rev().map(|k| skipped + k));
                }
            }
        }
        for end in candidates {
            if let Some(mut lengths) = match_shares(rest, &pattern[end..]) {
                lengths.insert(0, end);
                return Some(lengths);
            }
        }
    }
    None
}

impl State<'_> {
    fn take(&mut self, index: usize, values: &[String], explicit: bool) -> Result<(), Stop> {
        let spec = &self.parser.specs[index];
        self.seen[index] = true;
        let converted = match (spec.action, values.first()) {
            (Action::Store | Action::Append, Some(value)) => Some(self.parser.convert(spec, value)?),
            _ => None,
        };
        if explicit || !values.is_empty() {
            self.given[index] = true;
            if let Some(group) = spec.exclusive {
                let conflict = (0..self.parser.specs.len()).find(|&i| i != index && self.given[i] && self.parser.specs[i].exclusive == Some(group));
                if let Some(other) = conflict {
                    let message = format!("not allowed with argument {}", self.parser.specs[other].name());
                    return Err(Complaint::about(spec, message).into());
                }
            }
        }
        match spec.action {
            Action::Help => return Err(Stop::Help(self.parser.help())),
            Action::StoreTrue => self.namespace.set(spec.dest, Arg::Flag(true)),
            Action::Store => {
                if let Some(value) = converted {
                    self.namespace.set(spec.dest, value);
                }
            }
            Action::Append => {
                let Some(Arg::Text(value)) = converted else { unreachable!("repeatable options hold text") };
                let mut list = match self.namespace.get(spec.dest) {
                    Arg::List(list) => list.clone(),
                    _ => Vec::new(),
                };
                list.push(value);
                self.namespace.set(spec.dest, Arg::List(list));
            }
            Action::Command => self.command(spec, values)?,
        }
        Ok(())
    }

    fn command(&mut self, spec: &Spec, values: &[String]) -> Result<(), Stop> {
        let name = values[0].as_str();
        let parser = self.parser;
        let Some(command) = parser.commands.iter().find(|c| c.name == name) else {
            let names: Vec<&str> = parser.commands.iter().map(|c| c.name).collect();
            let message = format!("invalid choice: {} (choose from {})", repr(name), names.join(", "));
            return Err(Complaint::about(spec, message).into());
        };
        self.namespace.set(spec.dest, Arg::Text(name.to_owned()));
        match (command.parser)().parse_known(&values[1..]).map_err(Stop::Fault)? {
            Parsed::Help(text) => Err(Stop::Help(text)),
            Parsed::Args(namespace, extras) => {
                self.namespace.update(namespace);
                self.extras.extend(extras);
                Ok(())
            }
        }
    }

    fn consume_option(&mut self, usage: &OptionUse, pattern: &[u8], start: usize) -> Result<usize, Stop> {
        let parser = self.parser;
        let mut actions: Vec<(usize, Vec<String>)> = Vec::new();
        let (mut spec, mut flag) = (usage.spec, usage.flag.clone());
        let (mut separator, mut attached) = (usage.separator, usage.attached.clone());
        let stop = loop {
            let Some(index) = spec else {
                self.extras.push(self.args[start].clone());
                return Ok(start + 1);
            };
            let current = &parser.specs[index];
            match attached.take() {
                Some(value) => {
                    let single_dash = !flag.starts_with("--");
                    if !current.takes_value() && single_dash && !value.is_empty() {
                        if separator == Some("=") || value.starts_with('-') {
                            return Err(Complaint::about(current, format!("ignored explicit argument {}", repr(&value))).into());
                        }
                        actions.push((index, Vec::new()));
                        let mut rest = value.chars();
                        let next: String = format!("-{}", rest.next().expect("nonempty value"));
                        let rest = rest.as_str();
                        match parser.option(&next) {
                            Some(found) => {
                                spec = Some(found);
                                flag = next;
                                if rest.is_empty() {
                                    separator = None;
                                } else if let Some(value) = rest.strip_prefix('=') {
                                    separator = Some("=");
                                    attached = Some(value.to_owned());
                                } else {
                                    separator = Some("");
                                    attached = Some(rest.to_owned());
                                }
                            }
                            None => {
                                self.extras.push(format!("-{value}"));
                                break start + 1;
                            }
                        }
                    } else if current.takes_value() {
                        actions.push((index, vec![value]));
                        break start + 1;
                    } else {
                        return Err(Complaint::about(current, format!("ignored explicit argument {}", repr(&value))).into());
                    }
                }
                None => {
                    let count = if current.takes_value() {
                        if pattern.get(start + 1) != Some(&b'A') {
                            return Err(Complaint::about(current, "expected one argument").into());
                        }
                        1
                    } else {
                        0
                    };
                    actions.push((index, self.args[start + 1..start + 1 + count].to_vec()));
                    break start + 1 + count;
                }
            }
        };
        for (index, values) in actions {
            self.take(index, &values, true)?;
        }
        Ok(stop)
    }

    fn consume_positionals(&mut self, positionals: &mut Vec<usize>, pattern: &[u8], start: usize) -> Result<usize, Stop> {
        let parser = self.parser;
        let shares: Vec<Share> = positionals
            .iter()
            .map(|&i| match &parser.specs[i] {
                spec if spec.action == Action::Command => Share::Rest,
                spec if spec.optional => Share::Optional,
                _ => Share::One,
            })
            .collect();
        let available = &pattern[start..];
        let mut lengths = Vec::new();
        for count in (1..=shares.len()).rev() {
            if let Some(found) = match_shares(&shares[..count], available) {
                lengths = found;
                let end: usize = lengths.iter().sum();
                if available.get(end) == Some(&b'O') {
                    while lengths.last() == Some(&0) {
                        lengths.pop();
                    }
                }
                break;
            }
        }
        let mut at = start;
        for (&index, &length) in positionals.iter().zip(&lengths) {
            let mut values: Vec<String> = self.args[at..at + length].to_vec();
            let separated = match parser.specs[index].action {
                Action::Command => pattern.get(at) == Some(&b'-'),
                _ => pattern[at..at + length].contains(&b'-'),
            };
            if separated && let Some(separator) = values.iter().position(|v| v == "--") {
                values.remove(separator);
            }
            at += length;
            self.take(index, &values, false)?;
        }
        positionals.drain(..lengths.len());
        Ok(at)
    }
}

struct Formatter<'a> {
    parser: &'a Parser,
    width: isize,
    max_help_position: isize,
    longest: isize,
}

fn length(s: &str) -> isize {
    s.chars().count() as isize
}

fn pad(count: isize) -> String {
    " ".repeat(count.max(0) as usize)
}

impl Formatter<'_> {
    fn invocation(spec: &Spec) -> String {
        if !spec.is_option() {
            return spec.value_name();
        }
        if !spec.takes_value() {
            return spec.flags.join(", ");
        }
        let value = spec.value_name();
        spec.flags.iter().map(|flag| format!("{flag} {value}")).collect::<Vec<_>>().join(", ")
    }

    fn usage_part(spec: &Spec) -> String {
        if !spec.is_option() {
            return if spec.optional { format!("[{}]", spec.value_name()) } else { spec.value_name() };
        }
        let part = if spec.takes_value() { format!("{} {}", spec.flags[0], spec.value_name()) } else { spec.flags[0].to_owned() };
        if spec.exclusive.is_some() { part } else { format!("[{part}]") }
    }

    fn usage_parts(specs: &[&Spec]) -> Vec<String> {
        let mut parts = Vec::new();
        let mut at = 0;
        while at < specs.len() {
            let spec = specs[at];
            match spec.exclusive {
                Some(group) => {
                    let members: Vec<String> = specs[at..].iter().take_while(|s| s.exclusive == Some(group)).map(|s| Self::usage_part(s)).collect();
                    at += members.len();
                    parts.push(format!("[{}]", members.join(" | ")));
                }
                None => {
                    parts.push(Self::usage_part(spec));
                    if spec.action == Action::Command {
                        parts.push("...".to_owned());
                    }
                    at += 1;
                }
            }
        }
        parts
    }

    fn usage(&self) -> String {
        const PREFIX: &str = "usage: ";
        let visible = |option: bool| -> Vec<&Spec> {
            self.parser.specs.iter().filter(|s| s.help.is_some() || s.action == Action::Command).filter(|s| s.is_option() == option).collect()
        };
        let options = Self::usage_parts(&visible(true));
        let positionals = Self::usage_parts(&visible(false));
        let prog = self.parser.prog.as_str();
        let mut all = vec![prog.to_owned()];
        all.extend(options.iter().cloned());
        all.extend(positionals.iter().cloned());
        let single = all.join(" ");
        if length(PREFIX) + length(&single) <= self.width {
            return format!("{PREFIX}{single}\n\n");
        }
        let lines_of = |parts: &[String], indent: &str, first: Option<&str>| -> Vec<String> {
            let mut lines = Vec::new();
            let mut line: Vec<&str> = Vec::new();
            let mut used = first.map_or(length(indent), length) - 1;
            for part in parts {
                if used + 1 + length(part) > self.width && !line.is_empty() {
                    lines.push(format!("{indent}{}", line.join(" ")));
                    line.clear();
                    used = length(indent) - 1;
                }
                line.push(part);
                used += length(part) + 1;
            }
            if !line.is_empty() {
                lines.push(format!("{indent}{}", line.join(" ")));
            }
            if first.is_some() {
                lines[0] = lines[0][indent.len()..].to_owned();
            }
            lines
        };
        let lines = if 4 * (length(PREFIX) + length(prog)) <= 3 * self.width {
            let indent = pad(length(PREFIX) + length(prog) + 1);
            let mut head = vec![prog.to_owned()];
            if !options.is_empty() {
                head.extend(options.iter().cloned());
                let mut lines = lines_of(&head, &indent, Some(PREFIX));
                lines.extend(lines_of(&positionals, &indent, None));
                lines
            } else if !positionals.is_empty() {
                head.extend(positionals.iter().cloned());
                lines_of(&head, &indent, Some(PREFIX))
            } else {
                head
            }
        } else {
            let indent = pad(length(PREFIX));
            let mut parts = options.clone();
            parts.extend(positionals.iter().cloned());
            let mut lines = lines_of(&parts, &indent, None);
            if lines.len() > 1 {
                lines = lines_of(&options, &indent, None);
                lines.extend(lines_of(&positionals, &indent, None));
            }
            lines.insert(0, prog.to_owned());
            lines
        };
        format!("{PREFIX}{}\n\n", lines.join("\n"))
    }

    fn entry(&self, invocation: &str, help: Option<&str>, indent: isize, out: &mut String) {
        let help_position = (self.longest + 2).min(self.max_help_position);
        let help_width = (self.width - help_position).max(11) as usize;
        let room = help_position - indent - 2;
        let help = help.filter(|text| !text.trim().is_empty());
        let Some(help) = help else {
            out.push_str(&format!("{}{invocation}\n", pad(indent)));
            return;
        };
        let first_indent = if length(invocation) <= room {
            out.push_str(&format!("{}{invocation}{}  ", pad(indent), pad(room - length(invocation))));
            0
        } else {
            out.push_str(&format!("{}{invocation}\n", pad(indent)));
            help_position
        };
        let squeezed = help.split_ascii_whitespace().collect::<Vec<_>>().join(" ");
        let lines = wrap::wrap(&squeezed, Options::new(help_width));
        for (i, line) in lines.iter().enumerate() {
            out.push_str(&format!("{}{line}\n", pad(if i == 0 { first_indent } else { help_position })));
        }
    }

    fn help(&self) -> String {
        let parser = self.parser;
        let mut out = self.usage();
        out.push_str(&parser.description);
        out.push_str("\n\n");
        for (number, title) in parser.sections.iter().enumerate() {
            let mut body = String::new();
            for spec in parser.specs.iter().filter(|s| s.section == number) {
                if spec.action == Action::Command {
                    self.entry(&spec.value_name(), None, 2, &mut body);
                    for command in &parser.commands {
                        self.entry(command.name, Some(command.title), 4, &mut body);
                    }
                } else if spec.help.is_some() {
                    self.entry(&Self::invocation(spec), spec.help, 2, &mut body);
                }
            }
            if !body.is_empty() {
                out.push_str(&format!("\n{title}:\n{body}\n"));
            }
        }
        out.push_str(parser.epilog);
        out.push_str("\n\n");
        let mut text = String::with_capacity(out.len());
        let mut newlines = 0;
        for c in out.chars() {
            newlines = if c == '\n' { newlines + 1 } else { 0 };
            if newlines <= 2 {
                text.push(c);
            }
        }
        format!("{}\n", text.trim_matches('\n'))
    }
}

impl Parser {
    fn help(&self) -> String {
        let width = crate::terminal::columns(80) as isize - 2;
        let mut longest = 0;
        for spec in &self.specs {
            if spec.action == Action::Command {
                longest = longest.max(length(&spec.value_name()) + 2);
                for command in &self.commands {
                    longest = longest.max(length(command.name) + 4);
                }
            } else if spec.help.is_some() {
                longest = longest.max(length(&Formatter::invocation(spec)) + 2);
            }
        }
        Formatter { parser: self, width, max_help_position: 24.min((width - 20).max(4)), longest }.help()
    }
}
