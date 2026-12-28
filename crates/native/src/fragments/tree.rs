use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use rustc_hash::FxHasher;

use crate::token::{Token, parse_int};

const DEPTH: usize = 900;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TreeError {
    Truncated,
    EmptyGroup,
    UnboundVariable,
    InvalidNumber,
    TrailingTokens,
    TooDeep,
}

impl fmt::Display for TreeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            TreeError::Truncated => "the program ends inside an expression",
            TreeError::EmptyGroup => "empty group",
            TreeError::UnboundVariable => "unbound variable",
            TreeError::InvalidNumber => "invalid number",
            TreeError::TrailingTokens => "trailing tokens",
            TreeError::TooDeep => "nested too deeply",
        })
    }
}

impl std::error::Error for TreeError {}

struct Node {
    op: Token,
    pos: Box<[Tree]>,
    neg: Box<[Tree]>,
    var: Option<usize>,
    axes: Box<[usize]>,
    len: usize,
    free: bool,
    hash: u64,
}

#[derive(Clone)]
pub(crate) struct Tree(Arc<Node>);

impl PartialEq for Tree {
    fn eq(&self, other: &Tree) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
            || (self.0.hash == other.0.hash && self.0.len == other.0.len && self.0.op == other.0.op && self.0.pos == other.0.pos && self.0.neg == other.0.neg)
    }
}

impl Eq for Tree {}

impl Hash for Tree {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.0.hash);
    }
}

impl fmt::Debug for Tree {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let tokens: Vec<String> = self.tokens().iter().map(Token::to_string).collect();
        write!(f, "Tree({})", tokens.join(" "))
    }
}

fn column(op: &Token) -> Option<usize> {
    match op {
        Token::Var(k) => (*k as usize).checked_sub(1),
        Token::Literal(literal) => {
            let index = parse_int(literal.as_str().strip_prefix('x')?)?.to_i64();
            usize::try_from(index).ok()?.checked_sub(1)
        }
        _ => None,
    }
}

impl Tree {
    pub(crate) fn new(op: Token, pos: Vec<Tree>, neg: Vec<Tree>) -> Tree {
        let var = if pos.is_empty() && neg.is_empty() { column(&op) } else { None };
        let mut axes: Vec<usize> = var.into_iter().collect();
        let mut len = 1;
        let mut free = op == Token::Constant;
        let mut hasher = FxHasher::default();
        op.hash(&mut hasher);
        for child in pos.iter().chain(&neg) {
            axes.extend_from_slice(&child.0.axes);
            len += child.0.len;
            free |= child.0.free;
        }
        for child in &pos {
            hasher.write_u64(child.0.hash);
        }
        hasher.write_usize(pos.len());
        for child in &neg {
            hasher.write_u64(child.0.hash);
        }
        if op.group().is_some() {
            len += 1 + usize::from(!neg.is_empty());
        }
        axes.sort_unstable();
        axes.dedup();
        Tree(Arc::new(Node { op, pos: pos.into(), neg: neg.into(), var, axes: axes.into(), len, free, hash: hasher.finish() }))
    }

    pub(crate) fn leaf(op: Token) -> Tree {
        Tree::new(op, Vec::new(), Vec::new())
    }

    pub(crate) fn op(&self) -> &Token {
        &self.0.op
    }

    pub(crate) fn pos(&self) -> &[Tree] {
        &self.0.pos
    }

    pub(crate) fn neg(&self) -> &[Tree] {
        &self.0.neg
    }

    pub(crate) fn axes(&self) -> &[usize] {
        &self.0.axes
    }

    pub(crate) fn var(&self) -> Option<usize> {
        self.0.var
    }

    pub(crate) fn len(&self) -> usize {
        self.0.len
    }

    pub(crate) fn free(&self) -> bool {
        self.0.free
    }

    pub(crate) fn tokens(&self) -> Vec<Token> {
        let mut out = Vec::with_capacity(self.0.len);
        self.write(&mut out);
        out
    }

    fn write(&self, out: &mut Vec<Token>) {
        out.push(self.0.op.clone());
        for child in self.0.pos.iter() {
            child.write(out);
        }
        if let Some((turn, end)) = self.0.op.group() {
            if !self.0.neg.is_empty() {
                out.push(turn);
                for child in self.0.neg.iter() {
                    child.write(out);
                }
            }
            out.push(end);
        }
    }

    pub(crate) fn write_text(&self, out: &mut String) {
        self.0.op.write_text(out);
        out.push('\0');
        for child in self.0.pos.iter() {
            child.write_text(out);
        }
        if let Some((turn, end)) = self.0.op.group() {
            if !self.0.neg.is_empty() {
                turn.write_text(out);
                out.push('\0');
                for child in self.0.neg.iter() {
                    child.write_text(out);
                }
            }
            end.write_text(out);
            out.push('\0');
        }
    }

    pub(crate) fn unit(&self) -> Tree {
        if self.0.op != Token::MulOpen {
            return self.clone();
        }
        let keep = |members: &[Tree]| members.iter().filter(|c| c.0.op != Token::Constant).cloned().collect();
        Tree::new(Token::MulOpen, keep(&self.0.pos), keep(&self.0.neg))
    }

    pub(crate) fn parse(tokens: &[Token], inputs: usize) -> Result<Tree, TreeError> {
        let mut at = 0;
        let tree = term(tokens, inputs, &mut at, 0)?;
        if at != tokens.len() {
            return Err(TreeError::TrailingTokens);
        }
        Ok(tree)
    }
}

fn term(tokens: &[Token], inputs: usize, at: &mut usize, depth: usize) -> Result<Tree, TreeError> {
    if depth > DEPTH {
        return Err(TreeError::TooDeep);
    }
    let op = tokens.get(*at).ok_or(TreeError::Truncated)?;
    *at += 1;
    if let Some((turn, end)) = op.group() {
        let (mut add, mut sub) = (Vec::new(), Vec::new());
        loop {
            let next = tokens.get(*at).ok_or(TreeError::Truncated)?;
            if *next == turn || *next == end {
                break;
            }
            add.push(term(tokens, inputs, at, depth + 1)?);
        }
        if tokens[*at] == turn {
            *at += 1;
            while *tokens.get(*at).ok_or(TreeError::Truncated)? != end {
                sub.push(term(tokens, inputs, at, depth + 1)?);
            }
        }
        *at += 1;
        if add.is_empty() && sub.is_empty() {
            return Err(TreeError::EmptyGroup);
        }
        return Ok(Tree::new(op.clone(), add, sub));
    }
    if op.is_binary() {
        let left = term(tokens, inputs, at, depth + 1)?;
        let right = term(tokens, inputs, at, depth + 1)?;
        return Ok(Tree::new(op.clone(), vec![left, right], Vec::new()));
    }
    if op.is_unary() {
        return Ok(Tree::new(op.clone(), vec![term(tokens, inputs, at, depth + 1)?], Vec::new()));
    }
    match op {
        Token::Var(k) => {
            if !(1..=inputs).contains(&(*k as usize)) {
                return Err(TreeError::UnboundVariable);
            }
        }
        Token::Constant | Token::Pi | Token::E => {}
        Token::Literal(literal) => match literal.as_str().strip_prefix('x') {
            Some(index) => {
                let index = parse_int(index).ok_or(TreeError::UnboundVariable)?.to_i64();
                if index < 1 || index as u64 > inputs as u64 {
                    return Err(TreeError::UnboundVariable);
                }
            }
            None => {
                if !literal.float().is_some_and(f64::is_finite) {
                    return Err(TreeError::InvalidNumber);
                }
            }
        },
        _ => return Err(TreeError::InvalidNumber),
    }
    Ok(Tree::leaf(op.clone()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::token::parse_program;

    fn parse(text: &str, inputs: usize) -> Result<Tree, TreeError> {
        Tree::parse(&parse_program(&text.split_whitespace().collect::<Vec<_>>()), inputs)
    }

    #[test]
    fn round_trips_and_properties() {
        let text = "<mul> <constant> x2 sin + x1 2 <div> x3 </mul>";
        let tree = parse(text, 3).unwrap();
        assert_eq!(tree.tokens(), parse_program(&text.split_whitespace().collect::<Vec<_>>()));
        assert_eq!(tree.len(), 10);
        assert_eq!(tree.axes(), [0, 1, 2]);
        assert!(tree.free());
        let unit = tree.unit();
        assert!(!unit.free());
        assert_eq!(unit.len(), 9);
        assert_eq!(parse("<add> x1 </add>", 1).unwrap().len(), 3);
        assert_eq!(parse("<add> x1 <sub> </add>", 1).unwrap().len(), 3);
        assert_eq!(parse("x01", 2).unwrap().axes(), [0]);
        assert_ne!(parse("x01", 2).unwrap(), parse("x1", 2).unwrap());
        assert_eq!(parse("+ x1 x2", 2).unwrap(), parse("+ x1 x2", 2).unwrap());
    }

    #[test]
    fn malformed_programs() {
        assert_eq!(parse("+ x1", 2), Err(TreeError::Truncated));
        assert_eq!(parse("<add> </add>", 2), Err(TreeError::EmptyGroup));
        assert_eq!(parse("<add> <sub> </add>", 2), Err(TreeError::EmptyGroup));
        assert_eq!(parse("x3", 2), Err(TreeError::UnboundVariable));
        assert_eq!(parse("x0", 2), Err(TreeError::UnboundVariable));
        assert_eq!(parse("xy", 2), Err(TreeError::UnboundVariable));
        assert_eq!(parse("3/4", 2), Err(TreeError::InvalidNumber));
        assert_eq!(parse("inf", 2), Err(TreeError::InvalidNumber));
        assert_eq!(parse("</add>", 2), Err(TreeError::InvalidNumber));
        assert_eq!(parse("x1 x2", 2), Err(TreeError::TrailingTokens));
        assert_eq!(parse("<add> x1 x2", 2), Err(TreeError::Truncated));
        let deep = vec!["neg"; 2000].join(" ") + " x1";
        assert_eq!(parse(&deep, 1), Err(TreeError::TooDeep));
    }
}
