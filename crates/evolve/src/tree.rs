use std::fmt;

pub const NODES: usize = 23;
pub const PARAMS: usize = 7;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Op {
    Var = 0,
    Shift = 1,
    Gain = 2,
    Power = 3,
    Square = 4,
    Cube = 5,
    Inv = 6,
    Root = 7,
    Log = 8,
    Exp = 9,
    Sin = 10,
    Cos = 11,
    Tanh = 12,
    Abs = 13,
    Add = 14,
    Mul = 15,
    Div = 16,
}

impl Op {
    pub const ALL: [Op; 17] = [
        Op::Var,
        Op::Shift,
        Op::Gain,
        Op::Power,
        Op::Square,
        Op::Cube,
        Op::Inv,
        Op::Root,
        Op::Log,
        Op::Exp,
        Op::Sin,
        Op::Cos,
        Op::Tanh,
        Op::Abs,
        Op::Add,
        Op::Mul,
        Op::Div,
    ];

    pub const fn code(self) -> u8 {
        self as u8
    }

    pub const fn from_code(code: u8) -> Option<Op> {
        if (code as usize) < Self::ALL.len() { Some(Self::ALL[code as usize]) } else { None }
    }

    pub const fn is_parameter(self) -> bool {
        matches!(self, Op::Shift | Op::Gain | Op::Power | Op::Add)
    }

    pub const fn is_binary(self) -> bool {
        self as u8 >= Op::Add as u8
    }

    pub const fn arity(self) -> usize {
        match self {
            Op::Var => 0,
            Op::Add | Op::Mul | Op::Div => 2,
            _ => 1,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gene {
    pub op: Op,
    pub span: u8,
    params: u8,
    pub k: f64,
}

const VACANT: Gene = Gene { op: Op::Var, span: 0, params: 0, k: 0.0 };

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TreeError {
    Full,
    MissingOperand(Op),
    InvalidVariable(f64),
    NotOneExpression(usize),
}

impl fmt::Display for TreeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TreeError::Full => write!(f, "expression exceeds {NODES} instructions"),
            TreeError::MissingOperand(op) => write!(f, "{op:?} lacks an operand"),
            TreeError::InvalidVariable(k) => write!(f, "{k} is not an input column index"),
            TreeError::NotOneExpression(roots) => {
                write!(f, "program yields {roots} values instead of one expression")
            }
        }
    }
}

impl std::error::Error for TreeError {}

#[derive(Clone, Copy)]
pub struct Tree {
    n: u8,
    p: u8,
    code: [Gene; NODES],
}

impl Default for Tree {
    fn default() -> Self {
        Self::new()
    }
}

impl PartialEq for Tree {
    fn eq(&self, other: &Self) -> bool {
        self.genes() == other.genes()
    }
}

impl fmt::Debug for Tree {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.genes().iter().map(|g| (g.op, g.k))).finish()
    }
}

impl Tree {
    pub const fn new() -> Self {
        Self { n: 0, p: 0, code: [VACANT; NODES] }
    }

    pub fn var(index: usize) -> Self {
        let mut tree = Self::new();
        tree.put(Op::Var, index as f64);
        tree
    }

    pub fn from_postfix<I>(program: I) -> Result<Self, TreeError>
    where
        I: IntoIterator<Item = (Op, f64)>,
    {
        let mut tree = Self::new();
        for (op, k) in program {
            tree.push(op, k)?;
        }
        match tree.roots() {
            1 => Ok(tree),
            roots => Err(TreeError::NotOneExpression(roots)),
        }
    }

    pub const fn len(&self) -> usize {
        self.n as usize
    }

    pub const fn is_empty(&self) -> bool {
        self.n == 0
    }

    pub const fn params(&self) -> usize {
        self.p as usize
    }

    pub fn genes(&self) -> &[Gene] {
        &self.code[..self.len()]
    }

    pub fn roots(&self) -> usize {
        let mut roots = 0;
        let mut end = self.len();
        while end > 0 {
            end -= self.code[end - 1].span as usize;
            roots += 1;
        }
        roots
    }

    pub fn push(&mut self, op: Op, k: f64) -> Result<(), TreeError> {
        let n = self.len();
        if n == NODES {
            return Err(TreeError::Full);
        }
        match op.arity() {
            0 => {
                if !(k >= 0.0 && k <= u32::MAX as f64 && k.fract() == 0.0) {
                    return Err(TreeError::InvalidVariable(k));
                }
            }
            1 if n == 0 => return Err(TreeError::MissingOperand(op)),
            2 if n == 0 || n == self.code[n - 1].span as usize => {
                return Err(TreeError::MissingOperand(op));
            }
            _ => {}
        }
        self.put(op, k);
        Ok(())
    }

    pub fn branch(&self, i: usize) -> Tree {
        let mut branch = Tree::new();
        branch.extend(self, i + 1 - self.code[i].span as usize, i + 1);
        branch
    }

    pub fn replace(&self, i: usize, branch: &Tree) -> Tree {
        let mut tree = Tree::new();
        let start = i + 1 - self.code[i].span as usize;
        if branch.is_empty() || start + branch.len() + self.len() - i - 1 > NODES {
            return tree;
        }
        tree.extend(self, 0, start);
        tree.extend(branch, 0, branch.len());
        tree.append(self, i + 1, self.len());
        tree
    }

    pub fn unary(&self, op: Op, k: f64) -> Tree {
        if self.is_empty() || self.len() == NODES {
            return Tree::new();
        }
        let mut tree = *self;
        tree.put(op, k);
        tree
    }

    pub fn binary(&self, b: &Tree, op: Op, k: f64) -> Tree {
        if self.is_empty() || b.is_empty() || self.len() + b.len() >= NODES {
            return Tree::new();
        }
        let mut tree = *self;
        tree.extend(b, 0, b.len());
        tree.put(op, k);
        tree
    }

    pub(crate) fn constant_mut(&mut self, i: usize) -> &mut f64 {
        &mut self.code[..self.n as usize][i].k
    }

    pub fn clear(&mut self) {
        self.n = 0;
        self.p = 0;
    }

    pub fn graft(&mut self, source: &Tree, i: usize) {
        self.extend(source, i + 1 - source.code[i].span as usize, i + 1);
    }

    pub fn rewrite(&mut self, t: &Tree, at: usize, size: usize, fill: impl FnOnce(&mut Tree)) {
        self.clear();
        let old = t.code[at];
        let start = at + 1 - old.span as usize;
        if size == 0 || start + size + t.len() - at - 1 > NODES {
            return;
        }
        self.code = t.code;
        self.n = start as u8;
        fill(self);
        debug_assert_eq!(self.len(), start + size);
        let new = self.code[start + size - 1];
        let above = &t.code[at + 1..t.len()];
        for (j, (out, gene)) in self.code[start + size..][..above.len()].iter_mut().zip(above).enumerate() {
            let holds = gene.span as usize > j + 1;
            let shifted = |count: u8, old: u8, new: u8| if holds { count - old + new } else { count };
            *out = Gene { span: shifted(gene.span, old.span, new.span), params: shifted(gene.params, old.params, new.params), ..*gene };
        }
        self.n += above.len() as u8;
        self.p = t.p - old.params + new.params;
    }

    pub fn put(&mut self, op: Op, k: f64) {
        let n = self.len();
        let mut span = 1;
        let mut params = op.is_parameter() as u8;
        if op != Op::Var {
            span += self.code[n - 1].span as usize;
            params += self.code[n - 1].params;
        }
        if op.is_binary() {
            let left = self.code[n - span];
            span += left.span as usize;
            params += left.params;
        }
        self.code[n] = Gene { op, span: span as u8, params, k };
        self.n += 1;
        self.p += op.is_parameter() as u8;
    }

    pub fn pop(&mut self) -> Gene {
        let gene = self.code[self.len() - 1];
        self.n -= 1;
        self.p -= gene.op.is_parameter() as u8;
        gene
    }

    fn append(&mut self, source: &Tree, begin: usize, end: usize) {
        for gene in &source.code[begin..end] {
            self.put(gene.op, gene.k);
        }
    }

    fn extend(&mut self, source: &Tree, begin: usize, end: usize) {
        let genes = &source.code[begin..end];
        let n = self.len();
        let (blocks, rest) = genes.as_chunks::<4>();
        let (out, tail) = self.code[n..n + genes.len()].as_chunks_mut::<4>();
        out.iter_mut().zip(blocks).for_each(|(out, block)| *out = *block);
        if let ([a, b, ..], [x, y, ..]) = (&mut *tail, rest) {
            (*a, *b) = (*x, *y);
        }
        if let (Some(out), Some(gene)) = (tail.last_mut(), rest.last()) {
            *out = *gene;
        }
        self.n += genes.len() as u8;
        let mut root = end;
        while root > begin {
            let gene = source.code[root - 1];
            self.p += gene.params;
            root -= gene.span as usize;
        }
    }
}
