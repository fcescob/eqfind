use eqfind_evolve::{NODES, Op, Tree, TreeError};

fn ops(tree: &Tree) -> Vec<Op> {
    tree.genes().iter().map(|gene| gene.op).collect()
}

fn sample() -> Tree {
    Tree::from_postfix([(Op::Var, 0.0), (Op::Var, 1.0), (Op::Mul, 1.0), (Op::Var, 2.0), (Op::Sin, 1.0), (Op::Add, 2.5)]).unwrap()
}

#[test]
fn opcodes_follow_the_wire_format() {
    assert_eq!(Op::Var.code(), 0);
    assert_eq!(Op::Abs.code(), 13);
    assert_eq!(Op::Div.code(), 16);
    for (code, op) in Op::ALL.into_iter().enumerate() {
        assert_eq!(Op::from_code(code as u8), Some(op));
        assert_eq!(op.is_binary(), op.arity() == 2);
    }
    assert_eq!(Op::from_code(17), None);
    let fitted: Vec<Op> = Op::ALL.into_iter().filter(|op| op.is_parameter()).collect();
    assert_eq!(fitted, [Op::Shift, Op::Gain, Op::Power, Op::Add]);
}

#[test]
fn programs_record_subtree_spans_and_fitted_constants() {
    let tree = sample();
    let spans: Vec<u8> = tree.genes().iter().map(|gene| gene.span).collect();
    assert_eq!(spans, [1, 1, 3, 1, 2, 6]);
    assert_eq!((tree.len(), tree.params(), tree.roots()), (6, 1, 1));
    assert_eq!(tree.genes()[5].k, 2.5);
    assert_eq!(Tree::var(3).genes()[0].k, 3.0);
}

#[test]
fn invalid_programs_are_rejected() {
    let mut tree = Tree::new();
    assert_eq!(tree.push(Op::Sin, 1.0), Err(TreeError::MissingOperand(Op::Sin)));
    assert_eq!(tree.push(Op::Var, -1.0), Err(TreeError::InvalidVariable(-1.0)));
    assert_eq!(tree.push(Op::Var, 0.5), Err(TreeError::InvalidVariable(0.5)));
    tree.push(Op::Var, 0.0).unwrap();
    assert_eq!(tree.push(Op::Mul, 1.0), Err(TreeError::MissingOperand(Op::Mul)));
    for _ in 1..NODES {
        tree.push(Op::Exp, 1.0).unwrap();
    }
    assert_eq!(tree.push(Op::Exp, 1.0), Err(TreeError::Full));
    let two_values = [(Op::Var, 0.0), (Op::Var, 1.0)];
    assert_eq!(Tree::from_postfix(two_values), Err(TreeError::NotOneExpression(2)));
    assert_eq!(Tree::from_postfix(std::iter::empty()), Err(TreeError::NotOneExpression(0)));
}

#[test]
fn branches_are_extracted_and_replaced() {
    let tree = sample();
    assert_eq!(ops(&tree.branch(2)), [Op::Var, Op::Var, Op::Mul]);
    assert_eq!(ops(&tree.branch(4)), [Op::Var, Op::Sin]);
    assert_eq!(tree.branch(5), tree);
    let replaced = tree.replace(2, &Tree::var(7));
    assert_eq!(ops(&replaced), [Op::Var, Op::Var, Op::Sin, Op::Add]);
    assert_eq!(replaced.genes()[0].k, 7.0);
    assert_eq!((replaced.genes()[3].span, replaced.genes()[3].k), (4, 2.5));
    assert!(tree.replace(2, &Tree::new()).is_empty());
}

#[test]
fn combinators_return_the_empty_tree_when_the_result_does_not_fit() {
    let tree = sample();
    let wrapped = tree.unary(Op::Gain, 3.0);
    assert_eq!((wrapped.len(), wrapped.params()), (7, 2));
    let joined = tree.binary(&wrapped, Op::Div, 1.0);
    assert_eq!((joined.len(), joined.genes()[13].span), (14, 14));
    assert!(Tree::new().unary(Op::Sin, 1.0).is_empty());
    assert!(tree.binary(&Tree::new(), Op::Add, 1.0).is_empty());

    let mut full = Tree::var(0);
    while full.len() < NODES {
        full = full.unary(Op::Abs, 1.0);
    }
    assert!(full.unary(Op::Abs, 1.0).is_empty());
    assert!(joined.binary(&wrapped.unary(Op::Exp, 1.0), Op::Mul, 1.0).len() == NODES);
    assert!(joined.binary(&wrapped.unary(Op::Exp, 1.0).unary(Op::Exp, 1.0), Op::Mul, 1.0).is_empty());
    assert!(full.replace(0, &tree).is_empty());
}
