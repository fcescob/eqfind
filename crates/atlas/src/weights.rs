use std::sync::LazyLock;

use eqfind_attention::Model;

static ADAPTIVE: LazyLock<Model> =
    LazyLock::new(|| Model::from_bytes(include_bytes!("../algebra_atlas.npz")).expect("embedded checkpoint holds a transformer"));

pub(crate) fn weights() -> &'static Model {
    &ADAPTIVE
}
