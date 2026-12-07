use anyhow::{ensure, Result};
use caseless::Caseless;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::sync::LazyLock;
use unicode_normalization::UnicodeNormalization;

use tract_onnx::prelude::*;
#[derive(Deserialize)]
struct Vocabulary {
    grams: Vec<String>,
    labels: Vec<String>,
}
static VOCAB: LazyLock<Vocabulary> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../model/username/features.json"))
        .expect("embedded vocabulary")
});
static TREE: LazyLock<TypedRunnableModel<TypedModel>> = LazyLock::new(|| {
    crate::graph::load(include_bytes!("../model/username/tree.onnx")).expect("embedded CART graph")
});
static SPACES: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[\s\x1c-\x1f]{2,}").unwrap());

#[derive(Serialize)]
pub struct Prediction<'a> {
    pub username: &'a str,
    pub label: &'static str,
}

pub fn predict(username: &str) -> Result<Prediction<'_>> {
    let normalized = username.nfkc().collect::<String>();
    let trimmed =
        normalized.trim_matches(|c: char| c.is_whitespace() || ('\x1c'..='\x1f').contains(&c));
    ensure!(!trimmed.is_empty(), "用户名不能为空");
    let folded = trimmed.chars().default_case_fold().collect::<String>();
    let features = SPACES.replace_all(&folded, " ");
    let present = VOCAB
        .grams
        .iter()
        .map(|g| features.contains(g))
        .collect::<Vec<_>>();
    let index = *TREE.run(tvec!(tensor1(&present).into()))?[0].to_scalar::<i64>()?;
    Ok(Prediction {
        username,
        label: &VOCAB.labels[index as usize],
    })
}
