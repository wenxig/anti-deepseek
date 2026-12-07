use anyhow::{ensure, Result};
use base64::{engine::general_purpose::STANDARD, Engine};
use indexmap::IndexMap;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::{collections::HashMap, sync::LazyLock};
use tract_onnx::prelude::*;
use unicode_normalization::UnicodeNormalization;

const MARKERS: [&str; 24] = [
    "首先",
    "其次",
    "最后",
    "总之",
    "因此",
    "例如",
    "举个例子",
    "建议",
    "你可以",
    "如果你",
    "简单来说",
    "取决于",
    "需要注意",
    "具体",
    "通常",
    "其实",
    "可能",
    "我觉得",
    "一般来说",
    "当然",
    "更适合",
    "换句话说",
    "比如",
    "总结",
];
static CLEAN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"chatgpt|deepseek|openai|深度求索|[0-9]+|\r\n?|[ \t]+").unwrap());

#[derive(Deserialize)]
struct Folded {
    chars: String,
    scores: String,
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Model {
    version: u8,
    bins: Option<usize>,
    scale: f64,
    bias: f64,
    threshold: f64,
    weights: String,
    folded: Option<Folded>,
    #[serde(default)]
    length_prior: f64,
}

pub struct TextDetector {
    weights: Vec<u8>,
    bins: usize,
    scale: f64,
    bias: f64,
    threshold: f64,
    lookup: HashMap<char, f32>,
    length_prior: f64,
}

fn js_space(c: char) -> bool {
    (c.is_whitespace() && c != '\u{85}') || c == '\u{feff}'
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TextPrediction {
    pub like_deep_seek: bool,
    pub score: f64,
    pub threshold: f64,
}

impl TextDetector {
    pub fn load(json: &str) -> Result<Self> {
        let model: Model = serde_json::from_str(json)?;
        ensure!(matches!(model.version, 1 | 2), "unsupported text model");
        let bins = model.bins.unwrap_or(8192);
        let weights = STANDARD.decode(model.weights)?;
        ensure!(
            bins.is_power_of_two() && weights.len().checked_sub(24) == Some(bins),
            "invalid weights"
        );
        let mut lookup = HashMap::new();
        if let Some(table) = model.folded {
            let scores = STANDARD.decode(table.scores)?;
            ensure!(
                scores.len() == table.chars.chars().count() * 4,
                "invalid character scores"
            );
            for (c, b) in table.chars.chars().zip(scores.chunks_exact(4)) {
                lookup.insert(c, f32::from_le_bytes(b.try_into()?));
            }
        }
        Ok(Self {
            weights,
            bins,
            scale: model.scale,
            bias: model.bias,
            threshold: model.threshold,
            lookup,
            length_prior: model.length_prior,
        })
    }

    pub fn predict(&self, text: &str) -> Result<TextPrediction> {
        let raw = text.trim_matches(js_space);
        ensure!(!raw.is_empty(), "请输入一段文本");
        let units: Vec<_> = raw.encode_utf16().collect();
        let windows = if units.len() <= 480 {
            vec![units.as_slice()]
        } else {
            let mid = (units.len() - 160) / 2;
            vec![
                &units[..160],
                &units[mid..mid + 160],
                &units[units.len() - 160..],
            ]
        };
        let mut counts = IndexMap::<usize, u32>::new();
        for window in &windows {
            // JS slices may split a surrogate pair. Preserve any dangling units at the edges.
            let start = usize::from((0xdc00..=0xdfff).contains(&window[0]));
            let end =
                window.len() - usize::from((0xd800..=0xdbff).contains(window.last().unwrap()));
            let s = String::from_utf16(&window[start..end])?
                .nfkc()
                .collect::<String>()
                .to_lowercase();
            let clean = CLEAN.replace_all(&s, |m: &regex::Captures| match m[0].as_bytes()[0] {
                b'0'..=b'9' => "0",
                b'\r' => "\n",
                b' ' | b'\t' => " ",
                _ => "",
            });
            let mut clean = clean.as_ref();
            if start == 0 {
                clean = clean.trim_start_matches(js_space);
            }
            if end == window.len() {
                clean = clean.trim_end_matches(js_space);
            }
            let grams: Vec<_> = window[..start]
                .iter()
                .copied()
                .chain(clean.encode_utf16())
                .chain(window[end..].iter().copied())
                .collect();
            for i in 0..grams.len() {
                let mut hash = 2166136261u32;
                for &unit in grams[i..].iter().take(3) {
                    hash = (hash ^ u32::from(unit)).wrapping_mul(16777619);
                    *counts.entry(hash as usize & (self.bins - 1)).or_default() += 1;
                }
            }
            for (i, marker) in MARKERS.iter().enumerate() {
                if clean.contains(marker) {
                    counts.insert(self.bins + i, 3);
                }
            }
        }
        let norm = counts
            .values()
            .map(|&c| f64::from(c).ln_1p().powi(2))
            .sum::<f64>()
            .sqrt();
        let weights = counts
            .keys()
            .map(|&i| f64::from(self.weights[i] as i8))
            .collect::<Vec<_>>();
        let values = counts
            .values()
            .map(|&c| f64::from(c).ln_1p() / norm)
            .collect::<Vec<_>>();
        let sampled = String::from_utf16_lossy(&windows.concat())
            .nfkc()
            .collect::<String>()
            .to_lowercase();
        let mut total = 0.0;
        let mut hits = 0u32;
        for value in sampled.chars().filter_map(|c| self.lookup.get(&c)) {
            total += f64::from(*value);
            hits += 1;
        }
        let length = raw.chars().filter(|&c| !js_space(c)).take(16).count() as i32;
        static GRAPH: LazyLock<TypedRunnableModel<TypedModel>> = LazyLock::new(|| {
            crate::graph::load(include_bytes!("../model/score.onnx")).expect("embedded score graph")
        });
        let inputs = tvec!(
            tensor1(&weights).into(),
            tensor1(&values).into(),
            tensor0(self.scale).into(),
            tensor0(self.bias).into(),
            tensor0(total / f64::from(hits.max(1))).into(),
            tensor0(self.length_prior * f64::from((length - 15).signum())).into()
        );
        let score = *GRAPH.run(inputs)?[0].to_scalar::<f64>()?;
        Ok(TextPrediction {
            like_deep_seek: score >= self.threshold,
            score,
            threshold: self.threshold,
        })
    }
}
pub static DEFAULT: LazyLock<TextDetector> = LazyLock::new(|| {
    TextDetector::load(include_str!("../model/style.json")).expect("embedded text model")
});
