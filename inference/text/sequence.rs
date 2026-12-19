use anyhow::{ensure, Context, Result};
use std::collections::HashMap;
use tract_onnx::prelude::*;

const LENGTH: usize = 128;
const HEAD: usize = 80;
const TAIL: usize = LENGTH - HEAD - 3;

pub(super) struct Sequence {
    vocab: HashMap<char, i64>,
    graph: TypedRunnableModel<TypedModel>,
}

impl Sequence {
    pub(super) fn load(mut bytes: &[u8], gate: Option<(f64, f64)>) -> Result<(Self, f64)> {
        let onnx = tract_onnx::onnx();
        let proto = onnx.proto_model_for_read(&mut bytes)?;
        let prop = |name: &str| {
            proto
                .metadata_props
                .iter()
                .find(|p| p.key == name)
                .map(|p| p.value.as_str())
                .with_context(|| format!("missing text model metadata {name}"))
        };
        ensure!(
            prop("format")? == "anti-deepseek-sequence-v3"
                && prop("length")?.parse::<usize>()? == LENGTH
                && prop("head")?.parse::<usize>()? == HEAD,
            "unsupported sequence model"
        );
        let threshold = if let Some((gate, short_gate)) = gate {
            let threshold = prop("reviewThreshold")?.parse::<f64>()?;
            ensure!(
                prop("baseThreshold")?.parse::<f64>()? == gate
                    && prop("baseShortThreshold")?.parse::<f64>()? == short_gate
                    && threshold >= gate.max(short_gate),
                "incompatible review calibration"
            );
            threshold
        } else {
            prop("threshold")?.parse::<f64>()?
        };
        ensure!(threshold.is_finite(), "invalid text threshold");
        let chars = prop("chars")?;
        let vocab: HashMap<_, _> = chars
            .chars()
            .enumerate()
            .map(|(i, c)| (c, i as i64 + 5))
            .collect();
        ensure!(
            !vocab.is_empty() && vocab.len() == chars.chars().count(),
            "invalid vocabulary"
        );
        let graph = onnx
            .model_for_proto_model(&proto)?
            .with_input_fact(0, i64::fact([1, LENGTH]).into())?
            .into_optimized()?
            .into_runnable()?;
        Ok((Self { vocab, graph }, threshold))
    }

    pub(super) fn score(&self, raw: &str) -> Result<f64> {
        let ids = encode(raw, &self.vocab);
        let input = Tensor::from_shape(&[1, LENGTH], &ids)?;
        let output = self.graph.run(tvec!(input.into()))?;
        ensure!(output.len() == 1, "expected one sequence output");
        let scores = output[0].as_slice::<f32>()?;
        ensure!(
            scores.len() == 1 && scores[0].is_finite(),
            "invalid sequence score"
        );
        Ok(f64::from(scores[0]))
    }
}

fn encode(text: &str, vocab: &HashMap<char, i64>) -> [i64; LENGTH] {
    let token = |c: char| vocab.get(&c).copied().unwrap_or(1);
    let mut ids = [0; LENGTH];
    ids[0] = 2;
    let mut iter = text.chars();
    for i in 1..LENGTH - 1 {
        let Some(c) = iter.next() else {
            ids[i] = 3;
            return ids;
        };
        ids[i] = token(c);
    }
    if iter.next().is_some() {
        ids[HEAD + 1] = 4;
        for (i, c) in text.chars().rev().take(TAIL).enumerate() {
            ids[LENGTH - 2 - i] = token(c);
        }
    }
    ids[LENGTH - 1] = 3;
    ids
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unicode_boundaries_and_gap() {
        let vocab = HashMap::from([('甲', 5), ('🐳', 6)]);
        assert_eq!(&encode("甲🐳?", &vocab)[..6], &[2, 5, 6, 1, 3, 0]);
        let exact = encode(&"甲".repeat(LENGTH - 2), &vocab);
        assert!(exact[1..LENGTH - 1].iter().all(|&id| id == 5));
        assert_eq!(exact[LENGTH - 1], 3);
        let long = encode(&("甲".repeat(82) + &"🐳".repeat(TAIL)), &vocab);
        assert_eq!(long[HEAD], 5);
        assert_eq!(long[HEAD + 1], 4);
        assert!(long[HEAD + 2..LENGTH - 1].iter().all(|&id| id == 6));
    }
}
