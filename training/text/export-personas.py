"""Export the trained text weights as a feature-to-prediction ONNX model."""
import argparse
from base64 import b64decode
import json
from pathlib import Path

import numpy as np
from onnx import TensorProto as T, checker, helper as h, numpy_helper, save


def export(source, output):
    trained = json.loads(source.read_text())
    weights = np.frombuffer(b64decode(trained["weights"], validate=True), dtype=np.int8)
    bins = trained.get("bins", 8192)
    if trained["version"] not in (1, 2, 3) or bins < 1 or bins & (bins - 1) or weights.size != bins + 24:
        raise ValueError("Invalid text model version or feature count")

    folded = trained.get("folded") or {"chars": "", "scores": ""}
    codepoints = [ord(char) for char in folded["chars"]]
    scores = np.frombuffer(b64decode(folded["scores"], validate=True), dtype="<f4")
    if len(codepoints) != scores.size or not np.isfinite(scores).all():
        raise ValueError("Invalid folded character scores")
    # Reserve the last slot for code points above the largest trained character.
    missing = max(codepoints, default=-1) + 1
    lookup = np.full(missing + 1, np.nan, dtype=np.float32)
    lookup[codepoints] = scores

    constants = [
        numpy_helper.from_array(weights, "weights"),
        numpy_helper.from_array(lookup, "char_scores"),
        h.make_tensor("missing_char", T.INT64, [], [missing]),
        h.make_tensor("zero", T.DOUBLE, [], [0.0]),
        h.make_tensor("one", T.DOUBLE, [], [1.0]),
        h.make_tensor("scale", T.DOUBLE, [], [trained["scale"]]),
        h.make_tensor("bias", T.DOUBLE, [], [trained["bias"]]),
        h.make_tensor("threshold_value", T.DOUBLE, [], [trained["threshold"]]),
        h.make_tensor("length_prior", T.DOUBLE, [], [trained.get("lengthPrior", 0.0)]),
    ]
    inputs = [
        h.make_tensor_value_info("feature_ids", T.INT64, ["n"]),
        h.make_tensor_value_info("feature_values", T.DOUBLE, ["n"]),
        h.make_tensor_value_info("codepoints", T.INT64, ["chars"]),
        h.make_tensor_value_info("length_direction", T.DOUBLE, []),
    ]
    outputs = [
        h.make_tensor_value_info("score", T.DOUBLE, []),
        h.make_tensor_value_info("threshold", T.DOUBLE, []),
        h.make_tensor_value_info("like_deep_seek", T.BOOL, []),
    ]
    threshold_nodes = [h.make_node("Identity", ["threshold_value"], ["threshold"])]
    if trained["version"] == 3:
        short = trained["shortThreshold"]
        if not np.isfinite(short) or short < trained["threshold"]:
            raise ValueError("Invalid short threshold")
        # Normalization can expand one character into several embedding codepoints.
        inputs.append(h.make_tensor_value_info("raw_length", T.INT64, []))
        constants.extend([
            h.make_tensor("short_limit", T.INT64, [], [24]),
            h.make_tensor("short_threshold", T.DOUBLE, [], [short]),
        ])
        threshold_nodes = [
            h.make_node("LessOrEqual", ["raw_length", "short_limit"], ["is_short"]),
            h.make_node("Where", ["is_short", "short_threshold", "threshold_value"], ["threshold"]),
        ]
    nodes = [
        h.make_node("Gather", ["weights", "feature_ids"], ["selected_weights"]),
        h.make_node("Cast", ["selected_weights"], ["double_weights"], to=T.DOUBLE),
        h.make_node("Mul", ["double_weights", "feature_values"], ["terms"]),
        h.make_node("ReduceSum", ["terms"], ["margin"], keepdims=0),
        h.make_node("Mul", ["margin", "scale"], ["scaled"]),
        h.make_node("Add", ["bias", "scaled"], ["linear"]),
        h.make_node("Min", ["codepoints", "missing_char"], ["char_ids"]),
        h.make_node("Gather", ["char_scores", "char_ids"], ["selected_chars"]),
        h.make_node("IsNaN", ["selected_chars"], ["unknown"]),
        h.make_node("Not", ["unknown"], ["known"]),
        h.make_node("Cast", ["known"], ["hits"], to=T.DOUBLE),
        h.make_node("ReduceSum", ["hits"], ["count"], keepdims=0),
        h.make_node("Max", ["count", "one"], ["denominator"]),
        h.make_node("Cast", ["selected_chars"], ["double_chars"], to=T.DOUBLE),
        h.make_node("Where", ["unknown", "zero", "double_chars"], ["matched_chars"]),
        h.make_node("ReduceSum", ["matched_chars"], ["char_total"], keepdims=0),
        h.make_node("Div", ["char_total", "denominator"], ["embedding"]),
        h.make_node("Add", ["linear", "embedding"], ["folded"]),
        h.make_node("Mul", ["length_prior", "length_direction"], ["length"]),
        h.make_node("Add", ["folded", "length"], ["score"]),
        *threshold_nodes,
        h.make_node("GreaterOrEqual", ["score", "threshold"], ["like_deep_seek"]),
    ]
    graph = h.make_graph(nodes, "text-personas", inputs, outputs, initializer=constants)
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 13)], producer_name="anti-deepseek")
    h.set_model_props(model, {"bins": str(bins)})
    checker.check_model(model, full_check=True)
    save(model, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Trained style.json")
    parser.add_argument("output", type=Path, help="Output ONNX file")
    args = parser.parse_args()
    export(args.source, args.output)
