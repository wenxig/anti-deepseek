"""Export the scoring graph shared by all versions of style.json (onnx==1.17.0)."""
from pathlib import Path
from onnx import TensorProto as T, checker, helper as h, save

inputs = [h.make_tensor_value_info(name, T.DOUBLE, shape) for name, shape in (
    ("weight", ["n"]), ("value", ["n"]), ("scale", []), ("bias", []),
    ("embedding", []), ("length", []))]
nodes = [h.make_node(op, args, [out], **attrs) for op, args, out, attrs in (
    ("Mul", ["weight", "value"], "terms", {}),
    ("ReduceSum", ["terms"], "margin", {"keepdims": 0}),
    ("Mul", ["scale", "margin"], "scaled", {}),
    ("Add", ["bias", "scaled"], "linear", {}),
    ("Add", ["linear", "embedding"], "folded", {}),
    ("Add", ["folded", "length"], "score", {}))]
graph = h.make_graph(nodes, "style", inputs, [h.make_tensor_value_info("score", T.DOUBLE, [])])
model = h.make_model(graph, opset_imports=[h.make_opsetid("", 13)])
checker.check_model(model)
save(model, Path(__file__).resolve().parents[2] / "inference/text/score.onnx")
