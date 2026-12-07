"""Export sklearn's binary CART as ONNX Gather/Where nodes."""
import json
from pathlib import Path

import joblib
from onnx import TensorProto as T, checker, helper as h, save


def export_tree(pipeline, directory):
    names = pipeline.named_steps["grams"].get_feature_names_out()
    estimator = pipeline.named_steps["tree"]
    tree = estimator.tree_
    grams = sorted({names[i] for i in tree.feature if i >= 0})
    constants = []
    nodes = []
    for i in reversed(range(tree.node_count)):
        out = f"node{i}"
        if tree.children_left[i] == -1:
            label = int(tree.value[i, 0].argmax())
            constants.append(h.make_tensor(out, T.INT64, [], [label]))
        else:
            assert tree.threshold[i] == 0.5, "expected a binary feature"
            index = f"index{i}"
            constants.append(h.make_tensor(index, T.INT64, [], [grams.index(names[tree.feature[i]])]))
            nodes.append(h.make_node("Gather", ["features", index], [f"test{i}"]))
            nodes.append(h.make_node("Where", [f"test{i}", f"node{tree.children_right[i]}",
                                               f"node{tree.children_left[i]}"], [out]))
    graph = h.make_graph(nodes, "username", [h.make_tensor_value_info("features", T.BOOL, [len(grams)])],
                         [h.make_tensor_value_info("node0", T.INT64, [])], constants)
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 13)])
    checker.check_model(model)
    save(model, directory / "tree.onnx")
    (directory / "features.json").write_text(json.dumps({"grams": grams, "labels": estimator.classes_.tolist()},
                                               ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    model = Path(__file__).resolve().parents[2] / "inference/username"
    export_tree(joblib.load(Path(__file__).resolve().with_name("classifier.joblib")), model)
