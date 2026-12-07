"""Train and evaluate a character n-gram CART classifier on Bilibili usernames."""
import json
import unicodedata
from collections import Counter
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import classification_report
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from export import export_tree

MODEL = Path(__file__).resolve().parents[2] / "inference/username"
RESULTS = Path(__file__).resolve().parent


def normalize(name):
    name = unicodedata.normalize("NFKC", name).strip().casefold()
    if not name:
        raise ValueError("用户名不能为空")
    return name


DATA = Path(__file__).resolve().parents[2] / "datasets/username"
FILES = {
    "avatar_match": "bilibili-avatar-matches.json",
    "comment_control": "bilibili-3546863961639203-comment-usernames.json",
    "fish_control": "bilibili-fish-usernames.json",
}
SEED = 4207


def partition():
    groups = {source: {normalize(name) for name in json.loads((DATA / filename).read_text())}
              for source, filename in FILES.items()}
    conflicts = groups["avatar_match"] & (groups["comment_control"] | groups["fish_control"])
    # Count shared control names in the fish cohort only.
    groups["comment_control"] -= groups["fish_control"]
    rows = [(name, source) for source, names in groups.items() for name in sorted(names - conflicts)]
    train, test = train_test_split(rows, test_size=0.2, random_state=SEED,
                                   stratify=[source for _, source in rows])
    return train, test, sorted(conflicts)


def label(source):
    return "avatar_match" if source == "avatar_match" else "control"


def main():
    train, test, conflicts = partition()
    pipeline = Pipeline([
        ("grams", CountVectorizer(analyzer="char", ngram_range=(1, 3), binary=True,
                                  lowercase=False, min_df=2)),
        ("tree", DecisionTreeClassifier(random_state=SEED)),
    ])
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    names, sources = zip(*train)
    search = GridSearchCV(pipeline, {"tree__max_depth": [4, 8, 12, 16],
                                     "tree__min_samples_leaf": [2, 4, 8]},
                          cv=folds.split(names, sources), scoring="f1_macro", error_score="raise")
    search.fit(names, [label(source) for source in sources])
    best = search.best_estimator_
    predictions = best.predict([name for name, _ in test])
    expected = [label(source) for _, source in test]
    train_counts = Counter(sources)
    results = {source: {"train": train_counts[source], "test": 0, "errors": 0}
               for source in FILES}
    errors = []
    for (name, source), result in zip(test, predictions):
        cohort = results[source]
        cohort["test"] += 1
        if result != label(source):
            cohort["errors"] += 1
            errors.append({"username": name, "source": source, "predicted": result})
    tree = best.named_steps["tree"]
    report = {"seed": SEED, "excludedConflicts": conflicts, "sources": results,
              "parameters": search.best_params_, "cvMacroF1": search.best_score_,
              "depth": int(tree.get_depth()), "leaves": int(tree.get_n_leaves()),
              "holdout": classification_report(expected, predictions, output_dict=True),
              "errors": errors}
    MODEL.mkdir(parents=True, exist_ok=True)
    export_tree(best, MODEL)
    joblib.dump(best, RESULTS / "classifier.joblib", compress=3)
    (RESULTS / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
