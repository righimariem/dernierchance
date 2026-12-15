"""Optional helper — export a classifier artifact for the API.

This script is NOT part of the training pipeline and is never invoked by the
backend. The backend only *loads* an existing artifact from BANK_MODEL_PATH.

Use it only when you need a saved classifier to demo the API and the tuned
artifact is not ready yet. It reuses the exact preprocessing pipeline and the
already-processed train/test matrices, with the same initial (untuned)
configurations as compare_models.py (see modeling/models.py, EXPORT_BUILDERS).

    python modeling/export_model.py --model logistic_regression
    python modeling/export_model.py --model svm --with-probability

The output defaults to ../models/best_model.joblib and is never overwritten
unless --force is passed.
"""

import argparse
import json
from pathlib import Path

import joblib
from scipy import sparse
from sklearn.utils.class_weight import compute_sample_weight

from common import (
    MODELS_DIR,
    classification_metrics,
    load_processed,
    refuse_existing,
    rounded,
    timestamp,
    version_stamp,
    write_json,
)
from models import EXPORT_BUILDERS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(EXPORT_BUILDERS), default="svm")
    parser.add_argument(
        "--output",
        type=Path,
        default=MODELS_DIR / "best_model.joblib",
        help="Where to save the classifier (joblib).",
    )
    parser.add_argument(
        "--with-probability",
        action="store_true",
        help="Only for SVM: enable Platt scaling (probability=True). Slower to fit.",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite the output file.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output = args.output.resolve()
    if not args.force and refuse_existing(output):
        return 1

    x_train, y_train, x_test, y_test = load_processed()

    name, build = EXPORT_BUILDERS[args.model]
    if args.model == "svm":
        model = build(args.with_probability)
    else:
        model = build()

    fit_kwargs = {}
    if args.model == "gradient_boosting":
        if sparse.issparse(x_train):
            x_train = x_train.toarray()
            x_test = x_test.toarray()
        fit_kwargs["sample_weight"] = compute_sample_weight("balanced", y=y_train)

    print(f"Fitting {name} on {x_train.shape[0]:,} rows ...")
    model.fit(x_train, y_train, **fit_kwargs)

    predictions = model.predict(x_test)
    metrics = classification_metrics(y_test, predictions)
    matrix = {key: metrics[key] for key in ("tn", "fp", "fn", "tp")}
    print("Test metrics:", json.dumps({k: round(v, 4) for k, v in rounded(metrics).items()}))
    print("Confusion matrix [[tn, fp], [fn, tp]]:", [[matrix["tn"], matrix["fp"]], [matrix["fn"], matrix["tp"]]])

    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output)
    metadata = {
        "name": name,
        "version": version_stamp(),
        "trained_at": timestamp(),
        "configuration": args.model,
        "probability": bool(getattr(model, "probability", False)) or args.model != "svm",
        "metrics": rounded(metrics),
        "confusion_matrix": matrix,
        "note": "Initial (untuned) configuration — for local demo purposes.",
    }
    metadata_path = output.with_name(f"{output.stem}_metadata.json")
    write_json(metadata_path, metadata)

    print(f"Saved model     -> {output}")
    print(f"Saved metadata  -> {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
