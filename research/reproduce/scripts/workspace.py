"""Prepare an isolated Avito research workspace, replay the frozen result or rerun stages."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
PAYLOAD = HERE / "payload"
STAGES = json.loads((HERE / "stages.json").read_text())
MARKER = ".avito-research-workspace"
INPUTS = (
    "train.parquet",
    "val.parquet",
    "test.parquet",
    "item_embeddings.parquet",
    "sample_submission.csv",
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def workspace(path):
    path = path.resolve()
    if not (path / MARKER).is_file():
        raise ValueError(f"{path}: first use prepare on a new directory")
    return path


def prepare(dest, raw):
    dest = dest.resolve()
    package = PROJECT / "research"
    if dest.exists() or dest.is_relative_to(package):
        raise ValueError(f"Choose a new directory outside {package}: {dest}")
    if not dest.parent.is_dir():
        raise ValueError(f"Create the parent directory first: {dest.parent}")
    raw = raw.resolve() if raw else PROJECT / "data"
    if not raw.is_dir():
        raise FileNotFoundError(f"Organizer inputs missing at {raw}; specify --data")
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "workspace"
        shutil.copytree(
            PAYLOAD, stage, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
        )
        # Published evidence and replay material are read separately from fresh training results.
        shutil.copytree(
            package,
            stage / "research",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        for name in ("eda", "eda_extra"):
            for suffix in (".ipynb", ".html"):
                snapshot = PROJECT / "analysis" / f"{name}{suffix}"
                # HTML is optional during regeneration of this package.
                if suffix == ".ipynb" or snapshot.is_file():
                    shutil.copy2(snapshot, stage / "analysis" / snapshot.name)
        (stage / "results/figures").mkdir(parents=True)
        (stage / "data/research_cache").mkdir()
        for name in INPUTS:
            if (raw / name).is_file():
                (stage / "data" / name).symlink_to((raw / name).resolve())
        evidence = stage / "research/evidence/catboost_67"
        shutil.copy2(evidence / "team_auc.csv", stage / "sources/team_auc.csv")
        (stage / MARKER).write_text("1\n")
        stage.rename(dest)
    print(
        f"Workspace: {dest}\nRaw files: {', '.join(n for n in INPUTS if (dest / 'data' / n).is_file())}"
    )


def require_inputs(root, names):
    missing = [n for n in names if not (root / "data" / n).is_file()]
    if missing:
        raise FileNotFoundError(f"{root / 'data'} needs: {', '.join(missing)}")


def smoke(root):
    import numpy as np
    import pandas as pd
    from sklearn.metrics import roc_auc_score

    root = workspace(root)
    require_inputs(root, INPUTS)
    files = read_json(root / "research/evidence/eda/input_checks.json")["inputs"]
    for name in INPUTS:
        if sha256(root / "data" / name) != files[name]["sha256"]:
            raise ValueError(f"Input checksum mismatch: {name}")
    history = pd.read_csv(root / "research/evidence/catboost_67/catboost_research.csv")
    if history.duplicated(["fold", "seed", "model", "reference"]).any():
        raise ValueError("Duplicated historical comparisons")
    np.testing.assert_allclose(history.auc - history.ref_auc, history.delta, atol=1e-12)
    if not (
        (history.ci_low <= history.delta + 1e-12)
        & (history.delta <= history.ci_high + 1e-12)
    ).all():
        raise ValueError("Invalid historical intervals")
    leader = pd.read_csv(
        root / "research/evidence/expanded_models/open_leaderboard.csv"
    )
    published = leader[leader.submission].set_index("model", verify_integrity=True)
    reference = read_json(root / "research/final/verification.json")
    if list(published.index) != [reference["model"]]:
        raise ValueError("Inconsistent selected model")
    scores = pd.read_parquet(root / "research/final/validation_predictions.parquet")
    if scores.row_id.duplicated().any() or set(scores.fold) != {"T3", "V"}:
        raise ValueError("Invalid fold or row_id in validation predictions")
    auc = {}
    for fold, filename in [("T3", "train.parquet"), ("V", "val.parquet")]:
        raw = pd.read_parquet(
            root / "data" / filename, columns=["row_id", "clicked", "day_index", "hour"]
        )
        if fold == "T3":
            raw = raw.loc[raw.day_index.eq(1) & raw.hour.ge(16)]
        pred = scores.loc[scores.fold.eq(fold)].set_index(
            "row_id", verify_integrity=True
        )
        if not raw.row_id.is_unique or len(raw) != len(pred):
            raise ValueError(f"{fold}: mismatched prediction and target rows")
        aligned = pred.loc[raw.row_id]
        final_auc = roc_auc_score(raw.clicked, aligned.final_ensemble)
        early_auc = roc_auc_score(raw.clicked, aligned.early_ensemble)
        row = published.iloc[0]
        np.testing.assert_allclose(final_auc, row[f"auc_{fold}"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            final_auc - early_auc, row[f"delta_{fold}"], atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(
            final_auc, reference["folds"][fold]["auc"], atol=1e-12, rtol=0
        )
        auc[fold] = {"rows": len(raw), "early": early_auc, "final": final_auc}
    print(
        json.dumps(
            {
                "input_checksums": len(INPUTS),
                "historical_comparisons": len(history),
                "out_of_time_auc": auc,
            },
            indent=2,
        )
    )


def replay(root, cache=None):
    import numpy as np
    import pandas as pd

    root = workspace(root)
    require_inputs(root, ["test.parquet", "sample_submission.csv"])
    final = root / "research/final"
    recipe = read_json(final / "recipe.json")
    weights = np.array(list(recipe["weights"][recipe["selected"]].values()))
    active = [
        item
        for item, used in zip(
            recipe["chosen"], (weights > 1e-12).any(axis=0), strict=True
        )
        if used
    ]
    # The original program writes beneath its own project root. Supply just the frozen inputs
    # inside a disposable workspace, never writing into an external training cache.
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        private = Path(tmp)
        for directory in ("analysis", "sources"):
            shutil.copytree(PAYLOAD / directory, private / directory)
        (private / "results").mkdir()
        local_cache = private / "data/research_cache"
        local_cache.mkdir(parents=True)
        for name in ("test.parquet", "sample_submission.csv"):
            (private / "data" / name).symlink_to((root / "data" / name).resolve())
        targets = [
            Path(item["TEST"]).relative_to("data/research_cache") for item in active
        ]
        static = [
            Path("open_projection/TEST.parquet"),
            Path("open_history/graph_propagation.parquet"),
        ]
        if any(".." in rel.parts for rel in targets):
            raise ValueError("Invalid relative path in recipe")
        if cache:
            cache = cache.resolve()
            for rel in [*targets, *static]:
                origin = cache / rel
                if not origin.is_file():
                    raise FileNotFoundError(origin)
                (local_cache / rel).parent.mkdir(parents=True, exist_ok=True)
                (local_cache / rel).symlink_to(origin)
        else:
            packed = pd.read_parquet(final / "replay_inputs.parquet")
            if not packed.row_id.is_unique:
                raise ValueError("TEST replay inputs must have unique row IDs")

            def write(rel, frame):
                path = local_cache / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                frame.to_parquet(path, index=False)

            write(
                static[0],
                packed[
                    [
                        "row_id",
                        "time_minute",
                        "user_code",
                        "request_show_count",
                        "history_count",
                        "clicked",
                    ]
                ],
            )
            write(static[1], packed[["row_id", "hist_vs_subcat_share"]])
            for item, rel in zip(active, targets, strict=True):
                write(
                    rel,
                    packed[["row_id", item["name"]]].rename(
                        columns={item["name"]: "probability"}
                    ),
                )
        checks = {}
        for name, options in [
            ("submission", []),
            ("submission_v_leader", ["--postprocess-override", "history"]),
        ]:
            answer = private / "results" / f"{name}.csv"
            subprocess.run(
                [
                    sys.executable,
                    str(private / "analysis/open_ensemble.py"),
                    "--apply-recipe",
                    str(final / "recipe.json"),
                    *options,
                    "--output",
                    str(answer),
                ],
                cwd=private,
                check=True,
            )
            generated = pd.read_csv(answer, dtype={"row_id": "string"})
            expected = pd.read_csv(final / f"{name}.csv", dtype={"row_id": "string"})
            if (
                not generated.row_id.equals(expected.row_id)
                or not generated.row_id.is_unique
            ):
                raise ValueError("Submission key mismatch")
            np.testing.assert_allclose(
                generated.click_probability,
                expected.click_probability,
                atol=1e-12,
                rtol=0,
            )
            checks[name] = {
                "rows": len(generated),
                "max_probability_error": float(
                    np.abs(
                        generated.click_probability - expected.click_probability
                    ).max()
                ),
                "same_bytes": sha256(answer) == sha256(final / f"{name}.csv"),
                "sha256": sha256(answer),
            }
            if (
                name == "submission"
                and sha256(final / f"{name}.csv")
                != read_json(final / "verification.json")["sha256"]
            ):
                raise ValueError(
                    "Published submission checksum differs from verification.json"
                )
            answer.replace(root / f"replayed_{name}.csv")
    print(json.dumps(checks, indent=2))


def check_core(root):
    import pandas as pd

    for name in (
        "inventory",
        "categories",
        "label_coverage",
        "raw_profile_time",
        "raw_profile_history_match",
        "pair_roles",
        "request_standardized",
        "idea_coverage",
    ):
        recorded = pd.read_csv(root / "research/evidence/eda" / f"{name}.csv")
        fresh = pd.read_csv(root / "results" / f"{name}.csv")
        pd.testing.assert_frame_equal(
            fresh, recorded, check_dtype=False, rtol=1e-10, atol=1e-12
        )
    print("Eight rebuilt EDA tables match the published evidence.", flush=True)


@contextmanager
def rebuilt_evidence(root):
    # Keep the project's evidence snapshots immutable. The sheets below belong to the private workspace.
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        backups = []
        try:
            for group in ["eda", "catboost_67"]:
                for dest in (root / "research/evidence" / group).glob("*.csv"):
                    fresh = root / "results" / dest.name
                    if not fresh.is_file():
                        continue
                    saved = Path(tmp) / group / dest.name
                    saved.parent.mkdir(exist_ok=True)
                    shutil.copy2(dest, saved)
                    backups.append((saved, dest))
                    shutil.copy2(fresh, dest)
            if not backups:
                raise ValueError(
                    "No matching recalculated tables in results/. Run eda-core or eda first."
                )
            print(
                f"Notebook inputs: {len(backups)} rebuilt tables, published evidence for the rest.",
                flush=True,
            )
            yield
        finally:
            for saved, dest in backups:
                saved.replace(dest)


def execute(root, phase, torch_python, plan, fresh):
    root = workspace(root)
    steps = (
        STAGES[phase]
        if phase != "all"
        else [s for group in STAGES.values() for s in group]
    )
    if phase == "all":
        steps = [list(s) for s in dict.fromkeys(tuple(s) for s in steps)]
    for runtime, script, *args in steps:
        path = root / script
        if not path.is_file():
            raise FileNotFoundError(path)
        print(shlex.join([runtime, script, *args]), flush=True)
    if plan:
        return
    require_inputs(root, INPUTS)
    if any(s[0] == "torch" for s in steps) and not torch_python:
        raise ValueError(
            "Supply the Python executable from requirements/torch.txt using --torch-python"
        )
    env = os.environ.copy()
    for setting in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        env[setting] = "2"
    for runtime, script, *args in steps:
        python = str(torch_python.resolve()) if runtime == "torch" else sys.executable
        overlay = (
            (fresh or phase == "all") and script == "run.py" and args == ["notebooks"]
        )
        with rebuilt_evidence(root) if overlay else nullcontext():
            subprocess.run(
                [python, str(root / script), *args], cwd=root, env=env, check=True
            )
    if phase in ("eda-core", "eda", "all"):
        check_core(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    init = sub.add_parser("prepare")
    init.add_argument("--dest", type=Path, required=True)
    init.add_argument("--data", type=Path)
    for act in ["smoke", "replay", "execute"]:
        cli = sub.add_parser(act)
        cli.add_argument("--workspace", type=Path, required=True)
        if act == "replay":
            cli.add_argument(
                "--cache",
                type=Path,
                help="Existing research_cache instead of the packaged TEST inputs",
            )
        if act == "execute":
            cli.add_argument("--phase", choices=[*STAGES, "all"], required=True)
            cli.add_argument("--torch-python", type=Path)
            cli.add_argument("--plan", action="store_true")
            cli.add_argument(
                "--use-rebuilt-evidence",
                action="store_true",
                help="For the notebook step, use locally recalculated evidence where present.",
            )
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.dest, args.data)
    elif args.action == "smoke":
        smoke(args.workspace)
    elif args.action == "replay":
        replay(args.workspace, args.cache)
    else:
        execute(
            args.workspace,
            args.phase,
            args.torch_python,
            args.plan,
            args.use_rebuilt_evidence,
        )


if __name__ == "__main__":
    main()
