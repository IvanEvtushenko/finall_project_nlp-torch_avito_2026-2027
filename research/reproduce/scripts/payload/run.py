"""Rebuild aggregates, rerun paired experiments and execute the two EDA notebooks."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "avito_click_mpl")
)
os.environ.setdefault(
    "IPYTHONDIR", str(Path(tempfile.gettempdir()) / "avito_click_ipy")
)
sys.path.insert(0, str(ROOT / "analysis"))


def stage_events():
    from events import load_events, add_behavior, initial_tables, DATA
    from audit import run as audit
    from matched_pairs import run as matched
    from label_coverage import run as coverage
    from raw_profile import run as raw_profile
    from repeat_cutoff import run as repeat_cutoff

    raw_profile()
    events = add_behavior(load_events())
    initial_tables(events)
    audit(events)
    matched(events)
    repeat_cutoff(events)
    coverage(events[["t", "split", "session_id", "user_id", "clicked"]])
    events.to_parquet(DATA / "derived_events.parquet", index=False)


def notebooks(names=("eda", "eda_extra")):
    from bs4 import BeautifulSoup
    import nbformat
    from nbclient import NotebookClient
    from nbconvert import HTMLExporter

    with tempfile.TemporaryDirectory() as tmp:
        spec = Path(tmp) / "kernels" / "avito-local"
        spec.mkdir(parents=True)
        kernel = {
            "argv": [
                sys.executable,
                "-m",
                "ipykernel_launcher",
                "-f",
                "{connection_file}",
            ],
            "display_name": "Avito local",
            "language": "python",
        }
        (spec / "kernel.json").write_text(json.dumps(kernel))
        original = os.environ.get("JUPYTER_PATH")
        # A venv may inherit nbconvert from its base Python installation.
        base_data = Path(sys.base_prefix) / "share" / "jupyter"
        roots = [tmp] + ([original] if original else [])
        if base_data.is_dir():
            roots.append(str(base_data))
        os.environ["JUPYTER_PATH"] = os.pathsep.join(roots)
        try:
            for name in names:
                path = ROOT / "analysis" / (name + ".ipynb")
                doc = nbformat.read(path, as_version=4)
                client = NotebookClient(
                    doc,
                    timeout=600,
                    kernel_name="avito-local",
                    resources={"metadata": {"path": str(path.parent)}},
                )
                client.execute()
                nbformat.validate(doc)
                nbformat.write(doc, path)
                exporter = HTMLExporter()
                exporter.exclude_input = False
                html, _ = exporter.from_notebook_node(doc)
                for other in ("eda", "eda_extra"):
                    html = html.replace(f'href="{other}.ipynb"', f'href="{other}.html"')
                page = BeautifulSoup(html, "html.parser")
                for wrapper in page.select(".jp-CodeCell .jp-Cell-inputWrapper"):
                    details = page.new_tag("details")
                    summary = page.new_tag("summary")
                    summary.string = "Показать код"
                    wrapper.wrap(details)
                    details.insert(0, summary)
                path.with_suffix(".html").write_text(str(page), encoding="utf-8")
        finally:
            if original is None:
                os.environ.pop("JUPYTER_PATH", None)
            else:
                os.environ["JUPYTER_PATH"] = original


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=[
            "all",
            "events",
            "profiles",
            "models",
            "coverage",
            "als-comparison",
            "first-notebook",
            "research-notebook",
            "research-features",
            "research-models",
            "notebooks",
        ],
        nargs="?",
        default="all",
    )
    stage = parser.parse_args().stage
    if stage in ("all", "events"):
        stage_events()
    for tag, script in [
        ("profiles", "personalization.py"),
        ("profiles", "brand.py"),
        ("models", "discovery.py"),
        ("als-comparison", "catboost_als_comparison.py"),
        ("coverage", "idea_coverage.py"),
        ("research-features", "research_features.py"),
        ("research-features", "research_profiles.py"),
        ("research-features", "research_stand.py"),
    ]:
        if stage in ("all", tag):
            subprocess.run(
                [sys.executable, str(ROOT / "analysis" / script)], check=True
            )
    if stage in ("all", "notebooks"):
        notebooks()
    elif stage == "first-notebook":
        notebooks(("eda",))
    elif stage == "research-notebook":
        notebooks(("eda_extra",))
    elif stage == "research-models":
        for script, flags in (
            ("catboost_research.py", []),
            ("catboost_research.py", ["--tree-curves"]),
            ("catboost_research.py", ["--joint"]),
            ("catboost_depth.py", []),
            ("catboost_stand_bridge.py", []),
            ("catboost_brand_swap.py", []),
            ("research_blends.py", []),
            ("catboost_seed_control.py", []),
        ):
            subprocess.run(
                [sys.executable, str(ROOT / "analysis" / script), *flags], check=True
            )
