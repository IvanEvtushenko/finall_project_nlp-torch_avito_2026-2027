"""Prespecified two-stage T3 screen, V verification, and test refit for context ideas."""

import pandas as pd
from threadpoolctl import threadpool_limits

from open_context import OUT, fit
from open_context_nominees import finalize
from open_context_peer_adjust import run as tune_peer_adjustment
from open_context_lift import run as tune_echo_lift

COARSE = ["transition", "echo", "rates", "request", "transition+echo+rates+request"]
NEXT = ["echo+facet", "echo+peerrank", "transition+echo+rates+request+facet+peerrank"]
PARAMS = [(9, 157), (7, 230), (8, 220)]


def main():
    with threadpool_limits(limits=2):
        fit("T3", [f"{family}:9:157:42" for family in COARSE + NEXT])
        coarse = pd.read_csv(OUT / "open_context_metrics.csv")
        eligible = {f"{name}_d9_t157_s42" for name in COARSE + NEXT}
        top = (
            coarse.loc[(coarse.fold == "T3") & coarse.case.isin(eligible)]
            .nlargest(1, "auc")
            .case.iloc[0]
        )
        family = top.split("_d")[0]
        fit("T3", [f"{family}:{depth}:{trees}:42" for depth, trees in PARAMS[1:]])
        table = pd.read_csv(OUT / "open_context_metrics.csv")
        rows = table.loc[
            table.case.isin([f"{family}_d{d}_t{t}_s42" for d, t in PARAMS])
            & table.fold.eq("T3")
        ]
        champion = rows.nlargest(1, "auc").iloc[0]
        spec = f"{family}:{int(champion.depth)}:{int(champion.trees)}:42"
        choice = {
            "selection": "best of eight feature combinations, then three parameter settings; T3 only",
            "family": family,
            "depth": int(champion.depth),
            "trees": int(champion.trees),
            "seed": 42,
        }
        pd.Series(choice).to_json(
            OUT / "open_context_selection.json", force_ascii=False, indent=2
        )
        print("Selected based on T3", choice, flush=True)
        reference = spec.replace(":42", ":91")
        fit("T3", [reference, "base:9:157:42"])
        fit("V", [spec, reference, "echo:9:157:42", "transition:9:157:42"])
        fit("TEST", [spec, reference])
        finalize()
        tune_peer_adjustment(legacy=False)
        tune_echo_lift()


if __name__ == "__main__":
    main()
