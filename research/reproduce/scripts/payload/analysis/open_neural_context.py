"""Align the other open-search branches' engineered features to the neural input arrays."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/research_cache"
FEATURES = {
    "open_context/features": ["pair_last_min_rows","pair_last_min_requests","pair_last_min_smallest",
        "session_last_min_smallest","pair_last_size_difference","session_last_size_difference",
        "item_past_share_quick","item_past_share_same_min_pair","item_past_share_single",
        "device_past_share_quick","device_past_share_same_min_pair","device_past_share_single",
        "request_single_share_contrast","context_ctr_place","context_ctr_item_shape",
        "context_ctr_item_state","context_ctr_user_shape","context_ctr_intent","context_ctr_newness"],
    "open_context/extra": ["profile_subcategory_prior_gap","profile_subcategory_prior_share",
        "profile_brand_prior_gap","profile_brand_prior_share","peer_item_prior_ctr_gap",
        "peer_item_prior_show_count_gap"],
    "open_history/features": ["hc_unique","hc_days","hc_last5","hs_last5","hs_share","hi_best_rank",
        "graph_item_users","graph_co_sum","graph_cos_max","graph_pop_vs_recent"],
    "open_history/graph_propagation": ["nbr_ctr","nbr_ctr_excess","hist_pop_per_exposure",
        "hist_item_log_users","past_item_log_shows","hist_vs_subcat_share"],
    # Do not import teacher_only, which is an experimental training target using the future.
    "open_feedback/features": ["item_credit_0","item_return_0","item_simultaneous_0",
        "item_credit_180","user_credit_0","user_return_0","session_credit_0","usercat_credit_0",
        "pair_credit_0","item_slate_credit_0","subcat_slate_credit_180","subcat_slate_credit_720"],
}


def main(warm=False):
    rows = pd.read_parquet(CACHE/"full67.parquet", columns=["row_id"], dtype_backend="pyarrow").row_id
    test = pd.read_parquet(CACHE/"open_projection/TEST.parquet", columns=["row_id"],
                           dtype_backend="pyarrow").row_id
    all_rows = [rows, test]
    if warm:
        first = pd.read_parquet(CACHE/"open_projection/T0.parquet", columns=["row_id"],
                                dtype_backend="pyarrow").row_id
        all_rows.append(first)
    keys = pd.Index(pd.concat(all_rows))
    assert keys.is_unique
    all_cols = [f for group in FEATURES.values() for f in group]
    values = np.empty((len(keys), len(all_cols)), np.float32)
    pos = 0
    for part, cols in FEATURES.items():
        src = pd.read_parquet(CACHE / f"{part}.parquet", columns=["row_id", *cols],
                              dtype_backend="pyarrow").set_index("row_id")
        assert src.index.is_unique
        src = src.loc[keys]
        assert src.index.equals(keys)
        values[:,pos:pos+len(cols)] = src.to_numpy(dtype=np.float32, na_value=np.nan)
        pos += len(cols)
    if warm:
        destinations = [(CACHE/"open_neural/warm", len(keys))]
        current = destinations[0][0]
        sem = pd.read_parquet(CACHE/"open_semantic/features.parquet", dtype_backend="pyarrow").set_index("row_id").loc[keys]
        np.save(current/"semantic.npy", sem.to_numpy(dtype=np.float32, na_value=np.nan))
        (current/"semantic.json").write_text(json.dumps(list(sem.columns)))
        # Retrospective auxiliary labels live in their own array. Only targets
        # on training rows >=4 minutes before the holdout may enter a loss.
        privileged = pd.read_parquet(CACHE/"open_feedback/teacher_only.parquet",
                                     dtype_backend="pyarrow").set_index("row_id").loc[keys]
        np.save(current/"aux_targets.npy", privileged[["proxy", "following", "sim"]].to_numpy(dtype=np.float32))
        minute=[]
        for f in ["full67.parquet","open_projection/TEST.parquet","open_projection/T0.parquet"]:
            minute.append(pd.read_parquet(CACHE/f,columns=["time_minute"]).time_minute.to_numpy())
        np.save(current/"time_minute.npy",np.concatenate(minute))
    else:
        destinations=[(CACHE/"open_neural",len(rows)),(CACHE/"open_neural/refit",len(keys))]
    for directory, length in destinations:
        np.save(directory/"novel.npy", values[:length])
        (directory/"novel.json").write_text(json.dumps(all_cols))
    print("prepared",len(all_cols),"cross-branch input columns", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warm", action="store_true")
    main(parser.parse_args().warm)
