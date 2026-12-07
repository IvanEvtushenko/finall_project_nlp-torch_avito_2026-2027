"""Segment-level checks of the neural branches against the previous six-model ensemble."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from discovery import compare

ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/"data/research_cache"
NEURAL=CACHE/"open_neural"
report=[]
contrasts=[]
for fold in ["T3","V"]:
    d=pd.read_parquet(CACHE/f"held_{fold}.parquet")
    for base, new, hypothesis in [
        ("mlp_extra","cross","two low-rank cross layers"),
        ("din_cross","din_no_id","remove direct item ID"),
        ("joint_control","joint_attention","add 53 context, graph and mature feedback inputs"),
        ("joint_attention","semantic","add six past-label content inputs"),
        ("semantic","semantic_warm","include labeled T0"),
        ("semantic_warm","semantic_aux","auxiliary loss for 4-minute return, co-display and fractional credit"),
    ]:
        old_path=NEURAL/f"{fold}_{base}_42.npz"
        new_path=NEURAL/f"{fold}_{new}_42.npz"
        if not (old_path.exists() and new_path.exists()):
            continue
        old=np.load(old_path)["prediction"]
        pred=np.load(new_path)["prediction"]
        y=d.clicked.to_numpy()
        delta, low, high=compare(y, old, pred, d.user_code.to_numpy())
        contrasts.append(dict(fold=fold, base=base, new=new, hypothesis=hypothesis,
                              base_auc=roc_auc_score(y,old), new_auc=roc_auc_score(y,pred),
                              delta=delta, ci_low=low, ci_high=high))
    reference=np.mean([np.load(CACHE/f"pred_{fold}_{s}_{group}.npz")["prediction"]
                       for group in ["full67", "mean_views", "prev"] for s in [42,91]],axis=0)
    for model in ["mlp","cross","din_cross","din_no_id","joint_no_id","joint_attention",
                  "joint_shifts","joint_control","semantic","semantic_warm","semantic_aux"]:
        for seed in [42,91]:
            file=NEURAL/f"{fold}_{model}_{seed}.npz"
            if not file.exists():
                continue
            pred=np.load(file)["prediction"]
            for segment, mask in {
                "all":np.ones(len(d),dtype=bool),
                "history_empty":d.history_count.eq(0),
                "has_history":d.history_count.gt(0),
                "one_in_request":d.request_show_count.eq(1),
                "multirow_request":d.request_show_count.gt(1),
            }.items():
                y=d.clicked[mask]
                old=roc_auc_score(y,reference[mask])
                raw=roc_auc_score(y,pred[mask])
                combined=roc_auc_score(y,(pred[mask]+reference[mask])*.5)
                report.append(dict(fold=fold, model=model, seed=seed, segment=segment, rows=len(y),
                                   event_count=int(y.sum()),auc=raw, old_six=old,
                                   equal_mix=combined,delta_mix=combined-old))
pd.DataFrame(report).to_csv(ROOT/"results/open_neural_segments.csv",index=False)
pd.DataFrame(contrasts).to_csv(ROOT/"results/open_neural_contrasts.csv",index=False)
