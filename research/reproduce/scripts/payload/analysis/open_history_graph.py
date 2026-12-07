"""Item priors from past clicks of co-viewed neighbours and prior history/exposure ratios."""

import numpy as np
import pandas as pd
import pyarrow.compute as pc
from scipy import sparse
from open_history_features import OUT, DATA, SPLITS, CUTS, load_index, batches

EXTRA = [
    "nbr_ctr",
    "nbr_ctr_excess",
    "nbr_label_mass",
    "hist_pop_per_exposure",
    "hist_item_log_users",
    "past_item_log_shows",
    "hist_vs_subcat_share",
    "nbr_blend_item_ctr",
]


def run():
    rows, items, first, first_block = load_index()
    all_times = []
    all_sessions = []
    actual = []
    for split in SPLITS:
        cols = ["day_index", "hour", "minute", "session_id"]
        if split != "test":
            cols.append("clicked")
        d = pd.read_parquet(
            DATA / f"{split}.parquet", columns=cols, dtype_backend="pyarrow"
        )
        t = (
            1440 * d.day_index.astype("int32")
            + 60 * d.hour.astype("int32")
            + d.minute.astype("int32")
        )
        all_times.append(t.to_numpy())
        all_sessions.append(d.session_id)
        actual.append(
            np.full(len(d), np.nan, dtype="float32")
            if split == "test"
            else d.clicked.to_numpy(dtype="float32")
        )
    t = np.concatenate(all_times)
    y = np.concatenate(actual)
    session, _ = pd.factorize(pd.concat(all_sessions, ignore_index=True))
    sessions = (
        pd.DataFrame({"session": session, "u": rows.user.to_numpy(), "t": t})
        .groupby("session")
        .agg(start=("t", "min"), end=("t", "max"), u=("u", "first"))
        .sort_values(["u", "start"], kind="stable")
    )
    nxt = sessions.groupby("u").start.shift(-1)
    official = np.select(
        [rows.block_i.to_numpy() < 4, rows.block_i.to_numpy() == 4],
        [2879, 3839],
        default=4320,
    )
    if (nxt < sessions.end).any():
        available = official
    else:
        lookup = nxt.fillna(4320).sort_index().to_numpy(dtype="int32")
        available = np.minimum(official, lookup[session])
    us = []
    it = []
    subcat = np.empty(len(rows), dtype=object)
    for pos, b in batches():
        hist = b.column("history")
        ev = pc.list_flatten(hist)
        parent = pc.list_parent_indices(hist).to_numpy() + pos
        users = rows.user.to_numpy()[parent]
        take = parent == first[users]
        ix = pc.index_in(ev.field("item_id"), value_set=items).to_numpy()
        us.append(users[take])
        it.append(ix[take])
        subcat[pos : pos + len(b)] = b.column("subcategory").to_numpy(
            zero_copy_only=False
        )
    m = sparse.csr_matrix(
        (
            np.ones(sum(map(len, us)), dtype="float32"),
            (np.concatenate(us), np.concatenate(it)),
        ),
        shape=(len(first), len(items)),
    )
    m.data[:] = 1.0
    sub, _ = pd.factorize(subcat)
    p = rows.item.to_numpy()
    results = np.full((len(p), len(EXTRA)), np.nan, dtype="float32")
    for block, start in enumerate(CUTS[1:], 1):
        history = m[first_block < block]
        pop = np.asarray(history.sum(axis=0)).ravel()
        co = (history.T @ history).tocsr()
        co.setdiag(0)
        co.eliminate_zeros()
        # Dampen rare one-off pairs and scale by the two item marginals.
        c = co.tocoo()
        c.data = (
            c.data
            / (c.data + 2)
            * c.data
            / np.sqrt((pop[c.row] + 5) * (pop[c.col] + 5))
        ).astype("float32")
        g = c.tocsr()
        past = t < start
        released = past & (available < start) & np.isfinite(y)
        dest = rows.block_i.to_numpy() == block
        past_show = np.bincount(p[past], minlength=len(items)).astype("float32")
        click = np.bincount(
            p[released], weights=y[released], minlength=len(items)
        ).astype("float32")
        label = np.bincount(p[released], minlength=len(items)).astype("float32")
        prior = click.sum() / label.sum()
        mass = g @ label
        pos = g @ click
        nbr = (pos + 4 * prior) / (mass + 4)
        blend = (click + 20 * nbr) / (label + 20)
        raw = np.log((pop + 0.5) / (pop.sum() + 1)) - np.log(
            (past_show + 1) / (past_show.sum() + 1)
        )
        # Estimate subcategory distribution on strictly prior impressions. Unknown groups use the global ratio.
        past_sub = sub[past]
        hist_pop_rows = pop[p[past]] / np.maximum(past_show[p[past]], 1)
        subtot = np.bincount(past_sub, weights=hist_pop_rows, minlength=sub.max() + 1)
        subn = np.bincount(past_sub, minlength=sub.max() + 1)
        subratio = np.log((subtot + 1) / (pop.sum() + 1)) - np.log(
            (subn + 1) / (past_show.sum() + 1)
        )
        cur = p[dest]
        results[dest] = np.column_stack(
            [
                nbr[cur],
                nbr[cur] - prior,
                np.log1p(mass[cur]),
                raw[cur],
                np.log1p(pop[cur]),
                np.log1p(past_show[cur]),
                raw[cur] - subratio[sub[dest]],
                blend[cur],
            ]
        )
        print(
            "frozen",
            block,
            "sources",
            int(label.sum()),
            "prior",
            round(prior, 5),
            "edges",
            g.nnz,
            flush=True,
        )
    d = pd.DataFrame(results, columns=EXTRA)
    d.insert(0, "row_id", rows.row_id)
    d.to_parquet(OUT / "graph_propagation.parquet", index=False)


if __name__ == "__main__":
    run()
