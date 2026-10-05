"""
Checks whether "head index" is a meaningful unit of comparison across the
16 independently-trained single-session HVA models, i.e. whether averaging
"head 0 from session A" with "head 0 from session B" (as
results/attention/cross_session_width_excess_seed0_n16.png does) is
comparing functionally similar heads or conflating unrelated ones.

Why this is even a sensible thing to test (not pure coincidence): every one
of these runs uses --seed 0, and scripts/train.py calls set_seed(0) BEFORE
constructing SpikeTransformer(...), whose __init__ builds self.layers (the
shared 4-head encoder) BEFORE model.add_session() allocates the
session-specific, n_neurons-sized neuron embedding table. So every session's
4 heads start from bit-identical initial weights at epoch 0, before
diverging under session-specific training data -- "head 0" is a well-posed
thing to compare across sessions from initialization. Whether it STAYS
well-posed after ~80 epochs of independent training is what this script
actually checks; it is not assumed.

Method: per layer, treat each session's 4 attention_width_excess(head, ·)
curves as points to be grouped into 4 clusters, one head-index cluster per
session, via a Lloyd's-algorithm-style consensus:
  1. Initialize the 4 reference curves as the naive across-session mean at
     each head index (i.e. what the cross-session plot implicitly assumes).
  2. For each session, find the assignment of its 4 actual heads to the 4
     reference curves that minimizes total cosine distance (exhaustive over
     all 4! = 24 permutations -- exact, no solver dependency needed).
  3. Recompute each reference curve as the mean of whichever heads got
     assigned to it.
  4. Repeat until assignments stop changing.
If the converged assignment is the identity permutation (0->0, 1->1, 2->2,
3->3) for most/all sessions, head index is a valid grouping key -- the
consensus clustering, started from the naive index-based grouping, didn't
need to move away from it. If many sessions end up reassigned, index-based
averaging is conflating functionally different heads and the cross-session
plot's per-head curves should be treated with caution.

Also reports a random-assignment baseline cost for context, and saves a
pairwise cosine-distance heatmap over all 16*4=64 head curves (sorted by
head index, then session) -- if head index is meaningful this should look
block-diagonal (4 dense diagonal blocks of low distance); if not, no visible
block structure.

Usage:
    python scripts/check_head_alignment.py
"""
import glob
import itertools
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(__file__)
PATTERN = os.path.join(HERE, "..", "results", "attention", "*_HVA_seed0_*", "attention_summary.npz")
OUT_DIR = os.path.join(HERE, "..", "results", "attention")


def session_id_from_dirname(dirname: str) -> str:
    # e.g. "763673393_HVA_seed0_763673393" -> "763673393"
    return dirname.split("_HVA_seed0_")[-1]


def cosine_dist(a: np.ndarray, b: np.ndarray) -> float:
    """1 - Pearson correlation (mean-centered cosine distance) -- shape-only,
    scale-invariant, so it doesn't just reflect one head having larger raw
    magnitude than another."""
    a = a - a.mean()
    b = b - b.mean()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 1.0
    return 1.0 - float(np.dot(a, b) / (na * nb))


def best_perm(actual: np.ndarray, ref: np.ndarray):
    """actual, ref: (n_heads, n_bins). Returns (perm, mean_cost) minimizing
    mean_i cosine_dist(actual[i], ref[perm[i]]) over all permutations --
    exhaustive since n_heads=4 (24 permutations, trivial)."""
    n_heads = actual.shape[0]
    cost_matrix = np.array([[cosine_dist(actual[i], ref[j]) for j in range(n_heads)] for i in range(n_heads)])
    best, best_cost = None, None
    for perm in itertools.permutations(range(n_heads)):
        cost = np.mean([cost_matrix[i, perm[i]] for i in range(n_heads)])
        if best_cost is None or cost < best_cost:
            best, best_cost = perm, cost
    return best, best_cost


def consensus_align(curves_by_session: dict, layer: int, n_heads: int, max_iter: int = 20):
    sessions = list(curves_by_session.keys())
    ref = np.mean([curves_by_session[s][layer] for s in sessions], axis=0)  # naive index-mean init, (n_heads, n_bins)

    assignments = None
    for it in range(max_iter):
        new_assignments = {}
        for s in sessions:
            perm, _ = best_perm(curves_by_session[s][layer], ref)
            new_assignments[s] = perm
        if new_assignments == assignments:
            break
        assignments = new_assignments
        buckets = [[] for _ in range(n_heads)]
        for s in sessions:
            actual = curves_by_session[s][layer]
            for i, cluster in enumerate(assignments[s]):
                buckets[cluster].append(actual[i])
        ref = np.stack([np.mean(b, axis=0) for b in buckets])
    return assignments, ref, it + 1


def random_baseline_cost(curves_by_session: dict, layer: int, n_heads: int, n_draws: int = 2000, rng=None):
    rng = rng or np.random.default_rng(0)
    sessions = list(curves_by_session.keys())
    ref = np.mean([curves_by_session[s][layer] for s in sessions], axis=0)
    costs = []
    for _ in range(n_draws):
        s = rng.choice(sessions)
        actual = curves_by_session[s][layer]
        perm = rng.permutation(n_heads)
        cost_matrix = np.array([[cosine_dist(actual[i], ref[j]) for j in range(n_heads)] for i in range(n_heads)])
        costs.append(np.mean([cost_matrix[i, perm[i]] for i in range(n_heads)]))
    return float(np.mean(costs))


def main():
    paths = sorted(p for p in glob.glob(PATTERN) if "multisession" not in p)
    sessions = [session_id_from_dirname(os.path.basename(os.path.dirname(p))) for p in paths]
    print(f"{len(paths)} single-session HVA runs: {sessions}")

    curves_by_session = {}
    for p, s in zip(paths, sessions):
        curves_by_session[s] = np.load(p)["attention_width_excess"]  # (n_layers, n_heads, n_bins)
    n_layers, n_heads, n_bins = next(iter(curves_by_session.values())).shape

    report_lines = []
    all_layer_curves = {}  # layer -> (n_sessions*n_heads, n_bins) sorted by head then session, for the heatmap
    for layer in range(n_layers):
        identity = tuple(range(n_heads))
        naive_ref = np.mean([curves_by_session[s][layer] for s in sessions], axis=0)
        naive_identity_cost = np.mean([
            cosine_dist(curves_by_session[s][layer][i], naive_ref[i]) for s in sessions for i in range(n_heads)
        ])

        assignments, converged_ref, n_iter = consensus_align(curves_by_session, layer, n_heads)
        n_identity = sum(1 for s in sessions if assignments[s] == identity)
        converged_cost = np.mean([
            cosine_dist(curves_by_session[s][layer][i], converged_ref[assignments[s][i]])
            for s in sessions for i in range(n_heads)
        ])
        rand_cost = random_baseline_cost(curves_by_session, layer, n_heads)

        line = (
            f"layer {layer}: consensus converged in {n_iter} iter(s); "
            f"identity permutation held for {n_identity}/{len(sessions)} sessions | "
            f"mean cosine-dist -- naive index-mean: {naive_identity_cost:.4f}, "
            f"after consensus re-clustering: {converged_cost:.4f}, "
            f"random assignment baseline: {rand_cost:.4f}"
        )
        print(line)
        report_lines.append(line)
        for s in sessions:
            tag = "identity" if assignments[s] == identity else f"REASSIGNED {assignments[s]}"
            print(f"    {s}: {tag}")
            report_lines.append(f"    {s}: {tag}")

        # heatmap ordering: head-major, session-minor -- block-diagonal iff head index is meaningful
        mat = np.stack([curves_by_session[s][layer] for s in sessions])  # (n_sessions, n_heads, n_bins)
        ordered = mat.transpose(1, 0, 2).reshape(n_heads * len(sessions), n_bins)  # head-major
        all_layer_curves[layer] = ordered

    with open(os.path.join(OUT_DIR, "head_alignment_check_seed0_n16.txt"), "w") as f:
        f.write("\n".join(report_lines) + "\n")

    fig, axes = plt.subplots(1, n_layers, figsize=(6 * n_layers, 5.5))
    if n_layers == 1:
        axes = [axes]
    n_sess = len(sessions)
    for layer, ax in zip(range(n_layers), axes):
        ordered = all_layer_curves[layer]
        dist = np.array([[cosine_dist(ordered[i], ordered[j]) for j in range(len(ordered))] for i in range(len(ordered))])
        im = ax.imshow(dist, cmap="viridis_r", vmin=0, vmax=2)
        for k in range(1, n_heads):
            ax.axhline(k * n_sess - 0.5, color="white", lw=1)
            ax.axvline(k * n_sess - 0.5, color="white", lw=1)
        ticks = [k * n_sess + n_sess / 2 - 0.5 for k in range(n_heads)]
        ax.set_xticks(ticks); ax.set_xticklabels([f"head {h}" for h in range(n_heads)])
        ax.set_yticks(ticks); ax.set_yticklabels([f"head {h}" for h in range(n_heads)])
        ax.set_title(f"layer {layer}: pairwise cosine-dist, {n_sess} sessions x {n_heads} heads\n(block-diagonal = head index is a valid grouping key)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="cosine distance (0=identical shape)")
    fig.tight_layout()
    out_png = os.path.join(OUT_DIR, "head_alignment_check_seed0_n16.png")
    fig.savefig(out_png, dpi=130)
    print(f"saved {out_png}")
    np.savez(
        os.path.join(OUT_DIR, "head_alignment_check_seed0_n16.npz"),
        sessions=np.array(sessions),
        **{f"layer{l}_dist": np.array([[cosine_dist(all_layer_curves[l][i], all_layer_curves[l][j]) for j in range(len(all_layer_curves[l]))] for i in range(len(all_layer_curves[l]))]) for l in range(n_layers)},
    )


if __name__ == "__main__":
    main()
