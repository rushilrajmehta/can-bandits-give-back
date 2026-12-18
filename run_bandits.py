"""
run_bandits.py -- every bandit simulation for "Can Bandits Give Back?" in one script.

WHAT IT DOES
    Replays the time-sorted Netflix ratings through each genre-recommendation
    policy using offline replay (Li et al., 2011) and writes all results to one
    folder. It replaces egreedy_cold_1.py, egreedy_replay_3.py,
    egreedy_replay_3_warm.py, ucb_replay_3.py and ucb_replay_3_warm.py.

    Experiments (all of them run by default):
      1. Main cold-start runs on all samples, repeated over several random seeds:
           e-greedy (eps = 0.25), UCB1 (c = 1.5),
           random-genre baseline, popularity baseline (most-rated genre so far).
      2. Same-period warm vs cold comparison, repeated over seeds:
           the first 25% of samples are pretraining; both the warm-started and
           the cold-started policies are then evaluated on exactly the same
           remaining 75%. Results are also split into users who appeared in the
           pretraining data and users who arrived later.
      3. Sensitivity sweeps over eps (e-greedy) and c (UCB1), one seed each.

    For every run it records: samples, evaluated (retained) rounds, match rate,
    average reward, average and cumulative regret, the plain average rating of
    the same samples, "lift" (reward minus the user's own average rating),
    per-user exploration statistics, user-level bootstrap 95% confidence
    intervals, runtime and memory.

HOW TO RUN
    pip install numpy pandas numba psutil
    python run_bandits.py --ratings ../ratings.csv --metadata ../movies_metadata.tsv

    Optional:
      --out results              folder for results (default: results)
      --seeds 5                  number of repeated runs for the main configurations
      --skip-sweeps              skip the eps / c sensitivity sweeps
      --ground-truth ../ground_truth_stats.json
                                 if given, checks that the ground truth computed
                                 here matches your old JSON file (sanity check)

    The first run converts ratings.csv into a fast binary cache
    (results/cache_ratings.npz); later runs reuse it.

INPUT FORMATS (same as the original scripts)
    ratings.csv          MovieID,CustomerID,Rating,Date  -- sorted oldest to newest
    movies_metadata.tsv  MovieID<TAB>Year<TAB>Title<TAB>Genres (comma-separated)
"""

import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd

try:
    from numba import njit
except ImportError:  # pragma: no cover
    sys.exit("This script needs numba. Install it with:  pip install numba")

try:
    import psutil
except ImportError:  # psutil is optional; only used to report peak memory
    psutil = None


# =============================================================================
# 1. SETTINGS -- edit here if you want different experiments
# =============================================================================
EPSILON = 0.25            # e-greedy exploration rate used in the paper
MIN_OBS_TO_EXPLOIT = 5    # e-greedy only trusts a genre mean once it has >= 5 ratings
UCB_C = 1.5               # UCB1 exploration coefficient used in the paper
WARM_FRACTION = 0.25      # share of the earliest samples used for pretraining
LOG_EVERY = 500_000       # time-series resolution, in total samples
MAX_USER_ROUND = 500      # regret-by-user-round curve is tracked up to this round
EPS_SWEEP = [0.0, 0.05, 0.10, 0.20, 0.25, 0.30, 0.50]
C_SWEEP = [0.5, 1.0, 1.5, 2.0, 3.0]
BOOTSTRAP_RESAMPLES = 200
BOOTSTRAP_SEED = 2026

POLICY_CODES = {"egreedy": 0, "ucb1": 1, "random": 2, "popularity": 3}


# =============================================================================
# 2. DATA LOADING
# =============================================================================
def load_metadata(metadata_path):
    """Returns (genre_names, movie_mask). movie_mask[movie_id] has bit g set when
    the movie belongs to genre g. Genres are sorted alphabetically, exactly as
    in the original scripts."""
    meta = pd.read_csv(metadata_path, sep="\t", dtype=str, keep_default_na=False)
    genre_lists = [[g.strip() for g in s.split(",") if g.strip()] for s in meta.iloc[:, 3]]
    genre_names = sorted({g for gl in genre_lists for g in gl})
    if len(genre_names) > 16:
        sys.exit("More than 16 genres -- increase the bit-mask size in load_metadata().")
    index = {g: i for i, g in enumerate(genre_names)}
    movie_ids = meta.iloc[:, 0].astype(int).to_numpy()
    movie_mask = np.zeros(movie_ids.max() + 1, dtype=np.uint16)
    for mid, gl in zip(movie_ids, genre_lists):
        bits = 0
        for g in gl:
            bits |= 1 << index[g]
        movie_mask[mid] = bits
    return genre_names, movie_mask


def load_ratings(ratings_path, movie_mask, cache_path):
    """Returns per-sample arrays in file (time) order:
    user index, genre bit-mask, rating; plus the original user IDs."""
    if os.path.exists(cache_path):
        print(f"Loading cached ratings from {cache_path} ...")
        z = np.load(cache_path)
        return z["row_user"], z["row_mask"], z["row_rating"], z["user_ids"], int(z["n_raw_rows"])

    print(f"Reading {ratings_path} (first run only; this takes a minute or two) ...")
    t0 = time.time()
    df = pd.read_csv(ratings_path, usecols=[0, 1, 2], header=0,
                     names=["movie", "user", "rating"],
                     dtype={"movie": np.int32, "user": np.int32, "rating": np.int8})
    n_raw_rows = len(df)
    movie = df["movie"].to_numpy()
    in_range = movie < len(movie_mask)
    row_mask = np.zeros(len(movie), dtype=np.uint16)
    row_mask[in_range] = movie_mask[movie[in_range]]
    keep = row_mask > 0                       # rows whose movie has genre metadata
    if not keep.all():
        print(f"  Note: {int((~keep).sum()):,} samples have no genre metadata and are skipped.")
    user_ids, row_user = np.unique(df["user"].to_numpy()[keep], return_inverse=True)
    row_user = row_user.astype(np.int32)
    row_mask = row_mask[keep]
    row_rating = df["rating"].to_numpy()[keep].astype(np.int8)
    del df, movie
    np.savez(cache_path, row_user=row_user, row_mask=row_mask, row_rating=row_rating,
             user_ids=user_ids, n_raw_rows=n_raw_rows)
    print(f"  Read {n_raw_rows:,} samples in {time.time() - t0:.0f}s; cached to {cache_path}")
    return row_user, row_mask, row_rating, user_ids, n_raw_rows


# =============================================================================
# 3. FAST KERNELS (compiled with numba)
# =============================================================================
@njit(cache=True)
def accumulate(row_user, row_mask, row_rating, start, end, sums, cnts, sq, tcount, G):
    """Adds samples [start, end) into per-user, per-genre sums and counts.
    Every genre of the rated movie is updated. Used for the ground truth
    (whole log) and for warm-start pretraining (first part of the log)."""
    for i in range(start, end):
        u = row_user[i]
        m = row_mask[i]
        r = float(row_rating[i])
        tcount[u] += 1
        for g in range(G):
            if (m >> g) & 1:
                sums[u, g] += r
                cnts[u, g] += 1
                sq[u, g] += r * r


@njit(cache=True)
def simulate(policy, eps, c, min_n, seed,
             row_user, row_mask, row_rating, start, end,
             sums, cnts, tcount,
             truth, user_best, user_mean, G, log_every, max_k):
    """Offline replay of one policy over samples [start, end).

    policy: 0 = e-greedy, 1 = UCB1, 2 = random genre, 3 = popularity.
    sums/cnts/tcount hold each user's state and are updated in place
    (all zeros = cold start; pre-filled = warm start).
    truth[u, g] is the user's full-history mean rating for genre g
    (already filled with the genre's global mean where the user never rated g).
    """
    np.random.seed(seed)
    U = sums.shape[0]
    n_logs = (end - start + log_every - 1) // log_every
    # columns: cum_samples, cum_evaluated, period_samples, period_evaluated,
    #          period_reward_sum, period_regret_sum, period_all_ratings_sum, cum_regret
    log = np.zeros((n_logs, 8))
    rows_u = np.zeros(U, np.int32)
    ev_u = np.zeros(U, np.int32)
    rew_u = np.zeros(U)
    reg_u = np.zeros(U)
    lift_u = np.zeros(U)
    regk = np.zeros(max_k)
    rewk = np.zeros(max_k)
    nk = np.zeros(max_k, np.int64)
    picks = np.zeros(G, np.int64)
    pop = np.zeros(G, np.int64)

    ev = 0
    cum_reg = 0.0
    p_rows = 0
    p_ev = 0
    p_rew = 0.0
    p_reg = 0.0
    p_all = 0.0
    li = 0
    for i in range(start, end):
        u = row_user[i]
        m = row_mask[i]
        r = float(row_rating[i])
        rows_u[u] += 1
        p_rows += 1
        p_all += r

        # ---- 1. the policy chooses a genre a ----
        a = 0
        if policy == 0:                                   # e-greedy
            best = -1
            best_mu = 0.0
            for g in range(G):
                n = cnts[u, g]
                if n >= min_n:
                    mu = sums[u, g] / n
                    if best < 0 or mu > best_mu:
                        best = g
                        best_mu = mu
            # no genre has >= min_n ratings yet -> explore uniformly at random
            if best < 0 or np.random.random() < eps:
                a = np.random.randint(G)
            else:
                a = best
        elif policy == 1:                                 # UCB1
            n_unplayed = 0
            for g in range(G):
                if cnts[u, g] == 0:
                    n_unplayed += 1
            if n_unplayed > 0:                            # try every genre once first
                k = np.random.randint(n_unplayed)
                for g in range(G):
                    if cnts[u, g] == 0:
                        if k == 0:
                            a = g
                            break
                        k -= 1
            else:
                log_t = c * np.log(tcount[u] + 1.0)       # t = ratings observed + 1
                best_score = -1e300
                for g in range(G):
                    n = cnts[u, g]
                    score = sums[u, g] / n + np.sqrt(log_t / n)
                    if score > best_score:
                        best_score = score
                        a = g
        elif policy == 2:                                 # random genre
            a = np.random.randint(G)
        else:                                             # popularity
            best_count = -1
            for g in range(G):
                if pop[g] > best_count:
                    best_count = pop[g]
                    a = g

        # ---- 2. replay: keep the sample only if the movie has genre a ----
        if (m >> a) & 1:
            reg = user_best[u] - truth[u, a]
            if reg < 0.0:
                reg = 0.0
            ev += 1
            p_ev += 1
            p_rew += r
            p_reg += reg
            cum_reg += reg
            ev_u[u] += 1
            rew_u[u] += r
            reg_u[u] += reg
            lift_u[u] += r - user_mean[u]
            picks[a] += 1
            k = ev_u[u]
            if k <= max_k:
                regk[k - 1] += reg
                rewk[k - 1] += r
                nk[k - 1] += 1
            tcount[u] += 1
            for g in range(G):                            # credit every genre of the movie
                if (m >> g) & 1:
                    sums[u, g] += r
                    cnts[u, g] += 1

        if policy == 3:                                   # popularity sees the whole log so far
            for g in range(G):
                if (m >> g) & 1:
                    pop[g] += 1

        # ---- 3. time-series logging every log_every samples ----
        if (i - start + 1) % log_every == 0 or i == end - 1:
            log[li, 0] = i - start + 1
            log[li, 1] = ev
            log[li, 2] = p_rows
            log[li, 3] = p_ev
            log[li, 4] = p_rew
            log[li, 5] = p_reg
            log[li, 6] = p_all
            log[li, 7] = cum_reg
            li += 1
            p_rows = 0
            p_ev = 0
            p_rew = 0.0
            p_reg = 0.0
            p_all = 0.0

    return log[:li], rows_u, ev_u, rew_u, reg_u, lift_u, regk, rewk, nk, picks


# =============================================================================
# 4. GROUND TRUTH
# =============================================================================
def build_ground_truth(data, G):
    """Per-user, per-genre mean rating over the WHOLE log (the regret benchmark).
    Genres a user never rated fall back to the genre's global mean, as before."""
    row_user, row_mask, row_rating, U = data["row_user"], data["row_mask"], data["row_rating"], data["U"]
    sums = np.zeros((U, G))
    cnts = np.zeros((U, G), np.int32)
    sq = np.zeros((U, G))
    tcount = np.zeros(U, np.int64)
    accumulate(row_user, row_mask, row_rating, 0, len(row_user), sums, cnts, sq, tcount, G)
    genre_global = sums.sum(0) / np.maximum(cnts.sum(0), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        truth = np.where(cnts > 0, sums / np.maximum(cnts, 1), np.nan)
    user_best = np.nanmax(truth, axis=1)
    truth = np.where(np.isnan(truth), genre_global[None, :], truth)
    user_sum = np.bincount(row_user, weights=row_rating.astype(np.float64), minlength=U)
    user_mean = user_sum / np.maximum(tcount, 1)
    overall = float(row_rating.astype(np.float64).mean())
    return dict(truth=truth, user_best=user_best, user_mean=user_mean, genre_global=genre_global,
                overall=overall, sums=sums, cnts=cnts, sq=sq, n_samples=len(row_user))


def genre_uncertainty_table(gt, genre_names):
    """How reliable is the full-history benchmark for each genre?"""
    cnts, sums, sq = gt["cnts"], gt["sums"], gt["sq"]
    rows = []
    for g, name in enumerate(genre_names):
        n = cnts[:, g].astype(np.float64)
        has = n > 0
        many = n >= 2
        mean = np.where(has, sums[:, g] / np.maximum(n, 1), 0.0)
        var = np.where(many, (sq[:, g] - n * mean ** 2) / np.maximum(n - 1, 1), np.nan)
        se = np.sqrt(np.clip(var, 0, None) / np.maximum(n, 1))
        rows.append(dict(
            genre=name,
            total_ratings=int(n.sum()),
            pct_of_samples_containing_genre=round(100 * float(n.sum()) / float(gt["n_samples"]), 2),
            global_mean_rating=round(float(gt["genre_global"][g]), 4),
            pct_users_never_rated=round(100 * float((~has).mean()), 2),
            pct_users_fewer_than_5=round(100 * float((n < 5).mean()), 2),
            median_ratings_per_user=float(np.median(n)),
            median_standard_error_of_user_mean=round(float(np.nanmedian(se[many])), 4) if many.any() else None,
        ))
    return pd.DataFrame(rows)


def check_against_old_ground_truth(gt, json_path, user_ids, genre_names):
    print(f"Checking ground truth against {json_path} ...")
    with open(json_path, "r", encoding="utf-8") as f:
        old = json.load(f)
    print(f"  overall average: old {old['overall_global_avg']:.6f}  new {gt['overall']:.6f}")
    worst = max(abs(old["genre_global_truth"][g] - gt["genre_global"][i]) for i, g in enumerate(genre_names))
    print(f"  largest difference in genre global means: {worst:.2e}")
    pos = {str(u): i for i, u in enumerate(user_ids)}
    diffs = []
    for uid, gdict in list(old["user_genre_truth"].items())[:20000]:
        i = pos.get(uid)
        if i is None:
            continue
        for g, v in gdict.items():
            diffs.append(abs(v - gt["truth"][i, genre_names.index(g)]))
    print(f"  largest difference in user-genre means (first 20,000 users): {max(diffs):.2e}")


# =============================================================================
# 5. ONE RUN + ITS SUMMARY
# =============================================================================
def bootstrap_ratio(num, den, rng, B):
    """95% CI of sum(num)/sum(den) when users are resampled (Poisson bootstrap)."""
    keep = den > 0
    num, den = num[keep], den[keep]
    est = np.empty(B)
    for b in range(B):
        w = rng.poisson(1.0, size=len(num))
        est[b] = (w * num).sum() / max((w * den).sum(), 1e-12)
    return [round(float(np.percentile(est, 2.5)), 5), round(float(np.percentile(est, 97.5)), 5)]


def group_stats(mask, rows_u, ev_u, rew_u, reg_u, lift_u):
    rows, ev = int(rows_u[mask].sum()), int(ev_u[mask].sum())
    return dict(
        users=int((rows_u[mask] > 0).sum()),
        samples=rows,
        evaluated_rounds=ev,
        match_rate=round(ev / rows, 5) if rows else None,
        avg_reward=round(float(rew_u[mask].sum()) / ev, 5) if ev else None,
        avg_regret=round(float(reg_u[mask].sum()) / ev, 5) if ev else None,
        avg_lift_vs_user_mean=round(float(lift_u[mask].sum()) / ev, 5) if ev else None,
    )


def run_one(name, policy, data, gt, G, seed, start, end, eps=EPSILON, c=UCB_C,
            warm=False, out_dir=None, keep_per_user=False):
    U = data["U"]
    row_user, row_mask, row_rating = data["row_user"], data["row_mask"], data["row_rating"]
    sums = np.zeros((U, G))
    cnts = np.zeros((U, G), np.int32)
    tcount = np.zeros(U, np.int64)
    pre_users = None
    if warm:
        # pretraining: fill each user's genre sums/counts AND their rating counter t
        accumulate(row_user, row_mask, row_rating, 0, start, sums, cnts, np.zeros((U, G)), tcount, G)
        pre_users = tcount > 0
    elif start > 0:
        # cold start on the test period: still mark who appeared earlier, for the user split
        pre_users = np.bincount(row_user[:start], minlength=U) > 0

    t0 = time.perf_counter()
    (log, rows_u, ev_u, rew_u, reg_u, lift_u, regk, rewk, nk, picks) = simulate(
        POLICY_CODES[policy], float(eps), float(c), MIN_OBS_TO_EXPLOIT, int(seed),
        row_user, row_mask, row_rating, int(start), int(end),
        sums, cnts, tcount, gt["truth"], gt["user_best"], gt["user_mean"], G,
        LOG_EVERY, MAX_USER_ROUND)
    runtime = time.perf_counter() - t0

    samples = end - start
    ev = int(ev_u.sum())
    active = rows_u > 0
    genres_seen = (cnts > 0).sum(1)
    state_mb = (sums.nbytes + cnts.nbytes + tcount.nbytes) / 2 ** 20
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    last = log[-1]
    summary = dict(
        run=name, policy=policy, seed=seed,
        epsilon=eps if policy == "egreedy" else None,
        ucb_c=c if policy == "ucb1" else None,
        start_mode="warm" if warm else "cold",
        evaluation_period="all samples" if start == 0 else f"samples {start + 1:,} to {end:,}",
        samples=int(samples),
        evaluated_rounds=ev,
        match_rate=round(ev / samples, 5),
        avg_reward=round(float(rew_u.sum()) / ev, 5),
        avg_reward_last_interval=round(last[4] / last[3], 5) if last[3] else None,
        avg_rating_of_all_samples=round(float(row_rating[start:end].astype(np.float64).mean()), 5),
        avg_regret=round(float(reg_u.sum()) / ev, 5),
        cumulative_regret=round(float(reg_u.sum()), 2),
        avg_lift_vs_user_mean=round(float(lift_u.sum()) / ev, 5),
        ci95_avg_reward=bootstrap_ratio(rew_u, ev_u.astype(float), rng, BOOTSTRAP_RESAMPLES),
        ci95_avg_regret=bootstrap_ratio(reg_u, ev_u.astype(float), rng, BOOTSTRAP_RESAMPLES),
        ci95_avg_lift=bootstrap_ratio(lift_u, ev_u.astype(float), rng, BOOTSTRAP_RESAMPLES),
        users_active=int(active.sum()),
        mean_evaluated_rounds_per_user=round(float(ev_u[active].mean()), 3),
        median_evaluated_rounds_per_user=float(np.median(ev_u[active])),
        pct_users_with_zero_evaluated_rounds=round(100 * float((ev_u[active] == 0).mean()), 2),
        mean_genres_observed_per_user=round(float(genres_seen[active].mean()), 3),
        pct_users_observed_all_genres=round(100 * float((genres_seen[active] == G).mean()), 2),
        pct_users_with_a_genre_at_5_obs=round(100 * float(((cnts >= MIN_OBS_TO_EXPLOIT).any(1))[active].mean()), 2),
        genre_pick_share={},
        runtime_seconds=round(runtime, 2),
        runtime_seconds_per_million_samples=round(runtime / samples * 1e6, 3),
        policy_state_memory_mb=round(state_mb, 1),
    )
    summary["genre_pick_share"] = {data["genre_names"][g]: round(100 * picks[g] / max(ev, 1), 2) for g in range(G)}
    if pre_users is not None:
        summary["users_present_in_pretraining_period"] = group_stats(pre_users, rows_u, ev_u, rew_u, reg_u, lift_u)
        summary["users_arriving_after_pretraining_period"] = group_stats(~pre_users, rows_u, ev_u, rew_u, reg_u, lift_u)

    if out_dir:
        ts = pd.DataFrame(log, columns=["cum_samples", "cum_evaluated", "period_samples", "period_evaluated",
                                        "period_reward_sum", "period_regret_sum", "period_all_ratings_sum",
                                        "cum_regret"])
        ts["sample_index"] = ts["cum_samples"] + start          # position in the full log
        ts["period_match_rate"] = ts["period_evaluated"] / ts["period_samples"]
        ts["period_avg_reward"] = ts["period_reward_sum"] / ts["period_evaluated"].replace(0, np.nan)
        ts["period_avg_regret"] = ts["period_regret_sum"] / ts["period_evaluated"].replace(0, np.nan)
        ts["period_avg_rating_all_samples"] = ts["period_all_ratings_sum"] / ts["period_samples"]
        ts.to_csv(os.path.join(out_dir, "timeseries", f"{name}.csv"), index=False)
        pd.DataFrame(dict(user_round=np.arange(1, MAX_USER_ROUND + 1), n_users=nk,
                          avg_regret=regk / np.maximum(nk, 1), avg_reward=rewk / np.maximum(nk, 1))
                     ).to_csv(os.path.join(out_dir, "by_user_round", f"{name}.csv"), index=False)

    per_user = dict(ev=ev_u.astype(float), rew=rew_u, reg=reg_u, lift=lift_u) if keep_per_user else None
    print(f"  {name:<34} evaluated {ev:>11,}  match {summary['match_rate']:.4f}  "
          f"reward {summary['avg_reward']:.4f}  regret {summary['avg_regret']:.4f}  ({runtime:.1f}s)")
    return summary, per_user


def paired_difference(a, b, B=BOOTSTRAP_RESAMPLES):
    """Difference in average reward / regret / lift between two runs over the same
    users, with a 95% CI from resampling users (the same resample for both runs)."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    keep = (a["ev"] > 0) | (b["ev"] > 0)
    out = {}
    for key in ["rew", "reg", "lift"]:
        na, da, nb, db = a[key][keep], a["ev"][keep], b[key][keep], b["ev"][keep]
        point = na.sum() / da.sum() - nb.sum() / db.sum()
        est = np.empty(B)
        for i in range(B):
            w = rng.poisson(1.0, size=len(na))
            est[i] = (w * na).sum() / (w * da).sum() - (w * nb).sum() / (w * db).sum()
        lo, hi = np.percentile(est, [2.5, 97.5])
        out[{"rew": "avg_reward", "reg": "avg_regret", "lift": "avg_lift"}[key]] = dict(
            difference=round(float(point), 5), ci95=[round(float(lo), 5), round(float(hi), 5)],
            ci_excludes_zero=bool(lo > 0 or hi < 0))
    return out


# =============================================================================
# 6. MAIN
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ratings", required=True)
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--skip-sweeps", action="store_true")
    ap.add_argument("--ground-truth", default=None, help="optional old ground_truth_stats.json to compare against")
    args = ap.parse_args()

    for sub in ["", "timeseries", "by_user_round"]:
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)
    t_start = time.time()

    genre_names, movie_mask = load_metadata(args.metadata)
    G = len(genre_names)
    row_user, row_mask, row_rating, user_ids, n_raw = load_ratings(
        args.ratings, movie_mask, os.path.join(args.out, "cache_ratings.npz"))
    data = dict(row_user=row_user, row_mask=row_mask, row_rating=row_rating,
                U=len(user_ids), genre_names=genre_names)
    N = len(row_user)
    print(f"{N:,} samples, {len(user_ids):,} users, {G} genres: {', '.join(genre_names)}")

    print("Computing ground truth (full-history user-genre means) ...")
    gt = build_ground_truth(data, G)
    if args.ground_truth:
        check_against_old_ground_truth(gt, args.ground_truth, user_ids, genre_names)
    genre_uncertainty_table(gt, genre_names).to_csv(os.path.join(args.out, "genre_benchmark_uncertainty.csv"), index=False)

    # how many users appear for the first time in each block of samples (for the "new users" figure)
    first_seen = np.unique(row_user, return_index=True)[1]
    edges = np.arange(0, N + LOG_EVERY, LOG_EVERY)
    new_users = np.histogram(first_seen, bins=edges)[0]
    pd.DataFrame(dict(sample_index=np.minimum(edges[1:], N), new_users=new_users)).to_csv(
        os.path.join(args.out, "dataset_new_users.csv"), index=False)

    split = int(round(WARM_FRACTION * N))
    summaries, kept = [], {}
    seeds = list(range(args.seeds))

    print("\n[1/3] Main cold-start runs on all samples")
    for s in seeds:
        for name, pol in [("egreedy_cold", "egreedy"), ("ucb1_cold", "ucb1"), ("random_cold", "random")]:
            summ, pu = run_one(f"{name}_seed{s}", pol, data, gt, G, s, 0, N, out_dir=args.out, keep_per_user=(s == 0))
            summ["config"] = name
            summaries.append(summ)
            if pu is not None:
                kept[name] = pu
    summ, pu = run_one("popularity_cold_seed0", "popularity", data, gt, G, 0, 0, N, out_dir=args.out, keep_per_user=True)
    summ["config"] = "popularity_cold"
    summaries.append(summ)
    kept["popularity_cold"] = pu

    print(f"\n[2/3] Same-period warm vs cold (pretraining = first {WARM_FRACTION:.0%}, {split:,} samples)")
    for s in seeds:
        for name, pol, warm in [("egreedy_warm", "egreedy", True), ("egreedy_cold_testperiod", "egreedy", False),
                                ("ucb1_warm", "ucb1", True), ("ucb1_cold_testperiod", "ucb1", False)]:
            summ, pu = run_one(f"{name}_seed{s}", pol, data, gt, G, s, split, N, warm=warm,
                               out_dir=args.out, keep_per_user=(s == 0))
            summ["config"] = name
            summaries.append(summ)
            if pu is not None:
                kept[name] = pu

    if not args.skip_sweeps:
        print("\n[3/3] Sensitivity sweeps (cold start, all samples, seed 0)")
        for e in EPS_SWEEP:
            summ, _ = run_one(f"sweep_egreedy_eps{e:.2f}", "egreedy", data, gt, G, 0, 0, N, eps=e, out_dir=args.out)
            summ["config"] = "sweep_egreedy"
            summaries.append(summ)
        for c in C_SWEEP:
            summ, _ = run_one(f"sweep_ucb1_c{c:.1f}", "ucb1", data, gt, G, 0, 0, N, c=c, out_dir=args.out)
            summ["config"] = "sweep_ucb1"
            summaries.append(summ)

    print("\nPaired comparisons (seed 0, users resampled) ...")
    pairs = {
        "egreedy_cold minus ucb1_cold": ("egreedy_cold", "ucb1_cold"),
        "egreedy_cold minus random_cold": ("egreedy_cold", "random_cold"),
        "ucb1_cold minus random_cold": ("ucb1_cold", "random_cold"),
        "egreedy_cold minus popularity_cold": ("egreedy_cold", "popularity_cold"),
        "egreedy_warm minus egreedy_cold_testperiod": ("egreedy_warm", "egreedy_cold_testperiod"),
        "ucb1_warm minus ucb1_cold_testperiod": ("ucb1_warm", "ucb1_cold_testperiod"),
    }
    comparisons = {k: paired_difference(kept[a], kept[b]) for k, (a, b) in pairs.items()}

    # ---- across-seed table for the main configurations ----
    df = pd.DataFrame([{k: v for k, v in s.items() if not isinstance(v, (dict, list))} for s in summaries])
    main = df[~df["config"].str.startswith("sweep")]
    metrics = ["evaluated_rounds", "match_rate", "avg_reward", "avg_regret", "avg_lift_vs_user_mean",
               "cumulative_regret", "avg_rating_of_all_samples", "runtime_seconds"]
    agg = main.groupby("config")[metrics].agg(["mean", "std", "min", "max"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg.to_csv(os.path.join(args.out, "summary_across_seeds.csv"))
    df.to_csv(os.path.join(args.out, "all_runs.csv"), index=False)

    peak_mb = None
    try:
        import resource  # Linux / macOS
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_mb = round(peak / 2 ** 20 if sys.platform == "darwin" else peak / 2 ** 10, 0)
    except ImportError:  # Windows
        if psutil is not None:
            mi = psutil.Process().memory_info()
            peak_mb = round(getattr(mi, "peak_wset", mi.rss) / 2 ** 20, 0)
    report = dict(
        dataset=dict(raw_samples=n_raw, samples_with_genres=N, users=len(user_ids), genres=genre_names,
                     overall_avg_rating=round(gt["overall"], 5),
                     pretraining_samples=split, test_period_samples=N - split),
        settings=dict(epsilon=EPSILON, min_obs_to_exploit=MIN_OBS_TO_EXPLOIT, ucb_c=UCB_C,
                      warm_fraction=WARM_FRACTION, seeds=args.seeds, log_every=LOG_EVERY,
                      bootstrap_resamples=BOOTSTRAP_RESAMPLES),
        machine=dict(python=platform.python_version(), platform=platform.platform(),
                     processor=platform.processor(), peak_process_memory_mb=peak_mb),
        total_wall_time_minutes=round((time.time() - t_start) / 60, 1),
        paired_comparisons=comparisons,
        runs=summaries,
    )
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nDone in {report['total_wall_time_minutes']} min. Results are in '{args.out}/'.")
    print(f"Upload everything in '{args.out}/' EXCEPT cache_ratings.npz.")


if __name__ == "__main__":
    main()
