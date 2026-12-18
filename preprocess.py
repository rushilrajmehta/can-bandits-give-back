"""
preprocess.py -- builds the modified Netflix Prize dataset used in the paper.

Replaces the DataWork.ipynb notebook. It runs these steps in order:
  1. Read movie_titles.csv (Latin-1).
  2. Match every Netflix title to IMDb genres (title.basics.tsv):
       - only IMDb entries of type 'movie' or 'tvMovie' that have genres and
         were released in or before 2006
       - titles are normalised: lower case, a leading "the/a/an" or trailing
         ", the/a/an" removed, then everything except letters and digits removed
       - first try the same release year, then year + 1, then year - 1
       - if several IMDb entries share the same normalised title and year,
         the one listed last in the IMDb file is used
  3. Keep only the ratings of matched movies (from combined_data_1-4.txt).
  4. Drop movies with fewer than 200 ratings and users with fewer than 50
     ratings. Both thresholds are applied once, at the same time, using the
     counts from step 3.
  5. Remove genres attached to fewer than 400 of the remaining movies. Movies
     left with no genre are put in a "Miscellaneous" genre.
  6. Sort ratings by date, oldest first. Ratings on the same day keep their
     order from step 3.

OUTPUT (in --out)
    ratings.csv           MovieID,CustomerID,Rating,Date   (time-sorted)
    movies_metadata.tsv   MovieID<TAB>Year<TAB>Title<TAB>Genres
    unmatched_titles.tsv  Netflix titles that could not be matched to IMDb
    preprocessing_report.json   counts after every step (for the paper)

HOW TO RUN
    pip install numpy pandas
    python preprocess.py --netflix-dir path/to/netflix --imdb path/to/title.basics.tsv --out data

    --netflix-dir must contain movie_titles.csv and combined_data_1.txt ... combined_data_4.txt
    (the Kaggle "netflix-prize-data" download). title.basics.tsv comes from the IMDb
    non-commercial datasets.

    Needs about 4 GB of free RAM. Takes roughly 10-15 minutes.

NOTE ON REPRODUCING THE PAPER'S FILE EXACTLY
    The original notebook sorted with pandas' default (non-stable) sort, so the order
    of ratings that share the same date may differ slightly from this script, which
    uses a stable sort. All counts are identical.
"""

import argparse
import json
import os
import re
import time
from collections import Counter

import numpy as np
import pandas as pd

MAX_IMDB_YEAR = 2006
IMDB_TYPES = {"movie", "tvMovie"}
MIN_RATINGS_PER_MOVIE = 200
MIN_RATINGS_PER_USER = 50
MIN_MOVIES_PER_GENRE = 400


def normalize_title(title):
    """'The Good, the Bad and the Ugly!' -> 'goodthebadandtheugly'"""
    if not title:
        return ""
    title = title.lower()
    title = re.sub(r"^(the|a|an)\s+", "", title)
    title = re.sub(r",\s*(the|a|an)$", "", title)
    return re.sub(r"[^a-z0-9]", "", title)


def read_netflix_titles(path):
    movies = []
    with open(path, "r", encoding="iso-8859-1") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",", 2)
            if len(parts) < 3:
                continue
            movies.append((parts[0].strip(), parts[1].strip(), parts[2].strip()))
    return movies


def build_imdb_lookup(path):
    lookup = {}
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        t_i, n_i, y_i, g_i = (header.index(c) for c in ("titleType", "primaryTitle", "startYear", "genres"))
        need = max(t_i, n_i, y_i, g_i)
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) <= need or parts[t_i] not in IMDB_TYPES or parts[g_i] == "\\N":
                continue
            try:
                if int(parts[y_i]) > MAX_IMDB_YEAR:
                    continue
            except ValueError:
                continue
            lookup[f"{normalize_title(parts[n_i])}_{parts[y_i]}"] = parts[g_i]
    return lookup


def match_titles(movies, lookup):
    matched, unmatched = {}, []
    how = Counter()
    for mid, year, title in movies:
        key = normalize_title(title)
        candidates = [("same year", f"{key}_{year}")]
        try:
            y = int(year)
            candidates += [("year + 1", f"{key}_{y + 1}"), ("year - 1", f"{key}_{y - 1}")]
        except ValueError:
            pass
        for label, k in candidates:
            if k in lookup:
                matched[mid] = (year, title, lookup[k])
                how[label] += 1
                break
        else:
            unmatched.append((mid, year, title))
    return matched, unmatched, how


def extract_ratings(netflix_dir, keep_movies, tmp_path):
    """Streams combined_data_*.txt and writes movie,user,rating,yyyymmdd for kept movies."""
    movie_counts, user_counts = Counter(), Counter()
    n = 0
    with open(tmp_path, "w", encoding="utf-8") as out:
        for k in range(1, 5):
            path = os.path.join(netflix_dir, f"combined_data_{k}.txt")
            print(f"  scanning {path}")
            keep = False
            mid = None
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    if line.endswith(":"):
                        mid = line[:-1]
                        keep = mid in keep_movies
                    elif keep:
                        user, rating, date = line.split(",")
                        out.write(f"{mid},{user},{rating},{date.replace('-', '')}\n")
                        movie_counts[mid] += 1
                        user_counts[user] += 1
                        n += 1
    return n, movie_counts, user_counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--netflix-dir", required=True)
    ap.add_argument("--imdb", required=True, help="IMDb title.basics.tsv")
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    report = {}
    t0 = time.time()

    print("1. Reading Netflix titles ...")
    movies = read_netflix_titles(os.path.join(args.netflix_dir, "movie_titles.csv"))
    report["netflix_titles"] = len(movies)

    print("2. Matching titles to IMDb genres ...")
    lookup = build_imdb_lookup(args.imdb)
    matched, unmatched, how = match_titles(movies, lookup)
    report.update(imdb_signatures=len(lookup), titles_matched=len(matched), titles_unmatched=len(unmatched),
                  matched_by=dict(how))
    pd.DataFrame(unmatched, columns=["MovieID", "Year", "Title"]).to_csv(
        os.path.join(args.out, "unmatched_titles.tsv"), sep="\t", index=False)
    print(f"   matched {len(matched):,} of {len(movies):,} titles ({dict(how)})")

    print("3. Extracting ratings of matched movies ...")
    tmp = os.path.join(args.out, "_ratings_matched.tmp.csv")
    n, movie_counts, user_counts = extract_ratings(args.netflix_dir, set(matched), tmp)
    report.update(ratings_of_matched_movies=n, movies_with_ratings=len(movie_counts), users=len(user_counts))
    print(f"   {n:,} ratings, {len(movie_counts):,} movies, {len(user_counts):,} users")

    print(f"4. Dropping movies with < {MIN_RATINGS_PER_MOVIE} and users with < {MIN_RATINGS_PER_USER} ratings ...")
    keep_m = {int(m) for m, c in movie_counts.items() if c >= MIN_RATINGS_PER_MOVIE}
    keep_u = {int(u) for u, c in user_counts.items() if c >= MIN_RATINGS_PER_USER}
    df = pd.read_csv(tmp, header=None, names=["MovieID", "CustomerID", "Rating", "Date"],
                     dtype={"MovieID": np.int16, "CustomerID": np.int32, "Rating": np.int8, "Date": np.int32})
    keep_rows = df["MovieID"].isin(keep_m).to_numpy() & df["CustomerID"].isin(keep_u).to_numpy()
    df = df[keep_rows].reset_index(drop=True)
    report.update(movies_kept=len(keep_m), users_kept=len(keep_u), ratings_kept=len(df),
                  ratings_dropped_by_thresholds=int((~keep_rows).sum()))
    print(f"   kept {len(df):,} ratings, {len(keep_m):,} movies, {len(keep_u):,} users")

    print(f"5. Removing genres with < {MIN_MOVIES_PER_GENRE} movies ...")
    kept_movies = {m: v for m, v in matched.items() if int(m) in keep_m}
    genre_counts = Counter(g.strip() for _, _, gs in kept_movies.values() for g in gs.split(","))
    removed = sorted(g for g, c in genre_counts.items() if c < MIN_MOVIES_PER_GENRE)
    rows, misc = [], 0
    for mid, (year, title, gs) in kept_movies.items():
        kept = [g.strip() for g in gs.split(",") if g.strip() not in removed]
        if not kept:
            kept, misc = ["Miscellaneous"], misc + 1
        rows.append((mid, year, title, ",".join(kept)))
    with open(os.path.join(args.out, "movies_metadata.tsv"), "w", encoding="utf-8") as f:
        f.write("MovieID\tYear\tTitle\tGenres\n")
        for r in rows:
            f.write("\t".join(r) + "\n")
    report.update(imdb_genres_before_pruning=dict(genre_counts.most_common()), genres_removed=removed,
                  movies_moved_to_miscellaneous=misc)
    print(f"   removed {len(removed)} genres; {misc} movies moved to Miscellaneous")

    print("6. Sorting by date and writing ratings.csv ...")
    order = np.argsort(df["Date"].to_numpy(), kind="stable")
    df = df.iloc[order]
    days, codes = np.unique(df["Date"].to_numpy(), return_inverse=True)
    labels = [f"{d // 10000:04d}-{d // 100 % 100:02d}-{d % 100:02d}" for d in days]
    df["Date"] = pd.Categorical.from_codes(codes.ravel(), categories=labels)
    df.to_csv(os.path.join(args.out, "ratings.csv"), index=False, chunksize=2_000_000)
    os.remove(tmp)
    report.update(first_date=labels[0], last_date=labels[-1], minutes=round((time.time() - t0) / 60, 1))

    with open(os.path.join(args.out, "preprocessing_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Done in {report['minutes']} min. Files are in '{args.out}/'.")


if __name__ == "__main__":
    main()
