# Can Bandits Give Back?

Code for the paper *"Can Bandits Give Back? Evaluation of a purely Multi-Armed Bandit-based Recommender System for Movie Genre Recommendations"* by Rushil Raj Mehta.

The code tests ε-greedy and UCB1 bandit algorithms that recommend movie genres, along with a random-genre baseline and a popularity baseline. It uses offline replay on a time-sorted version of the Netflix Prize dataset, with genre labels from IMDb.

## Files

| File | What it does |
|---|---|
| `preprocess.py` | Builds the dataset used in the paper (`ratings.csv` and `movies_metadata.tsv`) from the raw Netflix Prize and IMDb files: matches titles to IMDb genres, filters movies, users and genres, and sorts ratings by date. |
| `run_bandits.py` | Runs all 48 simulations in the paper: the cold-start runs, the baselines, the warm-start vs cold-start comparison, repeated seeds, the ε and c sweeps, and the confidence intervals. |
| `make_figures.py` | Makes every figure and results table in the paper from the output of `run_bandits.py`. |
| `requirements.txt` | The Python packages needed. |

## Data (not included)

The data is not included in this repository because of its size and licensing. To reproduce the results, download:

1. **Netflix Prize data**: `movie_titles.csv` and `combined_data_1.txt` to `combined_data_4.txt` (available on Kaggle as "Netflix Prize data").
2. **IMDb title.basics.tsv**, from the IMDb non-commercial datasets (https://developer.imdb.com/non-commercial-datasets/).

## How to run

Use Python 3.10 or newer. Numba needs Python 3.10–3.13.

```
pip install -r requirements.txt

# 1. build the dataset (about 10-15 minutes, needs about 4 GB of RAM)
python preprocess.py --netflix-dir path/to/netflix --imdb path/to/title.basics.tsv --out data

# 2. run every simulation (about 10-30 minutes)
python run_bandits.py --ratings data/ratings.csv --metadata data/movies_metadata.tsv --out results

# 3. make the figures and tables
python make_figures.py --results results --out figures
```

The settings used in the paper (ε = 0.25, c = 1.5, the 5-rating threshold for ε-greedy, 25% pretraining, 5 seeds, and the sweep values) are listed at the top of `run_bandits.py`.

## Outputs

- `results/summary.json`: every run's metrics, the confidence intervals and the paired comparisons
- `results/summary_across_seeds.csv`: the main results averaged over seeds
- `results/timeseries/`, `results/by_user_round/`: data behind the figures
- `figures/fig01`–`fig11`: Figures 1–11 in the paper
- `figures/tables.md`: Tables 2–4 in the paper
