# SSU Data Dash: predict Toronto home prices

Start with the case handout, [`handout`](instructions/handout.md), and the judging rubric, [`rubric`](instructions/rubric.md).

Two tracks:
- **Off-market:** value a home with no list price.
- **List-aware:** predict a listed home's sale price, knowing its list price.

Train on 150,000 sales (January 2021 to May 2026). Predict homes that sold June to September 2026.

**Data:** [huggingface.co/datasets/Baliyang/SSU_data_dash](https://huggingface.co/datasets/Baliyang/SSU_data_dash).
All of it is synthetic.

## Setup

Python 3.10 or newer (3.11+ on macOS 27):

```
pip install -r requirements.txt
```

The data downloads itself on first use. No Python? Use the
[Colab notebook](https://colab.research.google.com/github/erwinzhang7/SSU-Data-Dash/blob/main/notebooks/quickstart.ipynb).
Prefer R? See `r/baseline.R`.

## Commands

```
python run.py validate   # test on Dec 2025 to May 2026
python run.py report     # results table and a figure
python run.py predict    # write both submission files
python run.py check      # check them
```

On Windows, use `py` if `python` is not found.

## How the models work

The off-market model in [files/hedonic.py](files/hedonic.py) estimates how much
home attributes, location and market conditions contribute to log price. A ridge
regression shares information across nearby grid points and learns a separate
effect for repeated coordinates. It also uses frequent words and word pairs
from a vocabulary frozen on training sales through May 2023. A small gradient
boosting model learns the remaining errors using [listing features](files/features.py).

Historical sale months define the market index. At prediction time the model
uses the listing date and the training cutoff to choose the forecast month.
It takes the median change over the corresponding months in the prior three
years. Monthly validation uses half that change, while the fixed four-month
forecast uses the full change.

The [list-aware model](files/models.py) combines the original sale-to-list
model (75%) and the off-market valuation (25%) in log space. Both estimates
refer to the same home. The historical remarks experiments still use the
original gradient boosting models for their comparisons.

## Validation

`validate` predicts each month from the sales before it, as in the real test. A random split lets
the model see the future and makes your score look better than it is. Judges compare your
validation error with your hidden-test error.

## Submission

One PDF report (template: `report/report.tex`, 4 pages max) that links to:
1. your video on YouTube, 5 minutes max (unlisted is fine, not private);
2. your GitHub repository (public, or shared with the organizers), holding your code and two files:

```
submissions/submission_off_market.csv    one row per home in test_off_market
submissions/submission_list_aware.csv    one row per home in test_list_aware

ml_num,predicted_price
SYN-0123456,815000
```

`predict` writes both; run `check` before you hand in. Deadline: see the case email.

## Rules

- Outside data only if it covers May 2026 or earlier. List every source with its URL.
- Neighbourhoods, coordinates and streets are synthetic, so map data will not line up.
- No real listing or sales records.
- Do not try to recover the hidden test prices.
