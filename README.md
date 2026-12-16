# SSU Data Dash: predict Toronto home prices

Start with the case handout, [`handout`](instructions/handout.md), and the judging rubric, [`rubric`](instructions/rubric.md).

Two tracks:
- **Off-market:** value a home with no list price.
- **List-aware:** predict a listed home's sale price, knowing its list price.

Train on 150,000 sales (January 2021 to May 2026). Predict homes that sold June to September 2026.

**Data:** [huggingface.co/datasets/Baliyang/SSU_data_dash](https://huggingface.co/datasets/Baliyang/SSU_data_dash).
All of it is synthetic.

## Project structure

```text
SSU-Data-Dash/
├── run.py                       # Run validation, reporting, prediction and submission checks
├── requirements.txt             # Python dependencies
├── datasets/                    # Historical sales and test homes for both tracks
├── files/
│   ├── data.py                  # Load data and hide fields unavailable at prediction time
│   ├── features.py              # Build property, location, date and description features
│   ├── hedonic.py               # Estimate home values using spatial effects and market trends
│   ├── calibration.py           # Learn corrections from past prediction errors
│   └── models.py                # Assemble the off-market and list-aware models
├── notebooks/
│   ├── 01_eda.ipynb             # Explore housing data
│   └── 02_feature_modelling.ipynb  # Test features and models
├── experiments/                 # Compare ways to use listing descriptions
├── report/report.tex            # Competition report
├── check_submission.py          # Check prediction files against submission requirements
└── submissions/
    ├── submission_off_market.csv
    └── submission_list_aware.csv
```

## Setup

Python 3.10 or newer:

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

The hedonic fit gives less weight to unusually large errors in two refits.
The spatial grids include separate adjustments for homes with lot frontage.

[Calibration](files/calibration.py) covers June 2024 through May 2025 in eight
windows. One fit covers June through September, another covers October, and a
third covers November and December. We refit monthly from January through May.
Each fit uses only sales completed before its window. We train the correction
models once on all 22,755 historical predictions and their actual sale prices.

* Off-market learns the remaining log-price error after subtracting the median
  error within each window and housing segment. It uses no asking prices.
* List-aware combines a sale-to-list model with seasonal sale-to-list ratios.
  In log space, the neural estimate gets 75% weight, a tree correction gets
  12.5% and a size-dependent blend with the independent valuation gets 12.5%.

Each track averages five small PyTorch networks that learn embeddings for
community and property type. The networks run on CPU. Training takes longer
because of the historical fits. Short histories without enough calibration
windows fall back to the hedonic prediction and a fixed list-aware blend.
The historical remarks experiments still use the original boosting models.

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
