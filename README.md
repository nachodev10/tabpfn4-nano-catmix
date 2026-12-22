# Sprout learns what an airline code is

*Advent of TabPFN-4, Door 22: Train Your Own nanoTabPFN*

Sprout, the youngest elf, asked how TabPFN actually *works*. So I trained three tiny TabPFNs on a laptop-class CPU, changed one thing in the data they learn from, and watched what happened.

**The short version:** a nanoTabPFN is only as good as the fake tables it was raised on. The stock fake tables are smooth numbers. Real travel tables are full of *codes*: airline `7`, airport `112`, country `PRT`, room type `C`. I taught a nanoTabPFN with a prior that contains those, and its average AUC on 15 small real tables went from **0.776 to 0.828**, with no real data in training. Then I ran the control I didn't plan for, and it told me my hypothesis was only half right. Read on.

## The one change

The nanoTabPFN course trains on a dump of 300,000 synthetic tables (150 rows, 5 columns, binary label). I keep **the same dump, the same labels, the same model, the same 1,500 steps, the same seed**. Only one function runs on each batch:

```python
# src/catprior.py  (the whole idea, ~10 lines)
for each table, each column:
    with probability 0.5:
        k = random number of levels, 2..15
        cut the column into k quantile bins
        give the bins random integer codes, in random order   # <- no order to lean on
```

A column becomes "category code 3, code 11, code 0..." with the information intact but the ordering destroyed, exactly what `LabelEncoder` hands a model when you feed it `Airline` or `country`.

**Hypothesis:** a prior with unordered category codes will help on tables where columns are codes (airline, airport, hotel country, market segment), and should not hurt smooth numeric tables.

## How I tested it

- 15 small real binary tables, all public: **2 travel** (Hotel Booking Demand, cancellations; Airlines delay, OpenML 1169), 5 mixed (adult, bank-marketing, churn, credit-g, australian), 5 purely categorical (car, kr-vs-kp, nursery, tic-tac-toe, vote), 3 numeric.
- Each model gets 100 training rows and up to 400 test rows, the **5 most informative columns** (the prior has 5), 10 random splits, identical splits for every model. Metric: ROC AUC.
- Categoricals are ordinal-encoded in plain sorted order, the thing a normal pandas pipeline does.
- Baselines: logistic regression (with one-hot), LightGBM, and the real **TabPFN-4 through the Prior Labs API** as the ceiling.

## Results

![AUC by dataset](results/auc_by_dataset.png)

| Mean AUC | stock nano | **CatMix nano** | ordered-bins nano (control) | LogReg | LightGBM | TabPFN-4 (API) |
|:--|--:|--:|--:|--:|--:|--:|
| All 15 tables | 0.776 | **0.828** | 0.832 | 0.839 | 0.818 | 0.852 |
| Categorical (5) | 0.808 | 0.907 | 0.909 | 0.932 | 0.936 | 0.938 |
| Mixed (5) | 0.799 | 0.829 | 0.831 | 0.814 | 0.787 | 0.839 |
| Numeric (3) | 0.767 | 0.795 | 0.812 | 0.812 | 0.775 | 0.822 |
| Travel (2) | 0.654 | 0.674 | 0.671 | 0.709 | 0.667 | 0.716 |

Per-dataset numbers and paired differences with standard errors: [`results/summary.md`](results/summary.md).

- CatMix beats the stock nano on **10 of 15** tables by more than 2 standard errors, loses on **none**, ties on 5 (one of them is `nursery`, already at 1.000).
- The biggest wins are where the columns are codes: `car-evaluation` 0.70 → 0.95, `tic-tac-toe` 0.52 → 0.69, `bank-marketing` 0.77 → 0.84, `airlines-delay` 0.55 → 0.58.
- A 1,500-step nano with CatMix **beats LightGBM overall** and sits about 0.01 behind one-hot logistic regression and 0.025 behind the real TabPFN-4 in this tiny-data regime. Honest caveat: with 100 rows, a well-tuned simple model is hard to beat, and TabPFN-4 still wins on average.
- On the two travel tables the gains are small (+0.02) and every model is far from the real TabPFN-4. A 3-layer, 96-dim model trained for half an hour doesn't know much about airlines yet.

### The control that changed my mind

My hypothesis was "unordered codes help". To check that the *shuffling* was the active ingredient, I trained a fourth model on the same prior but **kept the bins in order** (`binonly`, see `run_ablation.sh`). It scored 0.832, as good as CatMix.

So most of the gain does **not** come from shuffling. It comes from the prior now containing **discretised, lumpy columns** (a few repeated values per column), which the stock smooth prior never shows the model. Real tables are lumpy: ages, counts, ratings, ordinal codes. Shuffling matters only where categories truly have no order. Paired CatMix minus ordered-bins:

- shuffling **helps**: `tic-tac-toe` +0.026, `bank-marketing` +0.034, `hotel-cancel` +0.011 (the travel table with a 178-value `country` column);
- shuffling **costs**: `blood-transfusion` -0.024, `heart-statlog` -0.022, `car-evaluation` -0.021, `credit-g` -0.019, `kr-vs-kp` -0.015 (columns in those tables are actually ordered, or binary, and the model learned to distrust order).

My takeaway for Sprout: **the prior is the curriculum.** Whatever the fake tables never contain, the model never learns, and one cheap change to the curriculum moved a tiny model 5 AUC points. A better prior would mix ordered and unordered codes, and the model would need a way to *know* which is which (real TabPFN gets a categorical-column flag for exactly this reason). That is the next experiment.

## Reproduce it

```bash
pip install -r requirements.txt
bash run_all.sh           # downloads the prior dump (1 GB), trains 3 models, evaluates, plots
```

- Runtime I measured: **~1.4 s/step on 2 CPU cores, about 35 minutes per model** (1,500 steps, batch 32). Three models ≈ 2 hours on CPU; far less with a GPU or Apple MPS. Training resumes from checkpoints if interrupted.
- Evaluation takes a few minutes. The TabPFN-4 reference row needs a free Prior Labs token in `TABPFN_TOKEN` (about 150 tiny calls); without it that row is skipped.
- Trained weights (4 MB in total, torch state dicts for the model in `src/nano_model.py`): [`weights/`](weights/).

## What's in here

| Path | What |
|:--|:--|
| `src/catprior.py` | the one change |
| `src/train_nano.py` | resumable training loop (stock loss/optimizer from the course) |
| `src/nano_model.py`, `src/nano_train.py` | unmodified nanoTabPFN ([automl/nanoTabPFN](https://github.com/automl/nanoTabPFN), Apache 2.0) |
| `src/datasets.py`, `src/splits.py` | the 15 tables and the identical splits |
| `src/eval_nano.py`, `src/eval_baselines.py`, `src/analyze.py` | evaluation, baselines, tables and plots |
| `results/` | raw per-seed scores, summary, plots |

## Limits, stated plainly

- One training run per variant (seed 0). The 10 seeds vary the *evaluation* splits, not the training run, so run-to-run training noise isn't captured.
- 15 tables, 100 training rows, 5 columns, binary labels only: that is what a 150×5 nanoTabPFN can take. Results say nothing about big tables.
- The stock nano also differs from CatMix in sample-level statistics (lumpiness), as the control shows; "codes" is not the only story.
- Feature selection (top-5 by mutual information) is the same for every model, done once per table on up to 2,000 rows.

Apache 2.0. Built with the nanoTabPFN code and prior dump from the AutoML Freiburg team.
