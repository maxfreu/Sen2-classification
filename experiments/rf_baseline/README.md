# Random forest baseline

A self-contained side experiment: how far does a classical random forest get on the S2GNFI
tree species task, compared to the GRU of `output/final_cross_validation_GRU/cross_val=0`?

A random forest cannot digest irregular time series, so the pixel time series are first
interpolated onto a regular monthly grid. One sample is then one pixel in one calendar year,
described by 12 monthly values for each of the 10 bands, i.e. 120 features.

## Pipeline

```bash
pixi run python -m experiments.rf_baseline.test_rbf              # ~2s,  interpolator self-tests
pixi run python -m experiments.rf_baseline.build_monthly_dataset # ~2min, writes the parquet
pixi run python -m experiments.rf_baseline.train_rf              # fits and evaluates one fold
pixi run python -m experiments.rf_baseline.compare_to_gru        # side by side with the GRU

pixi run python -m experiments.rf_baseline.cross_validate        # ~12min, all five folds
pixi run python -m experiments.rf_baseline.make_confusion_tex --check   # validate the layout
pixi run python -m experiments.rf_baseline.make_confusion_tex          # write the LaTeX tables
```

`build_monthly_dataset.py --smoke` runs the same pipeline on 1/512 of the tracts and prints
diagnostics (NaN share per month, band means, NDVI curves of a beech and a spruce pixel)
instead of writing anything.

## Interpolation

`rbf.py` implements the radial basis function interpolation of the FORCE toolbox: an ensemble
of Gaussian kernels of different widths (sigma 8, 16 and 32 days, cutoff 0.995, so windows of
±14, ±34 and ±75 days) is evaluated at each target date, and the kernels are combined weighted
by how much data each of them saw. Wide kernels therefore carry the estimate where
observations are sparse, narrow ones dominate where the series is dense. Target dates without
a single observation in any window stay NaN.

The implementation was checked against FORCE's own
[`interpolate-hl.c`](https://github.com/davidfrantz/force/blob/main/src/modules/higher-level/interpolate-hl.c):
sigma enters the Gaussian directly as a standard deviation — the docs describe it as a
full-width-at-half-maximum, but the code does not convert — and cutoff handling, `max_w`
normalisation and kernel combination all match.

It is written from the algorithm, not ported from `extract_sentinel_pixels/rbf_interp.jl`:
that sketch was never run and allocates its accumulators outside the loop over target dates
without resetting them, so weights leak from each target date into all following ones. FORCE
itself resets them (`sum_yw[k] = sum_w[k] = 0.0` inside the loop over interpolation dates), so
this is an artefact of the port, not of the original. On a noisy annual sine ranging from 787
to 5119 it costs up to 2691 in absolute value, and the tail of the series flattens towards the
running mean instead of following the season.

`test_rbf.py` checks the implementation against a slow reference version, against the
analytically predicted damping of a sinusoid, and on the degenerate cases (empty series,
single observation, observation exactly at the cutoff distance). `check_against_julia.py`
additionally runs `rbf_reference.jl` — the Julia code with that one line moved into the loop —
on the same input and confirms both agree to float32 rounding (3.7e-4 on values around 3000).
It needs Julia on the PATH and skips itself otherwise.

Interpolation runs over each pixel's full 2015–2022 series, so a January value may draw on
observations from the previous December. Whole pixels are interpolated in parallel with numba;
the 67 M observations of the full dataset take about 8 seconds.

## Results

### Cross validated, all five folds

`confmat_s2gnfi_all_stands_boosting.tex` and `confmat_s2gnfi_pure_stands_boosting.tex` are the
gradient boosting counterparts of the two GRU tables, produced by `cross_validate.py` followed
by `make_confusion_tex.py` and using the same tract splits, layout and conventions.

|                      |    GRU | gradient boosting |
|----------------------|-------:|------------------:|
| all stands, accuracy | 75.8 ± 0.3 |    69.8 ± 0.3 |
| pure stands, accuracy | 96.5 ± 0.3 |   93.4 ± 0.1 |

Both tables cover the same evaluation set as the GRU's — the fold totals reproduce its 395,169
all-stand and 149,240 pure-stand samples exactly, minus the 470 respectively 187 pixel-years
that the valid-month filter removes (0.1%).

`make_confusion_tex.py --check` regenerates the GRU all-stands table from
`output/final_cross_validation_GRU` and asserts it is byte-identical to the checked-in example,
which is how the table conventions were established: counts summed over folds with predictions
in rows, percentages computed from that summed matrix, user's and producer's accuracy carrying
the sample standard deviation across folds, and the F1 uncertainty propagated from those two.

### Single fold, with the random forest for comparison

Validation year 2022, all plots, 13 classes, fold `cross_val=0`. The GRU column is its stored
2022 confusion matrix with `OC` folded into `SP`; both cover the same 78.4k pixel-years (the
forest loses 63 to the valid-month filter).

|                     |    GRU | random forest | gradient boosting |
|---------------------|-------:|--------------:|------------------:|
| accuracy            | 0.7589 |        0.6734 |            0.6956 |
| accuracy without BG | 0.7136 |        0.6095 |            0.6386 |
| macro F1            | 0.5887 |        0.3723 |            0.4513 |
| weighted F1         | 0.7489 |        0.6319 |            0.6700 |
| fit time            |      — |        13 min |             2 min |

Monthly features cost roughly 9 accuracy points and 22 points of macro F1 against the GRU on
the same observations. Gradient boosting recovers part of that, so the gap is a property of
the representation rather than of random forests specifically. It falls hardest on the rare
classes: `ASH` and `MA` collapse to zero F1 in the forest, and `BI`, `FIR` and `OD` keep some
precision but almost no recall, while the abundant `BG`, `PI`, `BE` and `SP` stay within a few
points of the GRU.

On pure plots the forest reaches 0.9232 accuracy (0.8760 excluding background, macro F1
0.5272), but note that 13,583 of those 29,246 plots are non-forest background, so the headline
number is not comparable to the all-plot one. The GRU run stored no pure-plot confusion
matrix, so there is no GRU reference for that subset.

## Differences to the GRU run

Same source observations, same tract-level train/validation split (read straight out of the
GRU run's `config.yaml`), same species grouping, with these deviations:

- **13 classes instead of 14.** `OC` (other conifer) holds too few samples and is folded into
  `SP`.
- **Evaluation on 2022 only**, reporting accuracy, precision, recall and F1 for all plots and
  for pure plots separately. The GRU run also scored 2018 and 2020 and two external datasets.
- **Implausible reflectances are dropped** (any band outside `[-1000, 16000]`, 0.32% of the
  quality-filtered observations). The GRU ran with `eliminate_nodata=False` and passed them
  through; the interpolation would smear such a value across a whole window.
- **Pixel-years with fewer than 10 of 12 interpolable months are dropped.** This costs 13% of
  all pixel-years, but only 0.12% of the 2022 ones, since the gaps sit in 2015 and 2016.
- The GRU drew one random year per pixel per epoch, the forest trains on every pixel-year, so
  pixels observed over more years carry more weight.
