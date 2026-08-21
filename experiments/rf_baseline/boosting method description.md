# Methods note: classical baseline

Draft wording for the methods section, plus the numbers to quote. Reviewer-requested side
experiment, meant to occupy a short paragraph, not a section.

## Suggested text

To place the recurrent model in context, we trained a classical tree-based classifier on the
same data. Such classifiers cannot process irregularly sampled time series, so the Sentinel-2
pixel series were first resampled onto a regular monthly grid using the radial basis function
interpolation of the FORCE toolbox (Frantz 2019). An ensemble of Gaussian kernels with
standard deviations of 8, 16 and 32 days was truncated at a cutoff of 0.995, giving windows of
±14, ±34 and ±75 days, and the kernels were combined at each target date weighted by the
amount of data each of them covered. Each pixel's full 2015–2022 series was interpolated onto
the 15th of every month; target dates with no observation within any window were left missing.

Observation filtering followed the main experiment: the same quality mask, removal of
observations after a recorded stand disturbance, and exclusion of plots disturbed before the
image period. In addition, observations with implausible reflectance in any band (outside
−1000 to 16000, 0.3% of the quality-filtered observations) were removed, since the
interpolation would otherwise spread them across neighbouring months. One sample is one pixel
in one calendar year, described by twelve monthly values in each of the ten bands (120
features). Pixel-years with fewer than ten interpolable months were discarded, which removes
13% of all pixel-years but only 0.1% of the 2022 evaluation data, as the gaps fall in 2015 and
2016. Training used every pixel-year of the training plots with more than twelve clear
observations in that year, about 1.8 million samples per fold. We used the same thirteen
species classes as the main experiment, merging the small "other conifer" class into spruce.

As classifier we used histogram-based gradient boosting (scikit-learn 1.8; 500 boosting
rounds, learning rate 0.1, early stopping), which handles the remaining missing months
natively. The five cross-validation folds, grouped by inventory tract, are those of the
recurrent model, and evaluation is restricted to 2022, separately for all stands and for pure
stands. Confusion matrices are summed over the five folds; the reported accuracies are
computed from the summed matrix, and the uncertainties are the standard deviation across
folds, with the F1 uncertainty propagated from user's and producer's accuracy.

## Numbers to quote

| | recurrent model | gradient boosting |
|---|---:|---:|
| all stands, overall accuracy | 75.8 ± 0.3 | 69.8 ± 0.3 |
| pure stands, overall accuracy | 96.5 ± 0.3 | 93.4 ± 0.1 |
| all stands, tree classes only | 71.3 ± 0.4 | 64.1 ± 0.4 |
| pure stands, tree classes only | 95.7 ± 0.4 | 90.5 ± 0.3 |

The last two rows drop the samples whose reference is background, but keep background as a
possible prediction, so a tree classified as background still counts as an error. They cover
326,280 and 80,351 reference pixel-years. Background is a third of the validation data and
easy to separate, so it lifts the overall figures; the tree-only rows are the more honest
comparison of species discrimination. The gap between the two models widens slightly there,
from 6.0 to 7.2 points on all stands and from 3.1 to 5.2 on pure stands.

Evaluation set: 394,699 pixel-years over the five folds for all stands and 149,053 for pure
stands, against 395,169 and 149,240 for the recurrent model — the difference is the
valid-month filter.

Worth a sentence if there is room: the loss is concentrated in the rare classes, which the
boosting model largely absorbs into the abundant ones. Ash, maple and birch fall to F1 of 7,
7 and 16 (from 33, 25 and 36), while background, pine, beech and spruce stay within 3 to 6
points of the recurrent model. Douglas fir loses 17 points, almost entirely through recall
(42.4 against 66.0), with 45% of it classified as spruce or pine.

## Deviations from the main protocol, if asked

- Evaluation on 2022 only, not on 2018, 2020 and 2022; no TreeSat or Exploratories.
- The two additional filters described above (implausible reflectance, minimum valid months).
- The recurrent model draws one random year per pixel and epoch, the boosting model sees every
  pixel-year, so pixels observed over more years carry more weight.

## Code

`experiments/rf_baseline/`: `rbf.py` (interpolation), `build_monthly_dataset.py` (monthly
dataset), `cross_validate.py` (the five folds), `make_confusion_tex.py` (the tables). The
interpolation was checked against FORCE's `interpolate-hl.c` and against a corrected version of
`extract_sentinel_pixels/rbf_interp.jl`; `make_confusion_tex.py --check` reproduces the
recurrent model's table from its stored fold matrices to verify the table conventions. See
`README.md` for details.
