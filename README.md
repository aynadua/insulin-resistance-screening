# Insulin Resistance Screening (NHANES)

> **Note:** research / methods project on public survey data. **Not a medical device.** Don't use it for clinical decisions.

Can we flag insulin resistance **without** ordering a fasting insulin test, using only the things already in a typical patient's chart?

This repo tries to answer that with real NHANES data (2013–2018). A gradient boosting model on age, body measurements, lipids, fasting glucose, HbA1c, blood pressure and ALT gets:

| | AUROC |
|---|---:|
| **This model** | **0.869** |
| Waist circumference alone | 0.806 |
| TyG index | 0.744 |

It also holds up when tested on a survey wave it never trained on.

![AUROC](reports/auroc.png)

---

## Contents

1. [Background](#1-background)
2. [Results](#2-results)
3. [Survey design details](#3-survey-design-details)
4. [Cohort](#4-cohort)
5. [Choosing a HOMA-IR cut-off](#5-choosing-a-homa-ir-cut-off)
6. [How to run](#6-how-to-run)
7. [Limitations](#7-limitations)

---

## 1. Background

Insulin resistance shows up years before type 2 diabetes, and that's the window where lifestyle changes work best. The gold-standard measurement (the hyperinsulinaemic-euglycaemic clamp) takes two IV lines and several hours, so it's basically research-only.

In practice doctors use HOMA-IR:

```
HOMA-IR = fasting insulin (uU/mL) × fasting glucose (mg/dL) / 405
```

That still needs a fasting insulin assay, which is expensive, isn't standardised across labs, and rarely gets ordered. So the question here is how well we can estimate it without insulin.

**Insulin is never used as an input.** The label is computed from insulin, so feeding it in would just mean re-deriving a formula and getting a perfect (useless) score. There's a test that fails if insulin ever reaches the feature matrix.

## 2. Results

**Setup:** NHANES 2013–14, 2015–16 and 2017–18 pooled, 5,750 adults. Label is HOMA-IR ≥ 2.5 (survey-weighted prevalence 42.7%). 5-fold CV, and every metric is survey-weighted.

| Model | AUROC | Sens @ 90% spec | Spec @ 90% sens | Brier |
|---|---:|---:|---:|---:|
| **Gradient boosting (no insulin)** | **0.869** | **0.631** | **0.621** | **0.146** |
| Waist circumference alone | 0.806 | 0.477 | 0.475 | - |
| BMI alone | 0.803 | 0.471 | 0.465 | - |
| TyG index | 0.744 | 0.351 | 0.373 | - |
| Fasting glucose alone | 0.743 | 0.362 | 0.349 | - |
| TG/HDL ratio | 0.737 | 0.331 | 0.381 | - |

**Is the gap real?** Paired bootstrap, 1,000 resamples:

| Comparison | Δ AUROC | 95% CI | P(better) |
|---|---:|---|---:|
| model vs waist | +0.062 | [+0.051, +0.073] | 1.000 |
| model vs BMI | +0.066 | [+0.055, +0.077] | 1.000 |
| model vs TyG | +0.125 | [+0.109, +0.141] | 1.000 |

I left accuracy out on purpose. With 42.7% prevalence, predicting "no" for everyone already gets 57%, which tells you nothing.

### Key takeaways

- **A tape measure beats TyG** (0.806 vs 0.744). The literature finds the same thing. So the model needs to beat waist circumference, not a weak index, to be worth anything.
- **The gain shows up mainly as sensitivity.** 0.06 AUROC over waist sounds small, but at 90% specificity it means catching **63% instead of 48%** of resistant patients.
- **It generalises across survey waves.** Train on two cycles and test on the third:

| Tested on | n | Model | Waist | TyG |
|---|---:|---:|---:|---:|
| 2013-2014 | 2,105 | 0.875 | 0.806 | 0.745 |
| 2015-2016 | 1,785 | 0.876 | 0.821 | 0.753 |
| 2017-2018 | 1,860 | 0.861 | 0.792 | 0.732 |
| **mean** | | **0.871** | 0.806 | 0.744 |

### Calibration

Predicted risk lines up well with observed risk (max gap 0.042):

| Predicted | 0.03 | 0.11 | 0.30 | 0.62 | 0.87 | 0.95 |
|---|---:|---:|---:|---:|---:|---:|
| **Observed** | 0.03 | 0.14 | 0.33 | 0.58 | 0.85 | 0.94 |

![calibration](reports/calibration.png)

### Decision curve (net benefit, higher is better)

| Threshold | Model | Treat everyone | Treat nobody |
|---:|---:|---:|---:|
| 0.20 | 0.330 | 0.284 | 0 |
| 0.30 | 0.294 | 0.182 | 0 |
| 0.40 | 0.252 | 0.046 | 0 |
| 0.50 | 0.215 | -0.145 | 0 |

The model beats both defaults at every threshold, and the margin grows as the threshold goes up.

## 3. Survey design details

NHANES is a stratified, multistage sample, not a simple random one. Three details made a real difference:

**a) The fasting subsample has its own weight.** Glucose, insulin and triglycerides are only measured in the morning fasting group (about a third of people), which uses `WTSAF2YR`. Using the general exam weight `WTMEC2YR` is a common mistake. In this data the weighted vs unweighted prevalence is 42.7% vs 44.8%.

**b) Pooled cycles need rescaled weights.** CDC's rule for combining k two-year cycles is to divide each weight by k. If you skip that, the implied population comes out 3× too big.

**c) Design variables affect standard errors.** `SDMVPSU` and `SDMVSTRA` encode clustering and stratification. People from the same cluster are similar, so naive SEs come out too small.

**d) The insulin assay changed.** NHANES used a Roche Elecsys 2010 up to 2011–12 and a Tosoh AIA-900 from 2013–14. CDC's crossover study (237 specimens) found the Roche mean 11.3% higher (16.01 vs 14.39 uU/mL). Mixing the two without CDC's conversion quietly shifts every HOMA-IR value, so the loader refuses to do it:

```python
>>> load_cycles(("2011-2012", "2017-2018"))
AssayMismatchError: cycles ['2011-2012', '2017-2018'] span insulin assays
['Roche Elecsys 2010', 'Tosoh AIA-900']. CDC's crossover study found the Roche
mean 11.3% above Tosoh (16.01 vs 14.39 uU/mL), so pooling without applying
CDC's conversion biases HOMA-IR and every other insulin-derived value.
```

## 4. Cohort

```
   29400  pooled NHANES participants
    8832  fasting subsample with glucose and insulin  (-20568)
    7308  adults 20+                                  (-1524)
    7237  not pregnant                                (-71)
    6171  no diagnosed diabetes                       (-1066)
    6168  not taking insulin                          (-3)
    5750  complete on required measurements           (-418)
```

Why these exclusions:

- **Pregnancy** causes physiological insulin resistance, which isn't the same thing as the pathological kind.
- **Diagnosed diabetes:** they don't need screening.
- **Insulin users:** their fasting insulin reflects the last injection, so HOMA-IR is meaningless for them.

## 5. Choosing a HOMA-IR cut-off

There's no universal cut-off. Published values range from about 2.0 to 3.8 depending on the population:

| Threshold | Weighted prevalence | Derived in |
|---:|---:|---|
| 2.50 | 42.7% | general adult convention |
| 2.73 | 38.2% | US adults, NHANES III non-diabetic |
| 3.80 | 23.4% | European adults, upper quartile |

So the same people are 43% or 23% "resistant" depending on which paper you follow. Thresholds are stored with their source population, and the headline one is a parameter.

![HOMA-IR distribution](reports/homa_distribution.png)

## 6. How to run

```bash
pip install -e ".[dev]"
make all
```

This downloads the three NHANES cycles (~40 MB), builds the cohort, runs CV + temporal evaluation + bootstrap, fits the final model and writes `reports/`. It takes a few minutes on a CPU.

```bash
irisk cohort      # participant flow + weighted prevalence
irisk evaluate    # full comparison table
pytest            # 40 tests
```

```
src/irisk/
  indices.py   HOMA-IR, QUICKI, TyG, TG/HDL (explicit units)
  nhanes.py    download, pooling, weight rescaling, assay guard
  cohort.py    exclusions with counted participant flow
  model.py     gradient boosting + clinical index baselines
  evaluate.py  weighted AUROC, operating points, calibration, net benefit
  plots.py     figures
  cli.py       `irisk <stage>`
tests/         40 tests, incl. the insulin-leakage guard
```

## 7. Limitations

- **Cross-sectional data.** NHANES measures everything in one visit, so this estimates *current* insulin resistance. It can't predict who will *become* resistant. That needs longitudinal data.
- **The label is a proxy of a proxy.** HOMA-IR correlates around 0.6–0.8 with the clamp, so the best this can do is agree with HOMA-IR.
- **US population only.** At a given BMI, insulin resistance varies a lot by ancestry. It's notably higher in South Asians at lower BMI. Applied in Pakistan, this model would probably under-detect, so subgroup checks would come first.
- **Fasting glucose is in both the features and the label.** That inflates performance somewhat. I think it's defensible because glucose is routinely available and insulin is the expensive part we're trying to avoid, but keep it in mind.
- **No external validation yet.** Everything here is NHANES.

## References

- Matthews et al., *Homeostasis model assessment*, Diabetologia, 1985.
- Katz et al., *QUICKI*, J Clin Endocrinol Metab, 2000.
- Simental-Mendia et al., *The product of fasting glucose and triglycerides*, Metab Syndr Relat Disord, 2008.
- Vickers & Elkin, *Decision curve analysis*, Med Decis Making, 2006.
- CDC, *NHANES analytic guidelines* and the INS component documentation.

License: MIT
