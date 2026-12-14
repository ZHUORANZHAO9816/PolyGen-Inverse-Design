# Does changing the requested target change which polymers pass screening?

The 50k model often generates valid repeat units. To test whether the requested
properties steer it, we score each batch against **all three target pairs**.
This holds the scoring rule fixed while changing the prompt. We also compare
two ways to handle malformed structures at the same sampling budget.

![Cross-target hit rates and structural checks](../results/figures/decoding.png)

## Read down one column

Consider the middle column of the raw sampling panel. The screen requires
predicted Tg between 60 and 100 °C and density between 0.85 and 1.05 g/cm³.
Of 300 draws per input, **19** pass when prompted low, **16** when prompted
middle and **11** when prompted high. The three-draw gap between low and
middle gives little evidence that requesting the middle pair helps. In the low
and high columns the matching prompt has the highest observed rate.

| Requested Tg / density | Strategy | Valid | Missing end token | Predicted joint hits | Distinct novel hits |
| --- | --- | ---: | ---: | ---: | ---: |
| 20 / 0.90 | Raw | 274 | 0 | 102 | 77 |
| 20 / 0.90 | Prefix rules | 272 | 16 | 85 | 63 |
| 20 / 0.90 | One edit | 277 | 0 | 102 | 77 |
| 80 / 0.95 | Raw | 242 | 1 | 16 | 9 |
| 80 / 0.95 | Prefix rules | 250 | 32 | 20 | 13 |
| 80 / 0.95 | One edit | 247 | 1 | 17 | 10 |
| 150 / 1.10 | Raw | 204 | 0 | 40 | 23 |
| 150 / 1.10 | Prefix rules | 207 | 59 | 39 | 20 |
| 150 / 1.10 | One edit | 211 | 0 | 40 | 23 |

Each row includes all 300 draws. The last two columns use the requested
pair for scoring. Novelty excludes canonical structures in the recorded
pretraining, fine-tuning and predictor training references. The final column
counts each qualifying graph once across seeds within a row. Periodic shifts
of the repeat unit can still appear as different graphs.

**Raw sampling remains the default.** Prefix rules increased valid outputs
from 720 to 729 across 900 attempts, but 107 sequences reached the length
limit without an end token and predicted hits fell from 158 to 144. Repair
recovered 15 valid graphs and added one predicted hit. That extra hit is easy
to inspect in the [middle batch](../results/experiments/decoding/middle/candidates.csv).
Compare `raw` and `repair` at seed 42, draw 4 (zero-based). The edited graph
scores 61.8 °C and 1.003 g/cm³. Its Tg is close to the lower screening boundary.

## Design and limitations

- **Generator.** One PI1M 50k conditional checkpoint, training seed 42, CPU
  sampling, temperature 0.85, top-k 20. Each prompt uses 100 draws at each
  of seeds 42, 123 and 2026. Raw and constrained sampling produce 1,800 draws
  in total. Postprocessing the raw draws adds 900 paired records. The seeds
  measure sampling variation for a single trained model.
- **Targets.** The low and middle pairs approximate separate training-set
  quartiles and medians. The high pair is the original project example.
  Among 6,364 training rows, 404 have Tg, 498 have density and only 20
  have both. Marginal quantiles alone cannot establish joint coverage.
  This exploratory grid changes both properties together. A follow-up
  should vary one at a time and use independently trained checkpoints.
- **Prefix rules.** Before top-k sampling, [the mask](../src/polygen/evaluation/constraints.py)
  blocks dots, third endpoints and premature closing parentheses. Stopping
  requires two endpoints and balanced branches and ring labels. The mask
  cannot guarantee valence, connectivity or termination.
- **One edit.** For completed invalid strings, [the repair step](../src/polygen/evaluation/repair.py)
  tries single-token edits to unbalanced parentheses or ring labels. It keeps
  a change only when the enumerated edits yield one distinct valid canonical
  graph. Ambiguous and truncated strings stay unchanged. Property scores
  never influence the edit. The stored graph is canonicalized after editing.
- **Screen.** A valid output ends normally and passes RDKit parsing, connectivity,
  heavy-atom and two degree-one endpoint checks. Both random forest estimates
  must lie within ±20 °C and ±0.10 g/cm³ of the target. Failures and duplicate
  draws stay in the hit-rate denominator. The predictor uses training data
  shared with fine-tuning. Eligibility requires positive validation R².
  Test MAE is **61.8 °C** for Tg (50 labels) and **0.042 g/cm³** for density
  (59 labels). The Tg error exceeds the tolerance. These predictions provide
  a screening signal only. Synthesis and measured properties remain unverified.

## Reproduce the analysis

With Python 3.11, run from the repository root.

```bash
make setup
make decoding-report
```

The second command reads the tracked [experiment files](../results/experiments/decoding).
It checks draw IDs, experiment settings, canonical identities, edits and hit
flags, then rebuilds the [summary](../results/experiments/decoding/summary.csv),
[seed breakdown](../results/experiments/decoding/per_seed.csv),
[cross-target matrix](../results/experiments/decoding/cross_target.csv) and figure.
It uses saved predictions and novelty flags. Recomputing those requires the
original models and training references. RDKit versions can affect canonicalization.
Each batch records software versions and model hashes in its design file.

To sample again with the processed public split and
`checkpoints/real_conditional_50k_best.pt`, run `make decoding`. This refits
the forests under `checkpoints/validation_only` and replaces the decoding
experiment outputs. Starting without the data and weights, first run
`make fetch-data`, `make real-data`, `make pi1m-50k` and
`make real-conditional-50k` in sequence on the configured training device.
See the [project guide](../README.md) for prerequisites. The earlier 15.7%
high-target estimate comes from a separate pretraining-scale comparison on
MPS. Keep it separate from the 40/300 CPU baseline in this experiment.
