# Matchmaker evaluation

Extrapolation: every logical operation (surgery measurements, transversal CNOT, lattice surgery) held out, predicted from the memory experiments; scores on the 580 held-out circuits (2228 decodes). Errors are in decades (|log10 error|). Intervals [q10, q90] conformalized within each fold.

## Regime (above threshold: best LER > 0.5)

| circuits | above (base rate) | accuracy | recall | precision |
|---|---|---|---|---|
| 577 | 10% | 96% | 63% | 92% |

## Best LER (circuits whose best decode is measured)

| circuits | median error | p90 error | Spearman | in [q10, q90] |
|---|---|---|---|---|
| 436 | 0.21 | 0.74 | 0.94 | 68% |

## Regret (a decoder's LER over the best measured)

1587 measured decodes: median error 0.04, p90 0.22.

## Time per shot

| decoder | decodes | median error | p90 error | within 3x | Spearman | in [q10, q90] |
|---|---|---|---|---|---|---|
| all | 2061 | 0.12 | 0.41 | 93% | 0.99 | 82% |
| mwpm | 218 | 0.07 | 0.17 | 100% | 0.99 | 92% |
| mwpm_corr | 238 | 0.06 | 0.15 | 100% | 0.99 | 91% |
| bposd | 547 | 0.14 | 0.47 | 90% | 0.98 | 79% |
| relay_bp | 577 | 0.13 | 0.36 | 96% | 0.99 | 81% |
| tesseract | 481 | 0.19 | 0.58 | 85% | 0.99 | 79% |

Timed-out decodes: 135, predicted median above their bound for 84%. Decodes without a prediction (decoder not in the fold's training): 0.

## Decoder choice

On 451 held-out circuits with at least two measured decoders. Good enough: not significantly worse than the best; regret: LER over the best's; time: over the cheapest good-enough decoder's; fallbacks: choices not run on the circuit, scored as BP-OSD.

| policy | good enough | median regret | p90 regret | median time vs cheapest good-enough | geometric mean time | fallbacks |
|---|---|---|---|---|---|---|
| recommend, accurate | 86% | 1.00 | 1.61 | 4.42 | 10.22 | 161 |
| recommend, cheapest | 82% | 1.00 | 1.71 | 2.76 | 4.97 | 172 |
| always bposd | 53% | 1.34 | 2.76 | 11.36 | 43.43 | 22 |
| always tesseract | 91% | 1.00 | 1.26 | 6.62 | 24.09 | 122 |

On the 0 of them on which all of belief_find, bplsd, bposd, relay_bp, tesseract were measured, so that every fixed policy is scored without falling back (a recommendation of another decoder can still fall back):

| policy | good enough | median regret | p90 regret | median time vs cheapest good-enough | geometric mean time | fallbacks |
|---|---|---|---|---|---|---|

Chosen by recommend, accurate: tesseract 291, bposd_tuned 69, relay_bp 28, mwpm 22, mwpm_corr 22, gari_pp 18, gari 1.
Chosen by recommend, cheapest: tesseract 234, bposd_tuned 74, mwpm 44, mwpm_corr 39, relay_bp 30, gari_pp 25, mwpf 4, gari 1.

Measured decodes that `applicable()` rules out, so never recommended: mwpm_corr 15.

## Per held-out operation (worst LER first)

| held out | circuits | above threshold | regime correct | LER median error | LER p90 error | time within 3x | choice good enough (accurate) |
|---|---|---|---|---|---|---|---|
| measure_x | 77 | 4% | 96% | 0.57 | 0.98 | 83% | 75% |
| measure_z | 77 | 7% | 93% | 0.46 | 1.04 | 89% | 74% |
| ls_cnot | 42 | 12% | 93% | 0.34 | 0.74 | 100% | 100% |
| transversal_cnot | 75 | 35% | 93% | 0.26 | 0.63 | 89% | 82% |
| joint_xx | 71 | 6% | 94% | 0.25 | 0.62 | 90% | 90% |
| joint_zz | 66 | 2% | 98% | 0.25 | 0.69 | 93% | 83% |
| ls_merge | 46 | 0% | 100% | 0.20 | 0.58 | 99% | 98% |
| ls_memory | 48 | 0% | 100% | 0.13 | 0.35 | 99% | 95% |
| memory_ec | 78 | 17% | 96% | 0.04 | 0.21 | 94% | 89% |
