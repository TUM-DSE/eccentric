# Matchmaker evaluation

Extrapolation: the largest distance of every series of distances held out and predicted from the rest; scores on the 714 held-out circuits (4746 decodes). Errors are in decades (|log10 error|). Intervals [q10, q90] conformalized within each fold. Training options: {'parametric': False}.

## Regime (above threshold: best LER > 0.5)

| circuits | above (base rate) | accuracy | recall | precision |
|---|---|---|---|---|
| 714 | 1% | 99% | 40% | 67% |

## Applicability of decoders that refuse circuits (rule from the detector types, else learned)

| decoder | circuits | refused | accuracy | refusals caught | wrongly refused |
|---|---|---|---|---|---|
| gari | 632 | 209 | 100% | 100% | 0% |

## Best LER (circuits whose best decode is measured)

| circuits | median error | p90 error | Spearman | in [q10, q90] |
|---|---|---|---|---|
| 267 | 0.11 | 0.66 | 0.94 | 82% |

## Regret (a decoder's LER over the best measured)

2754 measured decodes: median error 0.07, p90 0.38.

## Time per shot

| decoder | decodes | median error | p90 error | within 3x | Spearman | in [q10, q90] |
|---|---|---|---|---|---|---|
| all | 4372 | 0.12 | 0.37 | 95% | 0.99 | 86% |
| mwpm | 360 | 0.06 | 0.17 | 100% | 0.97 | 94% |
| mwpm_corr | 436 | 0.06 | 0.18 | 100% | 0.98 | 95% |
| mwpf | 11 | 0.33 | 0.55 | 73% | 0.94 | 91% |
| bposd | 493 | 0.13 | 0.40 | 94% | 0.96 | 85% |
| bposd_tuned | 384 | 0.13 | 0.32 | 98% | 0.96 | 80% |
| bplsd | 352 | 0.11 | 0.38 | 95% | 0.96 | 82% |
| belief_find | 353 | 0.12 | 0.36 | 95% | 0.96 | 82% |
| relay_bp | 472 | 0.11 | 0.27 | 98% | 0.99 | 95% |
| tesseract | 648 | 0.19 | 0.57 | 86% | 0.97 | 82% |
| chromobius | 17 | 0.21 | 0.42 | 94% | 0.82 | 100% |
| gari | 423 | 0.18 | 0.40 | 95% | 0.97 | 81% |
| gari_pp | 423 | 0.14 | 0.42 | 93% | 0.95 | 80% |

Timed-out decodes: 23, predicted median above their bound for 4%. Decodes without a prediction (decoder not in the fold's training): 0.

## Decoder choice

On 625 held-out circuits with at least two measured decoders. Good enough: not significantly worse than the best; regret: LER over the best's; time: over the cheapest good-enough decoder's; fallbacks: choices not run on the circuit, scored as BP-OSD.

| policy | good enough | median regret | p90 regret | median time vs cheapest good-enough | geometric mean time | fallbacks |
|---|---|---|---|---|---|---|
| recommend, accurate | 91% | 1.00 | 1.29 | 1.00 | 9.01 | 389 |
| recommend, cheapest | 92% | 1.00 | 1.28 | 1.00 | 4.20 | 358 |
| always bposd | 79% | 1.00 | 1.87 | 2.04 | 32.38 | 368 |
| always tesseract | 91% | 1.00 | 1.29 | 1.00 | 30.93 | 448 |

On the 50 of them on which all of belief_find, bplsd, bposd, relay_bp, tesseract were measured, so that every fixed policy is scored without falling back (a recommendation of another decoder can still fall back):

| policy | good enough | median regret | p90 regret | median time vs cheapest good-enough | geometric mean time | fallbacks |
|---|---|---|---|---|---|---|
| recommend, accurate | 96% | 1.00 | 1.16 | 4.84 | 28.49 | 0 |
| recommend, cheapest | 82% | 1.08 | 1.48 | 1.00 | 2.55 | 1 |
| always bposd | 30% | 1.62 | 2.68 | 10334.45 | 627.45 | 0 |
| always tesseract | 100% | 1.00 | 1.11 | 1821.78 | 567.73 | 0 |

Chosen by recommend, accurate: tesseract 494, mwpm 50, bposd_tuned 34, mwpm_corr 20, chromobius 13, relay_bp 7, gari_pp 6, gari 1.
Chosen by recommend, cheapest: tesseract 401, mwpm 94, relay_bp 34, mwpm_corr 34, bposd_tuned 33, chromobius 21, gari_pp 8.

Measured decodes that `applicable()` rules out, so never recommended: mwpm_corr 61.

## Per held-out code family (worst LER first)

| held out | circuits | above threshold | regime correct | LER median error | LER p90 error | time within 3x | choice good enough (accurate) |
|---|---|---|---|---|---|---|---|
| Toric | 8 | 0% | 100% | 0.44 | 0.81 | 90% | 100% |
| Lattice surgery | 46 | 4% | 98% | 0.34 | 1.02 | 94% | 100% |
| Surface | 191 | 1% | 100% | 0.31 | 0.89 | 97% | 96% |
| Heavy-hex | 153 | 1% | 99% | 0.15 | 0.61 | 92% | 88% |
| XZZX surface | 24 | 0% | 100% | 0.10 | 0.24 | 99% | 81% |
| Concatenated Steane | 14 | 0% | 100% | 0.08 | 0.67 | 94% | 93% |
| Planar honeycomb | 63 | 0% | 98% | 0.07 | 0.28 | 97% | 92% |
| Honeycomb | 15 | 0% | 100% | 0.06 | 0.28 | 100% | 77% |
| Bacon-Shor | 43 | 2% | 98% | 0.05 | 0.31 | 85% | 93% |
| Color | 153 | 0% | 100% | 0.04 | 0.16 | 95% | 87% |
| Repetition | 4 | 0% | 100% | n/a | n/a | 100% | n/a |
