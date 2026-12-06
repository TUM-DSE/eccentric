# Matchmaker evaluation

Extrapolation: the largest 20% of circuits (detectors) held out and predicted from the rest; scores on the 1108 held-out circuits (6889 decodes). Errors are in decades (|log10 error|). Intervals [q10, q90] conformalized within each fold.

## Regime (above threshold: best LER > 0.5)

| circuits | above (base rate) | accuracy | recall | precision |
|---|---|---|---|---|
| 1105 | 23% | 93% | 72% | 99% |

## Applicability of decoders that refuse circuits (rule from the detector types, else learned)

| decoder | circuits | refused | accuracy | refusals caught | wrongly refused |
|---|---|---|---|---|---|
| gari | 911 | 141 | 100% | 100% | 0% |

## Best LER (circuits whose best decode is measured)

| circuits | median error | p90 error | Spearman | in [q10, q90] |
|---|---|---|---|---|
| 491 | 0.25 | 0.67 | 0.92 | 84% |

## Regret (a decoder's LER over the best measured)

4180 measured decodes: median error 0.08, p90 0.40.

## Time per shot

| decoder | decodes | median error | p90 error | within 3x | Spearman | in [q10, q90] |
|---|---|---|---|---|---|---|
| all | 6491 | 0.15 | 0.46 | 91% | 0.98 | 79% |
| mwpm | 244 | 0.08 | 0.23 | 99% | 0.96 | 86% |
| mwpm_corr | 279 | 0.09 | 0.26 | 99% | 0.97 | 80% |
| bposd | 816 | 0.14 | 0.43 | 92% | 0.97 | 81% |
| bposd_tuned | 637 | 0.21 | 0.61 | 81% | 0.95 | 58% |
| bplsd | 626 | 0.14 | 0.44 | 92% | 0.97 | 79% |
| belief_find | 624 | 0.15 | 0.45 | 91% | 0.96 | 79% |
| relay_bp | 875 | 0.15 | 0.38 | 95% | 0.97 | 76% |
| tesseract | 845 | 0.21 | 0.57 | 85% | 0.97 | 81% |
| chromobius | 5 | 0.44 | 0.47 | 100% | 1.00 | 20% |
| gari | 770 | 0.19 | 0.49 | 89% | 0.97 | 86% |
| gari_pp | 770 | 0.13 | 0.36 | 95% | 0.98 | 89% |

Timed-out decodes: 209, predicted median above their bound for 72%. Decodes without a prediction (decoder not in the fold's training): 0.

## Decoder choice

On 866 held-out circuits with at least two measured decoders. Good enough: not significantly worse than the best; regret: LER over the best's; time: over the cheapest good-enough decoder's; fallbacks: choices not run on the circuit, scored as BP-OSD.

| policy | good enough | median regret | p90 regret | median time vs cheapest good-enough | geometric mean time | fallbacks |
|---|---|---|---|---|---|---|
| recommend, accurate | 86% | 1.00 | 1.33 | 1.00 | 2.96 | 456 |
| recommend, cheapest | 84% | 1.00 | 1.36 | 1.00 | 2.59 | 455 |
| always bposd | 80% | 1.00 | 1.87 | 2.43 | 10.20 | 379 |
| always tesseract | 91% | 1.00 | 1.17 | 2.08 | 12.17 | 605 |

On the 154 of them on which all of belief_find, bplsd, bposd, relay_bp, tesseract were measured, so that every fixed policy is scored without falling back (a recommendation of another decoder can still fall back):

| policy | good enough | median regret | p90 regret | median time vs cheapest good-enough | geometric mean time | fallbacks |
|---|---|---|---|---|---|---|
| recommend, accurate | 81% | 1.01 | 1.17 | 1.00 | 1.50 | 6 |
| recommend, cheapest | 75% | 1.01 | 1.29 | 1.00 | 1.03 | 6 |
| always bposd | 58% | 1.04 | 2.74 | 23.82 | 16.52 | 0 |
| always tesseract | 99% | 1.00 | 1.01 | 79.62 | 59.62 | 0 |

Chosen by recommend, accurate: tesseract 558, gari_pp 168, relay_bp 68, mwpm 37, bposd_tuned 17, mwpm_corr 15, gari 2, chromobius 1.
Chosen by recommend, cheapest: tesseract 517, gari_pp 174, relay_bp 63, mwpm 51, bposd_tuned 37, chromobius 11, mwpm_corr 8, gari 5.

Measured decodes that `applicable()` rules out, so never recommended: mwpm_corr 27.

## Per held-out code family (worst LER first)

| held out | circuits | above threshold | regime correct | LER median error | LER p90 error | time within 3x | choice good enough (accurate) |
|---|---|---|---|---|---|---|---|
| Concatenated Steane | 3 | 0% | 100% | 1.39 | 1.39 | 47% | 0% |
| Heavy-hex | 102 | 1% | 99% | 0.57 | 0.99 | 87% | 86% |
| Generalized bicycle | 2 | 100% | 100% | 0.39 | 0.39 | 57% | 100% |
| Color | 29 | 0% | 100% | 0.38 | 1.30 | 94% | 65% |
| Mitten | 3 | 100% | 100% | 0.35 | 0.37 | 79% | 100% |
| Lattice surgery | 57 | 5% | 96% | 0.34 | 0.76 | 92% | 100% |
| Quantum Golay | 3 | 33% | 100% | 0.31 | 0.35 | 100% | 100% |
| Lift-connected surface | 54 | 26% | 94% | 0.30 | 0.45 | 99% | 84% |
| Hyperbolic Floquet | 13 | 69% | 77% | 0.27 | 0.37 | 92% | 100% |
| Balanced product cyclic | 227 | 41% | 86% | 0.25 | 0.51 | 95% | 81% |
| Many-hypercube | 2 | 100% | 100% | 0.25 | 0.25 | 86% | 100% |
| Surface | 109 | 0% | 100% | 0.24 | 0.58 | 95% | 92% |
| Trivariate bicycle | 61 | 15% | 100% | 0.24 | 0.61 | 87% | 94% |
| Bivariate bicycle | 285 | 28% | 91% | 0.20 | 0.70 | 86% | 85% |
| Coprime bivariate bicycle | 55 | 33% | 91% | 0.19 | 0.48 | 91% | 82% |
| Planar honeycomb | 26 | 0% | 100% | 0.17 | 0.29 | 90% | 95% |
| Semi-hyperbolic Floquet | 25 | 28% | 96% | 0.17 | 0.67 | 91% | 62% |
| Hypergraph product | 30 | 53% | 93% | 0.15 | 0.40 | 97% | 84% |
| Honeycomb | 2 | 0% | 100% | 0.04 | 0.07 | 100% | 100% |
| Bacon-Shor | 18 | 6% | 94% | 0.02 | 0.19 | 82% | 100% |
| XZZX surface | 2 | 0% | 100% | n/a | n/a | 100% | 0% |
