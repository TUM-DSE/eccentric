# Matchmaker evaluation

Extrapolation: the largest 20% of circuits (detectors) held out and predicted from the rest; scores on the 1108 held-out circuits (6889 decodes). Errors are in decades (|log10 error|). Intervals [q10, q90] conformalized within each fold. Training options: {'parametric': False}.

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
| 491 | 0.25 | 0.78 | 0.92 | 88% |

## Regret (a decoder's LER over the best measured)

4180 measured decodes: median error 0.08, p90 0.40.

## Time per shot

| decoder | decodes | median error | p90 error | within 3x | Spearman | in [q10, q90] |
|---|---|---|---|---|---|---|
| all | 6491 | 0.21 | 0.63 | 82% | 0.97 | 73% |
| mwpm | 244 | 0.10 | 0.29 | 98% | 0.94 | 90% |
| mwpm_corr | 279 | 0.09 | 0.25 | 98% | 0.96 | 89% |
| bposd | 816 | 0.23 | 0.63 | 81% | 0.95 | 71% |
| bposd_tuned | 637 | 0.25 | 0.77 | 75% | 0.93 | 56% |
| bplsd | 626 | 0.21 | 0.66 | 81% | 0.95 | 68% |
| belief_find | 624 | 0.22 | 0.69 | 81% | 0.95 | 64% |
| relay_bp | 875 | 0.20 | 0.57 | 84% | 0.95 | 74% |
| tesseract | 845 | 0.30 | 0.67 | 73% | 0.96 | 77% |
| chromobius | 5 | 0.08 | 0.24 | 100% | 0.90 | 80% |
| gari | 770 | 0.23 | 0.65 | 79% | 0.96 | 74% |
| gari_pp | 770 | 0.17 | 0.50 | 89% | 0.96 | 80% |

Timed-out decodes: 209, predicted median above their bound for 23%. Decodes without a prediction (decoder not in the fold's training): 0.

## Decoder choice

On 866 held-out circuits with at least two measured decoders. Good enough: not significantly worse than the best; regret: LER over the best's; time: over the cheapest good-enough decoder's; fallbacks: choices not run on the circuit, scored as BP-OSD.

| policy | good enough | median regret | p90 regret | median time vs cheapest good-enough | geometric mean time | fallbacks |
|---|---|---|---|---|---|---|
| recommend, accurate | 87% | 1.00 | 1.28 | 1.00 | 3.55 | 494 |
| recommend, cheapest | 86% | 1.00 | 1.33 | 1.00 | 2.89 | 477 |
| always bposd | 80% | 1.00 | 1.87 | 2.43 | 10.20 | 379 |
| always tesseract | 91% | 1.00 | 1.17 | 2.08 | 12.17 | 605 |

On the 154 of them on which all of belief_find, bplsd, bposd, relay_bp, tesseract were measured, so that every fixed policy is scored without falling back (a recommendation of another decoder can still fall back):

| policy | good enough | median regret | p90 regret | median time vs cheapest good-enough | geometric mean time | fallbacks |
|---|---|---|---|---|---|---|
| recommend, accurate | 86% | 1.00 | 1.14 | 1.00 | 1.97 | 6 |
| recommend, cheapest | 77% | 1.01 | 1.26 | 1.00 | 1.07 | 6 |
| always bposd | 58% | 1.04 | 2.74 | 23.82 | 16.52 | 0 |
| always tesseract | 99% | 1.00 | 1.01 | 79.62 | 59.62 | 0 |

Chosen by recommend, accurate: tesseract 619, gari_pp 165, mwpm 34, relay_bp 20, bposd_tuned 15, mwpm_corr 11, chromobius 1, gari 1.
Chosen by recommend, cheapest: tesseract 570, gari_pp 166, relay_bp 51, mwpm 47, bposd_tuned 18, mwpm_corr 7, gari 4, chromobius 3.

Measured decodes that `applicable()` rules out, so never recommended: mwpm_corr 27.

## Per held-out code family (worst LER first)

| held out | circuits | above threshold | regime correct | LER median error | LER p90 error | time within 3x | choice good enough (accurate) |
|---|---|---|---|---|---|---|---|
| Lattice surgery | 57 | 5% | 96% | 0.65 | 1.38 | 84% | 100% |
| Heavy-hex | 102 | 1% | 99% | 0.45 | 0.91 | 81% | 86% |
| Generalized bicycle | 2 | 100% | 100% | 0.39 | 0.39 | 64% | 100% |
| Coprime bivariate bicycle | 55 | 33% | 91% | 0.36 | 0.58 | 86% | 84% |
| Mitten | 3 | 100% | 100% | 0.35 | 0.37 | 71% | 100% |
| Concatenated Steane | 3 | 0% | 100% | 0.31 | 0.31 | 18% | 100% |
| Lift-connected surface | 54 | 26% | 94% | 0.31 | 0.50 | 92% | 84% |
| Quantum Golay | 3 | 33% | 100% | 0.31 | 0.35 | 100% | 100% |
| Surface | 109 | 0% | 100% | 0.26 | 1.08 | 85% | 92% |
| Hyperbolic Floquet | 13 | 69% | 77% | 0.25 | 0.37 | 92% | 100% |
| Many-hypercube | 2 | 100% | 100% | 0.25 | 0.25 | 93% | 100% |
| Balanced product cyclic | 227 | 41% | 86% | 0.23 | 0.48 | 89% | 87% |
| Color | 29 | 0% | 100% | 0.22 | 0.41 | 74% | 65% |
| Trivariate bicycle | 61 | 15% | 100% | 0.20 | 0.55 | 75% | 92% |
| Bivariate bicycle | 285 | 28% | 91% | 0.20 | 0.74 | 71% | 88% |
| Planar honeycomb | 26 | 0% | 100% | 0.17 | 0.29 | 95% | 95% |
| Semi-hyperbolic Floquet | 25 | 28% | 96% | 0.17 | 0.53 | 89% | 50% |
| Hypergraph product | 30 | 53% | 93% | 0.15 | 0.40 | 88% | 84% |
| Honeycomb | 2 | 0% | 100% | 0.04 | 0.07 | 100% | 100% |
| Bacon-Shor | 18 | 6% | 94% | 0.02 | 0.19 | 75% | 100% |
| XZZX surface | 2 | 0% | 100% | n/a | n/a | 100% | 0% |
