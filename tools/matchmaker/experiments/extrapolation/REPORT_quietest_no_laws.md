# Matchmaker evaluation

Extrapolation: the quietest 20% of circuits (error mass per detector) held out and predicted from the rest; scores on the 1125 held-out circuits (7169 decodes). Errors are in decades (|log10 error|). Intervals [q10, q90] conformalized within each fold. Training options: {'parametric': False}.

## Regime (above threshold: best LER > 0.5)

| circuits | above (base rate) | accuracy | recall | precision |
|---|---|---|---|---|
| 1125 | 0% | 100% | 0% | 0% |

## Applicability of decoders that refuse circuits (rule from the detector types, else learned)

| decoder | circuits | refused | accuracy | refusals caught | wrongly refused |
|---|---|---|---|---|---|
| gari | 991 | 154 | 100% | 100% | 0% |

## Best LER (circuits whose best decode is measured)

| circuits | median error | p90 error | Spearman | in [q10, q90] |
|---|---|---|---|---|
| 507 | 0.39 | 1.30 | 0.64 | 50% |

## Regret (a decoder's LER over the best measured)

3664 measured decodes: median error 0.10, p90 0.54.

## Time per shot

| decoder | decodes | median error | p90 error | within 3x | Spearman | in [q10, q90] |
|---|---|---|---|---|---|---|
| all | 6971 | 0.18 | 0.72 | 82% | 0.97 | 77% |
| mwpm | 439 | 0.12 | 0.34 | 98% | 0.99 | 72% |
| mwpm_corr | 455 | 0.09 | 0.26 | 99% | 0.99 | 86% |
| mwpf | 11 | 0.34 | 0.51 | 73% | 0.89 | 45% |
| bposd | 733 | 0.39 | 1.19 | 57% | 0.94 | 60% |
| bposd_tuned | 624 | 0.22 | 0.70 | 80% | 0.97 | 59% |
| bplsd | 580 | 0.33 | 1.09 | 64% | 0.93 | 65% |
| belief_find | 585 | 0.31 | 0.99 | 66% | 0.93 | 63% |
| relay_bp | 797 | 0.12 | 0.30 | 97% | 0.98 | 86% |
| tesseract | 1023 | 0.28 | 0.79 | 68% | 0.95 | 75% |
| chromobius | 50 | 0.18 | 0.40 | 94% | 0.97 | 78% |
| gari | 837 | 0.13 | 0.34 | 97% | 0.98 | 95% |
| gari_pp | 837 | 0.18 | 0.41 | 94% | 0.97 | 94% |

Timed-out decodes: 2, predicted median above their bound for 0%. Decodes without a prediction (decoder not in the fold's training): 0.

## Decoder choice

On 730 held-out circuits with at least two measured decoders. Good enough: not significantly worse than the best; regret: LER over the best's; time: over the cheapest good-enough decoder's; fallbacks: choices not run on the circuit, scored as BP-OSD.

| policy | good enough | median regret | p90 regret | median time vs cheapest good-enough | geometric mean time | fallbacks |
|---|---|---|---|---|---|---|
| recommend, accurate | 96% | 1.00 | 1.10 | 1.00 | 3.01 | 267 |
| recommend, cheapest | 97% | 1.00 | 1.13 | 1.00 | 3.52 | 274 |
| always bposd | 73% | 1.00 | 3.26 | 1.70 | 8.21 | 437 |
| always tesseract | 98% | 1.00 | 1.00 | 1.00 | 4.51 | 246 |

On the 196 of them on which all of belief_find, bplsd, bposd, relay_bp, tesseract were measured, so that every fixed policy is scored without falling back (a recommendation of another decoder can still fall back):

| policy | good enough | median regret | p90 regret | median time vs cheapest good-enough | geometric mean time | fallbacks |
|---|---|---|---|---|---|---|
| recommend, accurate | 93% | 1.00 | 1.22 | 1.62 | 5.33 | 3 |
| recommend, cheapest | 96% | 1.00 | 1.21 | 1.62 | 7.61 | 1 |
| always bposd | 24% | 2.18 | 4.83 | 18.80 | 65.47 | 0 |
| always tesseract | 100% | 1.00 | 1.00 | 2.80 | 11.85 | 0 |

Chosen by recommend, accurate: tesseract 594, mwpm_corr 69, bposd_tuned 57, relay_bp 5, mwpm 5.
Chosen by recommend, cheapest: tesseract 554, relay_bp 91, bposd_tuned 50, mwpm_corr 22, mwpm 13.

Measured decodes that `applicable()` rules out, so never recommended: mwpm_corr 2.

## Per held-out code family (worst LER first)

| held out | circuits | above threshold | regime correct | LER median error | LER p90 error | time within 3x | choice good enough (accurate) |
|---|---|---|---|---|---|---|---|
| Mitten | 6 | 0% | 100% | 2.58 | 2.58 | 55% | 100% |
| Trivariate bicycle | 25 | 0% | 100% | 2.33 | 2.33 | 54% | 67% |
| Quantum Reed-Muller | 1 | 0% | 100% | 1.56 | 1.56 | 75% | 100% |
| Repetition | 9 | 0% | 100% | 1.45 | 1.66 | 70% | 100% |
| Quantum Tanner | 12 | 0% | 100% | 1.36 | 1.46 | 64% | 100% |
| Hypergraph product | 20 | 0% | 100% | 1.23 | 2.05 | 53% | 92% |
| Lattice surgery | 45 | 0% | 100% | 1.05 | 1.81 | 83% | 87% |
| Quantum Golay | 12 | 0% | 100% | 0.81 | 1.30 | 69% | 100% |
| Bivariate bicycle | 97 | 0% | 100% | 0.80 | 2.08 | 68% | 100% |
| Lift-connected surface | 46 | 0% | 100% | 0.77 | 1.10 | 56% | 86% |
| Lifted product | 6 | 0% | 100% | 0.74 | 0.74 | 64% | 100% |
| XZZX surface | 12 | 0% | 100% | 0.63 | 0.87 | 93% | 88% |
| Toric | 21 | 0% | 100% | 0.52 | 1.45 | 78% | 100% |
| Surface | 274 | 0% | 100% | 0.51 | 1.18 | 91% | 95% |
| Semi-hyperbolic Floquet | 15 | 0% | 100% | 0.44 | 0.68 | 70% | 100% |
| Concatenated Steane | 5 | 0% | 100% | 0.41 | 1.38 | 92% | 100% |
| Planar honeycomb | 37 | 0% | 100% | 0.41 | 0.77 | 91% | 100% |
| Bacon-Shor | 9 | 0% | 100% | 0.34 | 0.56 | 100% | 88% |
| Many-hypercube | 14 | 0% | 100% | 0.34 | 1.09 | 75% | 93% |
| Coprime bivariate bicycle | 36 | 0% | 100% | 0.33 | 1.25 | 54% | 100% |
| Heavy-hex | 160 | 0% | 100% | 0.26 | 0.91 | 96% | 97% |
| Color | 140 | 0% | 100% | 0.26 | 0.68 | 93% | 98% |
| Balanced product cyclic | 85 | 0% | 100% | 0.23 | 1.54 | 63% | 100% |
| Honeycomb | 6 | 0% | 100% | 0.19 | 0.19 | 58% | 100% |
| Hyperbolic Floquet | 16 | 0% | 100% | 0.18 | 0.72 | 76% | 100% |
| Generalized bicycle | 16 | 0% | 100% | n/a | n/a | 52% | 89% |
