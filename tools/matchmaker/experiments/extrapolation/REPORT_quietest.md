# Matchmaker evaluation

Extrapolation: the quietest 20% of circuits (error mass per detector) held out and predicted from the rest; scores on the 1125 held-out circuits (7169 decodes). Errors are in decades (|log10 error|). Intervals [q10, q90] conformalized within each fold.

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
| 507 | 0.22 | 0.66 | 0.83 | 67% |

## Regret (a decoder's LER over the best measured)

3664 measured decodes: median error 0.10, p90 0.54.

## Time per shot

| decoder | decodes | median error | p90 error | within 3x | Spearman | in [q10, q90] |
|---|---|---|---|---|---|---|
| all | 6971 | 0.24 | 1.00 | 73% | 0.96 | 53% |
| mwpm | 439 | 0.13 | 0.47 | 90% | 0.97 | 52% |
| mwpm_corr | 455 | 0.09 | 0.37 | 94% | 0.98 | 60% |
| mwpf | 11 | 0.30 | 0.68 | 73% | 0.93 | 73% |
| bposd | 733 | 0.28 | 1.31 | 66% | 0.91 | 50% |
| bposd_tuned | 624 | 0.23 | 0.92 | 74% | 0.97 | 48% |
| bplsd | 580 | 0.27 | 1.21 | 68% | 0.90 | 60% |
| belief_find | 585 | 0.26 | 1.17 | 68% | 0.91 | 57% |
| relay_bp | 797 | 0.18 | 0.52 | 88% | 0.98 | 58% |
| tesseract | 1023 | 0.32 | 0.90 | 67% | 0.97 | 52% |
| chromobius | 50 | 0.07 | 0.15 | 100% | 0.98 | 98% |
| gari | 837 | 0.32 | 1.30 | 62% | 0.93 | 43% |
| gari_pp | 837 | 0.27 | 1.04 | 67% | 0.91 | 50% |

Timed-out decodes: 2, predicted median above their bound for 100%. Decodes without a prediction (decoder not in the fold's training): 0.

## Decoder choice

On 730 held-out circuits with at least two measured decoders. Good enough: not significantly worse than the best; regret: LER over the best's; time: over the cheapest good-enough decoder's; fallbacks: choices not run on the circuit, scored as BP-OSD.

| policy | good enough | median regret | p90 regret | median time vs cheapest good-enough | geometric mean time | fallbacks |
|---|---|---|---|---|---|---|
| recommend, accurate | 97% | 1.00 | 1.05 | 1.00 | 3.10 | 257 |
| recommend, cheapest | 98% | 1.00 | 1.02 | 1.00 | 3.55 | 246 |
| always bposd | 73% | 1.00 | 3.26 | 1.70 | 8.21 | 437 |
| always tesseract | 98% | 1.00 | 1.00 | 1.00 | 4.51 | 246 |

On the 196 of them on which all of belief_find, bplsd, bposd, relay_bp, tesseract were measured, so that every fixed policy is scored without falling back (a recommendation of another decoder can still fall back):

| policy | good enough | median regret | p90 regret | median time vs cheapest good-enough | geometric mean time | fallbacks |
|---|---|---|---|---|---|---|
| recommend, accurate | 96% | 1.00 | 1.14 | 1.70 | 5.61 | 3 |
| recommend, cheapest | 99% | 1.00 | 1.06 | 1.97 | 7.88 | 1 |
| always bposd | 24% | 2.18 | 4.83 | 18.80 | 65.47 | 0 |
| always tesseract | 100% | 1.00 | 1.00 | 2.80 | 11.85 | 0 |

Chosen by recommend, accurate: tesseract 643, mwpm_corr 69, bposd_tuned 10, mwpm 4, relay_bp 4.
Chosen by recommend, cheapest: tesseract 673, mwpm_corr 22, relay_bp 18, mwpm 13, bposd_tuned 4.

Measured decodes that `applicable()` rules out, so never recommended: mwpm_corr 2.

## Per held-out code family (worst LER first)

| held out | circuits | above threshold | regime correct | LER median error | LER p90 error | time within 3x | choice good enough (accurate) |
|---|---|---|---|---|---|---|---|
| Quantum Reed-Muller | 1 | 0% | 100% | 1.33 | 1.33 | 75% | 100% |
| Quantum Golay | 12 | 0% | 100% | 1.21 | 1.52 | 67% | 100% |
| Repetition | 9 | 0% | 100% | 0.95 | 1.04 | 51% | 100% |
| Many-hypercube | 14 | 0% | 100% | 0.72 | 0.82 | 61% | 93% |
| Semi-hyperbolic Floquet | 15 | 0% | 100% | 0.52 | 0.65 | 69% | 100% |
| Bacon-Shor | 9 | 0% | 100% | 0.46 | 0.64 | 93% | 88% |
| Mitten | 6 | 0% | 100% | 0.45 | 0.45 | 39% | 100% |
| Hypergraph product | 20 | 0% | 100% | 0.44 | 1.12 | 49% | 92% |
| Planar honeycomb | 37 | 0% | 100% | 0.40 | 0.87 | 87% | 100% |
| Lift-connected surface | 46 | 0% | 100% | 0.36 | 0.70 | 40% | 86% |
| Toric | 21 | 0% | 100% | 0.36 | 0.89 | 72% | 100% |
| Coprime bivariate bicycle | 36 | 0% | 100% | 0.34 | 0.65 | 37% | 100% |
| Lattice surgery | 45 | 0% | 100% | 0.34 | 0.66 | 82% | 90% |
| Honeycomb | 6 | 0% | 100% | 0.30 | 0.30 | 60% | 100% |
| Bivariate bicycle | 97 | 0% | 100% | 0.24 | 0.30 | 53% | 100% |
| Hyperbolic Floquet | 16 | 0% | 100% | 0.21 | 0.50 | 70% | 100% |
| Lifted product | 6 | 0% | 100% | 0.21 | 0.21 | 42% | 100% |
| Surface | 274 | 0% | 100% | 0.20 | 0.56 | 86% | 96% |
| Color | 140 | 0% | 100% | 0.20 | 0.36 | 93% | 100% |
| Heavy-hex | 160 | 0% | 100% | 0.19 | 0.53 | 80% | 97% |
| Balanced product cyclic | 85 | 0% | 100% | 0.16 | 0.45 | 50% | 100% |
| XZZX surface | 12 | 0% | 100% | 0.14 | 0.40 | 93% | 100% |
| Trivariate bicycle | 25 | 0% | 100% | 0.11 | 0.11 | 35% | 67% |
| Quantum Tanner | 12 | 0% | 100% | 0.11 | 0.69 | 37% | 100% |
| Concatenated Steane | 5 | 0% | 100% | 0.09 | 0.21 | 84% | 100% |
| Generalized bicycle | 16 | 0% | 100% | n/a | n/a | 50% | 89% |
