# Matchmaker evaluation

Held-out code familys: leave-one-family-out, 26 folds over 26 code familys (all circuits of one are held out together); 5624 circuits, 36480 decodes. Errors are in decades (|log10 error|). Intervals [q10, q90] conformalized within each fold.

## Regime (above threshold: best LER > 0.5)

| circuits | above (base rate) | accuracy | recall | precision |
|---|---|---|---|---|
| 5621 | 18% | 97% | 90% | 91% |

## Applicability of decoders that refuse circuits (rule from the detector types, else learned)

| decoder | circuits | refused | accuracy | refusals caught | wrongly refused |
|---|---|---|---|---|---|
| gari | 5044 | 781 | 100% | 100% | 0% |

## Best LER (circuits whose best decode is measured)

| circuits | median error | p90 error | Spearman | in [q10, q90] |
|---|---|---|---|---|
| 3931 | 0.11 | 0.46 | 0.98 | 80% |

## Regret (a decoder's LER over the best measured)

29356 measured decodes: median error 0.04, p90 0.29.

## Time per shot

| decoder | decodes | median error | p90 error | within 3x | Spearman | in [q10, q90] |
|---|---|---|---|---|---|---|
| all | 34995 | 0.14 | 0.40 | 94% | 0.99 | 80% |
| mwpm | 1577 | 0.07 | 0.19 | 99% | 0.99 | 85% |
| mwpm_corr | 1676 | 0.06 | 0.19 | 99% | 0.99 | 85% |
| mwpf | 69 | 0.27 | 0.49 | 88% | 0.98 | 84% |
| bposd | 3988 | 0.14 | 0.41 | 94% | 0.99 | 78% |
| bposd_tuned | 3570 | 0.12 | 0.35 | 96% | 0.99 | 81% |
| bplsd | 3197 | 0.14 | 0.41 | 93% | 0.99 | 78% |
| belief_find | 3162 | 0.14 | 0.41 | 94% | 0.99 | 78% |
| relay_bp | 4174 | 0.13 | 0.35 | 97% | 0.99 | 81% |
| tesseract | 5056 | 0.18 | 0.52 | 88% | 0.99 | 80% |
| gari | 4263 | 0.18 | 0.44 | 92% | 0.98 | 79% |
| gari_pp | 4263 | 0.14 | 0.40 | 95% | 0.98 | 81% |

Timed-out decodes: 328, predicted median above their bound for 72%. Decodes without a prediction (decoder not in the fold's training): 168.

## Decoder choice

On 5116 held-out circuits with at least two measured decoders. Good enough: not significantly worse than the best; regret: LER over the best's; time: over the cheapest good-enough decoder's; fallbacks: choices not run on the circuit, scored as BP-OSD.

| policy | good enough | median regret | p90 regret | median time vs cheapest good-enough | geometric mean time | fallbacks |
|---|---|---|---|---|---|---|
| recommend, accurate | 90% | 1.00 | 1.25 | 1.08 | 4.92 | 1553 |
| recommend, cheapest | 86% | 1.00 | 1.42 | 1.00 | 2.40 | 1622 |
| always bposd | 72% | 1.02 | 2.02 | 10.62 | 21.49 | 1876 |
| always tesseract | 94% | 1.00 | 1.08 | 6.40 | 21.29 | 1749 |

On the 1950 of them on which all of belief_find, bplsd, bposd, relay_bp, tesseract were measured, so that every fixed policy is scored without falling back (a recommendation of another decoder can still fall back):

| policy | good enough | median regret | p90 regret | median time vs cheapest good-enough | geometric mean time | fallbacks |
|---|---|---|---|---|---|---|
| recommend, accurate | 93% | 1.00 | 1.15 | 1.27 | 4.51 | 104 |
| recommend, cheapest | 83% | 1.02 | 1.45 | 1.00 | 1.83 | 159 |
| always bposd | 53% | 1.27 | 2.62 | 20.27 | 43.06 | 0 |
| always tesseract | 100% | 1.00 | 1.02 | 54.63 | 50.12 | 0 |

Chosen by recommend, accurate: tesseract 3114, bposd_tuned 676, gari_pp 656, mwpm 321, mwpm_corr 245, relay_bp 93, mwpf 6, gari 5.
Chosen by recommend, cheapest: tesseract 2165, bposd_tuned 766, gari_pp 697, mwpm 678, relay_bp 435, mwpm_corr 349, mwpf 20, gari 6.

Measured decodes that `applicable()` rules out, so never recommended: mwpm_corr 81.

## Per held-out code family (worst LER first)

| held out | circuits | above threshold | regime correct | LER median error | LER p90 error | time within 3x | choice good enough (accurate) |
|---|---|---|---|---|---|---|---|
| Repetition | 12 | 0% | 100% | 0.66 | 0.74 | 76% | 100% |
| Toric | 59 | 2% | 100% | 0.29 | 0.59 | 96% | 94% |
| Lattice surgery | 136 | 4% | 98% | 0.28 | 0.63 | 98% | 99% |
| Color | 488 | 0% | 100% | 0.22 | 0.60 | 94% | 90% |
| Surface | 716 | 0% | 100% | 0.17 | 0.51 | 97% | 97% |
| Concatenated Steane | 47 | 0% | 100% | 0.16 | 0.46 | 92% | 89% |
| Lifted product | 74 | 9% | 93% | 0.16 | 0.35 | 96% | 100% |
| Heavy-hex | 492 | 0% | 100% | 0.16 | 0.49 | 91% | 93% |
| Hypergraph product | 125 | 33% | 95% | 0.15 | 0.30 | 86% | 84% |
| Lift-connected surface | 397 | 21% | 94% | 0.13 | 0.33 | 88% | 94% |
| Quantum Reed-Muller | 8 | 0% | 100% | 0.10 | 1.23 | 85% | 75% |
| Planar honeycomb | 180 | 0% | 99% | 0.10 | 0.42 | 96% | 96% |
| Quantum Golay | 105 | 3% | 97% | 0.08 | 0.38 | 79% | 81% |
| XZZX surface | 72 | 0% | 100% | 0.07 | 0.16 | 100% | 94% |
| Semi-hyperbolic Floquet | 59 | 32% | 97% | 0.07 | 0.58 | 98% | 83% |
| Balanced product cyclic | 706 | 36% | 96% | 0.07 | 0.39 | 98% | 86% |
| Bacon-Shor | 151 | 1% | 99% | 0.07 | 0.36 | 88% | 77% |
| Quantum Tanner | 109 | 25% | 98% | 0.06 | 0.30 | 99% | 100% |
| Honeycomb | 50 | 0% | 100% | 0.06 | 0.25 | 95% | 87% |
| Bivariate bicycle | 662 | 29% | 93% | 0.06 | 0.60 | 92% | 80% |
| Hyperbolic Floquet | 92 | 60% | 86% | 0.06 | 0.53 | 98% | 94% |
| Trivariate bicycle | 254 | 21% | 96% | 0.05 | 0.22 | 94% | 94% |
| Coprime bivariate bicycle | 314 | 30% | 96% | 0.05 | 0.33 | 96% | 89% |
| Many-hypercube | 115 | 48% | 97% | 0.04 | 0.26 | 90% | 92% |
| Generalized bicycle | 153 | 48% | 86% | 0.03 | 0.41 | 91% | 74% |
| Mitten | 48 | 60% | 100% | 0.00 | 0.20 | 92% | 96% |
