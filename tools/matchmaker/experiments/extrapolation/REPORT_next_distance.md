# Matchmaker evaluation

Extrapolation: the largest distance of every series of distances held out and predicted from the rest; scores on the 714 held-out circuits (4746 decodes). Errors are in decades (|log10 error|). Intervals [q10, q90] conformalized within each fold.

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
| 267 | 0.12 | 0.59 | 0.95 | 84% |

## Regret (a decoder's LER over the best measured)

2754 measured decodes: median error 0.07, p90 0.38.

## Time per shot

| decoder | decodes | median error | p90 error | within 3x | Spearman | in [q10, q90] |
|---|---|---|---|---|---|---|
| all | 4372 | 0.11 | 0.33 | 96% | 0.99 | 84% |
| mwpm | 360 | 0.04 | 0.15 | 100% | 0.99 | 96% |
| mwpm_corr | 436 | 0.04 | 0.13 | 100% | 0.99 | 97% |
| mwpf | 11 | 0.30 | 0.58 | 73% | 0.98 | 64% |
| bposd | 493 | 0.11 | 0.36 | 97% | 0.97 | 79% |
| bposd_tuned | 384 | 0.12 | 0.26 | 100% | 0.97 | 86% |
| bplsd | 352 | 0.11 | 0.37 | 95% | 0.96 | 78% |
| belief_find | 353 | 0.11 | 0.37 | 95% | 0.96 | 78% |
| relay_bp | 472 | 0.12 | 0.26 | 99% | 0.99 | 87% |
| tesseract | 648 | 0.18 | 0.47 | 90% | 0.98 | 79% |
| chromobius | 17 | 0.09 | 0.16 | 100% | 0.98 | 88% |
| gari | 423 | 0.14 | 0.37 | 96% | 0.97 | 84% |
| gari_pp | 423 | 0.14 | 0.37 | 95% | 0.96 | 83% |

Timed-out decodes: 23, predicted median above their bound for 83%. Decodes without a prediction (decoder not in the fold's training): 0.

## Decoder choice

On 625 held-out circuits with at least two measured decoders. Good enough: not significantly worse than the best; regret: LER over the best's; time: over the cheapest good-enough decoder's; fallbacks: choices not run on the circuit, scored as BP-OSD.

| policy | good enough | median regret | p90 regret | median time vs cheapest good-enough | geometric mean time | fallbacks |
|---|---|---|---|---|---|---|
| recommend, accurate | 91% | 1.00 | 1.28 | 1.00 | 8.97 | 382 |
| recommend, cheapest | 92% | 1.00 | 1.28 | 1.00 | 4.27 | 354 |
| always bposd | 79% | 1.00 | 1.87 | 2.04 | 32.38 | 368 |
| always tesseract | 91% | 1.00 | 1.29 | 1.00 | 30.93 | 448 |

On the 50 of them on which all of belief_find, bplsd, bposd, relay_bp, tesseract were measured, so that every fixed policy is scored without falling back (a recommendation of another decoder can still fall back):

| policy | good enough | median regret | p90 regret | median time vs cheapest good-enough | geometric mean time | fallbacks |
|---|---|---|---|---|---|---|
| recommend, accurate | 98% | 1.00 | 1.16 | 4.84 | 31.10 | 0 |
| recommend, cheapest | 82% | 1.08 | 1.48 | 1.00 | 2.55 | 1 |
| always bposd | 30% | 1.62 | 2.68 | 10334.45 | 627.45 | 0 |
| always tesseract | 100% | 1.00 | 1.11 | 1821.78 | 567.73 | 0 |

Chosen by recommend, accurate: tesseract 484, mwpm 51, bposd_tuned 39, mwpm_corr 20, chromobius 13, relay_bp 10, gari_pp 6, gari 2.
Chosen by recommend, cheapest: tesseract 393, mwpm 95, relay_bp 41, mwpm_corr 33, bposd_tuned 32, chromobius 22, gari_pp 8, mwpf 1.

Measured decodes that `applicable()` rules out, so never recommended: mwpm_corr 61.

## Per held-out code family (worst LER first)

| held out | circuits | above threshold | regime correct | LER median error | LER p90 error | time within 3x | choice good enough (accurate) |
|---|---|---|---|---|---|---|---|
| Toric | 8 | 0% | 100% | 0.62 | 0.74 | 97% | 100% |
| Heavy-hex | 153 | 1% | 99% | 0.24 | 0.89 | 91% | 88% |
| Lattice surgery | 46 | 4% | 98% | 0.21 | 0.68 | 97% | 100% |
| Surface | 191 | 1% | 100% | 0.16 | 0.57 | 98% | 96% |
| XZZX surface | 24 | 0% | 100% | 0.11 | 0.27 | 100% | 81% |
| Bacon-Shor | 43 | 2% | 98% | 0.08 | 0.35 | 94% | 93% |
| Concatenated Steane | 14 | 0% | 100% | 0.08 | 0.48 | 90% | 93% |
| Planar honeycomb | 63 | 0% | 98% | 0.07 | 0.20 | 99% | 92% |
| Honeycomb | 15 | 0% | 100% | 0.06 | 0.23 | 99% | 77% |
| Color | 153 | 0% | 100% | 0.04 | 0.18 | 96% | 87% |
| Repetition | 4 | 0% | 100% | n/a | n/a | 100% | n/a |
