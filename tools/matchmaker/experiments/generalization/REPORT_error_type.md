# Matchmaker evaluation

Held-out noise models: leave-one-error_type-out, 27 folds over 27 noise models (all circuits of one are held out together); 5624 circuits, 36480 decodes. Errors are in decades (|log10 error|). Intervals [q10, q90] conformalized within each fold.

## Regime (above threshold: best LER > 0.5)

| circuits | above (base rate) | accuracy | recall | precision |
|---|---|---|---|---|
| 5621 | 18% | 96% | 84% | 95% |

## Applicability of decoders that refuse circuits (rule from the detector types, else learned)

| decoder | circuits | refused | accuracy | refusals caught | wrongly refused |
|---|---|---|---|---|---|
| gari | 5044 | 781 | 100% | 100% | 0% |

## Best LER (circuits whose best decode is measured)

| circuits | median error | p90 error | Spearman | in [q10, q90] |
|---|---|---|---|---|
| 3931 | 0.07 | 0.37 | 0.98 | 90% |

## Regret (a decoder's LER over the best measured)

29521 measured decodes: median error 0.04, p90 0.26.

## Time per shot

| decoder | decodes | median error | p90 error | within 3x | Spearman | in [q10, q90] |
|---|---|---|---|---|---|---|
| all | 35163 | 0.11 | 0.34 | 95% | 0.99 | 86% |
| mwpm | 1577 | 0.04 | 0.14 | 99% | 1.00 | 92% |
| mwpm_corr | 1676 | 0.04 | 0.12 | 100% | 1.00 | 92% |
| mwpf | 69 | 0.27 | 0.55 | 83% | 0.97 | 87% |
| bposd | 3988 | 0.12 | 0.36 | 93% | 0.99 | 83% |
| bposd_tuned | 3570 | 0.11 | 0.29 | 96% | 0.99 | 84% |
| bplsd | 3197 | 0.11 | 0.34 | 95% | 0.99 | 86% |
| belief_find | 3162 | 0.11 | 0.34 | 95% | 0.99 | 84% |
| relay_bp | 4174 | 0.11 | 0.31 | 98% | 0.99 | 84% |
| tesseract | 5056 | 0.15 | 0.45 | 91% | 0.99 | 88% |
| chromobius | 168 | 0.04 | 0.09 | 100% | 1.00 | 98% |
| gari | 4263 | 0.14 | 0.37 | 96% | 0.99 | 86% |
| gari_pp | 4263 | 0.12 | 0.32 | 97% | 0.99 | 84% |

Timed-out decodes: 328, predicted median above their bound for 70%. Decodes without a prediction (decoder not in the fold's training): 0.

## Decoder choice

On 5116 held-out circuits with at least two measured decoders. Good enough: not significantly worse than the best; regret: LER over the best's; time: over the cheapest good-enough decoder's; fallbacks: choices not run on the circuit, scored as BP-OSD.

| policy | good enough | median regret | p90 regret | median time vs cheapest good-enough | geometric mean time | fallbacks |
|---|---|---|---|---|---|---|
| recommend, accurate | 92% | 1.00 | 1.19 | 1.13 | 5.07 | 1544 |
| recommend, cheapest | 89% | 1.00 | 1.32 | 1.00 | 2.93 | 1632 |
| always bposd | 72% | 1.02 | 2.02 | 10.62 | 21.49 | 1876 |
| always tesseract | 94% | 1.00 | 1.08 | 6.40 | 21.29 | 1749 |

On the 1950 of them on which all of belief_find, bplsd, bposd, relay_bp, tesseract were measured, so that every fixed policy is scored without falling back (a recommendation of another decoder can still fall back):

| policy | good enough | median regret | p90 regret | median time vs cheapest good-enough | geometric mean time | fallbacks |
|---|---|---|---|---|---|---|
| recommend, accurate | 96% | 1.00 | 1.10 | 1.30 | 4.97 | 70 |
| recommend, cheapest | 90% | 1.01 | 1.29 | 1.00 | 2.47 | 148 |
| always bposd | 53% | 1.27 | 2.62 | 20.27 | 43.06 | 0 |
| always tesseract | 100% | 1.00 | 1.02 | 54.63 | 50.12 | 0 |

Chosen by recommend, accurate: tesseract 3182, bposd_tuned 715, gari_pp 516, mwpm 309, mwpm_corr 207, relay_bp 154, chromobius 21, mwpf 9, gari 3.
Chosen by recommend, cheapest: tesseract 2454, bposd_tuned 754, mwpm 664, gari_pp 562, relay_bp 337, mwpm_corr 264, mwpf 39, chromobius 35, gari 7.

Measured decodes that `applicable()` rules out, so never recommended: mwpm_corr 81.

## Per held-out noise model (worst LER first)

| held out | circuits | above threshold | regime correct | LER median error | LER p90 error | time within 3x | choice good enough (accurate) |
|---|---|---|---|---|---|---|---|
| real_apollo | 286 | 0% | 100% | 0.52 | 1.16 | 70% | 97% |
| real_harvard | 294 | 34% | 70% | 0.32 | 0.64 | 84% | 92% |
| real_infleqtion_x0.1 | 56 | 0% | 100% | 0.24 | 0.59 | 99% | 94% |
| modsi1000 | 61 | 5% | 100% | 0.18 | 0.64 | 97% | 75% |
| real_infleqtion_x0.25 | 58 | 0% | 100% | 0.16 | 0.36 | 100% | 98% |
| real_willow_x0.1 | 56 | 0% | 100% | 0.15 | 0.42 | 96% | 94% |
| real_harvard_x0.25 | 58 | 0% | 100% | 0.15 | 0.35 | 98% | 100% |
| sd6 | 802 | 2% | 99% | 0.14 | 0.56 | 95% | 91% |
| real_infleqtion_x0.5 | 58 | 0% | 100% | 0.13 | 0.37 | 100% | 100% |
| real_harvard_x0.5 | 58 | 0% | 100% | 0.13 | 0.35 | 96% | 95% |
| real_harvard_x0.1 | 58 | 0% | 100% | 0.12 | 0.38 | 99% | 100% |
| real_infleqtion | 377 | 5% | 98% | 0.12 | 0.42 | 98% | 88% |
| real_willow_x0.25 | 56 | 0% | 100% | 0.10 | 0.24 | 99% | 90% |
| real_willow_x0.5 | 55 | 4% | 96% | 0.10 | 0.23 | 99% | 93% |
| real_flamingo_x0.25 | 201 | 3% | 100% | 0.08 | 0.25 | 100% | 94% |
| real_flamingo_x0.1 | 208 | 0% | 100% | 0.08 | 0.22 | 100% | 98% |
| real_flamingo_x0.5 | 195 | 8% | 99% | 0.07 | 0.20 | 99% | 92% |
| real_flamingo_downscaled | 1038 | 21% | 95% | 0.07 | 0.26 | 94% | 88% |
| real_flamingo_downscaled_m700 | 206 | 3% | 100% | 0.06 | 0.21 | 99% | 92% |
| real_willow | 120 | 12% | 98% | 0.05 | 0.24 | 100% | 87% |
| real_willow_spec | 37 | 11% | 95% | 0.04 | 0.08 | 98% | 97% |
| real_heron_x0.25 | 40 | 2% | 100% | 0.04 | 0.12 | 100% | 98% |
| real_heron_x0.1 | 40 | 0% | 100% | 0.04 | 0.16 | 100% | 100% |
| real_heron_x0.5 | 39 | 3% | 100% | 0.04 | 0.12 | 100% | 92% |
| real_flamingo_m700 | 152 | 38% | 99% | 0.02 | 0.10 | 99% | 91% |
| real_flamingo | 916 | 53% | 96% | 0.02 | 0.11 | 99% | 95% |
| real_heron | 99 | 43% | 98% | 0.01 | 0.09 | 98% | 100% |
