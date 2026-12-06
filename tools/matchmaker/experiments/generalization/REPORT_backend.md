# Matchmaker evaluation

Held-out devices: leave-one-backend-out, 25 folds over 25 devices (all circuits of one are held out together); 5624 circuits, 36480 decodes. Errors are in decades (|log10 error|). Intervals [q10, q90] conformalized within each fold.

## Regime (above threshold: best LER > 0.5)

| circuits | above (base rate) | accuracy | recall | precision |
|---|---|---|---|---|
| 5621 | 18% | 97% | 85% | 95% |

## Applicability of decoders that refuse circuits (rule from the detector types, else learned)

| decoder | circuits | refused | accuracy | refusals caught | wrongly refused |
|---|---|---|---|---|---|
| gari | 5044 | 781 | 100% | 100% | 0% |

## Best LER (circuits whose best decode is measured)

| circuits | median error | p90 error | Spearman | in [q10, q90] |
|---|---|---|---|---|
| 3931 | 0.07 | 0.46 | 0.97 | 85% |

## Regret (a decoder's LER over the best measured)

29521 measured decodes: median error 0.04, p90 0.26.

## Time per shot

| decoder | decodes | median error | p90 error | within 3x | Spearman | in [q10, q90] |
|---|---|---|---|---|---|---|
| all | 35163 | 0.11 | 0.34 | 95% | 0.99 | 85% |
| mwpm | 1577 | 0.04 | 0.14 | 100% | 1.00 | 92% |
| mwpm_corr | 1676 | 0.04 | 0.13 | 100% | 1.00 | 93% |
| mwpf | 69 | 0.22 | 0.53 | 86% | 0.98 | 81% |
| bposd | 3988 | 0.12 | 0.39 | 93% | 0.99 | 80% |
| bposd_tuned | 3570 | 0.11 | 0.30 | 97% | 0.99 | 83% |
| bplsd | 3197 | 0.12 | 0.37 | 94% | 0.99 | 83% |
| belief_find | 3162 | 0.12 | 0.37 | 94% | 0.99 | 82% |
| relay_bp | 4174 | 0.11 | 0.30 | 98% | 0.99 | 84% |
| tesseract | 5056 | 0.14 | 0.45 | 91% | 0.99 | 87% |
| chromobius | 168 | 0.04 | 0.10 | 100% | 1.00 | 98% |
| gari | 4263 | 0.14 | 0.36 | 96% | 0.99 | 88% |
| gari_pp | 4263 | 0.11 | 0.33 | 97% | 0.99 | 87% |

Timed-out decodes: 328, predicted median above their bound for 71%. Decodes without a prediction (decoder not in the fold's training): 0.

## Decoder choice

On 5116 held-out circuits with at least two measured decoders. Good enough: not significantly worse than the best; regret: LER over the best's; time: over the cheapest good-enough decoder's; fallbacks: choices not run on the circuit, scored as BP-OSD.

| policy | good enough | median regret | p90 regret | median time vs cheapest good-enough | geometric mean time | fallbacks |
|---|---|---|---|---|---|---|
| recommend, accurate | 92% | 1.00 | 1.19 | 1.11 | 5.24 | 1528 |
| recommend, cheapest | 90% | 1.00 | 1.32 | 1.00 | 2.83 | 1622 |
| always bposd | 72% | 1.02 | 2.02 | 10.62 | 21.49 | 1876 |
| always tesseract | 94% | 1.00 | 1.08 | 6.40 | 21.29 | 1749 |

On the 1950 of them on which all of belief_find, bplsd, bposd, relay_bp, tesseract were measured, so that every fixed policy is scored without falling back (a recommendation of another decoder can still fall back):

| policy | good enough | median regret | p90 regret | median time vs cheapest good-enough | geometric mean time | fallbacks |
|---|---|---|---|---|---|---|
| recommend, accurate | 97% | 1.00 | 1.09 | 1.29 | 5.29 | 75 |
| recommend, cheapest | 91% | 1.01 | 1.29 | 1.00 | 2.33 | 135 |
| always bposd | 53% | 1.27 | 2.62 | 20.27 | 43.06 | 0 |
| always tesseract | 100% | 1.00 | 1.02 | 54.63 | 50.12 | 0 |

Chosen by recommend, accurate: tesseract 3235, bposd_tuned 694, gari_pp 516, mwpm 314, mwpm_corr 188, relay_bp 149, chromobius 16, gari 3, mwpf 1.
Chosen by recommend, cheapest: tesseract 2389, bposd_tuned 865, mwpm 654, gari_pp 531, relay_bp 332, mwpm_corr 269, chromobius 34, mwpf 28, gari 14.

Measured decodes that `applicable()` rules out, so never recommended: mwpm_corr 81.

## Per held-out device (worst LER first)

| held out | circuits | above threshold | regime correct | LER median error | LER p90 error | time within 3x | choice good enough (accurate) |
|---|---|---|---|---|---|---|---|
| real_harvard | 468 | 21% | 81% | 0.53 | 0.87 | 81% | 94% |
| real_apollo | 287 | 0% | 100% | 0.43 | 1.11 | 75% | 94% |
| custom_grid | 11 | 9% | 100% | 0.21 | 1.07 | 99% | 64% |
| custom_cube | 10 | 0% | 100% | 0.14 | 0.43 | 100% | 56% |
| custom_full | 815 | 2% | 99% | 0.13 | 0.56 | 95% | 92% |
| real_infleqtion | 541 | 3% | 99% | 0.12 | 0.44 | 97% | 90% |
| native | 91 | 3% | 84% | 0.11 | 0.74 | 94% | 85% |
| real_nsinfleqtion | 17 | 12% | 100% | 0.10 | 0.33 | 97% | 82% |
| native_lr | 51 | 33% | 100% | 0.10 | 0.60 | 91% | 96% |
| real_willow | 308 | 7% | 98% | 0.09 | 0.32 | 98% | 88% |
| real_bicycle | 706 | 18% | 99% | 0.07 | 0.24 | 97% | 93% |
| real_bicycle_lr | 289 | 29% | 98% | 0.04 | 0.18 | 99% | 93% |
| real_loon | 449 | 24% | 99% | 0.03 | 0.18 | 100% | 94% |
| real_flamingo_1_qpu | 398 | 21% | 98% | 0.03 | 0.15 | 100% | 95% |
| real_loon_1_qpu | 242 | 21% | 98% | 0.03 | 0.12 | 100% | 95% |
| real_torino | 218 | 21% | 99% | 0.03 | 0.10 | 100% | 97% |
| real_flamingo | 580 | 40% | 97% | 0.02 | 0.13 | 99% | 91% |
| real_bicycle_2_qpus | 42 | 40% | 90% | 0.02 | 0.17 | 100% | 88% |
| real_bicycle_lr_2_qpus | 41 | 37% | 95% | 0.01 | 0.15 | 98% | 78% |
| real_loon_3_qpus | 39 | 72% | 97% | 0.01 | 0.10 | 99% | 82% |
| real_flamingo_5_qpus | 2 | 100% | 100% | 0.00 | 0.00 | 91% | 100% |
| real_loon_4_qpus | 5 | 100% | 100% | 0.00 | 0.01 | 100% | 100% |
| real_flamingo_4_qpus | 3 | 100% | 100% | 0.00 | 0.00 | 100% | 100% |
| real_loon_5_qpus | 2 | 100% | 100% | 0.00 | 0.00 | 100% | 100% |
| real_nsapollo | 9 | 0% | 100% | n/a | n/a | 87% | n/a |
