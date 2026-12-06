# Matchmaker evaluation

Held-out codes: GroupKFold over code, 10 folds over 70 codes (all circuits of one are held out together); 5624 circuits, 36480 decodes. Errors are in decades (|log10 error|). Intervals [q10, q90] conformalized within each fold.

## Regime (above threshold: best LER > 0.5)

| circuits | above (base rate) | accuracy | recall | precision |
|---|---|---|---|---|
| 5621 | 18% | 97% | 91% | 95% |

## Applicability of decoders that refuse circuits (rule from the detector types, else learned)

| decoder | circuits | refused | accuracy | refusals caught | wrongly refused |
|---|---|---|---|---|---|
| gari | 5044 | 781 | 100% | 100% | 0% |

## Best LER (circuits whose best decode is measured)

| circuits | median error | p90 error | Spearman | in [q10, q90] |
|---|---|---|---|---|
| 3931 | 0.11 | 0.42 | 0.98 | 83% |

## Regret (a decoder's LER over the best measured)

29356 measured decodes: median error 0.04, p90 0.29.

## Time per shot

| decoder | decodes | median error | p90 error | within 3x | Spearman | in [q10, q90] |
|---|---|---|---|---|---|---|
| all | 34995 | 0.12 | 0.37 | 95% | 0.99 | 84% |
| mwpm | 1577 | 0.06 | 0.19 | 99% | 0.99 | 87% |
| mwpm_corr | 1676 | 0.05 | 0.18 | 100% | 0.99 | 86% |
| mwpf | 69 | 0.27 | 0.54 | 86% | 0.98 | 88% |
| bposd | 3988 | 0.12 | 0.35 | 96% | 0.99 | 83% |
| bposd_tuned | 3570 | 0.12 | 0.33 | 97% | 0.99 | 82% |
| bplsd | 3197 | 0.13 | 0.36 | 96% | 0.99 | 83% |
| belief_find | 3162 | 0.13 | 0.36 | 96% | 0.99 | 83% |
| relay_bp | 4174 | 0.12 | 0.32 | 98% | 0.99 | 83% |
| tesseract | 5056 | 0.16 | 0.51 | 88% | 0.99 | 83% |
| gari | 4263 | 0.17 | 0.42 | 94% | 0.99 | 84% |
| gari_pp | 4263 | 0.13 | 0.38 | 95% | 0.98 | 85% |

Timed-out decodes: 328, predicted median above their bound for 73%. Decodes without a prediction (decoder not in the fold's training): 168.

## Decoder choice

On 5116 held-out circuits with at least two measured decoders. Good enough: not significantly worse than the best; regret: LER over the best's; time: over the cheapest good-enough decoder's; fallbacks: choices not run on the circuit, scored as BP-OSD.

| policy | good enough | median regret | p90 regret | median time vs cheapest good-enough | geometric mean time | fallbacks |
|---|---|---|---|---|---|---|
| recommend, accurate | 90% | 1.00 | 1.25 | 1.08 | 4.95 | 1549 |
| recommend, cheapest | 85% | 1.00 | 1.44 | 1.00 | 2.34 | 1642 |
| always bposd | 72% | 1.02 | 2.02 | 10.62 | 21.49 | 1876 |
| always tesseract | 94% | 1.00 | 1.08 | 6.40 | 21.29 | 1749 |

On the 1950 of them on which all of belief_find, bplsd, bposd, relay_bp, tesseract were measured, so that every fixed policy is scored without falling back (a recommendation of another decoder can still fall back):

| policy | good enough | median regret | p90 regret | median time vs cheapest good-enough | geometric mean time | fallbacks |
|---|---|---|---|---|---|---|
| recommend, accurate | 93% | 1.00 | 1.15 | 1.27 | 4.50 | 107 |
| recommend, cheapest | 82% | 1.02 | 1.45 | 1.00 | 1.78 | 161 |
| always bposd | 53% | 1.27 | 2.62 | 20.27 | 43.06 | 0 |
| always tesseract | 100% | 1.00 | 1.02 | 54.63 | 50.12 | 0 |

Chosen by recommend, accurate: tesseract 3094, bposd_tuned 681, gari_pp 645, mwpm 304, mwpm_corr 253, relay_bp 126, mwpf 7, gari 5, bposd 1.
Chosen by recommend, cheapest: tesseract 2127, bposd_tuned 768, mwpm 728, gari_pp 708, relay_bp 405, mwpm_corr 345, gari 23, mwpf 12.

Measured decodes that `applicable()` rules out, so never recommended: mwpm_corr 81.
