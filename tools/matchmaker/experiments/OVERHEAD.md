# What a prediction costs

100 circuits sampled across sizes (8 to 7380 detectors), one core of the training machine, packaged model (`experiments/overhead.py`; per circuit: `results/overhead.csv`). Features: reading the circuit, its detector error model and the decomposition check; predict: all models and the recommendation. Decode: the CPU time ECCentric's sweep spent on the circuit with every decoder it ran.

| | median | p90 | max |
|---|---|---|---|
| features (s) | 0.529 | 20.6 | 127 |
| predict + recommend (s) | 0.0644 | 0.0805 | 0.104 |
| total (s) | 0.593 | 20.7 | 127 |
| decode, all decoders (CPU-s) | 1.83e+03 | 2.26e+04 | 1.46e+05 |

Prediction / decoding cost: median 0.0019, p90 0.037, max 0.077.

By size (detectors): median total seconds

| detectors | circuits | features (s) | predict (s) |
|---|---|---|---|
| 0-100 | 36 | 0.0149 | 0.0607 |
| 100-1000 | 32 | 0.559 | 0.0641 |
| 1000- | 32 | 11.2 | 0.0787 |
