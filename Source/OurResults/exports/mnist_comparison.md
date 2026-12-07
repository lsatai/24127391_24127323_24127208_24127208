# Measured MNIST comparison

SD is the sample SD (undefined for n=1).

| Group | Arm | n | Ours error % | Paper error % | Delta pp | Relative delta % |
|---|---|---:|---:|---:|---:|---:|
| table9 | dropout_l2 | 5 | 1.204 +/- 0.048 | 1.250 | -0.046 | -3.680 |
| table9 | dropout_maxnorm | 5 | 1.224 +/- 0.068 | 1.050 | 0.174 | 16.571 |
| table9 | l2 | 5 | 1.338 +/- 0.077 | 1.620 | -0.282 | -17.407 |
| table9 | maxnorm | 5 | 1.328 +/- 0.015 | 1.350 | -0.022 | -1.630 |
| table9 | none | 5 | 1.320 +/- 0.049 | N/A | N/A | N/A |
