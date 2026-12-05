B: 19,885 parameters, test accuracy 0.943 ± 0.002, all-zero B 0.098 ± 0.000 (3 seeds, mean ± std)

| Setup | Trainable weights | Copy error | Relative error | Correlation | Rebuilt accuracy | Target size, mean abs (start -> end) |
|---|--:|--:|--:|--:|--:|--:|
| A copies B (width 50) | 5,050 | 256.6 ± 5.9 | 0.923 ± 0.003 | 0.277 ± 0.006 | 0.229 ± 0.017 | 0.0873 -> 0.0873 |
| A copies B (width 100) | 20,100 | 194.0 ± 5.6 | 0.698 ± 0.005 | 0.561 ± 0.003 | 0.502 ± 0.119 | 0.0873 -> 0.0873 |
| A copies B (width 200) | 80,200 | 47.8 ± 1.0 | 0.172 ± 0.004 | 0.912 ± 0.001 | 0.916 ± 0.001 | 0.0873 -> 0.0873 |
| (b) A copies its frozen start | 20,100 | 281.4 ± 3.1 | 0.698 ± 0.008 | 0.565 ± 0.007 | not applicable | 0.1131 -> 0.1131 |
| (a) quine, paper loss | 20,100 | 321.1 ± 3.9 | 0.711 ± 0.007 | 0.553 ± 0.007 | not applicable | 0.1131 -> 0.1196 |
| (c) quine, relative loss | 20,100 | 525.0 ± 16.6 | 0.762 ± 0.012 | 0.500 ± 0.012 | not applicable | 0.1131 -> 0.1540 |
