B: 19,885 parameters, test accuracy 0.943 ± 0.002, all-zero B 0.098 ± 0.000 (3 seeds, mean ± std)

| Setup | Trainable weights | Copy error | Relative error | Correlation | Rebuilt accuracy | Target size, mean abs (start -> end) |
|---|--:|--:|--:|--:|--:|--:|
| A copies B (width 100) | 20,100 | 97.0 ± 1.0 | 0.349 ± 0.011 | 0.808 ± 0.007 | 0.860 ± 0.011 | 0.0873 -> 0.0873 |
| A copies B (width 200) | 80,200 | 21.9 ± 1.1 | 0.079 ± 0.006 | 0.960 ± 0.003 | 0.930 ± 0.005 | 0.0873 -> 0.0873 |
| (b) A copies its frozen start | 20,100 | 140.4 ± 6.4 | 0.348 ± 0.017 | 0.808 ± 0.010 | not applicable | 0.1131 -> 0.1131 |
| (a) quine, paper loss | 20,100 | 220.6 ± 17.3 | 0.372 ± 0.025 | 0.794 ± 0.016 | not applicable | 0.1131 -> 0.1367 |
| (c) quine, relative loss | 20,100 | 586.7 ± 33.1 | 0.287 ± 0.007 | 0.844 ± 0.004 | not applicable | 0.1131 -> 0.2571 |
