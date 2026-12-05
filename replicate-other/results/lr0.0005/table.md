B: 19,885 parameters, test accuracy 0.943 ± 0.002, all-zero B 0.098 ± 0.000 (3 seeds, mean ± std)

| Setup | Trainable weights | Copy error | Relative error | Correlation | Rebuilt accuracy | Target size, mean abs (start -> end) |
|---|--:|--:|--:|--:|--:|--:|
| A copies B (width 50) | 5,050 | 244.2 ± 5.5 | 0.878 ± 0.003 | 0.347 ± 0.005 | 0.334 ± 0.072 | 0.0873 -> 0.0873 |
| A copies B (width 100) | 20,100 | 157.3 ± 4.9 | 0.566 ± 0.007 | 0.659 ± 0.005 | 0.682 ± 0.165 | 0.0873 -> 0.0873 |
| A copies B (width 200) | 80,200 | 40.7 ± 3.4 | 0.146 ± 0.009 | 0.924 ± 0.005 | 0.910 ± 0.015 | 0.0873 -> 0.0873 |
| (b) A copies its frozen start | 20,100 | 226.5 ± 5.6 | 0.562 ± 0.015 | 0.665 ± 0.010 | not applicable | 0.1131 -> 0.1131 |
| (a) quine, paper loss | 20,100 | 290.1 ± 2.8 | 0.580 ± 0.008 | 0.651 ± 0.008 | not applicable | 0.1131 -> 0.1257 |
| (c) quine, relative loss | 20,100 | 670.3 ± 21.6 | 0.582 ± 0.007 | 0.648 ± 0.005 | not applicable | 0.1131 -> 0.2005 |
