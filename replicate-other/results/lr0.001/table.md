B: 19,885 parameters, test accuracy 0.943 ± 0.002, all-zero B 0.098 ± 0.000 (3 seeds, mean ± std)

| Setup | Trainable weights | Copy error | Relative error | Correlation | Rebuilt accuracy | Target size, mean abs (start -> end) |
|---|--:|--:|--:|--:|--:|--:|
| A copies B (width 50) | 5,050 | 240.6 ± 2.4 | 0.865 ± 0.010 | 0.364 ± 0.017 | 0.317 ± 0.074 | 0.0873 -> 0.0873 |
| A copies B (width 100) | 20,100 | 164.7 ± 13.4 | 0.592 ± 0.036 | 0.638 ± 0.028 | 0.639 ± 0.118 | 0.0873 -> 0.0873 |
| A copies B (width 200) | 80,200 | 76.8 ± 4.8 | 0.276 ± 0.016 | 0.851 ± 0.009 | 0.910 ± 0.011 | 0.0873 -> 0.0873 |
| (b) A copies its frozen start | 20,100 | 241.3 ± 6.8 | 0.599 ± 0.018 | 0.635 ± 0.015 | not applicable | 0.1131 -> 0.1131 |
| (a) quine, paper loss | 20,100 | 272.9 ± 5.7 | 0.635 ± 0.014 | 0.604 ± 0.012 | not applicable | 0.1131 -> 0.1114 |
| (c) quine, relative loss | 20,100 | 1065.2 ± 30.0 | 0.466 ± 0.004 | 0.731 ± 0.004 | not applicable | 0.1131 -> 0.2831 |
