B: 19,885 parameters, test accuracy 0.943 ± 0.002, all-zero B 0.098 ± 0.000 (3 seeds, mean ± std)

| Setup | Trainable weights | Copy error | Relative error | Correlation | Rebuilt accuracy | Target size, mean abs (start -> end) |
|---|--:|--:|--:|--:|--:|--:|
| A copies B (width 50) | 5,050 | 249.9 ± 4.5 | 0.899 ± 0.004 | 0.315 ± 0.009 | 0.187 ± 0.047 | 0.0873 -> 0.0873 |
| A copies B (width 100) | 20,100 | 228.4 ± 8.1 | 0.821 ± 0.011 | 0.421 ± 0.012 | 0.271 ± 0.051 | 0.0873 -> 0.0873 |
| A copies B (width 200) | 80,200 | 249.1 ± 19.1 | 0.895 ± 0.049 | 0.321 ± 0.076 | 0.223 ± 0.015 | 0.0873 -> 0.0873 |
| (b) A copies its frozen start | 20,100 | 341.5 ± 7.1 | 0.847 ± 0.018 | 0.392 ± 0.024 | not applicable | 0.1131 -> 0.1131 |
| (a) quine, paper loss | 20,100 | 180.6 ± 9.1 | 0.874 ± 0.023 | 0.350 ± 0.035 | not applicable | 0.1131 -> 0.0703 |
| (c) quine, relative loss | 20,100 | 2078.2 ± 78.5 | 0.366 ± 0.012 | 0.799 ± 0.007 | not applicable | 0.1131 -> 0.4492 |
