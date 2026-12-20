# GR evaluation

classes 6, seeds [0, 1, 2], search score all

## scene a (26 items)

| line | accuracy (mean over seeds) | sd | search winner acc | frames in answer clip |
|---|---|---|---|---|
| base_full | 0.949 | 0.036 |  |  |
| base_max | 0.949 | 0.036 |  |  |
| cnn1d_full | 0.936 | 0.018 |  |  |
| cnn1d_max | 0.949 | 0.018 |  |  |
| uniform4 | 0.949 | 0.018 |  |  |
| gr_free4 | 0.962 | 0.031 | 0.962 |  |
| gr_fill4 | 0.974 | 0.018 | 0.987 |  |
| single4 | 0.962 | 0.031 | 0.962 |  |
| agr4 | 1.000 | 0.000 |  |  |
| uni_c4 | 0.897 | 0.036 |  |  |
| gr_c4 | 0.923 | 0.000 |  |  |

| paired difference (same items) | mean | SEM | verdict (>= 0.03 and > 2 SEM) |
|---|---|---|---|
| gr_c4 - base_full | -0.026 | 0.018 | no visible difference |
| gr_c4 - base_max | -0.026 | 0.018 | no visible difference |
| gr_c4 - cnn1d_full | -0.013 | 0.013 | no visible difference |
| gr_c4 - cnn1d_max | -0.026 | 0.026 | no visible difference |
| gr_c4 - gr_free4 | -0.038 | 0.028 | no visible difference |
| gr_c4 - uni_c4 | +0.026 | 0.018 | no visible difference |
| gr_free4 - uniform4 | +0.013 | 0.022 | no visible difference |
| gr_fill4 - uniform4 | +0.026 | 0.049 | no visible difference |
| gr_free4 - base_full | +0.013 | 0.013 | no visible difference |
| gr_fill4 - base_full | +0.026 | 0.045 | no visible difference |
| gr_free4 - base_max | +0.013 | 0.013 | no visible difference |
| gr_free4 - cnn1d_full | +0.026 | 0.026 | no visible difference |
| gr_free4 - cnn1d_max | +0.013 | 0.029 | no visible difference |
| cnn1d_full - base_full | -0.013 | 0.013 | no visible difference |
| single4 - gr_free4 | +0.000 | 0.000 | no visible difference |
| gr_fill4 - gr_free4 | +0.013 | 0.039 | no visible difference |
| agr4 - gr_free4 | +0.038 | 0.028 | no visible difference |

## scene b (18 items)

| line | accuracy (mean over seeds) | sd | search winner acc | frames in answer clip |
|---|---|---|---|---|
| base_full | 0.833 | 0.079 |  |  |
| base_max | 0.926 | 0.052 |  |  |
| cnn1d_full | 0.796 | 0.026 |  |  |
| cnn1d_max | 0.926 | 0.026 |  |  |
| uniform4 | 0.444 | 0.000 |  | 1.33 |
| gr_free4 | 0.926 | 0.026 | 0.889 | 3.59 |
| gr_fill4 | 0.870 | 0.052 | 0.889 | 3.46 |
| single4 | 0.963 | 0.026 | 0.944 | 3.80 |
| agr4 | 1.000 | 0.000 |  | 3.81 |
| evid4 | 0.981 | 0.026 |  | 4.00 |
| uni_c4 | 0.593 | 0.026 |  | 1.33 |
| gr_c4 | 0.907 | 0.026 |  | 3.98 |

| paired difference (same items) | mean | SEM | verdict (>= 0.03 and > 2 SEM) |
|---|---|---|---|
| gr_c4 - base_full | +0.074 | 0.069 | no visible difference |
| gr_c4 - base_max | -0.019 | 0.019 | no visible difference |
| gr_c4 - cnn1d_full | +0.111 | 0.076 | no visible difference |
| gr_c4 - cnn1d_max | -0.019 | 0.019 | no visible difference |
| gr_c4 - gr_free4 | -0.019 | 0.042 | no visible difference |
| gr_c4 - uni_c4 | +0.315 | 0.099 | better |
| gr_free4 - uniform4 | +0.481 | 0.112 | better |
| gr_fill4 - uniform4 | +0.426 | 0.114 | better |
| gr_free4 - base_full | +0.093 | 0.070 | no visible difference |
| gr_fill4 - base_full | +0.037 | 0.093 | no visible difference |
| gr_free4 - base_max | -0.000 | 0.027 | no visible difference |
| gr_free4 - cnn1d_full | +0.130 | 0.086 | no visible difference |
| gr_free4 - cnn1d_max | -0.000 | 0.047 | no visible difference |
| cnn1d_full - base_full | -0.037 | 0.025 | no visible difference |
| single4 - gr_free4 | +0.037 | 0.025 | no visible difference |
| gr_fill4 - gr_free4 | -0.056 | 0.040 | no visible difference |
| agr4 - gr_free4 | +0.074 | 0.043 | no visible difference |

