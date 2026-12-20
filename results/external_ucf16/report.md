# GR evaluation

classes 6, seeds [0, 1, 2], search score all

## scene a (16 items)

| line | accuracy (mean over seeds) | sd | search winner acc | frames in answer clip |
|---|---|---|---|---|
| base_full | 0.812 | 0.000 |  |  |
| base_max | 0.771 | 0.029 |  |  |
| cnn1d_full | 0.812 | 0.000 |  |  |
| cnn1d_max | 0.812 | 0.000 |  |  |
| uniform4 | 0.854 | 0.029 |  |  |
| gr_free4 | 0.875 | 0.000 | 0.854 |  |
| gr_fill4 | 0.896 | 0.029 | 0.854 |  |
| single4 | 0.875 | 0.000 | 0.854 |  |
| agr4 | 0.979 | 0.029 |  |  |
| uni_c4 | 0.833 | 0.029 |  |  |
| gr_c4 | 0.833 | 0.029 |  |  |

| paired difference (same items) | mean | SEM | verdict (>= 0.03 and > 2 SEM) |
|---|---|---|---|
| gr_c4 - base_full | +0.021 | 0.083 | no visible difference |
| gr_c4 - base_max | +0.062 | 0.102 | no visible difference |
| gr_c4 - cnn1d_full | +0.021 | 0.021 | no visible difference |
| gr_c4 - cnn1d_max | +0.021 | 0.021 | no visible difference |
| gr_c4 - gr_free4 | -0.042 | 0.042 | no visible difference |
| gr_c4 - uni_c4 | +0.000 | 0.000 | no visible difference |
| gr_free4 - uniform4 | +0.021 | 0.021 | no visible difference |
| gr_fill4 - uniform4 | +0.042 | 0.042 | no visible difference |
| gr_free4 - base_full | +0.062 | 0.070 | no visible difference |
| gr_fill4 - base_full | +0.083 | 0.065 | no visible difference |
| gr_free4 - base_max | +0.104 | 0.090 | no visible difference |
| gr_free4 - cnn1d_full | +0.062 | 0.062 | no visible difference |
| gr_free4 - cnn1d_max | +0.062 | 0.062 | no visible difference |
| cnn1d_full - base_full | +0.000 | 0.096 | no visible difference |
| single4 - gr_free4 | +0.000 | 0.000 | no visible difference |
| gr_fill4 - gr_free4 | +0.021 | 0.037 | no visible difference |
| agr4 - gr_free4 | +0.104 | 0.073 | no visible difference |

