# GR evaluation

classes 6, seeds [0, 1, 2], search score all

## scene a (3 items)

| line | accuracy (mean over seeds) | sd | search winner acc | frames in answer clip |
|---|---|---|---|---|
| base_full | 0.556 | 0.157 |  |  |
| base_max | 0.333 | 0.000 |  |  |
| cnn1d_full | 0.667 | 0.000 |  |  |
| cnn1d_max | 0.667 | 0.000 |  |  |
| uniform4 | 0.667 | 0.000 |  |  |
| gr_free4 | 0.667 | 0.000 | 0.667 |  |
| gr_fill4 | 0.667 | 0.000 | 0.667 |  |
| single4 | 0.556 | 0.157 | 0.556 |  |
| agr4 | 1.000 | 0.000 |  |  |
| uni_c4 | 0.556 | 0.157 |  |  |
| gr_c4 | 0.667 | 0.000 |  |  |

| paired difference (same items) | mean | SEM | verdict (>= 0.03 and > 2 SEM) |
|---|---|---|---|
| gr_c4 - base_full | +0.111 | 0.111 | no visible difference |
| gr_c4 - base_max | +0.333 | 0.333 | no visible difference |
| gr_c4 - cnn1d_full | +0.000 | 0.000 | no visible difference |
| gr_c4 - cnn1d_max | +0.000 | 0.000 | no visible difference |
| gr_c4 - gr_free4 | +0.000 | 0.000 | no visible difference |
| gr_c4 - uni_c4 | +0.111 | 0.111 | no visible difference |
| gr_free4 - uniform4 | +0.000 | 0.000 | no visible difference |
| gr_fill4 - uniform4 | +0.000 | 0.000 | no visible difference |
| gr_free4 - base_full | +0.111 | 0.111 | no visible difference |
| gr_fill4 - base_full | +0.111 | 0.111 | no visible difference |
| gr_free4 - base_max | +0.333 | 0.333 | no visible difference |
| gr_free4 - cnn1d_full | +0.000 | 0.000 | no visible difference |
| gr_free4 - cnn1d_max | +0.000 | 0.000 | no visible difference |
| cnn1d_full - base_full | +0.111 | 0.111 | no visible difference |
| single4 - gr_free4 | -0.111 | 0.111 | no visible difference |
| gr_fill4 - gr_free4 | +0.000 | 0.000 | no visible difference |
| agr4 - gr_free4 | +0.333 | 0.333 | no visible difference |

