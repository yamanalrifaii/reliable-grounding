# Finite-sample validity checks (H3 reference, stratified draw, H5/H6 power)

Seed 20261111; start multiplier 1.5 (from power_design.csv); delta = 0.1; population = clean_MedReasoner cell structure (groups per cell CT 139, MRI 140, XR+MG 94, ENDO+DERM+FUNDUS+OCT 163, PATH 20, US 45).

## I. H3 reference: null distribution of v_hat (fraction of R = 200 splits of one dataset whose realised selective risk exceeds alpha)

200 simulated datasets per row, one unit per volume (widest case).

| p0 | AUROC | shape | alpha | mean cov | mean v | median v | q90 v | q95 v | q99 v | max v |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.55 | 0.80 | binormal | 0.20 | 0.051 | 0.067 | 0.065 | 0.100 | 0.110 | 0.130 | 0.155 |
| 0.55 | 0.80 | binormal | 0.25 | 0.100 | 0.078 | 0.075 | 0.125 | 0.130 | 0.150 | 0.160 |
| 0.55 | 0.80 | binormal | 0.30 | 0.178 | 0.097 | 0.100 | 0.140 | 0.155 | 0.180 | 0.200 |
| 0.55 | 0.85 | binormal | 0.20 | 0.143 | 0.088 | 0.090 | 0.125 | 0.130 | 0.155 | 0.165 |
| 0.55 | 0.85 | binormal | 0.25 | 0.233 | 0.108 | 0.110 | 0.145 | 0.155 | 0.175 | 0.190 |
| 0.55 | 0.85 | binormal | 0.30 | 0.333 | 0.125 | 0.128 | 0.160 | 0.170 | 0.185 | 0.200 |
| 0.55 | 0.90 | binormal | 0.20 | 0.293 | 0.117 | 0.120 | 0.150 | 0.165 | 0.175 | 0.195 |
| 0.55 | 0.90 | binormal | 0.25 | 0.378 | 0.127 | 0.130 | 0.160 | 0.165 | 0.185 | 0.210 |
| 0.55 | 0.90 | binormal | 0.30 | 0.455 | 0.136 | 0.135 | 0.170 | 0.180 | 0.215 | 0.240 |
| 0.65 | 0.90 | binormal | 0.20 | 0.146 | 0.094 | 0.095 | 0.130 | 0.140 | 0.160 | 0.165 |
| 0.65 | 0.90 | binormal | 0.25 | 0.213 | 0.112 | 0.115 | 0.150 | 0.155 | 0.180 | 0.195 |
| 0.65 | 0.90 | binormal | 0.30 | 0.279 | 0.126 | 0.125 | 0.160 | 0.170 | 0.185 | 0.215 |
| 0.50 | 0.85 | binormal | 0.20 | 0.206 | 0.099 | 0.100 | 0.145 | 0.155 | 0.170 | 0.195 |
| 0.50 | 0.85 | binormal | 0.25 | 0.320 | 0.116 | 0.120 | 0.155 | 0.160 | 0.180 | 0.190 |
| 0.50 | 0.85 | binormal | 0.30 | 0.430 | 0.130 | 0.130 | 0.165 | 0.180 | 0.205 | 0.210 |
| 0.55 | 0.90 | confident_errors | 0.20 | 0.020 | 0.035 | 0.035 | 0.065 | 0.080 | 0.100 | 0.130 |
| 0.55 | 0.90 | confident_errors | 0.25 | 0.058 | 0.037 | 0.030 | 0.070 | 0.085 | 0.110 | 0.150 |
| 0.55 | 0.90 | confident_errors | 0.30 | 0.122 | 0.055 | 0.050 | 0.100 | 0.110 | 0.150 | 0.175 |
| 0.55 | 0.75 | light_tailed_errors | 0.20 | 0.187 | 0.109 | 0.110 | 0.140 | 0.150 | 0.160 | 0.170 |
| 0.55 | 0.75 | light_tailed_errors | 0.25 | 0.240 | 0.124 | 0.125 | 0.155 | 0.165 | 0.185 | 0.210 |
| 0.55 | 0.75 | light_tailed_errors | 0.30 | 0.293 | 0.135 | 0.133 | 0.175 | 0.180 | 0.200 | 0.210 |
| 0.55 | 0.85 | light_tailed_errors | 0.20 | 0.320 | 0.124 | 0.125 | 0.155 | 0.165 | 0.180 | 0.190 |
| 0.55 | 0.85 | light_tailed_errors | 0.25 | 0.366 | 0.129 | 0.125 | 0.165 | 0.175 | 0.190 | 0.195 |
| 0.55 | 0.85 | light_tailed_errors | 0.30 | 0.415 | 0.136 | 0.135 | 0.170 | 0.180 | 0.190 | 0.200 |

Rows with mean coverage >= 0.05: 23. Largest 95th percentile of v_hat: **0.180**; largest 99th percentile: **0.215**. These are the H3 thresholds (plan S10.9).

## J. Stratified fixed-count calibration vs i.i.d. draw (true violation rate, infinite deployment)

4000 calibration draws per row; z = (violation - delta) in Monte Carlo s.e.

| scenario | design | alpha | n_cal | mean cov | true violation | z vs delta |
|---|---|---|---|---|---|---|
| homogeneous | stratified floor(G_c/2) | 0.20 | 299 | 0.138 | 0.0455 | -11.49 |
| homogeneous | stratified floor(G_c/2) | 0.25 | 299 | 0.229 | 0.0440 | -11.81 |
| homogeneous | stratified floor(G_c/2) | 0.30 | 299 | 0.335 | 0.0592 | -8.59 |
| homogeneous | iid (same total) | 0.20 | 299 | 0.139 | 0.0437 | -11.86 |
| homogeneous | iid (same total) | 0.25 | 299 | 0.229 | 0.0510 | -10.33 |
| homogeneous | iid (same total) | 0.30 | 299 | 0.334 | 0.0607 | -8.27 |
| heterogeneous rates | stratified floor(G_c/2) | 0.20 | 299 | 0.096 | 0.0413 | -12.39 |
| heterogeneous rates | stratified floor(G_c/2) | 0.25 | 299 | 0.173 | 0.0525 | -10.01 |
| heterogeneous rates | stratified floor(G_c/2) | 0.30 | 299 | 0.270 | 0.0512 | -10.28 |
| heterogeneous rates | iid (same total) | 0.20 | 299 | 0.093 | 0.0340 | -13.91 |
| heterogeneous rates | iid (same total) | 0.25 | 299 | 0.169 | 0.0478 | -11.02 |
| heterogeneous rates | iid (same total) | 0.30 | 299 | 0.273 | 0.0553 | -9.43 |
| rates + confident high-risk cells | stratified floor(G_c/2) | 0.20 | 299 | 0.068 | 0.0262 | -15.55 |
| rates + confident high-risk cells | stratified floor(G_c/2) | 0.25 | 299 | 0.132 | 0.0370 | -13.28 |
| rates + confident high-risk cells | stratified floor(G_c/2) | 0.30 | 299 | 0.227 | 0.0573 | -9.01 |
| rates + confident high-risk cells | iid (same total) | 0.20 | 299 | 0.070 | 0.0262 | -15.55 |
| rates + confident high-risk cells | iid (same total) | 0.25 | 299 | 0.134 | 0.0325 | -14.23 |
| rates + confident high-risk cells | iid (same total) | 0.30 | 299 | 0.231 | 0.0558 | -9.33 |
| adversarial: odd-G cells high-risk | stratified floor(G_c/2) | 0.20 | 299 | 0.013 | 0.0177 | -17.34 |
| adversarial: odd-G cells high-risk | stratified floor(G_c/2) | 0.25 | 299 | 0.028 | 0.0210 | -16.65 |
| adversarial: odd-G cells high-risk | stratified floor(G_c/2) | 0.30 | 299 | 0.055 | 0.0227 | -16.29 |
| adversarial: odd-G cells high-risk | iid (same total) | 0.20 | 299 | 0.014 | 0.0238 | -16.07 |
| adversarial: odd-G cells high-risk | iid (same total) | 0.25 | 299 | 0.029 | 0.0240 | -16.02 |
| adversarial: odd-G cells high-risk | iid (same total) | 0.30 | 299 | 0.058 | 0.0305 | -14.65 |

Largest z over stratified rows: -8.59.

## K. Approximate power of the per-cell excess-risk test (H5/H6; alpha = 0.20, one-sided)

Normal approximation; effective n = answered volumes of the cell (coverage x groups). 'Holm first' uses level 0.05/6, 'unadjusted' 0.05 (Holm's last step).

| cell | groups | deployment volumes | coverage | answered volumes | true excess | power (Holm first) | power (unadjusted) |
|---|---|---|---|---|---|---|---|
| CT | 139 | 70 | 0.20 | 27.8 | 0.10 | 0.11 | 0.31 |
| CT | 139 | 70 | 0.20 | 27.8 | 0.20 | 0.40 | 0.69 |
| CT | 139 | 70 | 0.40 | 55.6 | 0.10 | 0.22 | 0.49 |
| CT | 139 | 70 | 0.40 | 55.6 | 0.20 | 0.74 | 0.92 |
| MRI | 140 | 70 | 0.20 | 28.0 | 0.10 | 0.11 | 0.31 |
| MRI | 140 | 70 | 0.20 | 28.0 | 0.20 | 0.41 | 0.70 |
| MRI | 140 | 70 | 0.40 | 56.0 | 0.10 | 0.22 | 0.50 |
| MRI | 140 | 70 | 0.40 | 56.0 | 0.20 | 0.75 | 0.92 |
| XR+MG | 94 | 47 | 0.20 | 18.8 | 0.10 | 0.07 | 0.24 |
| XR+MG | 94 | 47 | 0.20 | 18.8 | 0.20 | 0.27 | 0.55 |
| XR+MG | 94 | 47 | 0.40 | 37.6 | 0.10 | 0.15 | 0.38 |
| XR+MG | 94 | 47 | 0.40 | 37.6 | 0.20 | 0.54 | 0.80 |
| ENDO+DERM+FUNDUS+OCT | 163 | 82 | 0.20 | 32.6 | 0.10 | 0.13 | 0.34 |
| ENDO+DERM+FUNDUS+OCT | 163 | 82 | 0.20 | 32.6 | 0.20 | 0.47 | 0.75 |
| ENDO+DERM+FUNDUS+OCT | 163 | 82 | 0.40 | 65.2 | 0.10 | 0.26 | 0.55 |
| ENDO+DERM+FUNDUS+OCT | 163 | 82 | 0.40 | 65.2 | 0.20 | 0.82 | 0.95 |
| PATH | 20 | 10 | 0.20 | 4.0 | 0.10 | 0.03 | 0.11 |
| PATH | 20 | 10 | 0.20 | 4.0 | 0.20 | 0.06 | 0.20 |
| PATH | 20 | 10 | 0.40 | 8.0 | 0.10 | 0.04 | 0.15 |
| PATH | 20 | 10 | 0.40 | 8.0 | 0.20 | 0.11 | 0.31 |
| US | 45 | 23 | 0.20 | 9.0 | 0.10 | 0.04 | 0.16 |
| US | 45 | 23 | 0.20 | 9.0 | 0.20 | 0.12 | 0.34 |
| US | 45 | 23 | 0.40 | 18.0 | 0.10 | 0.07 | 0.24 |
| US | 45 | 23 | 0.40 | 18.0 | 0.20 | 0.25 | 0.53 |
