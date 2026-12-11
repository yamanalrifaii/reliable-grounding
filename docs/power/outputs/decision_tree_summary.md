# Decision-tree planning numbers (branches, frontier, other guarantees, H6c power)

Seed 20261117; start multiplier 1.5; alpha = 0.2, delta = 0.1, tau = 0.5 unless stated; population = clean_MedReasoner after rule V (601 volume groups, n_cal = 299).

## L. Probability of each branch of the decision tree (plan S14.1)

200 simulated datasets per row, each run through R = 200 splits. C = mean certified coverage over splits; f = fraction of splits that certify anything. A: C >= 0.1 and f >= 0.5; B: C >= 0.02 and f >= 0.5, not A; C: otherwise.

| p0 | AUROC | shape | mean C | C q10-q90 | mean f | P(A) | P(B) | P(C, vacuous) |
|---|---|---|---|---|---|---|---|---|
| 0.55 | 0.70 | binormal | 0.003 | 0.000-0.008 | 0.03 | 0.00 | 0.01 | 0.99 |
| 0.55 | 0.75 | binormal | 0.013 | 0.000-0.036 | 0.14 | 0.01 | 0.03 | 0.96 |
| 0.55 | 0.80 | binormal | 0.049 | 0.006-0.093 | 0.37 | 0.07 | 0.26 | 0.68 |
| 0.55 | 0.85 | binormal | 0.134 | 0.049-0.227 | 0.62 | 0.60 | 0.07 | 0.33 |
| 0.55 | 0.90 | binormal | 0.283 | 0.177-0.385 | 0.82 | 0.96 | 0.00 | 0.04 |
| 0.55 | 0.80 | confident_errors | 0.008 | 0.000-0.022 | 0.08 | 0.00 | 0.01 | 0.99 |
| 0.55 | 0.90 | confident_errors | 0.029 | 0.001-0.073 | 0.14 | 0.05 | 0.01 | 0.94 |
| 0.55 | 0.75 | light_tailed_errors | 0.187 | 0.133-0.236 | 0.90 | 0.97 | 0.03 | 0.00 |
| 0.55 | 0.80 | light_tailed_errors | 0.255 | 0.203-0.304 | 0.92 | 1.00 | 0.00 | 0.00 |
| 0.65 | 0.80 | binormal | 0.016 | 0.001-0.042 | 0.17 | 0.00 | 0.10 | 0.91 |
| 0.65 | 0.90 | binormal | 0.149 | 0.069-0.216 | 0.75 | 0.79 | 0.09 | 0.12 |

## M. Certified-coverage frontier (plan S10.8a): simultaneous bounds at level 1 - delta/40

n_cal = 299, binormal, 2000 calibration draws. Median U(tau, c) (true selective risk in brackets).

| AUROC | tau (p0) | c=0.05 | c=0.10 | c=0.15 | c=0.20 | c=0.30 | c=0.40 | c=0.50 | c=0.60 | c=0.80 | c=1.00 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.70 | 0.1 (0.47) | 0.52 (0.15) | 0.44 (0.18) | 0.42 (0.21) | 0.41 (0.23) | 0.41 (0.27) | 0.43 (0.30) | 0.44 (0.33) | 0.46 (0.35) | 0.50 (0.41) | 0.55 (0.47) |
| 0.70 | 0.3 (0.50) | 0.54 (0.17) | 0.46 (0.20) | 0.44 (0.23) | 0.44 (0.25) | 0.44 (0.29) | 0.46 (0.33) | 0.47 (0.36) | 0.49 (0.38) | 0.53 (0.44) | 0.58 (0.50) |
| 0.70 | 0.5 (0.55) | 0.59 (0.20) | 0.51 (0.24) | 0.49 (0.27) | 0.49 (0.30) | 0.50 (0.34) | 0.51 (0.38) | 0.53 (0.41) | 0.55 (0.44) | 0.59 (0.49) | 0.63 (0.55) |
| 0.70 | 0.7 (0.70) | 0.72 (0.34) | 0.66 (0.40) | 0.65 (0.44) | 0.65 (0.47) | 0.66 (0.51) | 0.68 (0.55) | 0.69 (0.58) | 0.71 (0.61) | 0.74 (0.65) | 0.77 (0.70) |
| 0.80 | 0.1 (0.47) | 0.41 (0.05) | 0.31 (0.08) | 0.28 (0.10) | 0.28 (0.12) | 0.30 (0.16) | 0.32 (0.20) | 0.36 (0.25) | 0.39 (0.29) | 0.47 (0.38) | 0.55 (0.47) |
| 0.80 | 0.3 (0.50) | 0.42 (0.06) | 0.32 (0.09) | 0.31 (0.12) | 0.31 (0.14) | 0.32 (0.19) | 0.35 (0.23) | 0.39 (0.28) | 0.43 (0.32) | 0.50 (0.41) | 0.58 (0.50) |
| 0.80 | 0.5 (0.55) | 0.45 (0.08) | 0.36 (0.11) | 0.34 (0.14) | 0.35 (0.17) | 0.37 (0.23) | 0.41 (0.28) | 0.45 (0.33) | 0.48 (0.38) | 0.56 (0.47) | 0.63 (0.55) |
| 0.80 | 0.7 (0.70) | 0.54 (0.16) | 0.50 (0.23) | 0.50 (0.28) | 0.52 (0.33) | 0.56 (0.40) | 0.60 (0.46) | 0.63 (0.52) | 0.67 (0.56) | 0.72 (0.64) | 0.77 (0.70) |
| 0.90 | 0.1 (0.47) | 0.35 (0.01) | 0.21 (0.02) | 0.17 (0.03) | 0.16 (0.04) | 0.17 (0.06) | 0.20 (0.10) | 0.25 (0.15) | 0.31 (0.22) | 0.44 (0.35) | 0.55 (0.47) |
| 0.90 | 0.3 (0.50) | 0.35 (0.01) | 0.21 (0.02) | 0.18 (0.03) | 0.17 (0.04) | 0.19 (0.08) | 0.23 (0.12) | 0.29 (0.18) | 0.35 (0.25) | 0.48 (0.39) | 0.58 (0.50) |
| 0.90 | 0.5 (0.55) | 0.35 (0.01) | 0.22 (0.03) | 0.20 (0.04) | 0.20 (0.06) | 0.23 (0.11) | 0.28 (0.17) | 0.35 (0.24) | 0.42 (0.31) | 0.54 (0.45) | 0.63 (0.55) |
| 0.90 | 0.7 (0.70) | 0.39 (0.04) | 0.30 (0.07) | 0.31 (0.12) | 0.34 (0.17) | 0.42 (0.27) | 0.50 (0.37) | 0.57 (0.45) | 0.63 (0.52) | 0.71 (0.63) | 0.77 (0.70) |

Certified coverage c*(tau, alpha) read off the simultaneous frontier (mean over draws; P[c* > 0] in brackets):

| AUROC | tau | alpha=0.10 | alpha=0.20 | alpha=0.30 | alpha=0.40 |
|---|---|---|---|---|---|
| 0.70 | 0.1 | 0.00 (0.00) | 0.00 (0.00) | 0.02 (0.09) | 0.22 (0.64) |
| 0.70 | 0.3 | 0.00 (0.00) | 0.00 (0.00) | 0.01 (0.05) | 0.12 (0.45) |
| 0.70 | 0.5 | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.01) | 0.03 (0.19) |
| 0.70 | 0.7 | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.01) |
| 0.80 | 0.1 | 0.00 (0.00) | 0.03 (0.15) | 0.24 (0.80) | 0.54 (1.00) |
| 0.80 | 0.3 | 0.00 (0.00) | 0.01 (0.09) | 0.16 (0.66) | 0.47 (0.99) |
| 0.80 | 0.5 | 0.00 (0.00) | 0.00 (0.03) | 0.07 (0.38) | 0.31 (0.92) |
| 0.80 | 0.7 | 0.00 (0.00) | 0.00 (0.00) | 0.00 (0.02) | 0.02 (0.21) |
| 0.90 | 0.1 | 0.02 (0.09) | 0.32 (0.93) | 0.53 (1.00) | 0.62 (1.00) |
| 0.90 | 0.3 | 0.01 (0.05) | 0.26 (0.88) | 0.47 (1.00) | 0.59 (1.00) |
| 0.90 | 0.5 | 0.00 (0.02) | 0.16 (0.70) | 0.38 (1.00) | 0.53 (1.00) |
| 0.90 | 0.7 | 0.00 (0.00) | 0.01 (0.10) | 0.10 (0.62) | 0.22 (0.97) |

## N. Guarantees with different semantics (plan S10.10), p0 = 0.55, n_cal = 299

Coverage = fraction of the deployment population answered (Conformal Alignment: fraction of a 302-item test batch selected). 'Risk' = mean population selective risk at the selected rule (Conformal Alignment: mean FDP). Random-signal coverage = what a useless score reaches.

| shape | AUROC | method | level | mean coverage | P(cov > 0) | risk among answered | random-signal coverage |
|---|---|---|---|---|---|---|---|
| binormal | 0.70 | LTT selective risk (primary) | 0.20 | 0.00 | 0.04 | 0.23 | 0.00 |
| binormal | 0.70 | CRC joint risk | 0.05 | 0.17 | 1.00 | 0.28 | 0.09 |
| binormal | 0.70 | CRC joint risk | 0.10 | 0.29 | 1.00 | 0.34 | 0.18 |
| binormal | 0.70 | Conformal Alignment FDR | 0.20 | 0.08 |  | 0.16 | 0.00 |
| binormal | 0.80 | LTT selective risk (primary) | 0.20 | 0.05 | 0.39 | 0.13 | 0.00 |
| binormal | 0.80 | CRC joint risk | 0.05 | 0.24 | 1.00 | 0.20 | 0.09 |
| binormal | 0.80 | CRC joint risk | 0.10 | 0.37 | 1.00 | 0.26 | 0.18 |
| binormal | 0.80 | Conformal Alignment FDR | 0.20 | 0.25 |  | 0.20 | 0.00 |
| binormal | 0.90 | LTT selective risk (primary) | 0.20 | 0.30 | 0.86 | 0.14 | 0.00 |
| binormal | 0.90 | CRC joint risk | 0.05 | 0.35 | 1.00 | 0.14 | 0.09 |
| binormal | 0.90 | CRC joint risk | 0.10 | 0.46 | 1.00 | 0.21 | 0.18 |
| binormal | 0.90 | Conformal Alignment FDR | 0.20 | 0.45 |  | 0.20 | 0.00 |
| confident_errors | 0.70 | LTT selective risk (primary) | 0.20 | 0.00 | 0.02 | 0.26 | 0.00 |
| confident_errors | 0.70 | CRC joint risk | 0.05 | 0.16 | 1.00 | 0.30 | 0.09 |
| confident_errors | 0.70 | CRC joint risk | 0.10 | 0.28 | 1.00 | 0.34 | 0.18 |
| confident_errors | 0.70 | Conformal Alignment FDR | 0.20 | 0.06 |  | 0.14 | 0.00 |
| confident_errors | 0.80 | LTT selective risk (primary) | 0.20 | 0.01 | 0.08 | 0.19 | 0.00 |
| confident_errors | 0.80 | CRC joint risk | 0.05 | 0.22 | 1.00 | 0.22 | 0.09 |
| confident_errors | 0.80 | CRC joint risk | 0.10 | 0.36 | 1.00 | 0.27 | 0.18 |
| confident_errors | 0.80 | Conformal Alignment FDR | 0.20 | 0.18 |  | 0.19 | 0.00 |
| confident_errors | 0.90 | LTT selective risk (primary) | 0.20 | 0.02 | 0.12 | 0.16 | 0.00 |
| confident_errors | 0.90 | CRC joint risk | 0.05 | 0.30 | 1.00 | 0.16 | 0.09 |
| confident_errors | 0.90 | CRC joint risk | 0.10 | 0.48 | 1.00 | 0.20 | 0.18 |
| confident_errors | 0.90 | Conformal Alignment FDR | 0.20 | 0.44 |  | 0.20 | 0.00 |

## O. Approximate power of H6c (U-MRG-6K super-category shift; one-sided, level 0.05)

Normal approximation; effective n = coverage x target-half volume groups (as Table K of validity_summary.md).

| population | target groups | coverage | answered volumes | true excess | power |
|---|---|---|---|---|---|
| clean_MedReasoner pooled | 223 | 0.20 | 44.6 | 0.10 | 0.43 |
| clean_MedReasoner pooled | 223 | 0.20 | 44.6 | 0.20 | 0.86 |
| clean_MedReasoner pooled | 223 | 0.40 | 89.2 | 0.10 | 0.66 |
| clean_MedReasoner pooled | 223 | 0.40 | 89.2 | 0.20 | 0.99 |
| clean_MedReasoner MRI only | 61 | 0.20 | 12.2 | 0.10 | 0.19 |
| clean_MedReasoner MRI only | 61 | 0.20 | 12.2 | 0.20 | 0.41 |
| clean_MedReasoner MRI only | 61 | 0.40 | 24.4 | 0.10 | 0.29 |
| clean_MedReasoner MRI only | 61 | 0.40 | 24.4 | 0.20 | 0.64 |
| full pooled (leaky, descriptive) | 337 | 0.20 | 67.4 | 0.10 | 0.56 |
| full pooled (leaky, descriptive) | 337 | 0.20 | 67.4 | 0.20 | 0.96 |
| full pooled (leaky, descriptive) | 337 | 0.40 | 134.8 | 0.10 | 0.81 |
| full pooled (leaky, descriptive) | 337 | 0.40 | 134.8 | 0.20 | 1.00 |
