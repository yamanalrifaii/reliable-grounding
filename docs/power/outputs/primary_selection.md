# Pre-registered selection of the primary (alpha, delta)

Planning scenario: p0=0.55, AUROC=0.8, binormal, n_cal=299 (clean_MedReasoner pooled), delta=0.1.
Rule: smallest alpha in [0.05, 0.1, 0.15, 0.2] with E[certified coverage] >= 0.15 and P(certified coverage > 0) >= 0.9; if none qualifies, alpha = 0.2 and the primary endpoint is flagged at risk of vacuity.

| alpha | E[cov] | P(cov>0) | P(cov>=0.10) | oracle cov | qualifies |
|---|---|---|---|---|---|
| 0.05 | 0.000 | 0.000 | 0.000 | 0.02 | no |
| 0.10 | 0.003 | 0.022 | 0.022 | 0.08 | no |
| 0.15 | 0.018 | 0.159 | 0.081 | 0.15 | no |
| 0.20 | 0.048 | 0.381 | 0.213 | 0.24 | no |

No alpha qualified: primary alpha set to the clinical maximum; vacuity risk flagged.

**Selected primary alpha = 0.20, delta = 0.10, tau = 0.5.**
