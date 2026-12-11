# Base error rate P(Dice < tau) implied by the reported mean Dice

Ranges are min-max over the shape parameters of each family (mixture: mu_hit in {0.65, 0.75, 0.85}, kappa in {4, 8, 16}; unimodal Beta: kappa in {1, 2, 4}).

| family | mean Dice | tau=0.1 | tau=0.3 | tau=0.5 | tau=0.7 | tau=0.9 |
|---|---|---|---|---|---|---|
| mixture | 0.378 | 0.41-0.54 | 0.44-0.58 | 0.50-0.59 | 0.60-0.80 | 0.78-1.00 |
| mixture | 0.340 | 0.47-0.59 | 0.50-0.62 | 0.55-0.64 | 0.65-0.82 | 0.81-1.00 |
| mixture | 0.300 | 0.53-0.63 | 0.56-0.67 | 0.61-0.69 | 0.69-0.84 | 0.83-1.00 |
| unimodal | 0.378 | 0.10-0.33 | 0.41-0.51 | 0.64-0.71 | 0.76-0.91 | 0.88-0.99 |
| unimodal | 0.340 | 0.13-0.38 | 0.48-0.56 | 0.68-0.76 | 0.79-0.93 | 0.91-1.00 |
| unimodal | 0.300 | 0.18-0.43 | 0.56-0.61 | 0.73-0.82 | 0.82-0.95 | 0.92-1.00 |

Planning values used by power_ltt.py: tau = 0.5 -> p0 = 0.55 (mixture, reported mean);
pessimistic p0 = 0.65 (clean items, mean Dice ~0.30-0.34); tau = 0.3 -> p0 = 0.50; tau = 0.7 -> p0 = 0.70.
