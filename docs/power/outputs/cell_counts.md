# Calibration cell sizes (group6, one item per volume)

Cells: items / volume groups / calibration n (= floor(groups/2) per cell, one item per calibration volume; stratified 50/50 volume split).

| subset | CT | MRI | XR+MG | ENDO+DERM+FUNDUS+OCT | PATH | US | POOLED |
|---|---|---|---|---|---|---|---|
| full | 804 / 268 / **134** | 681 / 221 / **110** | 349 / 174 / **87** | 347 / 176 / **88** | 166 / 40 / **20** | 133 / 89 / **44** | 2480 / 968 / **483** |
| MedReasoner_trainvol_removed | 359 / 139 / **69** | 517 / 140 / **70** | 349 / 174 / **87** | 215 / 163 / **81** | 165 / 39 / **19** | 116 / 74 / **37** | 1721 / 729 / **363** |
| clean_MedReasoner | 359 / 139 / **69** | 517 / 140 / **70** | 188 / 94 / **47** | 215 / 163 / **81** | 59 / 20 / **10** | 87 / 45 / **22** | 1425 / 601 / **299** |
| clean_MedPLIB | 266 / 129 / **64** | 400 / 137 / **68** | 296 / 141 / **70** | 307 / 157 / **78** | 166 / 40 / **20** | 114 / 70 / **35** | 1549 / 674 / **335** |
| clean_BiomedParse | 768 / 253 / **126** | 630 / 208 / **104** | 311 / 154 / **77** | 270 / 117 / **58** | 166 / 40 / **20** | 133 / 89 / **44** | 2278 / 861 / **429** |
| clean_shared_strict | 117 / 63 / **31** | 289 / 87 / **43** | 97 / 41 / **20** | 120 / 88 / **44** | 59 / 20 / **10** | 87 / 45 / **22** | 769 / 344 / **170** |
| clean_MedReasoner_novideo | 359 / 139 / **69** | 517 / 140 / **70** | 188 / 94 / **47** | 152 / 106 / **53** | 59 / 20 / **10** | 87 / 45 / **22** | 1362 / 544 / **271** |
| clean_shared_strict_novideo | 117 / 63 / **31** | 289 / 87 / **43** | 97 / 41 / **20** | 97 / 66 / **33** | 59 / 20 / **10** | 87 / 45 / **22** | 746 / 322 / **159** |

## m0(alpha, delta): answered calibration items needed with zero errors

| alpha | m0 (delta=0.05) | m0 (delta=0.10) |
|---|---|---|
| 0.05 | 59 | 45 |
| 0.10 | 29 | 22 |
| 0.15 | 19 | 15 |
| 0.20 | 14 | 11 |
| 0.25 | 11 | 9 |
| 0.30 | 9 | 7 |

A cell can certify a non-zero coverage c only if c * n_cal >= m0, so cells with
n_cal < m0 are uncertifiable at that (alpha, delta) whatever the signal.
