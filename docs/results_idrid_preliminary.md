# Trust Before Triage: preliminary results (APTOS test + IDRiD; Messidor-2 pending)

**Headline (pre-registered rule):** Mixed: the ranking depends on backbone or site; report per condition

- Deep Ensemble: better x1, inconclusive x1
- MC-Dropout: better x1, tie x1
- Temp Scaling: better x1, tie x1

**Deployment choice:** {'method': 'MC-Dropout', 'backbone': 'convnext_t'}


## effb0 / test

| Method | Score | QWK | ECE | AURC | RefAUC | ReferralRate | RefSensitivity | MissedReferable |
|---|---|---|---|---|---|---|---|---|
| Softmax | maxprob | 0.900 | 0.110 | 0.052 | 0.976 | 0.499 | 0.976 | 5 |
| Temp Scaling | maxprob | 0.900 | 0.037 | 0.055 | 0.975 | 0.482 | 0.961 | 8 |
| MC-Dropout | mi | 0.901 | 0.109 | 0.045 | 0.976 | 0.497 | 0.990 | 2 |
| Deep Ensemble | maxprob | 0.897 | 0.089 | 0.045 | 0.979 | 0.482 | 0.980 | 4 |

**vs Softmax (paired bootstrap, pre-registered margins):**

| Method | Metric | Verdict | Diff | Diff_lo | Diff_hi |
|---|---|---|---|---|---|
| Temp Scaling | AURC | tie | 0.0027 | 0.0013 | 0.0045 |
| Temp Scaling | ECE | better | -0.0645 | -0.0829 | -0.0364 |
| Temp Scaling | RefSensitivity | inconclusive | -0.0146 | -0.0327 | 0.0000 |
| Temp Scaling | RefAUC | tie | -0.0006 | -0.0019 | 0.0004 |
| MC-Dropout | AURC | better | -0.0072 | -0.0118 | -0.0037 |
| MC-Dropout | ECE | tie | -0.0010 | -0.0063 | 0.0054 |
| MC-Dropout | RefSensitivity | inconclusive | 0.0144 | 0.0000 | 0.0338 |
| MC-Dropout | RefAUC | tie | 0.0003 | -0.0002 | 0.0013 |
| Deep Ensemble | AURC | inconclusive | -0.0072 | -0.0195 | 0.0012 |
| Deep Ensemble | ECE | better | -0.0191 | -0.0391 | -0.0009 |
| Deep Ensemble | RefSensitivity | inconclusive | 0.0050 | -0.0198 | 0.0323 |
| Deep Ensemble | RefAUC | tie | 0.0029 | -0.0023 | 0.0099 |

## effb0 / idrid

| Method | Score | QWK | ECE | AURC | RefAUC | ReferralRate | RefSensitivity | MissedReferable |
|---|---|---|---|---|---|---|---|---|
| Softmax | maxprob | 0.683 | 0.403 | 0.473 | 0.924 | 0.785 | 0.932 | 22 |
| Temp Scaling | maxprob | 0.683 | 0.289 | 0.476 | 0.923 | 0.758 | 0.916 | 27 |
| MC-Dropout | mi | 0.679 | 0.407 | 0.449 | 0.925 | 0.824 | 0.947 | 17 |
| Deep Ensemble | maxprob | 0.699 | 0.328 | 0.443 | 0.924 | 0.828 | 0.935 | 21 |

**vs Softmax (paired bootstrap, pre-registered margins):**

| Method | Metric | Verdict | Diff | Diff_lo | Diff_hi |
|---|---|---|---|---|---|
| Temp Scaling | AURC | tie | 0.0015 | -0.0042 | 0.0078 |
| Temp Scaling | ECE | better | -0.1141 | -0.1264 | -0.0944 |
| Temp Scaling | RefSensitivity | worse | -0.0152 | -0.0300 | -0.0031 |
| Temp Scaling | RefAUC | tie | -0.0011 | -0.0028 | 0.0005 |
| MC-Dropout | AURC | better | -0.0234 | -0.0347 | -0.0135 |
| MC-Dropout | ECE | tie | 0.0019 | -0.0095 | 0.0103 |
| MC-Dropout | RefSensitivity | tie | 0.0152 | 0.0031 | 0.0289 |
| MC-Dropout | RefAUC | tie | 0.0010 | 0.0003 | 0.0017 |
| Deep Ensemble | AURC | inconclusive | -0.0300 | -0.0620 | 0.0014 |
| Deep Ensemble | ECE | better | -0.0740 | -0.0981 | -0.0471 |
| Deep Ensemble | RefSensitivity | tie | 0.0031 | -0.0188 | 0.0248 |
| Deep Ensemble | RefAUC | tie | -0.0005 | -0.0099 | 0.0099 |

**Local labels needed to reach the sensitivity floor:** Deep Ensemble: 100 (tie-best), MC-Dropout: 100 (tie-best), Softmax: 100 (tie-best), Temp Scaling: 50 (tie-best)

## convnext_t / test

| Method | Score | QWK | ECE | AURC | RefAUC | ReferralRate | RefSensitivity | MissedReferable |
|---|---|---|---|---|---|---|---|---|
| Softmax | maxprob | 0.915 | 0.099 | 0.041 | 0.982 | 0.482 | 0.980 | 4 |
| Temp Scaling | maxprob | 0.915 | 0.053 | 0.041 | 0.982 | 0.484 | 0.990 | 2 |
| MC-Dropout | maxprob | 0.915 | 0.093 | 0.041 | 0.982 | 0.480 | 0.980 | 4 |
| Deep Ensemble | maxprob | 0.918 | 0.067 | 0.037 | 0.984 | 0.482 | 0.990 | 2 |

**vs Softmax (paired bootstrap, pre-registered margins):**

| Method | Metric | Verdict | Diff | Diff_lo | Diff_hi |
|---|---|---|---|---|---|
| Temp Scaling | AURC | tie | -0.0004 | -0.0013 | 0.0004 |
| Temp Scaling | ECE | better | -0.0441 | -0.0663 | -0.0181 |
| Temp Scaling | RefSensitivity | tie | 0.0095 | 0.0000 | 0.0251 |
| Temp Scaling | RefAUC | tie | 0.0004 | -0.0003 | 0.0013 |
| MC-Dropout | AURC | tie | -0.0004 | -0.0008 | 0.0001 |
| MC-Dropout | ECE | tie | -0.0050 | -0.0139 | 0.0030 |
| MC-Dropout | RefSensitivity | tie | 0.0000 | 0.0000 | 0.0000 |
| MC-Dropout | RefAUC | tie | 0.0001 | -0.0004 | 0.0005 |
| Deep Ensemble | AURC | tie | -0.0043 | -0.0085 | -0.0002 |
| Deep Ensemble | ECE | better | -0.0309 | -0.0488 | -0.0141 |
| Deep Ensemble | RefSensitivity | tie | 0.0097 | -0.0095 | 0.0299 |
| Deep Ensemble | RefAUC | tie | 0.0017 | -0.0010 | 0.0049 |

## convnext_t / idrid

| Method | Score | QWK | ECE | AURC | RefAUC | ReferralRate | RefSensitivity | MissedReferable |
|---|---|---|---|---|---|---|---|---|
| Softmax | maxprob | 0.719 | 0.390 | 0.392 | 0.963 | 0.738 | 0.913 | 28 |
| Temp Scaling | maxprob | 0.719 | 0.292 | 0.383 | 0.963 | 0.725 | 0.920 | 26 |
| MC-Dropout | maxprob | 0.718 | 0.380 | 0.392 | 0.962 | 0.729 | 0.907 | 30 |
| Deep Ensemble | maxprob | 0.719 | 0.351 | 0.363 | 0.960 | 0.762 | 0.926 | 24 |

**vs Softmax (paired bootstrap, pre-registered margins):**

| Method | Metric | Verdict | Diff | Diff_lo | Diff_hi |
|---|---|---|---|---|---|
| Temp Scaling | AURC | better | -0.0095 | -0.0153 | -0.0044 |
| Temp Scaling | ECE | better | -0.0978 | -0.1089 | -0.0818 |
| Temp Scaling | RefSensitivity | tie | 0.0061 | -0.0089 | 0.0220 |
| Temp Scaling | RefAUC | tie | -0.0003 | -0.0014 | 0.0007 |
| MC-Dropout | AURC | tie | -0.0003 | -0.0029 | 0.0026 |
| MC-Dropout | ECE | tie | -0.0096 | -0.0181 | -0.0015 |
| MC-Dropout | RefSensitivity | tie | -0.0061 | -0.0191 | 0.0062 |
| MC-Dropout | RefAUC | tie | -0.0005 | -0.0014 | 0.0003 |
| Deep Ensemble | AURC | better | -0.0282 | -0.0451 | -0.0121 |
| Deep Ensemble | ECE | better | -0.0383 | -0.0635 | -0.0167 |
| Deep Ensemble | RefSensitivity | inconclusive | 0.0125 | -0.0098 | 0.0343 |
| Deep Ensemble | RefAUC | tie | -0.0030 | -0.0079 | 0.0016 |

**Local labels needed to reach the sensitivity floor:** Deep Ensemble: 50 (tie-best), MC-Dropout: 50 (tie-best), Softmax: 50 (tie-best), Temp Scaling: 50 (tie-best)