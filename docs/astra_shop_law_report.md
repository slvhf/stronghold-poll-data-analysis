# What the 4-player Abyss shops reveal

**Scope.** CN 2.8.01, act3autochess-v3_1_1. The unit called “match” below is one contributing video ID. A refresh, a chess draw, an equipment draw and an adjacent pair have different denominators. Sections 1–9 estimate those quantities. Section 10 gives the simulator decisions.

## Evidence and identification

160 accepted video IDs yielded 12,597 refreshes in 157 contributing IDs, 129 BVIDs and 61 contributing uploaders. 12,940 transitions contain 0 buy-only and 0 freeze-toggle rows. Existing snapshot records aligned by time and event in 157 contributing videos supply the independent badge and purchase checks. Shop-level labels, leader identities, Miracle layers and active bonds remain video-derived.

| Cohort | Flag | Pages | Matches | Uploaders | Logged chess draws | Equipment IDs |
| --- | --- | --- | --- | --- | --- | --- |
| ZL | is_zero_lingzhi_zero_mira_roll | 1403 | 135 | 52 | 5990 | 1395 |
| ZM | is_zero_mira_strict_roll | 3154 | 142 | 57 | 14344 | 3120 |
| KB | is_known_band_zero_mira_roll | 1531 | 74 | 24 | 6983 | 1511 |
| CB | is_clean_baseline_roll | 5254 | 144 | 58 | 24514 | 5193 |
| CP | is_complete_roll | 9431 | 157 | 61 | 44802 | 9305 |
| ALL | all | 12597 | 157 | 61 | 59107 | 12227 |

Each video supplies five inferred active cores. Only 9/157 contributing videos have exactly five observed core identities. For each alternating-page half we enumerate all 462 legal addon masks, retain those with the fewest contradictory high-confidence, complete, non-special coreless draws in the opposite half, and average predictions over ties. 67/314 halves have a unique minimizer, 305 have zero contradictory training observations, and 301/314 independently reproduce the supplied five cores as the unique best of 252 possibilities. These are exact fresh-pool calculations conditional on inferred states. Addon ties use equal weights, not estimated posterior odds. DIY sensitivity spans zero, two or six slots per high tier and the lower bound from canonical IDs actually seen. Core labels and seen DIY IDs still use the whole video.

Proportions with [95%] use pointwise Wilson intervals unless specified. Regression, contrast and score intervals aggregate residuals by uploader with a finite-cluster t reference. Repeated page and match dependence within an uploader is retained. Model LL/AIC/BIC are draw-level composite scores, G/χ² p-values are nominal, and sparse cells, shared videos and noisy labels limit their interpretation. Nominal tests across many cells are exploratory. A null-compatible interval does not establish equivalence.

## 1. Chess tier odds and the ban experiment

The discriminator is draw-weighted regression of a match’s observed share on its surviving copy share, with a separate intercept for every level × tier. Fold predictions are averaged using held-out draw exposures before regression. The pooled slope uses only within-level, within-tier variation across matches. L1 has a single possible tier and no slope. p₀ and p₁ test slopes zero and one. Neither endpoint by itself identifies the mechanism when stock and ban measurement contain error.

| Cohort | Contrast | Draws | Videos | Slope [95%] | p₀ | p₁ |
| --- | --- | --- | --- | --- | --- | --- |
| ZL | L2–6 | 4934 | 83 | 1.05 [0.28, 1.82] | 0.00911 | 0.901 |
| ZM | L2–6 | 13162 | 137 | 0.98 [0.46, 1.50] | 0.000416 | 0.936 |
| ZM | 2 | 1488 | 88 | 1.30 [-0.57, 3.18] | 0.169 | 0.745 |
| ZM | 3 | 1064 | 75 | 1.38 [0.14, 2.63] | 0.0304 | 0.536 |
| ZM | 4 | 3515 | 84 | 0.78 [0.09, 1.46] | 0.028 | 0.515 |
| ZM | 5 | 5380 | 87 | 0.93 [0.33, 1.53] | 0.00302 | 0.813 |
| ZM | 6 | 1715 | 33 | 0.65 [-0.33, 1.64] | 0.183 | 0.474 |
| ZM | exactly 5 observed cores | 804 | 9 | -0.55 [-2.34, 1.24] | 0.464 | 0.076 |
| ZM | cross-confirmed cores | 12527 | 133 | 0.99 [0.47, 1.50] | 0.000319 | 0.963 |
| ZM | unique addon mask | 2940 | 36 | 1.05 [-0.24, 2.34] | 0.106 | 0.938 |
| ZM | no addon contradictions | 11965 | 134 | 1.07 [0.57, 1.56] | 6.69e-05 | 0.791 |
| ZM | match clusters | 13162 | 137 | 0.98 [0.40, 1.56] | 0.00101 | 0.943 |
| ZM | 0 DIY | 13162 | 137 | 0.98 [0.45, 1.51] | 0.000462 | 0.954 |
| ZM | 2+2 DIY | 13162 | 137 | 0.99 [0.46, 1.53] | 0.000495 | 0.979 |
| ZM | 6+6 DIY | 13162 | 137 | 1.01 [0.46, 1.56] | 0.000565 | 0.977 |
| ZM | all addon masks prior | 13162 | 137 | 0.76 [0.15, 1.38] | 0.0152 | 0.444 |
| KB | L2–6 | 6329 | 72 | 0.74 [0.07, 1.40] | 0.0309 | 0.42 |
| CB | L2–6 | 23299 | 144 | 0.97 [0.57, 1.37] | 1.02e-05 | 0.873 |
| CP | L2–6 | 43333 | 157 | 0.93 [0.55, 1.31] | 7.85e-06 | 0.704 |
| ALL | L2–6 | 57428 | 157 | 0.94 [0.58, 1.31] | 3.47e-06 | 0.764 |

| Cohort | L | In-support N | Observed tier % [95%] T1…L | M1 seen T1…L % |
| --- | --- | --- | --- | --- |
| ZM | 1 | 1182 | 100.0 [99.7, 100.0] | 100.0 |
| ZM | 2 | 1488 | 38.2 [35.8, 40.7] / 61.8 [59.3, 64.2] | 40.2 / 59.8 |
| ZM | 3 | 1064 | 23.0 [20.6, 25.7] / 38.9 [36.0, 41.9] / 38.1 [35.2, 41.0] | 23.2 / 33.9 / 42.9 |
| ZM | 4 | 3515 | 15.8 [14.6, 17.1] / 25.1 [23.7, 26.6] / 28.9 [27.4, 30.4] / 30.2 [28.7, 31.7] | 16.5 / 24.1 / 31.0 / 28.3 |
| ZM | 5 | 5380 | 14.7 [13.7, 15.6] / 21.8 [20.7, 22.9] / 26.1 [25.0, 27.3] / 24.9 [23.7, 26.0] / 12.5 [11.7, 13.4] | 14.4 / 20.9 / 27.0 / 24.8 / 12.9 |
| ZM | 6 | 1715 | 13.4 [11.9, 15.1] / 20.2 [18.3, 22.1] / 22.9 [20.9, 24.9] / 25.3 [23.3, 27.4] / 10.8 [9.4, 12.3] / 7.5 [6.3, 8.8] | 13.1 / 20.1 / 25.0 / 23.3 / 11.8 / 6.6 |

| Cohort | M2 relative copy multipliers (T1 = 1) | Nominal LR p vs M1 seen, 5 df |
| --- | --- | --- |
| ZL | 1.000 / 1.031 / 0.940 / 0.966 / 0.927 / 1.059 | 0.264 |
| ZM | 1.000 / 1.064 / 0.947 / 1.050 / 0.970 / 1.143 | 1.64e-05 |
| KB | 1.000 / 1.068 / 0.961 / 1.078 / 0.962 / 1.364 | 0.000685 |
| CB | 1.000 / 1.043 / 0.948 / 1.042 / 1.036 / 1.492 | 5.72e-16 |
| CP | 1.000 / 1.047 / 0.972 / 1.047 / 1.105 / 2.477 | 1.24e-190 |
| ALL | 1.000 / 1.024 / 1.036 / 1.035 / 1.147 / 2.633 | 1.39e-295 |

| ZM uploader-held-out | Draws | Held-out log L / difference | Gain per draw [95%] vs M1 or named comparator | p |
| --- | --- | --- | --- | --- |
| M1 seen | 14344 | -18296.4 | 0.0000 [0.0000, 0.0000] | 1 |
| M2 seen | 14344 | -18291.4 | 0.0004 [-0.0006, 0.0013] | 0.446 |
| M3 fixed | 14344 | -18329.0 | -0.0023 [-0.0039, -0.0006] | 0.00762 |
| M2 − M3 | 14344 | 37.6 | 0.0026 [0.0015, 0.0037] | 9.15e-06 |

M2 estimates relative effective weights. Absolute copy counts cancel out of the probabilities. M3 estimates all 15 free per-level probabilities. The appendix gives all scenario scores. Above-level cards are counted under special events and are outside all three ordinary models.

### Recognition and complete-page selection

| Tier | Logged tier N | Mean ID conf | Missing ID % | Conf <.70 % | On complete page % | Linked badge N | No exported ID % by badge | Export tier agrees % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 10576 | 0.906 | 2.0 [1.7, 2.3] | 2.2 [1.9, 2.5] | 79.5 [78.7, 80.2] | 10366 | 3.2 [2.9, 3.5] | 97.3 [97.0, 97.6] |
| 2 | 13690 | 0.942 | 0.8 [0.7, 1.0] | 1.1 [1.0, 1.3] | 79.9 [79.2, 80.5] | 12528 | 1.9 [1.7, 2.2] | 98.0 [97.8, 98.2] |
| 3 | 14932 | 0.907 | 4.3 [3.9, 4.6] | 7.9 [7.5, 8.3] | 71.1 [70.3, 71.8] | 12872 | 4.7 [4.4, 5.1] | 98.2 [97.9, 98.4] |
| 4 | 12298 | 0.927 | 1.3 [1.1, 1.5] | 2.1 [1.8, 2.3] | 76.4 [75.6, 77.1] | 8719 | 2.0 [1.7, 2.3] | 97.9 [97.6, 98.2] |
| 5 | 5340 | 0.885 | 3.9 [3.4, 4.4] | 6.3 [5.7, 7.0] | 73.1 [71.9, 74.3] | 4044 | 5.0 [4.4, 5.7] | 97.4 [96.8, 97.8] |
| 6 | 2265 | 0.876 | 9.3 [8.1, 10.5] | 11.2 [9.9, 12.5] | 68.6 [66.7, 70.5] | 1796 | 9.5 [8.2, 11.0] | 98.3 [97.6, 98.8] |

Of 60,176 physical chess slots, 59,107 have draw rows and 1,539 of those lack an ID. The exported independent badge field is populated on 0 draws. Snapshot badge comparisons use linked occupied slots with badge confidence ≥.90 and include exported missing tiers as disagreements. Same-page selection can distort T3 and high-cost shares.

| L | T3 sensitivity | Draws | T3 % [95%] | M1 seen % |
| --- | --- | --- | --- | --- |
| 3 | all emitted | 3090 | 40.0 [38.3, 41.7] | 43.02 |
| 3 | complete | 2356 | 38.6 [36.6, 40.6] | 43.06 |
| 3 | zero Mira | 1064 | 38.1 [35.2, 41.0] | 42.91 |
| 3 | linked badge | 2832 | 38.0 [36.2, 39.8] | — |
| 6 | all emitted | 14820 | 23.3 [22.6, 23.9] | 25.37 |
| 6 | complete | 10660 | 22.1 [21.3, 22.9] | 25.36 |
| 6 | zero Mira | 1715 | 22.9 [20.9, 24.9] | 25.00 |
| 6 | linked badge | 12632 | 23.9 [23.2, 24.7] | — |

## 2. Operator identity, backup and DIY

For every built-in draw of the observed tier, give equal mass to eligible IDs within that match and tier, averaging over tied addon states. This conditions away the tier curve. Aggregate observed and expected counts across matches. The parametric p-value simulates the actual stratum exposures under that null, including sparse operators (399 replications, add-one p). Unsupported IDs are counted as contradictions. Identity-class ratios have uploader-clustered intervals.

| ZM level | Tier | N | Pearson χ² | Reference df | Pooled zero-support hits | MC p |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 1182 | 25.4 | 19 | 0 | 0.09 |
| 2 | 1 | 569 | 33.7 | 19 | 0 | 0.025 |
| 2 | 2 | 919 | 19.9 | 23 | 0 | 0.552 |
| 3 | 1 | 245 | 19.9 | 19 | 0 | 0.367 |
| 3 | 2 | 414 | 28.4 | 23 | 0 | 0.152 |
| 3 | 3 | 405 | 51.8 | 25 | 0 | 0.0025 |
| 4 | 1 | 556 | 21.2 | 19 | 0 | 0.305 |
| 4 | 2 | 882 | 20.8 | 23 | 0 | 0.56 |
| 4 | 3 | 1016 | 62.8 | 25 | 0 | 0.0025 |
| 4 | 4 | 1061 | 43.3 | 26 | 0 | 0.015 |
| 5 | 1 | 789 | 31.2 | 19 | 0 | 0.0325 |
| 5 | 2 | 1173 | 39.2 | 23 | 0 | 0.0175 |
| 5 | 3 | 1406 | 92.9 | 25 | 0 | 0.0025 |
| 5 | 4 | 1338 | 40.0 | 26 | 0 | 0.035 |
| 5 | 5 | 642 | 47.7 | 24 | 0 | 0.0075 |
| 6 | 1 | 230 | 19.9 | 19 | 0 | 0.37 |
| 6 | 2 | 346 | 31.5 | 23 | 0 | 0.09 |
| 6 | 3 | 392 | 37.0 | 25 | 0 | 0.04 |
| 6 | 4 | 434 | 31.0 | 26 | 0 | 0.18 |
| 6 | 5 | 180 | 22.6 | 24 | 0 | 0.535 |
| 6 | 6 | 125 | 46.6 | 19 | 0 | 0.0025 |

| Cohort | Built-in N | Draws forbidden in their own stratum | Σχ² | MC p for pooled identity residual |
| --- | --- | --- | --- | --- |
| ZL | 5974 | 29 | 554.4 | 0.0025 |
| ZM | 14304 | 107 | 766.7 | 0.0025 |
| KB | 6963 | 2 | 630.9 | 0.0025 |
| CB | 24454 | 145 | 1028.1 | 0.0025 |
| CP | 44559 | 321 | 1675.8 | 0.0025 |

| Cohort | Class | Draws | Observed | Expected | O/E [95%] | p vs 1 |
| --- | --- | --- | --- | --- | --- | --- |
| ZL | multiple cores | 5974 | 223 | 249.1 | 0.90 [0.79, 1.01] | 0.0618 |
| ZL | 星极 | 5974 | 50 | 56.2 | 0.89 [0.61, 1.17] | 0.436 |
| ZM | PRESET | 14304 | 10456 | 10508.2 | 1.00 [0.99, 1.00] | 0.141 |
| ZM | NORMAL | 14304 | 3848 | 3795.8 | 1.01 [1.00, 1.03] | 0.128 |
| ZM | one core | 14304 | 7639 | 7470.7 | 1.02 [1.01, 1.04] | 0.00283 |
| ZM | multiple cores | 14304 | 614 | 622.5 | 0.99 [0.91, 1.07] | 0.735 |
| ZM | coreless | 14304 | 6051 | 6210.8 | 0.97 [0.96, 0.99] | 0.00431 |
| ZM | 星极 | 14304 | 139 | 157.0 | 0.89 [0.73, 1.04] | 0.147 |
| KB | multiple cores | 6963 | 293 | 299.0 | 0.98 [0.85, 1.11] | 0.757 |
| KB | 星极 | 6963 | 55 | 66.7 | 0.82 [0.60, 1.05] | 0.123 |
| CB | multiple cores | 24454 | 1145 | 1121.2 | 1.02 [0.97, 1.08] | 0.433 |
| CB | 星极 | 24454 | 279 | 283.9 | 0.98 [0.84, 1.13] | 0.814 |
| CP | multiple cores | 44559 | 2123 | 2141.9 | 0.99 [0.95, 1.03] | 0.655 |
| CP | 星极 | 44559 | 561 | 508.6 | 1.10 [0.93, 1.27] | 0.234 |

Hidden IDs in all identified rows. 盟约·辅助干员 0, “暴躁铁皮” 0. Backup-labelled rows total 151, including 150 with a visible built-in ID and 1 unresolved. The same resolved IDs enter the within-tier test. 星极’s merge requirement is tested through its individual O/E.

| Tier | Raw DIY draws | Canonical draws | Videos with any raw | Raw counts per video (number of IDs → videos) | Canonical counts per video | Max canonical |
| --- | --- | --- | --- | --- | --- | --- |
| 5 | 197 | 178 | 73 | {0: 84, 1: 60, 2: 10, 3: 3} | {0: 89, 1: 65, 2: 3} | 2 |
| 6 | 19 | 11 | 13 | {0: 144, 1: 11, 2: 2} | {0: 151, 1: 4, 2: 2} | 2 |

| Cohort | Tier | Identifiable tier draws in DIY-seen videos | DIY | Videos | Per seen DIY / per eligible built-in [95%] | p |
| --- | --- | --- | --- | --- | --- | --- |
| ZL | 5 | 177 | 15 | 16 | 1.36 [1.06, 1.67] | 0.0241 |
| ZL | 6 | 8 | 1 | 1 | 1.08 [unidentified] | — |
| ZM | 5 | 521 | 36 | 45 | 1.03 [0.68, 1.37] | 0.868 |
| ZM | 6 | 8 | 1 | 1 | 1.08 [unidentified] | — |
| KB | 5 | 257 | 19 | 30 | 1.22 [0.76, 1.67] | 0.325 |
| KB | 6 | 8 | 1 | 1 | 1.08 [unidentified] | — |
| CB | 5 | 815 | 52 | 60 | 0.96 [0.72, 1.20] | 0.724 |
| CB | 6 | 16 | 1 | 3 | 0.48 [-1.47, 2.42] | 0.182 |
| CP | 5 | 1660 | 127 | 67 | 1.20 [0.97, 1.43] | 0.083 |
| CP | 6 | 164 | 4 | 5 | 0.25 [-0.67, 1.17] | 0.0804 |
| ALL | 5 | 2218 | 176 | 67 | 1.26 [1.08, 1.43] | 0.00491 |
| ALL | 6 | 264 | 11 | 6 | 0.39 [-0.72, 1.51] | 0.182 |

Canonical IDs match DIY:char_<number>_<name>. Free-text IDs include equipment names, and a canonical ID can carry different decoded tiers. Unseen selections inflate the per-seen-ID rate. Neither a private pool nor a limit shared across seats is identifiable without the four loadouts. A literal zero-DIY runtime cannot generate a verified custom operator.

## 3. Same-page duplicates

The unit is a complete page. Each cell averages the exact per-state result over tied addon masks and the pages actually seen. For independent draws, P(all distinct) = k! eₖ(p). Copy sampling without replacement multiplies that probability by Nᵏ/(N)ₖ. Both models use the undepleted pool and the distinct canonical DIY IDs seen in that video. The last column estimates a phenomenological proportional reduction in pages with duplicates, 1 − observed/independent. Negative estimates indicate excess duplicates.

| Cohort | L | Pages | Any duplicate % [95%] | IID / hyper % | Pairs/page O / IID / hyper | p vs hyper (any) | Suppression % [95%] | p vs IID |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ZL | all | 1403 | 18.5 [16.5, 20.6] | 17.9 / 17.3 | 0.197 / 0.190 / 0.183 | 0.158 | -3.32 [-12.49, 5.85] | 0.471 |
| ZM | 1 | 394 | 25.1 [21.1, 29.6] | 24.0 / 23.2 | 0.251 / 0.255 / 0.245 | 0.389 | -4.56 [-22.90, 13.79] | 0.62 |
| ZM | 2 | 372 | 23.7 [19.6, 28.2] | 20.9 / 20.2 | 0.261 / 0.224 / 0.216 | 0.154 | -13.06 [-35.84, 9.72] | 0.254 |
| ZM | 3 | 266 | 17.3 [13.2, 22.3] | 14.2 / 13.8 | 0.188 / 0.149 / 0.144 | 0.113 | -21.45 [-51.90, 9.01] | 0.162 |
| ZM | 4 | 703 | 19.5 [16.7, 22.6] | 16.8 / 16.4 | 0.213 / 0.180 / 0.174 | 0.0171 | -15.66 [-30.70, -0.62] | 0.0417 |
| ZM | 5 | 1076 | 14.0 [12.1, 16.2] | 13.8 / 13.4 | 0.150 / 0.146 / 0.141 | 0.465 | -1.35 [-13.64, 10.95] | 0.826 |
| ZM | 6 | 343 | 12.8 [9.7, 16.8] | 12.6 / 12.1 | 0.160 / 0.132 / 0.127 | 0.707 | -2.21 [-32.21, 27.78] | 0.88 |
| ZM | all | 3154 | 17.9 [16.6, 19.3] | 16.5 / 16.0 | 0.194 / 0.175 / 0.169 | 0.000448 | -8.47 [-14.66, -2.28] | 0.00823 |
| KB | all | 1531 | 17.2 [15.4, 19.2] | 16.4 / 15.9 | 0.184 / 0.174 / 0.168 | 0.0563 | -4.85 [-13.14, 3.43] | 0.238 |
| CB | all | 5254 | 16.7 [15.7, 17.7] | 15.8 / 15.3 | 0.179 / 0.168 / 0.162 | 0.00329 | -5.47 [-11.02, 0.08] | 0.0534 |
| CP | all | 9431 | 15.8 [15.0, 16.5] | 15.2 / 14.8 | 0.170 / 0.161 / 0.156 | 0.0543 | -3.35 [-9.87, 3.17] | 0.308 |

## 4. Consecutive paid manual refreshes

Both pages meet the named cohort, are unfrozen, share the round and level, and lack a single-slot mutation. The incoming event is paid manual. An intervening exported transition disqualifies the pair. The previous page can be a round start. The null conditions on its actual IDs. For multiplicity m, expected multiset overlap is ΣᵢΣⱼ₌₁ᵐ P[Binomial(k,pᵢ) ≥ j]. The slot-hit null is Σ pᵢ over distinct previous IDs. This also checks the export’s “unbought” proxy separately against linked purchases.

| Cohort | L | Pairs | Multiset O / E | Excess [95%] | p | Slot hit O / E % | p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ZL | all | 558 | 0.434 / 0.407 | 0.026 [-0.030, 0.082] | 0.348 | 9.69 / 9.24 | 0.495 |
| ZM | all | 1523 | 0.404 / 0.385 | 0.020 [-0.008, 0.047] | 0.162 | 8.86 / 8.43 | 0.191 |
| ZM | 1 | 54 | 0.667 / 0.661 | 0.005 [-0.164, 0.175] | 0.948 | 22.84 / 23.92 | 0.715 |
| ZM | 2 | 183 | 0.536 / 0.524 | 0.011 [-0.081, 0.104] | 0.802 | 14.48 / 13.82 | 0.585 |
| ZM | 3 | 98 | 0.296 / 0.353 | -0.057 [-0.153, 0.039] | 0.229 | 7.65 / 9.16 | 0.237 |
| ZM | 4 | 367 | 0.403 / 0.408 | -0.005 [-0.074, 0.065] | 0.893 | 8.28 / 8.45 | 0.822 |
| ZM | 5 | 618 | 0.369 / 0.336 | 0.033 [-0.020, 0.086] | 0.21 | 7.70 / 6.92 | 0.186 |
| ZM | 6 | 203 | 0.379 / 0.309 | 0.070 [-0.009, 0.150] | 0.081 | 7.59 / 6.36 | 0.123 |
| KB | all | 701 | 0.419 / 0.379 | 0.040 [-0.002, 0.082] | 0.058 | 8.94 / 8.19 | 0.104 |
| CB | all | 2646 | 0.390 / 0.373 | 0.017 [-0.003, 0.038] | 0.0995 | 8.46 / 8.07 | 0.113 |
| CP | all | 3738 | 0.401 / 0.363 | 0.038 [0.017, 0.058] | 0.000499 | 8.61 / 7.80 | 0.000898 |

| Cohort | Previous status | Linked pairs | Slot opportunities | ID reappears % [95%] | Expected % | Residual pp [95%] | p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ZL | observed unsold | 397 | 1667 | 9.4 [8.1, 10.9] | 8.95 | 0.41 [-0.94, 1.75] | 0.545 |
| ZL | bought | 116 | 166 | 13.3 [8.9, 19.3] | 12.47 | 0.78 [-4.09, 5.66] | 0.745 |
| ZL | bought − unsold | 114 | paired | — | — | 6.14 [-2.17, 14.46] | 0.142 |
| ZM | observed unsold | 1159 | 5132 | 8.5 [7.8, 9.3] | 8.33 | 0.16 [-0.52, 0.85] | 0.633 |
| ZM | bought | 282 | 380 | 11.8 [9.0, 15.5] | 10.57 | 1.28 [-2.20, 4.75] | 0.463 |
| ZM | bought − unsold | 278 | paired | — | — | 2.96 [-1.57, 7.48] | 0.195 |
| KB | observed unsold | 506 | 2262 | 8.5 [7.5, 9.8] | 7.98 | 0.55 [-0.79, 1.89] | 0.402 |
| KB | bought | 145 | 186 | 9.1 [5.8, 14.1] | 10.57 | -1.43 [-4.83, 1.96] | 0.389 |
| KB | bought − unsold | 143 | paired | — | — | 0.00 [-5.09, 5.09] | 0.999 |
| CB | observed unsold | 2053 | 9283 | 8.0 [7.5, 8.6] | 7.98 | 0.05 [-0.41, 0.52] | 0.822 |
| CB | bought | 461 | 584 | 10.4 [8.2, 13.2] | 9.74 | 0.71 [-1.45, 2.86] | 0.514 |
| CB | bought − unsold | 457 | paired | — | — | 2.11 [-0.69, 4.90] | 0.137 |
| CP | observed unsold | 2967 | 13607 | 8.2 [7.8, 8.7] | 7.71 | 0.54 [0.15, 0.93] | 0.00753 |
| CP | bought | 596 | 744 | 11.8 [9.7, 14.3] | 9.36 | 2.47 [0.10, 4.84] | 0.0413 |
| CP | bought − unsold | 591 | paired | — | — | 1.14 [-1.27, 3.55] | 0.348 |

Selected purchases are endogenous. Linked effects cover only fully traceable built-in slots with consecutive occupied/empty observations. An unseen purchase between recorded frames remains possible.

## 5. Active core bonds and leader affinity

Restrict to identified built-ins, known top-bar state and inferred unbanned core candidates. For each draw create one opportunity for each of the match’s five unbanned factions. A multi-core card can hit more than one. Subtract the expected faction share conditional on tier and match. The activation coefficient compares on/off top-bar observations within the very same video × faction × level × tier. Only switching strata identify it. The leader contrast compares its faction with other unbanned factions within each draw, subtracting their respective expected shares.

| Cohort | Contrast | Draws | Identifying opportunities | Videos | Adjusted difference pp [95%] | p |
| --- | --- | --- | --- | --- | --- | --- |
| ZL | activation | 5483 | 2327 | 28 | -0.48 [-2.11, 1.15] | 0.542 |
| ZL | leader faction | 532 | 532 | 10 | 2.05 [-1.66, 5.77] | 0.214 |
| ZM | activation | 13701 | 6729 | 59 | 0.67 [-1.90, 3.24] | 0.601 |
| ZM | leader faction | 820 | 820 | 11 | 1.46 [-1.38, 4.31] | 0.243 |
| KB | activation | 6710 | 2641 | 31 | -1.93 [-4.76, 0.90] | 0.166 |
| KB | leader faction | 820 | 820 | 11 | 1.46 [-1.38, 4.31] | 0.243 |
| CB | activation | 23851 | 13714 | 105 | 0.62 [-1.05, 2.29] | 0.461 |
| CB | leader faction | 1731 | 1731 | 11 | -0.80 [-2.59, 1.00] | 0.306 |
| CP | activation | 43833 | 30706 | 130 | 1.04 [-0.37, 2.44] | 0.144 |
| CP | leader faction | 3593 | 3593 | 17 | 0.98 [-1.35, 3.31] | 0.353 |

Leader mapping uses official bands.json bondIds. General leaders with no faction field supply no leader contrast. Deployment membership itself is unavailable. The top-bar estimate concerns active core factions and does not identify a causal effect of every deployed unit or addon.

## 6. Equipment in the dedicated item slot

Raw item frequencies retain every identified item, including above-level IDs. Model scores and fits condition on tier ≤ L. Any above-level observation has zero unconditional likelihood under all three baseline mechanisms. Uniform means uniform over the 61 normal catalogue items eligible by level. The fresh item-copy model uses the official stock vector times item counts. The chess model excludes DIY. G compares pooled level totals with exposure-weighted predictions (nominal 15 df).

| Cohort | L | IDs | T1…T6 counts | Raw % [95%] T1…L | Above L | Item-copy prediction % |
| --- | --- | --- | --- | --- | --- | --- |
| ZM | 1 | 392 | 392 / 0 / 0 / 0 / 0 / 0 | 100.0 [99.0, 100.0] | 0 | 100.0 |
| ZM | 2 | 364 | 104 / 259 / 1 / 0 / 0 / 0 | 28.6 [24.2, 33.4] / 71.2 [66.3, 75.6] | 1 | 34.1 / 65.9 |
| ZM | 3 | 266 | 34 / 94 / 138 / 0 / 0 / 0 | 12.8 [9.3, 17.3] / 35.3 [29.8, 41.3] / 51.9 [45.9, 57.8] | 0 | 15.6 / 30.0 / 54.4 |
| ZM | 4 | 692 | 56 / 114 / 260 / 261 / 1 / 0 | 8.1 [6.3, 10.4] / 16.5 [13.9, 19.4] / 37.6 [34.0, 41.2] / 37.7 [34.2, 41.4] | 1 | 9.9 / 19.0 / 34.5 / 36.6 |
| ZM | 5 | 1070 | 84 / 148 / 277 / 326 / 235 / 0 | 7.9 [6.4, 9.6] / 13.8 [11.9, 16.0] / 25.9 [23.4, 28.6] / 30.5 [27.8, 33.3] / 22.0 [19.6, 24.5] | 0 | 7.6 / 14.7 / 26.6 / 28.3 / 22.8 |
| ZM | 6 | 336 | 21 / 50 / 79 / 94 / 75 / 17 | 6.2 [4.1, 9.4] / 14.9 [11.5, 19.1] / 23.5 [19.3, 28.3] / 28.0 [23.4, 33.0] / 22.3 [18.2, 27.1] / 5.1 [3.2, 8.0] | 0 | 7.3 / 14.0 / 25.4 / 26.9 / 21.8 / 4.7 |
| ALL | 1 | 519 | 519 / 0 / 0 / 0 / 0 / 0 | 100.0 [99.3, 100.0] | 0 | 100.0 |
| ALL | 2 | 901 | 256 / 613 / 32 / 0 / 0 / 0 | 28.4 [25.6, 31.4] / 68.0 [64.9, 71.0] | 32 | 34.1 / 65.9 |
| ALL | 3 | 770 | 123 / 248 / 399 / 0 / 0 / 0 | 16.0 [13.6, 18.7] / 32.2 [29.0, 35.6] / 51.8 [48.3, 55.3] | 0 | 15.6 / 30.0 / 54.4 |
| ALL | 4 | 2078 | 190 / 386 / 742 / 754 / 6 / 0 | 9.1 [8.0, 10.5] / 18.6 [17.0, 20.3] / 35.7 [33.7, 37.8] / 36.3 [34.2, 38.4] | 6 | 9.9 / 19.0 / 34.5 / 36.6 |
| ALL | 5 | 5003 | 368 / 756 / 1372 / 1428 / 1079 / 0 | 7.4 [6.7, 8.1] / 15.1 [14.1, 16.1] / 27.4 [26.2, 28.7] / 28.5 [27.3, 29.8] / 21.6 [20.4, 22.7] | 0 | 7.6 / 14.7 / 26.6 / 28.3 / 22.8 |
| ALL | 6 | 2956 | 198 / 436 / 746 / 735 / 684 / 157 | 6.7 [5.9, 7.7] / 14.7 [13.5, 16.1] / 25.2 [23.7, 26.8] / 24.9 [23.3, 26.5] / 23.1 [21.7, 24.7] / 5.3 [4.6, 6.2] | 0 | 7.3 / 14.0 / 25.4 / 26.9 / 21.8 / 4.7 |

| Cohort | Tier model | In-support N | > L | log L | AIC | BIC | G | nominal p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ZL | chess | 1395 | 0 | -1353.4 | 2706.8 | 2706.8 | 148.1 | 5.85e-24 |
| ZL | item copies | 1395 | 0 | -1290.9 | 2581.8 | 2581.8 | 22.7 | 0.0907 |
| ZL | uniform | 1395 | 0 | -1331.2 | 2662.4 | 2662.4 | 103.4 | 2.96e-15 |
| ZL | fixed | 1395 | 0 | -1279.5 | 2589.1 | 2667.7 | 0.0 | fit |
| ZM | chess | 3118 | 2 | -3666.8 | 7333.5 | 7333.5 | 324.1 | 5.33e-60 |
| ZM | item copies | 3118 | 2 | -3515.6 | 7031.3 | 7031.3 | 20.4 | 0.157 |
| ZM | uniform | 3118 | 2 | -3598.9 | 7197.8 | 7197.8 | 187.0 | 9.22e-32 |
| ZM | fixed | 3118 | 2 | -3505.4 | 7040.8 | 7131.5 | 0.0 | fit |
| KB | chess | 1511 | 0 | -1796.7 | 3593.5 | 3593.5 | 139.6 | 2.72e-22 |
| KB | item copies | 1511 | 0 | -1735.5 | 3471.1 | 3471.1 | 15.9 | 0.387 |
| KB | uniform | 1511 | 0 | -1769.0 | 3538.0 | 3538.0 | 82.8 | 2.1e-11 |
| KB | fixed | 1511 | 0 | -1727.6 | 3485.1 | 3565.0 | 0.0 | fit |
| CB | chess | 5190 | 3 | -6655.5 | 13311.1 | 13311.1 | 539.5 | 2.46e-105 |
| CB | item copies | 5190 | 3 | -6394.0 | 12788.0 | 12788.0 | 15.5 | 0.417 |
| CB | uniform | 5190 | 3 | -6528.3 | 13056.6 | 13056.6 | 284.1 | 1.14e-51 |
| CB | fixed | 5190 | 3 | -6386.3 | 12802.5 | 12900.9 | -0.0 | fit |
| CP | chess | 9273 | 32 | -12769.4 | 25538.7 | 25538.7 | 1048.9 | 4.39e-214 |
| CP | item copies | 9273 | 32 | -12261.2 | 24522.3 | 24522.3 | 35.8 | 0.00186 |
| CP | uniform | 9273 | 32 | -12490.1 | 24980.1 | 24980.1 | 493.7 | 1.24e-95 |
| CP | fixed | 9273 | 32 | -12243.2 | 24516.5 | 24623.5 | 0.0 | fit |
| ALL | chess | 12189 | 38 | -17067.2 | 34134.3 | 34134.3 | 1295.8 | 4.14e-267 |
| ALL | item copies | 12189 | 38 | -16429.7 | 32859.4 | 32859.4 | 31.6 | 0.0073 |
| ALL | uniform | 12189 | 38 | -16709.5 | 33418.9 | 33418.9 | 591.1 | 2.7e-116 |
| ALL | fixed | 12189 | 38 | -16413.9 | 32857.8 | 32968.9 | 0.0 | fit |

Bond eligibility uses the item’s giveBondId. Each denominator is an observed item of the same tier on a level capable of selling it. This controls tier mix. Pooled denominators sum item opportunities and can count one page several times. Exact-five rows are a smaller sensitivity sample. Itemwise Fisher p-values are descriptive and unadjusted.

| Item / cohort | Tier | Banned hits/N | % [95%] | Active hits/N | % [95%] | Fisher p |
| --- | --- | --- | --- | --- | --- | --- |
| ZL all | pooled | 128/1492 | 8.6 [7.3, 10.1] | 116/1455 | 8.0 [6.7, 9.5] | — |
| ZM all | pooled | 308/3819 | 8.1 [7.2, 9.0] | 264/3677 | 7.2 [6.4, 8.1] | — |
| ZM exact5, conf≥.90 | pooled | 14/196 | 7.1 [4.3, 11.6] | 19/189 | 10.1 [6.5, 15.2] | — |
| KB all | pooled | 153/1856 | 8.2 [7.1, 9.6] | 135/1811 | 7.5 [6.3, 8.8] | — |
| CB all | pooled | 528/6595 | 8.0 [7.4, 8.7] | 447/6381 | 7.0 [6.4, 7.7] | — |
| CP all | pooled | 946/11744 | 8.1 [7.6, 8.6] | 738/11431 | 6.5 [6.0, 6.9] | — |
| 维式重锤 | 1 | 138/981 | 14.1 [12.0, 16.4] | 68/673 | 10.1 [8.0, 12.6] | 0.0186 |
| 萨尔贡浓茶 | 2 | 131/1265 | 10.4 [8.8, 12.2] | 93/1174 | 7.9 [6.5, 9.6] | 0.0417 |
| 叙拉古正装 | 3 | 103/1187 | 8.7 [7.2, 10.4] | 166/2072 | 8.0 [6.9, 9.3] | 0.509 |
| 炎国短刀 | 3 | 112/1733 | 6.5 [5.4, 7.7] | 113/1526 | 7.4 [6.2, 8.8] | 0.3 |
| 阿戈尔重刃 | 3 | 146/1809 | 8.1 [6.9, 9.4] | 112/1450 | 7.7 [6.5, 9.2] | 0.744 |
| 乌萨斯呼吸器 | 3 | 152/1754 | 8.7 [7.4, 10.1] | 91/1505 | 6.0 [5.0, 7.4] | 0.0049 |
| 伊比利亚骨刺刀 | 3 | 131/1748 | 7.5 [6.4, 8.8] | 114/1511 | 7.5 [6.3, 9.0] | 1 |
| 卡西米尔竞技旗 | 4 | 103/1487 | 6.9 [5.7, 8.3] | 103/1430 | 7.2 [6.0, 8.7] | 0.773 |
| 莱塔尼亚小鼓 | 4 | 121/1471 | 8.2 [6.9, 9.7] | 88/1446 | 6.1 [5.0, 7.4] | 0.0261 |
| 谢拉格不融冰 | 4 | 113/1200 | 9.4 [7.9, 11.2] | 75/1717 | 4.4 [3.5, 5.4] | 8.94e-08 |
| 电流维式重锤 | 5 | 0/1007 | 0.0 [0.0, 0.4] | 0/756 | 0.0 [0.0, 0.5] | 1 |
| 终极维式重锤 | 6 | 0/81 | 0.0 [0.0, 4.5] | 0/76 | 0.0 [0.0, 4.8] | 1 |
| ALL all | pooled | 1250/15723 | 8.0 [7.5, 8.4] | 1023/15336 | 6.7 [6.3, 7.1] | — |
| ALL exact5, conf≥.90 | pooled | 53/671 | 7.9 [6.1, 10.2] | 59/593 | 9.9 [7.8, 12.6] | — |

| Cohort | Tier | Normal IDs | Eligible IDs | Uniform χ² | Nominal p | Observed range |
| --- | --- | --- | --- | --- | --- | --- |
| ZM | 1 | 691 | 7 | 7.57 | 0.271 | 80–110 |
| ZM | 2 | 665 | 9 | 6.45 | 0.596 | 65–88 |
| ZM | 3 | 754 | 14 | 14.25 | 0.356 | 42–66 |
| ZM | 4 | 681 | 13 | 23.20 | 0.0261 | 37–67 |
| ZM | 5 | 310 | 12 | 37.61 | 9.09e-05 | 0–39 |
| ZM | 6 | 17 | 6 | 17.94 | 0.00302 | 0–7 |
| ALL | 1 | 1654 | 7 | 11.92 | 0.0639 | 206–262 |
| ALL | 2 | 2439 | 9 | 22.04 | 0.00483 | 224–314 |
| ALL | 3 | 3259 | 14 | 39.13 | 0.000191 | 181–274 |
| ALL | 4 | 2917 | 13 | 61.11 | 1.41e-08 | 181–280 |
| ALL | 5 | 1763 | 12 | 210.72 | 4.4e-39 | 0–202 |
| ALL | 6 | 157 | 6 | 79.22 | 1.22e-15 | 0–46 |

| Cohort | Paid pairs | Repeat % [95%] | Chess null % | Given tiers null % | Excess pp vs chess | p | p given tiers |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ZL | 550 | 4.7 [3.2, 6.8] | 3.69 | 3.89 | 1.04 [-0.86, 2.93] | 0.274 | 0.366 |
| ZM | 1490 | 4.0 [3.1, 5.1] | 2.99 | 2.92 | 0.97 [-0.01, 1.95] | 0.0534 | 0.0287 |
| KB | 684 | 2.9 [1.9, 4.5] | 2.76 | 2.40 | 0.16 [-1.29, 1.61] | 0.82 | 0.457 |
| CB | 2589 | 4.0 [3.3, 4.8] | 2.70 | 2.86 | 1.28 [0.59, 1.97] | 0.000461 | 0.00101 |
| CP | 3655 | 3.6 [3.1, 4.3] | 2.54 | 2.68 | 1.10 [0.59, 1.61] | 6.19e-05 | 0.000297 |

Excluded catalogue items in all identified slots (12227). 战栗维式重锤 0, 坚固维式重锤 0, 加速维式重锤 0, 灼燃维式重锤 0. The decoder’s candidate list and stock holdings constrain any zero-count conclusion.

## 7. Round drift at fixed shop level

Linear trends use within-video differences in round at fixed shop level. Slopes are percentage points per round with uploader-clustered intervals. The joint test uses all estimable tier contrasts. Popularity is a leave-one-uploader-out proxy, ranked within tier by linked buys per offered slot with a smoothed rate (buys+1)/(offers+10), top quartile. Only operators with at least five external offers enter the ranking. Observed tiers and inferred bans are held fixed for the popularity residual.

| ZM L | Draws | Within-match varying N | Rounds | T1…L slopes pp/round [95%] | Joint p |
| --- | --- | --- | --- | --- | --- |
| 2 | 1488 | 1244 | 1–16 | -1.22 [-2.00, -0.44] / 1.22 [0.44, 2.00] | 0.171 |
| 3 | 1064 | 824 | 1–14 | -3.41 [-7.62, 0.80] / -0.94 [-3.95, 2.06] / 4.35 [0.62, 8.09] | 0.0519 |
| 4 | 3515 | 3090 | 1–16 | 0.69 [-0.46, 1.84] / -0.19 [-1.40, 1.02] / 0.10 [-1.01, 1.20] / -0.60 [-1.60, 0.40] | 0.476 |
| 5 | 5380 | 5020 | 1–16 | -0.04 [-0.62, 0.55] / -0.47 [-1.20, 0.26] / 0.09 [-0.43, 0.61] / -0.18 [-1.02, 0.66] / 0.60 [0.26, 0.95] | 0.0593 |
| 6 | 1715 | 1455 | 1–16 | 0.90 [0.03, 1.78] / 1.16 [-1.16, 3.49] / -0.10 [-2.36, 2.17] / -0.76 [-2.36, 0.84] / -0.68 [-2.36, 0.99] / -0.53 [-2.10, 1.04] | 0.289 |

| ZM L | Round group | Draws | T3 % [95%] | M1 % |
| --- | --- | --- | --- | --- |
| 3 | ≤6 | 784 | 37.8 [34.4, 41.2] | 42.9 |
| 3 | >6 | 280 | 38.9 [33.4, 44.8] | 43.0 |
| 4 | ≤9 | 2350 | 29.0 [27.2, 30.9] | 31.2 |
| 4 | >9 | 1165 | 28.7 [26.1, 31.3] | 30.6 |
| 5 | ≤12 | 2810 | 26.7 [25.1, 28.4] | 27.1 |
| 5 | >12 | 2570 | 25.5 [23.9, 27.2] | 27.0 |
| 6 | ≤14 | 1255 | 23.1 [20.9, 25.5] | 25.0 |
| 6 | >14 | 460 | 22.2 [18.6, 26.2] | 25.0 |

| Cohort | L | Draws | Varying N | Popular % [95%] | Adjusted pp/round [95%] | p |
| --- | --- | --- | --- | --- | --- | --- |
| ZL | 4 | 1145 | 990 | 28.4 [25.8, 31.1] | 0.66 [-0.96, 2.29] | 0.398 |
| ZL | 5 | 1653 | 1559 | 28.1 [26.0, 30.3] | 1.23 [-0.10, 2.57] | 0.0674 |
| ZL | 6 | 836 | 732 | 27.0 [24.1, 30.1] | -1.81 [-5.23, 1.61] | 0.257 |
| ZM | 4 | 3515 | 3090 | 27.5 [26.0, 29.0] | 1.34 [0.30, 2.38] | 0.0128 |
| ZM | 5 | 5348 | 4989 | 27.1 [25.9, 28.3] | -0.05 [-0.55, 0.46] | 0.858 |
| ZM | 6 | 1707 | 1449 | 27.5 [25.4, 29.6] | -0.80 [-3.04, 1.44] | 0.457 |
| KB | 4 | 1780 | 1590 | 29.4 [27.3, 31.5] | 1.85 [0.17, 3.53] | 0.0327 |
| KB | 5 | 2588 | 2343 | 28.8 [27.1, 30.6] | 0.82 [-0.50, 2.13] | 0.208 |
| KB | 6 | 997 | 918 | 26.2 [23.5, 29.0] | -0.92 [-4.13, 2.29] | 0.52 |
| CB | 4 | 5520 | 4955 | 27.3 [26.2, 28.5] | 0.23 [-0.76, 1.23] | 0.637 |
| CB | 5 | 10068 | 9834 | 27.1 [26.3, 28.0] | -0.13 [-0.70, 0.44] | 0.647 |
| CB | 6 | 3867 | 3182 | 28.8 [27.4, 30.2] | 0.10 [-1.28, 1.49] | 0.882 |
| CP | 4 | 7764 | 7103 | 28.2 [27.2, 29.2] | -0.08 [-0.80, 0.65] | 0.831 |
| CP | 5 | 19115 | 18712 | 26.9 [26.3, 27.5] | 0.09 [-0.42, 0.61] | 0.719 |
| CP | 6 | 10630 | 9475 | 28.8 [28.0, 29.7] | -0.26 [-0.69, 0.17] | 0.234 |
| ALL | 4 | 10324 | 9826 | 28.0 [27.1, 28.9] | -0.02 [-0.58, 0.54] | 0.953 |
| ALL | 5 | 24480 | 24065 | 26.5 [25.9, 27.0] | 0.06 [-0.35, 0.47] | 0.767 |
| ALL | 6 | 14304 | 12908 | 28.0 [27.2, 28.7] | -0.38 [-0.74, -0.01] | 0.0453 |

Video rounds range from 1 through 16. The hidden-round label is retained as encoded by the cleaner. Purchase timing, stock held by three teammates, survivorship and promotion timing are unobserved jointly. These trends cannot uniquely quantify shared-stock depletion.

## 8–9. Slot symmetry and special refreshes

Tests condition on each page’s composition: center one-hot tier or bond membership across positions before accumulating uploader scores. The omnibus slot tests combine level-specific χ²-style score tests with Bonferroni across the tested coordinates (all position pairs and tier or bond categories within each level). The p-values below use the minimum two-sided clustered marginal p times the number of estimable coordinates, so dependence between overlapping bond labels is allowed. Slot percentages are on complete pages, with L1 omitted for the exact-tier position diagnostic.

| Complete-page group | Pages L≥2 | % tier=L by chess position 0…4 [95%] | Tier symmetry adjusted p | Bond symmetry adjusted p |
| --- | --- | --- | --- | --- |
| ZL | 1051 | 27.2 [24.6, 30.0] / 26.5 [23.9, 29.2] / 27.3 [24.7, 30.1] / 26.5 [24.0, 29.3] / 16.8 [14.3, 19.7] | 0.366 | 0.574 |
| ZM | 2760 | 26.2 [24.6, 27.9] / 24.3 [22.7, 25.9] / 25.3 [23.7, 26.9] / 25.3 [23.7, 26.9] / 18.8 [17.2, 20.5] | 0.245 | 0.415 |
| KB | 1313 | 25.4 [23.2, 27.9] / 21.9 [19.8, 24.3] / 23.9 [21.7, 26.3] / 20.9 [18.8, 23.2] / 19.3 [17.1, 21.8] | 0.183 | 0.0909 |
| CB | 4849 | 23.3 [22.1, 24.5] / 22.6 [21.5, 23.8] / 22.9 [21.8, 24.1] / 22.1 [21.0, 23.3] / 22.9 [21.6, 24.3] | 0.152 | 0.358 |
| CP | 8973 | 20.2 [19.4, 21.1] / 20.0 [19.2, 20.8] / 20.0 [19.1, 20.8] / 20.5 [19.6, 21.3] / 32.4 [31.3, 33.5] | 0.0663 | 0.00646 |
| Mira≥100 (manual) | 427 | 13.8 [10.9, 17.4] / 14.3 [11.3, 17.9] / 13.8 [10.9, 17.4] / 22.2 [18.6, 26.4] / 87.2 [83.4, 90.2] | 0.000218 | 0.0288 |
| after 灵知 | 11 | 9.1 [1.6, 37.7] / 36.4 [15.2, 64.6] / 36.4 [15.2, 64.6] / 18.2 [5.1, 47.7] / 60.0 [31.3, 83.2] | 1 | 1 |
| over-level | 67 | 41.8 [30.7, 53.7] / 28.4 [19.0, 40.1] / 31.3 [21.5, 43.2] / 43.3 [32.1, 55.2] / 7.7 [2.1, 24.1] | <1e-300 | 1 |

| Target (over-tier / Kjerag / exact-tier) | Pages L≥2 | Target % by chess position 0…4 [95%] |
| --- | --- | --- |
| Mira≥100 (manual) | 427 | 13.8 [10.9, 17.4] / 14.3 [11.3, 17.9] / 13.8 [10.9, 17.4] / 22.2 [18.6, 26.4] / 87.2 [83.4, 90.2] |
| after 灵知 | 11 | 9.1 [1.6, 37.7] / 9.1 [1.6, 37.7] / 9.1 [1.6, 37.7] / 36.4 [15.2, 64.6] / 30.0 [10.8, 60.3] |
| over-level | 67 | 23.9 [15.3, 35.3] / 34.3 [24.1, 46.3] / 31.3 [21.5, 43.2] / 28.4 [19.0, 40.1] / 61.5 [42.5, 77.6] |

For the contrast table, expected counts come from ZM pages of the same shop level. The standardization includes each group’s actual level mix. Both endpoints are observed, including pages with above-level cards. Cluster uncertainty for differences includes the estimated reference probabilities.

| Group | Pages | Slots | Tier=L % | Expected % | Δ pp [95%] | p | Max=L % | Expected % | Δ pp [95%] | p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ZL | 1403 | 5990 | 38.5 [37.3, 39.8] | 39.1 | -0.58 [-1.26, 0.10] | 0.0949 | 74.0 [71.6, 76.2] | 74.9 | -0.90 [-2.48, 0.68] | 0.258 |
| ZM | 3154 | 14344 | 30.5 [29.7, 31.2] | 30.5 | 0.00 [0.00, 0.00] | 1 | 69.5 [67.8, 71.1] | 69.5 | 0.00 [0.00, 0.00] | 1 |
| KB | 1531 | 6983 | 29.7 [28.6, 30.8] | 29.6 | 0.07 [-0.79, 0.92] | 0.872 | 69.3 [66.9, 71.6] | 68.1 | 1.18 [-0.86, 3.21] | 0.251 |
| CB | 5254 | 24514 | 26.6 [26.1, 27.2] | 25.9 | 0.67 [-0.48, 1.82] | 0.248 | 67.1 [65.8, 68.4] | 64.8 | 2.31 [-1.34, 5.95] | 0.21 |
| CP | 9431 | 44802 | 24.7 [24.3, 25.1] | 22.1 | 2.51 [0.03, 4.99] | 0.0472 | 67.1 [66.2, 68.1] | 59.5 | 7.67 [-1.26, 16.59] | 0.0909 |
| Mira≥100 paid manual | 288 | 1405 | 28.0 [25.7, 30.4] | 14.9 | 13.09 [8.21, 17.96] | 1.51e-06 | 91.3 [87.5, 94.1] | 45.9 | 45.41 [23.12, 67.69] | 0.000143 |
| Mira≥100 round start | 49 | 236 | 31.4 [25.8, 37.5] | 18.3 | 13.09 [3.92, 22.25] | 0.00595 | 83.7 [71.0, 91.5] | 53.7 | 30.01 [4.88, 55.13] | 0.0201 |
| free flag | 2627 | 12888 | 22.1 [21.4, 22.9] | 16.1 | 6.06 [0.39, 11.73] | 0.0366 | 70.7 [68.9, 72.4] | 50.9 | 19.80 [-1.91, 41.51] | 0.0731 |
| paid manual | 5211 | 25175 | 21.8 [21.3, 22.3] | 20.1 | 1.70 [0.05, 3.36] | 0.0436 | 63.2 [61.9, 64.5] | 58.0 | 5.16 [-0.69, 11.00] | 0.0826 |
| round start | 1781 | 7645 | 38.3 [37.2, 39.4] | 39.0 | -0.70 [-1.90, 0.51] | 0.25 | 73.3 [71.2, 75.3] | 76.5 | -3.18 [-5.91, -0.44] | 0.0235 |
| Kjerag available | 5671 | 26964 | 24.6 [24.1, 25.1] | 22.2 | 2.35 [0.14, 4.56] | 0.0375 | 66.6 [65.4, 67.9] | 59.6 | 7.07 [-0.53, 14.68] | 0.0677 |
| Kjerag banned | 3760 | 17838 | 24.8 [24.2, 25.4] | 22.0 | 2.75 [-0.92, 6.41] | 0.139 | 67.9 [66.4, 69.3] | 59.3 | 8.57 [-4.62, 21.76] | 0.199 |
| 铃兰 leader | 1042 | 4989 | 21.4 [20.3, 22.6] | 21.5 | -0.12 [-1.58, 1.33] | 0.866 | 59.8 [56.8, 62.7] | 59.7 | 0.04 [-6.31, 6.39] | 0.99 |
| shop-mod band | 584 | 2772 | 20.9 [19.5, 22.5] | 21.8 | -0.88 [-2.32, 0.56] | 0.228 | 55.3 [51.3, 59.3] | 59.3 | -4.00 [-7.23, -0.77] | 0.0161 |
| known non-mod | 4094 | 19507 | 22.1 [21.5, 22.6] | 21.5 | 0.53 [-0.97, 2.04] | 0.481 | 60.8 [59.3, 62.3] | 58.9 | 1.92 [-3.09, 6.94] | 0.445 |
| unknown band | 4753 | 22523 | 27.4 [26.8, 27.9] | 22.7 | 4.64 [0.61, 8.66] | 0.0248 | 74.0 [72.7, 75.2] | 59.9 | 14.05 [-1.00, 29.10] | 0.0666 |
| after 灵知 | 11 | 54 | 31.5 [20.7, 44.7] | 23.3 | 8.19 [1.89, 14.49] | 0.0117 | 63.6 [35.4, 84.8] | 67.4 | -3.73 [-25.63, 18.16] | 0.734 |
| after HR record | 24 | 120 | 15.8 [10.4, 23.4] | 11.1 | 4.78 [-0.32, 9.89] | 0.0658 | 50.0 [31.4, 68.6] | 43.6 | 6.37 [-11.20, 23.93] | 0.471 |
| after dice | 592 | 2940 | 14.3 [13.0, 15.6] | 12.0 | 2.29 [-1.89, 6.48] | 0.277 | 51.7 [47.7, 55.7] | 43.8 | 7.91 [-7.83, 23.65] | 0.318 |

| Group | L | Pages | Exact tier slot % [95%] | Max=L % [95%] | Slot 0 exact % [95%] |
| --- | --- | --- | --- | --- | --- |
| ZM | 1 | 394 | 100.0 [99.7, 100.0] | 100.0 [99.0, 100.0] | 100.0 [99.0, 100.0] |
| ZM | 2 | 372 | 61.8 [59.3, 64.2] | 98.1 [96.2, 99.1] | 62.6 [57.6, 67.4] |
| ZM | 3 | 266 | 38.1 [35.2, 41.0] | 81.2 [76.1, 85.4] | 36.1 [30.6, 42.0] |
| ZM | 4 | 703 | 30.2 [28.7, 31.7] | 83.2 [80.3, 85.8] | 31.2 [27.8, 34.7] |
| ZM | 5 | 1076 | 12.5 [11.7, 13.4] | 48.5 [45.5, 51.5] | 13.5 [11.6, 15.6] |
| ZM | 6 | 343 | 7.5 [6.3, 8.8] | 31.8 [27.1, 36.9] | 8.7 [6.2, 12.2] |
| Mira≥100 paid manual | 2 | 34 | 72.8 [64.8, 79.6] | 100.0 [89.8, 100.0] | 61.8 [45.0, 76.1] |
| Mira≥100 paid manual | 3 | 1 | 50.0 [15.0, 85.0] | 100.0 [20.7, 100.0] | 0.0 [0.0, 79.3] |
| Mira≥100 paid manual | 4 | 7 | 25.7 [14.2, 42.1] | 85.7 [48.7, 97.4] | 0.0 [0.0, 35.4] |
| Mira≥100 paid manual | 5 | 84 | 28.3 [24.2, 32.8] | 94.0 [86.8, 97.4] | 16.7 [10.2, 26.1] |
| Mira≥100 paid manual | 6 | 162 | 20.2 [17.6, 23.2] | 88.3 [82.4, 92.4] | 0.6 [0.1, 3.4] |

Flags overlap. The free flag can apply at round start or to an event tagged manual. A latched threshold does not timestamp a fresh activation. The observed positions cannot locate an override on a particular draw if an ordinary card in that position already meets the requirement. The clean filters use observed outcomes (including over-level and all-same-core pages), which can select on the endpoints.

## 10. Simulator verdict

### High-confidence divergences

**Equipment tier generation.** Replace the borrowed chess tier shares in the JS oracle and C++ production item roll. A fresh-pool baseline consistent with all three strict samples is P(item tier=t | L) = nₜ cₜ / Σⱼ≤ᴸ nⱼ cⱼ, with c = (4, 6, 7, 8, 7, 3) and n = normal item counts. On 3,118 in-support ZM items, item copies gain 151.2 log-likelihood units over chess shares. The nominal lack-of-fit p is .157 for item copies and 5.33×10⁻⁶⁰ for chess. Use item eligibility and stock from GameData. Compare weighting individual remaining copies against weighting eligible IDs by their caps during subsequent validation. Initial-stock odds cannot distinguish them. The unrestricted sample rejects an exact all-61-item fresh-stock curve (p=.0073). This supports changing the source of the tier weights while leaving the precise depletion rule open.

**Miracle offer position.** For the directly visible ≥100-layer, paid, unfrozen manual refresh, target the final visible chess slot (k−1) for the exact-tier override. Across 15 videos, all 131 pages placed an exact-level card there and 18 did so in the first position. At L6 the split is 55/55 versus 0/55. This diverges from the supplied first-unsold-slot baseline. Verify the UI-to-engine slot mapping in both implementations; use the same data-driven layer condition. Placement under freezing, and whether a departed bond retains the override, remain separate questions.

**Scope gap.** Canonical custom operators occur in the live pool (178 T5 and 11 T6 labels). The zero-DIY production configuration cannot represent these pages. Track the discrepancy under the existing deferred DIY scope. The evidence does not establish shared DIY stock, the configured selections in each seat or a six-slot private pool.

### Confirmed matches and compatible approximations

**Chess odds respond to pool composition.** The strict slope is 0.98 [0.46, 1.50] across 137 videos. The fitted fixed table loses 32.6 held-out log-likelihood units against current copy weights, p=.00762. Retain stock-sensitive chess odds. The strict T3 deficits at L3 and L6 survive conditioning on the inferred bans. In held-out uploaders the fitted multipliers gain only 0.0004 nats per draw over M1 [−0.0006, 0.0013]. Selection, recognition and actual holdings prevent assignment to new official copy counts.

**Affiliated equipment survives core bans.** Ten core-granting item IDs appeared with the corresponding core inferred banned. This includes 53 banned-side observations with exactly five observed cores and item confidence ≥.90. Keep giveBondId separate from shop eligibility. The two unobserved Victoria hammer variants cannot inform a faction-ban comparison.

**Duplicate identities are legal.** ZM has 17.9% duplicate pages versus 16.5% independent and 16.0% copy-without-replacement. ZL has 18.5% versus 17.9% independent (p=.471). Retain duplicate allowance; an exact fresh-pool independent process has measurable residuals. On 1,523 strict adjacent refreshes, multiset overlap is 0.404 versus 0.385, p=.162. The bought-versus-unsold paired excess was 2.96 pp [−1.57, 7.48]. These data give no basis for adding anti-repeat or a purchase-triggered draw bonus.

### Open questions and limits on a patch

The global within-tier operator-uniformity null fails in each cohort, but multi-core operators have O/E 0.99 [0.91, 1.07] and 星极 0.89 [0.73, 1.04] in ZM. Item IDs also have residual nonuniformity and modest excess repeats. Cross-fitted ban contradictions, recognition and teammate holdings make item- or operator-specific weights premature. The two hidden operators and all four excluded items have zero decoded occurrences. No deterministic hidden-card rule can be learned solely from zero counts.

The ZL active-core estimate is −0.48 pp [−2.11, 1.15], with no detectable leader affinity. Ordinary tier/position symmetry is compatible with ZM (adjusted p=.245). There are only 11 complete after-灵知 pages. T3 slopes at L4–L6 span zero. T5 increases at L5, and the popular-card trend varies by level. None identifies the purchases of the other seats. Keep depletion, special-command routing and small passive biases distinct from the confirmed equipment and Miracle changes.

### Directly observed Miracle layers and chess-slot order

| Paid, complete, unfrozen | Pages | Videos | Uploaders | First exact N (% [95%]) | Last exact N (% [95%]) | Any exact N | Uploader sign p, last vs first |
| --- | --- | --- | --- | --- | --- | --- | --- |
| latched | 288 | 15 | 9 | 36 (12.5 [9.2, 16.8]) | 251 (87.2 [82.8, 90.5]) | 263 | 0.00391 |
| visible ≥100 | 131 | 15 | 9 | 18 (13.7 [8.9, 20.7]) | 131 (100.0 [97.2, 100.0]) | 131 | 0.00391 |
| latched, unreadable now | 157 | 3 | 3 | 18 (11.5 [7.4, 17.4]) | 120 (76.4 [69.2, 82.4]) | 132 | 0.25 |
| visible ≥100, L6 | 55 | 8 | 6 | 0 (0.0 [0.0, 6.5]) | 55 (100.0 [93.5, 100.0]) | 55 | 0.0312 |
| visible ≥100, L6, other flagged effects removed | 40 | 7 | 5 | 0 (0.0 [0.0, 8.8]) | 40 (100.0 [91.2, 100.0]) | 40 | 0.0625 |

The last position is k−1 among chess slots, after the dedicated item slot in screen order. On directly readable threshold pages it contains the guarantee at every observed level represented. A stale latch mixes in pages without this signature. The screen observation settles visible placement. If an engine sorts or reverses offers during projection, apply the correction at that mapping.

### Uncertainty in the chess multipliers and ban signal

| Tier | M2 multiplier, uploader-robust 95% | p vs 1 |
| --- | --- | --- |
| 2 | 1.064 [1.003, 1.128] | 0.0407 |
| 3 | 0.947 [0.896, 1.001] | 0.0546 |
| 4 | 1.050 [0.997, 1.106] | 0.0661 |
| 5 | 0.970 [0.902, 1.043] | 0.399 |
| 6 | 1.143 [0.943, 1.387] | 0.169 |

| L | Match-level predicted range, percentage points T1…L |
| --- | --- |
| 2 | 31.2–46.2 / 53.8–68.8 |
| 3 | 17.9–26.3 / 28.8–37.8 / 39.0–46.9 |
| 4 | 13.1–19.2 / 20.4–27.2 / 26.3–34.0 / 25.6–33.1 |
| 5 | 11.9–17.0 / 17.8–23.3 / 23.2–29.1 / 22.0–29.2 / 11.3–14.3 |
| 6 | 11.2–14.3 / 17.8–22.0 / 21.8–27.2 / 20.9–26.7 / 10.8–12.9 / 5.5–8.1 |

### Equipment predictive gain and eligibility

| Cohort | Eligible IDs | Item-copy minus chess log score/draw [95%] | p |
| --- | --- | --- | --- |
| ZL | 1395 | 0.0448 [0.0300, 0.0596] | 1.63e-07 |
| ZM | 3118 | 0.0485 [0.0393, 0.0576] | 5.19e-15 |
| KB | 1511 | 0.0405 [0.0267, 0.0543] | 3.3e-06 |
| CB | 5190 | 0.0504 [0.0431, 0.0577] | 7.58e-20 |
| CP | 9273 | 0.0548 [0.0459, 0.0637] | 5.15e-18 |
| ALL | 12189 | 0.0523 [0.0450, 0.0596] | 6.2e-21 |

Two normal-catalogue hammer variants have zero observations even when their faction is active. The extractor loads non-golden item names directly from the item catalogue. Gift-only acquisition, eligibility and confusion among visually similar variants remain alternatives. At T5 the full sample has 0/1,763 电流维式重锤 despite roughly 147 expected if all 12 items were equally eligible. At T6 there are 0/157 终极维式重锤 against roughly 26 expected. Audit the candidate set before interpreting fine differences among tier models.

### Active addon and core bonds considered together

| Cohort | Built-in draws | Switching bond opportunities | Within-stratum activation Δ pp [95%] | p |
| --- | --- | --- | --- | --- |
| ZL | 5483 | 10907 | -0.26 [-1.54, 1.03] | 0.683 |
| ZM | 13701 | 30515 | -0.54 [-1.39, 0.31] | 0.208 |
| KB | 6710 | 13668 | -1.19 [-2.07, -0.32] | 0.0105 |
| CB | 23851 | 63557 | -0.31 [-0.84, 0.23] | 0.254 |
| CP | 43833 | 136692 | -0.17 [-0.67, 0.34] | 0.515 |

### Direct contrasts between refresh and leader groups

| Contrast, weighted to first group’s level mix | First pages | Second pages | Exact-tier Δ pp [95%] | p | Max-tier Δ pp [95%] | p |
| --- | --- | --- | --- | --- | --- | --- |
| free flag vs paid manual | 2627 | 5211 | 4.00 [-1.15, 9.16] | 0.125 | 12.75 [-6.15, 31.65] | 0.182 |
| paid manual vs nonfree round start | 5211 | 1593 | 2.37 [0.57, 4.16] | 0.0105 | 7.63 [1.89, 13.37] | 0.00999 |
| Kjerag active vs banned | 5671 | 3760 | -0.28 [-3.02, 2.46] | 0.841 | -0.93 [-8.98, 7.11] | 0.817 |
| 铃兰 vs Kjerag banned | 757 | 3760 | -2.89 [-5.82, 0.05] | 0.0539 | -7.90 [-17.65, 1.85] | 0.109 |
| known shop-mod vs known non-mod | 584 | 4094 | -1.32 [-3.49, 0.85] | 0.223 | -5.54 [-11.80, 0.73] | 0.0809 |

## Reproduction

Run `python -B -X utf8 astra_analysis.py` from this directory. astra_shop_pool.py defines the finite-state model and astra_shop_events.py links snapshots and evaluates repeat and item outcomes. Inputs include the three Parquet tables, matches_summary.csv, the supplied spec, existing pipeline_run/extracted snapshots and the repository’s read-only official band affiliation map. No captures, simulator executions or training data were produced. The supplied theoretical_baseline.py defines the single-state comparison; this implementation batches its fresh-pool and finite-copy formulas over matched ban configurations.

### Input SHA-256

| Input | SHA-256 |
| --- | --- |
| all_transitions_clean.parquet | 47ef12a5e58839f8fb0a9024dbd04bfbf6e5148cc784910098609e67574482e7 |
| card_draws_clean.parquet | 87429012f3c8b0bce1a9d276611d842b847a0e268f9beb7bb944992e1fc1548b |
| rolls_raw_clean.parquet | 182e778bb27a1f27bd70651652bc8c58133c9eb806cad27758e5b7de8bdf56ec |
| matches_summary.csv | 91c1e917489931b97ee1e0306bc39a47c6c68d62a16f670541d20565c21ed2f3 |
| v3_1_1_shop_spec.json | 814f39e76d5da779930e0ae8c46182bde786b859a839bd02d0cadc44520d56d2 |
| theoretical_baseline.py | 78cc2e8a88349b1c49396286eb1e3707fbad3bb59d991d9f05b78f6133ee9c02 |

## Detailed sensitivity tables

### Chess tier curves across the other cohorts

| Cohort | L | N | Observed tier % [95%] | M1 seen % |
| --- | --- | --- | --- | --- |
| ZL | 1 | 1056 | 100.0 [99.6, 100.0] | 100.0 |
| ZL | 2 | 768 | 39.5 [36.1, 43.0] / 60.5 [57.0, 63.9] | 40.0 / 60.0 |
| ZL | 3 | 516 | 24.2 [20.7, 28.1] / 41.1 [36.9, 45.4] / 34.7 [30.7, 38.9] | 23.5 / 34.8 / 41.7 |
| ZL | 4 | 1145 | 16.2 [14.1, 18.4] / 25.3 [22.9, 27.9] / 28.8 [26.3, 31.5] / 29.7 [27.1, 32.4] | 16.6 / 24.1 / 29.4 / 29.8 |
| ZL | 5 | 1665 | 15.0 [13.3, 16.7] / 21.3 [19.4, 23.3] / 26.6 [24.5, 28.8] / 24.9 [22.8, 27.0] / 12.3 [10.8, 14.0] | 14.5 / 20.9 / 25.6 / 26.3 / 12.8 |
| ZL | 6 | 840 | 14.0 [11.9, 16.6] / 20.2 [17.7, 23.1] / 21.4 [18.8, 24.3] / 25.8 [23.0, 28.9] / 10.8 [8.9, 13.1] / 7.6 [6.0, 9.6] | 13.3 / 20.0 / 23.9 / 24.1 / 11.7 / 7.0 |
| KB | 1 | 654 | 100.0 [99.4, 100.0] | 100.0 |
| KB | 2 | 492 | 42.3 [38.0, 46.7] / 57.7 [53.3, 62.0] | 40.8 / 59.2 |
| KB | 3 | 452 | 21.5 [17.9, 25.5] / 38.7 [34.3, 43.3] / 39.8 [35.4, 44.4] | 23.5 / 33.2 / 43.4 |
| KB | 4 | 1780 | 15.7 [14.1, 17.5] / 24.3 [22.4, 26.4] / 29.8 [27.7, 31.9] / 30.2 [28.1, 32.3] | 16.7 / 24.0 / 31.1 / 28.2 |
| KB | 5 | 2605 | 15.0 [13.7, 16.4] / 21.9 [20.3, 23.5] / 25.1 [23.5, 26.8] / 25.3 [23.7, 27.0] / 12.7 [11.5, 14.0] | 14.7 / 20.6 / 27.1 / 24.7 / 12.9 |
| KB | 6 | 1000 | 11.4 [9.6, 13.5] / 20.8 [18.4, 23.4] / 24.0 [21.5, 26.7] / 25.6 [23.0, 28.4] / 9.5 [7.8, 11.5] / 8.7 [7.1, 10.6] | 13.0 / 19.9 / 25.1 / 23.7 / 11.7 / 6.6 |
| CB | 1 | 1215 | 100.0 [99.7, 100.0] | 100.0 |
| CB | 2 | 2032 | 37.9 [35.9, 40.1] / 62.1 [59.9, 64.1] | 40.2 / 59.8 |
| CB | 3 | 1752 | 23.9 [22.0, 26.0] / 37.0 [34.8, 39.3] / 39.0 [36.8, 41.3] | 23.3 / 33.8 / 42.9 |
| CB | 4 | 5520 | 16.2 [15.2, 17.2] / 24.8 [23.7, 26.0] / 29.2 [28.0, 30.4] / 29.8 [28.6, 31.1] | 16.4 / 24.3 / 31.0 / 28.3 |
| CB | 5 | 10115 | 14.2 [13.5, 14.9] / 21.7 [21.0, 22.6] / 25.9 [25.1, 26.8] / 24.8 [24.0, 25.7] / 13.3 [12.7, 14.0] | 14.3 / 21.2 / 27.1 / 24.6 / 12.8 |
| CB | 6 | 3880 | 13.1 [12.1, 14.2] / 19.5 [18.3, 20.8] / 22.6 [21.3, 23.9] / 24.2 [22.9, 25.5] / 11.2 [10.2, 12.2] / 9.5 [8.6, 10.4] | 13.0 / 20.1 / 25.1 / 23.3 / 11.9 / 6.6 |
| CP | 1 | 1368 | 100.0 [99.7, 100.0] | 100.0 |
| CP | 2 | 3328 | 36.5 [34.9, 38.2] / 63.5 [61.8, 65.1] | 40.2 / 59.8 |
| CP | 3 | 2354 | 23.6 [21.9, 25.3] / 37.8 [35.9, 39.8] / 38.6 [36.7, 40.6] | 23.1 / 33.8 / 43.1 |
| CP | 4 | 7764 | 15.9 [15.1, 16.7] / 24.5 [23.6, 25.5] / 29.4 [28.4, 30.4] / 30.3 [29.3, 31.3] | 16.5 / 24.3 / 30.9 / 28.3 |
| CP | 5 | 19227 | 13.9 [13.4, 14.4] / 21.2 [20.6, 21.8] / 26.0 [25.4, 26.7] / 24.5 [23.9, 25.1] / 14.3 [13.9, 14.9] | 14.3 / 21.1 / 27.1 / 24.6 / 12.8 |
| CP | 6 | 10660 | 12.8 [12.2, 13.5] / 18.2 [17.5, 19.0] / 22.1 [21.3, 22.9] / 21.8 [21.1, 22.6] / 10.6 [10.0, 11.2] / 14.5 [13.8, 15.2] | 13.2 / 20.0 / 25.4 / 23.1 / 11.8 / 6.6 |
| ALL | 1 | 1521 | 100.0 [99.7, 100.0] | 100.0 |
| ALL | 2 | 3656 | 37.6 [36.1, 39.2] / 62.4 [60.8, 63.9] | 40.3 / 59.7 |
| ALL | 3 | 3086 | 24.5 [23.0, 26.0] / 35.5 [33.8, 37.2] / 40.1 [38.3, 41.8] | 23.2 / 33.8 / 43.0 |
| ALL | 4 | 10645 | 15.9 [15.2, 16.6] / 23.7 [22.9, 24.5] / 31.2 [30.3, 32.1] / 29.2 [28.3, 30.1] | 16.6 / 24.2 / 30.9 / 28.3 |
| ALL | 5 | 25221 | 13.5 [13.1, 14.0] / 20.5 [20.0, 21.0] / 27.1 [26.6, 27.7] / 24.1 [23.5, 24.6] / 14.8 [14.4, 15.2] | 14.3 / 21.1 / 27.1 / 24.6 / 12.8 |
| ALL | 6 | 14820 | 12.3 [11.8, 12.8] / 17.7 [17.1, 18.3] / 23.3 [22.6, 23.9] / 21.0 [20.4, 21.7] / 10.6 [10.1, 11.1] / 15.1 [14.6, 15.7] | 13.2 / 20.0 / 25.4 / 23.1 / 11.8 / 6.6 |

### Chess model comparison by cohort

| Cohort | Model | Draws | log L | AIC | BIC |
| --- | --- | --- | --- | --- | --- |
| ZL | M1 0 | 5990 | -6686.7 | 13373.4 | 13373.4 |
| ZL | M1 2 | 5990 | -6689.2 | 13378.5 | 13378.5 |
| ZL | M1 6 | 5990 | -6705.8 | 13411.5 | 13411.5 |
| ZL | M1 seen | 5990 | -6687.0 | 13374.0 | 13374.0 |
| ZL | M2 seen | 5990 | -6683.8 | 13377.6 | 13411.0 |
| ZL | M3 fixed | 5990 | -6683.8 | 13397.6 | 13498.1 |
| ZM | M1 0 | 14344 | -18295.7 | 36591.4 | 36591.4 |
| ZM | M1 2 | 14344 | -18300.6 | 36601.1 | 36601.1 |
| ZM | M1 6 | 14344 | -18341.8 | 36683.7 | 36683.7 |
| ZM | M1 seen | 14344 | -18296.4 | 36592.8 | 36592.8 |
| ZM | M2 seen | 14344 | -18281.5 | 36573.0 | 36610.9 |
| ZM | M3 fixed | 14344 | -18293.2 | 36616.4 | 36729.9 |
| KB | M1 0 | 6983 | -9044.0 | 18088.1 | 18088.1 |
| KB | M1 2 | 6983 | -9046.3 | 18092.6 | 18092.6 |
| KB | M1 6 | 6983 | -9067.3 | 18134.5 | 18134.5 |
| KB | M1 seen | 6983 | -9044.6 | 18089.1 | 18089.1 |
| KB | M2 seen | 6983 | -9033.9 | 18077.7 | 18112.0 |
| KB | M3 fixed | 6983 | -9033.0 | 18096.1 | 18198.8 |
| CB | M1 0 | 24514 | -33397.7 | 66795.5 | 66795.5 |
| CB | M1 2 | 24514 | -33386.0 | 66771.9 | 66771.9 |
| CB | M1 6 | 24514 | -33432.4 | 66864.9 | 66864.9 |
| CB | M1 seen | 24514 | -33397.2 | 66794.5 | 66794.5 |
| CB | M2 seen | 24514 | -33356.8 | 66723.7 | 66764.2 |
| CB | M3 fixed | 24514 | -33382.8 | 66795.5 | 66917.1 |
| CP | M1 0 | 44701 | -64722.2 | 129444.5 | 129444.5 |
| CP | M1 2 | 44701 | -64604.4 | 129208.7 | 129208.7 |
| CP | M1 6 | 44701 | -64553.7 | 129107.4 | 129107.4 |
| CP | M1 seen | 44701 | -64709.2 | 129418.3 | 129418.3 |
| CP | M2 seen | 44701 | -64263.0 | 128536.0 | 128579.5 |
| CP | M3 fixed | 44701 | -64301.6 | 128633.2 | 128763.8 |
| ALL | M1 0 | 58949 | -86574.8 | 173149.7 | 173149.7 |
| ALL | M1 2 | 58949 | -86386.7 | 172773.4 | 172773.4 |
| ALL | M1 6 | 58949 | -86268.8 | 172537.6 | 172537.6 |
| ALL | M1 seen | 58949 | -86546.8 | 173093.7 | 173093.7 |
| ALL | M2 seen | 58949 | -85858.4 | 171726.7 | 171771.7 |
| ALL | M3 fixed | 58949 | -85912.9 | 171855.7 | 171990.5 |

### T3 round trends across the quality filters

| Cohort | L | Draws | Varying N | T3 pp/round [95%] | p | Joint p |
| --- | --- | --- | --- | --- | --- | --- |
| ZL | 3 | 516 | 368 | 5.98 [-2.20, 14.15] | 0.138 | 0.441 |
| ZL | 4 | 1145 | 990 | -0.73 [-3.53, 2.08] | 0.59 | 0.451 |
| ZL | 5 | 1665 | 1570 | 0.96 [-1.14, 3.06] | 0.343 | 0.281 |
| ZL | 6 | 840 | 735 | 0.42 [-1.81, 2.65] | 0.676 | 0.403 |
| ZM | 3 | 1064 | 824 | 4.35 [0.62, 8.09] | 0.0241 | 0.0519 |
| ZM | 4 | 3515 | 3090 | 0.10 [-1.01, 1.20] | 0.862 | 0.476 |
| ZM | 5 | 5380 | 5020 | 0.09 [-0.43, 0.61] | 0.737 | 0.0593 |
| ZM | 6 | 1715 | 1455 | -0.10 [-2.36, 2.17] | 0.93 | 0.289 |
| KB | 3 | 452 | 328 | 5.43 [-3.86, 14.72] | 0.227 | 0.488 |
| KB | 4 | 1780 | 1590 | 1.05 [-0.28, 2.38] | 0.114 | 0.184 |
| KB | 5 | 2605 | 2360 | 0.20 [-0.79, 1.19] | 0.68 | 0.145 |
| KB | 6 | 1000 | 920 | 0.92 [-2.31, 4.15] | 0.521 | 0.181 |
| CB | 3 | 1752 | 1436 | 0.49 [-2.60, 3.59] | 0.748 | 0.203 |
| CB | 4 | 5520 | 4955 | -0.16 [-1.23, 0.91] | 0.767 | 0.851 |
| CB | 5 | 10115 | 9870 | -0.19 [-0.74, 0.36] | 0.488 | 0.00798 |
| CB | 6 | 3880 | 3195 | 0.03 [-0.72, 0.79] | 0.927 | 0.854 |
| CP | 3 | 2354 | 1962 | 0.62 [-2.95, 4.18] | 0.728 | 0.726 |
| CP | 4 | 7764 | 7103 | 0.54 [-0.60, 1.68] | 0.346 | 0.703 |
| CP | 5 | 19227 | 18792 | 0.09 [-0.37, 0.55] | 0.702 | 0.158 |
| CP | 6 | 10660 | 9505 | -0.19 [-0.87, 0.48] | 0.567 | 0.0144 |
| ALL | 3 | 3086 | 2622 | 1.29 [-1.54, 4.12] | 0.362 | 0.462 |
| ALL | 4 | 10645 | 10079 | 0.32 [-0.63, 1.27] | 0.504 | 0.584 |
| ALL | 5 | 25221 | 24790 | 0.02 [-0.35, 0.40] | 0.902 | 0.646 |
| ALL | 6 | 14820 | 13390 | -0.15 [-0.98, 0.67] | 0.707 | 0.121 |

