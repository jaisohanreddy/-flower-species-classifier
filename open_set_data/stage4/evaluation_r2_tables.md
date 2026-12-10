# Stage 4 evaluation tables (generated)

## A. known_test (647)

| Run | Closed acc | Closed macro F1 | Open FRR % | Accepted species acc % | Correct & accepted % |
|---|---|---|---|---|---|
| control5 / 42 | 0.867 | 0.865 | 6.5 | 90.4 | 84.5 |
| control5 / 43 | 0.850 | 0.847 | 6.3 | 88.8 | 83.2 |
| control5 / 44 | 0.873 | 0.872 | 6.2 | 91.1 | 85.5 |
| specialist6 / 42 | 0.869 | 0.868 | 5.6 | 87.7 | 82.8 |
| specialist6 / 43 | 0.870 | 0.868 | 5.3 | 87.8 | 83.2 |
| specialist6 / 44 | 0.867 | 0.864 | 6.3 | 87.3 | 81.8 |

| Seed | McNemar open-set (c5 only / s6 only / p) | McNemar closed-set (c5 only / s6 only / p) |
|---|---|---|
| 42 | 43 / 32 / 0.248 | 20 / 21 / 1 |
| 43 | 32 / 32 / 1 | 15 / 28 / 0.066 |
| 44 | 43 / 19 / 0.00316 | 19 / 15 / 0.608 |

## B. other_test (665, 10 species)

| Run | Rejected as unknown % (CI) | Given a known class % | AUROC (suppl.) |
|---|---|---|---|
| control5 / 42 | 19.4 (16.6-22.6) | 80.6 | 0.811 |
| control5 / 43 | 18.5 (15.7-21.6) | 81.5 | 0.762 |
| control5 / 44 | 22.9 (19.8-26.2) | 77.1 | 0.802 |
| specialist6 / 42 | 93.7 (91.6-95.3) | 6.3 | 0.988 |
| specialist6 / 43 | 93.5 (91.4-95.2) | 6.5 | 0.986 |
| specialist6 / 44 | 94.3 (92.2-95.8) | 5.7 | 0.987 |

| Paired difference (specialist6 - control5) | pp | 95% CI (species bootstrap) |
|---|---|---|
| seed_42 | +74.3 | +68.8 to +78.5 |
| seed_43 | +75.0 | +70.0 to +80.8 |
| seed_44 | +71.4 | +65.4 to +77.7 |
| mean_of_seeds | +73.6 | +68.7 to +78.3 |

| Species (n) | control5 42/43/44 % | specialist6 42/43/44 % |
|---|---|---|
| bearded iris (54) | 13.0/5.6/14.8 | 98.2/98.2/98.2 |
| canterbury bells (40) | 5.0/5.0/7.5 | 87.5/97.5/97.5 |
| clematis (100) | 25.0/29.0/37.0 | 100.0/100.0/100.0 |
| giant white arum lily (56) | 17.9/28.6/23.2 | 89.3/91.1/89.3 |
| pelargonium (71) | 35.2/25.4/25.4 | 93.0/87.3/88.7 |
| poinsettia (23) | 21.7/21.7/30.4 | 95.7/100.0/95.7 |
| primula (93) | 17.2/20.4/21.5 | 97.8/98.9/96.8 |
| snapdragon (87) | 1.1/2.3/1.1 | 77.0/74.7/85.1 |
| toad lily (41) | 39.0/19.5/41.5 | 100.0/92.7/92.7 |
| watercress (100) | 22.0/21.0/28.0 | 98.0/99.0/98.0 |

## D. unknown_test (1,383, 20 species; second use)

| Run | Rejected as unknown % (CI) | Given a known class % | AUROC (suppl.) |
|---|---|---|---|
| control5 / 42 | 13.1 (11.4-15.0) | 86.9 | 0.764 |
| control5 / 43 | 14.5 (12.8-16.5) | 85.5 | 0.719 |
| control5 / 44 | 14.2 (12.5-16.2) | 85.8 | 0.762 |
| specialist6 / 42 | 73.4 (71.0-75.7) | 26.6 | 0.920 |
| specialist6 / 43 | 74.0 (71.6-76.2) | 26.0 | 0.921 |
| specialist6 / 44 | 75.7 (73.4-77.9) | 24.3 | 0.918 |

| Paired difference (specialist6 - control5) | pp | 95% CI (species bootstrap) |
|---|---|---|
| seed_42 | +60.3 | +43.6 to +74.7 |
| seed_43 | +59.4 | +41.9 to +74.2 |
| seed_44 | +61.5 | +44.1 to +76.3 |
| mean_of_seeds | +60.4 | +43.3 to +75.0 |

| Species (n) | control5 42/43/44 % | specialist6 42/43/44 % |
|---|---|---|
| barbeton daisy (126) | 25.4/31.8/24.6 | 38.9/42.1/34.1 |
| black-eyed susan (54) | 25.9/27.8/16.7 | 0.0/0.0/0.0 |
| blackberry lily (48) | 2.1/14.6/14.6 | 91.7/95.8/100.0 |
| camellia (91) | 0.0/0.0/1.1 | 78.0/79.1/79.1 |
| canna lily (82) | 7.3/7.3/13.4 | 97.6/93.9/96.3 |
| cautleya spicata (50) | 32.0/38.0/32.0 | 92.0/94.0/90.0 |
| colt's foot (84) | 3.6/8.3/4.8 | 8.3/7.1/2.4 |
| foxglove (160) | 1.2/2.5/1.9 | 86.2/86.9/92.5 |
| gaura (67) | 19.4/10.4/13.4 | 50.8/46.3/64.2 |
| hard-leaved pocket orchid (58) | 24.1/36.2/32.8 | 98.3/98.3/98.3 |
| lenten rose (67) | 23.9/22.4/26.9 | 94.0/89.5/94.0 |
| mexican aster (40) | 45.0/50.0/32.5 | 85.0/90.0/87.5 |
| monkshood (46) | 21.7/6.5/17.4 | 97.8/93.5/97.8 |
| moon orchid (40) | 10.0/22.5/15.0 | 97.5/97.5/90.0 |
| prince of wales feathers (40) | 15.0/7.5/15.0 | 70.0/75.0/70.0 |
| red ginger (1) | 0.0/0.0/0.0 | 100.0/100.0/100.0 |
| ruby-lipped cattleya (75) | 2.7/1.3/5.3 | 100.0/100.0/100.0 |
| siam tulip (39) | 2.6/2.6/2.6 | 76.9/69.2/97.4 |
| sweet william (85) | 21.2/24.7/29.4 | 80.0/92.9/88.2 |
| sword lily (130) | 3.9/1.5/4.6 | 81.5/80.8/87.7 |

## C. Source-bias check (specialist6, top-class 'other')

| Seed | Species | n Ox / Kg | Other rate Ox % | Other rate Kg % | Diff pp | Mean P(other) Ox / Kg | Diff |
|---|---|---|---|---|---|---|---|
| 42 | oxeye daisy vs daisy | 25 / 115 | 0.0 | 1.7 | -1.7 | 0.006 / 0.015 | -0.009 |
| 42 | common dandelion vs dandelion | 46 / 157 | 0.0 | 0.0 | +0.0 | 0.000 / 0.004 | -0.004 |
| 42 | rose vs rose | 85 / 117 | 9.4 | 1.7 | +7.7 | 0.110 / 0.043 | +0.067 |
| 42 | sunflower vs sunflower | 30 / 110 | 0.0 | 0.0 | +0.0 | 0.003 / 0.001 | +0.001 |
| 42 | **overall** | | | | **+1.49** | | **+0.0139** |
| 43 | oxeye daisy vs daisy | 25 / 115 | 0.0 | 1.7 | -1.7 | 0.013 / 0.024 | -0.010 |
| 43 | common dandelion vs dandelion | 46 / 157 | 0.0 | 0.0 | +0.0 | 0.003 / 0.007 | -0.004 |
| 43 | rose vs rose | 85 / 117 | 9.4 | 3.4 | +6.0 | 0.113 / 0.055 | +0.059 |
| 43 | sunflower vs sunflower | 30 / 110 | 0.0 | 0.0 | +0.0 | 0.008 / 0.012 | -0.004 |
| 43 | **overall** | | | | **+1.06** | | **+0.0101** |
| 44 | oxeye daisy vs daisy | 25 / 115 | 0.0 | 1.7 | -1.7 | 0.006 / 0.019 | -0.013 |
| 44 | common dandelion vs dandelion | 46 / 157 | 0.0 | 0.0 | +0.0 | 0.001 / 0.007 | -0.007 |
| 44 | rose vs rose | 85 / 117 | 12.9 | 7.7 | +5.2 | 0.155 / 0.076 | +0.079 |
| 44 | sunflower vs sunflower | 30 / 110 | 0.0 | 0.0 | +0.0 | 0.003 / 0.005 | -0.002 |
| 44 | **overall** | | | | **+0.88** | | **+0.0143** |

Decision (mean of seeds): other-rate difference +1.14 pp (threshold 10), mean P(other) difference +0.0128 (threshold 0.1) -> variant A passes.

## D. End to end through the Stage 3 gate

| Run | Known: correct species % | Known: gate-rejected % | Known: labelled unknown % | Unknown: labelled unknown % | Unknown: gate-rejected % | Unknown: given a species % |
|---|---|---|---|---|---|---|
| control5 / 42 | 79.4 | 8.5 | 5.1 | 12.5 | 3.0 | 84.5 |
| control5 / 43 | 78.8 | 8.5 | 4.5 | 14.1 | 3.0 | 82.9 |
| control5 / 44 | 80.4 | 8.5 | 4.2 | 13.5 | 3.0 | 83.4 |
| specialist6 / 42 | 77.9 | 8.5 | 4.5 | 71.2 | 3.0 | 25.8 |
| specialist6 / 43 | 77.9 | 8.5 | 4.5 | 71.8 | 3.0 | 25.2 |
| specialist6 / 44 | 76.8 | 8.5 | 5.4 | 73.5 | 3.0 | 23.4 |
