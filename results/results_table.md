| Controller | Avg queue (veh) | Avg delay (s) | Throughput (veh/episode) | Switches | Blocked |
|---|---|---|---|---|---|
| Random | 69.08 | 152.47 | 222.6 | 119.8 | 69.6 |
| Fixed-time (tuned) | 11.19 | 20.22 | 385.5 | 30.0 | 0.0 |
| Actuated rule (tuned) | 5.44 | 9.82 | 391.8 | 43.4 | 0.0 |
| Q-learning | 4.91 ± 0.14 | 8.88 ± 0.26 | 392.2 | 43.4 | 0.0 |

Q-learning: mean ± std over 10 training seeds; every controller is evaluated on the same 100 held-out episodes.
