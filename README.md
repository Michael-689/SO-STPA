# SO-STPA

To provide a more comprehensive description of the safety evaluation methodology adopted in this study, supplementary mathematical definitions of the safety evaluation metrics used in the AV-X and AV-LC scenarios are provided in [Supplementary Safety Metrics].

These metrics characterize different aspects of driving safety, including temporal safety margins, spatial safety margins, relative interaction severity, and collision-avoidance demand.

Specifically, the supplementary document presents the mathematical definitions of the TTC ECDF, TTC median, TTC P10, mean per-run minimum positive longitudinal distance, mean relative closing speed at conflict onset, and 95th-percentile DRAC.

The supplementary definitions follow the terminology, mathematical notation, and evaluation principles adopted in the manuscript, providing additional mathematical details to facilitate a better understanding of the simulation-based safety evaluation and the corresponding comparative results.


CARLA-based PPO training code for the paper:

The code includes AV-X car-following and AV-LC lane-changing scenarios with STPA and SO-STPA reward strategies.

Requirements: CARLA 0.9.14, Python, PyTorch, Stable-Baselines3.

Run:

```bash
python so_stpa_carla_training.py
```
