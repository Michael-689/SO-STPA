# SO-STPA
Supplementary mathematical definitions of the safety evaluation metrics used in the AV-X and AV-LC scenarios, including the TTC ECDF, TTC median, TTC P10, mean per-run minimum positive longitudinal distance, mean relative closing speed at conflict onset, and 95th-percentile DRAC, are provided in [Supplementary Safety Metrics].

CARLA-based PPO training code for the paper:

The code includes AV-X car-following and AV-LC lane-changing scenarios with STPA and SO-STPA reward strategies.

Requirements: CARLA 0.9.14, Python, PyTorch, Stable-Baselines3.

Run:

```bash
python so_stpa_carla_training.py
```
