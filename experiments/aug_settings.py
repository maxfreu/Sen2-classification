"""Augmentation settings for the ladder experiments.

`POSITIVE_AUGMENTATIONS` is the winning configuration of the augmentation ablation
(`output/augmentation_study_summary.md`, run
`00_positive_augmentations_default_probabilities_best_strengths`): the four
time-structure augmentations that improved accuracy, at their best strengths and default
probabilities, with every radiometric augmentation disabled. `NO_AUGMENTATIONS` disables
everything (the ablation's baseline).
"""

NO_AUGMENTATIONS = {
    "p_random_noise": 0.0,
    "p_constant_offset": 0.0,
    "p_gamma": 0.0,
    "p_time_dependent_noise": 0.0,
    "p_time_jitter": 0.0,
    "p_vegetation_period_modify": 0.0,
    "p_observation_dropout": 0.0,
    "p_blackout": 0.0,
    "p_cloud_simulation": 0.0,
    "p_cloud_shadow": 0.0,
}

POSITIVE_AUGMENTATIONS = NO_AUGMENTATIONS | {
    "p_time_jitter": 0.5, "time_jitter_max": 10,
    "p_blackout": 0.02, "blackout_percentage": 0.15,
    "p_observation_dropout": 1, "dropout_percentage": 0.3,
    "p_vegetation_period_modify": 0.5, "veg_period_max_delta": 10,
}
