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

# One augmentation at a time, at the paper table's strength and its DEFAULT probability
# (the probability the combined recipes use), so each row measures the recipe ingredient
# in isolation. Note this differs from the single-split ablation's p=1 convention.
SINGLE_AUGMENTATIONS = {
    name: NO_AUGMENTATIONS | active for name, active in {
        "random_noise": {"p_random_noise": 0.5, "noise_scale": 0.01},
        "constant_offset": {"p_constant_offset": 0.8, "offset_scale": 0.01},
        "gamma": {"p_gamma": 0.8, "gamma_offset": 0.002},
        "time_dependent_noise": {"p_time_dependent_noise": 0.8,
                                 "time_noise_strength": 0.01},
        "cloud_simulation": {"p_cloud_simulation": 0.02},
        "cloud_shadow": {"p_cloud_shadow": 0.02},
        "blackout": {"p_blackout": 0.02, "blackout_percentage": 0.15},
        "time_jitter": {"p_time_jitter": 0.5, "time_jitter_max": 10},
        "observation_dropout": {"p_observation_dropout": 1.0,
                                "dropout_percentage": 0.3},
        "vegetation_period": {"p_vegetation_period_modify": 0.5,
                              "veg_period_max_delta": 10},
        # not a single augmentation: the two time-agnostic positive augmentations
        # combined, meant for the no-encoding GRU (do dropout+blackout alone close the
        # gap to doy + the full positive set?)
        "dropout_blackout": {"p_observation_dropout": 1.0, "dropout_percentage": 0.3,
                             "p_blackout": 0.02, "blackout_percentage": 0.15},
    }.items()
}
