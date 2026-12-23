"""Save a tiny untrained policy that fits a simulation, to test whether a benchmark runs.

Runs in LeRobot's environment: ``python zion_untrained.py <folder> <simulation> <options as JSON>``.
"""

from __future__ import annotations

import json
import sys


def main(folder: str, env_type: str, options: dict) -> None:
    import draccus
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.envs import EnvConfig, close_envs, descriptor_features, make_env
    from lerobot.policies.factory import get_policy_class, make_policy_config, make_pre_post_processors

    endpoint = options.pop("server.endpoint", "")
    if endpoint:
        options["server"] = {"endpoint": endpoint}
    config = draccus.decode(EnvConfig, {"type": env_type, **options})
    envs = make_env(config)
    try:
        env = next(e for tasks in envs.values() for e in tasks.values())
        descriptor = getattr(env, "descriptor", None)
        features = descriptor_features(descriptor) if descriptor is not None else config.features
    finally:
        close_envs(envs)
    inputs = {}
    for name, feature in features.items():
        shape = tuple(feature.shape)
        if feature.type is FeatureType.VISUAL:  # simulations put the channels last, policies first
            inputs[name] = PolicyFeature(type=FeatureType.VISUAL, shape=(shape[2], shape[0], shape[1]))
        elif feature.type is FeatureType.STATE:
            inputs[name] = feature
    policy = make_policy_config(
        "act",
        device="cpu",
        pretrained_backbone_weights=None,
        dim_model=32,
        n_heads=2,
        dim_feedforward=32,
        n_encoder_layers=1,
        n_vae_encoder_layers=1,
        latent_dim=4,
        chunk_size=8,
        n_action_steps=8,
        input_features=inputs,
        output_features={"action": features["action"]},
    )
    get_policy_class("act")(policy).save_pretrained(folder)
    for processor in make_pre_post_processors(policy):
        processor.save_pretrained(folder)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], json.loads(sys.argv[3]))
