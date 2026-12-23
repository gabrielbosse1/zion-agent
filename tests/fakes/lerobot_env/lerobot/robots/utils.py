def make_robot_from_config(config):
    if config.type == "metal_follower":
        from lerobot.robots.fixed_arm import FixedArm

        return FixedArm(config)
    if config.type == "pwm_arm":
        from lerobot.robots.pwm_arm import PwmArm

        return PwmArm(config)
    if config.type == "lekiwi_client":
        from lerobot.robots.net_arm import NetArm

        return NetArm(config)
    from lerobot.robots.so_follower import SOFollower

    return SOFollower(config)
