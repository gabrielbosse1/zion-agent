def make_cameras_from_configs(configs):
    from lerobot.cameras.opencv import OpenCVCamera

    return {key: OpenCVCamera(config) for key, config in configs.items()}
