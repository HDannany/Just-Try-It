"""The scene. Builds things and asks motion.py where they are; holds no motion itself."""
import motion

FPS, DURATION, SIZE = 60, 3.0, (1920, 1080)


def setup(quality):
    raise NotImplementedError("build the scene here")


def render(t, path):
    raise NotImplementedError("place everything with motion.py, then write one PNG to path")
