import cv2
import numpy as np

from describeops.stages import motion


def test_camera_pan_is_not_foreground_motion():
    background = np.random.default_rng(42).integers(0, 256, (180, 320), dtype=np.uint8)
    pan = np.roll(background, 4, axis=1)
    measured = motion._pair(background, pan)
    assert measured["aligned"]
    assert measured["changed_fraction"] < .01


def test_detects_return_to_start(tmp_path):
    before = np.zeros((180, 320), dtype=np.uint8)
    during = before.copy()
    during[50:130, 100:200] = 255
    paths = [str(tmp_path / f"{i}.png") for i in range(2)]
    for path, frame in zip(paths, (before, during)):
        assert cv2.imwrite(path, frame)
    measured = motion.measure([*paths, paths[0]])
    assert len(measured["intervals"]) == 2
    assert measured["peak_change"] > .1
    assert motion.measure(paths[:1]) == {}

