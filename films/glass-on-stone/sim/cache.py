"""Read the saved simulation: position and turn of every cell at any real time."""
from pathlib import Path
import numpy as np
import motion


def matrices(q):
    w, x, y, z = q.T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)


class Cache:
    def __init__(self, path=Path(__file__).with_name("cache.npz")):
        self.__dict__.update({k: v for k, v in np.load(path).items()})

    def at(self, s):
        """Real time s (0 = hit) -> positions (n,3), rotations (n,3,3) of the cells."""
        if s < self.start:
            shift, lean = motion.fall(s)
            c, n = np.cos(lean), np.sin(lean)
            R = np.array([[c, 0, n], [0, 1, 0], [-n, 0, c]])
            return (self.com - self.glass_com) @ R.T + [shift[0], shift[1], self.lift + shift[2]], np.tile(R, (len(self.com), 1, 1))
        x = min((s - float(self.start)) * float(self.rate), len(self.state) - 1)
        i = min(int(x), len(self.state) - 2)
        a, b = self.state[i].astype(float), self.state[i + 1].astype(float)
        f = x - i
        qb = b[:, 3:] * np.sign((a[:, 3:] * b[:, 3:]).sum(1, keepdims=True) + 1e-30)
        q = (1 - f) * a[:, 3:] + f * qb
        return (1 - f) * a[:, :3] + f * b[:, :3], matrices(q / np.linalg.norm(q, axis=1, keepdims=True))
