"""All motion of the film. Every value is a function of t (seconds) and nothing else."""


def ease(t, start, end):
    """0 before start, 1 after end, smooth in between."""
    x = min(max((t - start) / (end - start), 0.0), 1.0)
    return x * x * x * (x * (6 * x - 15) + 10)
