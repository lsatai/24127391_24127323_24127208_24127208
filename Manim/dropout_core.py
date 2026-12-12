import numpy as np


def dropout(h, p, training, rng):
    """p is KEEP probability. Use a persistent Generator; do not reseed per call.

    The matching local derivative wrt h is mask/p during training and 1 at
    evaluation. A full autodiff framework computes this automatically.
    """
    if not 0 < p <= 1:
        raise ValueError('Keep probability must be in (0, 1].')
    h = np.asarray(h)
    if not training:
        return h
    mask = rng.random(h.shape) < p
    return h * mask / p


if __name__ == '__main__':
    rng = np.random.default_rng(14)
    h = np.array([2., 4., 6., 8.])
    print('Training:', dropout(h, .5, True, rng))
    print('Evaluation:', dropout(h, .5, False, rng))
    draws = dropout(np.tile(h, (100000, 1)), .5, True, rng)
    print('Monte Carlo mean (approximately h):', draws.mean(axis=0))
