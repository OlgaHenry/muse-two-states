"""Shared setup for the tests: the program is imported the way a user starts it, but with no
headband, no window and no sound, and every signal is made up (no recordings are needed)."""
import importlib
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="session")
def ts(tmp_path_factory):
    """The module two_states, imported as `two_states.py --user pytest --board 2 --mute`.

    The program reads its command line at import, and keeps its trial bank in the current
    directory, so the tests run inside a temporary directory and never touch real trials."""
    work = tmp_path_factory.mktemp("work")
    old_cwd, old_argv = os.getcwd(), sys.argv
    os.chdir(work)
    sys.argv = ["two_states.py", "--user", "pytest", "--board", "2", "--mute"]
    sys.path.insert(0, REPO)
    try:
        yield importlib.import_module("two_states")
    finally:
        sys.argv = old_argv
        os.chdir(old_cwd)
        sys.path.remove(REPO)


def pink(rng, n_channels, n_samples, fs, exponent=1.0):
    """Noise whose power falls as 1 / f**exponent, like the EEG background (unit variance)."""
    f = np.fft.rfftfreq(n_samples, 1.0 / fs)
    shape = np.zeros_like(f)
    shape[1:] = f[1:] ** (-exponent / 2.0)
    spec = shape * (rng.normal(size=(n_channels, len(f))) + 1j * rng.normal(size=(n_channels, len(f))))
    x = np.fft.irfft(spec, n=n_samples, axis=1)
    return x / x.std(axis=1, keepdims=True)


@pytest.fixture
def make_trial(ts):
    """Factory of made-up 8 s trials of the four Muse channels (TP9, AF7, AF8, TP10).

    state 0 ("counting"): a flatter background and little alpha;
    state 1 ("memory"): a steeper background and more alpha.
    day_shift moves the whole signal level, the way a recording differs from day to day."""

    def _make(state, rng, day_shift=0.0, offset=800.0):
        n = ts.SEG_N
        t = np.arange(n) / ts.FS
        x = 10.0 * (1.0 + day_shift) * pink(rng, 4, n, ts.FS, exponent=1.0 if state == 0 else 1.4)
        alpha = (2.0 if state == 0 else 5.0) * np.sin(2 * np.pi * 10.0 * t + rng.uniform(0, 2 * np.pi))
        return x + alpha + offset           # raw Muse samples ride on a large constant offset

    return _make


@pytest.fixture
def make_bank(make_trial):
    """Factory of a small training set: `per_state` trials of each state in each of two sessions,
    the second session shifted in level more than the two states differ."""

    def _make(per_state=6, seed=0):
        rng = np.random.default_rng(seed)
        segs, labels, sessions = [], [], []
        for session, shift in (("day1", 0.0), ("day2", 0.6)):
            for k in range(per_state):
                for state in (0, 1):
                    segs.append(make_trial(state, rng, day_shift=shift))
                    labels.append(state)
                    sessions.append(session)
        return np.array(segs), np.array(labels), sessions

    return _make
