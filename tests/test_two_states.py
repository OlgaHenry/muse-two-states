"""Tests of the signal chain and the model of two_states.py on made-up signals.

No headband and no recordings are used. What is checked: the features, the cleaning steps,
the sensor-contact measure, training and answering on two planted states, an honest chance
level on shuffled labels, and saving and loading of trials and models."""
import json
import os
import pickle

import numpy as np
import pytest
from scipy.signal import welch

from conftest import REPO, pink


def band_power(x, fs, lo, hi):
    f, p = welch(x, fs=fs, nperseg=int(2 * fs))
    return p[..., (f >= lo) & (f < hi)].mean(-1)


# ----------------------------------------------------------------- features

def test_features_have_four_numbers_per_channel(ts, make_trial):
    x = ts.prep(make_trial(0, np.random.default_rng(1)))
    for channels in ([0, 1, 2, 3], [1, 2, 3], [3]):
        f = ts.features(x[:, : int(ts.WINDOW * ts.FS)], channels)
        assert f.shape == (4 * len(channels),)          # theta, alpha, 1/f slope, 1/f level
        assert np.all(np.isfinite(f))


def test_features_of_a_flat_channel_are_finite(ts):
    x = np.zeros((4, int(ts.WINDOW * ts.FS)))
    assert np.all(np.isfinite(ts.features(x, [0, 1, 2, 3])))


def test_alpha_feature_follows_a_10_hz_rhythm(ts):
    rng = np.random.default_rng(2)
    n = int(ts.WINDOW * ts.FS)
    noise = pink(rng, 4, n, ts.FS)
    rhythm = 3.0 * np.sin(2 * np.pi * 10.0 * np.arange(n) / ts.FS)
    quiet, loud = ts.features(noise, [0]), ts.features(noise + rhythm, [0])
    theta, alpha, slope, level = range(4)
    assert loud[alpha] - quiet[alpha] > 1.0             # log power: much more alpha
    assert abs(loud[theta] - quiet[theta]) < 0.5        # theta barely moves
    assert abs(loud[slope] - quiet[slope]) < 0.3        # the 1/f fit leaves 7-14 Hz out


def test_slope_feature_follows_the_tilt_of_the_background(ts):
    rng = np.random.default_rng(3)
    n = int(ts.WINDOW * ts.FS)
    slopes = [np.mean([ts.features(pink(rng, 1, n, ts.FS, exponent=e), [0])[2] for _ in range(20)]) for e in (0.0, 1.0, 2.0)]
    assert abs(slopes[0]) < 0.3                          # white noise: flat
    assert -1.4 < slopes[1] < -0.6                       # 1/f
    assert -2.4 < slopes[2] < -1.6                       # 1/f^2


def test_a_trial_gives_nine_windows(ts, make_trial):
    w = ts.windows_of(make_trial(0, np.random.default_rng(4)), None, [1, 2, 3])
    expected = int((ts.TRIAL - ts.SKIP - ts.WINDOW) / ts.STEP) + 1
    assert len(w) == expected == 9                       # 3 s windows every 0.5 s, the first second skipped
    assert all(len(f) == 12 for f in w)


# ----------------------------------------------------------------- cleaning

def test_prep_removes_the_offset_and_the_mains_hum(ts):
    rng = np.random.default_rng(5)
    t = np.arange(ts.SEG_N) / ts.FS
    brain = 5.0 * np.sin(2 * np.pi * 10.0 * t)
    raw = np.tile(brain + 50.0 * np.sin(2 * np.pi * 60.0 * t) + 800.0, (4, 1)) + rng.normal(0, 0.5, (4, ts.SEG_N))
    clean = ts.prep(raw)
    assert np.all(np.abs(clean.mean(axis=1)) < 1.0)
    before, after = band_power(raw, ts.FS, 59, 61), band_power(clean, ts.FS, 59, 61)
    assert np.all(after < before / 1000.0)              # mains hum down by more than 30 dB
    kept = band_power(clean, ts.FS, 9, 11) / band_power(raw, ts.FS, 9, 11)
    assert np.all((kept > 0.8) & (kept < 1.2))          # the 10 Hz rhythm is kept


def test_eye_regression_takes_eye_movements_out_of_the_ear_channels(ts):
    rng = np.random.default_rng(6)
    n = ts.SEG_N
    t = np.arange(n) / ts.FS

    def trial():
        sideways = 40.0 * np.sin(2 * np.pi * 0.7 * t + rng.uniform(0, 6))      # gaze left / right
        updown = 60.0 * np.sin(2 * np.pi * 1.3 * t + rng.uniform(0, 6))        # blinks, gaze up / down
        brain = pink(rng, 4, n, ts.FS)
        x = brain.copy()
        x[1] += updown + sideways               # AF7
        x[2] += updown - sideways               # AF8
        x[0] += 0.30 * updown + 0.20 * sideways   # leak into TP9
        x[3] += 0.25 * updown - 0.15 * sideways   # leak into TP10
        return x, brain

    trials = [trial() for _ in range(6)]
    coefs = ts.fit_eye_coefs([x for x, _ in trials])
    x, brain = trials[0]
    cleaned = ts.remove_eyes(x, coefs)
    for ch in (0, 3):
        leak_before = np.std(x[ch] - brain[ch])
        leak_after = np.std(cleaned[ch] - brain[ch])
        assert leak_after < 0.15 * leak_before
    assert np.array_equal(cleaned[1], x[1]) and np.array_equal(cleaned[2], x[2])   # the forehead is not changed
    assert ts.remove_eyes(x, None) is x                 # no usable forehead: nothing is done


# ----------------------------------------------------------------- sensor contact

def test_stuck_tells_a_sensor_off_the_skin(ts):
    rng = np.random.default_rng(7)
    good = 800.0 + rng.normal(0, 10, 2000)
    assert ts.stuck(good) < 0.01                         # a live signal almost never repeats its extreme
    saturated = np.clip(800.0 + rng.normal(0, 400, 2000), 0.0, 1000.0)
    assert ts.stuck(saturated) > 0.3                     # sits on the rails
    alternating = np.tile([0.0, 1650.0], 1000)
    assert ts.stuck(alternating) == 1.0                  # jumps between the rails
    assert ts.stuck(np.array([])) == 1.0                 # no samples at all counts as no contact


def test_training_leaves_out_a_channel_without_contact(ts, make_bank):
    segs, labels, sessions = make_bank(per_state=4)
    segs = segs.copy()
    segs[:, 0, :] = np.tile([0.0, 1650.0], segs.shape[2] // 2)      # TP9 off the skin in every trial
    live = ts.train(segs, labels, sessions, [0, 1, 2, 3])
    assert live["channels"] == [1, 2, 3]
    assert live["coefs"] is not None                     # both forehead sensors work: eye regression stays on

    segs[:, 1, :] = np.tile([0.0, 1650.0], segs.shape[2] // 2)      # AF7 off as well
    live = ts.train(segs, labels, sessions, [0, 1, 2, 3])
    assert live["channels"] == [2, 3]
    assert live["coefs"] is None                         # eye regression only with a good forehead

    segs[:, 2:, :] = np.tile([0.0, 1650.0], segs.shape[2] // 2)
    with pytest.raises(SystemExit):
        ts.train(segs, labels, sessions, [0, 1, 2, 3])


# ----------------------------------------------------------------- the model

def answer(ts, live, seg):
    """The game's own decision for a trial: every window, minus the session's average."""
    w = np.array(ts.windows_of(seg, live["coefs"], live["channels"]))
    return float(live["model"].decision_function(w - live["offset"]).mean())


def test_model_learns_two_states_across_days(ts, make_bank, make_trial):
    segs, labels, sessions = make_bank(per_state=6, seed=10)
    live = ts.train(segs, labels, sessions, [1, 2, 3])
    assert live["n"] == 24 and set(live["means"]) == {"day1", "day2"}
    assert live["cv_acc"] > 0.9                          # whole trials held out
    assert live["scale"] > 0

    rng = np.random.default_rng(11)                      # new trials of the latest day
    hits = 0
    for _ in range(10):
        hits += answer(ts, live, make_trial(0, rng, day_shift=0.6)) < 0     # 0 = RED = counting
        hits += answer(ts, live, make_trial(1, rng, day_shift=0.6)) > 0     # 1 = BLUE = memory
    assert hits >= 18


def test_shuffled_labels_stay_at_chance(ts, make_bank):
    segs, labels, sessions = make_bank(per_state=8, seed=20)
    rng = np.random.default_rng(21)
    accs = []
    for _ in range(6):
        shuffled = labels.copy()
        for day in set(sessions):                        # shuffle inside a day, as an honest test does
            idx = np.array([i for i, s in enumerate(sessions) if s == day])
            shuffled[idx] = rng.permutation(labels[idx])
        accs.append(ts.train(segs, shuffled, sessions, [1, 2, 3])["cv_acc"])
    assert 0.3 < np.mean(accs) < 0.7                     # no labels, no answer


def test_each_session_is_centered_on_its_own_average(ts, make_bank):
    segs, labels, sessions = make_bank(per_state=4, seed=30)
    live = ts.train(segs, labels, sessions, [1, 2, 3])
    level = slice(9, 12)                                 # the 1/f level features of the three channels
    assert np.all(live["means"]["day2"][level] > live["means"]["day1"][level])   # day 2 was recorded "louder"
    assert np.array_equal(live["offset"], live["means"]["day2"])                 # the latest session is the reference

    one_extra = list(sessions) + ["day3"]                # a session with a single trial has no average of its own
    live = ts.train(np.concatenate([segs, segs[:1]]), np.append(labels, labels[0]), one_extra, [1, 2, 3])
    assert "day3" not in live["means"]


def test_training_needs_four_trials_of_each_kind(ts, make_bank):
    segs, labels, sessions = make_bank(per_state=4)
    keep = [i for i in range(len(labels)) if labels[i] == 0 or i < 6]           # 8 red, 3 blue
    with pytest.raises(SystemExit):
        ts.train(segs[keep], labels[keep], [sessions[i] for i in keep], [1, 2, 3])


def test_trained_model_survives_saving_and_loading(ts, make_bank, make_trial, tmp_path):
    segs, labels, sessions = make_bank(per_state=4, seed=40)
    live = ts.train(segs, labels, sessions, [1, 2, 3])
    path = tmp_path / "model_pytest.pkl"
    with open(path, "wb") as f:
        pickle.dump(live, f)                             # what the game does after every training
    with open(path, "rb") as f:
        again = pickle.load(f)
    seg = make_trial(1, np.random.default_rng(41))
    assert answer(ts, again, seg) == pytest.approx(answer(ts, live, seg))
    assert again["channels"] == live["channels"] and again["cv_acc"] == live["cv_acc"]


# ----------------------------------------------------------------- the shared model (transfer test)

def test_shared_model_file_matches_the_features(ts):
    m = json.load(open(os.path.join(REPO, "olga_model.json")))
    assert len(m["lda_coef"]) == 4 * len(m["channels"])
    assert m["beta"] is False and 0.5 < m["cv_acc"] <= 1.0


def test_shared_model_is_scaled_to_the_new_person(ts, make_trial):
    model = ts.Transferred(os.path.join(REPO, "olga_model.json"))
    rng = np.random.default_rng(50)
    warm_up = [f for state in (0, 1, 0, 1) for f in ts.windows_of(make_trial(state, rng), None, model.channels)]
    model.add(warm_up)
    d = model.decision_function(warm_up)
    assert d.shape == (len(warm_up),) and np.all(np.isfinite(d))

    louder = [f for f in ts.windows_of(10.0 * make_trial(0, rng, offset=0.0), None, model.channels)]
    before = model.decision_function(louder)
    model.frozen = True                                  # after the warm-up the scaling is fixed
    model.add(louder)
    assert len(model.seen) == len(warm_up)
    assert np.array_equal(model.decision_function(louder), before)


def test_shared_model_refuses_a_different_feature_set(ts, monkeypatch):
    monkeypatch.setattr(ts.A, "beta", True)              # the file was trained without beta
    with pytest.raises(SystemExit):
        ts.Transferred(os.path.join(REPO, "olga_model.json"))


# ----------------------------------------------------------------- the trial bank

def test_bank_is_saved_and_loaded_whole(ts, make_bank):
    segs, labels, sessions = make_bank(per_state=2, seed=60)
    bank = {"segs": list(segs), "labels": list(labels), "sessions": list(sessions), "bad": [False] * len(labels)}
    bank["bad"][0] = True                                # one trial marked with X
    ts.save_bank(bank)
    assert os.path.exists(ts.BANK) and not os.path.exists(ts.BANK + ".tmp.npz")   # written, then swapped
    again = ts.load_bank()
    assert np.array_equal(np.array(again["segs"]), segs)
    assert list(again["labels"]) == list(labels) and list(again["sessions"]) == list(sessions)
    assert list(again["bad"]) == bank["bad"]

    g_segs, g_labels, g_sessions = ts.good(again)        # a trial marked with X never trains the model
    assert len(g_labels) == len(labels) - 1 and len(g_sessions) == len(g_labels)
    assert ts.counts(again) == (sum(1 for l, b in zip(labels, bank["bad"]) if l == 0 and not b),
                                sum(1 for l, b in zip(labels, bank["bad"]) if l == 1 and not b))
    assert not ts.enough(again, each=6) and ts.enough(again, each=3)
    os.remove(ts.BANK)


def test_bank_of_another_headband_is_refused(ts, make_bank, monkeypatch):
    segs, labels, sessions = make_bank(per_state=1, seed=61)
    ts.save_bank({"segs": list(segs), "labels": list(labels), "sessions": list(sessions), "bad": [False] * len(labels)})
    monkeypatch.setattr(ts, "DEVICE", "athena")          # the same user name with another headband model
    with pytest.raises(SystemExit):
        ts.load_bank()
    monkeypatch.undo()
    os.remove(ts.BANK)


def test_no_bank_yet_gives_an_empty_one(ts):
    assert not os.path.exists(ts.BANK)
    assert ts.load_bank() == {"segs": [], "labels": [], "sessions": [], "bad": []}


def test_this_runs_average_is_used_once_it_has_two_trials_of_each_kind(ts, make_bank):
    segs, labels, sessions = make_bank(per_state=4, seed=70)
    live = ts.train(segs, labels, sessions, [1, 2, 3])
    bank = {"segs": list(segs), "labels": list(labels), "sessions": list(sessions), "bad": [False] * len(labels)}
    assert np.array_equal(ts.session_offset(live, bank), live["offset"])        # nothing recorded in this run yet

    for i in range(4):                                   # two red and two blue trials of this run
        bank["segs"].append(segs[i] * 2.0); bank["labels"].append(labels[i]); bank["sessions"].append(ts.STAMP); bank["bad"].append(False)
    own = ts.session_offset(live, bank)
    assert not np.array_equal(own, live["offset"])
    bank["bad"][-1] = True                               # one of them marked with X: back to the earlier average
    assert np.array_equal(ts.session_offset(live, bank), live["offset"])


# ----------------------------------------------------------------- the order of trials

def test_order_never_repeats_a_state_three_times(ts):
    for _ in range(50):
        order = ts.shuffle_limited(["left"] * 8 + ["right"] * 8)
        assert sorted(order) == ["left"] * 8 + ["right"] * 8
        assert all(not (a == b == c) for a, b, c in zip(order, order[1:], order[2:]))
