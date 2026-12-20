"""Parity checks for the guarded single-reference moment-retrieval AP."""
import copy
import itertools
import unittest
import warnings

import numpy as np

from .evaluation import compute_average_precision_detection_wrapper
from .utils import compute_average_precision_detection


def interval(start, end, score=0, video="q"):
    return {"video-id": video, "t-start": start, "t-end": end, "score": score}


def observe(call, reference, predictions, thresholds, raise_invalid=False):
    ref = copy.deepcopy(reference)
    pred = copy.deepcopy(predictions)
    for i, item in enumerate(pred):
        item["test-order"] = i
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with np.errstate(invalid="raise" if raise_invalid else "warn"):
            try:
                value, error = call(ref, pred, thresholds), None
            except (FloatingPointError, TypeError, ValueError) as exc:
                value, error = None, (type(exc), str(exc))
    return (value, error, [(w.category, str(w.message)) for w in caught],
            [p["test-order"] for p in pred], [g.get("index") for g in ref])


class SingleWindowAveragePrecisionTest(unittest.TestCase):
    def assert_matches_general(self, ref, predictions, thresholds, raise_invalid=False):
        def wrapped(gt, pred, thd):
            qid, result = compute_average_precision_detection_wrapper(("q", gt, pred), thd)
            self.assertEqual(qid, "q")
            return result

        baseline = observe(compute_average_precision_detection, ref, predictions,
                           thresholds, raise_invalid)
        candidate = observe(wrapped, ref, predictions, thresholds, raise_invalid)
        self.assertEqual(candidate[1:], baseline[1:])
        if baseline[1] is None:
            np.testing.assert_array_equal(candidate[0], baseline[0])

    def test_inclusive_thresholds_stable_ranking_and_wrong_video(self):
        reference = [interval(1.0, 3.0)]
        predictions = [
            interval(1.0, 3.0, .9, "other"), interval(0.0, 1.0, .8),
            interval(1.0, 2.0, .8), interval(1.0, 3.0, .7),
        ]
        thresholds = np.array([np.nextafter(.5, 0.), .5, np.nextafter(.5, 1.), 1.])
        _, result = compute_average_precision_detection_wrapper(
            ("q", copy.deepcopy(reference), copy.deepcopy(predictions)), thresholds)
        np.testing.assert_array_equal(result, [1/3, 1/3, 1/4, 1/4])
        for seq in (predictions, predictions[::-1], predictions[:2], []):
            self.assert_matches_general(reference, seq, thresholds)

    def test_edge_cases_keep_general_metric_behavior(self):
        ref = [interval(0.0, 2.0)]
        scored = [interval(0.0, 1.0, .9), interval(0.0, 2.0, .4)]
        cases = [
            ("NaN threshold", ref, scored, np.array([np.nan, .5, 1.])),
            ("column thresholds", ref, scored, np.array([[.5], [1.]])),
            ("mixed widths", ref, [interval(np.float32(0), np.float32(1), .9),
                                   interval(0.0, 2.0, .4)], np.array([.5, .75])),
            ("wrong-video point", ref, [interval(0., 0., .9, "other"),
                                        interval(0., 2., .4)], np.array([.5, 1.])),
            ("same-video point", [interval(0., 0.)], [interval(0., 0., .9),
                                                      interval(0., 2., .4)], np.array([.5, 1.])),
            ("nonfinite endpoint", ref, [interval(0., float("inf"), .9)], np.array([.5])),
            ("NaN score", ref, [interval(0., 1., np.nan), interval(0., 2., .4)], np.array([.5, 1.])),
            ("multiple references", ref + [interval(3., 5.)], scored, np.array([.5, 1.])),
            ("no same video", ref, [interval(0., 2., .9, "other")], np.array([.5])),
        ]
        for label, gt, pred, thresholds in cases:
            for mode in (False, True):
                with self.subTest(case=label, raise_invalid=mode):
                    self.assert_matches_general(gt, pred, thresholds, mode)

    def test_deterministic_ranking_parity(self):
        rng = np.random.default_rng(4062)
        thresholds = np.array([0., .3, .5, .75, 1., np.nan])
        for length, n_ref, repeat in itertools.product(range(8), (1, 2), range(25)):
            ref = [interval(float(st), float(st + 3))
                   for st in rng.integers(0, 10, n_ref)]
            pred = [interval(float(st), float(st + width), int(score),
                             "q" if video else "other")
                    for st, width, score, video in rng.integers(
                        (0, 1, 0, 0), (10, 6, 4, 2), (length, 4))]
            with self.subTest(count=length, references=n_ref, repeat=repeat):
                self.assert_matches_general(ref, pred, thresholds)
