"""Test tiền xử lý, độ đo và cách chia CV. Chạy: python -m unittest discover tests"""

import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import preprocess  # noqa: E402
from analyze_repeats import seen_in_train  # noqa: E402
from device_config import DEVICE_CATEGORY_MAP  # noqa: E402
from metrics_utils import (  # noqa: E402
    macro_f1_score_fixed_labels,
    macro_f1_score_present_labels,
)
from tune_and_prune import ForwardDaySplit  # noqa: E402

GATEWAY = preprocess.ROUTER_GATEWAY_MAC
CAM, HUB = "aa:aa:aa:aa:aa:aa", "bb:bb:bb:bb:bb:bb"
DEVICES = {CAM: "Dropcam", HUB: "Smart Things", GATEWAY: "Gateway"}


def packets(*rows):
    columns = ["TIME", "Size", "eth.src", "eth.dst", "IP.proto", "port.src", "port.dst"]
    return pd.DataFrame(rows, columns=columns)


class WindowFeatureTests(unittest.TestCase):
    def features(self, *rows):
        result = preprocess.extract_window_features(packets(*rows), DEVICES)
        return result.set_index(["device", "window_id"])

    def test_statistics_for_one_window(self):
        row = self.features(
            (100, 60, CAM, GATEWAY, 6, 5000, 443),
            (100, 100, GATEWAY, CAM, 6, 443, 5000),
            (105, 80, CAM, GATEWAY, 17, 5001, 53),
        ).loc[("Dropcam", 10)]
        self.assertEqual(row["pkt_count"], 3)
        self.assertEqual(row["byte_count"], 240)
        self.assertEqual((row["size_min"], row["size_max"], row["size_mean"]), (60, 100, 80))
        self.assertAlmostEqual(row["out_ratio"], 2 / 3)
        self.assertAlmostEqual(row["tcp_ratio"], 2 / 3)
        self.assertEqual((row["has_dns"], row["has_http_https"], row["has_ntp"]), (1, 1, 0))
        self.assertEqual(row["active_seconds"], 2)

    def test_local_traffic_counts_for_both_devices(self):
        result = self.features((100, 60, CAM, HUB, 6, 5000, 80))
        self.assertEqual(result.loc[("Dropcam", 10), "out_ratio"], 1)
        self.assertEqual(result.loc[("Smart Things", 10), "out_ratio"], 0)

    def test_windows_do_not_overlap(self):
        result = self.features(
            (109, 60, CAM, GATEWAY, 6, 1, 2), (110, 60, CAM, GATEWAY, 6, 1, 2)
        )
        self.assertEqual(list(result["pkt_count"]), [1, 1])

    def test_gateway_and_unknown_macs_are_ignored(self):
        df = packets((100, 60, GATEWAY, "ff:ff:ff:ff:ff:ff", 17, 1, 2))
        self.assertTrue(preprocess.extract_window_features(df, DEVICES).empty)

    def test_single_packet_has_no_missing_values(self):
        result = self.features((100, 60, CAM, GATEWAY, 6, 1, 2))
        self.assertFalse(result[preprocess.FEATURE_COLS].isna().any().any())

    def test_every_listed_device_has_a_category(self):
        names = preprocess.load_device_mapping(preprocess.DEVICE_LIST_FILE)
        names.pop(GATEWAY)
        self.assertEqual(set(names.values()) - set(DEVICE_CATEGORY_MAP), set())

    def test_splits_are_chronological_and_disjoint(self):
        days = preprocess.TRAIN_FILES + preprocess.VAL_FILES + preprocess.TEST_FILES
        self.assertEqual(days, sorted(set(days)))


class MetricTests(unittest.TestCase):
    def test_absent_classes_only_lower_the_fixed_score(self):
        y = np.array([0, 0, 1, 1])
        self.assertEqual(macro_f1_score_fixed_labels(y, y, range(4)), 0.5)
        self.assertEqual(macro_f1_score_present_labels(y, y), 1.0)

    def test_prediction_of_absent_class_still_hurts(self):
        self.assertLess(macro_f1_score_present_labels([0, 0, 1], [0, 2, 1]), 1.0)

    def test_invalid_labels_are_rejected(self):
        for labels in ([], [0, 0]):
            with self.assertRaises(ValueError):
                macro_f1_score_fixed_labels([0], [0], labels)


class RepeatAnalysisTests(unittest.TestCase):
    def test_only_full_feature_matches_count_as_seen(self):
        train = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
        test = pd.DataFrame({"a": [1.0, 1.0], "b": [3.0, 4.0]})
        self.assertEqual(seen_in_train(train, test).tolist(), [True, False])


class ForwardDaySplitTests(unittest.TestCase):
    def test_never_trains_on_later_days(self):
        groups = np.array(["d1", "d2", "d2", "d3"])
        splits = list(ForwardDaySplit(["d1", "d2", "d3"]).split(groups, groups=groups))
        self.assertEqual(len(splits), 2)
        for train, validation in splits:
            self.assertLess(max(groups[train]), min(groups[validation]))


if __name__ == "__main__":
    unittest.main()
