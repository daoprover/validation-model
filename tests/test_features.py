import math
import unittest

from utils.features import (
    edge_feature_vector,
    graph_reference_time,
    model_edge_feature_vector,
    model_edge_feature_vectors,
    model_node_feature_vector,
    node_feature_vector,
    timestamp_bucket,
    edge_feature_dim,
    time_of_day_one_hot,
)


class FeatureExtractionTests(unittest.TestCase):
    def test_named_node_attributes_have_stable_order(self):
        attrs = {
            "avg_transaction_value": 5,
            "total_fees": 4,
            "num_transactions": 3,
            "total_received": 2,
            "total_sent": 1,
        }
        self.assertEqual(node_feature_vector(attrs), [1.0, 2.0, 3.0, 4.0, 5.0])

    def test_missing_features_are_zero_not_random(self):
        self.assertEqual(node_feature_vector({}), [0.0] * 5)
        self.assertEqual(edge_feature_vector({}), [0.0] * 4)

    def test_legacy_attvalues_remain_supported(self):
        attrs = {"attvalues": [{"value": "1"}, {"value": "2"}]}
        self.assertEqual(edge_feature_vector(attrs), [1.0, 2.0, 0.0, 0.0])

    def test_timestamp_uses_utc_six_hour_buckets(self):
        self.assertEqual(timestamp_bucket(7 * 3600), 0)
        self.assertEqual(timestamp_bucket(13 * 3600), 1)
        self.assertEqual(timestamp_bucket(19 * 3600), 2)
        self.assertEqual(timestamp_bucket(None), 3)

    def test_model_features_scale_large_values_deterministically(self):
        node = model_node_feature_vector({"total_sent": 1_000_000_000})
        edge = model_edge_feature_vector(
            {"amount": 99, "timestamp": 1_700_003_600}, reference_time=1_700_000_000
        )
        self.assertAlmostEqual(node[0], math.log1p(1_000_000_000))
        self.assertAlmostEqual(edge[0], math.log1p(99))
        self.assertAlmostEqual(edge[3], math.log1p(3600))

    def test_edge_time_is_relative_to_first_transaction_not_absolute(self):
        import networkx as nx

        def graph_starting_at(start):
            graph = nx.DiGraph()
            graph.add_edge("a", "tx-1", amount=10, timestamp=start)
            graph.add_edge("tx-1", "b", amount=9, timestamp=start)
            graph.add_edge("b", "tx-2", amount=9, timestamp=start + 4 * 3600)
            return graph

        # Same behavior in 2013 and 2017 must give identical features.
        features_2013 = model_edge_feature_vectors(graph_starting_at(1_357_000_000))
        features_2017 = model_edge_feature_vectors(graph_starting_at(1_500_000_000))
        self.assertEqual(features_2013, features_2017)
        self.assertEqual([edge[3] for edge in features_2013][:2], [0.0, 0.0])
        self.assertAlmostEqual(features_2013[2][3], math.log1p(4 * 3600))

    def test_missing_timestamps_do_not_shift_the_reference_time(self):
        edges = [{"timestamp": 0}, {"timestamp": 1_500_000_000}, {"timestamp": 1_500_000_060}]
        self.assertEqual(graph_reference_time(edges), 1_500_000_000)
        self.assertEqual(model_edge_feature_vector(edges[0], 1_500_000_000)[3], 0.0)
        self.assertEqual(graph_reference_time([{}]), 0.0)


    def test_time_of_day_one_hot_follows_the_paper_buckets(self):
        self.assertEqual(time_of_day_one_hot(7 * 3600), [1.0, 0.0, 0.0, 0.0])   # morning
        self.assertEqual(time_of_day_one_hot(13 * 3600), [0.0, 1.0, 0.0, 0.0])  # afternoon
        self.assertEqual(time_of_day_one_hot(19 * 3600), [0.0, 0.0, 1.0, 0.0])  # evening
        self.assertEqual(time_of_day_one_hot(86400 + 3 * 3600), [0.0, 0.0, 0.0, 1.0])  # night
        self.assertEqual(time_of_day_one_hot(None), [0.0] * 4)  # missing is not "night"
        self.assertEqual(time_of_day_one_hot(0), [0.0] * 4)

    def test_edge_time_feature_options(self):
        import networkx as nx

        graph = nx.DiGraph()
        graph.add_edge("a", "t", amount=99, fee=1, size=200, timestamp=1_700_000_000 + 0)
        graph.add_edge("t", "b", amount=98, fee=1, size=200, timestamp=1_700_003_600)
        hour = (1_700_003_600 % 86400) // 3600
        relative = model_edge_feature_vectors(graph, "relative")
        time_of_day = model_edge_feature_vectors(graph, "time_of_day")
        both = model_edge_feature_vectors(graph, "both")
        self.assertEqual(model_edge_feature_vectors(graph), relative)  # default unchanged for old callers
        for name, vectors in (("relative", relative), ("time_of_day", time_of_day), ("both", both)):
            self.assertTrue(all(len(v) == edge_feature_dim(name) for v in vectors))
        self.assertEqual(time_of_day[1][:3], relative[1][:3])
        self.assertEqual(time_of_day[1][3:], time_of_day_one_hot(1_700_003_600))
        self.assertEqual(sum(time_of_day[1][3:]), 1.0)
        self.assertEqual(both[1], relative[1] + time_of_day[1][3:])
        self.assertTrue(0 <= hour < 24)
        with self.assertRaises(ValueError):
            model_edge_feature_vectors(graph, "absolute")

if __name__ == "__main__":
    unittest.main()
