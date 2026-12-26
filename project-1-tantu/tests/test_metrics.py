import numpy as np

from tantu.evaluation import aggregate, paired_bootstrap, ranking_metrics


def test_ranking_metrics_perfect_order():
    relevant = {1, 2, 4}
    metrics = ranking_metrics([1, 2, 3, 4, 5], relevant, k=5)
    assert metrics["precision_at_5"] == 3 / 5
    assert metrics["recall_at_5"] == 3 / 3
    assert metrics["hits_at_5"] == 3
    assert metrics["hit_rate_at_5"] == 1.0
    # AP = (1/1 + 2/2 + 3/4) / 3
    assert np.isclose(metrics["map_at_5"], (1 + 1 + 0.75) / 3)


def test_ranking_metrics_handles_more_than_five_relevant():
    relevant = set(range(20))
    metrics = ranking_metrics([0, 1, 2, 3, 4], relevant, k=5)
    assert metrics["precision_at_5"] == 1.0
    assert metrics["recall_at_5"] == 5 / 20
    assert metrics["map_at_5"] == 1.0


def test_ranking_metrics_no_hits():
    metrics = ranking_metrics([10, 11, 12, 13, 14], {1, 2, 3}, k=5)
    assert metrics["precision_at_5"] == 0.0
    assert metrics["recall_at_5"] == 0.0
    assert metrics["map_at_5"] == 0.0
    assert metrics["hit_rate_at_5"] == 0.0


def test_aggregate_and_bootstrap_are_deterministic():
    per_query = [
        {"precision_at_5": 0.2, "recall_at_5": 0.5, "map_at_5": 0.2, "hit_rate_at_5": 1.0, "hits_at_5": 1},
        {"precision_at_5": 0.6, "recall_at_5": 1.0, "map_at_5": 0.5, "hit_rate_at_5": 1.0, "hits_at_5": 3},
    ]
    agg = aggregate(per_query)
    assert agg["precision_at_5"] == 0.4
    assert agg["hits_at_5"] == 2.0

    baseline = [0.2, 0.4, 0.6, 0.8, 0.2, 0.4]
    improved = [0.4, 0.6, 0.8, 1.0, 0.4, 0.6]
    first = paired_bootstrap(baseline, improved, n_resamples=500, seed=123)
    second = paired_bootstrap(baseline, improved, n_resamples=500, seed=123)
    assert first == second
    assert np.isclose(first["delta"], 0.2)
    assert first["ci_low"] <= first["delta"] <= first["ci_high"]
