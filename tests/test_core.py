"""Unit & crisis-detection tests for Social Sentiment Pipeline."""

import numpy as np
from scripts.crisis_detection import CUSUMCrisisDetector
from scripts.influence_analysis import SocialInfluenceAnalyzer
from scripts.utils import load_config


def test_cusum_crisis_alarm_and_reset():
    cfg = load_config()
    det = CUSUMCrisisDetector(config=cfg)
    assert det.s_negative == 0.0

    # Sustained severe negative sentiment drop must eventually trip alarm
    alarm = False
    for _ in range(15):
        _, alarm = det.update_cusum(-0.8)
    assert alarm is True and det.s_negative > det.h

    det.reset_statistic()
    assert det.s_negative == 0.0


def test_influence_graph_analysis():
    analyzer = SocialInfluenceAnalyzer(config=load_config())
    edges, nodes = analyzer.generate_synthetic_graph(num_nodes=25, seed=42)
    assert len(nodes) == 25
    assert len(edges) > 0
