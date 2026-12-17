import numpy as np

from pneumoniadx.evaluation.metrics import compute_metrics, youden_threshold


def test_metrics_known_values():
    y = [1, 1, 1, 0, 0, 0, 0, 0]
    p = [0.9, 0.8, 0.4, 0.6, 0.2, 0.1, 0.3, 0.05]
    m = compute_metrics(y, p, 0.5)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 1, 1, 4)
    assert np.isclose(m["sensitivity"], 2 / 3) and np.isclose(m["specificity"], 0.8)
    assert np.isclose(m["precision"], 2 / 3) and np.isclose(m["accuracy"], 6 / 8)
    assert 0.9 < m["auc_roc"] <= 1.0


def test_single_class_auc_is_nan():
    assert np.isnan(compute_metrics([0, 0, 0], [0.1, 0.2, 0.3])["auc_roc"])


def test_youden_threshold_separates():
    t = youden_threshold([0, 0, 0, 1, 1, 1], [0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    assert 0.3 < t <= 0.7


def test_overlay_and_region():
    from pneumoniadx.xai.overlay import describe_region, overlay_heatmap
    cam = np.zeros((224, 224), np.float32)
    cam[140:200, 20:80] = 1.0                      # image-left, bottom => patient's RIGHT lower zone
    assert describe_region(cam)["text"] == "right lower zone"
    cam2 = np.zeros((224, 224), np.float32); cam2[10:60, 150:210] = 1.0
    assert describe_region(cam2)["text"] == "left upper zone"
    ov = overlay_heatmap(np.full((224, 224), 100, np.uint8), cam)
    assert ov.shape == (224, 224, 3) and ov.dtype == np.uint8
