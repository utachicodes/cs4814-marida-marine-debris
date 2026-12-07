import numpy as np

from marida import metrics


def test_confusion_matrix_ignores_unlabelled():
    truth = np.array([[0, 1, 2], [1, 2, 0]])
    pred = np.array([[1, 1, 2], [1, 1, 1]])
    cm = metrics.confusion_matrix(truth, pred, num_classes=2)
    assert cm.shape == (2, 2)
    assert cm.sum() == 4  # two unlabelled pixels excluded
    assert cm[0, 0] == 2
    assert cm[1, 1] == 1
    assert cm[1, 0] == 1


def test_per_class_scores():
    cm = np.array([[8, 2], [1, 9]])  # rows = truth, columns = prediction
    scores = metrics.per_class_scores(cm)
    np.testing.assert_allclose(scores["precision"], [8 / 9, 9 / 11])
    np.testing.assert_allclose(scores["recall"], [8 / 10, 9 / 10])
    expected_f1 = [2 * (8 / 9) * 0.8 / (8 / 9 + 0.8),
                   2 * (9 / 11) * 0.9 / (9 / 11 + 0.9)]
    np.testing.assert_allclose(scores["f1"], expected_f1)
    np.testing.assert_allclose(scores["iou"], [8 / 11, 9 / 12])
    labels = ["Debris", "Water"]
    summary = metrics.summarise(cm, labels)
    assert np.isclose(summary["f1/Debris"], expected_f1[0])
    assert 0 < summary["mean_iou_present"] <= 1
    assert "Debris" in metrics.format_table(cm, labels)


def test_binary_debris_scores():
    truth = np.array([1, 1, 0, 7, 7])
    pred = np.array([1, 7, 1, 1, 7])
    out = metrics.binary_debris_scores(truth, pred)
    assert out["tp"] == 1 and out["fp"] == 1 and out["fn"] == 1
    assert np.isclose(out["precision"], 0.5)
    assert np.isclose(out["recall"], 0.5)
