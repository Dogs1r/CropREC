from src.pipeline.geometry import iou, project, sanitize_crop_box
from src.vlm.qwen_vlm import audit


def test_projection_and_iou():
    assert project([0, 0, 1000, 1000], [10, 20, 110, 220]) == [10, 20, 110, 220]
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1


def test_sanitize_crop():
    box = sanitize_crop_box([0, 0, 20, 30], (100, 80), 1, 64)
    assert box == [0, 0, 64, 64]


def test_token_audit():
    import torch

    assert audit(torch.tensor([[1, 1, 8]]), 2, torch.tensor([[99, 7, 7]]), 7, [2]) == [
        2
    ]
