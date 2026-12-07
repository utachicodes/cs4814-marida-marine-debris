import torch

from marida import models


def test_unet_forward_shape_and_predict_range():
    model = models.UNet(in_channels=19, num_classes=11, base_channels=8)
    x = torch.randn(2, 19, 128, 128)
    out = model(x)
    assert out.shape == (2, 11, 128, 128)
    pred = model.predict(x)
    assert pred.shape == (2, 128, 128)
    assert 1 <= int(pred.min()) <= int(pred.max()) <= 11
    assert models.count_parameters(model) > 0
