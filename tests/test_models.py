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


def test_highest_class_trains_and_round_trips():
    """Class K must be a valid target, and argmax+1 must recover trained labels."""
    import torch.nn as nn

    from marida.training import to_logit_target

    torch.manual_seed(0)
    k = 3
    model = models.UNet(in_channels=2, num_classes=k, base_channels=4)
    y = torch.zeros(1, 32, 32, dtype=torch.long)
    y[0, :, :10] = 1
    y[0, :, 10:20] = 2
    y[0, :, 20:30] = k  # highest class; last columns stay unlabelled (0)
    x = torch.zeros(1, 2, 32, 32)
    x[0, 0] = y[0].float()
    x[0, 1] = torch.linspace(0, 1, 32)
    criterion = nn.CrossEntropyLoss(ignore_index=-1)
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    for _ in range(150):
        opt.zero_grad()
        loss = criterion(model(x), to_logit_target(y))
        loss.backward()
        opt.step()
    pred = model.predict(x)
    labelled = y > 0
    assert (pred[labelled] == y[labelled]).float().mean() > 0.95
