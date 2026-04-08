import torch
from haplomodel.model import HaploBlockModel

def test_forward():
    model = HaploBlockModel(H=5, d=64)

    x = torch.randn(2, 5, 64)
    y = model(x)

    assert y.shape == (2,)
