import torch
from polygen.models.transformer import PolymerLM
from polygen.data.dataset import collate
import numpy as np

def test_causal_attention_and_prefix():
    torch.manual_seed(42)
    model = PolymerLM(20, 24, 2, 4, 48, 0., 16, True).eval()
    a, b = torch.tensor([[1, 5, 6, 7]]), torch.tensor([[1, 5, 8, 9]])
    v, m = torch.ones(1, 5), torch.ones(1, 5)
    with torch.no_grad():
        x, y = model(a, v, m), model(b, v, m)
        assert torch.allclose(x[:, :2], y[:, :2], atol=1e-6)
        assert not torch.allclose(x, model(a, v*2, m))
        assert torch.allclose(model(a, v, m*0), model(a, v*9, m*0))

def test_dynamic_padding_labels():
    z = np.zeros(5, dtype=np.float32)
    x, y, v, m = collate([([1, 4, 2], z, z), ([1, 4, 5, 6, 2], z, z)])
    assert x.shape == (2, 4)
    assert y[0].tolist() == [4, 2, -100, -100]
    assert v.dtype == torch.float32
