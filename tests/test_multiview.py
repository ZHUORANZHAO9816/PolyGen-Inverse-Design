import torch
from polygen.models.multiview import GraphEncoder, graph_batch, contrastive_loss

def test_graph_padding_invariance_and_contrastive_backward():
    torch.manual_seed(42)
    model = GraphEncoder().eval()
    a = model(*graph_batch(["*CC*"]))
    b = model(*graph_batch(["*CC*", "*CCCCCOCC*"]))
    assert torch.allclose(a[0], b[0], atol=1e-6)
    loss = contrastive_loss(b, b+torch.randn_like(b)*.01)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.project.weight.grad is not None
