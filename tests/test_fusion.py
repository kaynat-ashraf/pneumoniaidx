"""Cross-attention fusion tests - skipped automatically when torch is not installed."""
import pytest

torch = pytest.importorskip("torch")

from pneumoniadx.models.fusion import MODES, CrossAttentionFusion  # noqa: E402


@pytest.mark.parametrize("mode", MODES)
def test_fusion_modes_forward_backward(mode):
    f = CrossAttentionFusion(mode, txt_dim=64, d_model=32, n_heads=4)
    img = torch.randn(3, 49, 1024)
    txt = torch.randn(3, 7, 64)
    mask = torch.tensor([[1] * 7, [1] * 3 + [0] * 4, [1] + [0] * 6])
    out = f(img, txt, mask)
    assert out.shape == (3,)
    out.sum().backward()
    assert all(p.grad is not None for p in f.parameters() if p.requires_grad)


def test_fusion_ignores_padding():
    f = CrossAttentionFusion("cross_attention", txt_dim=16, d_model=32, n_heads=4).eval()
    img = torch.randn(1, 49, 1024)
    t = torch.randn(1, 4, 16)
    mask = torch.tensor([[1, 1, 0, 0]])
    a = f(img, t, mask)
    t2 = t.clone(); t2[0, 2:] = torch.randn(2, 16) * 50    # garbage in padded positions
    b = f(img, t2, mask)
    assert torch.allclose(a, b, atol=1e-5)


def test_text_changes_prediction():
    torch.manual_seed(0)
    f = CrossAttentionFusion("cross_attention", txt_dim=16, d_model=32, n_heads=4).eval()
    img = torch.randn(1, 49, 1024); mask = torch.ones(1, 5, dtype=torch.long)
    assert not torch.allclose(f(img, torch.randn(1, 5, 16), mask), f(img, torch.randn(1, 5, 16), mask))
