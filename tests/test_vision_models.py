"""DenseNet121 + Grad-CAM tests - skipped automatically when torch is not installed."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from pneumoniadx.models.densenet import (PneumoniaDenseNet, load_vision_checkpoint,  # noqa: E402
                                         save_vision_checkpoint)
from pneumoniadx.xai.gradcam import compute_gradcam  # noqa: E402


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return PneumoniaDenseNet(pretrained=False).eval()


def test_densenet_shapes(model):
    x = torch.randn(2, 3, 224, 224)
    assert model(x).shape == (2,)
    assert model.tokens(x).shape == (2, 49, 1024)


def test_gradcam_valid_and_fast(model):
    cam, prob, sec = compute_gradcam(model, torch.randn(1, 3, 224, 224))
    assert cam.shape == (224, 224) and 0.0 <= cam.min() and cam.max() <= 1.0
    assert 0 < prob < 1
    assert sec < 2.0          # proposal target (CPU, untrained net)


def test_checkpoint_roundtrip(model, tmp_path):
    p = tmp_path / "m.pt"
    save_vision_checkpoint(model, p, {"threshold": 0.37})
    m2, meta = load_vision_checkpoint(p)
    x = torch.randn(1, 3, 224, 224)
    assert meta["threshold"] == 0.37 and torch.allclose(model(x), m2(x), atol=1e-5)


def test_backbone_freeze(model):
    model.set_backbone_trainable(False)
    assert not any(p.requires_grad for p in model.features.parameters()) and model.fc.weight.requires_grad
    model.set_backbone_trainable(True)
