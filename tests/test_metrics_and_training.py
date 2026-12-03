import numpy as np
import pytest
import torch
import torchvision.models as tv_models
from unittest.mock import patch, MagicMock

from src.models.multi_head_resnet import MultiHeadResNet, FEATURE_NAMES
from src.models.predictor import predict, predict_batch
from src.train import DelayedEarlyStopping
from src.utils.metrics import PerfectMatchAccuracy


def _make_model(**kwargs):
    _orig = tv_models.resnet18
    with patch.object(tv_models, "resnet18", side_effect=lambda **kw: _orig(weights=None)):
        return MultiHeadResNet(**kwargs)


class TestPerfectMatchAccuracy:
    def test_empty_compute_returns_zero_not_nan(self):
        pma = PerfectMatchAccuracy()
        val = pma.compute()
        assert not torch.isnan(val)
        assert val.item() == pytest.approx(0.0)

    def test_exact_match_and_partial_match(self):
        pma = PerfectMatchAccuracy()
        preds = {
            "color": torch.tensor([0, 1]),
            "shape": torch.tensor([1, 0]),
            "number": torch.tensor([2, 1]),
            "shading": torch.tensor([0, 2]),
        }
        # Deliberately pass target keys in a different dict insertion order
        target = {
            "shading": torch.tensor([0, 2]),
            "number": torch.tensor([2, 1]),
            "shape": torch.tensor([1, 1]),  # sample 1 mismatches
            "color": torch.tensor([0, 1]),
        }
        pma.update(preds, target)
        assert pma.compute().item() == pytest.approx(0.5)

    def test_mismatched_keys_raise(self):
        pma = PerfectMatchAccuracy()
        with pytest.raises(ValueError, match="Mismatched"):
            pma.update({"color": torch.tensor([0])}, {"shape": torch.tensor([0])})


class TestBatchNormFreezeAndDifferentialLR:
    def test_frozen_backbone_stays_in_eval_during_freeze_epochs(self):
        model = _make_model(freeze_epochs=3)
        model._trainer = MagicMock()
        # Simulate Lightning calling model.train() before each epoch
        model.train()
        assert model.backbone.training is True

        # Epoch 0 (< freeze_epochs): on_train_epoch_start must re-pin backbone to eval()
        with patch.object(type(model), "current_epoch", new_callable=lambda: property(lambda self: 0)):
            model.on_train_epoch_start()
        assert model.backbone.training is False
        assert model.heads.training is True

        # Epoch 3 (== freeze_epochs): backbone must unfreeze and enter train() mode
        with patch.object(type(model), "current_epoch", new_callable=lambda: property(lambda self: 3)):
            model.on_train_epoch_start()
        assert model.backbone.training is True
        assert all(p.requires_grad for p in model.backbone.parameters())

    def test_differential_learning_rates_and_regularization_hparams(self):
        model = _make_model(
            freeze_epochs=2, lr=5e-4, backbone_lr_factor=0.1, dropout=0.3, label_smoothing=0.05
        )
        fake_trainer = MagicMock()
        fake_trainer.estimated_stepping_batches = 100
        model.trainer = fake_trainer

        opt_cfg = model.configure_optimizers()
        opt = opt_cfg["optimizer"]
        assert len(opt.param_groups) == 2
        # Backbone LR should be 0.1x head LR (after LinearLR initial start_factor=0.1 applied to both)
        assert opt.param_groups[0]["initial_lr"] == pytest.approx(5e-5)
        assert opt.param_groups[1]["initial_lr"] == pytest.approx(5e-4)
        assert model.dropout.p == pytest.approx(0.3)
        assert model.hparams.label_smoothing == pytest.approx(0.05)


class TestDelayedEarlyStopping:
    def test_does_not_stop_before_min_epoch(self):
        cb = DelayedEarlyStopping(min_epoch=8, monitor="val_loss", patience=2, mode="min")
        trainer = MagicMock()
        trainer.should_stop = False
        trainer.callback_metrics = {"val_loss": torch.tensor(1.0)}
        pl_module = MagicMock()

        # Even if val_loss never improves during epochs 0..7, should_stop stays False
        for epoch in range(8):
            trainer.current_epoch = epoch
            cb.on_validation_end(trainer, pl_module)
        assert trainer.should_stop is False


class TestPredictorTTAAndChunking:
    def test_predict_with_tta(self):
        model = _make_model(freeze_epochs=0)
        model.eval()
        rng = np.random.default_rng(7)
        img = rng.integers(0, 256, (300, 200, 3), dtype=np.uint8)
        res = predict(model, img, tta=True)
        assert set(res.keys()) == set(FEATURE_NAMES)

    def test_predict_batch_chunked_with_tta(self):
        model = _make_model(freeze_epochs=0)
        model.eval()
        rng = np.random.default_rng(8)
        imgs = [rng.integers(0, 256, (300, 200, 3), dtype=np.uint8) for _ in range(5)]
        results = predict_batch(model, imgs, tta=True, batch_size=2)
        assert len(results) == 5
        for r in results:
            assert set(r.keys()) == set(FEATURE_NAMES)
