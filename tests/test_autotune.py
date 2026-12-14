from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

ROOT_PYTHON = Path(__file__).resolve().parents[1] / "python"
if str(ROOT_PYTHON) not in sys.path:
    if any((ROOT_PYTHON / "luminamoon" / "optimizer").glob("_luminamoon_optimizer_rs*")):
        sys.path.insert(0, str(ROOT_PYTHON))
    else:
        sys.path.append(str(ROOT_PYTHON))

import numpy as np
import pytest
import torch
import torch.nn as nn

from luminamoon import AutoTune, LuminaV
from luminamoon.nn import RaMoE
from luminamoon.optimizer.backends import reset_autotune_cache


class _TinyTransformer(nn.Module):
    def __init__(self, vocab: int = 64, dim: int = 128) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.ln1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads=4, batch_first=True)
        self.ff = nn.Linear(dim, dim)
        self.head = nn.Linear(dim, vocab)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(ids)
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        return self.head(self.ff(x + a))


class _TinyCNNWithBNAndDropout(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(16)
        self.drop = nn.Dropout(p=0.25)
        self.fc = nn.Linear(16, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.bn(self.conv(x)))
        h = self.drop(h).mean(dim=(2, 3))
        return self.fc(h)


class _TinyViT(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.patch = nn.Conv2d(3, 64, kernel_size=4, stride=4)
        self.ln = nn.LayerNorm(64)
        self.attn = nn.MultiheadAttention(64, num_heads=4, batch_first=True)
        self.head = nn.Linear(64, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = self.patch(x).flatten(2).transpose(1, 2)
        h = self.ln(t)
        a, _ = self.attn(h, h, h, need_weights=False)
        return self.head((t + a).mean(dim=1))


def test_autotune_architecture_precision_and_memory_priors() -> None:
    reset_autotune_cache()

    # 1. FP32 CNN
    cnn = _TinyCNNWithBNAndDropout()
    t_cnn = AutoTune(cnn, tune_hardware=False, verbose=False)
    assert t_cnn.profile.architecture == "cnn"
    assert t_cnn.profile.has_batchnorm is True
    assert t_cnn.config["stochastic_rounding"] is False
    assert t_cnn.config["master_weights"] == "none"
    assert t_cnn.sources["lr"] == "prior"
    assert t_cnn.config["lr"] > 3e-4

    # 2. BF16 Transformer -> CWD + SR enabled, master_weights='none'
    lm = _TinyTransformer().to(dtype=torch.bfloat16)
    t_lm = AutoTune(lm, tune_hardware=False, verbose=False)
    assert t_lm.profile.architecture == "transformer"
    assert t_lm.profile.has_bf16 is True
    assert t_lm.config["cautious_weight_decay"] is True
    assert t_lm.config["stochastic_rounding"] is True
    assert t_lm.config["master_weights"] == "none"
    assert t_lm.config["weight_decay"] == pytest.approx(0.1)

    # 3. FP16 ViT -> master_weights='semi', tighter bound_ratio=0.03
    vit = _TinyViT().to(dtype=torch.float16)
    t_vit = AutoTune(vit, tune_hardware=False, verbose=False)
    assert t_vit.profile.architecture == "vit"
    assert t_vit.profile.has_fp16 is True
    assert t_vit.config["master_weights"] == "semi"
    assert t_vit.config["bound_ratio"] == pytest.approx(0.03)

    # 4. MoE -> enables RTV on dual buffer and tighter bound_ratio
    moe = RaMoE(in_features=32, hidden_features=64, num_experts=4, top_k=2)
    t_moe = AutoTune(moe, tune_hardware=False, verbose=False)
    assert t_moe.profile.has_moe is True
    assert t_moe.config["variance_type"] == "rtv"
    assert t_moe.config["bound_ratio"] == pytest.approx(0.03)

    # 5. Low-memory priority selects single-buffer Triangle 't1'
    t_low = AutoTune(cnn, memory_priority="low_memory", tune_hardware=False, verbose=False)
    assert t_low.config["buffer"] == "t1"


def test_autotune_empirical_loss_probe_bit_exact_four_part_reset_and_verbose_output(
    capsys: pytest.CaptureFixture[str],
) -> None:
    reset_autotune_cache()
    torch.manual_seed(123)
    model = _TinyCNNWithBNAndDropout()
    x = torch.randn(8, 3, 8, 8)
    y = torch.randint(0, 4, (8,))
    criterion = nn.CrossEntropyLoss()

    # Seed pre-existing grads & specific training mode to confirm complete 4-part restoration
    for p in model.parameters():
        p.grad = torch.full_like(p, 0.125)
    model.train(True)

    orig_params = [p.detach().clone() for p in model.parameters()]
    orig_buffers = [b.detach().clone() for b in model.buffers()]
    orig_grads = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]
    orig_rng = torch.random.get_rng_state().clone()

    tune = AutoTune(
        model,
        loss_fn=lambda m: criterion(m(x), y),
        lr_steps=4,
        steps=5,
        measure_last=1,
        strategy="full",
        use_cache=False,
        verbose=True,
    )

    out = capsys.readouterr().out
    assert "LuminaV AutoTune Summary" in out
    assert "Active Setup (Parameter -> Value [Source]):" in out
    assert "[empirical]" in out
    assert "[fastest]" in out

    assert tune.lr_probe_results is not None
    assert tune.lr_probe_results["status"] == "ok"
    assert tune.sources["lr"] == "empirical"
    assert tune.sources["variance_type"] == "empirical"
    assert len(tune.lr_probe_results["trials"]) == 5

    # CRITICAL: Bit-exact restoration of parameters, BatchNorm buffers, pre-existing grads, training mode, and RNG!
    assert model.training is True
    for p, w0 in zip(model.parameters(), orig_params):
        assert torch.equal(p.detach(), w0), "Parameters mutated by empirical AutoTune!"
    for b, b0 in zip(model.buffers(), orig_buffers):
        assert torch.equal(b.detach(), b0), "BatchNorm buffers mutated by empirical AutoTune!"
    for p, g0 in zip(model.parameters(), orig_grads):
        assert p.grad is not None and torch.equal(p.grad.detach(), g0), "Original gradients not restored!"
    assert torch.equal(torch.random.get_rng_state(), orig_rng), "PyTorch RNG state not restored!"


def test_autotune_empirical_probe_detects_gradient_spikes_and_enables_rtv() -> None:
    torch.manual_seed(9)
    # 128-element linear layer where one coordinate has 50x scale -> triggers heavy-tailed gradient spike (>15x RMS)
    w = nn.Parameter(torch.randn(128))
    scale = torch.ones(128)
    scale[0] = 60.0

    # Zero-argument loss_fn lambda also supported
    tune = AutoTune(
        [w],
        loss_fn=lambda: ((w * scale) ** 2).sum(),
        lr_steps=3,
        buffer=2,
        tune_hardware=False,
        verbose=False,
    )
    assert tune.lr_probe_results is not None
    assert tune.lr_probe_results["spike_detected"] is True
    assert tune.config["variance_type"] == "rtv"
    assert tune.sources["variance_type"] == "empirical"


def test_autotune_luminav_overrides_state_dict_weights_only_and_selective_params(tmp_path: Path) -> None:
    reset_autotune_cache()
    torch.manual_seed(42)
    model = _TinyCNNWithBNAndDropout()
    x = torch.randn(4, 3, 8, 8)
    y = torch.randint(0, 4, (4,))
    criterion = nn.CrossEntropyLoss()

    tune = AutoTune(
        model,
        loss_fn=lambda m: criterion(m(x), y),
        lr_steps=3,
        steps=5,
        measure_last=1,
        use_cache=False,
        verbose=False,
    )

    # 1. Full plug-in overrides defaults while keeping execution='auto' portable
    opt = LuminaV(model.parameters(), tuning=tune)
    grp = opt.param_groups[0]
    assert grp["lr"] == pytest.approx(tune.config["lr"])
    assert grp["weight_decay"] == pytest.approx(tune.config["weight_decay"])
    assert grp["execution"] == "auto"
    assert opt.resolved_execution == tune.execution

    opt.zero_grad(set_to_none=True)
    criterion(model(x), y).backward()
    opt.step()
    assert opt.last_backend is not None

    # 2. Save state_dict -> verify weights_only=True safety, JSON serialization, and full provenance persistence
    sd = opt.state_dict()
    assert "luminav_tuning" in sd
    meta = sd["luminav_tuning"]
    json.dumps(meta)  # Strictly JSON-serializable primitives
    assert meta["tuning_applied"] is True
    assert meta["profile"]["architecture"] == "cnn"
    assert meta["effective_config"]["lr"] == pytest.approx(tune.config["lr"])
    assert meta["hyperparameter_sources"]["lr"] == "empirical"
    assert meta["resolved_execution"] == tune.execution
    assert meta["last_backend"] == opt.last_backend

    ckpt_path = tmp_path / "opt_tuned.pt"
    torch.save(sd, ckpt_path)
    loaded_sd = torch.load(ckpt_path, weights_only=True)

    opt_restored = LuminaV(model.parameters())
    opt_restored.load_state_dict(loaded_sd)
    assert opt_restored.param_groups[0]["lr"] == pytest.approx(tune.config["lr"])
    assert opt_restored.tuning_info is not None
    assert opt_restored.tuning_info["profile"]["architecture"] == "cnn"
    assert opt_restored.tuning_info["hyperparameter_sources"]["lr"] == "empirical"
    assert opt_restored._resolved_auto_exec == {}  # Reset for cross-machine portability

    # 3. Explicit user override (even when equal to DEFAULT_LR=3e-4 or DEFAULT_BUFFER=2!) is preserved truthfully
    opt_user = LuminaV(model.parameters(), lr=3.0e-4, buffer="t1", tuning=tune)
    assert opt_user.param_groups[0]["lr"] == pytest.approx(3.0e-4)
    assert opt_user.param_groups[0]["buffer"] == "t1"
    sd_user = opt_user.state_dict()
    assert sd_user["luminav_tuning"]["effective_config"]["lr"] == pytest.approx(3.0e-4)
    assert sd_user["luminav_tuning"]["hyperparameter_sources"]["lr"] == "user_override"
    assert sd_user["luminav_tuning"]["hyperparameter_sources"]["buffer"] == "user_override"

    # 3b. Invalid loss_fn contracts fail fast while restoring parameters bit-exactly
    w_before = [p.detach().clone() for p in model.parameters()]
    with pytest.raises(ValueError, match="scalar"):
        AutoTune(model, loss_fn=lambda m: m(x), lr_steps=2, tune_hardware=False, verbose=False)
    with pytest.raises(ValueError, match="requires_grad=False"):
        AutoTune(model, loss_fn=lambda m: torch.tensor(1.0), lr_steps=2, tune_hardware=False, verbose=False)
    for p, w0 in zip(model.parameters(), w_before):
        assert torch.equal(p.detach(), w0)

    # 4. Selective tune_params restricts which defaults AutoTune overrides
    tune_sel = AutoTune(model, tune_params=("lr",), tune_hardware=False, verbose=False)
    assert set(tune_sel.config.keys()) == {"lr"}
    opt_sel = LuminaV(model.parameters(), tuning=tune_sel)
    assert opt_sel.param_groups[0]["lr"] == pytest.approx(tune_sel.config["lr"])
    assert opt_sel.param_groups[0]["weight_decay"] == pytest.approx(8.0e-2)  # LuminaV default untouched

    # 5. Standalone NumPy state_dict also preserves luminav_tuning
    arr = np.ones(32, dtype=np.float32)
    t_np = AutoTune([arr], tune_hardware=False, verbose=False)
    opt_np = LuminaV([arr], tuning=t_np)
    opt_np.step(grads=[np.full_like(arr, 0.05)])
    sd_np = opt_np.state_dict()
    assert sd_np["luminav_tuning"]["tuning_applied"] is True
    opt_np2 = LuminaV([arr.copy()])
    opt_np2.load_state_dict(sd_np)
    assert opt_np2.tuning_info is not None and opt_np2.tuning_info["tuning_applied"] is True


def test_autotune_optimizer_agnostic_adamw_and_sgd() -> None:
    torch.manual_seed(77)
    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4))
    x = torch.randn(8, 16)
    y = torch.randn(8, 4)

    # 1. Direct AdamW target skips LuminaV hardware bench and runs empirical probe with AdamW
    tune_adam = AutoTune(
        model,
        loss_fn=lambda m: nn.functional.mse_loss(m(x), y),
        optimizer_cls=torch.optim.AdamW,
        lr_steps=3,
        verbose=False,
    )
    assert tune_adam.optimizer_name == "AdamW"
    assert tune_adam.results is None
    assert tune_adam.sources["lr"] == "empirical"
    assert "buffer" not in tune_adam.config
    assert "execution" not in tune_adam.config

    opt_adam = tune_adam.build(torch.optim.AdamW, model.parameters())
    assert isinstance(opt_adam, torch.optim.AdamW)
    opt_adam.zero_grad()
    nn.functional.mse_loss(model(x), y).backward()
    opt_adam.step()

    # 2. Direct SGD target maps momentum cleanly and builds a working SGD optimizer
    tune_sgd = AutoTune(model, optimizer_cls=torch.optim.SGD, verbose=False)
    sgd_kwargs = tune_sgd.for_optimizer(torch.optim.SGD)
    assert "lr" in sgd_kwargs and "momentum" in sgd_kwargs and "betas" not in sgd_kwargs
    opt_sgd = tune_sgd.build(torch.optim.SGD, model.parameters())
    assert isinstance(opt_sgd, torch.optim.SGD)

    # 3. Default LuminaV AutoTune can still export compatible kwargs for AdamW
    tune_default = AutoTune(model, tune_hardware=False, verbose=False)
    adam_from_lum = tune_default.for_optimizer(torch.optim.AdamW, eps=1e-6)
    assert set(adam_from_lum.keys()) <= {"lr", "betas", "weight_decay", "eps"}
    assert adam_from_lum["eps"] == pytest.approx(1e-6)
    opt_adam2 = torch.optim.AdamW(model.parameters(), **adam_from_lum)
    assert isinstance(opt_adam2, torch.optim.AdamW)


def test_execution_auto_benchmarks_without_autotune_and_saves_state_dict() -> None:
    reset_autotune_cache()
    p = nn.Parameter(torch.randn(64, 64))
    p.grad = torch.full_like(p, 0.05)
    opt = LuminaV([p], lr=1e-2)  # Default execution="auto", no AutoTune
    assert opt.param_groups[0]["execution"] == "auto"

    opt.step()
    assert opt.param_groups[0]["execution"] == "auto"
    assert opt.last_backend is not None
    sd = opt.state_dict()
    assert "luminav_tuning" in sd
    assert sd["luminav_tuning"]["last_backend"] == opt.last_backend
    assert sd["luminav_tuning"]["effective_config"]["execution"] == "auto"


def test_autotune_edge_cases_generators_neg_loss_var_kw_and_mismatched_preseed() -> None:
    reset_autotune_cache()
    torch.manual_seed(17)
    m = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 4))
    x = torch.randn(4, 16)
    y = torch.randn(4, 4)

    # 1. One-shot generators model.parameters() and param-group generators must not exhaust between stages
    t_gen = AutoTune(m.parameters(), steps=4, measure_last=1, use_cache=False, verbose=False)
    assert t_gen.execution is not None
    t_grp = AutoTune([{"params": m.parameters(), "lr": 1e-3}], steps=4, measure_last=1, use_cache=False, verbose=False)
    assert t_grp.execution is not None and t_grp.sampled_params == 4

    # 2. Negative strictly decreasing loss must not trigger false oscillation penalties
    w_neg = nn.Parameter(torch.zeros(16))
    t_neg = AutoTune(
        [w_neg],
        loss_fn=lambda: -100.0 + 0.5 * ((w_neg - 1.0) ** 2).sum(),
        lr_steps=4,
        tune_hardware=False,
        verbose=False,
    )
    assert t_neg.lr_probe_results is not None
    assert all(int(tr["oscillations"]) == 0 for tr in t_neg.lr_probe_results["trials"])

    # 3. External **kwargs-accepting optimizer works cleanly with loss_fn & summary()
    class _VarKwOpt(torch.optim.Optimizer):
        def __init__(self, params: Any, **kwargs: Any) -> None:
            super().__init__(params, {"lr": float(kwargs.get("lr", 1e-3))})

        @torch.no_grad()
        def step(self, closure: Any = None) -> Any:
            for grp in self.param_groups:
                for p in grp["params"]:
                    if p.grad is not None:
                        p.add_(p.grad, alpha=-grp["lr"])
            return None

    t_vkw = AutoTune(
        m, loss_fn=lambda net: nn.functional.mse_loss(net(x), y),
        optimizer_cls=_VarKwOpt, lr_steps=2, verbose=False,
    )
    assert "lr" in t_vkw.config and "Empirical Probe" in t_vkw.summary()

    # 4. Single-buffer spike probe must NOT claim variance_type='rtv' was enabled
    w_sp = nn.Parameter(torch.randn(128))
    sc = torch.ones(128)
    sc[0] = 60.0
    t_s1 = AutoTune([w_sp], loss_fn=lambda: ((w_sp * sc) ** 2).sum(), buffer="t1", lr_steps=3, tune_hardware=False, verbose=False)
    assert t_s1.config["variance_type"] == "standard"
    assert not any("enabled variance_type='rtv'" in n for n in t_s1.notes)

    # 5. Non-finite lr_multipliers & unknown LuminaV kwargs fail fast cleanly
    with pytest.raises(ValueError, match="lr_multipliers"):
        AutoTune([w_neg], loss_fn=lambda: (w_neg ** 2).sum(), lr_multipliers=(0.5, float("inf")), tune_hardware=False, verbose=False)
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        AutoTune([w_neg], tune_hardware=False, verbose=False, bogus_kwarg=123)

    # 6. Pre-seeded unavailable backend (e.g. cubecl/triton from another host) re-benchmarks instead of crashing execution='auto'
    hw = LuminaV.detect_hardware()
    if not hw.get("cubecl_available", False):
        t_gen.execution = "cubecl"
        opt_safe = LuminaV(m.parameters(), tuning=t_gen)
        # Empty-grad step must not trigger auto-benchmark
        opt_safe.step()
        assert opt_safe._resolved_auto_exec == {}
        for p in m.parameters():
            p.grad = torch.full_like(p, 0.05)
        opt_safe.step()
        assert opt_safe.last_backend is not None and opt_safe.resolved_execution != "cubecl"


def test_autotune_data_reset_dataloader_and_one_shot_generator() -> None:
    torch.manual_seed(31)
    model = _TinyCNNWithBNAndDropout()
    ds = torch.utils.data.TensorDataset(torch.randn(12, 3, 8, 8), torch.randint(0, 4, (12,)))
    loader = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=True)
    criterion = nn.CrossEntropyLoss()

    orig_params = [p.detach().clone() for p in model.parameters()]
    orig_buffers = [b.detach().clone() for b in model.buffers()]
    orig_rng = torch.random.get_rng_state().clone()

    # Track per-trial batch signatures for shuffled DataLoader across 3 trials
    seen_batches: list[list[float]] = []
    cur_trial_batches: list[float] = []

    def _on_reset() -> None:
        if cur_trial_batches:
            seen_batches.append(list(cur_trial_batches))
            cur_trial_batches.clear()

    def _loss_with_batch(m: nn.Module, batch: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        xb, yb = batch
        cur_trial_batches.append(float(xb[0, 0, 0, 0].item()))
        return criterion(m(xb), yb)

    tune_dl = AutoTune(
        model,
        loss_fn=_loss_with_batch,
        data=loader,
        reset_data_fn=_on_reset,
        lr_steps=4,
        lr_multipliers=(0.5, 1.0, 2.0),
        tune_hardware=False,
        verbose=False,
    )
    if cur_trial_batches:
        seen_batches.append(list(cur_trial_batches))
    assert tune_dl.lr_probe_results is not None
    assert tune_dl.lr_probe_results["has_data_reset"] is True
    assert "data_reset=on" in tune_dl.summary()
    # Every trial starts on identical shuffled batches (4 train steps + 1 post-update batch-0 eval -> same prefix)
    train_seqs = [seq[:4] for seq in seen_batches if len(seq) >= 4]
    assert len(train_seqs) >= 3
    for seq in train_seqs[1:]:
        assert seq == train_seqs[0]
    assert torch.equal(torch.random.get_rng_state(), orig_rng)

    # One-shot generator must never exhaust across trials and must wrap cleanly when shorter than lr_steps
    raw_batches = [(torch.randn(4, 3, 8, 8), torch.randint(0, 4, (4,))) for _ in range(2)]
    orig_rng_gen = torch.random.get_rng_state().clone()
    gen = (b for b in raw_batches)
    gen_seen: list[list[float]] = []
    cur_gen: list[float] = []

    def _gen_loss(m: nn.Module, batch: tuple[torch.Tensor, torch.Tensor], step: int) -> torch.Tensor:
        xb, yb = batch
        if step == 0 and cur_gen:
            gen_seen.append(list(cur_gen))
            cur_gen.clear()
        cur_gen.append(float(xb[0, 0, 0, 0].item()))
        return criterion(m(xb), yb)

    tune_gen = AutoTune(
        model,
        loss_fn=_gen_loss,
        data=gen,
        lr_steps=4,
        lr_multipliers=(0.5, 1.0, 2.0),
        tune_hardware=False,
        verbose=False,
    )
    if cur_gen:
        gen_seen.append(list(cur_gen))
    assert tune_gen.lr_probe_results is not None and tune_gen.lr_probe_results["status"] in ("ok", "conservative_fallback")
    gen_train_seqs = [seq[:4] for seq in gen_seen if len(seq) >= 4]
    assert len(gen_train_seqs) >= 3
    for seq in gen_train_seqs[1:]:
        assert seq == gen_train_seqs[0]

    for p, w0 in zip(model.parameters(), orig_params):
        assert torch.equal(p.detach(), w0)
    for b, b0 in zip(model.buffers(), orig_buffers):
        assert torch.equal(b.detach(), b0)
    assert torch.equal(torch.random.get_rng_state(), orig_rng_gen)


def test_autotune_long_horizon_warmup_schedules_and_pytorch_scheduler() -> None:
    from luminamoon.optimizer._probe_search import compute_probe_lr, resolve_warmup_steps, score_trial_trajectory

    # 1. Verify 10,000-step scale math directly: warmup + cosine decay + non-blocking displacement
    wu_10k = resolve_warmup_steps(0.1, 10_000)
    assert wu_10k == 1_000
    assert compute_probe_lr(0, 10_000, 1e-3, wu_10k, "cosine") == pytest.approx(1e-6)
    assert compute_probe_lr(999, 10_000, 1e-3, wu_10k, "cosine") == pytest.approx(1e-3)
    assert compute_probe_lr(9_999, 10_000, 1e-3, wu_10k, "cosine") == pytest.approx(5e-5)
    l0, lend, rdrop, osc, sc = score_trial_trajectory(
        [2.0 - 1.5 * (i / 100.0) for i in range(101)],
        "ok",
        rel_disp=1.8,  # > 0.75 must NOT be rejected on long-horizon (>20 steps) when max_rel_displacement=None
        lr_steps=10_000,
        max_rel_displacement=None,
    )
    assert sc > 0.0 and rdrop > 0.5 and osc == 0 and lend < l0

    # 2. Live long-horizon (>20 steps) AutoTune with fractional warmup + cosine schedule
    torch.manual_seed(55)
    w = nn.Parameter(torch.full((16,), 2.0))
    tune_cos = AutoTune(
        [w],
        loss_fn=lambda: ((w - 0.5) ** 2).mean(),
        lr_steps=30,
        lr_warmup_steps=0.1,
        lr_schedule="cosine",
        lr_multipliers=(0.5, 1.0, 2.0),
        tune_hardware=False,
        verbose=False,
    )
    pr = tune_cos.lr_probe_results
    assert pr is not None
    assert pr["status"] == "ok"
    assert pr["lr_steps"] == 30
    assert pr["lr_warmup_steps"] == 3
    assert pr["lr_schedule"] == "cosine"
    assert "warmup=3" in tune_cos.summary() and "sched=cosine" in tune_cos.summary()
    assert torch.equal(w.detach(), torch.full((16,), 2.0))

    # 3. Standard PyTorch LRScheduler + warmup + custom callable schedule
    seen_sched_steps: list[int] = []

    def _sched_factory(opt: torch.optim.Optimizer, decay_steps: int) -> torch.optim.lr_scheduler.LRScheduler:
        seen_sched_steps.append(decay_steps)
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=decay_steps, eta_min=1e-6)

    tune_pt = AutoTune(
        [w],
        loss_fn=lambda: ((w - 0.5) ** 2).mean(),
        optimizer_cls=torch.optim.AdamW,
        lr_steps=24,
        lr_warmup_steps=4,
        lr_scheduler_fn=_sched_factory,
        lr_multipliers=(0.5, 1.0),
        verbose=False,
    )
    assert tune_pt.lr_probe_results is not None
    assert tune_pt.lr_probe_results["has_lr_scheduler"] is True
    assert seen_sched_steps == [20, 20]
    assert "sched=custom_pt" in tune_pt.summary()

    # Custom callable lr_schedule
    tune_custom_sched = AutoTune(
        [w],
        loss_fn=lambda: ((w - 0.5) ** 2).mean(),
        lr_steps=6,
        lr_schedule=lambda step, total, peak: peak * (0.5 + 0.5 * (step + 1) / total),
        lr_multipliers=(0.5, 1.0),
        tune_hardware=False,
        verbose=False,
    )
    assert tune_custom_sched.lr_probe_results is not None
    assert tune_custom_sched.lr_probe_results["lr_schedule"] == "custom"


def test_autotune_search_strategies_halving_custom_optimizer_and_eval_fn() -> None:
    import functools

    torch.manual_seed(101)
    model = _TinyCNNWithBNAndDropout()
    x_tr = torch.randn(8, 3, 8, 8)
    y_tr = torch.randint(0, 4, (8,))
    x_val = torch.randn(8, 3, 8, 8)
    y_val = torch.randint(0, 4, (8,))
    criterion = nn.CrossEntropyLoss()

    # 1. Multi-parameter grid search + eval_fn + param_groups_fn on LuminaV
    orig_params = [p.detach().clone() for p in model.parameters()]
    orig_buffers = [b.detach().clone() for b in model.buffers()]
    model.train(True)

    def _split_groups(m: nn.Module) -> list[dict[str, Any]]:
        decay = [p for n, p in m.named_parameters() if p.ndim >= 2]
        no_decay = [p for n, p in m.named_parameters() if p.ndim < 2]
        return [{"params": decay}, {"params": no_decay, "weight_decay": 0.0}]

    tune_grid = AutoTune(
        model,
        loss_fn=lambda m: criterion(m(x_tr), y_tr),
        eval_fn=lambda m: criterion(m(x_val), y_val),
        search_space={"lr": [5e-4, 2e-3], "weight_decay": [0.0, 0.05]},
        search_strategy="grid",
        param_groups_fn=_split_groups,
        lr_steps=4,
        tune_hardware=False,
        verbose=False,
    )
    assert tune_grid.lr_probe_results is not None
    assert tune_grid.lr_probe_results["has_eval_fn"] is True
    assert len(tune_grid.lr_probe_results["trials"]) == 4
    assert tune_grid.sources["weight_decay"] == "empirical"
    assert model.training is True
    for p, w0 in zip(model.parameters(), orig_params):
        assert torch.equal(p.detach(), w0)
    for b, b0 in zip(model.buffers(), orig_buffers):
        assert torch.equal(b.detach(), b0)

    # 2. Random search (deterministic) + Coarse-to-Fine + Successive Halving
    w = nn.Parameter(torch.full((16,), 3.0))
    tune_rand = AutoTune(
        [w],
        loss_fn=lambda: ((w - 0.5) ** 2).mean(),
        search_space={"lr": [1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2], "weight_decay": [0.0, 0.01]},
        search_strategy="random",
        max_trials=4,
        search_seed=7,
        lr_steps=4,
        tune_hardware=False,
        verbose=False,
    )
    assert tune_rand.lr_probe_results is not None
    assert len(tune_rand.lr_probe_results["trials"]) == 4

    tune_c2f = AutoTune(
        [w],
        loss_fn=lambda: ((w - 0.5) ** 2).mean(),
        lr_multipliers=(0.25, 1.0, 4.0),
        search_strategy="coarse_to_fine",
        lr_steps=4,
        tune_hardware=False,
        verbose=False,
    )
    assert tune_c2f.lr_probe_results is not None
    stages = {tr["stage"] for tr in tune_c2f.lr_probe_results["trials"]}
    assert "coarse" in stages and "fine" in stages

    tune_halv = AutoTune(
        [w],
        loss_fn=lambda: ((w - 0.5) ** 2).mean(),
        search_space={"lr": [1e-5, 1e-4, 1e-3, 5e-3, 2e-2, 1e-1]},
        lr_steps=24,
        lr_warmup_steps=0.25,
        pruning="halving",
        tune_hardware=False,
        verbose=False,
    )
    pr_h = tune_halv.lr_probe_results
    assert pr_h is not None
    assert pr_h["pruning"] == "halving"
    assert pr_h["total_steps_executed"] < 6 * 24
    pruned_trials = [tr for tr in pr_h["trials"] if tr["pruned_at_step"] is not None]
    full_trials = [tr for tr in pr_h["trials"] if tr["steps_run"] == 24]
    assert len(pruned_trials) >= 2 and len(full_trials) >= 2
    # Warmup=6 -> rung 1 must be >= 6 + 2 = 8 (never prunes mid-warmup)
    assert all(int(tr["pruned_at_step"]) >= 8 for tr in pruned_trials)

    # 3. Custom PyTorch Optimizer with custom tunable hyperparameter + factory callable (functools.partial)
    class _CustomDampedOpt(torch.optim.Optimizer):
        def __init__(self, params: Any, lr: float = 1e-3, damping_scale: float = 1.0) -> None:
            super().__init__(params, {"lr": float(lr), "damping_scale": float(damping_scale)})

        @torch.no_grad()
        def step(self, closure: Any = None) -> Any:
            for grp in self.param_groups:
                eff = grp["lr"] * grp["damping_scale"]
                for p in grp["params"]:
                    if p.grad is not None:
                        p.add_(p.grad, alpha=-eff)
            return None

    tune_custom = AutoTune(
        [w],
        loss_fn=lambda: ((w - 0.5) ** 2).mean(),
        optimizer_cls=_CustomDampedOpt,
        search_space={"lr": [1e-2, 5e-2], "damping_scale": [0.5, 2.0]},
        lr_steps=4,
        verbose=False,
    )
    assert tune_custom.sources["damping_scale"] == "empirical"
    assert "damping_scale" in tune_custom.config
    built_custom = tune_custom.build(_CustomDampedOpt, [w])
    assert isinstance(built_custom, _CustomDampedOpt)
    assert built_custom.param_groups[0]["damping_scale"] == pytest.approx(tune_custom.config["damping_scale"])

    sgd_factory = functools.partial(torch.optim.SGD, nesterov=True)
    tune_factory = AutoTune(
        [w],
        loss_fn=lambda: ((w - 0.5) ** 2).mean(),
        optimizer_cls=sgd_factory,
        lr_steps=3,
        verbose=False,
    )
    assert tune_factory.optimizer_name == "SGD"
    built_sgd = tune_factory.build(sgd_factory, [w])
    assert isinstance(built_sgd, torch.optim.SGD) and built_sgd.param_groups[0]["nesterov"] is True

    # 4. Input validation checks
    with pytest.raises(ValueError, match="lr_steps"):
        AutoTune([w], loss_fn=lambda: (w ** 2).sum(), lr_steps=1, tune_hardware=False, verbose=False)
    with pytest.raises(ValueError, match="lr_warmup_steps"):
        AutoTune([w], loss_fn=lambda: (w ** 2).sum(), lr_steps=4, lr_warmup_steps=4, tune_hardware=False, verbose=False)
    with pytest.raises(ValueError, match="lr_schedule"):
        AutoTune([w], loss_fn=lambda: (w ** 2).sum(), lr_steps=4, lr_schedule="bad", tune_hardware=False, verbose=False)
    with pytest.raises(ValueError, match="search_strategy"):
        AutoTune([w], loss_fn=lambda: (w ** 2).sum(), lr_steps=4, search_strategy="bad", tune_hardware=False, verbose=False)
    with pytest.raises(ValueError, match="pruning"):
        AutoTune([w], loss_fn=lambda: (w ** 2).sum(), lr_steps=4, pruning="bad", tune_hardware=False, verbose=False)
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        AutoTune([w], loss_fn=lambda: (w ** 2).sum(), search_space={"not_a_param": [1, 2]}, tune_hardware=False, verbose=False)


def test_autotune_edge_case_regressions_partial_vkw_schedulers_generators_and_halving() -> None:
    import functools
    from luminamoon.optimizer._probe_search import build_search_candidates, compute_halving_rungs

    torch.manual_seed(202)
    w = nn.Parameter(torch.full((16,), 2.0))

    # 1. functools.partial pre-bound kwargs must be preserved (not clobbered by prior defaults)
    sgd_partial = functools.partial(torch.optim.SGD, momentum=0.95, nesterov=True)
    t_part = AutoTune([w], optimizer_cls=sgd_partial, verbose=False)
    opt_part = t_part.build(sgd_partial, [w])
    assert isinstance(opt_part, torch.optim.SGD)
    assert opt_part.param_groups[0]["momentum"] == pytest.approx(0.95)
    assert opt_part.param_groups[0]["nesterov"] is True

    # 2. **kwargs-accepting custom optimizer must receive user optimizer_kwargs during probing
    seen_alphas: list[Any] = []

    class _VarKwProbeOpt(torch.optim.Optimizer):
        def __init__(self, params: Any, **kwargs: Any) -> None:
            seen_alphas.append(kwargs.get("my_alpha"))
            super().__init__(params, {"lr": float(kwargs.get("lr", 1e-3)), "my_alpha": kwargs.get("my_alpha")})

        @torch.no_grad()
        def step(self, closure: Any = None) -> Any:
            for grp in self.param_groups:
                for p in grp["params"]:
                    if p.grad is not None:
                        p.add_(p.grad, alpha=-grp["lr"])
            return None

    t_vkw = AutoTune(
        [w], loss_fn=lambda: ((w - 0.5) ** 2).mean(), optimizer_cls=_VarKwProbeOpt,
        lr_steps=3, lr_multipliers=(0.5, 1.0), my_alpha=0.42, verbose=False,
    )
    assert seen_alphas and all(a == pytest.approx(0.42) for a in seen_alphas)
    assert t_vkw.config["my_alpha"] == pytest.approx(0.42)

    # 3. LinearLR + warmup must not corrupt/overshoot peak LR, and ReduceLROnPlateau must step cleanly
    observed_lrs: list[float] = []

    def _linear_sched(opt: torch.optim.Optimizer, decay_steps: int) -> torch.optim.lr_scheduler.LRScheduler:
        return torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.2, end_factor=1.0, total_iters=decay_steps)

    class _TrackOpt(torch.optim.SGD):
        def step(self, closure: Any = None) -> Any:
            observed_lrs.append(float(self.param_groups[0]["lr"]))
            return super().step(closure=closure)

    AutoTune(
        [w], loss_fn=lambda: ((w - 0.5) ** 2).mean(), optimizer_cls=_TrackOpt,
        search_space={"lr": [1e-2]}, lr_steps=8, lr_warmup_steps=2,
        lr_scheduler_fn=_linear_sched, verbose=False,
    )
    assert len(observed_lrs) == 8
    assert max(observed_lrs) <= 1e-2 + 1e-9

    t_plat = AutoTune(
        [w], loss_fn=lambda: ((w - 0.5) ** 2).mean(), optimizer_cls=torch.optim.AdamW,
        lr_steps=4, lr_multipliers=(0.5, 1.0),
        lr_scheduler_fn=lambda opt: torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=1),
        verbose=False,
    )
    assert t_plat.lr_probe_results is not None and t_plat.lr_probe_results["status"] == "ok"

    # 4. data=None with reset_data_fn and finite 4-batch iterator must not raise StopIteration on post-update eval
    batches_4 = [torch.full((16,), float(i) * 0.1) for i in range(4)]
    it_box: list[Any] = [iter(batches_4)]

    def _reset_box() -> None:
        it_box[0] = iter(batches_4)

    t_reset_only = AutoTune(
        [w], loss_fn=lambda: ((w - next(it_box[0])) ** 2).mean(),
        reset_data_fn=_reset_box, lr_steps=4, lr_multipliers=(0.5, 1.0),
        tune_hardware=False, verbose=False,
    )
    assert t_reset_only.lr_probe_results is not None
    assert all(tr["status"] == "ok" for tr in t_reset_only.lr_probe_results["trials"])

    # 5. DataLoader with explicit generator replays identical batches and restores generator state afterward
    dl_gen = torch.Generator().manual_seed(99)
    gen_state_before = dl_gen.get_state().clone()
    ds = torch.utils.data.TensorDataset(torch.arange(12, dtype=torch.float32).unsqueeze(1) * 0.05)
    dl = torch.utils.data.DataLoader(ds, batch_size=3, shuffle=True, generator=dl_gen)
    dl_seqs: list[list[float]] = []
    cur_seq: list[float] = []

    def _dl_loss(params: Any, batch: list[torch.Tensor], step: int) -> torch.Tensor:
        if step == 0 and cur_seq:
            dl_seqs.append(list(cur_seq))
            cur_seq.clear()
        cur_seq.append(float(batch[0][0, 0].item()))
        return ((w - batch[0].mean()) ** 2).mean()

    AutoTune([w], loss_fn=_dl_loss, data=dl, lr_steps=3, lr_multipliers=(0.5, 1.0, 2.0), tune_hardware=False, verbose=False)
    if cur_seq:
        dl_seqs.append(list(cur_seq))
    valid_seqs = [s[:3] for s in dl_seqs if len(s) >= 3]
    assert len(valid_seqs) >= 3 and all(s == valid_seqs[0] for s in valid_seqs[1:])
    assert torch.equal(dl_gen.get_state(), gen_state_before)

    # 6. coarse_to_fine without 'lr' in search_space must not mutate lr; with max_trials=5 reserves fine slots;
    #    random without search_space respects search_seed; halving never exceeds full-budget steps under long warmup
    t_no_lr = AutoTune(
        [w], loss_fn=lambda: ((w - 0.5) ** 2).mean(),
        search_space={"weight_decay": [0.0, 0.05]}, search_strategy="coarse_to_fine",
        lr=1e-2, lr_steps=4, tune_hardware=False, verbose=False,
    )
    assert t_no_lr.lr_probe_results is not None
    assert all(tr["stage"] == "coarse" for tr in t_no_lr.lr_probe_results["trials"])
    assert t_no_lr.config["lr"] == pytest.approx(1e-2)

    t_c2f_cap = AutoTune(
        [w], loss_fn=lambda: ((w - 0.5) ** 2).mean(),
        lr_multipliers=(0.25, 0.5, 1.0, 2.0, 4.0), search_strategy="coarse_to_fine",
        max_trials=5, lr_steps=4, tune_hardware=False, verbose=False,
    )
    assert t_c2f_cap.lr_probe_results is not None
    assert any(tr["stage"] == "fine" for tr in t_c2f_cap.lr_probe_results["trials"])

    c_r1 = [c["lr"] for c in build_search_candidates(1e-3, (0.25, 0.5, 1.0, 2.0, 4.0), None, "random", 3, 11)]
    c_r2 = [c["lr"] for c in build_search_candidates(1e-3, (0.25, 0.5, 1.0, 2.0, 4.0), None, "random", 3, 29)]
    assert c_r1 != c_r2
    assert compute_halving_rungs(24, "halving", warmup_steps=10, num_candidates=6) == [24]

    # 7. functools.partial with pre-bound lr must still apply empirically tuned lr in config and build()
    sgd_bound_lr = functools.partial(torch.optim.SGD, lr=0.05, momentum=0.9)
    t_bound_lr = AutoTune(
        [w], loss_fn=lambda: ((w - 0.5) ** 2).mean(), optimizer_cls=sgd_bound_lr,
        lr_steps=4, lr_multipliers=(0.5, 1.0, 2.0), verbose=False,
    )
    assert t_bound_lr.lr_probe_results is not None and t_bound_lr.lr_probe_results["status"] == "ok"
    assert "lr" in t_bound_lr.config
    built_bound_lr = t_bound_lr.build(sgd_bound_lr, [w])
    assert built_bound_lr.param_groups[0]["lr"] == pytest.approx(t_bound_lr.config["lr"])

    # 8. data=None + reset_data_fn with finite 25-batch iterator (>20 steps) must not fail with StopIteration
    batches_25 = [torch.full((16,), float(i) * 0.01) for i in range(25)]
    it25_box: list[Any] = [iter(batches_25)]

    def _reset_25() -> None:
        it25_box[0] = iter(batches_25)

    t_long_reset = AutoTune(
        [w], loss_fn=lambda: ((w - next(it25_box[0])) ** 2).mean(),
        reset_data_fn=_reset_25, lr_steps=25, lr_multipliers=(0.5, 1.0),
        tune_hardware=False, verbose=False,
    )
    assert t_long_reset.lr_probe_results is not None
    assert all(tr["status"] == "ok" for tr in t_long_reset.lr_probe_results["trials"])

    # 9. DataLoader with custom batch_sampler + RandomSampler(generator=g) replays identical batches & restores g
    bs_gen = torch.Generator().manual_seed(77)
    bs_state_before = bs_gen.get_state().clone()
    bs_ds = torch.utils.data.TensorDataset(torch.arange(12, dtype=torch.float32).unsqueeze(1) * 0.05)
    bs_sampler = torch.utils.data.BatchSampler(
        torch.utils.data.RandomSampler(bs_ds, generator=bs_gen), batch_size=3, drop_last=False
    )
    bs_dl = torch.utils.data.DataLoader(bs_ds, batch_sampler=bs_sampler)
    bs_seqs: list[list[float]] = []
    cur_bs: list[float] = []

    def _bs_loss(params: Any, batch: list[torch.Tensor], step: int) -> torch.Tensor:
        if step == 0 and cur_bs:
            bs_seqs.append(list(cur_bs))
            cur_bs.clear()
        cur_bs.append(float(batch[0][0, 0].item()))
        return ((w - batch[0].mean()) ** 2).mean()

    AutoTune([w], loss_fn=_bs_loss, data=bs_dl, lr_steps=3, lr_multipliers=(0.5, 1.0, 2.0), tune_hardware=False, verbose=False)
    if cur_bs:
        bs_seqs.append(list(cur_bs))
    valid_bs = [s[:3] for s in bs_seqs if len(s) >= 3]
    assert len(valid_bs) >= 3 and all(s == valid_bs[0] for s in valid_bs[1:])
    assert torch.equal(bs_gen.get_state(), bs_state_before)

    # 10. Non-lr search_space preserves sources["lr"] as prior/user and keeps exact explicit lr unrounded
    seen_exact_lrs: list[float] = []

    class _ExactLROpt(torch.optim.SGD):
        def __init__(self, params: Any, lr: float = 1e-3, weight_decay: float = 0.0) -> None:
            seen_exact_lrs.append(float(lr))
            super().__init__(params, lr=lr, weight_decay=weight_decay)

    t_non_lr_prior = AutoTune(
        [w], loss_fn=lambda: ((w - 0.5) ** 2).mean(),
        search_space={"weight_decay": [0.0, 0.05]}, lr_steps=3, tune_hardware=False, verbose=False,
    )
    assert t_non_lr_prior.sources["lr"] == "prior"
    assert t_non_lr_prior.sources["weight_decay"] == "empirical"

    AutoTune(
        [w], loss_fn=lambda: ((w - 0.5) ** 2).mean(), optimizer_cls=_ExactLROpt,
        search_space={"weight_decay": [0.0, 0.05]}, lr=0.00123456, lr_steps=3, verbose=False,
    )
    assert seen_exact_lrs and all(val == pytest.approx(0.00123456) for val in seen_exact_lrs)

    # 11. Custom optimizer without an `lr` parameter works cleanly with search_space
    class _StepSizeOpt(torch.optim.Optimizer):
        def __init__(self, params: Any, step_size: float = 1e-2) -> None:
            super().__init__(params, {"step_size": float(step_size)})

        @torch.no_grad()
        def step(self, closure: Any = None) -> Any:
            for grp in self.param_groups:
                for p in grp["params"]:
                    if p.grad is not None:
                        p.add_(p.grad, alpha=-grp["step_size"])
            return None

    t_no_lr_opt = AutoTune(
        [w], loss_fn=lambda: ((w - 0.5) ** 2).mean(), optimizer_cls=_StepSizeOpt,
        search_space={"step_size": [1e-2, 5e-2]}, lr_steps=4, verbose=False,
    )
    assert t_no_lr_opt.lr_probe_results is not None and t_no_lr_opt.lr_probe_results["status"] == "ok"
    assert t_no_lr_opt.sources["step_size"] == "empirical"
    built_step = t_no_lr_opt.build(_StepSizeOpt, [w])
    assert isinstance(built_step, _StepSizeOpt)

    # 12. Diverged trials in successive halving must leave pruned_at_step=None
    t_div_halv = AutoTune(
        [w], loss_fn=lambda: ((w - 0.5) ** 2).mean(),
        search_space={"lr": [1e-4, 1e-3, 1e-2, 1000.0]},
        lr_steps=16, pruning="halving", tune_hardware=False, verbose=False,
    )
    assert t_div_halv.lr_probe_results is not None
    div_trials = [tr for tr in t_div_halv.lr_probe_results["trials"] if tr["status"] != "ok"]
    assert div_trials and all(tr["pruned_at_step"] is None for tr in div_trials)

    # 13. Single-element 'lr' in search_space must stay in selected_params and config['lr']
    t_single_lr = AutoTune(
        [w], loss_fn=lambda: ((w - 0.5) ** 2).mean(),
        search_space={"lr": [1e-2], "weight_decay": [0.0, 0.05]},
        lr_steps=4, tune_hardware=False, verbose=False,
    )
    assert t_single_lr.lr_probe_results is not None
    assert t_single_lr.lr_probe_results["selected_params"]["lr"] == pytest.approx(1e-2)
    assert t_single_lr.config["lr"] == pytest.approx(1e-2)
    assert t_single_lr.sources["lr"] == "empirical"


def test_execution_auto_local_resolution_and_state_dict_to_cpu(tmp_path: Path) -> None:
    from unittest.mock import patch

    reset_autotune_cache()
    # 1. Both rank 0 and rank 1 resolve execution='auto' locally with zero global collectives
    for mock_rank in (0, 1):
        p = nn.Parameter(torch.randn(32, 32))
        p.grad = torch.full_like(p, 0.05)
        opt = LuminaV([p], lr=1e-2, execution="auto")
        with (
            patch("torch.distributed.is_available", return_value=True),
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.distributed.get_world_size", return_value=2),
            patch("torch.distributed.get_rank", return_value=mock_rank),
            patch("torch.distributed.broadcast_object_list", side_effect=AssertionError("unexpected collective")),
        ):
            opt.step()
        assert opt.last_backend is not None

    # 2. state_dict(to_cpu=True) exports detached CPU tensors and roundtrips with weights_only=True
    p_cpu = nn.Parameter(torch.randn(16, 16))
    p_cpu.grad = torch.full_like(p_cpu, 0.1)
    opt_sd = LuminaV([p_cpu], lr=1e-2, buffer=2, execution="eager")
    opt_sd.step()
    sd_cpu = opt_sd.state_dict(to_cpu=True)
    entry = sd_cpu["state"][0]
    assert entry["exp_avg"].device.type == "cpu"
    assert entry["exp_avg_sq"].device.type == "cpu"
    assert entry["scratch"].device.type == "cpu"
    # Mutating exported CPU copy must not mutate live optimizer buffers
    orig_m = opt_sd.state[p_cpu]["exp_avg"].detach().clone()
    entry["exp_avg"].zero_()
    assert torch.equal(opt_sd.state[p_cpu]["exp_avg"], orig_m)

    sd_clean = opt_sd.state_dict(to_cpu=True)
    ckpt_file = tmp_path / "opt_to_cpu.pt"
    torch.save(sd_clean, ckpt_file)
    loaded = torch.load(ckpt_file, weights_only=True)
    p_reloaded = nn.Parameter(p_cpu.detach().clone())
    opt_reloaded = LuminaV([p_reloaded], lr=1e-2, buffer=2, execution="eager")
    opt_reloaded.load_state_dict(loaded)
    assert torch.equal(opt_reloaded.state[p_reloaded]["exp_avg"], orig_m)

    # 3. Standalone NumPy mode also accepts state_dict(to_cpu=True)
    arr = np.ones(16, dtype=np.float32)
    opt_np = LuminaV([arr], lr=1e-2)
    opt_np.step(grads=[np.full_like(arr, 0.05)])
    sd_np = opt_np.state_dict(to_cpu=True)
    assert isinstance(sd_np["state"][0]["exp_avg"], np.ndarray)

    # 4. FP16 Bitwise-BF16 state + master_weights='semi' roundtrip with to_cpu=True
    p_fp16 = nn.Parameter(torch.randn(16, 16, dtype=torch.float16))
    p_fp16.grad = torch.full_like(p_fp16, 0.05)
    opt_fp16 = LuminaV([p_fp16], lr=1e-2, buffer=2, master_weights="semi", execution="eager")
    opt_fp16.step()
    sd_fp16 = opt_fp16.state_dict(to_cpu=True)
    assert sd_fp16["state"][0]["_fp16_state_format"] == "bf16_bits"
    assert sd_fp16["state"][0]["master_param"].dtype == torch.float32
    assert sd_fp16["state"][0]["exp_avg"].dtype == torch.float16
    fp16_ckpt = tmp_path / "opt_fp16_to_cpu.pt"
    torch.save(sd_fp16, fp16_ckpt)
    loaded_fp16 = torch.load(fp16_ckpt, weights_only=True)
    p_fp16_reload = nn.Parameter(p_fp16.detach().clone())
    opt_fp16_reload = LuminaV([p_fp16_reload], lr=1e-2, buffer=2, master_weights="semi", execution="eager")
    opt_fp16_reload.load_state_dict(loaded_fp16)
    assert torch.equal(opt_fp16_reload.state[p_fp16_reload]["exp_avg"].view(torch.int16), opt_fp16.state[p_fp16]["exp_avg"].view(torch.int16))
    assert torch.equal(opt_fp16_reload.state[p_fp16_reload]["master_param"], opt_fp16.state[p_fp16]["master_param"])

    # 5. fuse_tensors=True slice views stay detached on to_cpu=True
    p_f1, p_f2 = nn.Parameter(torch.randn(8, 8)), nn.Parameter(torch.randn(8, 8))
    p_f1.grad, p_f2.grad = torch.full_like(p_f1, 0.1), torch.full_like(p_f2, 0.1)
    opt_fused = LuminaV([p_f1, p_f2], lr=1e-2, buffer=2, fuse_tensors=True, execution="eager")
    opt_fused.step()
    sd_fused = opt_fused.state_dict(to_cpu=True)
    orig_f1_m = opt_fused.state[p_f1]["exp_avg"].detach().clone()
    sd_fused["state"][0]["exp_avg"].zero_()
    assert torch.equal(opt_fused.state[p_f1]["exp_avg"], orig_f1_m)

    # 6. Empty grads dict/list must not trigger resolve_auto_execution()
    p_idle = nn.Parameter(torch.randn(8, 8))
    opt_idle = LuminaV([p_idle], lr=1e-2, execution="auto")
    with patch("luminamoon.optimizer.luminav.resolve_auto_execution", side_effect=AssertionError("should not benchmark inactive group")):
        opt_idle.step(grads={})
        opt_idle.step(grads=[None])

    # 7. Mock DTensor roundtrip re-wraps plain CPU state and rejects mismatched shard shape
    class _FakeDTensor(torch.Tensor):
        device_mesh: Any = ("mesh", 2)
        placements: Any = ("Shard(0)",)

        @staticmethod
        def __new__(cls, local_t: torch.Tensor):
            return torch.Tensor._make_subclass(cls, local_t.detach(), require_grad=False)

        def to_local(self) -> torch.Tensor:
            return self.as_subclass(torch.Tensor)

        @classmethod
        def from_local(cls, local_t: torch.Tensor, device_mesh: Any, placements: Any, **kwargs: Any) -> "_FakeDTensor":
            out = cls(local_t)
            out.device_mesh = device_mesh
            out.placements = placements
            return out

    p_dt = nn.Parameter(_FakeDTensor(torch.randn(4, 8)))
    opt_dt = LuminaV([p_dt], lr=1e-2, buffer=2, execution="eager")
    opt_dt.state[p_dt] = {
        "step": 2,
        "buf_count": 2,
        "scratch": torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 0.0], dtype=torch.float32),
        "exp_avg": _FakeDTensor(torch.full((4, 8), 0.25)),
        "exp_avg_sq": _FakeDTensor(torch.full((4, 8), 0.5)),
    }
    sd_dt_cpu = opt_dt.state_dict(to_cpu=True)
    assert type(sd_dt_cpu["state"][0]["exp_avg"]) is torch.Tensor
    opt_dt_reload = LuminaV([p_dt], lr=1e-2, buffer=2, execution="eager")
    opt_dt_reload.load_state_dict(sd_dt_cpu)
    assert isinstance(opt_dt_reload.state[p_dt]["exp_avg"], _FakeDTensor)
    assert isinstance(opt_dt_reload.state[p_dt]["exp_avg_sq"], _FakeDTensor)
    assert torch.equal(opt_dt_reload.state[p_dt]["exp_avg"].to_local(), torch.full((4, 8), 0.25))

    bad_sd = opt_dt.state_dict(to_cpu=True)
    bad_sd["state"][0]["exp_avg"] = torch.zeros(2, 8)
    with pytest.raises(ValueError, match="local shard shape"):
        opt_dt_reload.load_state_dict(bad_sd)

    # 8. benchmark_backends propagates rank-0 errors to non-zero ranks instead of hanging
    def _fake_bcast_err(obj_list, src=0):
        obj_list[0] = {"__error__": "RuntimeError: rank0 failed"}

    with (
        patch("torch.distributed.is_available", return_value=True),
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.get_rank", return_value=1),
        patch("torch.distributed.broadcast_object_list", side_effect=_fake_bcast_err),
    ):
        with pytest.raises(RuntimeError, match="rank0 failed"):
            LuminaV.benchmark_backends([nn.Parameter(torch.randn(8, 8))], distributed_sync=True)

    # 9. benchmark_backends cache key distinguishes cautious=False vs cautious=True
    from luminamoon.optimizer.backends import autotune as _ab

    reset_autotune_cache()
    p_caut = [nn.Parameter(torch.randn(16, 16))]
    LuminaV.benchmark_backends(p_caut, steps=3, measure_last=1, use_cache=True, distributed_sync=False, cautious=False)
    LuminaV.benchmark_backends(p_caut, steps=3, measure_last=1, use_cache=True, distributed_sync=False, cautious=True)
    assert len(_ab._AUTOTUNE_CACHE) == 2


def test_autotune_new_modules_respect_line_budget() -> None:
    for rel, lim in (
        ("luminamoon/optimizer/_model_profile.py", 450),
        ("luminamoon/optimizer/_lr_probe.py", 450),
        ("luminamoon/optimizer/_probe_runtime.py", 450),
        ("luminamoon/optimizer/_probe_search.py", 450),
        ("luminamoon/optimizer/autotune.py", 450),
        ("luminamoon/optimizer/luminav.py", 450),
        ("luminamoon/optimizer/state.py", 450),
        ("luminamoon/optimizer/backends/autotune.py", 450),
        ("luminamoon/optimizer/backends/probe.py", 450),
        ("luminamoon/optimizer/backends/gpu.py", 450),
    ):
        n = len((ROOT_PYTHON / rel).read_text(encoding="utf-8").splitlines())
        assert n <= lim, f"{rel} has {n} lines (limit {lim})"
