from __future__ import annotations

from collections.abc import Iterable
import inspect
import math
import random
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from ._model_profile import ModelProfile
from ._probe_search import call_probe_loss, inspect_callable_arity
from .validation import HAS_NUMPY, HAS_TORCH, _is_distributed_multi_rank, np, torch


def resolve_optimizer_name(optimizer_cls: Any) -> str:
    """Return a concise readable name for an optimizer class or factory callable."""
    name = getattr(optimizer_cls, "__name__", None)
    if name:
        return str(name)
    func = getattr(optimizer_cls, "func", None)
    if func is not None and getattr(func, "__name__", None):
        return str(func.__name__)
    return str(optimizer_cls)


def optimizer_accepts_kwarg(optimizer_cls: Any, kwarg_name: str) -> bool:
    """Return True if `optimizer_cls` accepts `kwarg_name` explicitly or via `**kwargs`."""
    sig_target = optimizer_cls.__init__ if isinstance(optimizer_cls, type) else optimizer_cls
    try:
        params = inspect.signature(sig_target).parameters
    except (TypeError, ValueError):
        return True
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return True
    p = params.get(kwarg_name)
    return p is not None and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)


def filter_kwargs_for_optimizer(
    optimizer_cls: Any,
    config: Dict[str, Any],
    *,
    overrides: Optional[Dict[str, Any]] = None,
    extra_allowed: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Filter a tuned config dict to keyword arguments accepted by `optimizer_cls`."""
    sig_target = optimizer_cls.__init__ if isinstance(optimizer_cls, type) else optimizer_cls
    try:
        sig = inspect.signature(sig_target)
        params = sig.parameters
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        params = {}
        accepts_var_kw = False

    bound_kw: Set[str] = set(getattr(optimizer_cls, "keywords", None) or ())
    var_kw_names = {n for n, p in params.items() if p.kind == inspect.Parameter.VAR_KEYWORD}
    extra_set: Set[str] = {str(k) for k in extra_allowed} if extra_allowed is not None else set()
    base_name = getattr(getattr(optimizer_cls, "func", optimizer_cls), "__name__", "")
    if accepts_var_kw and base_name == "LuminaV":
        accepted = set(params.keys()) - {"self", "params"} - var_kw_names
    elif accepts_var_kw:
        accepted = (set(params.keys()) - {"self", "params"} - var_kw_names) | {
            "lr", "betas", "weight_decay", "eps",
        } | extra_set
    else:
        accepted = {
            name for name, p in params.items()
            if name not in ("self", "params")
            and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        }

    # Preserve kwargs already bound on functools.partial unless explicitly targeted via extra_allowed/overrides.
    filtered: Dict[str, Any] = {
        k: v for k, v in config.items() if k in accepted and (k not in bound_kw or k in extra_set)
    }
    # Map beta1 -> momentum for SGD-family optimizers when betas is not accepted.
    if "momentum" in accepted and "momentum" not in filtered and "momentum" not in bound_kw and "betas" not in accepted and "betas" in config:
        betas_val = config["betas"]
        if isinstance(betas_val, (tuple, list)) and len(betas_val) >= 1:
            filtered["momentum"] = float(betas_val[0])
    if overrides:
        filtered.update(overrides)
    return filtered


class _LossContractError(ValueError):
    """Raised when user-supplied loss_fn or eval_fn violates the scalar tensor contract."""


def _validate_scalar_loss(loss: Any, *, require_grad: bool, label: str = "loss_fn") -> Any:
    if not (HAS_TORCH and torch is not None and isinstance(loss, torch.Tensor)):
        raise _LossContractError(f"AutoTune {label} must return a scalar torch.Tensor, got {type(loss).__name__}.")
    if loss.numel() != 1:
        raise _LossContractError(
            f"AutoTune {label} must return a scalar tensor (numel=1), got shape {tuple(loss.shape)}."
        )
    if require_grad and not loss.requires_grad:
        raise _LossContractError(
            f"AutoTune {label} returned a tensor with requires_grad=False; ensure {label} runs outside "
            "torch.no_grad() and depends on trainable model parameters."
        )
    return loss


def invoke_probe_loss(
    loss_fn: Callable[..., Any],
    model_or_params: Any,
    batch: Any,
    has_batch: bool,
    step_idx: Optional[int],
    arity: Tuple[int, bool],
    *,
    require_grad: bool = False,
) -> Any:
    loss = call_probe_loss(loss_fn, model_or_params, batch, has_batch, step_idx, arity)
    return _validate_scalar_loss(loss, require_grad=require_grad, label="loss_fn")


def invoke_eval_fn(
    eval_fn: Callable[..., Any],
    model_or_params: Any,
    eval_arity: Tuple[int, bool],
) -> float:
    """Evaluate optional validation metric under torch.no_grad() with temporary eval() mode for nn.Module."""
    assert torch is not None
    is_mod = isinstance(model_or_params, torch.nn.Module)
    saved_modes: List[Tuple[Any, bool]] = []
    if is_mod:
        saved_modes = [(m, bool(m.training)) for m in model_or_params.modules()]
        model_or_params.eval()
    try:
        pos_count, has_varargs = eval_arity
        with torch.no_grad():
            raw = eval_fn(model_or_params) if (has_varargs or pos_count >= 1) else eval_fn()
        if isinstance(raw, torch.Tensor):
            t = _validate_scalar_loss(raw, require_grad=False, label="eval_fn")
            return float(t.detach().item())
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            return float(raw)
        raise _LossContractError(
            f"AutoTune eval_fn must return a scalar torch.Tensor, int, or float, got {type(raw).__name__}."
        )
    finally:
        for mod, was_train in saved_modes:
            mod.training = was_train


def build_probe_optimizer(
    target_opt_cls: Any,
    model_or_params: Any,
    trainable: List[Any],
    param_groups_fn: Optional[Callable[..., Any]],
    trial_kwargs: Dict[str, Any],
) -> Any:
    """Instantiate trial optimizer using optional param_groups_fn or trainable parameter list."""
    opt_params = param_groups_fn(model_or_params) if param_groups_fn is not None else trainable
    return target_opt_cls(opt_params, **trial_kwargs)


def build_probe_scheduler(
    lr_scheduler_fn: Optional[Callable[..., Any]],
    optimizer: Any,
    total_steps: int,
) -> Any:
    if lr_scheduler_fn is None:
        return None
    pos_count, has_varargs = inspect_callable_arity(lr_scheduler_fn)
    if has_varargs or pos_count >= 2:
        return lr_scheduler_fn(optimizer, int(total_steps))
    return lr_scheduler_fn(optimizer)


def step_probe_scheduler(scheduler: Any, loss_val: float) -> None:
    if scheduler is None:
        return
    assert torch is not None
    plateau_cls = getattr(getattr(torch.optim, "lr_scheduler", None), "ReduceLROnPlateau", None)
    if plateau_cls is not None and isinstance(scheduler, plateau_cls):
        scheduler.step(loss_val)
    else:
        scheduler.step()


class _FullModelSnapshot:
    """CPU state snapshot covering parameters, module buffers, gradients, submodule training modes, and RNGs."""

    def __init__(self, model_or_params: Any, trainable_params: List[Any]) -> None:
        assert torch is not None
        self.is_module = isinstance(model_or_params, torch.nn.Module)
        self.model = model_or_params if self.is_module else None
        self.submodule_training: List[Tuple[Any, bool]] = (
            [(m, bool(m.training)) for m in model_or_params.modules()] if self.is_module else []
        )

        self.all_params: List[Any] = (
            list(model_or_params.parameters()) if self.is_module else list(trainable_params)
        )
        self.param_snaps = [p.detach().cpu().clone() for p in self.all_params]
        self.orig_grads = [
            (p.grad.detach().cpu().clone(), p.grad.device) if getattr(p, "grad", None) is not None else None
            for p in self.all_params
        ]
        self.buffers: List[Any] = list(model_or_params.buffers()) if self.is_module else []
        self.buf_snaps = [b.detach().cpu().clone() for b in self.buffers]

        self.py_rng = random.getstate()
        self.torch_rng = torch.random.get_rng_state()
        self.cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        self.np_rng = np.random.get_state() if (HAS_NUMPY and np is not None) else None

    def restore_rng(self) -> None:
        assert torch is not None
        random.setstate(self.py_rng)
        torch.random.set_rng_state(self.torch_rng)
        if self.cuda_rng is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(self.cuda_rng)
        if self.np_rng is not None and HAS_NUMPY and np is not None:
            np.random.set_state(self.np_rng)

    def restore(self, *, restore_grads: bool) -> None:
        assert torch is not None
        with torch.no_grad():
            for p, snap in zip(self.all_params, self.param_snaps):
                p.copy_(snap.to(device=p.device, dtype=p.dtype, copy=True))
            for b, bsnap in zip(self.buffers, self.buf_snaps):
                b.copy_(bsnap.to(device=b.device, dtype=b.dtype, copy=True))
            for p, gsnap in zip(self.all_params, self.orig_grads):
                if restore_grads:
                    p.grad = None if gsnap is None else gsnap[0].to(device=gsnap[1], dtype=gsnap[0].dtype, copy=True)
                else:
                    p.grad = None
        if self.is_module and self.model is not None:
            for mod, was_train in self.submodule_training:
                mod.training = was_train
        self.restore_rng()

    def weight_displacement_ratio(self, trainable_params: List[Any]) -> float:
        assert torch is not None
        snap_by_id = {id(p): snap for p, snap in zip(self.all_params, self.param_snaps)}
        diff_sq = 0.0
        base_sq = 0.0
        with torch.no_grad():
            for p in trainable_params:
                w0 = snap_by_id.get(id(p))
                if w0 is None:
                    continue
                wf = p.detach().float().cpu()
                w0f = w0.float()
                diff_sq += float((wf - w0f).pow(2).sum().item())
                base_sq += float(w0f.pow(2).sum().item())
        return math.sqrt(diff_sq) / max(math.sqrt(base_sq), 1.0)


def measure_grad_stats(trainable_params: List[Any]) -> Tuple[float, float]:
    assert torch is not None
    sq_sum = 0.0
    abs_sum = 0.0
    max_abs = 0.0
    nz_count = 0
    for p in trainable_params:
        g = getattr(p, "grad", None)
        if g is None or g.numel() == 0:
            continue
        gf = g.detach().to(torch.float64)
        g_abs = gf.abs()
        if not bool(torch.isfinite(g_abs).all().item()):
            return float("nan"), 0.0
        sq_sum += float(gf.pow(2).sum().item())
        abs_sum += float(g_abs.sum().item())
        g_max = float(g_abs.max().item())
        if g_max > max_abs:
            max_abs = g_max
        nz_count += int((g_abs > 0.0).sum().item())
    if not math.isfinite(sq_sum) or not math.isfinite(abs_sum):
        return float("nan"), 0.0
    if nz_count == 0:
        return 0.0, 0.0
    grad_norm = math.sqrt(sq_sum)
    # Use active non-zero mean(|g|) instead of RMS so single-coordinate spikes are not capped at sqrt(N).
    mean_abs_nz = abs_sum / float(nz_count)
    spike_ratio = max_abs / (mean_abs_nz + 1e-12) if mean_abs_nz > 0.0 else 0.0
    return grad_norm, spike_ratio


def has_vram_for_probe(profile: ModelProfile, buffer_mode: Any, master_weights: str) -> bool:
    if profile.device_type != "cuda" or profile.free_vram_bytes is None:
        return True
    state_mult = 2.0 if buffer_mode in (2, "t2", "T2") else 1.0
    if master_weights in ("semi", "full"):
        state_mult += 2.0
    # Account for optimizer states + temporary forward/backward activation headroom
    est_needed = int(profile.param_bytes * (state_mult + 1.5))
    return est_needed <= int(profile.free_vram_bytes * 0.65)


def any_rank_diverged(local_bad: bool, device: Any) -> bool:
    """Synchronize trial-abort decision across distributed ranks to prevent DDP/FSDP deadlocks."""
    if not _is_distributed_multi_rank():
        return local_bad
    assert torch is not None
    backend = str(torch.distributed.get_backend()).lower()
    flag_dev = device if (backend == "nccl" and getattr(device, "type", "cpu") == "cuda") else torch.device("cpu")
    flag = torch.tensor([1 if local_bad else 0], dtype=torch.int32, device=flag_dev)
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
    return bool(int(flag.item()) != 0)


def format_probe_exc(exc: Exception) -> str:
    msg = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
    return f"error: {msg}"


def sync_rank0_object(obj: Any) -> Any:
    """Broadcast a rank-0 object across distributed ranks so all ranks share the same probe decisions and result."""
    if not _is_distributed_multi_rank():
        return obj
    assert torch is not None
    box: List[Any] = [obj if torch.distributed.get_rank() == 0 else None]
    torch.distributed.broadcast_object_list(box, src=0)
    return box[0]


def is_loss_diverged(l_val: float, losses: List[float], *, loose: bool) -> bool:
    if not math.isfinite(l_val):
        return True
    if not losses:
        return False
    if loose:
        ref = max(losses[: min(len(losses), 5)])
        return l_val > ref + max(3.0 * abs(ref), 5.0)
    return l_val > losses[0] + max(1.5 * abs(losses[0]), 1.0)


def validate_probe_args(
    loss_fn: Any,
    lr_steps: Any,
    safety_factor: float,
    lr_scheduler_fn: Any,
    eval_fn: Any,
    reset_data_fn: Any,
    param_groups_fn: Any,
    max_rel_displacement: Any,
) -> None:
    if not callable(loss_fn):
        raise TypeError("loss_fn must be callable when provided to AutoTune.")
    if not (HAS_TORCH and torch is not None):
        raise RuntimeError("Empirical loss_fn probing requires PyTorch.")
    if not isinstance(lr_steps, int) or isinstance(lr_steps, bool) or lr_steps < 2:
        raise ValueError(f"lr_steps must be an int >= 2, got {lr_steps!r}.")
    if not (0.1 < float(safety_factor) <= 1.0):
        raise ValueError(f"safety_factor must be in (0.1, 1.0], got {safety_factor!r}.")
    for label, fn in (("lr_scheduler_fn", lr_scheduler_fn), ("eval_fn", eval_fn), ("reset_data_fn", reset_data_fn), ("param_groups_fn", param_groups_fn)):
        if fn is not None and not callable(fn):
            raise TypeError(f"{label} must be callable when provided to AutoTune.")
    if max_rel_displacement is not None:
        if isinstance(max_rel_displacement, bool) or not isinstance(max_rel_displacement, (int, float)):
            raise ValueError(f"max_rel_displacement must be a positive float or None, got {max_rel_displacement!r}.")
        if not math.isfinite(float(max_rel_displacement)) or float(max_rel_displacement) <= 0.0:
            raise ValueError(f"max_rel_displacement must be finite and > 0, got {max_rel_displacement!r}.")


def _non_lr_key(params: Dict[str, Any]) -> Tuple[Tuple[str, str], ...]:
    return tuple(sorted((k, repr(v)) for k, v in params.items() if k != "lr"))


def select_probe_winner(
    trials: List[Dict[str, Any]],
    *,
    lr_steps: int,
    base_lr: float,
    safety_factor: float,
    lr_tuned: bool,
    include_lr: Optional[bool] = None,
) -> Tuple[str, float, float, Dict[str, Any]]:
    """Select winning trial with cliff-edge safety margin, returning (status, chosen_lr, spike_cap, params)."""
    from ._model_profile import round_sig

    keep_lr = lr_tuned if include_lr is None else bool(include_lr)
    full_valid = [
        t for t in trials if t["status"] == "ok" and int(t["steps_run"]) == lr_steps and (t["score"] or -1.0) > 0.0
    ]
    valid = full_valid or [t for t in trials if t["status"] == "ok" and (t["score"] or -1.0) > 0.0]
    if valid:
        best_trial = max(valid, key=lambda t: float(t["score"]))
        best_lr = float(best_trial["lr"])
        best_params = dict(best_trial.get("params", {"lr": best_lr}))
        best_other = _non_lr_key(best_params)
        same_higher = [
            t for t in trials if float(t["lr"]) > best_lr and _non_lr_key(dict(t.get("params", {}))) == best_other
        ]
        higher = sorted(same_higher or [t for t in trials if float(t["lr"]) > best_lr], key=lambda t: float(t["lr"]))
        near_cliff = (not higher) or any(t["status"] != "ok" or int(t["oscillations"]) > 0 for t in higher[:1])
        chosen_lr = (
            (round_sig(best_lr * safety_factor, sig=2) if near_cliff else round_sig(best_lr, sig=2))
            if lr_tuned else best_lr
        )
        selected = dict(best_params)
        if keep_lr:
            selected["lr"] = float(chosen_lr)
        else:
            selected.pop("lr", None)
        return "ok", float(chosen_lr), best_lr, selected

    finite = [t for t in trials if t["status"] == "ok"]
    if finite:
        best_fin = min(finite, key=lambda t: float(t["lr"]))
        spike_cap = float(best_fin["lr"])
        chosen_lr = round_sig(spike_cap * 0.5, sig=2) if lr_tuned else spike_cap
        selected = dict(best_fin.get("params", {}))
        if keep_lr:
            selected["lr"] = float(chosen_lr)
        else:
            selected.pop("lr", None)
        return "conservative_fallback", float(chosen_lr), spike_cap, selected
    return "fallback_prior", base_lr, base_lr, ({"lr": base_lr} if keep_lr else {})


def format_probe_summary_line(pr: Dict[str, Any], cfg: Dict[str, Any], full_cfg: Dict[str, Any]) -> str:
    """Format the concise Empirical Probe line for `AutoTune.summary()`."""
    st = pr.get("status", "unknown")
    n_trials = len(pr.get("trials", []))
    lr_val = cfg.get("lr", full_cfg.get("lr", pr.get("selected_lr")))
    lr_disp = f"{lr_val:.3g}" if isinstance(lr_val, (int, float)) else repr(lr_val)
    extras: List[str] = []
    if pr.get("lr_warmup_steps", 0):
        extras.append(f"warmup={pr['lr_warmup_steps']}")
    if pr.get("has_lr_scheduler"):
        extras.append("sched=custom_pt")
    elif pr.get("lr_schedule", "constant") != "constant":
        extras.append(f"sched={pr['lr_schedule']}")
    if pr.get("search_strategy", "grid") != "grid":
        extras.append(f"search={pr['search_strategy']}")
    if pr.get("pruning", "none") != "none":
        extras.append(f"pruning={pr['pruning']}")
    if pr.get("has_data_reset"):
        extras.append("data_reset=on")
    extra_str = f", {', '.join(extras)}" if extras else ""
    return f"  Empirical Probe : status={st} ({pr.get('lr_steps', 0)} steps x {n_trials} candidates{extra_str} -> lr={lr_disp})"


__all__ = [
    "_FullModelSnapshot", "_LossContractError", "any_rank_diverged", "build_probe_optimizer",
    "build_probe_scheduler", "filter_kwargs_for_optimizer", "format_probe_exc", "format_probe_summary_line",
    "has_vram_for_probe", "invoke_eval_fn", "invoke_probe_loss", "is_loss_diverged", "measure_grad_stats",
    "optimizer_accepts_kwarg", "resolve_optimizer_name", "select_probe_winner", "step_probe_scheduler",
    "sync_rank0_object", "validate_probe_args",
]
