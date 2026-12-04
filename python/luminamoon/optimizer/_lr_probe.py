from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import functools
import math
import statistics
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

from ._model_profile import ModelProfile
from ._probe_runtime import (
    _FullModelSnapshot,
    _LossContractError,
    any_rank_diverged as _any_rank_diverged,
    build_probe_optimizer,
    build_probe_scheduler,
    filter_kwargs_for_optimizer,
    format_probe_exc,
    has_vram_for_probe,
    invoke_eval_fn,
    invoke_probe_loss,
    is_loss_diverged,
    measure_grad_stats,
    optimizer_accepts_kwarg,
    select_probe_winner,
    step_probe_scheduler,
    sync_rank0_object,
    validate_probe_args,
)
from ._probe_search import (
    _DataContractError,
    PruningMode,
    ScheduleSpec,
    SearchStrategy,
    TrialDataCursor,
    build_refinement_candidates,
    build_search_candidates,
    compute_halving_rungs,
    compute_probe_lr,
    inspect_callable_arity,
    resolve_warmup_steps,
    scale_optimizer_lr,
    score_trial_trajectory,
    validate_schedule_spec,
)
from .backends._sampling import empty_device_cache, extract_params, sync_device
from .validation import torch

_DEFAULT_LR_MULTIPLIERS: Tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0)


def _cand_public_params(cand: Mapping[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in cand.items() if not str(k).startswith("_")}


def _sync_trial_abort(local_bad: bool, local_err: Optional[Exception], device: Any) -> Optional[str]:
    if not _any_rank_diverged(local_bad, device):
        return None
    return format_probe_exc(local_err) if local_err is not None else "diverged"


def _run_probe_trial(
    *,
    cand: Dict[str, Any],
    base_lr: float,
    rung_steps: int,
    total_steps: int,
    warmup_steps: int,
    lr_schedule: ScheduleSpec,
    lr_scheduler_fn: Optional[Callable[..., Any]],
    model_or_params: Any,
    trainable: List[Any],
    device: Any,
    target_opt_cls: Any,
    trial_base: Dict[str, Any],
    param_groups_fn: Optional[Callable[..., Any]],
    loss_fn: Callable[..., Any],
    loss_arity: Tuple[int, bool],
    cursor: TrialDataCursor,
    eval_fn: Optional[Callable[..., Any]],
    eval_arity: Optional[Tuple[int, bool]],
    eval_start: Optional[float],
    snapshot: _FullModelSnapshot,
    max_rel_displacement: Optional[float],
    rung_idx: int,
) -> Tuple[Dict[str, Any], int]:
    """Execute one isolated trial for `rung_steps` steps and return `(trial_record, steps_run)`."""
    assert torch is not None
    cand_params = _cand_public_params(cand)
    cand_lr = float(cand_params.get("lr", base_lr))
    trial_kwargs = dict(trial_base)
    trial_kwargs.update(cand_params)

    # Restore snapshot BEFORE resetting data so DataLoader shuffle RNG matches across every trial.
    snapshot.restore(restore_grads=False)
    cursor.reset_trial()

    losses: List[float] = []
    trial_spikes: List[float] = []
    trial_gnorms: List[float] = []
    status = "ok"
    steps_run = 0
    eval_end: Optional[float] = None
    tmp_opt: Any = None
    scheduler: Any = None

    try:
        group_base_lrs: List[float] = []
        use_builtin_sched = lr_scheduler_fn is None and (warmup_steps > 0 or lr_schedule != "constant")
        use_loose_div = cursor.has_reset or total_steps > 20

        for step_idx in range(rung_steps):
            loss, err, bad, l_val = None, None, False, float("nan")
            try:
                if tmp_opt is None:
                    tmp_opt = build_probe_optimizer(
                        target_opt_cls, model_or_params, trainable, param_groups_fn, trial_kwargs
                    )
                    group_base_lrs = [float(g.get("lr", cand_lr)) for g in getattr(tmp_opt, "param_groups", ())]
                    if lr_scheduler_fn is not None and warmup_steps == 0:
                        scheduler = build_probe_scheduler(lr_scheduler_fn, tmp_opt, total_steps)
                if lr_scheduler_fn is not None:
                    if warmup_steps > 0 and step_idx < warmup_steps:
                        scale_optimizer_lr(tmp_opt, group_base_lrs, float(step_idx + 1) / float(warmup_steps))
                    elif warmup_steps > 0 and step_idx == warmup_steps and scheduler is None:
                        scale_optimizer_lr(tmp_opt, group_base_lrs, 1.0)
                        scheduler = build_probe_scheduler(lr_scheduler_fn, tmp_opt, max(1, total_steps - warmup_steps))
                elif use_builtin_sched:
                    step_lr = compute_probe_lr(step_idx, total_steps, cand_lr, warmup_steps, lr_schedule)
                    scale_optimizer_lr(tmp_opt, group_base_lrs, step_lr / max(cand_lr, 1e-30))

                batch = cursor.next_batch() if cursor.has_data else None
                tmp_opt.zero_grad(set_to_none=True)
                loss = invoke_probe_loss(
                    loss_fn, model_or_params, batch, cursor.has_data, step_idx, loss_arity, require_grad=True
                )
                l_val = float(loss.detach().item())
                bad = is_loss_diverged(l_val, losses, loose=use_loose_div) if step_idx > 0 else not math.isfinite(l_val)
                losses.append(l_val)
            except (_LossContractError, _DataContractError):
                raise
            except Exception as exc:
                err, bad = exc, True
            # Every rank enters each collective even on local setup/forward exceptions so peers do not deadlock.
            if (abort := _sync_trial_abort(bad, err, device)) is not None:
                status = abort
                break

            err, gn, spk, bad = None, 0.0, 0.0, False
            try:
                assert loss is not None
                loss.backward()
                gn, spk = measure_grad_stats(trainable)
                bad = not math.isfinite(gn)
            except Exception as exc:
                err, bad = exc, True
            if (abort := _sync_trial_abort(bad, err, device)) is not None:
                status = abort
                break
            trial_gnorms.append(gn)
            trial_spikes.append(spk)

            err = None
            try:
                tmp_opt.step()
                if scheduler is not None and step_idx >= warmup_steps:
                    step_probe_scheduler(scheduler, l_val)
            except Exception as exc:
                err = exc
            if (abort := _sync_trial_abort(err is not None, err, device)) is not None:
                status = abort
                break
            steps_run += 1

        if status == "ok":
            sync_device(device)
            if eval_fn is not None and eval_arity is not None:
                snapshot.restore_rng()
                err, bad = None, False
                try:
                    eval_end = invoke_eval_fn(eval_fn, model_or_params, eval_arity)
                    bad = not math.isfinite(eval_end)
                except (_LossContractError, _DataContractError):
                    raise
                except Exception as exc:
                    err, bad = exc, True
                if (abort := _sync_trial_abort(bad, err, device)) is not None:
                    status = abort
            else:
                err, l_final, bad, skip_final = None, float("nan"), False, False
                try:
                    if not cursor.has_reset:
                        snapshot.restore_rng()
                        eval_batch, eval_step = None, rung_steps
                    elif total_steps <= 20:
                        snapshot.restore_rng()
                        cursor.reset_trial()
                        eval_batch = cursor.next_batch() if cursor.has_data else None
                        eval_step = 0
                    else:
                        eval_batch = cursor.next_batch() if cursor.has_data else None
                        eval_step = rung_steps
                    with torch.no_grad():
                        l_final = float(
                            invoke_probe_loss(
                                loss_fn, model_or_params, eval_batch, cursor.has_data,
                                eval_step, loss_arity, require_grad=False,
                            ).detach().item()
                        )
                    bad = is_loss_diverged(l_final, losses, loose=use_loose_div)
                except (_LossContractError, _DataContractError):
                    raise
                except StopIteration:
                    # Finite external iterators reset via reset_data_fn may yield exactly lr_steps batches.
                    if total_steps > 20 and not cursor.has_data and cursor.has_reset and losses:
                        skip_final = True
                    else:
                        err, bad = StopIteration(), True
                except Exception as exc:
                    err, bad = exc, True
                if (abort := _sync_trial_abort(bad, err, device)) is not None:
                    status = abort
                    if err is None and not skip_final:
                        losses.append(l_final)
                elif not skip_final:
                    losses.append(l_final)
        rel_disp = snapshot.weight_displacement_ratio(trainable) if status == "ok" else float("inf")
    except (_LossContractError, _DataContractError):
        raise
    except Exception as exc:
        status, rel_disp = format_probe_exc(exc), float("inf")
    finally:
        del scheduler, tmp_opt
        empty_device_cache(device)

    loss_0, loss_end, rel_drop, osc, score = score_trial_trajectory(
        losses, status, rel_disp, total_steps, max_rel_displacement, eval_start=eval_start, eval_end=eval_end
    )
    record: Dict[str, Any] = {
        "lr": cand_lr, "multiplier": float(cand.get("_multiplier", 1.0)),
        "params": dict(cand_params), "stage": str(cand.get("_stage", "coarse")),
        "rung": int(rung_idx), "steps_run": int(steps_run), "pruned_at_step": None, "status": status,
        "loss_start": round(loss_0, 6) if math.isfinite(loss_0) else None,
        "loss_end": round(loss_end, 6) if math.isfinite(loss_end) else None,
        "rel_drop": round(rel_drop, 6) if math.isfinite(rel_drop) else None,
        "oscillations": int(osc),
        "rel_displacement": round(rel_disp, 6) if math.isfinite(rel_disp) else None,
        "score": round(score, 6) if math.isfinite(score) else None,
        "_spikes": list(trial_spikes), "_gnorms": list(trial_gnorms),
    }
    return record, steps_run


def probe_hyperparameters_empirical(
    model_or_params: Any,
    loss_fn: Callable[..., Any],
    *,
    profile: ModelProfile,
    base_config: Dict[str, Any],
    optimizer_cls: Optional[Any] = None,
    lr_steps: int = 5,
    lr_multipliers: Tuple[float, ...] = _DEFAULT_LR_MULTIPLIERS,
    safety_factor: float = 0.65,
    execution_hint: Optional[str] = None,
    data: Optional[Iterable[Any]] = None,
    reset_data_fn: Optional[Callable[[], Any]] = None,
    eval_fn: Optional[Callable[..., Any]] = None,
    lr_warmup_steps: Union[int, float] = 0,
    lr_schedule: ScheduleSpec = "constant",
    lr_scheduler_fn: Optional[Callable[..., Any]] = None,
    search_space: Optional[Mapping[str, Sequence[Any]]] = None,
    search_strategy: SearchStrategy = "grid",
    max_trials: Optional[int] = None,
    pruning: PruningMode = "none",
    max_rel_displacement: Optional[float] = None,
    param_groups_fn: Optional[Callable[..., Any]] = None,
    search_seed: int = 0,
    extra_allowed_keys: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Run a full-model multi-step empirical hyperparameter and gradient-stability probe, restoring model parameters, buffers, gradients, and RNG state afterward."""
    validate_probe_args(
        loss_fn, lr_steps, safety_factor, lr_scheduler_fn, eval_fn, reset_data_fn, param_groups_fn, max_rel_displacement
    )
    from . import luminav as lum_mod

    target_opt_cls = lum_mod.LuminaV if optimizer_cls is None else optimizer_cls
    base_opt_cls = target_opt_cls.func if isinstance(target_opt_cls, functools.partial) else target_opt_cls
    is_luminav = base_opt_cls is lum_mod.LuminaV
    accepts_lr = is_luminav or optimizer_accepts_kwarg(target_opt_cls, "lr")
    warmup_steps = resolve_warmup_steps(lr_warmup_steps, lr_steps)
    validate_schedule_spec(lr_schedule)
    base_lr = float(base_config["lr"])
    candidates = build_search_candidates(
        base_lr, lr_multipliers, search_space, search_strategy, max_trials, search_seed, inject_lr=accepts_lr
    )
    rungs = compute_halving_rungs(lr_steps, pruning, warmup_steps=warmup_steps, num_candidates=len(candidates))

    assert torch is not None
    trainable = extract_params(model_or_params)
    if not trainable or not isinstance(trainable[0], torch.Tensor):
        raise TypeError("Empirical loss_fn probing requires a PyTorch nn.Module or torch.Tensor parameters.")

    device = trainable[0].device
    if _any_rank_diverged(not has_vram_for_probe(profile, base_config["buffer"], str(base_config["master_weights"])), device):
        return {
            "status": "skipped_low_vram",
            "reason": "Insufficient free CUDA VRAM for safe full-model empirical probe; keeping architecture prior.",
            "selected_lr": base_lr, "selected_params": ({"lr": base_lr} if accepts_lr else {}),
            "selected_variance_type": str(base_config["variance_type"]),
            "lr_steps": int(lr_steps), "lr_warmup_steps": int(warmup_steps),
            "lr_schedule": lr_schedule if isinstance(lr_schedule, str) else "custom",
            "search_strategy": search_strategy, "pruning": pruning, "total_steps_executed": 0, "trials": [],
        }

    loss_arity = inspect_callable_arity(loss_fn)
    eval_arity = inspect_callable_arity(eval_fn) if eval_fn is not None else None
    cursor = TrialDataCursor(data=data, reset_data_fn=reset_data_fn)
    probe_exec = execution_hint if execution_hint in ("simd", "eager", "triton", "scalar") else (
        "eager" if device.type in ("cuda", "xpu") else ("simd" if lum_mod._luminamoon_rs is not None else "eager")
    )

    custom_keys: Set[str] = (
        (set(search_space.keys()) if search_space is not None else set())
        | ({str(k) for k in extra_allowed_keys} if extra_allowed_keys is not None else set())
    )
    trial_base = {
        k: v for k, v in base_config.items()
        if k not in ("lr", "execution", "fuse_tensors", "prewarm_jit", "fsdp_sync")
    }
    if is_luminav:
        trial_base.update(execution=probe_exec, fuse_tensors=False, prewarm_jit=False, fsdp_sync=False)
    else:
        trial_base = filter_kwargs_for_optimizer(target_opt_cls, trial_base, extra_allowed=custom_keys)

    snapshot = _FullModelSnapshot(model_or_params, trainable)
    trials: List[Dict[str, Any]] = []
    total_steps_executed = 0

    try:
        eval_start: Optional[float] = None
        if eval_fn is not None and eval_arity is not None:
            snapshot.restore(restore_grads=False)
            eval_start = invoke_eval_fn(eval_fn, model_or_params, eval_arity)

        common = dict(
            base_lr=base_lr, total_steps=lr_steps, warmup_steps=warmup_steps, lr_schedule=lr_schedule,
            lr_scheduler_fn=lr_scheduler_fn, model_or_params=model_or_params, trainable=trainable, device=device,
            target_opt_cls=target_opt_cls, trial_base=trial_base, param_groups_fn=param_groups_fn,
            loss_fn=loss_fn, loss_arity=loss_arity, cursor=cursor, eval_fn=eval_fn, eval_arity=eval_arity,
            eval_start=eval_start, snapshot=snapshot, max_rel_displacement=max_rel_displacement,
        )
        active_cands: List[Dict[str, Any]] = list(candidates)
        for rung_idx, rung_steps in enumerate(rungs):
            rung_records: List[Dict[str, Any]] = []
            for cand in active_cands:
                rec, steps_run = _run_probe_trial(cand=cand, rung_steps=rung_steps, rung_idx=rung_idx, **common)  # type: ignore[arg-type]
                total_steps_executed += steps_run
                rung_records.append(rec)

            if rung_idx == len(rungs) - 1:
                trials.extend(rung_records)
            else:
                ranked = sorted(
                    range(len(rung_records)),
                    key=lambda idx: (
                        1 if rung_records[idx]["status"] == "ok" else 0,
                        float(rung_records[idx]["score"]) if rung_records[idx]["score"] is not None else -1e9,
                        float(rung_records[idx]["rel_drop"]) if rung_records[idx]["rel_drop"] is not None else -1e9,
                    ),
                    reverse=True,
                )
                ok_ranked = [idx for idx in ranked if rung_records[idx]["status"] == "ok"]
                survivors_local = ok_ranked[: max(2, math.ceil(len(active_cands) / 2))] if ok_ranked else []
                survivor_set = set(sync_rank0_object(survivors_local))
                for idx, rec in enumerate(rung_records):
                    if idx not in survivor_set:
                        if rec["status"] == "ok":
                            rec["pruned_at_step"] = int(rung_steps)
                        trials.append(rec)
                active_cands = [active_cands[idx] for idx in range(len(active_cands)) if idx in survivor_set]
                if not active_cands:
                    break

        lr_tuned = (search_space is None) or ("lr" in search_space and len(search_space["lr"]) > 1)
        if search_strategy == "coarse_to_fine" and lr_tuned:
            existing_lrs = {float(t["lr"]) for t in trials}
            full_stage1 = [t for t in trials if int(t["steps_run"]) == lr_steps] or trials
            refine_local = build_refinement_candidates(full_stage1, base_lr, existing_lrs)
            if max_trials is not None:
                refine_local = refine_local[: max(0, int(max_trials) - len(candidates))]
            for cand in sync_rank0_object(refine_local):
                rec, steps_run = _run_probe_trial(cand=cand, rung_steps=lr_steps, rung_idx=len(rungs), **common)  # type: ignore[arg-type]
                total_steps_executed += steps_run
                trials.append(rec)
    finally:
        cursor.restore_generators()
        snapshot.restore(restore_grads=True)
        empty_device_cache(device)

    include_lr = (search_space is None) or ("lr" in search_space)
    probe_status, chosen_lr, spike_lr_cap, selected_params = select_probe_winner(
        trials, lr_steps=lr_steps, base_lr=base_lr, safety_factor=safety_factor,
        lr_tuned=lr_tuned, include_lr=include_lr,
    )

    observed_spikes: List[float] = []
    observed_gnorms: List[float] = []
    for t in trials:
        sp, gn = t.pop("_spikes", []), t.pop("_gnorms", [])
        if t["status"] == "ok" and float(t["lr"]) <= spike_lr_cap + 1e-18:
            observed_spikes.extend(sp)
            observed_gnorms.extend(gn)

    max_spike = max(observed_spikes) if observed_spikes else 0.0
    norm_jump = (
        (max(observed_gnorms) / max(statistics.median(observed_gnorms), 1e-12)) if len(observed_gnorms) >= 2 else 1.0
    )
    spike_detected = bool(max_spike >= 25.0 or norm_jump >= 5.0)
    eff_buf = selected_params.get("buffer", base_config["buffer"])
    if "variance_type" in selected_params:
        selected_vt = str(selected_params["variance_type"]) if eff_buf in (2, "t2", "T2") else "standard"
    else:
        selected_vt = "rtv" if (eff_buf in (2, "t2", "T2") and spike_detected) else str(base_config["variance_type"])
    result: Dict[str, Any] = {
        "status": probe_status, "selected_lr": float(chosen_lr), "selected_params": selected_params,
        "selected_variance_type": selected_vt, "spike_detected": spike_detected,
        "max_grad_spike_ratio": round(float(max_spike), 3), "grad_norm_jump_ratio": round(float(norm_jump), 3),
        "lr_steps": int(lr_steps), "lr_warmup_steps": int(warmup_steps),
        "lr_schedule": lr_schedule if isinstance(lr_schedule, str) else "custom",
        "has_lr_scheduler": bool(lr_scheduler_fn is not None), "search_strategy": str(search_strategy),
        "pruning": str(pruning), "total_steps_executed": int(total_steps_executed),
        "has_data_reset": bool(cursor.has_data or reset_data_fn is not None), "has_eval_fn": bool(eval_fn is not None),
        "safety_factor": float(safety_factor), "trials": trials,
    }
    return dict(sync_rank0_object(result))


__all__ = ["filter_kwargs_for_optimizer", "probe_hyperparameters_empirical"]
