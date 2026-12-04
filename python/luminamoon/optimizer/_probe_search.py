from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
import copy
import inspect
import itertools
import math
import random
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from ._model_profile import round_sig

SearchStrategy = str
ScheduleSpec = Union[str, Callable[[int, int, float], float]]
PruningMode = str


class _DataContractError(ValueError):
    """Raised when user-supplied data iterable violates the non-empty batch contract."""


def resolve_warmup_steps(lr_warmup_steps: Union[int, float], total_steps: int) -> int:
    """Resolve integer step count or fractional ratio in (0, 1) into validated warmup steps."""
    if isinstance(lr_warmup_steps, bool):
        raise ValueError(f"lr_warmup_steps must be an int or float, got {lr_warmup_steps!r}.")
    if isinstance(lr_warmup_steps, float):
        if not math.isfinite(lr_warmup_steps) or lr_warmup_steps < 0.0:
            raise ValueError(f"lr_warmup_steps must be finite and >= 0, got {lr_warmup_steps!r}.")
        if lr_warmup_steps == 0.0:
            return 0
        if lr_warmup_steps < 1.0:
            return min(max(1, int(round(lr_warmup_steps * float(total_steps)))), max(0, total_steps - 1))
        if not lr_warmup_steps.is_integer():
            raise ValueError(f"lr_warmup_steps >= 1.0 must be an integer step count, got {lr_warmup_steps!r}.")
        wu = int(lr_warmup_steps)
    elif isinstance(lr_warmup_steps, int):
        wu = int(lr_warmup_steps)
    else:
        raise ValueError(f"lr_warmup_steps must be an int or float, got {lr_warmup_steps!r}.")
    if wu < 0 or wu >= total_steps:
        raise ValueError(f"lr_warmup_steps must satisfy 0 <= lr_warmup_steps < lr_steps ({total_steps}), got {wu}.")
    return wu


def validate_schedule_spec(lr_schedule: ScheduleSpec) -> None:
    if not callable(lr_schedule) and lr_schedule not in ("constant", "cosine", "linear"):
        raise ValueError(f"Invalid lr_schedule {lr_schedule!r}. Expected 'constant', 'cosine', 'linear', or a callable.")

def compute_probe_lr(
    step_idx: int, total_steps: int, peak_lr: float, warmup_steps: int, lr_schedule: ScheduleSpec, min_lr_ratio: float = 0.05,
) -> float:
    """Compute step learning rate (0-indexed step_idx in [0, total_steps - 1])."""
    if callable(lr_schedule):
        val = float(lr_schedule(step_idx, total_steps, peak_lr))
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"Custom lr_schedule returned invalid LR {val!r} at step {step_idx}.")
        return val
    if warmup_steps > 0 and step_idx < warmup_steps:
        return peak_lr * (float(step_idx + 1) / float(warmup_steps))
    if lr_schedule == "constant" or total_steps <= warmup_steps + 1:
        return peak_lr
    decay_steps = max(1, total_steps - warmup_steps - 1)
    prog = min(1.0, max(0.0, float(step_idx - warmup_steps) / float(decay_steps)))
    if lr_schedule == "linear":
        mult = min_lr_ratio + (1.0 - min_lr_ratio) * (1.0 - prog)
    else:
        mult = min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))
    return peak_lr * mult

def scale_optimizer_lr(optimizer: Any, base_group_lrs: Sequence[float], ratio: float) -> None:
    """Scale each param group's LR relative to its base LR so custom per-group scales stay intact."""
    for idx, group in enumerate(getattr(optimizer, "param_groups", ())):
        base = float(base_group_lrs[idx]) if idx < len(base_group_lrs) else float(group.get("lr", 0.0))
        group["lr"] = base * float(ratio)

def set_optimizer_lr(optimizer: Any, lr_val: float) -> None:
    for group in getattr(optimizer, "param_groups", ()):
        group["lr"] = float(lr_val)


class TrialDataCursor:
    """
    Resets or replays trial batches so each probe trial sees the same batch sequence.
    Re-initializes re-iterable datasets/dataloaders per trial and caches batches pulled
    from one-shot iterators/generators during the first trial for replay on later trials.
    """

    def __init__(
        self,
        data: Optional[Iterable[Any]] = None,
        reset_data_fn: Optional[Callable[[], Any]] = None,
    ) -> None:
        self._data = data
        self._reset_data_fn = reset_data_fn
        _sd_fn = getattr(data, "state_dict", None) if data is not None else None
        _lsd_fn = getattr(data, "load_state_dict", None) if data is not None else None
        self._stateful_snap: Any = (
            copy.deepcopy(_sd_fn()) if (callable(_sd_fn) and callable(_lsd_fn)) else None
        )
        # Cache batches for one-shot iterators and stateful streaming pipelines so every trial sees identical batches.
        self._is_one_shot_iter = bool(data is not None and (isinstance(data, Iterator) or self._stateful_snap is not None))
        self._one_shot_src: Optional[Iterator[Any]] = data if isinstance(data, Iterator) else None  # type: ignore[assignment]
        self._cached_batches: List[Any] = []
        self._exhausted_one_shot = False
        self._cur_iter: Optional[Iterator[Any]] = None
        self._cache_pos = 0
        self._epoch = 0
        self._gen_snaps: List[Tuple[Any, Any]] = []
        self._samplers: List[Tuple[Any, Optional[int]]] = []
        if data is not None:
            bs = getattr(data, "batch_sampler", None)
            sources = (data, getattr(data, "sampler", None), bs, getattr(bs, "sampler", None))
            seen_gen: set[int] = set()
            seen_samp: set[int] = set()
            for obj in sources:
                if obj is None:
                    continue
                if id(obj) not in seen_samp and callable(getattr(obj, "set_epoch", None)):
                    seen_samp.add(id(obj))
                    orig_ep = getattr(obj, "epoch", None)
                    self._samplers.append((obj, int(orig_ep) if isinstance(orig_ep, int) else None))
                gen = getattr(obj, "generator", None)
                if gen is not None and id(gen) not in seen_gen and callable(getattr(gen, "get_state", None)):
                    seen_gen.add(id(gen))
                    self._gen_snaps.append((gen, gen.get_state().clone()))

    @property
    def has_data(self) -> bool:
        return self._data is not None

    @property
    def has_reset(self) -> bool:
        return self._data is not None or self._reset_data_fn is not None

    def restore_generators(self) -> None:
        for gen, state in self._gen_snaps:
            gen.set_state(state.clone())
        for sampler, orig_ep in self._samplers:
            if orig_ep is not None:
                try:
                    sampler.set_epoch(orig_ep)
                except Exception:
                    pass
        if self._stateful_snap is not None and self._data is not None:
            try:
                getattr(self._data, "load_state_dict")(copy.deepcopy(self._stateful_snap))
            except Exception:
                pass

    def _set_samplers_epoch(self, epoch: int) -> None:
        for sampler, _ in self._samplers:
            try:
                sampler.set_epoch(epoch)
            except Exception:
                pass

    def reset_trial(self) -> None:
        self.restore_generators()
        if self._reset_data_fn is not None:
            self._reset_data_fn()
        if self._data is None:
            return
        self._epoch = 0
        if self._is_one_shot_iter:
            self._cache_pos = 0
            return
        self._set_samplers_epoch(0)
        self._cur_iter = iter(self._data)

    def next_batch(self) -> Any:
        if self._data is None:
            raise RuntimeError("TrialDataCursor.next_batch() called with data=None.")
        if self._is_one_shot_iter:
            if self._cache_pos < len(self._cached_batches):
                batch = self._cached_batches[self._cache_pos]
                self._cache_pos += 1
                return batch
            if not self._exhausted_one_shot:
                try:
                    if self._one_shot_src is None:
                        self._one_shot_src = iter(self._data)
                    batch = next(self._one_shot_src)
                    self._cached_batches.append(batch)
                    self._cache_pos += 1
                    return batch
                except StopIteration:
                    self._exhausted_one_shot = True
            if not self._cached_batches:
                raise _DataContractError("AutoTune `data` iterable yielded zero batches.")
            batch = self._cached_batches[self._cache_pos % len(self._cached_batches)]
            self._cache_pos += 1
            return batch

        if self._cur_iter is None:
            self.reset_trial()
        assert self._cur_iter is not None
        try:
            return next(self._cur_iter)
        except StopIteration:
            self._epoch += 1
            self._set_samplers_epoch(self._epoch)
            self._cur_iter = iter(self._data)
            try:
                return next(self._cur_iter)
            except StopIteration as exc:
                raise _DataContractError("AutoTune `data` iterable yielded zero batches.") from exc


def inspect_callable_arity(fn: Callable[..., Any]) -> Tuple[int, bool]:
    """Return (positional_param_count, has_var_positional)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return 1, False
    pos_count = 0
    has_varargs = False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            has_varargs = True
        elif param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            pos_count += 1
    return pos_count, has_varargs


def call_probe_loss(
    loss_fn: Callable[..., Any], model_or_params: Any, batch: Any, has_batch: bool, step_idx: Optional[int], arity: Tuple[int, bool],
) -> Any:
    pos_count, has_varargs = arity
    if has_batch:
        if has_varargs or pos_count >= 3: return loss_fn(model_or_params, batch, step_idx)
        if pos_count == 2: return loss_fn(model_or_params, batch)
        if pos_count == 1: return loss_fn(batch)
        return loss_fn()
    if has_varargs or pos_count >= 2: return loss_fn(model_or_params, step_idx)
    if pos_count == 1: return loss_fn(model_or_params)
    return loss_fn()


def build_search_candidates(
    base_lr: float,
    lr_multipliers: Sequence[float],
    search_space: Optional[Mapping[str, Sequence[Any]]],
    search_strategy: SearchStrategy,
    max_trials: Optional[int],
    search_seed: int,
    *,
    inject_lr: bool = True,
) -> List[Dict[str, Any]]:
    """Build deterministic trial candidate dicts for grid, random, or coarse_to_fine search."""
    if search_strategy not in ("grid", "random", "coarse_to_fine"):
        raise ValueError(
            f"Invalid search_strategy {search_strategy!r}. "
            "Expected 'grid', 'random', or 'coarse_to_fine'."
        )
    if max_trials is not None and (isinstance(max_trials, bool) or not isinstance(max_trials, int) or max_trials < 1):
        raise ValueError(f"max_trials must be a positive int or None, got {max_trials!r}.")

    if search_space is None:
        valid_mults: List[float] = []
        for raw_m in lr_multipliers:
            fm = float(raw_m)
            if not math.isfinite(fm) or fm <= 0.0:
                raise ValueError(f"lr_multipliers must contain finite positive values, got {raw_m!r}.")
            valid_mults.append(fm)
        if not valid_mults:
            raise ValueError("lr_multipliers must contain at least one finite positive value.")
        cands = [
            {"lr": round_sig(base_lr * m, sig=3), "_multiplier": m}
            for m in sorted(set(valid_mults))
        ]
        if search_strategy == "random":
            random.Random(int(search_seed)).shuffle(cands)
        if max_trials is not None:
            if search_strategy == "coarse_to_fine" and max_trials >= 4 and len(cands) > max_trials - 2:
                return cands[: max_trials - 2]
            return cands[:max_trials]
        return cands

    if not isinstance(search_space, Mapping) or len(search_space) == 0:
        raise ValueError("search_space must be a non-empty mapping of parameter names to candidate sequences.")

    keys: List[str] = []
    values_list: List[List[Any]] = []
    for key, seq in search_space.items():
        if isinstance(seq, (str, bytes)) or not isinstance(seq, Sequence) or len(seq) == 0:
            raise ValueError(f"search_space[{key!r}] must be a non-empty sequence of candidate values.")
        clean_vals: List[Any] = []
        for v in seq:
            if isinstance(v, float) and not math.isfinite(v):
                raise ValueError(f"search_space[{key!r}] contains non-finite value {v!r}.")
            if key == "lr" and (not isinstance(v, (int, float)) or isinstance(v, bool) or float(v) <= 0.0):
                raise ValueError(f"search_space['lr'] values must be positive finite numbers, got {v!r}.")
            clean_vals.append(v)
        keys.append(str(key))
        values_list.append(clean_vals)

    all_combos: List[Dict[str, Any]] = [
        dict(zip(keys, prod)) for prod in itertools.product(*values_list)
    ]
    for c in all_combos:
        if "lr" not in c and inject_lr:
            c["lr"] = float(base_lr)
        c["_multiplier"] = round(float(c.get("lr", base_lr)) / max(base_lr, 1e-12), 4)

    if search_strategy == "random":
        rng = random.Random(int(search_seed))
        rng.shuffle(all_combos)
        limit = max_trials if max_trials is not None else min(12, len(all_combos))
        return all_combos[:limit]

    if max_trials is not None:
        if search_strategy == "coarse_to_fine" and max_trials >= 4 and len(all_combos) > max_trials - 2:
            return all_combos[: max_trials - 2]
        return all_combos[:max_trials]
    return all_combos


def build_refinement_candidates(
    stage1_trials: Sequence[Dict[str, Any]],
    base_lr: float,
    existing_lrs: set[float],
) -> List[Dict[str, Any]]:
    """Generate multiplicative LR neighbors around the stage-1 winning configuration."""
    valid = [t for t in stage1_trials if t.get("status") == "ok" and (t.get("score") or -1.0) > 0.0]
    if not valid:
        return []
    winner = max(valid, key=lambda t: float(t["score"]))
    win_lr = float(winner["lr"])
    win_params = dict(winner.get("params", {}))
    refined: List[Dict[str, Any]] = []
    for factor in (0.65, 0.82, 1.22, 1.50):
        cand_lr = round_sig(win_lr * factor, sig=3)
        if cand_lr <= 0.0 or any(abs(cand_lr - prev) <= 1e-12 * max(1.0, prev) for prev in existing_lrs):
            continue
        existing_lrs.add(cand_lr)
        cand = dict(win_params)
        cand["lr"] = cand_lr
        cand["_multiplier"] = round(cand_lr / max(base_lr, 1e-12), 4)
        cand["_stage"] = "fine"
        refined.append(cand)
    return refined


def compute_halving_rungs(
    lr_steps: int,
    pruning: PruningMode,
    *,
    warmup_steps: int = 0,
    num_candidates: int = 2,
) -> List[int]:
    """Return cumulative step counts for successive-halving rungs without pruning mid-warmup."""
    if pruning not in ("none", "halving"):
        raise ValueError(f"Invalid pruning mode {pruning!r}. Expected 'none' or 'halving'.")
    if pruning == "none" or lr_steps < 8 or num_candidates <= 2:
        return [int(lr_steps)]
    min_r1 = max(2, int(warmup_steps) + 2)
    if min_r1 >= lr_steps:
        return [int(lr_steps)]
    r1 = max(min_r1, int(round(lr_steps * (0.20 if num_candidates >= 6 else 0.25))))
    if r1 >= lr_steps:
        return [int(lr_steps)]
    rungs = [r1, int(lr_steps)]
    if num_candidates >= 6:
        r2 = max(r1 + 2, int(round(lr_steps * 0.50)))
        if r2 < lr_steps:
            rungs = [r1, r2, int(lr_steps)]
    # Guard against stateless re-run halving exceeding the full-budget step count under long warmups.
    active, est_steps = int(num_candidates), 0
    for idx, r_steps in enumerate(rungs):
        est_steps += active * r_steps
        if idx < len(rungs) - 1:
            active = max(2, math.ceil(active / 2))
    return rungs if est_steps < int(num_candidates) * int(lr_steps) else [int(lr_steps)]


def score_trial_trajectory(
    losses: Sequence[float],
    status: str,
    rel_disp: float,
    lr_steps: int,
    max_rel_displacement: Optional[float],
    eval_start: Optional[float] = None,
    eval_end: Optional[float] = None,
) -> Tuple[float, float, float, int, float]:
    """
    Score a trial trajectory returning (loss_0, loss_end, rel_drop, osc_count, score).
    Uses point-to-point scoring for short probes (<= 20 steps, no eval_fn) and
    EMA-smoothed windowed scoring for longer probes (> 20 steps).
    """
    if not losses:
        return float("nan"), float("nan"), -1.0, 0, -1.0

    is_long = lr_steps > 20
    if eval_start is not None and eval_end is not None:
        loss_0 = float(eval_start)
        loss_end = float(eval_end)
    elif is_long:
        win = min(max(2, len(losses) // 10), 50, len(losses))
        loss_0 = sum(losses[:win]) / float(win)
        loss_end = sum(losses[-win:]) / float(win)
    else:
        loss_0 = float(losses[0])
        loss_end = float(losses[-1])

    if is_long:
        ema = float(losses[0])
        osc = 0
        for lv in losses[1:]:
            if not math.isfinite(lv):
                continue
            prev_ema = ema
            ema = 0.8 * ema + 0.2 * float(lv)
            if ema > prev_ema + 0.05 * max(abs(prev_ema), 1e-8):
                osc += 1
        osc_denom = 1.0 + 3.0 * (float(osc) / max(float(len(losses) - 1), 1.0))
    else:
        osc = sum(
            1
            for i in range(1, len(losses))
            if math.isfinite(losses[i])
            and math.isfinite(losses[i - 1])
            and losses[i] > losses[i - 1] + 0.05 * max(abs(losses[i - 1]), 1e-8)
        )
        osc_denom = 1.0 + 0.35 * float(osc)

    rel_drop = (
        (loss_0 - loss_end) / max(abs(loss_0), 1e-8)
        if (status == "ok" and math.isfinite(loss_0) and math.isfinite(loss_end))
        else -1.0
    )
    disp_limit = (0.75 if not is_long else None) if max_rel_displacement is None else float(max_rel_displacement)
    disp_ok = (disp_limit is None) or (rel_disp < disp_limit)
    score = (rel_drop / osc_denom) if (status == "ok" and rel_drop > 0.0 and disp_ok) else -1.0
    return loss_0, loss_end, rel_drop, int(osc), float(score)


__all__ = [
    "_DataContractError", "PruningMode", "ScheduleSpec", "SearchStrategy", "TrialDataCursor",
    "build_refinement_candidates", "build_search_candidates", "call_probe_loss",
    "compute_halving_rungs", "compute_probe_lr", "inspect_callable_arity",
    "resolve_warmup_steps", "scale_optimizer_lr", "score_trial_trajectory",
    "set_optimizer_lr", "validate_schedule_spec",
]
