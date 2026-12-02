from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
import json
import os
from pathlib import Path
import random
import threading
from typing import Any


def resolve_distributed_context(
    rank: int | None,
    world_size: int | None,
) -> tuple[int, int]:
    r = rank
    ws = world_size
    if r is None or ws is None:
        try:
            import torch.distributed as dist

            if dist.is_available() and dist.is_initialized():
                if r is None:
                    r = dist.get_rank()
                if ws is None:
                    ws = dist.get_world_size()
        except Exception:
            pass
    eff_rank = 0 if r is None else int(r)
    eff_world = 1 if ws is None else int(ws)

    # Fold PyTorch DataLoader worker sharding into effective (rank, world_size) automatically.
    try:
        from torch.utils.data import get_worker_info

        wi = get_worker_info()
        if wi is not None and wi.num_workers > 1:
            eff_rank = eff_rank * wi.num_workers + wi.id
            eff_world = eff_world * wi.num_workers
    except Exception:
        pass

    if eff_world <= 0 or not (0 <= eff_rank < eff_world):
        raise ValueError(f"Invalid distributed sharding: rank={eff_rank}, world_size={eff_world}.")
    return eff_rank, eff_world


def normalize_sources(
    source: Iterable[Any] | Mapping[str, Any],
) -> tuple[list[tuple[str, Iterable[Any], float]], bool]:
    if isinstance(source, Mapping):
        if not source:
            raise ValueError("source mapping cannot be empty.")
        entries: list[tuple[str, Iterable[Any], float]] = []
        for name, spec in source.items():
            if isinstance(spec, tuple) and len(spec) == 2 and isinstance(spec[1], (int, float)):
                src_iter, weight = spec[0], float(spec[1])
            else:
                src_iter, weight = spec, 1.0
            if weight <= 0.0:
                raise ValueError(f"Mixture weight for source '{name}' must be > 0, got {weight}.")
            entries.append((str(name), src_iter, weight))
        return entries, True
    return [("default", source, 1.0)], False


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{path}.tmp.{os.getpid()}.{threading.get_ident()}")
    data = json.dumps(payload, sort_keys=True).encode("utf-8")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def iter_sharded_source(
    name: str,
    src: Iterable[Any],
    *,
    rank: int,
    world_size: int,
    start_row: int,
    already_emitted: set[int],
) -> Iterator[tuple[str, int, Any]]:
    for idx, item in enumerate(src):
        if idx < start_row:
            continue
        if world_size > 1 and (idx % world_size) != rank:
            continue
        if idx in already_emitted:
            continue
        yield name, idx, item


def _encode_rng_state(state: tuple[Any, ...]) -> list[Any]:
    return [int(state[0]), [int(x) for x in state[1]], state[2]]


def _decode_rng_state(data: Any) -> tuple[Any, ...]:
    return (int(data[0]), tuple(int(x) for x in data[1]), data[2])


def _prepare_restored_sharded_iter(
    name: str,
    src: Iterable[Any],
    *,
    rank: int,
    world_size: int,
    target_cursor: int,
    already_emitted: set[int],
    needed_indices: set[int],
    restored_items: dict[tuple[str, int], Any],
    keep_open: bool,
) -> Iterator[tuple[str, int, Any]]:
    start_row = min(needed_indices) if needed_indices else target_cursor
    raw = iter(enumerate(src))
    first_pending: tuple[str, int, Any] | None = None
    max_needed = max(needed_indices) if needed_indices else -1
    for idx, item in raw:
        if idx < start_row:
            continue
        if world_size > 1 and (idx % world_size) != rank:
            continue
        if idx in needed_indices:
            restored_items[(name, idx)] = item
        if idx < target_cursor:
            if not keep_open and idx >= max_needed:
                break
            continue
        if not keep_open:
            break
        if idx not in already_emitted:
            first_pending = (name, idx, item)
            break

    def _tail() -> Iterator[tuple[str, int, Any]]:
        if not keep_open:
            return
        if first_pending is not None:
            yield first_pending
        for idx, item in raw:
            if world_size > 1 and (idx % world_size) != rank:
                continue
            if idx in already_emitted:
                continue
            yield name, idx, item

    return _tail()


class _MixedRecordStream(Iterator[tuple[str, int, Any]]):
    """Deterministic sharded/mixed/shuffled record iterator with checkpoint snapshots."""

    def __init__(
        self,
        sources: list[tuple[str, Iterable[Any], float]],
        *,
        is_mixture: bool,
        rank: int,
        world_size: int,
        committed_cursors: dict[str, int],
        committed_above: dict[str, set[int]],
        seed: int | None,
        shuffle_buffer: int,
        saved_state: dict[str, Any] | None = None,
    ) -> None:
        self._is_mixture = is_mixture
        self._shuffle_buffer = int(shuffle_buffer)
        self._rng = random.Random((seed or 0) + rank * 1009)
        self._buf: list[tuple[str, int, Any]] = []
        self._draining = False
        self._active_iters: list[tuple[str, Iterator[tuple[str, int, Any]], float]] = []
        self._single_iter: Iterator[tuple[str, int, Any]] | None = None

        if saved_state is not None and isinstance(saved_state, Mapping):
            saved_cursors = {str(k): int(v) for k, v in (saved_state.get("read_cursors") or {}).items()}
            buf_refs = [(str(n), int(i)) for n, i in (saved_state.get("buf_refs") or ())]
            active_names_raw = saved_state.get("active_sources")
            active_names = {str(x) for x in active_names_raw} if isinstance(active_names_raw, list) else None
            self._read_cursors = {
                name: saved_cursors.get(name, committed_cursors.get(name, 0)) for name, _, _ in sources
            }
            restored_items: dict[tuple[str, int], Any] = {}
            self._draining = bool(saved_state.get("draining", False))
            for name, src, weight in sources:
                needed = {i for n, i in buf_refs if n == name}
                keep_open = (not self._draining) and (active_names is None or name in active_names)
                it = _prepare_restored_sharded_iter(
                    name,
                    src,
                    rank=rank,
                    world_size=world_size,
                    target_cursor=self._read_cursors[name],
                    already_emitted=committed_above.get(name, set()),
                    needed_indices=needed,
                    restored_items=restored_items,
                    keep_open=keep_open,
                )
                if keep_open:
                    if is_mixture:
                        self._active_iters.append((name, it, weight))
                    else:
                        self._single_iter = it
            self._buf = [(n, i, restored_items[(n, i)]) for n, i in buf_refs if (n, i) in restored_items]
            if saved_state.get("rng_state") is not None:
                self._rng.setstate(_decode_rng_state(saved_state["rng_state"]))
        else:
            self._read_cursors = {name: committed_cursors.get(name, 0) for name, _, _ in sources}
            if not is_mixture:
                name, src, _ = sources[0]
                self._single_iter = iter_sharded_source(
                    name,
                    src,
                    rank=rank,
                    world_size=world_size,
                    start_row=committed_cursors.get(name, 0),
                    already_emitted=committed_above.get(name, set()),
                )
            else:
                self._active_iters = [
                    (
                        name,
                        iter_sharded_source(
                            name,
                            src,
                            rank=rank,
                            world_size=world_size,
                            start_row=committed_cursors.get(name, 0),
                            already_emitted=committed_above.get(name, set()),
                        ),
                        w,
                    )
                    for name, src, w in sources
                ]

    def _next_raw(self) -> tuple[str, int, Any]:
        if not self._is_mixture:
            if self._single_iter is None:
                raise StopIteration
            rec = next(self._single_iter)
            self._read_cursors[rec[0]] = max(self._read_cursors.get(rec[0], 0), rec[1] + 1)
            return rec
        while self._active_iters:
            weights = [w for _, _, w in self._active_iters]
            chosen_idx = self._rng.choices(range(len(self._active_iters)), weights=weights, k=1)[0]
            _, it, _ = self._active_iters[chosen_idx]
            try:
                rec = next(it)
                self._read_cursors[rec[0]] = max(self._read_cursors.get(rec[0], 0), rec[1] + 1)
                return rec
            except StopIteration:
                self._active_iters.pop(chosen_idx)
        raise StopIteration

    def __iter__(self) -> _MixedRecordStream:
        return self

    def __next__(self) -> tuple[str, int, Any]:
        if self._shuffle_buffer <= 1:
            return self._next_raw()
        if not self._draining:
            while len(self._buf) < self._shuffle_buffer:
                try:
                    self._buf.append(self._next_raw())
                except StopIteration:
                    self._rng.shuffle(self._buf)
                    self._draining = True
                    break
        if self._draining:
            if not self._buf:
                raise StopIteration
            return self._buf.pop(0)
        pop_idx = self._rng.randrange(len(self._buf))
        self._buf[pop_idx], self._buf[-1] = self._buf[-1], self._buf[pop_idx]
        return self._buf.pop()

    def snapshot(self) -> dict[str, Any] | None:
        if not self._is_mixture and self._shuffle_buffer <= 1:
            return None
        return {
            "read_cursors": dict(self._read_cursors),
            "active_sources": [name for name, _, _ in self._active_iters] if self._is_mixture else None,
            "buf_refs": [[n, i] for n, i, _ in self._buf],
            "draining": self._draining,
            "rng_state": _encode_rng_state(self._rng.getstate()),
        }


def iter_mixed_records(
    sources: list[tuple[str, Iterable[Any], float]],
    *,
    is_mixture: bool,
    rank: int,
    world_size: int,
    committed_cursors: dict[str, int],
    committed_above: dict[str, set[int]],
    seed: int | None,
    shuffle_buffer: int,
    saved_state: dict[str, Any] | None = None,
) -> _MixedRecordStream:
    return _MixedRecordStream(
        sources,
        is_mixture=is_mixture,
        rank=rank,
        world_size=world_size,
        committed_cursors=committed_cursors,
        committed_above=committed_above,
        seed=seed,
        shuffle_buffer=shuffle_buffer,
        saved_state=saved_state,
    )


__all__ = [
    "atomic_write_json",
    "iter_mixed_records",
    "normalize_sources",
    "resolve_distributed_context",
]
