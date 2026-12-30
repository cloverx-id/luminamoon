from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
import json
from pathlib import Path
import threading
from typing import Any

from ._packing_ops import validate_packing_options
from ._sources import atomic_write_json, iter_mixed_records, normalize_sources, resolve_distributed_context
from .cleaner import TextCleaner
from .collate import create_resumable_collate
from .dedup import StreamDeduplicator
from .masker import PIIMasker
from .minhash import MinHashDeduplicator
from .packing import SequencePacker, TokenBatch
from .quality import QualityFilter
from .lune_string import LuneString, _resolve_return_lune_string


class DataPipeline:
    """Stateful streaming pipeline for LLM pretraining and text curation (v2.0).

    Combines multi-source weighted mixing, distributed rank/worker sharding, deterministic
    shuffling, Rust-backed curation (clean -> quality -> dedup -> PII -> custom filter),
    document-isolated sequence packing (`best_fit` / `concat` / `pad` / `continue`), and resumable
    checkpointing (`commit()`, `state_dict()`, `load_state_dict()`).
    """

    def __init__(
        self, source: Iterable[Any] | Mapping[str, Any], *,
        tokenizer: Any | None = None, batch_size: int = 4, seq_len: int = 2048,
        packing: str = "best_fit", pack_window: int = 64, eos_token_id: int | None = None,
        pad_token_id: int | None = None, ignore_index: int = -100, drop_last: bool = False,
        text_key: str = "text", clean: bool | TextCleaner = True,
        quality: str | QualityFilter | None = None,
        dedup: str | StreamDeduplicator | MinHashDeduplicator | None = None,
        mask_pii: bool | PIIMasker = False, filter_fn: Callable[[str], bool] | None = None,
        rank: int | None = None, world_size: int | None = None, seed: int | None = None,
        shuffle_buffer: int = 0, checkpoint: str | Path | None = None,
        device: Any | None = None, non_blocking: bool = True,
        return_lune_string: bool | None = None,
        return_string_tensor: bool | None = None,
        prefetch_batches: int = 0, overlap: int = 0, position_mode: str = "global",
        cont_token_id: int | None = None, carry_boundary_label: bool | None = None,
        shift_labels: bool = True,
    ) -> None:
        if prefetch_batches < 0:
            raise ValueError(f"prefetch_batches must be >= 0, got {prefetch_batches}.")
        validate_packing_options(
            mode=packing, valid_modes=SequencePacker.VALID_MODES, position_mode=position_mode,
            valid_position_modes=SequencePacker.VALID_POSITION_MODES, batch_size=batch_size,
            seq_len=seq_len, overlap=overlap, cont_token_id=cont_token_id,
        )

        self._sources, self._is_mixture = normalize_sources(source)
        self.tokenizer, self.batch_size, self.seq_len = tokenizer, int(batch_size), int(seq_len)
        self.packing, self.pack_window = packing, max(self.batch_size, int(pack_window))
        self.overlap, self.position_mode, self.cont_token_id, self.carry_boundary_label = (
            int(overlap), position_mode, cont_token_id, carry_boundary_label
        )
        self.shift_labels = bool(shift_labels)
        if not self.shift_labels and self.carry_boundary_label is True:
            raise ValueError(
                "carry_boundary_label=True requires shift_labels=True because unshifted (B, T) labels "
                "cannot represent a target token beyond index T - 1."
            )
        self.ignore_index, self.drop_last, self.text_key = int(ignore_index), bool(drop_last), text_key
        self.filter_fn, self.seed, self.shuffle_buffer = filter_fn, seed, max(0, int(shuffle_buffer))
        self.device, self.non_blocking = device, bool(non_blocking)
        self.return_lune_string = _resolve_return_lune_string(
            return_lune_string, return_string_tensor, stacklevel=3
        )
        self.return_string_tensor = self.return_lune_string
        self.prefetch_batches = int(prefetch_batches)

        self.eos_token_id = eos_token_id if eos_token_id is not None else getattr(tokenizer, "eos_token_id", None)
        inferred_pad = getattr(tokenizer, "pad_token_id", None)
        self.pad_token_id = int(pad_token_id) if pad_token_id is not None else (int(inferred_pad) if inferred_pad is not None else 0)
        self._explicit_rank, self._explicit_world_size = rank, world_size
        self.rank, self.world_size = resolve_distributed_context(rank, world_size)

        self._checkpoint_base = Path(checkpoint) if checkpoint is not None else None
        self._wal_path: Path | None = None
        self._state_json_path: Path | None = None
        self._epoch = 0
        self._configure_checkpoint_paths(self.rank, self.world_size)

        self.cleaner: TextCleaner | None = (
            clean if isinstance(clean, TextCleaner) else (TextCleaner() if clean else None)
        )
        if quality is None or isinstance(quality, QualityFilter):
            self.quality_filter: QualityFilter | None = quality
        elif isinstance(quality, str) and quality.lower() == "pretraining":
            self.quality_filter = QualityFilter.for_pretraining()
        elif isinstance(quality, str) and quality.lower() == "fineweb":
            self.quality_filter = QualityFilter.for_fineweb()
        else:
            raise ValueError(f"Unsupported quality preset '{quality}'. Use None, 'pretraining', 'fineweb', or QualityFilter.")

        self.deduplicator: StreamDeduplicator | None = None
        self._owns_deduplicator = False
        self.minhash: MinHashDeduplicator | None = None
        saved_disk_state: dict[str, Any] | None = None
        if self._state_json_path is not None and self._state_json_path.is_file():
            saved_disk_state = json.loads(self._state_json_path.read_text(encoding="utf-8"))
        saved_dedup_count: int | None = None
        if saved_disk_state is not None and saved_disk_state.get("dedup_count") is not None:
            saved_dedup_count = max(0, int(saved_disk_state["dedup_count"]))

        if isinstance(dedup, StreamDeduplicator):
            self.deduplicator = dedup
        elif isinstance(dedup, MinHashDeduplicator):
            self.minhash = dedup
        elif isinstance(dedup, str):
            mode = dedup.lower()
            if mode in ("exact", "hybrid"):
                self._owns_deduplicator = True
                if self._wal_path is not None and self._wal_path.is_file() and saved_dedup_count is not None:
                    tmp_dedup = StreamDeduplicator(wal_path=None)
                    tmp_dedup.truncate_wal(saved_dedup_count, self._wal_path)
                self.deduplicator = StreamDeduplicator(wal_path=self._wal_path)
                if mode == "hybrid":
                    self.minhash = MinHashDeduplicator()
            elif mode == "minhash":
                self.minhash = MinHashDeduplicator()
            else:
                raise ValueError(f"Unsupported dedup mode '{dedup}'. Use None, 'exact', 'minhash', or 'hybrid'.")
        elif dedup is not None:
            raise TypeError(f"Unsupported dedup object: {type(dedup)}")

        self.masker: PIIMasker | None = (
            mask_pii if isinstance(mask_pii, PIIMasker) else (PIIMasker() if mask_pii else None)
        )

        # Boundary tracking (supports Best-Fit out-of-order packing).
        self._lock = threading.RLock()
        self._committed_cursors: dict[str, int] = {name: 0 for name, _, _ in self._sources}
        self._committed_above: dict[str, set[int]] = {name: set() for name, _, _ in self._sources}
        self._emitted_by_source: dict[str, set[int]] = {name: set() for name, _, _ in self._sources}
        self._read_cursors: dict[str, int] = {name: 0 for name, _, _ in self._sources}
        self._emitted_batches = 0
        self._emitted_tokens = 0
        self._committed_batches = 0
        self._committed_tokens = 0
        self._committed_concat_straddle: tuple[str, int, int] | None = None
        self._emitted_concat_straddle: tuple[str, int, int] | None = None
        self._committed_source_state: dict[str, Any] | None = None
        self._emitted_source_state: dict[str, Any] | None = None
        self._committed_packer_state: dict[str, Any] | None = None
        self._emitted_packer_state: dict[str, Any] | None = None
        self._closed = False

        if saved_disk_state is not None:
            self.load_state_dict(saved_disk_state)

    def _configure_checkpoint_paths(self, rank: int, world_size: int) -> None:
        if self._checkpoint_base is None:
            return
        stem = self._checkpoint_base / f"rank_{rank}" if world_size > 1 else self._checkpoint_base
        new_wal = Path(f"{stem}.dedup")
        new_state = Path(f"{stem}.state.json")
        changed = (new_wal != self._wal_path) or (new_state != self._state_json_path)
        self._wal_path = new_wal
        self._state_json_path = new_state
        if changed and getattr(self, "_owns_deduplicator", False) and getattr(self, "deduplicator", None) is not None:
            rank_state: dict[str, Any] | None = None
            rank_dedup_count: int | None = None
            if self._state_json_path.is_file():
                loaded_rank_state = json.loads(self._state_json_path.read_text(encoding="utf-8"))
                if isinstance(loaded_rank_state, dict):
                    rank_state = loaded_rank_state
                    if rank_state.get("dedup_count") is not None:
                        rank_dedup_count = max(0, int(rank_state["dedup_count"]))
            assert self.deduplicator is not None
            self.deduplicator.set_wal_path(self._wal_path, max_count=rank_dedup_count)
            if rank_state is not None:
                self.load_state_dict(rank_state)

    def _curate_text(
        self,
        raw_text: str,
        *,
        batch_id: int,
        defer_dedup_stage: bool = False,
        window_seen: set[int] | None = None,
        defer_pin_commit: bool = False,
        pin_window_counts: dict[int, int] | None = None,
        pin_pending_count: int = 0,
    ) -> tuple[str, str | None, int | None, int | None] | None:
        from ._loader_ops import curate_text

        return curate_text(
            self,
            raw_text,
            batch_id=batch_id,
            defer_dedup_stage=defer_dedup_stage,
            window_seen=window_seen,
            defer_pin_commit=defer_pin_commit,
            pin_window_counts=pin_window_counts,
            pin_pending_count=pin_pending_count,
        )

    def _record_consumed_refs(self, refs: list[tuple[str, int]], num_tokens: int) -> None:
        with self._lock:
            self._emitted_batches += 1
            self._emitted_tokens += int(num_tokens)
            for name, row_idx in refs:
                self._emitted_by_source.setdefault(name, set()).add(row_idx)

    def _compute_exact_cursors(self) -> tuple[dict[str, int], dict[str, list[int]]]:
        next_cursors: dict[str, int] = {}
        above: dict[str, list[int]] = {}
        for name, _, _ in self._sources:
            base = self._committed_cursors.get(name, 0)
            seen = set(self._committed_above.get(name, set())) | self._emitted_by_source.get(name, set())
            read_limit = max(self._read_cursors.get(name, base), max(seen) + 1 if seen else base)
            ws, rk = self.world_size, self.rank
            cur = base
            while cur < read_limit:
                if ws > 1 and (cur % ws) != rk:
                    cur += 1
                    continue
                if cur in seen:
                    seen.discard(cur)
                    cur += 1
                else:
                    break
            next_cursors[name] = cur
            above[name] = sorted(x for x in seen if x >= cur)
        return next_cursors, above

    def _iter_staged_batches(
        self,
        rank: int,
        world_size: int,
        stop_event: threading.Event | None = None,
        window_seen: set[int] | None = None,
        pin_window_counts: dict[int, int] | None = None,
    ) -> Iterator[Any]:
        from ._loader_ops import iter_staged_batches

        eff_seed = (self.seed + self._epoch) if self.seed is not None else None
        mixed = iter_mixed_records(
            self._sources,
            is_mixture=self._is_mixture,
            rank=rank,
            world_size=world_size,
            committed_cursors=self._committed_cursors,
            committed_above=self._committed_above,
            seed=eff_seed,
            shuffle_buffer=self.shuffle_buffer,
            saved_state=self._committed_source_state,
        )
        return iter_staged_batches(
            self,
            mixed,
            stop_event=stop_event,
            window_seen=window_seen,
            pin_window_counts=pin_window_counts,
        )

    def _finalize_yielded_batch(
        self,
        refs: list[tuple[str, int]],
        num_tokens: int,
        skipped_refs: list[tuple[str, int]],
        dedup_items: list[tuple[str, int]],
        window_seen: set[int] | None = None,
        concat_straddle: tuple[str, int, int] | None = None,
        source_state: dict[str, Any] | None = None,
        packer_state: dict[str, Any] | None = None,
        pin_items: list[int] | None = None,
        pin_window_counts: dict[int, int] | None = None,
    ) -> None:
        with self._lock:
            for name, idx in skipped_refs:
                self._read_cursors[name] = max(self._read_cursors.get(name, 0), idx + 1)
                self._emitted_by_source.setdefault(name, set()).add(idx)
            for name, idx in refs:
                self._read_cursors[name] = max(self._read_cursors.get(name, 0), idx + 1)
            self._record_consumed_refs(refs, num_tokens)
            self._emitted_concat_straddle = concat_straddle
            self._emitted_source_state = source_state
            self._emitted_packer_state = packer_state
            if self.deduplicator is not None and dedup_items:
                bid = self._emitted_batches
                for txt, h_val in dedup_items:
                    self.deduplicator.is_unique(txt, batch_id=bid)
                    if window_seen is not None:
                        window_seen.discard(h_val)
            if pin_items and self.filter_fn is not None and hasattr(self.filter_fn, "_commit_hash"):
                for h_pin in pin_items:
                    self.filter_fn._commit_hash(h_pin)  # type: ignore[union-attr]
                    if pin_window_counts is not None:
                        rem = pin_window_counts.get(h_pin, 0) - 1
                        if rem > 0:
                            pin_window_counts[h_pin] = rem
                        else:
                            pin_window_counts.pop(h_pin, None)

    def __iter__(self) -> Iterator[TokenBatch | list[str] | LuneString]:
        rank, world_size = resolve_distributed_context(self._explicit_rank, self._explicit_world_size)
        if (rank, world_size) != (self.rank, self.world_size):
            self.rank, self.world_size = rank, world_size
            self._configure_checkpoint_paths(rank, world_size)

        window_seen: set[int] = set()
        pin_window_counts: dict[int, int] = {}
        if self.prefetch_batches <= 0:
            for payload, refs, n_toks, skipped, dedup_items, pin_items, straddle, src_state, pack_state in self._iter_staged_batches(
                rank, world_size, window_seen=window_seen, pin_window_counts=pin_window_counts
            ):
                self._finalize_yielded_batch(
                    refs,
                    n_toks,
                    skipped,
                    dedup_items,
                    window_seen=window_seen,
                    concat_straddle=straddle,
                    source_state=src_state,
                    packer_state=pack_state,
                    pin_items=pin_items,
                    pin_window_counts=pin_window_counts,
                )
                yield payload
            return

        from ._loader_ops import run_prefetched_batches

        yield from run_prefetched_batches(
            self,
            lambda stop_event: self._iter_staged_batches(
                rank, world_size, stop_event=stop_event, window_seen=window_seen, pin_window_counts=pin_window_counts
            ),
            window_seen,
            pin_window_counts,
        )

    def commit(self) -> None:
        """Atomically and idempotently commit consumed document and token boundaries."""
        with self._lock:
            if self._emitted_batches <= self._committed_batches:
                return
            next_cursors, above = self._compute_exact_cursors()
            self._committed_cursors = next_cursors
            self._committed_above = {k: set(v) for k, v in above.items()}
            for name in self._emitted_by_source:
                self._emitted_by_source[name].clear()
            self._committed_batches = self._emitted_batches
            self._committed_tokens = self._emitted_tokens
            self._committed_concat_straddle = self._emitted_concat_straddle
            self._committed_source_state = self._emitted_source_state
            self._committed_packer_state = self._emitted_packer_state

            if self.deduplicator is not None:
                self.deduplicator.commit_up_to(batch_id=self._committed_batches)

            if self._state_json_path is not None:
                # Keep binary .dedup WAL O(delta) on disk instead of dumping all hashes as JSON.
                disk_state = self._build_state_dict(include_dedup_hashes=self._wal_path is None)
                atomic_write_json(self._state_json_path, disk_state)

    def _build_state_dict(self, *, include_dedup_hashes: bool = True) -> dict[str, Any]:
        return {
            "version": 2,
            "epoch": self._epoch,
            "rank": self.rank,
            "world_size": self.world_size,
            "committed_batches": self._committed_batches,
            "committed_tokens": self._committed_tokens,
            "dedup_count": self.deduplicator.count if self.deduplicator is not None else 0,
            "cursors": dict(self._committed_cursors),
            "emitted_above": {k: sorted(v) for k, v in self._committed_above.items()},
            "concat_straddle": list(self._committed_concat_straddle) if self._committed_concat_straddle is not None else None,
            "source_state": self._committed_source_state,
            "packer_state": self._committed_packer_state,
            "dedup": self.deduplicator.state_dict() if (include_dedup_hashes and self.deduplicator is not None) else None,
        }

    def state_dict(self) -> dict[str, Any]:
        """Return PyTorch `Stateful` / DCP-compatible checkpoint state."""
        with self._lock:
            return self._build_state_dict(include_dedup_hashes=True)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore exact resume state from `state_dict()`."""
        with self._lock:
            self._epoch = int(state.get("epoch", 0))
            self._committed_batches = self._emitted_batches = int(state.get("committed_batches", 0))
            self._committed_tokens = self._emitted_tokens = int(state.get("committed_tokens", 0))
            cursors, above = state.get("cursors") or {}, state.get("emitted_above") or {}
            self._committed_cursors = {name: int(cursors.get(name, 0)) for name, _, _ in self._sources}
            self._committed_above = {name: {int(x) for x in above.get(name, ())} for name, _, _ in self._sources}
            cs = state.get("concat_straddle")
            self._committed_concat_straddle = (str(cs[0]), int(cs[1]), int(cs[2])) if isinstance(cs, (list, tuple)) and len(cs) == 3 else None
            self._emitted_concat_straddle = self._committed_concat_straddle
            self._committed_source_state = state.get("source_state") if isinstance(state.get("source_state"), dict) else None
            self._emitted_source_state = self._committed_source_state
            self._committed_packer_state = state.get("packer_state") if isinstance(state.get("packer_state"), dict) else None
            self._emitted_packer_state = self._committed_packer_state
            self._emitted_by_source = {name: set() for name, _, _ in self._sources}
            self._read_cursors = dict(self._committed_cursors)
            if self.deduplicator is not None and state.get("dedup") is not None:
                self.deduplicator.load_state_dict(state["dedup"])

    def reset(self) -> None:
        """Reset stream cursors so the pipeline can be iterated for a fresh epoch."""
        with self._lock:
            self._closed = False
            self._committed_cursors = {name: 0 for name, _, _ in self._sources}
            self._committed_above = {name: set() for name, _, _ in self._sources}
            self._committed_concat_straddle = self._emitted_concat_straddle = None
            self._committed_source_state = self._emitted_source_state = None
            self._committed_packer_state = self._emitted_packer_state = None
            self._emitted_by_source = {name: set() for name, _, _ in self._sources}
            self._read_cursors = {name: 0 for name, _, _ in self._sources}

    def set_epoch(self, epoch: int) -> None:
        """Advance to a new epoch (updates deterministic shuffle/mix seed and resets cursors)."""
        with self._lock:
            self._epoch = int(epoch)
            self.reset()

    def as_collate_fn(self) -> Callable[[list[Any]], Any]:
        """Export this pipeline's curation stages as a PyTorch `DataLoader` `collate_fn`."""
        return create_resumable_collate(
            cleaner=self.cleaner,
            quality_filter=self.quality_filter,
            deduplicator=self.deduplicator,
            minhash=self.minhash,
            masker=self.masker,
            filter_fn=self.filter_fn,
            tokenizer=self.tokenizer,
            text_key=self.text_key,
            max_length=self.seq_len if self.tokenizer is not None else None,
            return_lune_string=self.return_lune_string,
        )

    def close(self) -> None:
        self._closed = True

    def __enter__(self) -> DataPipeline:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


__all__ = ["DataPipeline"]
