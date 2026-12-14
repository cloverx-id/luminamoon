# Practical Training & Data Recipes

Copy-ready usage patterns for common training workflows in **Loomy 2 (`luminamoon` v2.1.1)**: skipping already-trained tokens on resume, preventing duplicate training across runs, masking prompt/padding tokens in SFT loss, long-context chunk continuation, and end-to-end training loops.

---

## 1. Skip Already-Trained Tokens on Crash or Resume

When a training run stops mid-epoch, you do not want to re-train on tokens already processed before the last saved step. `DataPipeline` tracks committed source cursors, out-of-order Best-Fit packed document indices, and deduplication WAL counts so resuming skips every committed batch automatically.

### 1.1 Disk-Backed Resume (`checkpoint=...` + `pipe.commit()`)

Pass a `checkpoint` directory or stem to `DataPipeline` and call `pipe.commit()` immediately after writing your model/optimizer checkpoint. On restart, passing the same `checkpoint` path loads the saved `.state.json` (and truncates any uncommitted `.dedup` WAL entries) automatically:

```python
import torch
from luminamoon import LuminaV
from luminamoon.data import DataPipeline

pipe = DataPipeline(
    corpus_iter,
    tokenizer=tokenizer,
    batch_size=4,
    seq_len=2048,
    packing="best_fit",
    quality="fineweb",
    dedup="exact",
    checkpoint="./ckpt/data_stream",
)

opt = LuminaV(model.parameters(), lr=3e-4, buffer="t2", cautious_weight_decay=True)

for step, batch in enumerate(pipe, start=1):
    batch = batch.to(device, non_blocking=True)
    loss = compute_loss(model, batch)
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)

    if step % 500 == 0:
        torch.save(
            {"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step},
            "./ckpt/train.pt",
        )
        # Flush stream coordinates and dedup WAL only after weights are saved.
        pipe.commit()
```

- Under `torchrun` (`world_size > 1`), `DataPipeline` resolves `rank` and `world_size` automatically and writes per-rank files (`./ckpt/data_stream/rank_0.state.json`, `rank_1.state.json`, ...).
- If a crash occurs at step 740, restarting from `./ckpt/train.pt` and `./ckpt/data_stream` resumes right after step 500 without repeating steps `1..500` and without dropping steps `501..740`.

### 1.2 Single-File Checkpoint (`pipe.state_dict()` / `load_state_dict()`)

If you prefer keeping model, optimizer, and stream cursor state in one `.pt` archive (with no sidecar `.state.json` files):

```python
import torch
from luminamoon.data import DataPipeline

pipe = DataPipeline(corpus_iter, tokenizer=tokenizer, batch_size=4, seq_len=2048)

# Resume before starting iteration
ckpt = torch.load("./ckpt/full.pt", map_location="cpu", weights_only=True)
model.load_state_dict(ckpt["model"])
opt.load_state_dict(ckpt["optimizer"])
pipe.load_state_dict(ckpt["data"])

for step, batch in enumerate(pipe, start=ckpt["step"] + 1):
    ...
    if step % 500 == 0:
        pipe.commit()
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "data": pipe.state_dict(),
                "step": step,
            },
            "./ckpt/full.pt",
        )
```

### 1.3 Direct Disk Streaming with `StateTracker` (JSONL `seek(byte_offset)` & Parquet)

When streaming multi-gigabyte JSONL or Parquet files directly from disk without scanning from byte 0 on restart, use `StateTracker` from `luminamoon.data.checkpoint`. It stores a 256-byte dual-slot Ping-Pong CRC32 checkpoint (`LMDL v2`) tracking `shard_id`, `byte_offset`, `row_group_idx`, `row_offset_in_page`, `global_row_idx`, `committed_batch_id`, and `consumed_tokens`:

```python
import json
from pathlib import Path
from luminamoon.data.checkpoint import StateTracker

shards = sorted(Path("./data/jsonl").glob("shard_*.jsonl"))
tracker = StateTracker("./ckpt/jsonl_stream.meta")

coord = tracker.read()
step = tracker.committed_batch_id
row_idx = coord.global_row_idx
total_tokens = tracker.consumed_tokens

for shard_idx in range(coord.shard_id, len(shards)):
    start_byte = coord.byte_offset if shard_idx == coord.shard_id else 0

    with shards[shard_idx].open("rb") as f:
        # Jump in O(1) directly to the last committed byte offset on disk.
        f.seek(start_byte)
        while True:
            raw_line = f.readline()
            if not raw_line:
                break
            if not raw_line.strip():
                continue
            next_byte = f.tell()
            row_idx += 1
            step += 1

            record = json.loads(raw_line.decode("utf-8"))
            tokens = tokenizer.encode(record["text"])
            next_total_tokens = total_tokens + len(tokens)

            # Stage coordinates in RAM before stepping; roll back on failure so no record is lost.
            tracker.update(
                shard_id=shard_idx,
                byte_offset=next_byte,
                global_row_idx=row_idx,
                batch_id=step,
            )
            try:
                train_one_step(tokens)
            except BaseException:
                tracker.rollback(step)
                raise

            # Update consumed_tokens only after the step succeeds, then commit atomically.
            total_tokens = next_total_tokens
            tracker.consumed_tokens = total_tokens
            tracker.commit(step)
```

- For Apache Parquet shards, store `(shard_id, row_group_idx, row_offset_in_page)` in `tracker.update(...)` and seek directly via `pyarrow.parquet.ParquetFile(path).read_row_group(coord.row_group_idx)`.
- Because `StateTracker.commit()` writes to alternating Slot A / Slot B with CRC32 checksums, an abrupt power loss or `SIGKILL` during a write falls back to the previous valid slot without corrupting the checkpoint.

### 1.4 Pre-Tokenized `np.memmap` Shards & Step/Token-Budget Resume (with `grad_accum`)

For pre-tokenized binary shards (`.bin` of `uint16` or `uint32` token IDs), map shards directly from disk with `np.memmap(..., mode="r")` and compute the resume cursor from `tracker.consumed_tokens` so interrupting mid-step (for example at micro-step 3 of `grad_accum=8`) or changing batch geometry never drops tokens or breaks gradient accumulation:

```python
import numpy as np
import torch
from pathlib import Path
from luminamoon.data.checkpoint import StateTracker

# Pre-tokenized uint16 shards on disk (zero full-file RAM load)
shard_paths = sorted(Path("./data/tokens").glob("train_*.bin"))
memmaps = [np.memmap(p, dtype=np.uint16, mode="r") for p in shard_paths]
shard_lengths = [len(mm) for mm in memmaps]
total_corpus_tokens = sum(shard_lengths)

batch_size = 4
seq_len = 2048
grad_accum = 8
rank, world_size = 0, 1  # Replace with dist.get_rank() / dist.get_world_size() under DDP/FSDP

tokens_per_micro = batch_size * seq_len
tokens_per_step = world_size * grad_accum * tokens_per_micro

# Under DDP/FSDP, open and commit the checkpoint on rank 0 and broadcast start_token.
tracker = StateTracker("./ckpt/memmap.meta") if rank == 0 else None
start_token = tracker.consumed_tokens if rank == 0 else 0
committed_batch_base = tracker.committed_batch_id if rank == 0 else 0
remaining_steps = max(0, (total_corpus_tokens - start_token - 1) // tokens_per_step)


def slice_memmap_batch(token_start: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Read (batch_size * seq_len + 1) contiguous tokens across shard boundaries."""
    need = tokens_per_micro + 1
    buf = np.empty(need, dtype=np.int64)
    filled = 0
    pos = token_start
    shard_idx = 0
    while shard_idx < len(shard_lengths) and pos >= shard_lengths[shard_idx]:
        pos -= shard_lengths[shard_idx]
        shard_idx += 1

    while filled < need and shard_idx < len(memmaps):
        take = min(need - filled, shard_lengths[shard_idx] - pos)
        buf[filled : filled + take] = memmaps[shard_idx][pos : pos + take]
        filled += take
        pos = 0
        shard_idx += 1

    assert filled == need, f"Unexpected shard EOF at token offset {token_start}"
    arr = torch.from_numpy(buf)
    return arr[:-1].view(batch_size, seq_len), arr[1:].view(batch_size, seq_len)


for local_step in range(1, remaining_steps + 1):
    step = committed_batch_base + local_step
    step_base = start_token + (local_step - 1) * tokens_per_step + rank * grad_accum * tokens_per_micro
    opt.zero_grad(set_to_none=True)

    try:
        for micro in range(grad_accum):
            micro_start = step_base + micro * tokens_per_micro
            x, y = slice_memmap_batch(micro_start)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            loss = compute_loss(model, x, y) / grad_accum
            loss.backward()

        opt.step()
    except BaseException:
        # Uncommitted micro-steps are discarded; restarting replays this step.
        if tracker is not None:
            tracker.rollback_all()
        raise

    global_token_cursor = start_token + local_step * tokens_per_step
    if tracker is not None:
        # Compute current shard_id and byte_offset for inspection or external tooling
        rem, cur_shard = global_token_cursor, 0
        while cur_shard + 1 < len(shard_lengths) and rem >= shard_lengths[cur_shard]:
            rem -= shard_lengths[cur_shard]
            cur_shard += 1

        tracker.update(
            shard_id=cur_shard,
            byte_offset=rem * np.dtype(np.uint16).itemsize,
            global_row_idx=step,
            batch_id=step,
        )
        tracker.consumed_tokens = global_token_cursor

        if step % 100 == 0:
            torch.save(
                {"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step},
                "./ckpt/memmap_train.pt",
            )
            # Commit only after model and optimizer weights are saved on disk.
            tracker.commit_up_to(step)
```

- Because `tracker.commit_up_to(step)` runs only after `torch.save(...)`, stopping at step 237 (or mid-accumulation at micro-step 3 of 8) always restarts from `start_token = 200 * tokens_per_step`, jumping directly to that token index in $O(1)$ without re-training steps `1..200` and without losing steps `201..237`. Resuming from `tracker.consumed_tokens` also preserves alignment if you change `batch_size`, `grad_accum`, or `world_size` between runs.

---

## 2. Skip Seen Documents Across Runs or Splits (`HashPinFilter` & `StreamDeduplicator`)

When running multi-stage pretraining or creating a hash-disjoint validation split from a streaming corpus, `HashPinFilter` records 128-bit hashes (`XXH3-128` in Rust, 16 bytes per document) into a compact `.lmpn` manifest so later runs can either **exclude** every seen document or **replay** the same document subset.

### 2.1 Record Seen Training Documents, Then Exclude Them in Run 2 or Eval

```python
from luminamoon.data import DataPipeline, HashPinFilter

# Stage 1: record hashes of trained documents
train_pin = HashPinFilter(mode="record", max_docs=50_000, path="./manifests/stage1.lmpn")
stage1_pipe = DataPipeline(
    corpus_iter,
    tokenizer=tokenizer,
    batch_size=8,
    seq_len=2048,
    filter_fn=train_pin,
)
for batch in stage1_pipe:
    train_step(batch)
    if train_pin.is_complete:
        break
train_pin.save()

# Stage 2 (or validation split): skip every document seen in Stage 1
stage2_pin = HashPinFilter(
    mode="record",
    max_docs=50_000,
    exclude_path="./manifests/stage1.lmpn",
    path="./manifests/stage2.lmpn",
)
stage2_pipe = DataPipeline(
    corpus_iter,
    tokenizer=tokenizer,
    batch_size=8,
    seq_len=2048,
    filter_fn=stage2_pin,
)
for batch in stage2_pipe:
    train_step(batch)
    if stage2_pin.is_complete:
        break
stage2_pin.save()
```

- When recording from an unbounded streaming iterator, wrap `corpus_iter` with an upper bound (for example `itertools.islice(...)`) so `SequencePacker` flushes trailing buffered documents once `max_docs` is reached instead of scanning rejected items indefinitely.

### 2.2 Replay the Same Document Set Later

```python
from luminamoon.data import DataPipeline, HashPinFilter

eval_replay = HashPinFilter.load("./manifests/stage2.lmpn")
eval_pipe = DataPipeline(
    corpus_iter,
    tokenizer=tokenizer,
    batch_size=4,
    seq_len=2048,
    filter_fn=eval_replay,
)
```

### 2.3 Transactional Deduplication with Rollback (`StreamDeduplicator`)

For custom loops that need manual batch-level commit/rollback over a write-ahead log:

```python
from luminamoon.data import StreamDeduplicator

dedup = StreamDeduplicator(wal_path="./ckpt/seen.dedup")

for batch_id, texts in enumerate(raw_batches, start=1):
    unique_texts = dedup.filter_batch(texts, batch_id=batch_id)
    try:
        process_and_train(unique_texts)
    except RuntimeError:
        # Unstage failed batch so its documents are eligible on retry.
        dedup.rollback(batch_id)
        raise
    dedup.commit(batch_id)
```

---

## 3. Skip Prompt, Tool, and Padding Tokens in Loss (SFT `loss_mask`)

For supervised fine-tuning (SFT) or tool-use conversations, the model should attend causally over system/user prompt tokens while computing cross-entropy loss **only** on assistant response tokens. `SequencePacker.add_document(..., loss_mask=...)` writes `ignore_index=-100` on masked positions and padding automatically, matching `linear_cross_entropy`:

```python
import torch
from luminamoon.data import SequencePacker, verify_causal_label_alignment
from luminamoon.nn import linear_cross_entropy

packer = SequencePacker(
    batch_size=4,
    seq_len=2048,
    mode="best_fit",
    pad_token_id=tokenizer.pad_token_id or 0,
    ignore_index=-100,
)

for sample in sft_dataset:
    prompt_ids = tokenizer.encode(sample["prompt"])
    answer_ids = tokenizer.encode(sample["response"]) + [tokenizer.eos_token_id]

    tokens = prompt_ids + answer_ids
    # False -> masked out in labels (-100); True -> included in loss.
    loss_mask = [False] * len(prompt_ids) + [True] * len(answer_ids)

    packer.add_document(tokens, loss_mask=loss_mask)

    for batch in packer.pop_ready_batches():
        batch = batch.to(device, non_blocking=True)
        # Optional sanity check on first batch
        assert verify_causal_label_alignment(batch.input_ids, batch.labels, ignore_index=-100) == "shifted"

        hidden = model(
            batch.input_ids,
            position_ids=batch.position_ids,
            doc_ids=batch.doc_ids,
        )
        loss = linear_cross_entropy(
            hidden,
            model.lm_head.weight,
            batch.labels,
            ignore_index=-100,
        )
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

# Drain remaining buffered sequences at the end of the dataset
for batch in packer.flush():
    batch = batch.to(device, non_blocking=True)
    hidden = model(batch.input_ids, position_ids=batch.position_ids, doc_ids=batch.doc_ids)
    loss = linear_cross_entropy(hidden, model.lm_head.weight, batch.labels, ignore_index=-100)
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
```

- `batch.doc_ids` (`int32 [B, S]`) isolates packed conversations inside `RaAttention(..., doc_ids=batch.doc_ids)` without allocating an `[S, S]` mask matrix. For PyTorch SDPA/FlexAttention, use `batch.causal_doc_mask()`.
- `batch.position_ids` resets at each packed conversation boundary so `QRoPE` applies document-local positions.

---

## 4. Long-Context Cross-Chunk Continuation (`packing="continue"` + `CausalMemoryTap`)

When documents exceed `seq_len`, `packing="continue"` locks long documents to the same batch lane across sequential chunks and emits a boolean `batch.is_continuation` mask (`[B]`). Pair it with `CausalMemoryTap` and detached past hidden states for truncated BPTT:

```python
import torch
from luminamoon.data import DataPipeline
from luminamoon.nn import CausalMemoryTap, linear_cross_entropy

pipe = DataPipeline(
    long_docs_iter,
    tokenizer=tokenizer,
    batch_size=4,
    seq_len=4096,
    packing="continue",
    position_mode="global",
    checkpoint="./ckpt/long_ctx",
)

batch_size = 4
max_history = 8
memory_tap = CausalMemoryTap(dim=1024, num_heads=8, attention_backend="ra").to(device)
lane_histories: list[list[torch.Tensor]] = [[] for _ in range(batch_size)]

for batch in pipe:
    batch = batch.to(device, non_blocking=True)

    # Clear history on fresh lanes where a new document starts.
    cont_flags = batch.is_continuation.tolist()
    for i, is_cont in enumerate(cont_flags):
        if not is_cont:
            lane_histories[i].clear()

    h = backbone(batch.input_ids, position_ids=batch.position_ids, doc_ids=batch.doc_ids)

    # Pack left-aligned per-lane histories so TwoTierMemory L1 slots never hold zero vectors.
    max_len = max((len(hist) for hist in lane_histories), default=0)
    if max_len > 0:
        past_chunks = torch.zeros((batch_size, max_len, h.shape[-1]), device=h.device, dtype=h.dtype)
        for i, hist in enumerate(lane_histories):
            if hist:
                stacked = torch.stack(hist, dim=0)
                past_chunks[i, : len(hist)] = stacked
                if len(hist) < max_len:
                    past_chunks[i, len(hist) :] = stacked[-1]
        h = memory_tap(h, past_chunks, is_continuation=batch.is_continuation)

    loss = linear_cross_entropy(h, lm_head.weight, batch.labels, ignore_index=-100)
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)

    # Append detached chunk summaries per lane for the next sequential chunk.
    chunk_summaries = h.detach().mean(dim=1)
    for i in range(batch_size):
        lane_histories[i].append(chunk_summaries[i])
        if len(lane_histories[i]) > max_history:
            lane_histories[i] = lane_histories[i][-max_history:]
```

---

## 5. End-to-End FSDP2, `torch.compile`, and `attach_in_backward` Loop

Combining `DataPipeline`, `LinearCrossEntropy`, `LuminaV`, PyTorch FSDP2 (`fully_shard`), and `attach_in_backward` to step parameters and free gradients layer-by-layer during the backward pass:

```python
import torch
from torch.distributed.fsdp import fully_shard
from luminamoon import LuminaV
from luminamoon.data import DataPipeline
from luminamoon.nn import LinearCrossEntropy

# Assumes torch.distributed.init_process_group(...) under torchrun.
loss_fn = LinearCrossEntropy(in_features=1024, vocab_size=50304).to(device)
fully_shard(model)
fully_shard(loss_fn)
model = torch.compile(model)

params = [*model.parameters(), *loss_fn.parameters()]

# 1-buffer Triangle mode (50% lower optimizer state memory)
opt = LuminaV(
    params,
    lr=3e-4,
    buffer="t1",
    weight_decay=0.1,
    cautious_weight_decay=True,
    master_weights="semi",
    fsdp_sync=True,
)

# Optional: step parameters during backward and clear gradients immediately.
# While attached, LuminaV disables cross-rank fsdp_sync collectives inside hooks
# to avoid asynchronous collective deadlocks; do NOT call opt.step() manually.
in_bwd = opt.attach_in_backward(clear_grad=True)

pipe = DataPipeline(
    corpus_iter,
    tokenizer=tokenizer,
    batch_size=4,
    seq_len=2048,
    packing="best_fit",
    quality="fineweb",
    dedup="exact",
    checkpoint="./ckpt/fsdp_data",
    prefetch_batches=2,
)

for step, batch in enumerate(pipe, start=1):
    batch = batch.to(device, non_blocking=True)
    hidden = model(batch.input_ids)
    loss = loss_fn(hidden, batch.labels)
    loss.backward()
    # Finalize the optimizer step counter and reset per-pass tracking.
    in_bwd.finish_step()

    if step % 250 == 0:
        pipe.commit()

in_bwd.detach()
```

- Always shard `loss_fn` with `fully_shard(loss_fn)` (or make it a submodule of `model` before `fully_shard(model)`) so its `weight` gradients reduce across ranks rather than diverging silently.
- If you want full cross-rank `fsdp_sync=True` statistics reduction every step instead of in-backward stepping, omit `opt.attach_in_backward(...)` and run the standard `loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)` loop.
- When using `LuminaV` with `bound=True` (the default), external `clip_grad_norm_` is normally unnecessary because relative update bounding limits per-step updates internally.
- When `fsdp_sync=True` is enabled on non-FSDP replicated DDP (plain tensors without `DTensor`/`FlatParameter`), `LuminaV` emits a one-time warning reminding you to keep `fsdp_sync=False` for standard DDP.

---

## 6. Multi-Source Weighted Mixing, Quality Filtering & Multi-Epoch Training

Mix heterogeneous text streams with explicit weights, Rust SIMD cleaning, FineWeb quality heuristics, PII masking, and deterministic per-epoch shuffling. Provide **re-iterable `Iterable` objects** (implementing `__iter__`) rather than bare `lambda` callables or single-use generators so `pipe.set_epoch(...)` can reopen each stream on subsequent epochs:

```python
from luminamoon.data import DataPipeline


class ParquetTextStream:
    """Re-iterable text source that reopens Parquet shards on each epoch."""

    def __init__(self, path: str) -> None:
        self.path = path

    def __iter__(self):
        return iter_parquet_texts(self.path)


sources = {
    "web": (ParquetTextStream("./data/web"), 0.65),
    "code": (ParquetTextStream("./data/code"), 0.25),
    "papers": (ParquetTextStream("./data/papers"), 0.10),
}

# For multi-epoch training over an already-deduplicated corpus, set dedup=None
# (for single-pass pretraining over raw streams, enable dedup="hybrid").
pipe = DataPipeline(
    sources,
    tokenizer=tokenizer,
    batch_size=8,
    seq_len=2048,
    packing="best_fit",
    clean=True,
    quality="fineweb",
    dedup=None,
    mask_pii=True,
    seed=42,
    shuffle_buffer=1024,
    checkpoint="./ckpt/mixed",
)

start_epoch = pipe.state_dict().get("epoch", 0)
for epoch in range(start_epoch, 3):
    # Only call set_epoch() when advancing past the restored epoch; calling
    # set_epoch(start_epoch) immediately on resume resets loaded cursors.
    if epoch > start_epoch:
        pipe.set_epoch(epoch)
    for batch in pipe:
        train_step(batch)
    pipe.commit()
```

- `pipe.set_epoch(epoch)` already calls `pipe.reset()` internally, so a separate `pipe.reset()` is not needed.
- `DataPipeline.reset()` and `set_epoch()` intentionally preserve `dedup` state (`exact` / `hybrid`) across epochs so previously seen documents stay filtered; deduplicate offline once (or run single-pass with `dedup="hybrid"`) before multi-epoch passes.
