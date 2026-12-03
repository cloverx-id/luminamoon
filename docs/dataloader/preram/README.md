# StringTensor, Sequence Packing & Streaming Pipelines

[`data/src/string_tensor.rs`](https://github.com/cloverx-id/luminamoon/blob/main/data/src/string_tensor.rs) and the pipeline modules under `python/luminamoon/data/` (`loader.py`, `_sources.py`, `packing.py`, `pin_hash.py`, `collate.py`, `pipeline.py`, `ring_buffer.py`) provide CPU/GPU string layouts, document-isolated sequence packing, and resumable streaming pipelines.

---

## 1. Dual-Layout `StringTensor` (`src/string_tensor.rs`)

`StringTensor` bridges CPU string processing, Apache Arrow C-Data Interface export, and flat GPU tensor buffers:

### 1.1 CPU Layout: 16-Byte Arrow `Utf8View`-Aligned `StringView16`
```rust
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StringView16 {
    len: u32,
    data: [u8; 12],
}
```

- **Inlined Strings ($\text{len} \le 12$ bytes)**: Stored completely inside the 16-byte struct (`data[0..len]`) without heap pointer dereferences.
- **Pool-Referenced Strings ($\text{len} > 12$ bytes)**: Stores the first 4 bytes in `data[0..4]` (enabling single-register 32-bit prefix rejection in `filter_by_prefix` and `fast_eq`), alongside a 4-byte `buffer_id` in `data[4..8]` and a 4-byte `offset` in `data[8..12]` matching Arrow `Utf8View` layout.

### 1.2 Arrow PyCapsule & GPU Contiguous Layout
- `__arrow_c_array__()` exports the `Utf8View` array via Apache Arrow C-Data Interface PyCapsules (`to_arrow()`, `to_polars()`).
- `to_gpu_buffers()` emits raw `(offsets_bytes, payload_bytes)` for the contiguous `uint32` offset array `[0, off_1, ..., off_N]` of length $N + 1$ and flat `uint8` UTF-8 byte buffer (`to_numpy_gpu()` returns NumPy `uint32`/`uint8` arrays; `to_torch_gpu(device="cpu")` returns PyTorch `int32` offsets and `uint8` payload tensors).

---

## 2. Streaming Pipelines, Sequence Packing & Token Buffering

1. **`DataPipeline`, `SequencePacker`, and `TokenBatch` (`loader.py`, `packing.py`)**:
    - Primary v2.0 entrypoint supporting multi-source mixing, rank/worker sharding, document curation (`quality="pretraining"` or `"fineweb"`), document-isolated packing (`"best_fit"`, `"concat"`, `"pad"`, and lane-locked `"continue"` with `overlap`, `position_mode`, `cont_token_id`, `carry_boundary_label`, and per-token `loss_mask`), resumable `.state.json` + $O(\Delta)$ `.dedup` WAL checkpointing (`commit()`), and multi-epoch iteration (`reset()`, `set_epoch()`).
    - **Background Prefetching**: Set `prefetch_batches > 0` to overlap curation, tokenization, and packing with training; cursor and exact-dedup staging wait until each batch is yielded to the consumer.
    - `TokenBatch` provides `input_ids`, `labels`, `doc_ids`, `position_ids`, `cu_seqlens`, `attention_mask`, `is_continuation` (for `mode="continue"`), `labels_shifted`, `causal_doc_mask()` (preventing cross-document attention leakage), `as_xy()`, `as_hf_inputs()`, and `.to(device)`.
    - **Causal Label Convention**: `TokenBatch.labels` is pre-shifted by 1 token by default (`shift_labels=True`) for direct use with `LinearCrossEntropy(hidden, batch.labels)`. Pass `shift_labels=False` or call `batch.as_hf_inputs()` for Hugging Face `AutoModelForCausalLM` models that shift labels internally, and use `verify_causal_label_alignment(input_ids, labels)` as a step-0 check for label-shift mismatches or accidental double-shifting.
    - **Hash-Pinned Streaming Splits (`pin_hash.py`)**: `HashPinFilter` records (`mode="record"`) and replays (`HashPinFilter.load(...)`) 16-byte-per-document 128-bit manifests (`LMPN`, using `XXH3-128` via the Rust extension or `BLAKE2b-128` in pure-Python fallback) via `DataPipeline(..., filter_fn=...)`, keeping validation and training splits hash-disjoint (when using `exclude_path` or `exclude_hashes`) and reproducible across runs without storing preprocessed memmaps on disk.
    - Long documents split across multiple chunks only record `source_refs` on their final chunk (`is_final=True`), preventing tail loss on `commit()` + resume.
2. **`ResumablePipeline` (`pipeline.py`)**:
    - Low-level streaming text pipeline with `StateTracker` 256-byte `LMDL v2` Ping-Pong coordinate tracking, background thread prefetching (`prefetch_batches > 0`), and `state_dict()` / `load_state_dict()`.
3. **`create_resumable_collate` (`collate.py`)**:
    - Generates a `collate_fn` for `torch.utils.data.DataLoader` supporting `FusedPipeline`, modular curation stages, optional custom `filter_fn`, tokenization, or `StringTensor` output.
4. **`TokenRingBuffer` (`ring_buffer.py`)**:
    - Thread-safe circular token buffer in host RAM supporting `push`, `pop_tokens`, `next_batch`, `pop_batch`, `wait_for_prefill`, and double-buffered pinned host memory (`pin_memory=True`) for streaming `(input_ids, labels)` batches.
    - **Compact Storage & Batched Tokenization**: Pass `token_dtype="int32"` (default `"int64"`) to halve host RAM usage and host-to-device transfer volume, paired with `tokenizer_batch_size=256` for batched background tokenization:

```python
from luminamoon.data import TokenRingBuffer

ring = TokenRingBuffer(
    source=text_stream, tokenizer=tok, batch_size=8, seq_len=1024,
    token_dtype="int32", tokenizer_batch_size=256, pin_memory=True, device="cuda",
)
```
