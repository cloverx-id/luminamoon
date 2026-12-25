# StringTensor: Concept, Origins & v2.1.3 vs v2.1.4 Data Benchmarks

`StringTensor` is the Rust-backed text batch container in `luminamoon.data` ([`data/src/string_tensor.rs`](https://github.com/cloverx-id/luminamoon/blob/main/data/src/string_tensor.rs)). It stores variable-length UTF-8 strings in flat, contiguous memory so cleaning, quality filtering, deduplication, columnar export, and tensor handoff can run without repeatedly allocating Python `str` objects or holding the GIL.

This page explains what `StringTensor` is, where its design and name come from, how it works internally, and how the `v2.1.4rc1` `luminamoon.data` pipeline compares against `v2.1.3`.

---

## 1. What `StringTensor` Is (and Why It Exists)

In standard Python data pipelines, a batch of 4,000 text documents is passed around as a `list[str]`. Each element is a separate heap-allocated `PyUnicodeObject` with its own reference count, object header, and memory address. When that list crosses the Python-to-Rust boundary repeatedly across stages (cleaning, quality filtering, MinHash deduplication, serialization), the runtime pays three recurring costs:

1. **Pointer chasing**: CPU caches miss while following scattered heap pointers for every string.
2. **Repeated FFI marshalling**: Converting `list[str]` into Rust `&str` slices and reconstructing new Python `str` objects at the end of every stage consumes a large share of total wall time.
3. **GIL contention**: Building or destroying thousands of Python `str` objects requires holding the Global Interpreter Lock (on GIL-enabled CPython builds).

`StringTensor` keeps the entire batch inside Rust-managed contiguous byte pools and passes a lightweight handle between `luminamoon.data` stages. Python code can still convert to `list[str]` when needed, but multi-stage curation pipelines stay in contiguous memory end to end.

---

## 2. Where the Idea and Name Come From

`StringTensor` combines two established memory layouts from data engineering and machine learning systems:

| Inspiration | Origin Ecosystem | Role in `StringTensor` |
| :--- | :--- | :--- |
| **16-byte German-style String Views (`Utf8View` / `ByteView`)** | Umbra, DuckDB, Velox, Apache Arrow `StringViewArray`, Polars | Used for the **CPU layout** (`StringView16`). Short strings ($\le 12$ bytes) live inline inside the 16-byte descriptor; longer strings carry a 4-byte inline prefix for fast mismatch rejection without dereferencing the byte pool. |
| **Flat Jagged Buffers (`offsets` + `payload`)** | PyTorch `NestedTensor` (jagged layout), TensorFlow `tf.string` / `RaggedTensor`, cuDF `StringColumn` | Used for the **NumPy / PyTorch / GPU export layout** (`to_gpu_buffers()`, `to_numpy_gpu()`, `to_torch_gpu()`): a contiguous `uint8` UTF-8 payload paired with a `uint32` / `int32` offset array `[0, off_1, ..., off_N]`. |

### Why Name It `StringTensor`?

In mathematics and classic PyTorch usage, a *tensor* usually means a fixed-shape, rectangular grid of numbers (such as `float32[B, H, W]`), whereas text documents have variable lengths (*ragged* or *jagged* shapes). Data-frame libraries therefore call similar structures `StringArray`, `StringViewArray`, or `StringColumn`.

`luminamoon.data` uses the name **`StringTensor`** for two practical reasons:

1. **Mental model for PyTorch users**: The name signals that a text batch is stored in a flat, contiguous, tensor-style buffer designed to feed ML training loops rather than a heap-heavy Python `list[str]`.
2. **Consistency with ML batch containers**: Its `offsets + payload` view maps directly onto `torch.Tensor` (`int32` offsets + `uint8` bytes) and mirrors PyTorch's ragged/nested tensor model.

To keep expectations clear: `StringTensor` is a ragged UTF-8 byte container with Arrow `Utf8View` and contiguous buffer views, not a fixed-shape numeric tensor supporting matrix arithmetic.

---

## 3. How It Works Internally

```mermaid
flowchart TD
    In["Python list[str] / Arrow Array / GPU Buffers"] --> Build["StringTensor (Rust)"]
    subgraph MEM["Dual-Layout Storage (data/src/string_tensor.rs)"]
        Views["views: StringView16 array\n16 bytes per string"]
        Pools["buffers: contiguous UTF-8 byte pools\nup to i32::MAX bytes each"]
        Views -->|"len > 12: buffer_id + offset"| Pools
    end
    Build --> MEM
    MEM -->|"Zero-copy FFI (py.detach + Rayon)"| Stages["FusedPipeline / QualityFilter / MinHashDeduplicator"]
    MEM -->|"__arrow_c_array__ PyCapsule"| Arrow["PyArrow / Polars (Utf8View)"]
    MEM -->|"to_gpu_buffers / to_torch_gpu"| GPU["Contiguous offsets + uint8 payload"]
```

### 3.1 CPU Layout: `StringView16`

Each entry in `StringTensor` is a 16-byte `#[repr(C)]` struct binary-compatible with Apache Arrow `Utf8View`:

```rust
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StringView16 {
    len: u32,
    data: [u8; 12],
}
```

- **Short strings (`len <= 12` bytes)**: Stored completely inline in `data[0..len]`. Reading, comparing, or hashing them requires zero pointer dereferences outside the `views` array.
- **Longer strings (`len > 12` bytes)**:
  - `data[0..4]`: First 4 UTF-8 bytes stored inline as a prefix.
  - `data[4..8]`: Little-endian `u32` `buffer_id` selecting the backing byte pool.
  - `data[8..12]`: Little-endian `u32` byte `offset` inside that pool.
- **Fast prefix rejection**: Operations such as `fast_eq` and `filter_by_prefix` compare `len` and the 4-byte inline prefix in registers first, rejecting non-matching strings without touching the backing byte pool.
- **Chunked pools**: Backing buffers (`Vec<Arc<Vec<u8>>>`) are capped at `i32::MAX` bytes per pool to stay compatible with 32-bit Arrow `Utf8View` offsets.

### 3.2 Zero-Copy Interoperability

- **Apache Arrow & Polars**: `StringTensor` implements `__arrow_c_schema__()` and `__arrow_c_array__()` (the Arrow C-Data Interface PyCapsule protocol), allowing `to_arrow()` and `to_polars()` to exchange `Utf8View` arrays across the Rust-to-Python boundary without materializing Python `str` objects.
- **NumPy & PyTorch**: `to_gpu_buffers()` emits `(offsets_bytes, payload_bytes)` where `offsets` is a `uint32` array of length $N + 1$ and `payload` is a flat `uint8` UTF-8 buffer. `to_numpy_gpu()` and `to_torch_gpu(device=...)` expose those buffers directly as NumPy arrays or PyTorch tensors (`torch.int32` offsets + `torch.uint8` payload).
- **Zero-Copy Curation Stages (`v2.1.4rc1+`)**: `FusedPipeline` / `fused_process_batch`, `QualityFilter.filter_batch`, `QualityFilter.filter_flags`, and `MinHashDeduplicator.filter_batch` accept and return `StringTensor` directly while releasing the GIL (`py.detach()`) and processing in parallel with Rayon.

---

## 4. `v2.1.3` vs `v2.1.4` (`2.1.4rc1`) `luminamoon.data` Benchmarks

For users on the **`2.1` release line** evaluating **`2.1.4rc1`** (installable with `pip install --pre --upgrade luminamoon==2.1.4rc1` or `uv pip install --pre luminamoon==2.1.4rc1`), upgrading preserves all existing `luminamoon.data` API signatures and `list[str]` compatibility while adding zero-copy `StringTensor` paths and faster curation/packing kernels.

> **Internal Measurement Notice:** All throughput and latency figures below are **internal engineering measurements** collected during development verification on specific CPU test hardware (Colab Xeon 12-vCPU AVX-512 and a local 12-thread x86_64 AVX-512 workstation) using `4,000` 1 KB text documents and `512k` `int64` tokens. They are **not published or standardized public benchmarks**; actual results vary by CPU architecture, thread count, document length distribution, and pipeline configuration.

| Workload | `v2.1.3` (Before) | `v2.1.4rc1` (Colab Xeon 12-vCPU) | `v2.1.4rc1` (Local 12-thread CPU) | Speedup vs. `v2.1.3` |
| :--- | :--- | :--- | :--- | :--- |
| `fused_pipeline(StringTensor)` | — | `3,886 MB/s` | `3,125 MB/s` | Zero-copy `StringTensor` path added |
| `MinHashDeduplicator (p=128, StringTensor)` | `56–74 MB/s` | `1,014.4 MB/s` | `1,843.3 MB/s` | **~14x–25x** |
| `MinHashDeduplicator (p=64, StringTensor)` | `95–98 MB/s` | `1,449.8 MB/s` | `1,744.0 MB/s` | **~15x–18x** |
| `QualityFilter (StringTensor)` | `397–408 MB/s` | `703.6 MB/s` | `1,101–1,347 MB/s` | **~1.7x–3.3x** |
| `TokenRingBuffer` | — | — | `1,650.2 MB/s` (`206.3 Mtok/s`) | Double-buffered host ring |
| `SequencePacker (512k -> 2048)` | `207.97 ms` (`2.46 Mtok/s`) | — | `17.04 ms` (`30.05 Mtok/s` `best_fit`) / `13.78 ms` (`37.17 Mtok/s` `concat`) | **~12.2x–15.1x** |

### Why `v2.1.4rc1` Is Faster

1. **Zero-copy `StringTensor` handoff**: Eliminates repeated `list[str]` ↔ Rust FFI marshalling between `FusedPipeline` (`fused_process_batch`), `QualityFilter`, and `MinHashDeduplicator` while releasing the GIL (`py.detach()`).
2. **`MinHashDeduplicator` ($O(L \cdot P) \to O(L + P)$)**: Replaced per-shingle full permutation sweeps with Densified One-Permutation Hashing and parallel per-band LSH probing/insertion using `IdentityU64Hasher`.
3. **`QualityFilter` single-pass ASCII fusion**: Merged ASCII character statistics into one byte pass with a stack-backed streaming 64-bit trigram repetition tracker (promoting to `HashSet<u64>` only above 256 unique trigrams).
4. **`SequencePacker` NumPy + `deque` storage**: Replaced Python list front-slicing with 1D `int64`/`bool` NumPy arrays and `collections.deque`, and skipped unused `snapshot_state()` serialization inside `pop_ready_batches` and `flush`.

---

## 5. Practical Usage & When to Use `StringTensor`

```python
from luminamoon.data import MinHashDeduplicator, QualityFilter, StringTensor

docs = [
    "Lumina Moon processes contiguous UTF-8 batches in Rust.",
    "Short text",
    "Lumina Moon processes contiguous UTF-8 batches in Rust.",
]

# Build once in contiguous Rust memory
st = StringTensor.from_list(docs)

# Run Rust curation stages without round-tripping through Python list[str]
qf = QualityFilter()
clean_st = qf.filter_batch(st)

mh = MinHashDeduplicator(num_perm=128, threshold=0.8)
unique_st = mh.filter_batch(clean_st)

# Inspect or export when needed
print(len(unique_st), unique_st.total_bytes())
hashes = unique_st.hash_all()           # Parallel XXH3-64 hashes in Rust
offsets, payload = unique_st.to_torch_gpu(device="cpu")
arrow_arr = unique_st.to_arrow()        # Arrow C-Data Interface (Utf8View)
```

| Scenario | Recommended Type | Reason |
| :--- | :--- | :--- |
| Multi-stage Rust curation (`FusedPipeline` -> `QualityFilter` -> `MinHashDeduplicator`) | `StringTensor` | Eliminates repeated Python `str` allocation and FFI conversion between stages. |
| Passing batches to PyArrow, Polars, Parquet, or flat `uint8` tensor buffers | `StringTensor` | Uses Arrow PyCapsule export or contiguous `(offsets, payload)` buffers directly. |
| Small one-off batches or pure-Python string manipulation | `list[str]` | Simpler when data is already in Python and only inspected once; all `luminamoon.data` APIs keep full `list[str]` compatibility. |

---

## Related Documentation

- [05. StringTensor, Packing & Pipelines](preram/README.md)
- [Data Engine Architecture Index](README.md)
- [Software Release Changelog (`2.1.4rc1` & `2.1.3`)](../../changelogs/SOFTWARE_CHANGELOG.md)
