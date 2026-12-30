# Lumina Moon Data Engine v2.1.4

Lumina Moon Data (`luminamoon.data`) provides text cleaning, SIMD normalization, heuristic quality filtering, exact and fuzzy deduplication, and crash-resilient checkpointing for Python and Rust data pipelines, including PyTorch, Hugging Face datasets, Ray, and WebDataset.

---

## 1. Modular Architecture & Responsibilities

Lumina Moon Data focuses on in-memory text processing and deterministic state tracking, integrating with existing dataset readers:

![Lumina Moon Data Engine 6-stage SIMD and zero-copy pipeline](../docs/assets/diagrams/data_engine_pipeline.svg)

---

## 2. Component Breakdown

| Module | Core Responsibility | Underlying Implementation |
| :--- | :--- | :--- |
| **`luminamoon.data.loader`**, **`packing`** | `DataPipeline`, packed `TokenBatch` (`causal_doc_mask()`, `as_xy()`, `.to()`), and `SequencePacker` (`best_fit`, `concat`, `pad`, `continue`). | `loader.py`, `_sources.py`, `packing.py` |
| **`luminamoon.data.cleaner`** | Whitespace trimming, SIMD newline normalization (`\r\n` $\rightarrow$ `\n`), byte length boundaries, and JSON path extraction. | `simd_cpu.rs`, `postprocess.rs` (Rayon parallel multi-threading, AVX-512BW, AVX2, NEON) |
| **`luminamoon.data.quality`** | Shannon Character Entropy, trigram repetition detector, and visible symbol ratio (`symbols / visible`) filtering (`QualityFilter.for_pretraining()`). | `quality.rs` (Parallel Rayon heuristic quality filter) |
| **`luminamoon.data.dedup`** | Stateful 128-bit exact hashing and deduplication with $O(\Delta)$ append-only `LMWL v2` WAL persistence (`LMWP v2` in pure-Python `BLAKE2b-128` fallback). | `dedup.rs` (`xxh3_128` + `IdentityBuildHasher` SwissTable) |
| **`luminamoon.data.minhash`** | Fuzzy near-duplicate detection via Densified One-Permutation Hashing MinHash LSH (Shrivastava, ICML 2017; Broder, 1997) and Jaccard similarity. | `minhash.rs`, `minhash_oph.rs` (Auto-tuned LSH bands + Rayon parallel `filter_batch`) |
| **`luminamoon.data.masker`** | Code-safe PII masking for emails, IPs, API keys/tokens, phones, and Luhn-validated payment cards. | `masker.py` (Compiled multi-pattern regex sanitizer) |
| **`luminamoon.data.checkpoint`** | Dual-slot atomic checkpointing (`StreamCoordinate`: `shard_id`, `row_offset_in_page`, `byte_offset`, `global_row_idx`; plus `StateTracker.consumed_tokens`). | `metadata.rs`, `coord.rs` (256-byte `LMDL v2` Ping-Pong Slot A/B CRC32) |
| **`luminamoon.data.lune_string`**, **`lune`**, **`lune_image`** | `LuneString` (Arrow `Utf8View`-aligned 16-byte `StringView16`, `__arrow_c_array__` PyCapsule, GPU offset/payload buffers; `StringTensor` deprecated alias until `2.5.0`), `LuneImage`, and seekable `.lune` containers (`LuneWriter`, `LuneReader`, `is_lune_file`). | `string_tensor.rs`, `image_tensor.rs`, `lune_*.rs` |
| **`luminamoon.data.tokenizer`**, **`unigram`** | `FastBPETokenizer` (SuperBPE + linear-time `BacktrackBpe`, `.tiktoken` & HF JSON) and `UnigramTokenizer` (Double-Array Viterbi, FFBS, SentencePiece `.model` & HF JSON). | `bpe_*.rs`, `unigram_*.rs` |
| **`luminamoon.data.packed_bytes`**, **`prefetcher`**, **`sharded`** | `PackedByteTensor` (with Triton CUDA kernels), dual-stage RAM-to-GPU `PreTensorPrefetcher`, `DistributedShardPlanner`, `RemoteRangeReader`, and `PartitionedHashDeduplicator`. | `packed_bytes.rs`, `packed_bytes_triton.py`, `prefetcher.py`, `sharded.py`, `global_dedup.py` |
| **`luminamoon.data.collate`**, **`pipeline`**, **`ring_buffer`** | PyTorch `collate_fn` factory (`create_resumable_collate`), `ResumablePipeline`, and `TokenRingBuffer` (`int64`, `int32`, `uint16`, EOD masking, `doc_ids`). | `collate.py`, `pipeline.py`, `ring_buffer.py` |
| **`luminamoon.data.serialization`** | 64-bit columnar serialization (`LargeUtf8` / `LargeBinary`) of Python dictionaries to Parquet, JSONL, or Arrow IPC bytes. | `serialize.rs` (Arrow RecordBatch & Parquet ArrowWriter with ZSTD) |

---

## 3. Quickstart & Usage

### 3.0. Streaming Pipeline (`DataPipeline`)
```python
from luminamoon.data import DataPipeline

pipe = DataPipeline(
    source=raw_dataset,
    tokenizer=my_tokenizer,
    batch_size=4,
    seq_len=2048,
    packing="best_fit",
    quality="pretraining",
    dedup="exact",
    checkpoint="./cache/train",
)

for batch in pipe:
    attn_mask = batch.causal_doc_mask()
    # Model forward / backward / optimizer.step() ...
    pipe.commit()
```

### 3.1. Text Cleaning with SIMD & Rayon
```python
from luminamoon.data import TextCleaner

cleaner = TextCleaner(
    trim_whitespace=True,
    normalize_newlines=True,      # AVX-512 / AVX2 / NEON SIMD
    min_byte_len=10,
    max_byte_len=2048,
    truncate_over_max=True,
    json_extract_key="data.text",  # Extracts dotted path in Rust
)

cleaned = cleaner.clean_batch(["  sample 1\r\n", "sample 2 "])
```

### 3.2. Quality Filtering (Shannon Entropy & Repetition Detector)
```python
from luminamoon.data import QualityFilter

qf = QualityFilter(
    min_entropy=2.5,             # Filters low-entropy noise
    max_repetition_ratio=0.35,   # Filters repetitive text loops
    max_symbol_ratio=0.30,       # Filters symbol-heavy dumps
)

if qf.is_high_quality("Sample prose text for language model training."):
    ...
```

### 3.3. Exact & Fuzzy Near-Deduplication
```python
from luminamoon.data import StreamDeduplicator, MinHashDeduplicator

# Exact dedup with WAL
dedup = StreamDeduplicator(wal_path="./cache/dataset.dedup")
unique_batch = dedup.filter_batch(cleaned)
dedup.commit()

# Fuzzy near-dedup (> 85% similarity)
fuzzy = MinHashDeduplicator(threshold=0.85)
if fuzzy.is_unique("A document with slight punctuation differences."):
    ...
```

### 3.4. PII Sanitization
```python
from luminamoon.data import PIIMasker

masker = PIIMasker(mask_emails=True, mask_ips=True, mask_api_keys=True)
safe_text = masker.mask("Contact support@example.com with key Bearer sk-1234567890abcdef1234567890abcdef")
# Result: "Contact [EMAIL] with key [API_KEY]"
```

### 3.5. Dual-Layout `LuneString` (CPU StringView & GPU Buffers)
```python
from luminamoon.data import LuneString

# 1. CPU Layout (Umbra / DuckDB / Arrow Utf8View)
# Strings <= 12 bytes are stored inline in a 16-byte struct
st = LuneString(["short", "this is a longer sample exceeding 12 bytes", "pref_sample"])
print(st.is_inlined_mask())  # [True, False, True]

# 4-byte inline prefix and length filtering
filtered = st.filter_by_prefix("pref_")
hashes = st.hash_all()  # Multi-threaded XXH3-64 hashing in Rust

# 2. GPU Layout (Contiguous Offsets + Data Buffer) & Arrow PyCapsule
offsets_bytes, payload_bytes = st.to_gpu_buffers()  # Raw (bytes, bytes) for uint32 offsets and uint8 payload
off_tensor, pay_tensor = st.to_torch_gpu()          # PyTorch tensors (default device="cpu")
off_arr, pay_arr = st.to_numpy_gpu()                # NumPy uint32 / uint8 arrays
arrow_array = st.to_arrow()                         # Apache Arrow array via __arrow_c_array__
polars_series = st.to_polars()                      # Polars Series (pip install "luminamoon[data]")
```

### 3.6. Fused Single-Pass Pipeline
```python
from luminamoon.data import FusedPipeline, StreamDeduplicator

pipeline = FusedPipeline(
    trim_whitespace=True,
    normalize_newlines=True,
    min_chars=15,
    min_entropy=2.0,
    deduplicator=StreamDeduplicator(),
    commit_dedup=True,
)

# Process a batch in a single multi-threaded Rayon pass
lune_str = pipeline(raw_records)
```

### 3.7. PyTorch Collate & Async Prefetch Pipeline
```python
from torch.utils.data import DataLoader
from luminamoon.data import create_resumable_collate, ResumablePipeline, FusedPipeline

# 1. As PyTorch collate_fn
collate_fn = create_resumable_collate(
    fused_pipeline=FusedPipeline(),
    return_lune_string=True,
    tokenizer=my_tokenizer,
    max_length=512,
)
loader = DataLoader(raw_dataset, batch_size=64, collate_fn=collate_fn)

# 2. Or as batch ResumablePipeline with background prefetcher
resumable_pipe = ResumablePipeline(
    source=raw_dataset,
    fused_pipeline=FusedPipeline(),
    batch_size=64,
    prefetch_batches=4,  # Background prefetch worker for processed batches
    return_lune_string=True,
)
for batch in resumable_pipe:
    ...
```

### 3.8. `.lune` Containers, `LuneImage`, Tokenizers & Distributed Prefetching
```python
import numpy as np
from luminamoon.data import (
    DistributedShardPlanner,
    FastBPETokenizer,
    LuneImage,
    LuneReader,
    LuneString,
    LuneWriter,
    PackedByteTensor,
    PreTensorPrefetcher,
    ShardDescriptor,
    UnigramTokenizer,
)

# 1. Seekable .lune container (text, tokens, images, raw RGB, or multimodal)
ls = LuneString.from_list(["sample document one", "sample document two"])
with LuneWriter("corpus.lune", modality="text", codec="lz4") as writer:
    writer.write_text_block(ls)
reader = LuneReader.open("corpus.lune")
restored = reader.read_text_block(0)

# 2. Contiguous RGB image batch (LuneImage) and device-ready PackedByteTensor
images = LuneImage.from_numpy(np.zeros((4, 64, 64, 3), dtype=np.uint8))
pbt = PackedByteTensor.from_lune_string(ls)

# 3. Rust/Python tokenizers operating directly over LuneString
bpe = FastBPETokenizer.train(ls, vocab_size=512, min_frequency=1)
flat_ids, offsets = bpe.encode_batch_to_numpy(ls)
uni = UnigramTokenizer.train(ls, vocab_size=300)

# 4. Distributed shard planning & dual-stage RAM-to-GPU prefetcher
planner = DistributedShardPlanner([ShardDescriptor(uri="corpus.lune", num_blocks=1, total_rows=2)], rank=0, world_size=1)
prefetcher = PreTensorPrefetcher(iter([{"tokens": flat_ids}]), device="cpu", prefetch_ram=2, prefetch_gpu=1)
```

---

## 4. Verification & Testing

Run Rust tests:

```bash
cargo test -p luminamoon-dataloader
```

Run Python tests:

```bash
pytest -q tests/test_data_core.py tests/test_data_pipeline.py
```

---

## 5. Version Inspection

Query the installed package version:

```python
import luminamoon as lm

print(lm.get_version())
```

> **Note**: Lumina Moon Data uses a Rust SIMD engine. Package releases follow `luminamoon.__version__`.
