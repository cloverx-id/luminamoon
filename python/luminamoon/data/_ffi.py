from __future__ import annotations

from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._stubs import (
        FastBPETokenizer,
        ImageShardReader,
        LuneImage,
        LuneReader,
        LuneString,
        LuneWriter,
        MinHashDeduplicator,
        QualityFilter,
        StateTracker,
        StreamCoordinate,
        StreamDeduplicator,
        StringTensor,
        UnigramTokenizer,
        clean_batch_records,
        clean_single_record,
        dataloader_cpu_isa,
        dhash_hamming,
        dhash_image_blobs,
        filter_image_headers,
        fused_cutmix_cpu,
        fused_image_preprocess_cpu,
        fused_mixup_cpu,
        fused_pipeline_process_batch,
        fused_pipeline_process_batch_indexed,
        inspect_image_headers,
        is_lune_file,
        pack_image_shard,
        serialize_table_to_bytes,
        suggest_closest_matches,
    )
else:
    def _load_rs_module() -> Any:
        mod_name = "luminamoon.optimizer._luminamoon_optimizer_rs"
        existing = sys.modules.get(mod_name)
        if existing is not None:
            return existing

        import importlib.machinery
        import importlib.util

        # Load the native extension directly from the sibling optimizer directory so
        # importing luminamoon.data does not trigger luminamoon.optimizer/torch imports
        # and does not pick up binaries from unrelated sys.path environments.
        opt_dir = Path(__file__).resolve().parents[1] / "optimizer"
        if opt_dir.is_dir():
            suffixes = tuple(importlib.machinery.EXTENSION_SUFFIXES)
            for candidate in sorted(opt_dir.iterdir()):
                if candidate.name.startswith("_luminamoon_optimizer_rs") and candidate.name.endswith(suffixes):
                    spec = importlib.util.spec_from_file_location(mod_name, candidate)
                    if spec is not None and spec.loader is not None:
                        module = importlib.util.module_from_spec(spec)
                        sys.modules[mod_name] = module
                        try:
                            spec.loader.exec_module(module)
                        except Exception:
                            sys.modules.pop(mod_name, None)
                            raise
                        return module
        raise ImportError(f"Native extension '_luminamoon_optimizer_rs' not found in {opt_dir}")

    try:
        _rs_mod = _load_rs_module()
        StreamCoordinate = _rs_mod.StreamCoordinate
        StreamDeduplicator = _rs_mod.StreamDeduplicator
        StateTracker = _rs_mod.StateTracker
        QualityFilter = _rs_mod.QualityFilter
        MinHashDeduplicator = _rs_mod.MinHashDeduplicator
        LuneString = getattr(_rs_mod, "LuneString", _rs_mod.StringTensor)
        StringTensor = LuneString
        FastBPETokenizer = getattr(_rs_mod, "FastBPETokenizer", None)
        UnigramTokenizer = getattr(_rs_mod, "UnigramTokenizer", None)
        LuneWriter = getattr(_rs_mod, "LuneWriter", None)
        LuneReader = getattr(_rs_mod, "LuneReader", None)
        is_lune_file = getattr(_rs_mod, "is_lune_file", None)
        LuneImage = _rs_mod.LuneImage
        ImageShardReader = getattr(_rs_mod, "ImageShardReader", None)
        inspect_image_headers = _rs_mod.inspect_image_headers
        filter_image_headers = _rs_mod.filter_image_headers
        dhash_image_blobs = _rs_mod.dhash_image_blobs
        dhash_hamming = _rs_mod.dhash_hamming
        fused_image_preprocess_cpu = getattr(_rs_mod, "fused_image_preprocess_cpu", None)
        fused_mixup_cpu = getattr(_rs_mod, "fused_mixup_cpu", None)
        fused_cutmix_cpu = getattr(_rs_mod, "fused_cutmix_cpu", None)
        pack_image_shard = getattr(_rs_mod, "pack_image_shard", None)
        dataloader_cpu_isa = _rs_mod.dataloader_cpu_isa
        suggest_closest_matches = _rs_mod.suggest_closest_matches
        serialize_table_to_bytes = _rs_mod.serialize_table_to_bytes
        clean_single_record = _rs_mod.clean_single_record
        clean_batch_records = _rs_mod.clean_batch_records
        fused_pipeline_process_batch = _rs_mod.fused_pipeline_process_batch
        fused_pipeline_process_batch_indexed = _rs_mod.fused_pipeline_process_batch_indexed
    except Exception as exc:
        import logging

        logging.getLogger("luminamoon.data").warning(
            "Native Rust extension '_luminamoon_optimizer_rs' could not be loaded (%s); falling back to pure-Python data engine.",
            exc,
        )
        from .fallbacks import (
            LuneImage,
            LuneReader,
            LuneString,
            LuneWriter,
            MinHashDeduplicator,
            QualityFilter,
            StateTracker,
            StreamCoordinate,
            StreamDeduplicator,
            StringTensor,
            UnigramTokenizer,
            clean_batch_records,
            clean_single_record,
            dataloader_cpu_isa,
            dhash_hamming,
            dhash_image_blobs,
            filter_image_headers,
            fused_pipeline_process_batch,
            fused_pipeline_process_batch_indexed,
            inspect_image_headers,
            is_lune_file,
            serialize_table_to_bytes,
            suggest_closest_matches,
        )
        FastBPETokenizer = None
        fused_image_preprocess_cpu = None
        fused_mixup_cpu = None
        fused_cutmix_cpu = None
        pack_image_shard = None
        ImageShardReader = None

__all__ = [
    "FastBPETokenizer",
    "ImageShardReader",
    "LuneImage",
    "LuneReader",
    "LuneString",
    "LuneWriter",
    "MinHashDeduplicator",
    "QualityFilter",
    "StateTracker",
    "StreamCoordinate",
    "StreamDeduplicator",
    "StringTensor",
    "UnigramTokenizer",
    "clean_batch_records",
    "clean_single_record",
    "dataloader_cpu_isa",
    "dhash_hamming",
    "dhash_image_blobs",
    "filter_image_headers",
    "fused_cutmix_cpu",
    "fused_image_preprocess_cpu",
    "fused_mixup_cpu",
    "inspect_image_headers",
    "pack_image_shard",
    "fused_pipeline_process_batch",
    "fused_pipeline_process_batch_indexed",
    "is_lune_file",
    "serialize_table_to_bytes",
    "suggest_closest_matches",
]
