from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading

import pytest

from luminamoon.data import (
    DistributedShardPlanner,
    FeistelPermuter,
    PartitionedHashDeduplicator,
    RemoteRangeReader,
    ShardDescriptor,
)


@pytest.mark.parametrize("size", [1, 2, 3, 7, 16, 99, 1000, 4099])
def test_feistel_permuter_bijection(size: int) -> None:
    p0 = FeistelPermuter(size=size, seed=12345, epoch=0)
    mapped = [p0.permute(i) for i in range(size)]
    assert len(set(mapped)) == size
    assert min(mapped) == 0
    assert max(mapped) == size - 1

    if size >= 16:
        p1 = FeistelPermuter(size=size, seed=12345, epoch=1)
        mapped1 = [p1.permute(i) for i in range(size)]
        assert len(set(mapped1)) == size
        assert mapped != mapped1


def test_distributed_shard_planner_disjoint_and_resumable() -> None:
    shards = [ShardDescriptor(uri=f"s3://bucket/shard_{i:03d}.st", num_blocks=17 + (i % 5)) for i in range(12)]
    total_blocks = sum(s.num_blocks for s in shards)

    seen_global: list[tuple[int, int]] = []
    for rank in range(8):
        for worker in range(4):
            planner = DistributedShardPlanner(
                shards,
                rank=rank,
                world_size=8,
                worker_id=worker,
                num_workers=4,
                seed=77,
                epoch=2,
                shuffle=True,
                drop_last=False,
            )
            items = [(s_idx, b_idx) for _, s_idx, b_idx in planner.remaining_blocks()]
            seen_global.extend(items)

    assert len(seen_global) == total_blocks
    assert len(set(seen_global)) == total_blocks

    # Mid-epoch crash and resume check
    p_full = DistributedShardPlanner(shards, rank=3, world_size=8, worker_id=1, num_workers=4, seed=77, epoch=2)
    expected = [(s_idx, b_idx) for _, s_idx, b_idx in p_full.remaining_blocks()]

    p_run = DistributedShardPlanner(shards, rank=3, world_size=8, worker_id=1, num_workers=4, seed=77, epoch=2)
    before = []
    for _ in range(3):
        item = p_run.next_block()
        assert item is not None
        before.append((item[1], item[2]))
    ckpt = p_run.state_dict()

    p_resumed = DistributedShardPlanner(shards, rank=3, world_size=8, worker_id=1, num_workers=4, seed=0, epoch=0)
    p_resumed.load_state_dict(ckpt)
    after = [(s_idx, b_idx) for _, s_idx, b_idx in p_resumed.remaining_blocks()]
    assert before + after == expected


def test_distributed_shard_planner_drop_last_lockstep() -> None:
    shards = [ShardDescriptor(uri="shard_0.st", num_blocks=103)]
    counts = [
        DistributedShardPlanner(shards, rank=r, world_size=8, drop_last=True).num_assigned_blocks()
        for r in range(8)
    ]
    assert counts == [12] * 8


def test_remote_range_reader_local_and_http_206(tmp_path: Path) -> None:
    payload = bytes(range(256)) * 64
    local_file = tmp_path / "sample.st"
    local_file.write_bytes(payload)

    with RemoteRangeReader(str(local_file)) as rdr:
        assert rdr.read_range(100, 50) == payload[100:150]
        assert rdr.read_range(0, 0) == b""

    class _RangeHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            rng = self.headers.get("Range", "")
            assert rng.startswith("bytes=")
            start_s, end_s = rng[6:].split("-")
            start, end = int(start_s), int(end_s)
            chunk = payload[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Length", str(len(chunk)))
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(payload)}")
            self.end_headers()
            self.wfile.write(chunk)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with RemoteRangeReader(f"http://127.0.0.1:{port}/sample.st") as http_rdr:
            assert http_rdr.read_range(512, 128) == payload[512:640]
            assert http_rdr.read_range(16000, 384) == payload[16000:16384]
    finally:
        server.shutdown()
        server.server_close()


def test_partitioned_hash_deduplicator_cross_node_and_val_lockout(tmp_path: Path) -> None:
    dedup = PartitionedHashDeduplicator(num_buckets=8)
    val_hashes = [1000, 2001, 3002]

    # 4 independent cluster nodes with overlapping hashes + validation leakage attempts
    node_data = [
        [10, 20, 30, 1000, 40],
        [20, 40, 50, 2001, 60],
        [30, 60, 70, 80, 90],
        [10, 70, 3002, 100, 100],
    ]
    node_dir = tmp_path / "node_buckets"
    for node_id, hashes in enumerate(node_data):
        dedup.write_node_buckets(hashes, node_dir, node_id=node_id)

    merged_dir = tmp_path / "merged"
    all_unique: set[int] = set()
    total_val_blocked = 0
    for b_id in range(8):
        files = sorted(node_dir.glob(f"bucket_{b_id:04d}_node_*.hset"))
        stats = dedup.reduce_bucket(
            b_id,
            files,
            merged_dir / f"bucket_{b_id:04d}.hset",
            locked_validation_hashes=val_hashes,
        )
        total_val_blocked += stats.validation_blocked
        all_unique.update(dedup.load_bucket_file(merged_dir / f"bucket_{b_id:04d}.hset"))

    assert total_val_blocked == 3
    assert all_unique == {10, 20, 30, 40, 50, 60, 70, 80, 90, 100}
    for vh in val_hashes:
        assert vh not in all_unique

    mask = dedup.filter_unique_mask([10, 999, 999, 20, 888], all_unique)
    assert mask == [False, True, False, False, True]
