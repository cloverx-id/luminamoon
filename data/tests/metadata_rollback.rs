use std::fs;
use std::path::PathBuf;

use luminamoon_dataloader::coord::StreamCoordinate;
use luminamoon_dataloader::metadata::DualMetadataManager;

fn temp_test_path(name: &str, ext: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!(
        "luminamoon_it_{}_{}.{}",
        name,
        std::process::id(),
        ext
    ));
    p
}

#[test]
fn test_dual_metadata_restore_snapshot_persists_rollback_across_reopen() {
    let meta_path = temp_test_path("restore_rollback_meta", "meta");
    let _ = fs::remove_file(&meta_path);
    let _ = fs::remove_file(format!("{}.dedup", meta_path.display()));

    let c1 = StreamCoordinate {
        shard_id: 1,
        byte_offset: 128,
        row_group_idx: 0,
        page_idx: 0,
        row_offset_in_page: 4,
        global_row_idx: 4,
    };
    let c5 = StreamCoordinate {
        shard_id: 2,
        byte_offset: 2048,
        row_group_idx: 3,
        page_idx: 1,
        row_offset_in_page: 50,
        global_row_idx: 50,
    };

    {
        let mut mgr = DualMetadataManager::open(&meta_path).unwrap();
        mgr.stage_batch_in_ram(5, c5);
        mgr.commit_gpu_batch(5).unwrap();
        assert_eq!(mgr.committed_batch_id(), 5);
        assert_eq!(mgr.committed_coordinate(), c5);

        mgr.restore_snapshot(1, c1, 42).unwrap();
        assert_eq!(mgr.committed_batch_id(), 1);
        assert_eq!(mgr.committed_coordinate(), c1);
        assert_eq!(mgr.consumed_tokens(), 42);
    }

    {
        let mgr = DualMetadataManager::open(&meta_path).unwrap();
        assert_eq!(mgr.committed_batch_id(), 1);
        assert_eq!(mgr.committed_coordinate(), c1);
        assert_eq!(mgr.consumed_tokens(), 42);
    }

    let _ = fs::remove_file(&meta_path);
    let _ = fs::remove_file(format!("{}.dedup", meta_path.display()));
}
