use std::path::PathBuf;

use luminav_triton_aot::{
    AotManifest, TritonAotError, c_api::luminav_triton_step_f32_ex, sha256::constant_time_eq_hex,
    sha256::sha256_hex, verify_artifact_sha256,
};

#[test]
fn test_sha256_nist_vectors() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
    assert!(constant_time_eq_hex("AABBcc", "aabbcc"));
    assert!(!constant_time_eq_hex("aabbcc", "aabbcd"));
}

#[test]
fn test_verify_artifact_sha256_fails_closed() {
    let payload = b"abc";
    let good = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

    assert!(verify_artifact_sha256("k.cubin", payload, Some(good)).is_ok());

    for missing in [None, Some(""), Some("   ")] {
        let err = verify_artifact_sha256("k.cubin", payload, missing)
            .expect_err("missing or empty digest must fail closed");
        assert!(matches!(
            err,
            TritonAotError::ArtifactChecksumMissing { .. }
        ));
        assert!(!err.is_fallback_eligible());
    }

    let bad = "0000000000000000000000000000000000000000000000000000000000000000";
    let err = verify_artifact_sha256("k.cubin", payload, Some(bad))
        .expect_err("mismatched digest must be rejected");
    assert!(matches!(
        err,
        TritonAotError::ArtifactChecksumMismatch { .. }
    ));
    assert!(!err.is_fallback_eligible());

    let mut forged_stub = vec![0u8; 64];
    forged_stub.extend_from_slice(b"// LUMINAV_TRITON_AOT_CUBIN");
    let stub_err = verify_artifact_sha256("k.cubin", &forged_stub, Some(good))
        .expect_err("forged stub buffer must fail checksum verification");
    assert!(matches!(
        stub_err,
        TritonAotError::ArtifactChecksumMismatch { .. }
    ));
}

#[test]
fn test_embedded_manifest_sha256_matches_all_182_binaries() {
    let manifest = AotManifest::load_embedded().expect("embedded manifest should parse");
    let crate_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut verified = 0usize;
    for kernel in &manifest.kernels {
        for cfg in kernel.targets.values() {
            let expected = cfg
                .sha256
                .as_deref()
                .expect("every manifest target must carry a sha256 digest");
            assert_eq!(expected.len(), 64);
            let bytes = std::fs::read(crate_root.join(&cfg.binary_path))
                .expect("manifest artifact should exist on disk");
            let actual = sha256_hex(&bytes);
            assert!(
                constant_time_eq_hex(&actual, expected),
                "sha256 mismatch for {}",
                cfg.binary_path
            );
            verified += 1;
        }
    }
    assert_eq!(verified, 182);
}

#[test]
fn test_c_api_rejects_aliased_and_overflow_buffers() {
    // Use a non-null sentinel pointer for `engine` because aliasing and size checks must
    // reject before dereferencing `engine`.
    let fake_engine = std::ptr::dangling_mut::<luminav_triton_aot::TritonAotEngine>();
    let mut buf = [1.0_f32; 16];
    let grad = [0.5_f32; 16];
    let mut scratch = [0.0_f32; 6];

    // param aliases exp_avg
    let rc_alias = unsafe {
        luminav_triton_step_f32_ex(
            fake_engine,
            buf.as_mut_ptr(),
            grad.as_ptr(),
            buf.as_mut_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            scratch.as_mut_ptr(),
            16,
            1e-3,
            0.9,
            0.999,
            1e-8,
            0.0,
            0.8,
            0.3,
            1,
            0,
            0,
            0.05,
            1,
            42,
            0,
            1,
        )
    };
    assert_eq!(rc_alias, -1);

    // num_elements * 4 overflows usize
    let mut exp_avg = [0.0_f32; 16];
    let rc_overflow = unsafe {
        luminav_triton_step_f32_ex(
            fake_engine,
            buf.as_mut_ptr(),
            grad.as_ptr(),
            exp_avg.as_mut_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            scratch.as_mut_ptr(),
            usize::MAX,
            1e-3,
            0.9,
            0.999,
            1e-8,
            0.0,
            0.8,
            0.3,
            1,
            0,
            0,
            0.05,
            1,
            42,
            0,
            1,
        )
    };
    assert_eq!(rc_overflow, -1);
}
