use std::sync::Arc;

use luminamoon_dataloader::string_tensor::StringView16;

#[test]
fn test_string_view_as_str_handles_invalid_utf8_buffers_safely() {
    let view = StringView16::new("0123456789abcdef", 0, 0);
    let invalid_buf = vec![Arc::new(vec![0xff_u8; 32])];
    assert_eq!(view.as_str(&invalid_buf), "");

    let valid_buf = vec![Arc::new(b"0123456789abcdef".to_vec())];
    assert_eq!(view.as_str(&valid_buf), "0123456789abcdef");

    let inline = StringView16::new("short_str", 0, 0);
    assert_eq!(inline.as_str(&[]), "short_str");
}
