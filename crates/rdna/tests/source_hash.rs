//! The build scripts' reading of a source file (`source_hash.rs`).
include!("../source_hash.rs");

#[test]
fn a_checkouts_line_ends_do_not_change_what_is_hashed() {
    let lf = b"fn a() {}\n// b\n".to_vec();
    let crlf = b"fn a() {}\r\n// b\r\n".to_vec();
    assert_eq!(without_cr(crlf), lf);
    assert_eq!(without_cr(lf.clone()), lf);
}
