// A source file's bytes as the build scripts hash them: without carriage returns, so that a
// checkout with CRLF line ends (GitHub's Windows machines) gives the hash one with LF gives.
// Until 2026-12-23 the same source had two hashes, and a build of the one kind removed the
// translations a build of the other had stored. (Included by the build scripts and a test.)
fn without_cr(bytes: Vec<u8>) -> Vec<u8> {
    bytes.into_iter().filter(|&b| b != b'\r').collect()
}
