# GDeflate

The Rust tile codec is an independent implementation of the publicly described
[GDeflate stream format](https://github.com/microsoft/DirectStorage/blob/main/GDeflate/GDeflate/README.md),
with canonical Huffman coding from [RFC 1951](https://www.rfc-editor.org/rfc/rfc1951).
The MIT-licensed [Microsoft reference shader](https://github.com/microsoft/DirectStorage/blob/main/GDeflate/shaders/GDeflate.hlsl)
clarifies the Deflate64 length/distance alphabet, stored block header and refill
schedule where the prose description differs. No reference source code is included.
