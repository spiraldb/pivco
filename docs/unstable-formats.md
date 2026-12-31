# Experimental Pivco formats

Enable the `unstable-formats` Cargo feature and call `pivco::unstable` explicitly.
Enabling the feature alone leaves all existing readers and writers unchanged.
Use matching builds and keep the source data. A crate prerelease may change or
remove any experiment. No experimental data belongs in the numbered golden files.

## Container

All integers are little endian. The four magic bytes `PVCX` and a u64 decoded
byte count precede groups of four 32 KiB blocks. The last group and block may
be shorter. Empty input has no groups. There is no wire version field.

Each group starts with a u16 tree length and that many bytes of serialized
Pivco tree. In each block a u16 header length of 65535 means the original bytes
follow directly. Otherwise a u16 body length follows, then the headers and
four-byte-padded body in Pivco block order. Their combined size must be
smaller than the decoded block. There are no trailing bytes.

## Promoting an experiment

Keep payload coding separate from the experimental tag and container. To
promote one codec, specify its framing and allocate a numbered marker or
feature in the format registry. Add it to v1 only while v1 is open, or to a
later version with reader and writer version checks. Add conformance vectors,
including older-reader rejection and downgrade tests. Leave unrelated
experiments here. Migrate temporary data by decoding with its original build
and re-encoding with the numbered writer.
