# Approved GGUF snapshots

For registry schema 1, artifact_path is the trusted absolute logical path.
Use a canonical cache root and pin the repository, 40-lowercase-hex commit
and top-level GGUF filename in that path. An operator must verify all three
against the publisher along with byte length and SHA-256 before enrollment.
The resolver never infers approval from cached bytes. It returns the original
logical path. Existing ordinary GGUF files retain their prior semantics.

New registry records must emit `schema_version` as the JSON integer `1`.
Omitting the version retains the legacy schema-1 default; explicit booleans,
floats (including exponent notation), strings, null and other integers are
rejected. The file loader rejects duplicate JSON keys.
Both `date_verified` and any non-null `qualified_on` must be ASCII
`YYYY-MM-DD` strings representing real Gregorian calendar dates. Qualified
runtimes require a nonempty served model identity, runtime identity and
qualification date. Unqualified and unsupported runtimes may omit the date
or use null. No chronological or as-of rule is implied by these dates.

Two narrowly specified relative link layouts are supported, based on the
[Hub 2.4.0 cache guide](https://github.com/huggingface/huggingface_hub/blob/v2.4.0/docs/source/en/guides/manage-cache.md)
and local inspection. From models--ORG--REPO/snapshots/COMMIT/NAME.gguf the
only accepted link is ../../blobs/SHA256, where SHA256 must equal the registry
digest. This repository blob must be a regular file or the specific shared
store reference ../../blobs/HH/XETKEY. The second layout requires a regular
version-one marker (.huggingface-shared-blobs containing 1 and LF) and
a 64-character lowercase hex key prefixed by HH in the cache-wide store.
The Xet key identifies storage, never the approved file digest. Both paths
still require independent byte length and full file SHA-256 checks.

Use a private trusted registry and a quiescent local cache. These checks
reject unexpected link hops, redirects and missing or changed payloads.
They do not attest publisher metadata offline, defend against concurrent
filesystem replacement, or govern who can edit the registry. The storage key
can change for identical bytes. Nested GGUF links, partial downloads and
arbitrary client views are outside the supported link layouts.

The five-case Q0 CLI has its own artifact identity checks specific to a
single fixed configuration. It does not call the registry. Resolve an
approved and qualified runtime first and bind the returned artifact,
revision, size and digest to the runner. A passing offline test never
enrolls a model, launches a server or authorizes an inference experiment.
