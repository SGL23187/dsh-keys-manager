---
category: Added
---
- Add exact-byte prompt-prefix affinity routing: unbound sessions whose serialized model input shares an exact UTF-8 byte prefix with a key's recent history prefer that key; sticky session bindings still take precedence and unrelated contexts keep round-robin rotation.
- Match only exact SHA-256 prefix checkpoints (64 through 16,384 bytes), with no fuzzy similarity, whitespace folding, case folding, or Unicode normalization. Checkpoints are per-model, in-memory only (never raw prompt text), capped at 16 entries per key with a 7-day TTL.
- Route cross-session contexts by bytes, not session identity: a forked subagent with a new child session can match its parent's exact inherited prefix and reuse the parent key, while a fresh spawn or a different model falls through to normal rotation.
