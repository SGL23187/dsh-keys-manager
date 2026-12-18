/**
 * Exact-byte prompt-prefix affinity for key-pool routing.
 *
 * The manager keeps a small, secret-free set of SHA-256 prefix checkpoints for
 * each key. A new context is routed to a key only when its canonical prompt
 * bytes share an exact byte prefix with one of that key's recent requests;
 * there is no fuzzy similarity, normalization, lower-casing, or whitespace
 * folding. Tokenization happens upstream, so this is deliberately byte-level:
 * equal checkpoints mean the UTF-8 bytes from offset 0 are identical.
 *
 * Only checkpoint digests are retained. Raw prompt text is never stored,
 * returned, or written to the state document.
 */
import { createHash } from 'node:crypto'
import type { GenerateOptionsLike } from './host-types.js'

/**
 * Prefix byte lengths at which exact SHA-256 checkpoints are kept, up to 16 KiB.
 * Each checkpoint commits to every canonical prompt byte from offset 0 through
 * that length. Powers of two keep memory bounded while still measuring longer
 * exact prefixes when more leading bytes match.
 */
export const PREFIX_CHECKPOINTS: readonly number[] = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]
/** A match must cover at least this many exactly equal leading UTF-8 bytes. */
export const PREFIX_MIN_MATCH_BYTES = PREFIX_CHECKPOINTS[0]!
/** Maximum UTF-8 prefix bytes represented by a signature. */
export const PREFIX_BYTE_LIMIT = PREFIX_CHECKPOINTS[PREFIX_CHECKPOINTS.length - 1]!
/** Number of recent distinct prefix sketches remembered per key. */
export const PREFIX_HISTORY_LIMIT = 16
/** Entries older than this are ignored and pruned lazily. */
export const PREFIX_HISTORY_TTL_MS = 7 * 24 * 60 * 60 * 1000

/** A privacy-preserving, exact-byte sketch of one conversation's leading prompt bytes. */
export interface PrefixSignature {
  /** Model id the prefix belongs to; prefixes never match across models. */
  model: string
  /** Full canonical prompt byte length, for diagnostics only. */
  byteLength: number
  /**
   * SHA-256 hex digests of the canonical prompt bytes from offset 0 through
   * `PREFIX_CHECKPOINTS[index]`. The array is prefix-shaped: checkpoint `i`
   * exists only when `byteLength >= PREFIX_CHECKPOINTS[i]`.
   */
  checkpoints: readonly string[]
}

/** One remembered prefix sketch and the last time a request used it. */
export interface PrefixHistoryEntry {
  signature: PrefixSignature
  seenAt: number
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

/** Deterministic JSON-like serialization that preserves every string byte exactly. */
function stableSerialize(value: unknown): string {
  if (value === null || typeof value !== 'object') return JSON.stringify(value) ?? 'null'
  if (Array.isArray(value)) return `[${value.map(item => (item === undefined ? 'null' : stableSerialize(item))).join(',')}]`
  const record = value as Record<string, unknown>
  const keys = Object.keys(record).filter(key => record[key] !== undefined).sort()
  return `{${keys.map(key => `${JSON.stringify(key)}:${stableSerialize(record[key])}`).join(',')}}`
}

/**
 * Project one message to the fields that can reach the model. Harness-only
 * fields such as `id` and `source` are excluded because they are not prompt
 * content; the exact role, content blocks and tool-result linkage are kept and
 * serialized in prompt order (role before content).
 */
function projectMessage(message: unknown): string {
  if (!isRecord(message)) return stableSerialize(message)
  const parts: string[] = []
  for (const key of ['role', 'content', 'toolCallId', 'isError', 'name'] as const) {
    if (message[key] !== undefined) parts.push(`${JSON.stringify(key)}:${stableSerialize(message[key])}`)
  }
  return parts.length > 0 ? `{${parts.join(',')}}` : stableSerialize(message)
}

/**
 * Canonical prompt bytes as a deterministic UTF-8 string.
 *
 * The full model-facing request shape is included in a fixed order: optional
 * `system`, optional `tools`, optional `toolHistory`, and every message in
 * order. Text is never trimmed, whitespace-folded, normalized, or lowercased;
 * the same prompt fields serialize to the same bytes, and any byte change in
 * the leading region changes the affected SHA-256 checkpoints.
 */
export function canonicalPromptOf(
  options: Pick<GenerateOptionsLike, 'messages'> & Partial<Pick<GenerateOptionsLike, 'system' | 'tools' | 'toolHistory'>>,
): string {
  const messages = Array.isArray(options.messages) ? options.messages.map(projectMessage).join(',') : ''
  const parts: string[] = []
  // Preserve model-facing order: system prompt, tool definitions, tool history,
  // then the message stream. The system slot must be compared before messages
  // because a system-prompt change invalidates every following cached token.
  if (options.system !== undefined) parts.push(`"system":${stableSerialize(options.system)}`)
  if (options.tools !== undefined) parts.push(`"tools":${stableSerialize(options.tools)}`)
  if (options.toolHistory !== undefined) parts.push(`"toolHistory":${stableSerialize(options.toolHistory)}`)
  parts.push(`"messages":[${messages}]`)
  return `{${parts.join(',')}}`
}

function sha256Hex(bytes: Uint8Array): string {
  return createHash('sha256').update(bytes).digest('hex')
}

/**
 * Turn canonical prompt bytes into SHA-256 prefix checkpoints.
 *
 * Returns `undefined` for auxiliary requests, model-less requests, and prompts
 * shorter than the first checkpoint. The function never throws on odd message
 * payloads: unknown shapes are serialized deterministically instead.
 */
export function buildPrefixSignature(
  options: Pick<GenerateOptionsLike, 'model' | 'messages'> & Partial<Pick<GenerateOptionsLike, 'purpose' | 'system' | 'tools' | 'toolHistory'>>,
): PrefixSignature | undefined {
  if (options.purpose !== undefined) return undefined
  const model = typeof options.model === 'string' ? options.model : ''
  if (model.length === 0) return undefined
  let bytes: Buffer
  try {
    bytes = Buffer.from(canonicalPromptOf(options), 'utf8')
  } catch {
    return undefined
  }
  if (bytes.length < PREFIX_MIN_MATCH_BYTES) return undefined
  const checkpoints: string[] = []
  for (const offset of PREFIX_CHECKPOINTS) {
    if (bytes.length < offset) break
    checkpoints.push(sha256Hex(bytes.subarray(0, offset)))
  }
  return { model, byteLength: bytes.length, checkpoints }
}

/**
 * Number of exactly equal leading UTF-8 bytes, rounded down to the largest
 * matching checkpoint (or `0` when the prefixes differ before the first one or
 * the models differ). This is not a similarity score: every byte from offset 0
 * through the returned length is byte-identical.
 */
export function exactPrefixBytes(left: PrefixSignature | undefined, right: PrefixSignature | undefined): number {
  if (left === undefined || right === undefined) return 0
  if (left.model !== right.model) return 0
  const sharedCheckpoints = Math.min(left.checkpoints.length, right.checkpoints.length)
  for (let index = sharedCheckpoints - 1; index >= 0; index -= 1) {
    if (left.checkpoints[index] === right.checkpoints[index]) return PREFIX_CHECKPOINTS[index]!
  }
  return 0
}

/** Whether two sketches commit to the same exact prefix bytes (same model and checkpoint chain). */
export function isSameExactPrefix(left: PrefixSignature, right: PrefixSignature): boolean {
  if (left.model !== right.model || left.checkpoints.length !== right.checkpoints.length) return false
  for (let index = 0; index < left.checkpoints.length; index += 1) {
    if (left.checkpoints[index] !== right.checkpoints[index]) return false
  }
  return true
}

/**
 * Insert or refresh one sketch in a bounded, most-recent-first history.
 * Returns a new array; the caller's existing array is never mutated.
 */
export function rememberPrefixInHistory(history: readonly PrefixHistoryEntry[] | undefined, signature: PrefixSignature, now: number): PrefixHistoryEntry[] {
  const next: PrefixHistoryEntry[] = []
  let refreshed = false
  for (const entry of history ?? []) {
    if (now - entry.seenAt > PREFIX_HISTORY_TTL_MS) continue
    if (!refreshed && isSameExactPrefix(entry.signature, signature)) {
      next.push({ signature, seenAt: now })
      refreshed = true
    } else {
      next.push(entry)
    }
  }
  if (!refreshed) next.unshift({ signature, seenAt: now })
  return next.slice(0, PREFIX_HISTORY_LIMIT)
}

/**
 * Longest exact leading byte prefix one probe shares with a key's remembered
 * prompts for the same model. Returns `0` when nothing matches or entries are
 * stale. Only exact SHA-256 checkpoint equality contributes.
 */
export function bestPrefixMatchBytes(history: readonly PrefixHistoryEntry[] | undefined, probe: PrefixSignature, now: number): number {
  let best = 0
  for (const entry of history ?? []) {
    if (entry.signature.model !== probe.model) continue
    if (now - entry.seenAt > PREFIX_HISTORY_TTL_MS) continue
    const matched = exactPrefixBytes(entry.signature, probe)
    if (matched > best) best = matched
  }
  return best
}
