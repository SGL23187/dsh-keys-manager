import assert from 'node:assert/strict'
import { test } from 'vitest'
import {
  PREFIX_BYTE_LIMIT,
  PREFIX_CHECKPOINTS,
  PREFIX_HISTORY_LIMIT,
  PREFIX_HISTORY_TTL_MS,
  PREFIX_MIN_MATCH_BYTES,
  bestPrefixMatchBytes,
  buildPrefixSignature,
  canonicalPromptOf,
  exactPrefixBytes,
  rememberPrefixInHistory,
} from '../src/prefix-affinity'

const prefixA =
  '排查线上模型网关 429 告警：请先按服务、密钥别名和上游状态码聚合过去六小时的请求，' +
  '再对比同一时间窗内的成功率和延迟分位数，最后给出最可能的根因、验证步骤与回滚方案。' +
  '重点关注 DeepSeek 官方备份线路、Kimi 与 GLM 线路之间的差异，不要修改生产配置。'
const prefixB =
  '请为下面的 TypeScript 函数补全单元测试：输入是带游标的轮询选择器，要求验证空池、冷却跳过、' +
  '排除已尝试候选以及并发调用时游标只前进一次。使用 node:assert/strict 与 vitest，' +
  '不要引入新的依赖，也不要访问网络或写入工作区之外的文件。'
const prefixASimilar = `${prefixA} 另外请把结论整理成三行以内的表格。`

function sig(model: string, text: string) {
  return buildPrefixSignature({ model, messages: [{ role: 'user', content: [{ type: 'text', text }] }] })!
}

test('canonicalPromptOf preserves exact bytes and ignores only harness-only message metadata', () => {
  const a = canonicalPromptOf({
    system: '  系统提示\n保留空格  ',
    tools: [{ name: 'tool_b', description: 'desc', parameters: { type: 'object', properties: { b: { type: 'string' }, a: { type: 'number' } } } }],
    messages: [
      { id: 'message-a', role: 'user', source: { kind: 'user' }, content: [{ type: 'text', text: '  Hello\n world  ' }] },
      { id: 'message-b', role: 'assistant', content: [{ type: 'text', text: '你好，世界' }] },
    ],
  })
  const sameContent = canonicalPromptOf({
    system: '  系统提示\n保留空格  ',
    tools: [{ name: 'tool_b', description: 'desc', parameters: { type: 'object', properties: { b: { type: 'string' }, a: { type: 'number' } } } }],
    messages: [
      { id: 'different-message-id', role: 'user', source: { kind: 'model', provider: 'x', model: 'y' }, content: [{ type: 'text', text: '  Hello\n world  ' }] },
      { id: 'another-id', role: 'assistant', content: [{ type: 'text', text: '你好，世界' }] },
    ],
  })
  assert.equal(a, sameContent)
  assert.ok(a.includes('  Hello\\n world  '), 'whitespace must not be trimmed or folded')
  assert.ok(a.includes('  系统提示\\n保留空格  '))
  const changedWhitespace = canonicalPromptOf({
    messages: [{ role: 'user', content: [{ type: 'text', text: '  Hello\n world! ' }] }],
  })
  const untouchedWhitespace = canonicalPromptOf({
    messages: [{ role: 'user', content: [{ type: 'text', text: '  Hello\n world  ' }] }],
  })
  assert.notEqual(changedWhitespace, untouchedWhitespace)
})

test('prefix signatures are exact SHA-256 checkpoints over canonical UTF-8 bytes', () => {
  const a = sig('ky/M3-ds4f-public', prefixA)
  const aAgain = sig('ky/M3-ds4f-public', prefixA)
  const aSimilar = sig('ky/M3-ds4f-public', prefixASimilar)
  const b = sig('ky/M3-ds4f-public', prefixB)
  assert.ok(a.checkpoints.length > 0)
  assert.equal(exactPrefixBytes(a, aAgain), PREFIX_CHECKPOINTS.filter(offset => a.byteLength >= offset).at(-1))
  assert.ok(exactPrefixBytes(a, aSimilar) >= PREFIX_MIN_MATCH_BYTES, 'same leading bytes with a longer tail share an exact prefix')
  assert.equal(exactPrefixBytes(a, b), 0)
})

test('exact byte matching rejects any changed byte even when the meaning is identical', () => {
  const a = sig('m', prefixA)
  const withLeadingSpace = sig('m', ` ${prefixA}`)
  const withExtraInnerSpace = sig('m', prefixA.replace('排查', '排 查'))
  assert.equal(exactPrefixBytes(a, withLeadingSpace), 0)
  // The replacement changes bytes near the beginning, so the first checkpoint cannot match.
  assert.equal(exactPrefixBytes(a, withExtraInnerSpace), 0)
  assert.equal(bestPrefixMatchBytes([{ signature: a, seenAt: Date.now() }], withExtraInnerSpace, Date.now()), 0)
  // The separate system slot is serialized before messages, so changing only
  // the system prompt invalidates the first checkpoint too.
  const systemA = buildPrefixSignature({ model: 'm', system: 'system A', messages: [{ role: 'user', content: prefixA }] })!
  const systemB = buildPrefixSignature({ model: 'm', system: 'system B', messages: [{ role: 'user', content: prefixA }] })!
  assert.equal(exactPrefixBytes(systemA, systemB), 0)
})

test('prefix affinity is scoped by model and ignores short or auxiliary requests', () => {
  const a = sig('model-a', prefixA)
  const aOtherModel = sig('model-b', prefixA)
  assert.equal(exactPrefixBytes(a, aOtherModel), 0)
  assert.equal(buildPrefixSignature({ model: 'model-a', messages: [{ role: 'user', content: 'too short' }] }), undefined)
  assert.equal(buildPrefixSignature({ model: 'model-a', messages: [], system: 'short' }), undefined)
  assert.equal(buildPrefixSignature({ model: 'model-a', messages: [{ role: 'user', content: prefixA }], purpose: 'compaction' }), undefined)
  const huge = buildPrefixSignature({ model: 'model-a', messages: [{ role: 'user', content: 'x'.repeat(40_000) }] })!
  assert.equal(huge.checkpoints.length, PREFIX_CHECKPOINTS.length)
  assert.ok(huge.byteLength > PREFIX_BYTE_LIMIT)
})

test('prefix history deduplicates identical checkpoint chains, stays bounded, and expires stale entries', () => {
  const now = 1_700_000_000_000
  const a = sig('m', prefixA)
  const aAgain = sig('m', prefixA)
  const aLonger = sig('m', `${prefixA}${' 补充尾部'.repeat(40)}`)
  const b = sig('m', prefixB)
  let history = rememberPrefixInHistory(undefined, a, now)
  history = rememberPrefixInHistory(history, aAgain, now + 1)
  assert.equal(history.length, 1, 'identical prefix refreshes the existing entry')
  history = rememberPrefixInHistory(history, aLonger, now + 2)
  assert.equal(history.length, 2, 'a request crossing another checkpoint has its own chain')
  assert.equal(bestPrefixMatchBytes(history, a, now + 3), PREFIX_CHECKPOINTS.filter(offset => a.byteLength >= offset).at(-1))
  for (let index = 0; index < PREFIX_HISTORY_LIMIT + 5; index += 1) {
    const distinct = sig('m', `${index.toString(36)}-${'不同的前缀'.repeat(20)}-${index}`)
    history = rememberPrefixInHistory(history, distinct, now + 10 + index)
  }
  assert.equal(history.length, PREFIX_HISTORY_LIMIT)
  assert.equal(bestPrefixMatchBytes(history, a, now + 1000), 0)
  assert.equal(bestPrefixMatchBytes([{ signature: a, seenAt: now }], a, now + PREFIX_HISTORY_TTL_MS + 1), 0)
  assert.equal(bestPrefixMatchBytes([{ signature: b, seenAt: now }], b, now + 1000), PREFIX_CHECKPOINTS.filter(offset => b.byteLength >= offset).at(-1))
})
