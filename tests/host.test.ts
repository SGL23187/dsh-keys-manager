import assert from 'node:assert/strict'
import { chmod, mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { createHash, randomBytes } from 'node:crypto'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test, vi } from 'vitest'
import type { HostContext, RequestErrorPayload } from '../src/host-types'
import type { ExtraProvider, KeyRecord, KeyTestResult, KeyView, ProviderRecord, ProviderView, StateView } from '../src/domain'
import { accountRef, applyFailureCooldown, DEFAULT_SETTINGS, KEY_LIMIT, statusOfKey, TEST_SUCCESS_FINISH_KINDS } from '../src/core'
import { apply, FLUSH_ROLLBACK_COMPENSATION_FAILED, isFlushRollbackCompensationFailure, KeysManagerService } from '../src/index'
import type { OmpOAuthAdapter } from '../src/oauth/adapter'
import { EXTRA_IMAGE_MODELS, EXTRA_REASONING_EFFORTS } from '../src/extra-capabilities.generated'
import { EXTRA_PROVIDER_MAP } from '../src/providers'
import { QuotaCache } from '../src/quota/cache'
import type { QuotaWindow } from '../src/quota/model'
import { resolveQuota } from '../src/quota/providers'
import { KeysManagerStore, sanitizeState } from '../src/store'
import type { TransportCatalogModel } from 'dsh-llm-omp-transports'

// The transport routes added by the sibling track do not exist in this
// worktree's installed transport build. The automock keeps every real export
// working while letting a test stage the accessor the merged build will ship
// (projection path) and remove it again (stale-build path).
vi.mock('dsh-llm-omp-transports', { spy: true })

const ORIGINAL = Symbol.for('cordis.original')

function applyOps(root: any, ops: any): any {
  let next = structuredClone(root)
  for (const op of ops) {
    if (op.path.length === 0) {
      next = op.op === 'set' ? structuredClone(op.value) : {}
      continue
    }
    let cursor = next
    for (let index = 0; index < op.path.length - 1; index += 1) {
      const part = op.path[index]
      if (cursor[part] === undefined || cursor[part] === null || typeof cursor[part] !== 'object') cursor[part] = {}
      cursor = cursor[part]
    }
    const last = op.path[op.path.length - 1]
    if (op.op === 'set') cursor[last] = structuredClone(op.value)
    else delete cursor[last]
  }
  return next
}

/**
 * The credential-store key grammar the real seam enforces on both segments
 * (packages/credentials/credentials/src/index.ts:22 `KEY_SEGMENT_PATTERN`).
 * The fake mirrors it so a test cannot write a record the real store would
 * reject, and vice versa.
 */
const KEY_SEGMENT_PATTERN = /^[a-z][a-z0-9-]*$/

/** One stored credential record, mirroring the real seam's record union. */
export interface FakeCredentialRecord {
  kind: 'api-key' | 'grant'
  key?: string
  env?: Record<string, string>
  payload?: unknown
}

function assertRecordKey(key: string): void {
  const segments = key.split('/')
  if (segments.length !== 2 || !segments.every(segment => KEY_SEGMENT_PATTERN.test(segment))) {
    throw new TypeError(`credential key "${key}" must be two ${String(KEY_SEGMENT_PATTERN)} segments`)
  }
}

function fakeCredentials(initial: Record<string, string> = {}): {
  raw: any
  refs: Map<string, string>
  records: Map<string, FakeCredentialRecord>
  emitRecordUpdated: (key: string) => void
  recordUpdatedListeners: Array<(key: string) => void>
} {
  const refs = new Map(Object.entries(initial))
  const records = new Map<string, FakeCredentialRecord>()
  const recordUpdatedListeners: Array<(key: string) => void> = []
  const raw = {
    failResolve: false,
    failUnset: false,
    failUnsetRefs: new Set<string>(),
    failRefs: new Set<string>(),
    failModifyRecord: false,
    failDeleteRecord: false,
    /** Credential keys whose record read rejects (PR review round 17). */
    failReadRecordRefs: new Set<string>(),
    /** Simulated readRecord latency, for harvest-timing tests (SF1). */
    readRecordDelayMs: 0,
    async resolve(ref: string) {
      if (raw.failResolve || raw.failRefs.has(ref)) throw new Error('credential store unavailable')
      const value = refs.get(ref)
      return value === undefined ? undefined : { value, source: 'test' }
    },
    async describe(ref: string) {
      return { configured: refs.has(ref), ...(refs.has(ref) ? { source: 'test' } : {}), writable: true }
    },
    async set(ref: string, value: string) {
      if (typeof value !== 'string' || value.length === 0) throw new Error('empty credential')
      refs.set(ref, value)
    },
    async unset(ref: string) {
      if (raw.failUnset || raw.failUnsetRefs.has(ref)) throw new Error('credential store locked')
      refs.delete(ref)
    },
    async readRecord(key: string): Promise<FakeCredentialRecord | undefined> {
      assertRecordKey(key)
      if (raw.failReadRecordRefs.has(key)) throw new Error('credential store unavailable')
      // Resolve across a microtask hop: the real credential store reads
      // async I/O, so the echo handler's continuation always resumes after
      // any pending microtasks. The old same-tick resolution encoded an
      // optimistic ordering production does not guarantee.
      await Promise.resolve()
      if (raw.readRecordDelayMs > 0) await new Promise(resolve => setTimeout(resolve, raw.readRecordDelayMs))
      return records.get(key)
    },
    async modifyRecord(
      key: string,
      mutate: (current: FakeCredentialRecord | undefined) => Promise<FakeCredentialRecord | undefined>,
    ): Promise<FakeCredentialRecord | undefined> {
      assertRecordKey(key)
      if (raw.failModifyRecord) throw new Error('credential store locked')
      const current = records.get(key)
      const next = await mutate(current === undefined ? undefined : structuredClone(current))
      if (next === undefined) return current
      records.set(key, structuredClone(next))
      raw.emitRecordUpdated(key)
      return structuredClone(next)
    },
    async deleteRecord(key: string): Promise<void> {
      assertRecordKey(key)
      if (raw.failDeleteRecord) throw new Error('credential store locked')
      records.delete(key)
      // Real consumers observe a removal through the seam's post-commit
      // `credentials/record-updated` fan-out too, so deletions echo here as
      // well — exactly the shape the manager's own-projection guard must
      // stay silent on.
      raw.emitRecordUpdated(key)
    },
    // Mirrors the seam's post-commit `credentials/record-updated` fan-out;
    // tests fire it by hand for out-of-band (pi-ai side) writes.
    onRecordUpdated(listener: (key: string) => void): () => void {
      recordUpdatedListeners.push(listener)
      return () => {
        const index = recordUpdatedListeners.indexOf(listener)
        if (index >= 0) recordUpdatedListeners.splice(index, 1)
      }
    },
    emitRecordUpdated(key: string): void {
      for (const listener of [...recordUpdatedListeners]) listener(key)
    },
  }
  Object.defineProperty(raw, ORIGINAL, { value: raw })
  return { raw, refs, records, emitRecordUpdated: key => raw.emitRecordUpdated(key), recordUpdatedListeners }
}

function fakeSettings(): any {
  const namespaces = [
    {
      ns: 'llm-pi-ai',
      value: { providers: { 'zai-coding-cn': { apiKeyEnv: 'ZAI_CODING_CN_API_KEY' } } },
      revision: 1,
    },
    { ns: 'llm-deepseek-api-key', value: { apiKeyEnv: 'DEEPSEEK_API_KEY' }, revision: 1 },
  ]
  return {
    writable: true,
    failMutate: false,
    failDescribe: false,
    namespaces,
    // Every mutation the service attempts, recorded before it can throw, so a
    // test can assert that a refusal never wrote anything.
    mutateCalls: [] as Array<{ ns: string; ops: any[]; expectedRevision?: number }>,
    describe() {
      if (this.failDescribe) throw new Error('settings unavailable')
      return namespaces.map(entry => ({
        ns: entry.ns,
        autoGenerate: false,
        schema: {},
        value: structuredClone(entry.value),
        revision: entry.revision,
        applies: 'live',
      }))
    },
    async mutate(ns: string, ops: any[], expectedRevision?: number) {
      this.mutateCalls.push({ ns, ops, expectedRevision })
      if (this.failMutate) throw new Error('revision conflict')
      const entry = namespaces.find(candidate => candidate.ns === ns)
      if (!entry) throw new Error(`missing namespace ${ns}`)
      if (expectedRevision !== undefined && expectedRevision !== entry.revision) throw new Error('revision conflict')
      entry.value = applyOps(entry.value, ops)
      entry.revision += 1
    },
    valueOf(ns: string) {
      return namespaces.find(entry => entry.ns === ns)?.value
    },
  }
}

function fakeLlm(omitTransportRoutes: readonly string[] = []): any {
  return {
    listConfigurableProviders() {
      return [
        {
          provider: 'zai-coding-cn',
          displayName: 'Z.AI Coding CN',
          settingsNs: 'llm-pi-ai',
          settingsPath: ['providers', 'zai-coding-cn'],
          nativeAuth: { env: ['ZAI_CODING_CN_API_KEY'], oauth: false },
          defaultBaseURL: 'https://open.bigmodel.cn/api/coding/paas/v4',
        },
        {
          // The omp sign-in route (issue #15). Deliberately OAuth-flagless: its
          // account capability comes from this plugin's in-process client, not
          // from a catalog flow or a nativeAuth flag.
          provider: 'zai',
          displayName: 'Z.AI (GLM Coding Plan)',
          settingsNs: 'llm-pi-ai',
          settingsPath: ['providers', 'zai'],
          nativeAuth: { env: ['ZAI_API_KEY'], oauth: false },
          defaultBaseURL: 'https://api.z.ai/api/coding/paas/v4',
        },
        {
          provider: 'deepseek-official',
          displayName: 'DeepSeek',
          settingsNs: 'llm-deepseek-api-key',
          settingsPath: [],
          nativeAuth: { env: ['DEEPSEEK_API_KEY'], oauth: false },
        },
        {
          provider: 'openai-codex',
          displayName: 'OpenAI Codex',
          settingsNs: 'llm-pi-ai',
          settingsPath: ['providers', 'openai-codex'],
          nativeAuth: { env: [], oauth: true },
        },
        {
          provider: 'amazon-bedrock',
          displayName: 'Amazon Bedrock',
          settingsNs: 'llm-pi-ai',
          settingsPath: ['providers', 'amazon-bedrock'],
          nativeAuth: {
            env: [
              'AWS_BEARER_TOKEN_BEDROCK',
              'AWS_PROFILE',
              'AWS_ACCESS_KEY_ID',
              'AWS_SECRET_ACCESS_KEY',
              'AWS_CONTAINER_CREDENTIALS_RELATIVE_URI',
              'AWS_CONTAINER_CREDENTIALS_FULL_URI',
              'AWS_WEB_IDENTITY_TOKEN_FILE',
            ],
            oauth: false,
          },
        },
        {
          provider: 'anthropic',
          displayName: 'Anthropic',
          settingsNs: 'llm-pi-ai',
          settingsPath: ['providers', 'anthropic'],
          nativeAuth: {
            env: [
              'ANTHROPIC_AUTH_TOKEN',
              'ANTHROPIC_OAUTH_TOKEN',
              'ANTHROPIC_API_KEY',
              'ANTHROPIC_FEDERATION_RULE_ID',
              'ANTHROPIC_ORGANIZATION_ID',
              'ANTHROPIC_IDENTITY_TOKEN_FILE',
              'ANTHROPIC_SERVICE_ACCOUNT_ID',
              'ANTHROPIC_WORKSPACE_ID',
            ],
            oauth: true,
          },
          defaultBaseURL: 'https://api.anthropic.com',
        },
        // The remaining pi-ai OAuth providers this build registers flows
        // for. Kept in the directory fixture so the account-capability
        // verdicts are asserted for the whole supported set, not only the
        // two routes other tests adopt.
        {
          provider: 'github-copilot',
          displayName: 'GitHub Copilot',
          settingsNs: 'llm-pi-ai',
          settingsPath: ['providers', 'github-copilot'],
          nativeAuth: { env: [], oauth: true },
        },
        {
          provider: 'kimi-coding',
          displayName: 'Kimi Coding',
          settingsNs: 'llm-pi-ai',
          settingsPath: ['providers', 'kimi-coding'],
          nativeAuth: { env: [], oauth: true },
        },
        {
          provider: 'openrouter',
          displayName: 'OpenRouter',
          settingsNs: 'llm-pi-ai',
          settingsPath: ['providers', 'openrouter'],
          nativeAuth: { env: ['OPENROUTER_API_KEY'], oauth: true },
        },
        {
          provider: 'radius',
          displayName: 'Radius',
          settingsNs: 'llm-pi-ai',
          settingsPath: ['providers', 'radius'],
          nativeAuth: { env: [], oauth: true },
        },
        {
          provider: 'xai',
          displayName: 'xAI',
          settingsNs: 'llm-pi-ai',
          settingsPath: ['providers', 'xai'],
          nativeAuth: { env: ['XAI_API_KEY'], oauth: true },
        },
        // C6-2 fixture: an OAuth-capable catalog route whose flow is NOT
        // registered (extension-backed OAuth is deferred from this
        // increment). It must report key- AND account-unsupported.
        {
          provider: 'antigravity-cli',
          displayName: 'Google Gemini CLI',
          settingsNs: 'llm-pi-ai',
          settingsPath: ['providers', 'antigravity-cli'],
          nativeAuth: { env: [], oauth: true },
        },
        {
          provider: 'cloudflare-ai-gateway',
          displayName: 'Cloudflare AI Gateway',
          settingsNs: 'llm-pi-ai',
          settingsPath: ['providers', 'cloudflare-ai-gateway'],
          nativeAuth: { env: ['CLOUDFLARE_API_KEY', 'CLOUDFLARE_ACCOUNT_ID', 'CLOUDFLARE_GATEWAY_ID'], oauth: false },
        },
        {
          provider: 'cloudflare-workers-ai',
          displayName: 'Cloudflare Workers AI',
          settingsNs: 'llm-pi-ai',
          settingsPath: ['providers', 'cloudflare-workers-ai'],
          nativeAuth: { env: ['CLOUDFLARE_API_KEY', 'CLOUDFLARE_ACCOUNT_ID'], oauth: false },
        },
        // The transports package registers its devin route as configurable
        // with an empty Config schema, so its namespace never appears in
        // `settings.describe()`. The entry is here so the route's verdict is
        // derived from `settingsNs`, not from a mounted namespace. Omitting it
        // simulates the signed-out reconcile in the transports package; the
        // static-list union in `buildState` must still yield the card.
        ...(omitTransportRoutes.includes('devin')
          ? []
          : [{
              provider: 'devin',
              displayName: 'Devin',
              settingsNs: 'llm-omp-transports',
              settingsPath: ['providers', 'devin'],
            }]),
      ]
    },
    listProviders() {
      return [{ id: 'zai-coding-cn', name: 'Z.AI Coding CN' }, { id: 'deepseek-official', name: 'DeepSeek' }]
    },
    async discoverModels() {
      return [
        { id: 'discovered-chat', name: 'Discovered Chat', contextWindow: 128000, maxTokens: 8192, inputModalities: ['text'] },
        { id: 'discovered-vision', name: 'Discovered Vision', inputModalities: ['text', 'image'] },
      ]
    },
  }
}

interface Harness {
  dir: string
  store: KeysManagerStore
  credentials: ReturnType<typeof fakeCredentials>
  settings: any
  llm: any
  authorization: any
  service: KeysManagerService
  /** The raw fake host context, for constructing restarted service instances. */
  ctx: HostContext
  emitEvent: (name: string, ...args: unknown[]) => void
  close: () => Promise<void>
}

/**
 * The flows `llm-pi-ai/login.ts:131-171` registers: one flow per installed
 * catalog provider, keyed `recordKeyFor(providerId)` = `llm-pi-ai/<id>`
 * (auth.ts:29,36-38). The oauth members are the pin the login driver
 * depends on; the fixture's method order is not asserted (N2).
 */
const OAUTH_PROVIDERS = ['anthropic', 'github-copilot', 'kimi-coding', 'openai-codex', 'openrouter', 'radius', 'xai'] as const

function piAiFlows(): Array<{ key: string; label: string; methods: Array<{ id: string; label: string }> }> {
  const flows: Array<{ key: string; label: string; methods: Array<{ id: string; label: string }> }> = []
  for (const id of OAUTH_PROVIDERS) {
    const methods = [{ id: 'oauth', label: `Sign in ${id}` }]
    // anthropic ships both login methods; openai-codex is oauth-only, as its
    // provider data declares no interactive api-key login.
    if (id === 'anthropic') methods.push({ id: 'api-key', label: 'Anthropic API key' })
    flows.push({ key: `llm-pi-ai/${id}`, label: id, methods })
  }
  return flows
}

function fakeAuthorization(flows: Array<{ key: string; label: string; methods: Array<{ id: string; label: string }> }> = piAiFlows()): any {
  return {
    flows,
    failBegin: undefined as Error | undefined,
    /** True while the seam refuses a withdraw because a commit is in flight. */
    committing: false,
    beganRequests: [] as Array<Record<string, unknown>>,
    /** The single in-flight begin, for tests to settle by hand. */
    pending: undefined as undefined | { request: Record<string, unknown>; resolve: (outcome: { status: string }) => void; reject: (error: Error) => void },
    list() {
      return this.flows.map((flow: any) => ({ ...flow, methods: [...flow.methods], inFlight: false }))
    },
    describe(key: string) {
      const flow = this.flows.find((candidate: any) => candidate.key === key)
      return flow === undefined ? undefined : { ...flow, methods: [...flow.methods], inFlight: false }
    },
    begin(request: Record<string, unknown>) {
      this.beganRequests.push(request)
      if (this.failBegin !== undefined) return Promise.reject(this.failBegin)
      return new Promise((resolve, reject) => {
        this.pending = { request, resolve: resolve as (outcome: { status: string }) => void, reject: reject as (error: Error) => void }
        // The real seam withdraws the attempt when the caller's signal aborts:
        // it settles `cancelled` without waiting for the flow, and it does so
        // asynchronously, so a flow that commits at the same moment can still
        // resolve `authorized` first.
        const signal = request.signal as AbortSignal | undefined
        signal?.addEventListener('abort', () => {
          // The real seam does not withdraw an attempt that is already
          // committing; the pending promise resolves only once the commit does.
          if (this.committing) return
          queueMicrotask(() => resolve({ status: 'cancelled' }))
        }, { once: true })
      })
    },
  }
}

async function harness(
  flows?: Array<{ key: string; label: string; methods: Array<{ id: string; label: string }> }>,
  omitTransportRoutes: readonly string[] = [],
): Promise<Harness> {
  const dir = await mkdtemp(join(tmpdir(), 'keys-manager-host-'))
  const store = new KeysManagerStore(join(dir, 'state.json'))
  const credentials = fakeCredentials({
    ZAI_CODING_CN_API_KEY: 'sk-existing-zai',
    DEEPSEEK_API_KEY: 'sk-existing-deepseek',
    ANTHROPIC_AUTH_TOKEN: 'oauth-auth-token',
    ANTHROPIC_API_KEY: 'sk-ant-api',
  })
  const settings = fakeSettings()
  const llm = fakeLlm(omitTransportRoutes)
  // The pi-ai flow set is the default; a transport test passes its own list
  // (the transports package registers its flows on the same seam).
  const authorization = flows === undefined ? fakeAuthorization() : fakeAuthorization(flows)
  const eventListeners = new Map<string, Array<(...args: unknown[]) => unknown>>()
  const ctx = {
    llm,
    authorization,
    logger: { warn() {}, info() {} },
    get(name: string) {
      if (name === 'credentials') return credentials.raw
      if (name === 'settings') return settings
      if (name === 'llm') return llm
      if (name === 'authorization') return authorization
      return undefined
    },
    on(name: string, listener: (...args: unknown[]) => unknown) {
      const chain = eventListeners.get(name) ?? []
      chain.push(listener)
      eventListeners.set(name, chain)
      // The credential seam's post-commit broadcast reaches service
      // listeners through ctx.on; wire the fake store's emit to the same
      // listeners so tests can fire rotations by hand.
      let disposeRecord: (() => void) | undefined
      if (name === 'credentials/record-updated') {
        disposeRecord = credentials.raw.onRecordUpdated((key: string) => listener(key))
      }
      return () => {
        const list = eventListeners.get(name)
        const index = list?.indexOf(listener) ?? -1
        if (index >= 0) list!.splice(index, 1)
        disposeRecord?.()
      }
    },
  }
  const service = new KeysManagerService(ctx as unknown as HostContext, store)
  service.settings = settings
  service.attachCredentials(credentials.raw)
  return {
    dir,
    store,
    credentials,
    settings,
    llm,
    authorization,
    service,
    ctx: ctx as unknown as HostContext,
    emitEvent(name: string, ...args: unknown[]) {
      for (const listener of [...(eventListeners.get(name) ?? [])]) listener(...args)
    },
    async close() {
      service.detachCredentials(credentials.raw)
      await store.close()
      await rm(dir, { recursive: true, force: true })
    },
  }
}

function linkFailure(
  h: Harness,
  provider: string,
  session: string,
  keyId: string | undefined,
  failure: object,
  used = true,
): void {
  ;(h.service as any).recordStreamAttempt(provider, session, keyId, used, failure)
}

function streamFailure(
  h: Harness,
  provider: string,
  session: string,
  failure: object,
): AsyncIterable<unknown> {
  return h.service.streamListener(
    { provider, model: 'model', sessionId: session, messages: [] },
    async function* () {
      // Resolve inside the wrapped scope so the broker marks this request as
      // having actually used a managed credential.
      await h.credentials.raw.resolve(h.store.provider(provider)!.brokerRef)
      yield { type: 'finish', reason: { kind: 'error', failure } }
    } as any,
  )
}

async function consume(iterable: AsyncIterable<unknown>): Promise<void> {
  for await (const _chunk of iterable) {
    // consume
  }
}

interface PluginHarness {
  dir: string
  credentials: { raw: any; refs: Map<string, string> }
  settings: any
  llm: any
  service: KeysManagerService
  /** Typert contributions the plugin registered through `apply()`. */
  typertRegistrations: Array<{ package: string; face: string; invocations: Array<{ method: string; parameters: Array<{ name: string }> }> }>
  /** Run the installed waterfall for one event; `terminal` is the host fallback. */
  emit(name: string, payload: unknown, terminal: () => unknown): unknown
  close(): Promise<void>
}

/**
 * Install the real plugin through `apply()`, so waterfall regressions exercise
 * the same listeners the host installs instead of private service helpers.
 * State lives under a temp `DSH_HOME`; `close()` disposes effects in reverse
 * order and restores the environment.
 */
/**
 * Options for the model-routing modifier the host installs beside this plugin.
 * `provider` is what that modifier finally resolves the route to;
 * `shortCircuit` models an outer listener that answers without calling `next()`.
 */
interface PluginHarnessOptions {
  modelRouting?: { provider: string; shortCircuit?: boolean }
}

async function pluginHarness(options: PluginHarnessOptions = {}): Promise<PluginHarness> {
  const dir = await mkdtemp(join(tmpdir(), 'keys-manager-plugin-'))
  const previousHome = process.env.DSH_HOME
  process.env.DSH_HOME = dir
  const credentials = fakeCredentials({
    ZAI_CODING_CN_API_KEY: 'sk-existing-zai',
    DEEPSEEK_API_KEY: 'sk-existing-deepseek',
  })
  const settings = fakeSettings()
  const llm = fakeLlm()
  const cleanups: Array<() => unknown> = []
  const chains = new Map<string, Array<(payload: any, next: () => any) => any>>()
  // Registered BEFORE `apply()`, so it sits where the host's own model-selection
  // modifier sits: after this plugin's prepended observer, inside its `next()`.
  const routing = options.modelRouting
  if (routing !== undefined) {
    chains.set('agent/request', [(_payload: any, next: () => any) => {
      if (routing.shortCircuit === true) return { provider: routing.provider }
      next()
      return { provider: routing.provider }
    }])
  }
  const typertRegistrations: NonNullable<PluginHarness['typertRegistrations']> = []
  let service: KeysManagerService | undefined
  const ctx: any = {
    llm,
    credentials: credentials.raw,
    settings,
    typert: { register: (contribution: never) => { typertRegistrations.push(contribution); return () => {} } },
    logger: { warn() {}, info() {} },
    get(name: string) {
      if (name === 'credentials') return credentials.raw
      if (name === 'settings') return settings
      if (name === 'llm') return llm
      return undefined
    },
    effect(fn: () => unknown) {
      const cleanup = fn()
      if (typeof cleanup === 'function') cleanups.push(cleanup as () => unknown)
      return cleanup
    },
    inject(_deps: string[], fn: (child: unknown) => unknown) {
      const disposer = fn(ctx)
      if (typeof disposer === 'function') cleanups.push(disposer as () => unknown)
    },
    on(name: string, listener: (payload: any, next: () => any) => any, options?: boolean | { prepend?: boolean }) {
      const chain = chains.get(name) ?? []
      const prepend = options === true || (typeof options === 'object' && options !== null && options.prepend === true)
      if (prepend) chain.unshift(listener)
      else chain.push(listener)
      chains.set(name, chain)
      return () => {
        const list = chains.get(name)
        const index = list?.indexOf(listener) ?? -1
        if (index >= 0) list!.splice(index, 1)
      }
    },
    provide(name: string, value: unknown) {
      if (name === 'keysManager') service = value as KeysManagerService
      return () => {}
    },
  }
  apply(ctx as HostContext)
  if (service === undefined) throw new Error('plugin did not provide the keysManager service')
  return {
    dir,
    credentials,
    settings,
    llm,
    service,
    typertRegistrations,
    emit(name: string, payload: unknown, terminal: () => unknown): unknown {
      const chain = [...(chains.get(name) ?? [])]
      const call = (index: number): unknown =>
        index >= chain.length ? terminal() : chain[index](payload, () => call(index + 1))
      return call(0)
    },
    async close() {
      for (const cleanup of cleanups.reverse()) {
        const result = cleanup()
        if (result instanceof Promise) await result
      }
      if (previousHome === undefined) delete process.env.DSH_HOME
      else process.env.DSH_HOME = previousHome
      await rm(dir, { recursive: true, force: true })
    },
  }
}

test('provider state marks OAuth-only routes unsupported and lists extras', async () => {
  const h = await harness()
  try {
    const state = h.service.buildState()
    const zai = state.providers.find(provider => provider.provider === 'zai-coding-cn')!
    const codex = state.providers.find(provider => provider.provider === 'openai-codex')!
    const deepseek = state.providers.find(provider => provider.provider === 'deepseek-official')!
    const extra = state.providers.find(provider => provider.provider === 'deepinfra')!!
    const anthropic = state.providers.find(provider => provider.provider === 'anthropic')!
    const cloudflareGateway = state.providers.find(provider => provider.provider === 'cloudflare-ai-gateway')!
    const cloudflareWorkers = state.providers.find(provider => provider.provider === 'cloudflare-workers-ai')!
    const bedrock = state.providers.find(provider => provider.provider === 'amazon-bedrock')!
    assert.equal(zai.supported, true)
    assert.equal(zai.origin, 'dsh')
    assert.equal(extra.origin, 'plugin')
    assert.equal(anthropic.origin, 'dsh')
    assert.equal(bedrock.supported, false)
    assert.match(String(bedrock.reason), /AWS/)
    // The key-pool exclusion is mode-scoped: bedrock stays unreachable for
    // accounts too, while an OAuth-only route is account-adoptable.
    assert.equal(bedrock.accountSupported, false)
    assert.equal(codex.supported, false)
    assert.match(String(codex.reason), /OAuth/)
    assert.equal(codex.accountSupported, true)
    assert.equal(deepseek.supported, true)
    assert.equal(anthropic.supported, true)
    assert.equal(anthropic.accountSupported, true)
    assert.equal(cloudflareGateway.supported, false)
    assert.match(String(cloudflareGateway.reason), /Cloudflare/)
    assert.equal(cloudflareWorkers.supported, false)
    assert.match(String(cloudflareWorkers.reason), /Cloudflare/)
    assert.equal(extra.extra, true)
    assert.equal(extra.managed, false)
    assert.ok(state.providers.length > 10)
  } finally {
    await h.close()
  }
})

test('adoption imports the existing credential and points the profile at the broker', async () => {
  const h = await harness()
  try {
    const state = await h.service.adoptProvider('zai-coding-cn')
    const zai = state.providers.find(provider => provider.provider === 'zai-coding-cn')!
    assert.equal(zai.managed, true)
    assert.equal(zai.keyCount, 1)
    assert.equal(zai.keys[0].alias, 'Imported')
    assert.equal(zai.bindingHealthy, true)
    assert.match(zai.brokerRef!, /^KEYSMGR_ZAI_CODING_CN_/)
    const brokerRef = zai.brokerRef
    assert.equal(h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].apiKeyEnv, brokerRef)
    const keyRef = h.store.provider('zai-coding-cn')!.keys[0].ref
    assert.equal(h.credentials.refs.get(keyRef), 'sk-existing-zai')
    // The original credential is deliberately left in place for release.
    assert.equal(h.credentials.refs.get('ZAI_CODING_CN_API_KEY'), 'sk-existing-zai')
  } finally {
    await h.close()
  }
})

// MF1: account management is a capability distinct from key-pool support.
// An OAuth-only route (openai-codex) must be adoptable for accounts — as a
// managed provider with zero keys — while the key entry path stays refused.

test('an OAuth-only provider is adoptable for accounts with zero keys', async () => {
  const h = await harness()
  try {
    const state = await h.service.adoptProvider('openai-codex')
    const codex = state.providers.find(provider => provider.provider === 'openai-codex')!
    assert.equal(codex.managed, true)
    assert.equal(codex.keyCount, 0)
    assert.equal(codex.bindingHealthy, true)
    // Key-pool support stays refused for the adopted route; the account
    // capability is the separate verdict that made adoption possible.
    assert.equal(codex.supported, false)
    assert.match(String(codex.reason), /OAuth/)
    assert.equal(codex.accountSupported, true)
    // The route's credential is the OAuth grant: a broker reference here would
    // make pi-ai resolve an api-key that never exists (MISSING_CREDENTIAL).
    const profile = h.settings.valueOf('llm-pi-ai').providers['openai-codex']
    assert.equal(profile?.apiKeyEnv, undefined)
    assert.equal(profile !== undefined && 'apiKeyEnv' in profile, false)
  } finally {
    await h.close()
  }
})

// A catalog route has no profile until something configures it, so adoption
// materializes one from the installed catalog. Without it the connection test
// refuses before sending ("no settings profile yet") and Models shows a route
// with nothing to select.

test('adopting a catalog route materializes the profile its test needs', async () => {
  const h = await harness()
  try {
    const state = await h.service.adoptProvider('xai')
    const xai = state.providers.find(provider => provider.provider === 'xai')!
    assert.equal(xai.managed, true)
    assert.equal(xai.models.length, 2)
    const profile = h.settings.valueOf('llm-pi-ai').providers.xai
    assert.deepEqual(profile.models, [
      { id: 'discovered-chat', name: 'Discovered Chat', contextWindow: 128000, maxTokens: 8192, input: ['text'] },
      { id: 'discovered-vision', name: 'Discovered Vision', input: ['text', 'image'] },
    ])
    // The route is account-served, so the materialized profile must name no
    // credential: a broker reference here would shadow the stored grant.
    assert.equal('apiKeyEnv' in profile, false)
  } finally {
    await h.close()
  }
})

// The catalog call can run for seconds, and the user can save the route in
// Models in that window. Their profile wins: no field of it is replaced.
test('a profile saved while the catalog call is outstanding is never overwritten', async () => {
  const h = await harness()
  try {
    let releaseCatalog: ((models: unknown[]) => void) | undefined
    h.llm.discoverModels = () => new Promise(resolve => { releaseCatalog = resolve as (models: unknown[]) => void })
    const adopting = h.service.adoptProvider('xai')
    await eventually(() => assert.equal(typeof releaseCatalog, 'function'))
    h.settings.valueOf('llm-pi-ai').providers.xai = {
      apiKeyEnv: 'XAI_USER_REF',
      baseURL: 'https://user.example/v1',
      models: [{ id: 'user-model' }],
    }
    releaseCatalog!([{ id: 'discovered-chat', name: 'Discovered Chat' }])
    await adopting
    assert.deepEqual(h.settings.valueOf('llm-pi-ai').providers.xai, {
      apiKeyEnv: 'XAI_USER_REF',
      baseURL: 'https://user.example/v1',
      models: [{ id: 'user-model' }],
    })
  } finally {
    await h.close()
  }
})

// The same window with a profile that carries no models: the user owns the
// node, so only the missing field is filled and adoption says nothing.
test('a model-less profile saved during the catalog call gets models filled', async () => {
  const h = await harness()
  try {
    let releaseCatalog: ((models: unknown[]) => void) | undefined
    h.llm.discoverModels = () => new Promise(resolve => { releaseCatalog = resolve as (models: unknown[]) => void })
    const adopting = h.service.adoptProvider('xai')
    await eventually(() => assert.equal(typeof releaseCatalog, 'function'))
    h.settings.valueOf('llm-pi-ai').providers.xai = { apiKeyEnv: 'XAI_USER_REF' }
    releaseCatalog!([{ id: 'discovered-chat', name: 'Discovered Chat' }])
    const state = await adopting
    assert.deepEqual(h.settings.valueOf('llm-pi-ai').providers.xai, {
      apiKeyEnv: 'XAI_USER_REF',
      models: [{ id: 'discovered-chat', name: 'Discovered Chat' }],
    })
    assert.doesNotMatch(state.warnings.join('\n'), /adopted without a Models profile/)
  } finally {
    await h.close()
  }
})

// Rollback owns only the node it wrote. A user save landing between the
// materialization and the refused binding must survive the rollback.
test('a refused binding never deletes a profile saved after materialization', async () => {
  const h = await harness()
  try {
    h.credentials.refs.set('XAI_API_KEY', 'sk-xai-user')
    const originalMutate = h.settings.mutate.bind(h.settings)
    h.settings.mutate = async (ns: string, ops: any[], revision?: number) => {
      if (ops.some((op: any) => op.path[op.path.length - 1] === 'apiKeyEnv')) throw new Error('revision conflict')
      return originalMutate(ns, ops, revision)
    }
    // Hold the projection read so the user-save window is deterministic.
    h.credentials.raw.readRecordDelayMs = 120
    const adopting = h.service.adoptProvider('xai')
    await eventually(() => assert.notEqual(h.settings.valueOf('llm-pi-ai').providers.xai, undefined))
    h.settings.valueOf('llm-pi-ai').providers.xai = {
      apiKeyEnv: 'XAI_USER_REF',
      baseURL: 'https://user.example/v1',
      models: [{ id: 'user-model' }],
    }
    await assert.rejects(adopting, /refused the credential binding write/)
    assert.deepEqual(h.settings.valueOf('llm-pi-ai').providers.xai, {
      apiKeyEnv: 'XAI_USER_REF',
      baseURL: 'https://user.example/v1',
      models: [{ id: 'user-model' }],
    })
    assert.equal(h.store.provider('xai'), undefined)
  } finally {
    await h.close()
  }
})


test('a catalog the seam cannot describe leaves the adoption without a profile', async () => {
  const h = await harness()
  try {
    vi.spyOn(h.llm, 'discoverModels').mockRejectedValue(new Error('no model discovery is registered'))
    const state = await h.service.adoptProvider('xai')
    assert.equal(state.providers.find(provider => provider.provider === 'xai')!.managed, true)
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.xai, undefined)
    assert.match(state.warnings.join('\n'), /configure a model for it before testing/)
  } finally {
    await h.close()
  }
})

test('release keeps a materialized profile and only clears its credential reference', async () => {
  const h = await harness()
  try {
    h.credentials.refs.set('XAI_API_KEY', 'sk-xai-user')
    await h.service.adoptProvider('xai')
    const brokerRef = h.store.provider('xai')!.brokerRef
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.xai.apiKeyEnv, brokerRef)
    await h.service.releaseProvider('xai')
    const profile = h.settings.valueOf('llm-pi-ai').providers.xai
    assert.equal(profile.models.length, 2)
    assert.equal('apiKeyEnv' in profile, false)
    assert.equal(h.service.getState().providers.find(provider => provider.provider === 'xai')!.managed, false)
  } finally {
    await h.close()
  }
})

// Adoption writes the materialized profile only after the imported credential
// exists: a failed import must not leave a Models profile with no managed
// record to roll it back.
test('a failed import leaves no materialized profile behind', async () => {
  const h = await harness()
  try {
    h.credentials.raw.failResolve = true
    await assert.rejects(() => h.service.adoptProvider('xai'), /Could not read credential/)
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.xai, undefined)
    assert.equal(h.store.provider('xai'), undefined)
  } finally {
    await h.close()
  }
})

// The rollback branch owns the other side of that atomicity: a binding write
// the pool's serving shape requires is refused after the profile was created.
test('a refused binding write removes the profile the adoption created', async () => {
  const h = await harness()
  try {
    h.credentials.refs.set('XAI_API_KEY', 'sk-xai-user')
    const originalMutate = h.settings.mutate.bind(h.settings)
    h.settings.mutate = async (ns: string, ops: any[], revision?: number) => {
      if (ops.some((op: any) => op.path[op.path.length - 1] === 'apiKeyEnv')) throw new Error('revision conflict')
      return originalMutate(ns, ops, revision)
    }
    await assert.rejects(() => h.service.adoptProvider('xai'), /refused the credential binding write/)
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.xai, undefined)
    assert.equal(h.store.provider('xai'), undefined)
  } finally {
    await h.close()
  }
})

// An adoption that predates profile materialization cannot be re-adopted (the
// route is already managed), so the row test itself rebuilds what it needs.
test('a row test rebuilds the catalog profile an older adoption left missing', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('xai')
    const rowId = await signInThroughFlow(h, 'xai')
    const record = h.store.provider('xai')!
    // The documented state of a pre-fix installation: managed, no profile.
    delete h.settings.valueOf('llm-pi-ai').providers.xai
    record.createdProfile = false
    record.hadProfile = false
    record.models = []
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      yield { type: 'finish', reason: { kind: 'max-tokens' } }
    } as any)
    const result = await h.service.testKey('xai', rowId)
    assert.equal(result.ok, true, String(result.error))
    const profile = h.settings.valueOf('llm-pi-ai').providers.xai
    assert.equal(profile.models.length, 2)
    assert.equal('apiKeyEnv' in profile, false)
  } finally {
    await h.close()
  }
})

// The other pre-fix key-pool shape: a profile carried over from Models that
// carries the binding but no models. The test fills models and keeps the
// binding instead of refusing with "No model is configured".
test('a row test fills models into a carried-over key profile and keeps its binding', async () => {
  const h = await harness()
  try {
    h.credentials.refs.set('XAI_API_KEY', 'sk-xai-user')
    await h.service.adoptProvider('xai')
    const record = h.store.provider('xai')!
    h.settings.valueOf('llm-pi-ai').providers.xai = { apiKeyEnv: record.brokerRef }
    let calls = 0
    h.llm.stream = (options: Record<string, any>) => {
      calls += 1
      return h.service.streamListener(options as any, async function* () {
        yield { type: 'finish', reason: { kind: 'max-tokens' } }
      } as any)
    }
    const result = await h.service.testKey('xai', record.keys[0].id)
    // The fill has to reach the wire: no refusal before a request leaves,
    // whatever that request itself reports.
    assert.ok(calls > 0, 'the test was refused before sending')
    assert.doesNotMatch(String(result.error ?? ''), /No model is configured/)
    const profile = h.settings.valueOf('llm-pi-ai').providers.xai
    assert.equal(profile.models.length, 2)
    assert.equal(profile.apiKeyEnv, record.brokerRef)
  } finally {
    await h.close()
  }
})

// The pre-fix key-pool shape with no profile at all: the rebuild must also
// restore the binding the pool needs, or the test refuses before sending.
test('a row test rebuilds a missing profile and binds a pre-fix key route', async () => {
  const h = await harness()
  try {
    h.credentials.refs.set('XAI_API_KEY', 'sk-xai-user')
    await h.service.adoptProvider('xai')
    const record = h.store.provider('xai')!
    delete h.settings.valueOf('llm-pi-ai').providers.xai
    record.createdProfile = false
    record.hadProfile = false
    record.models = []
    let calls = 0
    h.llm.stream = (options: Record<string, any>) => {
      calls += 1
      return h.service.streamListener(options as any, async function* () {
        yield { type: 'finish', reason: { kind: 'max-tokens' } }
      } as any)
    }
    const result = await h.service.testKey('xai', record.keys[0].id)
    assert.ok(calls > 0, 'the test was refused before sending')
    assert.doesNotMatch(String(result.error ?? ''), /No model is configured|not served by its API-key pool/)
    const profile = h.settings.valueOf('llm-pi-ai').providers.xai
    assert.equal(profile.models.length, 2)
    assert.equal(profile.apiKeyEnv, record.brokerRef)
  } finally {
    await h.close()
  }
})

test('beginAccountLogin succeeds on an adopted OAuth-only provider', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('openai-codex')
    const codexGrantKey = 'llm-pi-ai/openai-codex'
    h.credentials.records.set(codexGrantKey, grantPayload({ accountId: 'acc-codex', email: 'codex@example.com' }))
    const view = await h.service.beginAccountLogin('openai-codex', 'Codex account')
    h.emitEvent('authorization/settled', codexGrantKey, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'ready'))
    const row = h.store.provider('openai-codex')!.keys.find(key => key.kind === 'oauth')!
    assert.equal(row.oauth!.provider, 'openai-codex')
    assert.equal(row.oauth!.accountId, 'acc-codex')
    assert.equal(h.credentials.records.has(row.oauth!.grantRef), true)
  } finally {
    await h.close()
  }
})

test('Add key stays refused on an adopted OAuth-only provider', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('openai-codex')
    await assert.rejects(
      () => h.service.addKey('openai-codex', 'second', 'sk-second'),
      /OAuth|API key|API-key/,
    )
    assert.equal(h.store.provider('openai-codex')!.keys.length, 0)
  } finally {
    await h.close()
  }
})

/**
 * Drive one real sign-in through the seam: pi-ai commits the provider grant
 * (`llm-pi-ai/<provider>`), the manager harvests it into an account row and
 * claims the projection. Returns the harvested row id.
 */
async function signInThroughFlow(h: Harness, provider: string): Promise<string> {
  const grantKey = `llm-pi-ai/${provider}`
  h.credentials.records.set(grantKey, grantPayload())
  const view = await h.service.beginAccountLogin(provider)
  h.emitEvent('authorization/settled', grantKey, 'authorized')
  h.authorization.pending!.resolve({ status: 'authorized' })
  await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'ready'))
  return h.service.getAccountAttempt(view.id)!.accountId!
}

// The reported failure: adoption bound the pi-ai profile to the broker
// (`apiKeyEnv = KEYSMGR_OPENAI_CODEX_A220D4`) on a route whose credential is
// an OAuth grant. pi-ai resolves a named credential synchronously and throws
// MISSING_CREDENTIAL when the seam cannot answer it, instead of falling
// through to its own stored grant.

test('an OAuth-only route resolves through its grant, never MISSING_CREDENTIAL', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('openai-codex')
    const rowId = await signInThroughFlow(h, 'openai-codex')
    const provider = h.store.provider('openai-codex')!
    assert.ok(provider.keys.some(key => key.id === rowId && key.kind === 'oauth'))
    const codex = h.service.getState().providers.find(entry => entry.provider === 'openai-codex')!
    assert.equal(codex.bindingHealthy, true)
    // pi-ai's own rule, applied to the live profile: naming no credential is
    // what lets the stored grant serve; a named one would have to resolve
    // through the credential seam.
    const ref = h.settings.valueOf('llm-pi-ai').providers['openai-codex']?.apiKeyEnv
    assert.equal(ref, undefined)
  } finally {
    await h.close()
  }
})

test('a hand-edited apiKeyEnv equal to the adoption original survives startup', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    const record = h.store.provider('zai-coding-cn')!
    const profile = h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn']
    assert.equal(profile.apiKeyEnv, record.brokerRef)
    assert.equal(record.originalApiKeyEnv, 'ZAI_CODING_CN_API_KEY')
    // The user takes the profile back in Models. The value is exactly the
    // reference adoption replaced, so an exception scoped to
    // `originalApiKeyEnv` instead of to adoption would silently re-bind it.
    profile.apiKeyEnv = 'ZAI_CODING_CN_API_KEY'
    const restarted = new KeysManagerService(h.ctx as unknown as HostContext, h.store)
    // The startup repair is entirely in-memory; one macrotask turn settles it.
    await new Promise(resolve => setTimeout(resolve, 20))
    const repaired = h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn']
    assert.equal(repaired.apiKeyEnv, 'ZAI_CODING_CN_API_KEY')
    assert.notEqual(repaired.apiKeyEnv, record.brokerRef)
    // The take-back stays visible: no heal, no cleared verdict or warning.
    const zai = restarted.getState().providers.find(entry => entry.provider === 'zai-coding-cn')!
    assert.equal(zai.bindingHealthy, false)
    assert.match(String(zai.warning), /Re-adopt/)
  } finally {
    await h.close()
  }
})

// The pre-fix build wrote the broker reference unconditionally at adoption, so
// an existing installation still carries that state. Startup repairs it
// through the same binding authority instead of leaving the route broken.

test('startup self-heal removes a legacy broker reference from a credential-less OAuth route', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('openai-codex')
    // The reference is deterministic (brokerRefFor), so this document is
    // exactly what a pre-fix build left behind.
    const legacy = h.store.provider('openai-codex')!.brokerRef
    h.settings.valueOf('llm-pi-ai').providers['openai-codex'] = { apiKeyEnv: legacy }
    assert.equal(h.settings.valueOf('llm-pi-ai').providers['openai-codex'].apiKeyEnv, legacy)
    const restarted = new KeysManagerService(h.ctx as unknown as HostContext, h.store)
    await eventually(() => assert.equal(h.settings.valueOf('llm-pi-ai').providers['openai-codex'].apiKeyEnv, undefined))
    const codex = restarted.getState().providers.find(entry => entry.provider === 'openai-codex')!
    assert.equal(codex.bindingHealthy, true)
    assert.equal(String(codex.warning ?? '').includes('Re-adopt'), false)
  } finally {
    await h.close()
  }
})

test('a refused binding write surfaces a user warning and never throws', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('openai-codex')
    const legacy = h.store.provider('openai-codex')!.brokerRef
    h.settings.valueOf('llm-pi-ai').providers['openai-codex'] = { apiKeyEnv: legacy }
    // The repair needs a write, and this profile refuses every one.
    h.settings.writable = false
    const restarted = new KeysManagerService(h.ctx as unknown as HostContext, h.store)
    await new Promise(resolve => setTimeout(resolve, 20))
    // The route keeps the reference it had: nothing was repaired…
    assert.equal(h.settings.valueOf('llm-pi-ai').providers['openai-codex'].apiKeyEnv, legacy)
    // …and the refusal reaches the user, not only the log.
    const warnings = restarted.getState().warnings.join('\n')
    assert.match(warnings, /credential reference for openai-codex was not updated/)
    assert.match(warnings, /read-only/)
  } finally {
    await h.close()
  }
})

test('a settings mount landing after hydration still heals the binding', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('openai-codex')
    const legacy = h.store.provider('openai-codex')!.brokerRef
    h.settings.valueOf('llm-pi-ai').providers['openai-codex'] = { apiKeyEnv: legacy }
    // A service constructed before the settings service is mounted cannot
    // read a profile, so its startup pass has nothing to repair…
    const ctxWithoutSettings = {
      ...(h.ctx as unknown as Record<string, unknown>),
      get: (name: string) => (name === 'settings' ? undefined : (h.ctx as unknown as { get: (key: string) => unknown }).get(name)),
    } as unknown as HostContext
    const restarted = new KeysManagerService(ctxWithoutSettings, h.store)
    await new Promise(resolve => setTimeout(resolve, 20))
    assert.equal(h.settings.valueOf('llm-pi-ai').providers['openai-codex'].apiKeyEnv, legacy)
    // QC N3: a settings service that is merely not mounted yet is a not-yet,
    // so the constructor pass stays silent instead of warning about a route
    // the mount heals a moment later. (The read-only note is buildState's own
    // statement about the unreadable snapshot, not a repair failure.)
    assert.deepEqual(restarted.getState().warnings.filter(message => /credential reference/.test(message)), [])
    // …and the mount seam retries the same repair in this process instead of
    // leaving the route broken until the next start.
    restarted.attachSettings(h.settings)
    await eventually(() => assert.equal(h.settings.valueOf('llm-pi-ai').providers['openai-codex'].apiKeyEnv, undefined))
    assert.deepEqual(restarted.getState().warnings.filter(message => /credential reference/.test(message)), [])
  } finally {
    await h.close()
  }
})

test('a mixed route un-binds on projection and re-binds on demotion', async () => {
  const h = await harness()
  try {
    const adopted = await h.service.adoptProvider('anthropic')
    const brokerRef = h.store.provider('anthropic')!.brokerRef
    assert.equal(adopted.providers.find(entry => entry.provider === 'anthropic')!.bindingHealthy, true)
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv, brokerRef)
    await signInThroughFlow(h, 'anthropic')
    // The grant is the serving credential now: a broker reference would make
    // pi-ai read the key pool instead of the projection.
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv, undefined)
    assert.equal(h.service.getState().providers.find(entry => entry.provider === 'anthropic')!.bindingHealthy, true)
    await h.service.fallbackToKeys('anthropic')
    // Demotion hands the route back to the surviving key pool.
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv, brokerRef)
    assert.equal(h.service.getState().providers.find(entry => entry.provider === 'anthropic')!.bindingHealthy, true)
  } finally {
    await h.close()
  }
})

test('a key-capable route binds only once its pool holds a key', async () => {
  const h = await harness()
  try {
    // No importable credential exists for this route, so adoption starts with
    // an empty pool: a broker reference there would name a credential nothing
    // can resolve until a key is added.
    const adopted = await h.service.adoptProvider('openrouter')
    const openrouter = adopted.providers.find(entry => entry.provider === 'openrouter')!
    assert.equal(openrouter.keyCount, 0)
    assert.equal(openrouter.bindingHealthy, true)
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.openrouter?.apiKeyEnv, undefined)
    await h.service.addKey('openrouter', 'mine', 'sk-or-secret')
    const record = h.store.provider('openrouter')!
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.openrouter.apiKeyEnv, record.brokerRef)
    assert.equal(h.service.getState().providers.find(entry => entry.provider === 'openrouter')!.bindingHealthy, true)
  } finally {
    await h.close()
  }
})

test('a hand-edited apiKeyEnv is never rewritten by the binding sync', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    const profile = h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn']
    // The user took the profile back in Models.
    profile.apiKeyEnv = 'MY_OWN_REF'
    // Adding a key is a bind-direction sync through a public call site.
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    assert.equal(profile.apiKeyEnv, 'MY_OWN_REF')
    const zai = h.service.getState().providers.find(entry => entry.provider === 'zai-coding-cn')!
    assert.equal(zai.bindingHealthy, false)
  } finally {
    await h.close()
  }
})

/** Park the first settings mutation of `h` before it applies, then release it. */
function parkSettingsMutation(h: Harness): { parked: Promise<void>; release: () => void } {
  const settings = h.settings
  const realMutate = settings.mutate.bind(settings)
  let release!: () => void
  const gate = new Promise<void>(resolve => { release = resolve })
  let markParked!: () => void
  const parked = new Promise<void>(resolve => { markParked = resolve })
  let parkedOnce = false
  settings.mutate = async (ns: string, ops: any[], revision?: number) => {
    if (!parkedOnce) {
      parkedOnce = true
      markParked()
      await gate
    }
    return realMutate(ns, ops, revision)
  }
  return { parked, release }
}

// Round-31 review (P1): `settings.mutate` is asynchronous, so the serving
// source can flip after the pre-write gates but before the write commits. A
// repair can start binding an unbound key-pool route; a native OAuth write is
// classified foreign and its unbind observes the still-unbound profile as
// already correct; then the older bind commits — leaving the broker reference
// over a projection that serves ahead of it, with nothing left to re-derive it.

test('a binding write that settles after the serving source flipped is corrected (P1)', async () => {
  const h = await harness()
  try {
    // Adopted with an empty pool: the route is unbound until a pool row exists.
    await h.service.adoptProvider('openrouter')
    const record = h.store.provider('openrouter')!
    record.keys.push({
      id: 'k_pool',
      alias: 'pool',
      ref: 'KEYSMGR_OPENROUTER_POOL',
      kind: 'api-key',
      enabled: true,
      createdAt: Date.now(),
      lastUsedAt: 0,
      cooldownUntil: 0,
      lastFailureAt: 0,
      lastFailureCode: '',
      failureLevel: 0,
      consecutiveFailures: 0,
      totalUses: 0,
      totalFailures: 0,
      valueMissing: false,
      importedFrom: null,
      oauth: null,
    })
    h.store.touch()
    const mutate = parkSettingsMutation(h)
    // The repair starts binding the pool and parks inside the mutation.
    const bind = (h.service as unknown as { syncBrokerBinding: (provider: string) => Promise<boolean> })
      .syncBrokerBinding('openrouter')
    await mutate.parked
    // A native OAuth write lands the projection while the bind is in flight.
    h.credentials.records.set('llm-pi-ai/openrouter', grantPayload({ accountId: 'acc-native', email: 'native@example.com' }))
    h.credentials.emitRecordUpdated('llm-pi-ai/openrouter')
    await drainGrantChain(h, 'openrouter')
    // Its classification saw the still-unbound profile, so it wrote nothing.
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.openrouter?.apiKeyEnv, undefined)
    mutate.release()
    assert.equal(await bind, true)
    // The settled state no longer matches the serving source: the broker
    // reference the older write committed must go.
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.openrouter?.apiKeyEnv, undefined)
    assert.equal(h.credentials.records.has('llm-pi-ai/openrouter'), true)
    assert.equal(h.service.getState().providers.find(entry => entry.provider === 'openrouter')!.bindingHealthy, true)
  } finally {
    await h.close()
  }
})

test('release keeps the pre-adoption apiKeyEnv when an oauth row precedes the key', async () => {
  const h = await harness()
  try {
    // A stale pre-adoption reference plus one usable api-key credential: the
    // pool starts unbound, the user signs in first and adds a key afterwards,
    // so the rows are ordered [oauth, api-key].
    h.settings.valueOf('llm-pi-ai').providers.xai = { apiKeyEnv: 'XAI_LEGACY_REF' }
    h.credentials.refs.set('XAI_API_KEY', 'sk-xai-user')
    await h.service.adoptProvider('xai')
    const record = h.store.provider('xai')!
    assert.equal(record.originalApiKeyEnv, 'XAI_LEGACY_REF')
    const brokerRef = record.brokerRef
    await signInThroughFlow(h, 'xai')
    // Drop the imported key while the projection serves, then add one back:
    // the account row stays first in the pool.
    const imported = record.keys.find(key => key.kind === 'api-key')!
    await h.service.deleteKey('xai', imported.id)
    await h.service.addKey('xai', 'mine', 'sk-xai-user-2')
    // Demotion hands the route back to the pool, so release takes the restore
    // path (the profile is bound again at that point).
    await h.service.fallbackToKeys('xai')
    assert.deepEqual(record.keys.map(key => key.kind), ['oauth', 'api-key'])
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.xai.apiKeyEnv, brokerRef)
    await h.service.releaseProvider('xai')
    // The demotion inside the deletion loop must not re-point the released
    // profile at the broker: that would let the closing unbind strip the
    // reference the user had before adoption.
    const released = h.settings.valueOf('llm-pi-ai').providers.xai
    assert.equal(released.apiKeyEnv, 'XAI_LEGACY_REF')
    assert.equal(h.store.provider('xai'), undefined)
  } finally {
    await h.close()
  }
})

test('the credential broker answers per request, lists without moving state, and refuses overwrite', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    const provider = h.store.provider('zai-coding-cn')!
    const first = provider!.keys[0]
    const listHit = await h.credentials.raw.resolve(provider.brokerRef)
    assert.equal(listHit!.value, 'sk-existing-zai')
    const requestHit = await (h.service as any).als.run({ provider: 'zai-coding-cn', keyValue: 'sk-request-scoped' }, () => h.credentials.raw.resolve(provider.brokerRef))
    assert.equal(requestHit!.value, 'sk-request-scoped')
    const noKey = await (h.service as any).als.run({ provider: 'zai-coding-cn', keyValue: null }, () => h.credentials.raw.resolve(provider.brokerRef))
    assert.equal(noKey, undefined)
    const description = await h.credentials.raw.describe(provider.brokerRef)
    assert.deepEqual(description, { configured: true, source: 'keys-manager', writable: false })
    await assert.rejects(() => h.credentials.raw.set(provider.brokerRef, 'nope'), /managed by Keys Manager/)
    await assert.rejects(() => h.credentials.raw.unset(provider.brokerRef), /managed by Keys Manager/)
    // The password is not exposed in state.
    const persisted = JSON.stringify(h.service.buildState())
    assert.ok(!persisted.includes('sk-existing-zai'))
    assert.ok(first.ref)
  } finally {
    await h.close()
  }
})

test('sticky sessions round-robin across keys and pause shifts new sessions', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    let state = await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    const provider = h.store.provider('zai-coding-cn')!
    const [first, second] = provider!.keys
    const a = await h.service.selectKey('zai-coding-cn', 'session-a')
    const b = await h.service.selectKey('zai-coding-cn', 'session-b')
    const aAgain = await h.service.selectKey('zai-coding-cn', 'session-a')
    assert.equal(a.key!.id, first.id)
    assert.equal(b.key!.id, second.id)
    assert.equal(aAgain.key!.id, first.id)
    await h.service.updateKey('zai-coding-cn', first.id, { enabled: false })
    const c = await h.service.selectKey('zai-coding-cn', 'session-c')
    assert.equal(c.key!.id, second.id)
    state = h.service.getState()
    assert.equal(state.providers.find(entry => entry.provider === 'zai-coding-cn')!.status, 'active')
  } finally {
    await h.close()
  }
})

test('retry budget, key switch, cooldown, and success reset', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    const provider = h.store.provider('zai-coding-cn')!
    const [first, second] = provider!.keys
    const selection = await h.service.selectKey('zai-coding-cn', 'session-fail')
    assert.equal(selection.key!.id, first.id)
    const payload = {
      provider: 'zai-coding-cn',
      turn: 1,
      step: 1,
      failure: { code: 'RATE_LIMIT', message: 'busy' },
      signal: { aborted: false },
      agent: { session: { id: 'session-fail' } },
    } as unknown as RequestErrorPayload;
    ;(h.service as any).recordFailure('zai-coding-cn', 'session-fail', first.id, payload.failure, true)
    linkFailure(h, 'zai-coding-cn', 'session-fail', first.id, payload.failure)
    const retryOne = await h.service.requestErrorListener(payload, async () => undefined)
    assert.deepEqual(retryOne, { kind: 'retry' })
    ;(h.service as any).recordFailure('zai-coding-cn', 'session-fail', first.id, payload.failure, true)
    ;(h.service as any).recordStreamAttempt('zai-coding-cn', 'session-fail', first.id, true)
    const retryTwo = await h.service.requestErrorListener(payload, async () => undefined)
    assert.deepEqual(retryTwo, { kind: 'retry' })
    ;(h.service as any).recordFailure('zai-coding-cn', 'session-fail', first.id, payload.failure, true)
    ;(h.service as any).recordStreamAttempt('zai-coding-cn', 'session-fail', first.id, true)
    const retryThree = await h.service.requestErrorListener(payload, async () => undefined)
    assert.deepEqual(retryThree, { kind: 'retry' })
    assert.ok(first.cooldownUntil > Date.now() - 1000)
    const binding = h.store.binding('session-fail', 'zai-coding-cn')!
    assert.equal(binding!.keyId, second.id)
    // A successful request on the new key clears retry accounting.
    ;(h.service as any).recordSuccess('zai-coding-cn', 'session-fail', second.id)
    assert.equal(h.store.binding('session-fail', 'zai-coding-cn')!.keyId, second.id)
    const after = h.service.getState()
    const view = after.providers.find(entry => entry.provider === 'zai-coding-cn')!
    assert.equal(view.keys.find(key => key.id === first.id)!.status, 'cooling')
  } finally {
    await h.close()
  }
})

test('a virtual fallback provider cools the managed key that served the inner request', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    const provider = h.store.provider('zai-coding-cn')!
    const key = provider.keys[0]
    const failure = { code: 'QUOTA', message: 'usage limit reached' }
    await h.service.selectKey('zai-coding-cn', 'session-chain')
    ;(h.service as any).recordStreamAttempt('zai-coding-cn', 'session-chain', key.id, true, failure)
    const next = vi.fn(async () => undefined)
    const result = await h.service.requestErrorListener({
      provider: 'FallbacksChain',
      turn: 1,
      step: 1,
      failure,
      signal: { aborted: false },
      agent: { session: { id: 'session-chain' } },
    } as unknown as RequestErrorPayload, next)
    assert.equal(result, undefined)
    assert.equal(next.mock.calls.length, 1)
    assert.ok(key.cooldownUntil > Date.now())
    assert.equal(key.lastFailureCode, 'QUOTA')
    assert.equal(h.store.binding('session-chain', 'zai-coding-cn')!.keyId, key.id)
  } finally {
    await h.close()
  }
})

test('a virtual fallback provider ignores an external-credential attempt', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    const provider = h.store.provider('zai-coding-cn')!
    const key = provider.keys[0]
    const failure = { code: 'QUOTA', message: 'usage limit reached' }
    await h.service.selectKey('zai-coding-cn', 'session-chain-external')
    ;(h.service as any).recordStreamAttempt('zai-coding-cn', 'session-chain-external', key.id, false, failure)
    const next = vi.fn(async () => undefined)
    const result = await h.service.requestErrorListener({
      provider: 'FallbacksChain',
      turn: 1,
      step: 1,
      failure,
      signal: { aborted: false },
      agent: { session: { id: 'session-chain-external' } },
    } as unknown as RequestErrorPayload, next)
    assert.equal(result, undefined)
    assert.equal(next.mock.calls.length, 1)
    assert.equal(key.cooldownUntil, 0)
  } finally {
    await h.close()
  }
})

test('a virtual fallback provider cools a key on a mismatched managed route', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    const provider = h.store.provider('zai-coding-cn')!
    const key = provider.keys[0]
    const failure = { code: 'QUOTA', message: 'usage limit reached' }
    const selection = await h.service.selectKey('zai-coding-cn', 'session-chain-mismatch')
    assert.equal(selection.key!.id, key.id)
    // The user took the profile back: the managed provider now reports
    // bindingState 'mismatch' while the manager still holds the key row.
    h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].apiKeyEnv = 'ZAI_CODING_CN_API_KEY'
    assert.equal(h.service.getState().providers.find(entry => entry.provider === 'zai-coding-cn')!.bindingHealthy, false)
    ;(h.service as any).recordStreamAttempt('zai-coding-cn', 'session-chain-mismatch', key.id, true, failure)
    const bindingBefore = h.store.binding('session-chain-mismatch', 'zai-coding-cn')!
    const next = vi.fn(async () => undefined)
    const result = await h.service.requestErrorListener({
      provider: 'zai-coding-cn',
      turn: 1,
      step: 1,
      failure,
      signal: { aborted: false },
      agent: { session: { id: 'session-chain-mismatch' } },
    } as unknown as RequestErrorPayload, next)
    assert.equal(result, undefined)
    assert.equal(next.mock.calls.length, 1)
    assert.ok(key.cooldownUntil > Date.now())
    assert.equal(key.lastFailureCode, 'QUOTA')
    assert.equal(h.store.binding('session-chain-mismatch', 'zai-coding-cn')!.keyId, bindingBefore.keyId)
  } finally {
    await h.close()
  }
})

test('a virtual fallback provider consumes the linked attempt once', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    const key = h.store.provider('zai-coding-cn')!.keys[0]
    const failure = { code: 'QUOTA', message: 'usage limit reached' }
    await h.service.selectKey('zai-coding-cn', 'session-chain-once')
    ;(h.service as any).recordStreamAttempt('zai-coding-cn', 'session-chain-once', key.id, true, failure)
    const payload = {
      provider: 'FallbacksChain',
      turn: 1,
      step: 1,
      failure,
      signal: { aborted: false },
      agent: { session: { id: 'session-chain-once' } },
    } as unknown as RequestErrorPayload
    assert.equal(await h.service.requestErrorListener(payload, async () => undefined), undefined)
    assert.ok(key.cooldownUntil > Date.now())
    // Reset the markFailure dedupe window: only the consumed link can suppress
    // a second cooling observation now.
    key.cooldownUntil = 0
    key.failureLevel = 0
    key.lastFailureAt = 0
    const markFailure = vi.spyOn(h.service as any, 'markFailure')
    const next = vi.fn(async () => undefined)
    assert.equal(await h.service.requestErrorListener(payload, next), undefined)
    assert.equal(next.mock.calls.length, 1)
    assert.equal(key.cooldownUntil, 0)
    assert.equal(markFailure.mock.calls.length, 0)
    markFailure.mockRestore()
  } finally {
    await h.close()
  }
})

test('a virtual fallback provider ignores a linked attempt whose provider is unmanaged', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    const key = h.store.provider('zai-coding-cn')!.keys[0]
    const failure = { code: 'QUOTA', message: 'usage limit reached' }
    await h.service.selectKey('zai-coding-cn', 'session-chain-route')
    ;(h.service as any).recordStreamAttempt('unmanaged-route', 'session-chain-route', key.id, true, failure)
    const markFailure = vi.spyOn(h.service as any, 'markFailure')
    const next = vi.fn(async () => undefined)
    const result = await h.service.requestErrorListener({
      provider: 'FallbacksChain',
      turn: 1,
      step: 1,
      failure,
      signal: { aborted: false },
      agent: { session: { id: 'session-chain-route' } },
    } as unknown as RequestErrorPayload, next)
    assert.equal(result, undefined)
    assert.equal(next.mock.calls.length, 1)
    assert.equal(key.cooldownUntil, 0)
    assert.equal(markFailure.mock.calls.length, 0)
    markFailure.mockRestore()
  } finally {
    await h.close()
  }
})

test('request-shaped failures are delegated without cooling a key', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    const provider = h.store.provider('zai-coding-cn')!
    const selection = await h.service.selectKey('zai-coding-cn', 'session-context')
    assert.equal(selection.key!.id, provider!.keys[0].id)
    let nextCalled = false
    const result = await h.service.requestErrorListener({
      provider: 'zai-coding-cn',
      turn: 2,
      step: 1,
      failure: { code: 'CONTEXT_WINDOW_EXCEEDED', message: 'too long' },
      signal: { aborted: false },
      agent: { session: { id: 'session-context' } },
    } as unknown as RequestErrorPayload, async () => {
      nextCalled = true
      return undefined
    })
    assert.equal(result, undefined)
    assert.equal(nextCalled, true)
    assert.equal(provider.keys[0].cooldownUntil, 0)
  } finally {
    await h.close()
  }
})

test('deleting the last key restores the original apiKeyEnv and removes management', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    const provider = h.store.provider('zai-coding-cn')!
    const brokerRef = provider.brokerRef
    const keyRef = provider.keys[0].ref
    const state = await h.service.deleteKey('zai-coding-cn', provider.keys[0].id)
    const zai = state.providers.find(entry => entry.provider === 'zai-coding-cn')!
    assert.equal(zai.managed, false)
    assert.equal(h.store.provider('zai-coding-cn')!, undefined)
    assert.equal(h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].apiKeyEnv, 'ZAI_CODING_CN_API_KEY')
    assert.equal(h.credentials.refs.has(keyRef), false)
    assert.equal(h.credentials.refs.has(brokerRef), false)
    assert.equal(h.credentials.refs.get('ZAI_CODING_CN_API_KEY'), 'sk-existing-zai')
  } finally {
    await h.close()
  }
})

test('extra provider installation writes a complete pi-ai profile and release removes it', async () => {
  const h = await harness()
  try {
    const state = await h.service.addExtraProvider('deepinfra', 'main', 'sk-deepinfra')
    const view = state.providers.find(entry => entry.provider === 'deepinfra')!
    assert.equal(view.managed, true)
    assert.equal(view.extra, true)
    assert.equal(view.createdProfile, true)
    assert.equal(view.keyCount, 1)
    const profile = h.settings.valueOf('llm-pi-ai').providers.deepinfra
    assert.equal(profile.api, 'openai-completions')
    assert.equal(profile.baseURL, 'https://api.deepinfra.com/v1/openai')
    assert.match(profile.apiKeyEnv, /^KEYSMGR_DEEPINFRA_/)
    assert.equal(profile.models[0].id, 'discovered-chat')
    assert.equal(profile.models[1].id, 'discovered-vision')
    const keyRef = h.store.provider('deepinfra')!.keys[0].ref
    assert.equal(h.credentials.refs.get(keyRef), 'sk-deepinfra')
    const released = await h.service.releaseProvider('deepinfra')
    assert.equal(released.providers.find(entry => entry.provider === 'deepinfra')!.managed, false)
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.deepinfra, undefined)
    assert.equal(h.credentials.refs.has(keyRef), false)
  } finally {
    await h.close()
  }
})

/** Restore COREWEAVE_PROJECT around one body; `undefined` means "not set". */
async function withCoreweaveProject<T>(value: string | undefined, body: () => Promise<T>): Promise<T> {
  const saved = process.env.COREWEAVE_PROJECT
  if (value === undefined) delete process.env.COREWEAVE_PROJECT
  else process.env.COREWEAVE_PROJECT = value
  try {
    return await body()
  } finally {
    if (saved === undefined) delete process.env.COREWEAVE_PROJECT
    else process.env.COREWEAVE_PROJECT = saved
  }
}

test('adding coreweave without COREWEAVE_PROJECT refuses before any write', async () => {
  const h = await harness()
  try {
    await withCoreweaveProject(undefined, async () => {
      await assert.rejects(
        () => h.service.addExtraProvider('coreweave', 'main', 'sk-coreweave'),
        /coreweave requires the COREWEAVE_PROJECT environment variable \(OpenAI-Project header/,
      )
    })
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.coreweave, undefined)
    assert.equal(h.store.provider('coreweave'), undefined)
    assert.deepEqual([...h.credentials.refs.keys()].filter(ref => ref.startsWith('KEYSMGR_COREWEAVE')), [])
  } finally {
    await h.close()
  }
})

test('coreweave writes its env-sourced header into the new profile', async () => {
  const h = await harness()
  try {
    await withCoreweaveProject('team/project', async () => {
      const state = await h.service.addExtraProvider('coreweave', 'main', 'sk-coreweave')
      assert.equal(state.providers.find(entry => entry.provider === 'coreweave')!.managed, true)
    })
    const profile = h.settings.valueOf('llm-pi-ai').providers.coreweave
    assert.deepEqual(profile.headers, { 'OpenAI-Project': 'team/project' })
    assert.match(profile.apiKeyEnv, /^KEYSMGR_COREWEAVE_/)
    const keyRef = h.store.provider('coreweave')!.keys[0].ref
    assert.equal(h.credentials.refs.get(keyRef), 'sk-coreweave')
  } finally {
    await h.close()
  }
})

test('adopting an existing coreweave profile fills only the missing header', async () => {
  const h = await harness()
  try {
    const namespace = h.settings.namespaces.find((entry: any) => entry.ns === 'llm-pi-ai')!
    namespace.value.providers.coreweave = {
      api: 'openai-completions',
      baseURL: 'https://proxy.example/v1',
      models: [{ id: 'preseeded-model' }],
    }
    await withCoreweaveProject('team/project', () => h.service.addExtraProvider('coreweave', 'main', 'sk-coreweave').then(() => undefined))
    const profile = h.settings.valueOf('llm-pi-ai').providers.coreweave
    assert.deepEqual(profile.headers, { 'OpenAI-Project': 'team/project' })
    assert.equal(profile.baseURL, 'https://proxy.example/v1')
    assert.deepEqual(profile.models, [{ id: 'preseeded-model' }])
    assert.match(profile.apiKeyEnv, /^KEYSMGR_COREWEAVE_/)
  } finally {
    await h.close()
  }
})

test('an extra provider without headerEnv writes no headers key', async () => {
  const h = await harness()
  try {
    await h.service.addExtraProvider('deepinfra', 'main', 'sk-deepinfra')
    const profile = h.settings.valueOf('llm-pi-ai').providers.deepinfra
    assert.equal('headers' in profile, false)
    // The whole profile, not just the absent key, keeps its pre-carrier shape.
    assert.deepEqual(profile, {
      displayName: 'DeepInfra',
      api: 'openai-completions',
      baseURL: 'https://api.deepinfra.com/v1/openai',
      apiKeyEnv: profile.apiKeyEnv,
      models: [
        { id: 'discovered-chat', name: 'Discovered Chat', contextWindow: 128000, maxTokens: 8192, input: ['text'] },
        { id: 'discovered-vision', name: 'Discovered Vision', input: ['text', 'image'] },
      ],
    })
  } finally {
    await h.close()
  }
})

/**
 * A pre-fix install: the remote listing reported no modalities, so the profile
 * the plugin wrote and the record beside it carry rows without `input`. The
 * index knows the route, so startup fills only the image rows.
 */
test('startup repair fills the catalog capabilities into a profile the plugin wrote', async () => {
  const h = await harness()
  try {
    await h.service.addExtraProvider('ollama-cloud', 'main', 'sk-ollama')
    const record = h.store.provider('ollama-cloud')!
    const legacy = [
      { id: 'deepseek-v4.1-flash', name: 'DeepSeek V4.1 Flash' },
      { id: 'beam', name: 'Beam' },
    ]
    record.models = structuredClone(legacy)
    h.settings.valueOf('llm-pi-ai').providers['ollama-cloud'].models = structuredClone(legacy)
    const repaired = [
      {
        id: 'deepseek-v4.1-flash',
        name: 'DeepSeek V4.1 Flash',
        input: ['text', 'image'],
        reasoningEfforts: { off: null, low: 'low', high: 'high', max: 'max' },
      },
      { id: 'beam', name: 'Beam', reasoningEfforts: { off: null, minimal: 'minimal', low: 'low', medium: 'medium', high: 'high' } },
    ]
    new KeysManagerService(h.ctx as unknown as HostContext, h.store)
    // The record follows the profile, so the next process starts from the same
    // shape; the rest of the profile is untouched.
    await eventually(() => {
      assert.deepEqual(h.settings.valueOf('llm-pi-ai').providers['ollama-cloud'].models, repaired)
      assert.deepEqual(record.models, repaired)
    })
    assert.match(h.settings.valueOf('llm-pi-ai').providers['ollama-cloud'].apiKeyEnv, /^KEYSMGR_OLLAMA_CLOUD_/)

    // Idempotent: a second process finds every image row filled and writes nothing.
    h.settings.mutateCalls.length = 0
    new KeysManagerService(h.ctx as unknown as HostContext, h.store)
    await new Promise(resolve => setTimeout(resolve, 20))
    assert.deepEqual(h.settings.valueOf('llm-pi-ai').providers['ollama-cloud'].models, repaired)
    assert.deepEqual(h.settings.mutateCalls.filter((call: { ops: any[] }) => call.ops.some((op: any) => op.path.includes('models'))), [])
  } finally {
    await h.close()
  }
})

/**
 * The repair owns only the list the plugin itself recorded. A user who edited
 * the route's models in Models keeps their list, even where an indexed id is
 * missing its modality.
 */
test('startup repair never rewrites a model list the user edited', async () => {
  const h = await harness()
  try {
    await h.service.addExtraProvider('ollama-cloud', 'main', 'sk-ollama')
    const record = h.store.provider('ollama-cloud')!
    const legacy = [{ id: 'deepseek-v4.1-flash', name: 'DeepSeek V4.1 Flash' }]
    record.models = structuredClone(legacy)
    const userList = [
      { id: 'deepseek-v4.1-flash', name: 'My Flash' },
      { id: 'my-own-model' },
    ]
    h.settings.valueOf('llm-pi-ai').providers['ollama-cloud'].models = structuredClone(userList)
    h.settings.mutateCalls.length = 0
    const restarted = new KeysManagerService(h.ctx as unknown as HostContext, h.store)
    await new Promise(resolve => setTimeout(resolve, 20))
    assert.deepEqual(h.settings.valueOf('llm-pi-ai').providers['ollama-cloud'].models, userList)
    assert.equal(record.models[0].input, undefined)
    assert.deepEqual(record.models, legacy)
    assert.deepEqual(h.settings.mutateCalls.filter((call: { ops: any[] }) => call.ops.some((op: any) => op.path.includes('models'))), [])
  } finally {
    await h.close()
  }
})

test('a refused capability repair warns and leaves state consistent', async () => {
  const h = await harness()
  try {
    await h.service.addExtraProvider('ollama-cloud', 'main', 'sk-ollama')
    const record = h.store.provider('ollama-cloud')!
    const legacy = [{ id: 'deepseek-v4.1-flash', name: 'DeepSeek V4.1 Flash' }]
    record.models = structuredClone(legacy)
    h.settings.valueOf('llm-pi-ai').providers['ollama-cloud'].models = structuredClone(legacy)
    h.settings.writable = false
    const restarted = new KeysManagerService(h.ctx as unknown as HostContext, h.store)
    await eventually(() => assert.match(
      restarted.getState().warnings.join('\n'),
      /Did not store the catalog capabilities on the ollama-cloud profile: .*read-only/,
    ))
    assert.deepEqual(h.settings.valueOf('llm-pi-ai').providers['ollama-cloud'].models, legacy)
    assert.deepEqual(record.models, legacy)
    h.settings.writable = true
  } finally {
    await h.close()
  }
})

/**
 * Shutdown requested while a repair write is in flight must stop the loop: the
 * held write still commits, and the next profile is left for the next start
 * instead of persisting into a stopping manager (F1). The close is kept from
 * completing — its borrowed-window restoration is held open — so
 * `shutdownRequested` is up while `closing` is still false, which is the
 * window a repair that checks only `closing` would still write in.
 */
test('a capability repair starts no further write once shutdown has been requested', async () => {
  const h = await harness()
  try {
    const legacy: Record<string, Array<{ id: string; name: string }>> = {
      'ollama-cloud': [{ id: 'deepseek-v4.1-flash', name: 'DeepSeek V4.1 Flash' }],
      commandcode: [{ id: 'deepseek/deepseek-v4.1-flash', name: 'DeepSeek V4.1 Flash' }],
    }
    for (const provider of ['ollama-cloud', 'commandcode']) {
      await h.service.addExtraProvider(provider, 'main', `sk-${provider}`)
      h.store.provider(provider)!.models = structuredClone(legacy[provider])
      h.settings.valueOf('llm-pi-ai').providers[provider].models = structuredClone(legacy[provider])
    }
    // The stock fake commits synchronously, so holding the first write open is
    // the only way to observe the shutdown that lands while it is in flight.
    const originalMutate = h.settings.mutate.bind(h.settings)
    const started: string[] = []
    let release: (() => void) | undefined
    h.settings.mutate = async (ns: string, ops: Array<{ path: string[] }>, revision?: number) => {
      if (ops.some(op => op.path.includes('models'))) {
        started.push(ops[0].path[1])
        await new Promise<void>(resolve => { release = resolve })
      }
      return originalMutate(ns, ops, revision)
    }
    const restarted = new KeysManagerService(h.ctx as unknown as HostContext, h.store)
    await eventually(() => assert.equal(started.length, 1))
    // Begin the close, but hold its pre-close restoration open so the window
    // between the shutdown request and the `closing` flag stays observable.
    let releaseRestore: (() => void) | undefined
    const restoring = new Promise<void>(resolve => { releaseRestore = resolve })
    ;(restarted as unknown as { restoreBorrowedWindows: () => Promise<void> }).restoreBorrowedWindows = () => restoring
    const closed = restarted.close()
    const shutdown = restarted as unknown as { shutdownRequested: boolean; closing: boolean }
    assert.equal(shutdown.shutdownRequested, true)
    assert.equal(shutdown.closing, false)
    // The first profile's write settles inside that window: it must not start
    // the second profile's write.
    release!()
    await new Promise(resolve => setTimeout(resolve, 20))
    assert.equal(started.length, 1)
    releaseRestore!()
    await closed
    const first = started[0]
    const second = first === 'ollama-cloud' ? 'commandcode' : 'ollama-cloud'
    // The held write committed; the profile the loop never reached keeps its
    // pre-repair shape in both places.
    assert.deepEqual(h.settings.valueOf('llm-pi-ai').providers[first].models, [
      {
        ...legacy[first][0],
        input: ['text', 'image'],
        reasoningEfforts: { off: null, low: 'low', high: 'high', max: 'max' },
      },
    ])
    assert.deepEqual(h.settings.valueOf('llm-pi-ai').providers[second].models, legacy[second])
    assert.deepEqual(h.store.provider(second)!.models, legacy[second])
  } finally {
    await h.close()
  }
})

/**
 * A settings write whose record half never reached disk (the process ended
 * before the flush) heals on the next start by syncing the record only: the
 * profile already carries exactly the repair, so nothing is written again (F2).
 */
test('a repair whose record never persisted heals the record only', async () => {
  const h = await harness()
  try {
    await h.service.addExtraProvider('ollama-cloud', 'main', 'sk-ollama')
    const record = h.store.provider('ollama-cloud')!
    const legacy = [{ id: 'deepseek-v4.1-flash', name: 'DeepSeek V4.1 Flash' }]
    const repaired = [
      {
        id: 'deepseek-v4.1-flash',
        name: 'DeepSeek V4.1 Flash',
        input: ['text', 'image'],
        reasoningEfforts: { off: null, low: 'low', high: 'high', max: 'max' },
      },
    ]
    record.models = structuredClone(legacy)
    h.settings.valueOf('llm-pi-ai').providers['ollama-cloud'].models = structuredClone(repaired)
    h.settings.mutateCalls.length = 0
    new KeysManagerService(h.ctx as unknown as HostContext, h.store)
    await eventually(() => assert.deepEqual(record.models, repaired))
    assert.deepEqual(h.settings.mutateCalls, [])
    // The record now matches the profile, so a second start has nothing to do.
    new KeysManagerService(h.ctx as unknown as HostContext, h.store)
    await new Promise(resolve => setTimeout(resolve, 20))
    assert.deepEqual(h.settings.mutateCalls, [])
    assert.deepEqual(record.models, repaired)
    assert.deepEqual(h.settings.valueOf('llm-pi-ai').providers['ollama-cloud'].models, repaired)
  } finally {
    await h.close()
  }
})

test('adopting a stored coreweave profile fills only the declared headers it lacks', async () => {
  const scenarios = [
    { seed: {}, expected: { 'OpenAI-Project': 'team/project' } },
    { seed: { 'X-Trace': 'keep-me' }, expected: { 'X-Trace': 'keep-me', 'OpenAI-Project': 'team/project' } },
    { seed: { 'OpenAI-Project': 'user/own' }, expected: { 'OpenAI-Project': 'user/own' } },
  ]
  for (const scenario of scenarios) {
    const h = await harness()
    try {
      const namespace = h.settings.namespaces.find((entry: any) => entry.ns === 'llm-pi-ai')!
      namespace.value.providers.coreweave = {
        api: 'openai-completions',
        baseURL: 'https://proxy.example/v1',
        models: [{ id: 'preseeded-model' }],
        headers: scenario.seed,
      }
      await withCoreweaveProject('team/project', () => h.service.addExtraProvider('coreweave', 'main', 'sk-coreweave').then(() => undefined))
      assert.deepEqual(h.settings.valueOf('llm-pi-ai').providers.coreweave.headers, scenario.expected)
    } finally {
      await h.close()
    }
  }
})

test('releasing an adopted coreweave profile removes the injected header and restores apiKeyEnv', async () => {
  const h = await harness()
  try {
    const namespace = h.settings.namespaces.find((entry: any) => entry.ns === 'llm-pi-ai')!
    namespace.value.providers.coreweave = {
      api: 'openai-completions',
      baseURL: 'https://proxy.example/v1',
      apiKeyEnv: 'COREWEAVE_API_KEY',
      models: [{ id: 'preseeded-model' }],
    }
    await withCoreweaveProject('team/project', () => h.service.addExtraProvider('coreweave', 'main', 'sk-coreweave').then(() => undefined))
    assert.deepEqual(h.settings.valueOf('llm-pi-ai').providers.coreweave.headers, { 'OpenAI-Project': 'team/project' })
    const keyRef = h.store.provider('coreweave')!.keys[0].ref
    await withCoreweaveProject('team/project', () => h.service.releaseProvider('coreweave').then(() => undefined))
    const profile = h.settings.valueOf('llm-pi-ai').providers.coreweave
    // The block the plugin wrote is gone; the rest of the adopted profile stays.
    assert.equal('headers' in profile, false)
    assert.equal(profile.apiKeyEnv, 'COREWEAVE_API_KEY')
    assert.deepEqual(profile.models, [{ id: 'preseeded-model' }])
    assert.equal(h.store.provider('coreweave'), undefined)
    assert.equal(h.credentials.refs.has(keyRef), false)
  } finally {
    await h.close()
  }
})

test('releasing an adopted coreweave profile keeps headers the plugin did not inject', async () => {
  const h = await harness()
  try {
    const namespace = h.settings.namespaces.find((entry: any) => entry.ns === 'llm-pi-ai')!
    namespace.value.providers.coreweave = {
      api: 'openai-completions',
      baseURL: 'https://proxy.example/v1',
      models: [{ id: 'preseeded-model' }],
      headers: { 'X-Trace': 'keep-me' },
    }
    await withCoreweaveProject('team/project', () => h.service.addExtraProvider('coreweave', 'main', 'sk-coreweave').then(() => undefined))
    assert.deepEqual(h.settings.valueOf('llm-pi-ai').providers.coreweave.headers, {
      'X-Trace': 'keep-me',
      'OpenAI-Project': 'team/project',
    })
    await withCoreweaveProject('team/project', () => h.service.releaseProvider('coreweave').then(() => undefined))
    assert.deepEqual(h.settings.valueOf('llm-pi-ai').providers.coreweave.headers, { 'X-Trace': 'keep-me' })
  } finally {
    await h.close()
  }
})

test('releasing an adopted coreweave profile keeps a declared header the user authored', async () => {
  const h = await harness()
  try {
    const namespace = h.settings.namespaces.find((entry: any) => entry.ns === 'llm-pi-ai')!
    namespace.value.providers.coreweave = {
      api: 'openai-completions',
      baseURL: 'https://proxy.example/v1',
      models: [{ id: 'preseeded-model' }],
      headers: { 'OpenAI-Project': 'user/own' },
    }
    await withCoreweaveProject('team/project', () => h.service.addExtraProvider('coreweave', 'main', 'sk-coreweave').then(() => undefined))
    // Adoption never overwrote the stored value, so release must not delete it.
    assert.deepEqual(h.settings.valueOf('llm-pi-ai').providers.coreweave.headers, { 'OpenAI-Project': 'user/own' })
    await withCoreweaveProject('team/project', () => h.service.releaseProvider('coreweave').then(() => undefined))
    assert.deepEqual(h.settings.valueOf('llm-pi-ai').providers.coreweave.headers, { 'OpenAI-Project': 'user/own' })
  } finally {
    await h.close()
  }
})

test('adding a managed coreweave again restores a declared header a Models edit dropped', async () => {
  const h = await harness()
  try {
    await withCoreweaveProject('team/project', () => h.service.addExtraProvider('coreweave', 'main', 'sk-coreweave').then(() => undefined))
    const namespace = h.settings.namespaces.find((entry: any) => entry.ns === 'llm-pi-ai')!
    delete namespace.value.providers.coreweave.headers
    await withCoreweaveProject('team/project', async () => {
      const state = await h.service.addExtraProvider('coreweave', 'main', 'sk-second')
      // Pinned order: the managed-route notice precedes the repair notice, so a
      // future reorder of the user-visible warnings cannot pass silently.
      assert.deepEqual(state.warnings, [
        'Provider is already managed; the key was added instead.',
        'Restored the missing OpenAI-Project header on the managed profile.',
      ])
    })
    assert.deepEqual(h.settings.valueOf('llm-pi-ai').providers.coreweave.headers, { 'OpenAI-Project': 'team/project' })
    assert.equal(h.store.provider('coreweave')!.keys.length, 2)
  } finally {
    await h.close()
  }
})

test('adding a managed coreweave again refuses when COREWEAVE_PROJECT is gone', async () => {
  const h = await harness()
  try {
    await withCoreweaveProject('team/project', () => h.service.addExtraProvider('coreweave', 'main', 'sk-coreweave').then(() => undefined))
    await withCoreweaveProject(undefined, async () => {
      await assert.rejects(
        () => h.service.addExtraProvider('coreweave', 'main', 'sk-second'),
        /coreweave requires the COREWEAVE_PROJECT environment variable \(OpenAI-Project header/,
      )
    })
    assert.equal(h.store.provider('coreweave')!.keys.length, 1)
    assert.deepEqual(h.settings.valueOf('llm-pi-ai').providers.coreweave.headers, { 'OpenAI-Project': 'team/project' })
  } finally {
    await h.close()
  }
})

test('adding a key through the managed path restores a declared header a Models edit dropped', async () => {
  const h = await harness()
  try {
    await withCoreweaveProject('team/project', () => h.service.addExtraProvider('coreweave', 'main', 'sk-coreweave').then(() => undefined))
    const namespace = h.settings.namespaces.find((entry: any) => entry.ns === 'llm-pi-ai')!
    delete namespace.value.providers.coreweave.headers
    await withCoreweaveProject('team/project', async () => {
      const state = await h.service.addKey('coreweave', 'second', 'sk-second')
      assert.match(state.warnings.join('\n'), /Restored the missing OpenAI-Project header/)
    })
    assert.deepEqual(h.settings.valueOf('llm-pi-ai').providers.coreweave.headers, { 'OpenAI-Project': 'team/project' })
    assert.equal(h.store.provider('coreweave')!.keys.length, 2)
  } finally {
    await h.close()
  }
})

test('a failed header repair degrades to a warning and keeps the added key', async () => {
  const h = await harness()
  try {
    await withCoreweaveProject('team/project', () => h.service.addExtraProvider('coreweave', 'main', 'sk-coreweave').then(() => undefined))
    const namespace = h.settings.namespaces.find((entry: any) => entry.ns === 'llm-pi-ai')!
    delete namespace.value.providers.coreweave.headers
    // The repair's settings write fails the way a read-only or conflicting
    // profile does; the key and its credential are already written by then.
    h.settings.failMutate = true
    await withCoreweaveProject('team/project', async () => {
      const added = await h.service.addKey('coreweave', 'second', 'sk-second')
      assert.deepEqual(added.warnings, [
        'Did not restore the OpenAI-Project header on the coreweave route: revision conflict',
      ])
      // The managed add-provider surface degrades the same way, with its own
      // notice still first (M-2 order pin).
      const managed = await h.service.addExtraProvider('coreweave', 'third', 'sk-third')
      assert.deepEqual(managed.warnings, [
        'Provider is already managed; the key was added instead.',
        'Did not restore the OpenAI-Project header on the coreweave route: revision conflict',
      ])
    })
    assert.equal(h.store.provider('coreweave')!.keys.length, 3)
    assert.equal([...h.credentials.refs.keys()].filter(ref => ref.startsWith('KEYSMGR_COREWEAVE')).length, 3)
    // The repair stayed pending: the header is still absent, not half-written.
    assert.equal('headers' in h.settings.valueOf('llm-pi-ai').providers.coreweave, false)
  } finally {
    await h.close()
  }
})

test('a refused managed key add writes no declared header', async () => {
  const h = await harness()
  try {
    await withCoreweaveProject('team/project', () => h.service.addExtraProvider('coreweave', 'main', 'sk-coreweave').then(() => undefined))
    const record = h.store.provider('coreweave')!
    while (record.keys.length < KEY_LIMIT) {
      await h.service.addKey('coreweave', `filler ${record.keys.length}`, `sk-filler-${record.keys.length}`)
    }
    const namespace = h.settings.namespaces.find((entry: any) => entry.ns === 'llm-pi-ai')!
    delete namespace.value.providers.coreweave.headers
    const refsBefore = [...h.credentials.refs.keys()].filter(ref => ref.startsWith('KEYSMGR_COREWEAVE'))
    assert.equal(refsBefore.length, KEY_LIMIT)
    await withCoreweaveProject('team/project', async () => {
      await assert.rejects(
        () => h.service.addKey('coreweave', 'overflow', 'sk-overflow'),
        new RegExp(`A provider may have at most ${KEY_LIMIT} keys`),
      )
    })
    assert.equal('headers' in h.settings.valueOf('llm-pi-ai').providers.coreweave, false)
    // The capacity refusal precedes the credential write too, so a reorder
    // that minted the credential before the cap check cannot pass silently.
    assert.deepEqual(
      [...h.credentials.refs.keys()].filter(ref => ref.startsWith('KEYSMGR_COREWEAVE')),
      refsBefore,
    )
  } finally {
    await h.close()
  }
})

test('a capability-refused managed key add writes no credential', async () => {
  const h = await harness()
  try {
    // MF1: adoption manages the OAuth-only route for accounts, so it is a
    // managed provider whose key pool is refused by capability alone.
    await h.service.adoptProvider('openai-codex')
    const refsBefore = [...h.credentials.refs.keys()]
    await assert.rejects(
      () => h.service.addKey('openai-codex', 'second', 'sk-second'),
      /OAuth|API key|API-key/,
    )
    // The capability refusal precedes createKeyRecord: no credential is
    // minted for an add that never becomes a key.
    assert.deepEqual([...h.credentials.refs.keys()], refsBefore)
    assert.equal(h.store.provider('openai-codex')!.keys.length, 0)
  } finally {
    await h.close()
  }
})

test('adopting a stored coreweave profile without the variable writes nothing', async () => {
  const h = await harness()
  try {
    const seeded = {
      api: 'openai-completions',
      baseURL: 'https://proxy.example/v1',
      apiKeyEnv: 'COREWEAVE_API_KEY',
      models: [{ id: 'preseeded-model' }],
      headers: { 'X-Trace': 'keep-me' },
    }
    const namespace = h.settings.namespaces.find((entry: any) => entry.ns === 'llm-pi-ai')!
    namespace.value.providers.coreweave = structuredClone(seeded)
    await withCoreweaveProject(undefined, async () => {
      await assert.rejects(
        () => h.service.addExtraProvider('coreweave', 'main', 'sk-coreweave'),
        /coreweave requires the COREWEAVE_PROJECT environment variable \(OpenAI-Project header/,
      )
    })
    assert.deepEqual(h.settings.valueOf('llm-pi-ai').providers.coreweave, seeded)
    assert.equal(h.store.provider('coreweave'), undefined)
    assert.deepEqual([...h.credentials.refs.keys()].filter(ref => ref.startsWith('KEYSMGR_COREWEAVE')), [])
  } finally {
    await h.close()
  }
})

test('adding coreweave installs the seed catalog without running model discovery', async () => {
  const h = await harness()
  try {
    const discover = vi.spyOn(h.llm, 'discoverModels')
    const state = await withCoreweaveProject('team/project', () =>
      h.service.addExtraProvider('coreweave', 'main', 'sk-coreweave'),
    )
    // Discovery cannot carry the declared header, so the probe would only fail.
    assert.equal(discover.mock.calls.length, 0)
    const profile = h.settings.valueOf('llm-pi-ai').providers.coreweave
    // The installed profile IS the catalog entry, not an inventory count: a
    // catalog edit moves this assertion with it, and a profile filled with the
    // right number of wrong models cannot pass.
    const seed = EXTRA_PROVIDER_MAP.get('coreweave')!
    assert.deepEqual(profile.models.map((row: { id: string }) => row.id), seed.models.map(row => row.id))
    assert.deepEqual(profile.models.map((row: { name?: string }) => row.name), seed.models.map(row => row.name))
    // A seed install carries the same capabilities a discovered one does: the
    // committed indexes, not the merge function, are the expectation here.
    const image = new Set(EXTRA_IMAGE_MODELS.coreweave ?? [])
    const reasoning = EXTRA_REASONING_EFFORTS.coreweave ?? {}
    assert.ok(Object.keys(reasoning).length > 0)
    for (const row of profile.models as Array<{ id: string; input?: string[]; reasoningEfforts?: unknown }>) {
      assert.deepEqual(row.input, image.has(row.id) ? ['text', 'image'] : ['text'], row.id)
      const declared = reasoning[row.id]
      if (declared === undefined) assert.equal(row.reasoningEfforts, undefined, row.id)
      else assert.deepEqual(row.reasoningEfforts, declared.efforts, row.id)
    }
    assert.doesNotMatch(state.warnings.join('\n'), /Model discovery failed/)
  } finally {
    await h.close()
  }
})

test('adding a managed coreweave again leaves a deleted Models profile alone', async () => {
  const h = await harness()
  try {
    await withCoreweaveProject('team/project', () => h.service.addExtraProvider('coreweave', 'main', 'sk-coreweave').then(() => undefined))
    const namespace = h.settings.namespaces.find((entry: any) => entry.ns === 'llm-pi-ai')!
    delete namespace.value.providers.coreweave
    const state = await withCoreweaveProject('team/project', () => h.service.addExtraProvider('coreweave', 'main', 'sk-second'))
    // No header-only half-profile is created for a route whose profile is gone.
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.coreweave, undefined)
    assert.match(
      state.warnings.join('\n'),
      /Did not restore the OpenAI-Project header on the coreweave route: its Models profile no longer exists/,
    )
    assert.equal(h.store.provider('coreweave')!.keys.length, 2)
  } finally {
    await h.close()
  }
})

test('adding a managed coreweave again skips the repair on a replaced profile', async () => {
  const h = await harness()
  try {
    await withCoreweaveProject('team/project', () => h.service.addExtraProvider('coreweave', 'main', 'sk-coreweave').then(() => undefined))
    const namespace = h.settings.namespaces.find((entry: any) => entry.ns === 'llm-pi-ai')!
    delete namespace.value.providers.coreweave.headers
    namespace.value.providers.coreweave.apiKeyEnv = 'HAND_WRITTEN_REF'
    const state = await withCoreweaveProject('team/project', () => h.service.addExtraProvider('coreweave', 'main', 'sk-second'))
    // A mismatch binding is the state release refuses to touch; repair skips it too.
    assert.equal('headers' in h.settings.valueOf('llm-pi-ai').providers.coreweave, false)
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.coreweave.apiKeyEnv, 'HAND_WRITTEN_REF')
    assert.match(state.warnings.join('\n'), /Did not restore the OpenAI-Project header on the coreweave route: its Models profile was replaced/)
    assert.equal(h.store.provider('coreweave')!.keys.length, 2)
  } finally {
    await h.close()
  }
})

test('a stored declared header that disagrees with the environment is reported and kept', async () => {
  const h = await harness()
  try {
    await withCoreweaveProject('team/project', () => h.service.addExtraProvider('coreweave', 'main', 'sk-coreweave').then(() => undefined))
    const state = await withCoreweaveProject('team/new', () => h.service.addExtraProvider('coreweave', 'second', 'sk-second'))
    assert.match(
      state.warnings.join('\n'),
      /The stored OpenAI-Project header on the coreweave route differs from the value COREWEAVE_PROJECT now supplies; the stored value was kept\./,
    )
    // The stored value is never overwritten by drift reporting.
    assert.deepEqual(h.settings.valueOf('llm-pi-ai').providers.coreweave.headers, { 'OpenAI-Project': 'team/project' })
  } finally {
    await h.close()
  }
})

test('adopting a profile whose declared header disagrees with the environment reports the drift', async () => {
  const h = await harness()
  try {
    const namespace = h.settings.namespaces.find((entry: any) => entry.ns === 'llm-pi-ai')!
    namespace.value.providers.coreweave = {
      api: 'openai-completions',
      baseURL: 'https://proxy.example/v1',
      models: [{ id: 'preseeded-model' }],
      headers: { 'OpenAI-Project': 'user/own' },
    }
    const state = await withCoreweaveProject('team/project', () => h.service.addExtraProvider('coreweave', 'main', 'sk-coreweave'))
    assert.match(
      state.warnings.join('\n'),
      /The stored OpenAI-Project header on the coreweave route differs from the value COREWEAVE_PROJECT now supplies; the stored value was kept\./,
    )
    assert.deepEqual(h.settings.valueOf('llm-pi-ai').providers.coreweave.headers, { 'OpenAI-Project': 'user/own' })
  } finally {
    await h.close()
  }
})

test('releasing a profile whose declared header cannot be attributed reports it in the state warnings', async () => {
  const h = await harness()
  try {
    const namespace = h.settings.namespaces.find((entry: any) => entry.ns === 'llm-pi-ai')!
    namespace.value.providers.coreweave = {
      api: 'openai-completions',
      baseURL: 'https://proxy.example/v1',
      models: [{ id: 'preseeded-model' }],
      headers: { 'OpenAI-Project': 'user/own' },
    }
    await withCoreweaveProject('team/project', () => h.service.addExtraProvider('coreweave', 'main', 'sk-coreweave').then(() => undefined))
    // The variable is gone, so the kept header must surface in the UI state.
    const state = await withCoreweaveProject(undefined, () => h.service.releaseProvider('coreweave'))
    assert.match(
      state.warnings.join('\n'),
      /Release left the OpenAI-Project header in the coreweave profile: COREWEAVE_PROJECT is no longer set, so an injected value cannot be identified\./,
    )
    assert.deepEqual(h.settings.valueOf('llm-pi-ai').providers.coreweave.headers, { 'OpenAI-Project': 'user/own' })
  } finally {
    await h.close()
  }
})

test('header identity is case-insensitive for filling and release attribution', async () => {
  const h = await harness()
  try {
    const namespace = h.settings.namespaces.find((entry: any) => entry.ns === 'llm-pi-ai')!
    namespace.value.providers.coreweave = {
      api: 'openai-completions',
      baseURL: 'https://proxy.example/v1',
      models: [{ id: 'preseeded-model' }],
      headers: { 'openai-project': 'team/project' },
    }
    await withCoreweaveProject('team/project', () => h.service.addExtraProvider('coreweave', 'main', 'sk-coreweave').then(() => undefined))
    // A stored lowercase variant is the same Fetch field: no second variant.
    assert.deepEqual(h.settings.valueOf('llm-pi-ai').providers.coreweave.headers, { 'openai-project': 'team/project' })
    await withCoreweaveProject('team/project', () => h.service.releaseProvider('coreweave').then(() => undefined))
    const profile = h.settings.valueOf('llm-pi-ai').providers.coreweave
    assert.equal('headers' in profile, false)
  } finally {
    await h.close()
  }
})

test('a header value Fetch cannot carry is refused before any write', async () => {
  const h = await harness()
  try {
    await withCoreweaveProject('team\nproject', async () => {
      await assert.rejects(
        () => h.service.addExtraProvider('coreweave', 'main', 'sk-coreweave'),
        /coreweave cannot carry the COREWEAVE_PROJECT value as the OpenAI-Project header: it is not a valid Fetch header value/,
      )
    })
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.coreweave, undefined)
    assert.equal(h.store.provider('coreweave'), undefined)
    assert.deepEqual([...h.credentials.refs.keys()].filter(ref => ref.startsWith('KEYSMGR_COREWEAVE')), [])
  } finally {
    await h.close()
  }
})

test('a catalog entry that declares a credential header is refused', async () => {
  const h = await harness()
  const synthetic: ExtraProvider = {
    id: 'synthetic-secret-header',
    name: 'Synthetic Secret Header',
    api: 'openai-completions',
    baseURL: 'https://synthetic.example/v1',
    env: ['SYNTHETIC_SECRET'],
    headerEnv: { Authorization: 'SYNTHETIC_SECRET' },
    models: [{ id: 'synthetic-model', name: 'Synthetic Model' }],
  }
  const catalog = EXTRA_PROVIDER_MAP as Map<string, ExtraProvider>
  catalog.set(synthetic.id, synthetic)
  process.env.SYNTHETIC_SECRET = 'sk-synthetic'
  try {
    await assert.rejects(
      () => h.service.addExtraProvider(synthetic.id, 'main', 'sk-synthetic'),
      /synthetic-secret-header declares the credential header Authorization; only non-secret metadata headers can be carried/,
    )
    assert.equal(h.settings.valueOf('llm-pi-ai').providers[synthetic.id], undefined)
    assert.equal(h.store.provider(synthetic.id), undefined)
    assert.deepEqual([...h.credentials.refs.keys()].filter(ref => ref.startsWith('KEYSMGR_SYNTHETIC')), [])
  } finally {
    delete process.env.SYNTHETIC_SECRET
    catalog.delete(synthetic.id)
    await h.close()
  }
})

test('a catalog entry that declares a bare api-key header is refused', async () => {
  const h = await harness()
  const catalog = EXTRA_PROVIDER_MAP as Map<string, ExtraProvider>
  process.env.SYNTHETIC_SECRET = 'sk-synthetic'
  try {
    for (const header of ['Api-Key', 'ApiKey']) {
      const id = `synthetic-${header.toLowerCase()}-header`
      catalog.set(id, {
        id,
        name: 'Synthetic Bare Api-Key Header',
        api: 'openai-completions',
        baseURL: 'https://synthetic.example/v1',
        env: ['SYNTHETIC_SECRET'],
        headerEnv: { [header]: 'SYNTHETIC_SECRET' },
        models: [{ id: 'synthetic-model', name: 'Synthetic Model' }],
      })
      await assert.rejects(
        () => h.service.addExtraProvider(id, 'main', 'sk-synthetic'),
        new RegExp(`${id} declares the credential header ${header}; only non-secret metadata headers can be carried`),
      )
      assert.equal(h.settings.valueOf('llm-pi-ai').providers[id], undefined)
      assert.equal(h.store.provider(id), undefined)
    }
    assert.deepEqual([...h.credentials.refs.keys()].filter(ref => ref.startsWith('KEYSMGR_SYNTHETIC')), [])
  } finally {
    delete process.env.SYNTHETIC_SECRET
    for (const id of ['synthetic-api-key-header', 'synthetic-apikey-header']) catalog.delete(id)
    await h.close()
  }
})

test('settings update validates and persists retry policy', async () => {
  const h = await harness()
  try {
    const state = await h.service.setSettings({ retryCount: 3, baseCooldownMs: 60_000, recoveryGraceMs: 120_000 })
    assert.equal(state.settings.retryCount, 3)
    assert.equal(state.settings.baseCooldownMs, 60_000)
    assert.equal(state.settings.recoveryGraceMs, 120_000)
    await assert.rejects(() => h.service.setSettings({ retryCount: 0 }), /retryCount/)
  } finally {
    await h.close()
  }
})

test('a profile changed outside the manager reports a binding warning', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    const namespace = h.settings.namespaces.find((entry: any) => entry.ns === 'llm-pi-ai')!
    namespace.value.providers['zai-coding-cn'].apiKeyEnv = 'SOME_OTHER_REF'
    const state = h.service.getState()
    const zai = state.providers.find(entry => entry.provider === 'zai-coding-cn')!
    assert.equal(zai.bindingHealthy, false)
    assert.match(String(zai.warning), /Re-adopt/)
  } finally {
    await h.close()
  }
})

test('native release keeps Models edits and only clears apiKeyEnv', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('anthropic')
    const edited = h.settings.valueOf('llm-pi-ai').providers.anthropic
    edited.baseURL = 'https://proxy.example/v1'
    edited.models = [{ id: 'claude-edited' }]
    await h.service.releaseProvider('anthropic')
    assert.equal(h.store.provider('anthropic'), undefined)
    const retained = h.settings.valueOf('llm-pi-ai').providers.anthropic
    assert.equal(retained.baseURL, 'https://proxy.example/v1')
    assert.deepEqual(retained.models, [{ id: 'claude-edited' }])
    assert.equal(retained.apiKeyEnv, undefined)
  } finally {
    await h.close()
  }
})

test('state stays secret-free after mutations and reload', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'extra', 'sk-very-secret')
    await h.service.addExtraProvider('deepinfra', 'main', 'sk-deepinfra-secret')
    await h.store.flush()
    const { readFile } = await import('node:fs/promises')
    const text = await readFile(join(h.dir, 'state.json'), 'utf8')
    assert.ok(!text.includes('sk-very-secret'))
    assert.ok(!text.includes('sk-deepinfra-secret'))
    assert.ok(!text.includes('sk-existing-zai'))
    assert.ok(text.includes('KEYSMGR_'))
  } finally {
    await h.close()
  }
})


test('anthropic import prefers ANTHROPIC_API_KEY over bearer/OAuth tokens', async () => {
  const h = await harness()
  try {
    const state = await h.service.adoptProvider('anthropic')
    const view = state.providers.find(provider => provider.provider === 'anthropic')!
    const record = h.store.provider('anthropic')!
    assert.equal(view.keyCount, 1)
    assert.equal(view.keys[0].importedFrom, 'ANTHROPIC_API_KEY')
    assert.equal(h.credentials.refs.get(record.keys[0].ref), 'sk-ant-api')
  } finally {
    await h.close()
  }
})

test('a single-key pool preserves its key when delegation requests a retry', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.setSettings({ retryCount: 1 })
    const selected = await h.service.selectKey('zai-coding-cn', 'session-only')
    ;(h.service as any).attempts.set('session-only\u0000zai-coding-cn', {
      keyId: selected.key!.id,
      retries: 0,
      at: Date.now(),
      turn: 7,
      step: 1,
      usedManagedKey: true,
    })
    const payload = {
      provider: 'zai-coding-cn',
      turn: 7,
      step: 1,
      failure: { code: 'RATE_LIMIT', message: 'busy' },
      signal: { aborted: false },
      agent: { session: { id: 'session-only' } },
    } as unknown as RequestErrorPayload
    assert.deepEqual(await h.service.requestErrorListener(payload, async () => ({ kind: 'retry' as const })), { kind: 'retry' })
    assert.deepEqual(await h.service.requestErrorListener(payload, async () => ({ kind: 'retry' as const })), { kind: 'retry' })
    const state = h.service.getState()
    const view = state.providers.find(provider => provider.provider === 'zai-coding-cn')!
    assert.equal(view.keys[0].status, 'active')
    assert.equal(view.keys[0].cooldownUntil, 0)
    const again = await h.service.selectKey('zai-coding-cn', 'session-only')
    assert.equal(again.key!.id, selected.key!.id)
  } finally {
    await h.close()
  }
})

test('terminal delegation cools the exhausted key', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.setSettings({ retryCount: 1 })
    const selected = await h.service.selectKey('zai-coding-cn', 'session-terminal')
    const terminalFailure = { code: 'RATE_LIMIT', message: 'busy' }
    linkFailure(h, 'zai-coding-cn', 'session-terminal', selected.key!.id, terminalFailure)
    ;(h.service as any).attempts.set('session-terminal\u0000zai-coding-cn', {
      keyId: selected.key!.id,
      retries: 0,
      at: Date.now(),
      turn: 8,
      step: 1,
      usedManagedKey: true,
    })
    const payload = {
      provider: 'zai-coding-cn',
      turn: 8,
      step: 1,
      failure: terminalFailure,
      signal: { aborted: false },
      agent: { session: { id: 'session-terminal' } },
    } as unknown as RequestErrorPayload
    assert.deepEqual(await h.service.requestErrorListener(payload, async () => ({ kind: 'retry' as const })), { kind: 'retry' })
    ;(h.service as any).recordStreamAttempt('zai-coding-cn', 'session-terminal', selected.key!.id, true)
    assert.equal(await h.service.requestErrorListener(payload, async () => undefined), undefined)
    const state = h.service.getState()
    const view = state.providers.find(provider => provider.provider === 'zai-coding-cn')!
    assert.equal(view.keys[0].status, 'cooling')
    assert.ok(view.keys[0].cooldownUntil > Date.now())
  } finally {
    await h.close()
  }
})

test('a failed credential unset keeps the key metadata for retry', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    const record = h.store.provider('zai-coding-cn')!
    const first = record.keys[0]
    h.credentials.raw.failUnset = true
    await assert.rejects(() => h.service.deleteKey('zai-coding-cn', first.id), /credential store locked/)
    assert.equal(record.keys.length, 2)
    assert.equal(h.credentials.refs.has(first.ref), true)
    h.credentials.raw.failUnset = false
    await h.service.deleteKey('zai-coding-cn', first.id)
    assert.equal(record.keys.length, 1)
    assert.equal(h.credentials.refs.has(first.ref), false)
  } finally {
    await h.close()
  }
})

test('an already-absent credential is still removable when unset rejects', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    const record = h.store.provider('zai-coding-cn')!
    const first = record.keys[0]
    h.credentials.refs.delete(first.ref)
    h.credentials.raw.failUnset = true
    await h.service.deleteKey('zai-coding-cn', first.id)
    assert.equal(record.keys.length, 1)
  } finally {
    await h.close()
  }
})

test('a failed credential unset keeps the provider manageable', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    h.credentials.raw.failUnset = true
    await assert.rejects(() => h.service.releaseProvider('zai-coding-cn'), /credential store locked/)
    const record = h.store.provider('zai-coding-cn')!
    assert.notEqual(record, undefined)
    assert.equal(h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].apiKeyEnv, record.brokerRef)
    // A transport entry in the directory must not inflate the managed count.
    assert.equal(h.service.getState().managedCount, 1)
    h.credentials.raw.failUnset = false
    await h.service.releaseProvider('zai-coding-cn')
    assert.equal(h.store.provider('zai-coding-cn'), undefined)
  } finally {
    await h.close()
  }
})

test('re-adding a key to an already-managed extra provider persists it', async () => {
  const h = await harness()
  try {
    await h.service.addExtraProvider('deepinfra', 'main', 'sk-deepinfra')
    await h.store.flush()
    const state = await h.service.addExtraProvider('deepinfra', 'backup', 'sk-backup')
    const view = state.providers.find(provider => provider.provider === 'deepinfra')!
    assert.equal(view.keyCount, 2)
    await h.store.flush()
    const persisted = JSON.parse(await readFile(join(h.dir, 'state.json'), 'utf8')) as {
      providers: Record<string, { keys: unknown[] }>
    }
    assert.equal(persisted.providers.deepinfra?.keys.length, 2)
  } finally {
    await h.close()
  }
})


test('non-sticky round-robin preserves the retry budget across key changes', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    await h.service.setSettings({ stickySession: false, retryCount: 1 })
    const provider = h.store.provider('zai-coding-cn')!
    const [first, second] = provider.keys
    provider.cursor = 1 // make the next round-robin pick the second key
    const attemptKey = 'session-round\u0000zai-coding-cn'
    ;(h.service as any).attempts.set(attemptKey, {
      keyId: first.id,
      retries: 1,
      at: Date.now(),
      turn: 3,
      step: 1,
    })
    const iterable = h.service.streamListener(
      { provider: 'zai-coding-cn', model: 'model', sessionId: 'session-round', messages: [] },
      async function* () {
        ;(h.service as any).als.getStore().keyUsed = true
        yield { type: 'text' }
        yield { type: 'finish', reason: { kind: 'error', failure: { code: 'RATE_LIMIT' } } }
      } as any,
    )
    for await (const _chunk of iterable) {
      // consume the wrapped stream
    }
    const attempt = (h.service as any).attempts.get(attemptKey)
    assert.equal(attempt.keyId, second.id)
    assert.equal(attempt.retries, 1)
  } finally {
    await h.close()
  }
})


test('a transient credential read failure does not permanently mark a key missing', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    const key = h.store.provider('zai-coding-cn')!.keys[0]
    h.credentials.raw.failResolve = true
    assert.equal((await h.service.selectKey('zai-coding-cn', 'session-transient')).key, undefined)
    assert.equal(key.valueMissing, false)
    h.credentials.raw.failResolve = false
    const selected = await h.service.selectKey('zai-coding-cn', 'session-transient')
    assert.equal(selected.key!.id, key.id)
    assert.equal(key.valueMissing, false)
  } finally {
    await h.close()
  }
})

test('a restored missing credential is re-probed on selection', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    const key = h.store.provider('zai-coding-cn')!.keys[0]
    h.credentials.refs.delete(key.ref)
    assert.equal((await h.service.selectKey('zai-coding-cn', 'session-missing')).key, undefined)
    assert.equal(key.valueMissing, true)
    h.credentials.refs.set(key.ref, 'sk-restored')
    const selected = await h.service.selectKey('zai-coding-cn', 'session-missing')
    assert.equal(selected.key!.id, key.id)
    assert.equal(key.valueMissing, false)
  } finally {
    await h.close()
  }
})


test('a read-only profile fails release before deleting credentials', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    const record = h.store.provider('zai-coding-cn')!
    const ref = record.keys[0].ref
    h.settings.writable = false
    await assert.rejects(() => h.service.releaseProvider('zai-coding-cn'), /read-only/)
    assert.notEqual(h.store.provider('zai-coding-cn'), undefined)
    assert.equal(h.credentials.refs.has(ref), true)
    h.settings.writable = true
    await h.service.releaseProvider('zai-coding-cn')
    assert.equal(h.store.provider('zai-coding-cn'), undefined)
    assert.equal(h.credentials.refs.has(ref), false)
  } finally {
    await h.close()
  }
})

test('adoption stops on a credential-store read error instead of creating an empty pool', async () => {
  const h = await harness()
  try {
    const before = h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].apiKeyEnv
    h.credentials.raw.failResolve = true
    await assert.rejects(() => h.service.adoptProvider('zai-coding-cn'), /credential store is unavailable/)
    assert.equal(h.store.provider('zai-coding-cn'), undefined)
    assert.equal(h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].apiKeyEnv, before)
    h.credentials.raw.failResolve = false
  } finally {
    await h.close()
  }
})

test('a broken broker binding skips request selection and error handling', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    const profile = h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn']
    profile.apiKeyEnv = 'SOME_OTHER_REF'
    const selectSpy = vi.spyOn(h.service, 'selectKey')
    const iterable = h.service.streamListener(
      { provider: 'zai-coding-cn', model: 'model', sessionId: 'session-broken', messages: [] },
      async function* () {
        yield { type: 'text' }
      } as any,
    )
    for await (const _chunk of iterable) {
      // consume
    }
    assert.equal(selectSpy.mock.calls.length, 0)
    const key = h.store.provider('zai-coding-cn')!.keys[0]
    const next = vi.fn(async () => undefined)
    const payload = {
      provider: 'zai-coding-cn',
      turn: 11,
      step: 1,
      failure: { code: 'RATE_LIMIT', message: 'busy' },
      signal: { aborted: false },
      agent: { session: { id: 'session-broken' } },
    } as unknown as RequestErrorPayload
    assert.equal(await h.service.requestErrorListener(payload, next), undefined)
    assert.equal(next.mock.calls.length, 1)
    assert.equal(key.cooldownUntil, 0)
    selectSpy.mockRestore()
  } finally {
    await h.close()
  }
})

test('stale switch counters are pruned', async () => {
  const h = await harness()
  try {
    ;(h.service as any).switches.set('s\u0000p\u0000t\u0000s', { count: 1, at: Date.now() - 2 * 60 * 60 * 1000 })
    ;(h.service as any).pruneAttempts(Date.now())
    assert.equal((h.service as any).switches.has('s\u0000p\u0000t\u0000s'), false)
  } finally {
    await h.close()
  }
})


test('a transient probe failure on a bound key still tries another healthy key', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    const record = h.store.provider('zai-coding-cn')!
    const [first, second] = record.keys
    const bound = await h.service.selectKey('zai-coding-cn', 'session-bound')
    assert.equal(bound.key!.id, first.id)
    record.cursor = 0
    h.credentials.raw.failRefs.add(first.ref)
    const selected = await h.service.selectKey('zai-coding-cn', 'session-bound')
    assert.equal(selected.key!.id, second.id)
  } finally {
    await h.close()
  }
})

test('a settings mutation refusal keeps credentials before release', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    const record = h.store.provider('zai-coding-cn')!
    const ref = record.keys[0].ref
    h.settings.failMutate = true
    await assert.rejects(() => h.service.releaseProvider('zai-coding-cn'), /revision conflict/)
    assert.notEqual(h.store.provider('zai-coding-cn'), undefined)
    assert.equal(h.credentials.refs.has(ref), true)
    h.settings.failMutate = false
    await h.service.releaseProvider('zai-coding-cn')
    assert.equal(h.store.provider('zai-coding-cn'), undefined)
  } finally {
    await h.close()
  }
})


test('a failed unset restores a plugin-created extra route', async () => {
  const h = await harness()
  try {
    await h.service.addExtraProvider('deepinfra', 'main', 'sk-deepinfra')
    const record = h.store.provider('deepinfra')!
    const live = h.settings.valueOf('llm-pi-ai').providers.deepinfra
    live.baseURL = 'https://edited.example/v1'
    live.models = [{ id: 'edited-model' }]
    h.credentials.raw.failUnset = true
    await assert.rejects(() => h.service.releaseProvider('deepinfra'), /credential store locked/)
    const profile = h.settings.valueOf('llm-pi-ai').providers.deepinfra
    assert.equal(profile.apiKeyEnv, record.brokerRef)
    assert.equal(profile.baseURL, 'https://edited.example/v1')
    assert.deepEqual(profile.models, [{ id: 'edited-model' }])
    assert.notEqual(h.store.provider('deepinfra'), undefined)
    h.credentials.raw.failUnset = false
    await h.service.releaseProvider('deepinfra')
    assert.equal(h.store.provider('deepinfra'), undefined)
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.deepinfra, undefined)
  } finally {
    await h.close()
  }
})

test('an unreadable settings snapshot keeps managed selection active', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    ;(h.service as any).bindingCache.clear()
    h.settings.failDescribe = true
    const selectSpy = vi.spyOn(h.service, 'selectKey')
    const iterable = h.service.streamListener(
      { provider: 'zai-coding-cn', model: 'model', sessionId: 'session-unknown', messages: [] },
      async function* () {
        yield { type: 'text' }
      } as any,
    )
    for await (const _chunk of iterable) {
      // consume
    }
    assert.equal(selectSpy.mock.calls.length, 1)
    const unknownAttempt = (h.service as any).attempts.get('session-unknown\u0000zai-coding-cn')
    unknownAttempt.usedManagedKey = true
    const unknownFailure = { code: 'RATE_LIMIT', message: 'busy' }
    linkFailure(h, 'zai-coding-cn', 'session-unknown', unknownAttempt.keyId, unknownFailure)
    const payload = {
      provider: 'zai-coding-cn',
      turn: 1,
      step: 1,
      failure: unknownFailure,
      signal: { aborted: false },
      agent: { session: { id: 'session-unknown' } },
    } as unknown as RequestErrorPayload
    const next = vi.fn(async () => ({ kind: 'retry' as const }))
    const result = await h.service.requestErrorListener(payload, next)
    assert.deepEqual(result, { kind: 'retry' })
    assert.equal(next.mock.calls.length, 0)
    selectSpy.mockRestore()
    h.settings.failDescribe = false
  } finally {
    await h.close()
  }
})

test('a failure with no selected key keeps the retry budget', async () => {
  const h = await harness()
  try {
    const attemptKey = 'session-none\u0000zai-coding-cn'
    ;(h.service as any).attempts.set(attemptKey, {
      keyId: 'k-first',
      retries: 1,
      at: Date.now(),
      turn: 1,
      step: 1,
    })
    ;(h.service as any).recordFailure('zai-coding-cn', 'session-none', undefined, { code: 'RATE_LIMIT' }, true)
    const attempt = (h.service as any).attempts.get(attemptKey)
    assert.equal(attempt.keyId, 'k-first')
    assert.equal(attempt.retries, 1)
  } finally {
    await h.close()
  }
})

test('active switch budgets survive wall-clock pruning', async () => {
  const h = await harness()
  try {
    const switchKey = 's\u0000p\u00001\u00001'
    const at = Date.now() - 2 * 60 * 60 * 1000
    ;(h.service as any).switches.set(switchKey, { count: 1, at })
    ;(h.service as any).stepAttempts.set(switchKey, {
      keyId: 'k',
      retries: 0,
      at,
      turn: 1,
      step: 1,
      usedManagedKey: true,
    })
    ;(h.service as any).pruneAttempts(Date.now())
    assert.equal((h.service as any).switches.has(switchKey), true)
    ;(h.service as any).stepAttempts.delete(switchKey)
    ;(h.service as any).pruneAttempts(Date.now())
    assert.equal((h.service as any).switches.has(switchKey), false)
  } finally {
    await h.close()
  }
})


test('release leaves an externally replaced native profile untouched', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    const record = h.store.provider('zai-coding-cn')!
    const ref = record.keys[0].ref
    const live = h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn']
    live.apiKeyEnv = 'SOME_OTHER_REF'
    await h.service.releaseProvider('zai-coding-cn')
    assert.equal(h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].apiKeyEnv, 'SOME_OTHER_REF')
    assert.equal(h.store.provider('zai-coding-cn'), undefined)
    assert.equal(h.credentials.refs.has(ref), false)
  } finally {
    await h.close()
  }
})

test('release leaves an externally replaced extra route untouched', async () => {
  const h = await harness()
  try {
    await h.service.addExtraProvider('deepinfra', 'main', 'sk-deepinfra')
    const record = h.store.provider('deepinfra')!
    const live = h.settings.valueOf('llm-pi-ai').providers.deepinfra
    live.apiKeyEnv = 'SOME_OTHER_REF'
    await h.service.releaseProvider('deepinfra')
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.deepinfra.apiKeyEnv, 'SOME_OTHER_REF')
    assert.equal(h.store.provider('deepinfra'), undefined)
    assert.equal(h.credentials.refs.has(record.keys[0].ref), false)
  } finally {
    await h.close()
  }
})

test('a partially deleted pool records per-key deletion progress', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    const record = h.store.provider('zai-coding-cn')!
    h.credentials.raw.failUnsetRefs.add(record.keys[1].ref)
    await assert.rejects(() => h.service.releaseProvider('zai-coding-cn'), /credential store locked/)
    assert.equal(record.keys[0].valueMissing, true)
    assert.equal(record.keys[1].valueMissing, false)
    assert.equal(h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].apiKeyEnv, record.brokerRef)
    h.credentials.raw.failUnsetRefs.clear()
    await h.service.releaseProvider('zai-coding-cn')
    assert.equal(h.store.provider('zai-coding-cn'), undefined)
  } finally {
    await h.close()
  }
})

test('concurrent first selections bind one sticky key', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    const [first, second] = await Promise.all([
      h.service.selectKey('zai-coding-cn', 'session-concurrent'),
      h.service.selectKey('zai-coding-cn', 'session-concurrent'),
    ])
    assert.equal(first.key!.id, second.key!.id)
    assert.equal(h.store.binding('session-concurrent', 'zai-coding-cn')!.keyId, first.key!.id)
  } finally {
    await h.close()
  }
})

test('attempt pruning keeps an active step whose latest switch is recent', async () => {
  const h = await harness()
  try {
    const now = Date.now()
    const activeAttempt = 's\u0000p'
    const activeSwitch = 's\u0000p\u00001\u00001'
    ;(h.service as any).attempts.set(activeAttempt, {
      keyId: 'k',
      retries: 0,
      at: now - 2 * 60 * 60 * 1000,
      turn: 1,
      step: 1,
      usedManagedKey: true,
    })
    ;(h.service as any).switches.set(activeSwitch, { count: 1, at: now - 1000 })
    for (let index = 0; index < 128; index += 1) {
      ;(h.service as any).attempts.set(`d${index}\u0000p`, {
        keyId: 'k',
        retries: 0,
        at: now - 2 * 60 * 60 * 1000,
        turn: 2,
        step: 1,
        usedManagedKey: true,
      })
    }
    ;(h.service as any).pruneAttempts(now)
    assert.equal((h.service as any).attempts.has(activeAttempt), true)
    assert.equal((h.service as any).switches.has(activeSwitch), true)
  } finally {
    await h.close()
  }
})


test('an unreadable snapshot does not re-enable a known binding mismatch', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].apiKeyEnv = 'SOME_OTHER_REF'
    h.service.getState() // populate the confirmed mismatch cache
    h.settings.failDescribe = true
    const selectSpy = vi.spyOn(h.service, 'selectKey')
    const iterable = h.service.streamListener(
      { provider: 'zai-coding-cn', model: 'model', sessionId: 'session-known-mismatch', messages: [] },
      async function* () {
        yield { type: 'text' }
      } as any,
    )
    for await (const _chunk of iterable) {
      // consume
    }
    assert.equal(selectSpy.mock.calls.length, 0)
    selectSpy.mockRestore()
    h.settings.failDescribe = false
  } finally {
    await h.close()
  }
})

test('release refuses to proceed when settings are unreadable', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    const record = h.store.provider('zai-coding-cn')!
    const ref = record.keys[0].ref
    h.settings.failDescribe = true
    await assert.rejects(() => h.service.releaseProvider('zai-coding-cn'), /unreadable/)
    assert.equal(h.credentials.refs.has(ref), true)
    assert.notEqual(h.store.provider('zai-coding-cn'), undefined)
    h.settings.failDescribe = false
  } finally {
    await h.close()
  }
})


test('an alternate with a removed credential does not cool the current key', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    await h.service.setSettings({ retryCount: 1 })
    const record = h.store.provider('zai-coding-cn')!
    const [current, alternate] = record.keys
    const selected = await h.service.selectKey('zai-coding-cn', 'session-alternate')
    assert.equal(selected.key!.id, current.id)
    ;(h.service as any).attempts.set('session-alternate\u0000zai-coding-cn', {
      keyId: current.id,
      retries: 0,
      at: Date.now(),
      turn: 9,
      step: 1,
      usedManagedKey: true,
    })
    h.credentials.refs.delete(alternate.ref)
    const alternateFailure = { code: 'RATE_LIMIT', message: 'busy' }
    linkFailure(h, 'zai-coding-cn', 'session-alternate', current.id, alternateFailure)
    const payload = {
      provider: 'zai-coding-cn',
      turn: 9,
      step: 1,
      failure: alternateFailure,
      signal: { aborted: false },
      agent: { session: { id: 'session-alternate' } },
    } as unknown as RequestErrorPayload
    const next = vi.fn(async () => ({ kind: 'retry' as const }))
    assert.deepEqual(await h.service.requestErrorListener(payload, next), { kind: 'retry' })
    ;(h.service as any).recordStreamAttempt('zai-coding-cn', 'session-alternate', current.id, true)
    assert.deepEqual(await h.service.requestErrorListener(payload, next), { kind: 'retry' })
    assert.equal(next.mock.calls.length, 1)
    assert.equal(current.cooldownUntil, 0)
    assert.equal(alternate.valueMissing, true)
    assert.equal(h.store.binding('session-alternate', 'zai-coding-cn')!.keyId, current.id)
  } finally {
    await h.close()
  }
})


test('concurrent steps keep separate retry budgets', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.setSettings({ retryCount: 1 })
    const key = h.store.provider('zai-coding-cn')!.keys[0]
    ;(h.service as any).attempts.set('session-steps\u0000zai-coding-cn', {
      keyId: key.id,
      retries: 0,
      at: Date.now(),
      turn: 1,
      step: 1,
      usedManagedKey: true,
    })
    const failureA = { code: 'RATE_LIMIT', message: 'busy-a' }
    const failureB = { code: 'RATE_LIMIT', message: 'busy-b' }
    linkFailure(h, 'zai-coding-cn', 'session-steps', key.id, failureA)
    linkFailure(h, 'zai-coding-cn', 'session-steps', key.id, failureB)
    const payload = (failure: object, turn: number) => ({
      provider: 'zai-coding-cn',
      turn,
      step: 1,
      failure,
      signal: { aborted: false },
      agent: { session: { id: 'session-steps' } },
    }) as unknown as RequestErrorPayload
    const next = vi.fn(async () => undefined)
    assert.deepEqual(await h.service.requestErrorListener(payload(failureA, 1), next), { kind: 'retry' })
    assert.deepEqual(await h.service.requestErrorListener(payload(failureB, 2), next), { kind: 'retry' })
    assert.equal(await h.service.requestErrorListener(payload(failureA, 1), next), undefined)
    assert.equal(next.mock.calls.length, 1)
    assert.equal((h.service as any).stepAttempts.get('session-steps\u0000zai-coding-cn\u00001\u00001'), undefined)
    assert.equal((h.service as any).stepAttempts.get('session-steps\u0000zai-coding-cn\u00002\u00001').retries, 1)
  } finally {
    await h.close()
  }
})

test('a finish without broker evidence is not attributed to a managed key', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    const key = h.store.provider('zai-coding-cn')!.keys[0]
    const iterable = h.service.streamListener(
      { provider: 'zai-coding-cn', model: 'model', sessionId: 'session-no-evidence', messages: [] },
      async function* () {
        yield { type: 'finish', reason: { kind: 'error', failure: { code: 'RATE_LIMIT' } } }
      } as any,
    )
    for await (const _chunk of iterable) {
      // consume
    }
    assert.equal((h.service as any).attempts.has('session-no-evidence\u0000zai-coding-cn'), false)
    const next = vi.fn(async () => undefined)
    const payload = {
      provider: 'zai-coding-cn',
      turn: 1,
      step: 1,
      failure: { code: 'RATE_LIMIT', message: 'busy' },
      signal: { aborted: false },
      agent: { session: { id: 'session-no-evidence' } },
    } as unknown as RequestErrorPayload
    assert.equal(await h.service.requestErrorListener(payload, next), undefined)
    assert.equal(next.mock.calls.length, 1)
    assert.equal(key.cooldownUntil, 0)
  } finally {
    await h.close()
  }
})


test('root-namespace compensation restores the live apiKeyEnv', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('deepseek-official')
    const record = h.store.provider('deepseek-official')!
    h.credentials.raw.failUnset = true
    await assert.rejects(() => h.service.releaseProvider('deepseek-official'), /credential store locked/)
    assert.equal(h.settings.valueOf('llm-deepseek-api-key').apiKeyEnv, record.brokerRef)
    h.credentials.raw.failUnset = false
    await h.service.releaseProvider('deepseek-official')
    assert.equal(h.settings.valueOf('llm-deepseek-api-key').apiKeyEnv, 'DEEPSEEK_API_KEY')
  } finally {
    await h.close()
  }
})

test('a mismatch release records partial deletion without touching the profile', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    const record = h.store.provider('zai-coding-cn')!
    h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].apiKeyEnv = 'SOME_OTHER_REF'
    h.credentials.raw.failUnsetRefs.add(record.keys[1].ref)
    await assert.rejects(() => h.service.releaseProvider('zai-coding-cn'), /credential store locked/)
    assert.equal(h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].apiKeyEnv, 'SOME_OTHER_REF')
    assert.equal(record.keys[0].valueMissing, true)
    assert.equal(record.keys[1].valueMissing, false)
    assert.notEqual(h.store.provider('zai-coding-cn'), undefined)
    h.credentials.raw.failUnsetRefs.clear()
    await h.service.releaseProvider('zai-coding-cn')
    assert.equal(h.store.provider('zai-coding-cn'), undefined)
    assert.equal(h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].apiKeyEnv, 'SOME_OTHER_REF')
  } finally {
    await h.close()
  }
})


test('a retried step refreshes attribution to the key it actually used', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    await h.service.setSettings({ retryCount: 1 })
    const record = h.store.provider('zai-coding-cn')!
    const [first, second] = record.keys
    ;(h.service as any).attempts.set('session-retry\u0000zai-coding-cn', {
      keyId: first.id,
      retries: 0,
      at: Date.now(),
      turn: 1,
      step: 1,
      usedManagedKey: true,
    })
    const failureOne = { code: 'RATE_LIMIT', message: 'busy-one' }
    const failureTwo = { code: 'RATE_LIMIT', message: 'busy-two' }
    const failureThree = { code: 'RATE_LIMIT', message: 'busy-three' }
    linkFailure(h, 'zai-coding-cn', 'session-retry', first.id, failureOne)
    const payload = (failure: object) => ({
      provider: 'zai-coding-cn',
      turn: 1,
      step: 1,
      failure,
      signal: { aborted: false },
      agent: { session: { id: 'session-retry' } },
    }) as unknown as RequestErrorPayload
    assert.deepEqual(await h.service.requestErrorListener(payload(failureOne), async () => ({ kind: 'retry' as const })), { kind: 'retry' })
    linkFailure(h, 'zai-coding-cn', 'session-retry', second.id, failureTwo)
    assert.deepEqual(await h.service.requestErrorListener(payload(failureTwo), async () => ({ kind: 'retry' as const })), { kind: 'retry' })
    linkFailure(h, 'zai-coding-cn', 'session-retry', second.id, failureThree)
    assert.deepEqual(await h.service.requestErrorListener(payload(failureThree), async () => ({ kind: 'retry' as const })), { kind: 'retry' })
    assert.equal(second.cooldownUntil > 0, true)
    assert.equal(first.cooldownUntil, 0)
  } finally {
    await h.close()
  }
})

test('a retry on an external credential does not cool a managed key', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.setSettings({ retryCount: 1 })
    const key = h.store.provider('zai-coding-cn')!.keys[0]
    ;(h.service as any).attempts.set('session-external\u0000zai-coding-cn', {
      keyId: key.id,
      retries: 0,
      at: Date.now(),
      turn: 1,
      step: 1,
      usedManagedKey: true,
    })
    const payload = {
      provider: 'zai-coding-cn',
      turn: 1,
      step: 1,
      failure: { code: 'RATE_LIMIT', message: 'busy' },
      signal: { aborted: false },
      agent: { session: { id: 'session-external' } },
    } as unknown as RequestErrorPayload
    assert.deepEqual(await h.service.requestErrorListener(payload, async () => ({ kind: 'retry' as const })), { kind: 'retry' })
    ;(h.service as any).recordStreamAttempt('zai-coding-cn', 'session-external', undefined, false)
    const next = vi.fn(async () => undefined)
    assert.equal(await h.service.requestErrorListener(payload, next), undefined)
    assert.equal(next.mock.calls.length, 1)
    assert.equal(key.cooldownUntil, 0)
  } finally {
    await h.close()
  }
})

test('first errors of concurrent steps claim separate stream attempts', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    await h.service.setSettings({ retryCount: 2 })
    const [first, second] = h.store.provider('zai-coding-cn')!.keys
    ;(h.service as any).attempts.set('session-concurrent-events\u0000zai-coding-cn', {
      keyId: first.id,
      retries: 0,
      at: Date.now(),
      usedManagedKey: true,
    })
    ;(h.service as any).recordStreamAttempt('zai-coding-cn', 'session-concurrent-events', first.id, true)
    ;(h.service as any).recordStreamAttempt('zai-coding-cn', 'session-concurrent-events', second.id, true)
    const payload = (turn: number) => ({
      provider: 'zai-coding-cn',
      turn,
      step: 1,
      failure: { code: 'RATE_LIMIT', message: 'busy' },
      signal: { aborted: false },
      agent: { session: { id: 'session-concurrent-events' } },
    }) as unknown as RequestErrorPayload
    await h.service.requestErrorListener(payload(1), async () => ({ kind: 'retry' as const }))
    await h.service.requestErrorListener(payload(2), async () => ({ kind: 'retry' as const }))
    assert.equal((h.service as any).stepAttempts.get('session-concurrent-events\u0000zai-coding-cn\u00001\u00001').keyId, first.id)
    assert.equal((h.service as any).stepAttempts.get('session-concurrent-events\u0000zai-coding-cn\u00002\u00001').keyId, second.id)
  } finally {
    await h.close()
  }
})


test('unscoped broker resolution skips paused keys', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    const provider = h.store.provider('zai-coding-cn')!
    const [first, second] = provider.keys
    await h.service.updateKey('zai-coding-cn', first.id, { enabled: false })
    const paused = await h.credentials.raw.resolve(provider.brokerRef)
    assert.equal(paused!.value, 'sk-second')
    await h.service.updateKey('zai-coding-cn', second.id, { enabled: false })
    assert.equal(await h.credentials.raw.resolve(provider.brokerRef), undefined)
  } finally {
    await h.close()
  }
})

test('a delegated non-failover failure is consumed before the next attribution', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    await h.service.setSettings({ retryCount: 1 })
    const [first, second] = h.store.provider('zai-coding-cn')!.keys
    const failureA = { code: 'INVALID_REQUEST', message: 'bad request' }
    const failureB = { code: 'RATE_LIMIT', message: 'busy' }
    ;(h.service as any).recordStreamAttempt('zai-coding-cn', 'session-linked', first.id, true, failureA)
    ;(h.service as any).recordStreamAttempt('zai-coding-cn', 'session-linked', second.id, true, failureB)
    const payload = (failure: object, turn: number) => ({
      provider: 'zai-coding-cn',
      turn,
      step: 1,
      failure,
      signal: { aborted: false },
      agent: { session: { id: 'session-linked' } },
    }) as unknown as RequestErrorPayload
    const next = vi.fn(async () => undefined)
    assert.equal(await h.service.requestErrorListener(payload(failureA, 1), next), undefined)
    assert.equal(next.mock.calls.length, 1)
    assert.deepEqual(await h.service.requestErrorListener(payload(failureB, 2), async () => ({ kind: 'retry' as const })), { kind: 'retry' })
    assert.equal((h.service as any).stepAttempts.get('session-linked\u0000zai-coding-cn\u00002\u00001').keyId, second.id)
  } finally {
    await h.close()
  }
})

test('linked failures are attributed even when callbacks arrive out of order', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    await h.service.setSettings({ retryCount: 2 })
    const [first, second] = h.store.provider('zai-coding-cn')!.keys
    const failureA = { code: 'RATE_LIMIT', message: 'busy-a' }
    const failureB = { code: 'RATE_LIMIT', message: 'busy-b' }
    ;(h.service as any).recordStreamAttempt('zai-coding-cn', 'session-reversed', first.id, true, failureA)
    ;(h.service as any).recordStreamAttempt('zai-coding-cn', 'session-reversed', second.id, true, failureB)
    const payload = (failure: object, turn: number) => ({
      provider: 'zai-coding-cn',
      turn,
      step: 1,
      failure,
      signal: { aborted: false },
      agent: { session: { id: 'session-reversed' } },
    }) as unknown as RequestErrorPayload
    assert.deepEqual(await h.service.requestErrorListener(payload(failureB, 2), async () => ({ kind: 'retry' as const })), { kind: 'retry' })
    assert.deepEqual(await h.service.requestErrorListener(payload(failureA, 1), async () => ({ kind: 'retry' as const })), { kind: 'retry' })
    assert.equal((h.service as any).stepAttempts.get('session-reversed\u0000zai-coding-cn\u00002\u00001').keyId, second.id)
    assert.equal((h.service as any).stepAttempts.get('session-reversed\u0000zai-coding-cn\u00001\u00001').keyId, first.id)
  } finally {
    await h.close()
  }
})


test('a skipped production stream failure does not pollute the next attribution', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    await h.service.setSettings({ stickySession: false, retryCount: 1 })
    const provider = h.store.provider('zai-coding-cn')!
    const [first, second] = provider.keys
    provider.cursor = 0
    const failureA = { code: 'UNKNOWN_MODEL', message: 'unknown model' }
    const failureB = { code: 'RATE_LIMIT', message: 'busy' }
    await consume(streamFailure(h, 'zai-coding-cn', 'session-production', failureA))
    const next = vi.fn(async () => undefined)
    const payload = (failure: object, turn: number) => ({
      provider: 'zai-coding-cn',
      turn,
      step: 1,
      failure,
      signal: { aborted: false },
      agent: { session: { id: 'session-production' } },
    }) as unknown as RequestErrorPayload
    assert.equal(await h.service.requestErrorListener(payload(failureA, 1), next), undefined)
    assert.equal(next.mock.calls.length, 1)
    await consume(streamFailure(h, 'zai-coding-cn', 'session-production', failureB))
    assert.deepEqual(await h.service.requestErrorListener(payload(failureB, 2), async () => ({ kind: 'retry' as const })), { kind: 'retry' })
    assert.equal((h.service as any).stepAttempts.get('session-production\u0000zai-coding-cn\u00002\u00001').keyId, second.id)
    assert.equal(first.cooldownUntil, 0)
  } finally {
    await h.close()
  }
})

test('production stream failures keep their own attribution when callbacks reverse', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    await h.service.setSettings({ stickySession: false, retryCount: 2 })
    const provider = h.store.provider('zai-coding-cn')!
    const [first, second] = provider.keys
    provider.cursor = 0
    const failureA = { code: 'RATE_LIMIT', message: 'busy-a' }
    const failureB = { code: 'RATE_LIMIT', message: 'busy-b' }
    await consume(streamFailure(h, 'zai-coding-cn', 'session-production-reversed', failureA))
    await consume(streamFailure(h, 'zai-coding-cn', 'session-production-reversed', failureB))
    const payload = (failure: object, turn: number) => ({
      provider: 'zai-coding-cn',
      turn,
      step: 1,
      failure,
      signal: { aborted: false },
      agent: { session: { id: 'session-production-reversed' } },
    }) as unknown as RequestErrorPayload
    assert.deepEqual(await h.service.requestErrorListener(payload(failureB, 2), async () => ({ kind: 'retry' as const })), { kind: 'retry' })
    assert.deepEqual(await h.service.requestErrorListener(payload(failureA, 1), async () => ({ kind: 'retry' as const })), { kind: 'retry' })
    assert.equal((h.service as any).stepAttempts.get('session-production-reversed\u0000zai-coding-cn\u00002\u00001').keyId, second.id)
    assert.equal((h.service as any).stepAttempts.get('session-production-reversed\u0000zai-coding-cn\u00001\u00001').keyId, first.id)
  } finally {
    await h.close()
  }
})

test('a successful mutation surfaces a durable state write failure', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await rm(h.dir, { recursive: true, force: true })
    await writeFile(h.dir, 'blocked')
    await assert.rejects(() => h.service.setSettings({ retryCount: 3 }), /EEXIST|ENOTDIR|not a directory/i)
    await rm(h.dir, { force: true })
    await mkdir(h.dir, { recursive: true })
    await h.store.flush()
    const persisted = JSON.parse(await readFile(join(h.dir, 'state.json'), 'utf8')) as { settings: { retryCount: number } }
    assert.equal(persisted.settings.retryCount, 3)
  } finally {
    await h.close()
  }
})


test('an existing step without request evidence delegates and clears its budget', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    await h.service.setSettings({ retryCount: 2 })
    const [first] = h.store.provider('zai-coding-cn')!.keys
    ;(h.service as any).attempts.set('session-no-evidence-step\u0000zai-coding-cn', {
      keyId: first.id,
      retries: 0,
      at: Date.now(),
      usedManagedKey: true,
    })
    const failureOne = { code: 'RATE_LIMIT', message: 'busy-one' }
    linkFailure(h, 'zai-coding-cn', 'session-no-evidence-step', first.id, failureOne)
    const payload = (failure: object) => ({
      provider: 'zai-coding-cn',
      turn: 1,
      step: 1,
      failure,
      signal: { aborted: false },
      agent: { session: { id: 'session-no-evidence-step' } },
    }) as unknown as RequestErrorPayload
    assert.deepEqual(await h.service.requestErrorListener(payload(failureOne), async () => ({ kind: 'retry' as const })), { kind: 'retry' })
    const next = vi.fn(async () => undefined)
    assert.equal(await h.service.requestErrorListener(payload({ code: 'RATE_LIMIT', message: 'unlinked' }), next), undefined)
    assert.equal(next.mock.calls.length, 1)
    assert.equal((h.service as any).stepAttempts.get('session-no-evidence-step\u0000zai-coding-cn\u00001\u00001'), undefined)
    assert.equal(first.cooldownUntil, 0)
  } finally {
    await h.close()
  }
})

test('a non-sticky retry uses the key selected for the attempt', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    await h.service.setSettings({ stickySession: false, retryCount: 1 })
    const provider = h.store.provider('zai-coding-cn')!
    const [first, second] = provider.keys
    provider.cursor = 1
    ;(h.service as any).attempts.set('session-pin\u0000zai-coding-cn', {
      keyId: first.id,
      retries: 0,
      at: Date.now(),
      usedManagedKey: true,
    })
    const failure = { code: 'RATE_LIMIT', message: 'busy' }
    linkFailure(h, 'zai-coding-cn', 'session-pin', first.id, failure)
    const payload = {
      provider: 'zai-coding-cn',
      turn: 1,
      step: 1,
      failure,
      signal: { aborted: false },
      agent: { session: { id: 'session-pin' } },
    } as unknown as RequestErrorPayload
    assert.deepEqual(await h.service.requestErrorListener(payload, async () => ({ kind: 'retry' as const })), { kind: 'retry' })
    const retry = await h.service.selectKey('zai-coding-cn', 'session-pin', { turn: 1, step: 1 })
    assert.equal(retry.key!.id, first.id)
    const fresh = await h.service.selectKey('zai-coding-cn', 'session-pin')
    assert.equal(fresh.key!.id, second.id)
  } finally {
    await h.close()
  }
})

test('shutdown drains a blocked mutation before the final snapshot', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    const originalFlush = h.store.flush.bind(h.store)
    let release!: () => void
    const gate = new Promise<void>(resolve => { release = resolve })
    ;(h.store as any).flush = async () => {
      await gate
      return originalFlush()
    }
    const pending = h.service.setSettings({ retryCount: 3 })
    await new Promise(resolve => setTimeout(resolve, 0))
    const closing = h.service.close()
    let closed = false
    void closing.then(() => { closed = true })
    await new Promise(resolve => setTimeout(resolve, 0))
    assert.equal(closed, false)
    release()
    await pending
    await closing
    await assert.rejects(() => h.service.setSettings({ retryCount: 1 }), /shutting down/)
    const persisted = JSON.parse(await readFile(join(h.dir, 'state.json'), 'utf8')) as {
      settings: { retryCount: number }
    }
    assert.equal(persisted.settings.retryCount, 3)
  } finally {
    await h.close()
  }
})


test('a non-sticky failover retry uses the verified alternate', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    await h.service.setSettings({ stickySession: false, retryCount: 1 })
    const provider = h.store.provider('zai-coding-cn')!
    const [first, second] = provider.keys
    provider.cursor = 0
    ;(h.service as any).attempts.set('session-switch-pin\u0000zai-coding-cn', {
      keyId: first.id,
      retries: 0,
      at: Date.now(),
      usedManagedKey: true,
    })
    const failureOne = { code: 'RATE_LIMIT', message: 'busy-one' }
    const failureTwo = { code: 'RATE_LIMIT', message: 'busy-two' }
    const payload = (failure: object) => ({
      provider: 'zai-coding-cn',
      turn: 1,
      step: 1,
      failure,
      signal: { aborted: false },
      agent: { session: { id: 'session-switch-pin' } },
    }) as unknown as RequestErrorPayload
    linkFailure(h, 'zai-coding-cn', 'session-switch-pin', first.id, failureOne)
    assert.deepEqual(await h.service.requestErrorListener(payload(failureOne), async () => ({ kind: 'retry' as const })), { kind: 'retry' })
    linkFailure(h, 'zai-coding-cn', 'session-switch-pin', first.id, failureTwo)
    assert.deepEqual(await h.service.requestErrorListener(payload(failureTwo), async () => ({ kind: 'retry' as const })), { kind: 'retry' })
    const retry = await h.service.selectKey('zai-coding-cn', 'session-switch-pin', { turn: 1, step: 1 })
    assert.equal(retry.key!.id, second.id)
    assert.equal(first.cooldownUntil > 0, true)
  } finally {
    await h.close()
  }
})


test('step-scoped retry pins are consumed only for the matching step', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    const provider = h.store.provider('zai-coding-cn')!
    const [first, second] = provider.keys
    provider.cursor = 0
    ;(h.service as any).pinRetry('zai-coding-cn', 'session-pins', 1, 1, first.id)
    ;(h.service as any).pinRetry('zai-coding-cn', 'session-pins', 2, 1, second.id)
    const firstStep = await h.service.selectKey('zai-coding-cn', 'session-pins', { turn: 1, step: 1 })
    assert.equal(firstStep.key!.id, first.id)
    assert.equal((h.service as any).retryBindings.size, 1)
    const secondStep = await h.service.selectKey('zai-coding-cn', 'session-pins', { turn: 2, step: 1 })
    assert.equal(secondStep.key!.id, second.id)
    assert.equal((h.service as any).retryBindings.size, 0)
  } finally {
    await h.close()
  }
})

test('rebuilding another provider preserves unrelated retry pins', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    const pinKey = 'session-rebuild\u0000zai-coding-cn\u00001\u00001'
    ;(h.service as any).pinRetry('zai-coding-cn', 'session-rebuild', 1, 1, h.store.provider('zai-coding-cn')!.keys[0].id)
    assert.equal((h.service as any).retryBindings.has(pinKey), true)
    await h.service.adoptProvider('anthropic')
    assert.equal((h.service as any).retryBindings.has(pinKey), true)
    await h.service.releaseProvider('anthropic')
    assert.equal((h.service as any).retryBindings.has(pinKey), true)
  } finally {
    await h.close()
  }
})

test('retry budgets are tracked per key within one step', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    await h.service.setSettings({ retryCount: 1 })
    const [first, second] = h.store.provider('zai-coding-cn')!.keys
    const switchKey = 'session-per-key\u0000zai-coding-cn\u00001\u00001'
    ;(h.service as any).stepAttempts.set(switchKey, {
      keyId: first.id,
      retries: 1,
      at: Date.now(),
      turn: 1,
      step: 1,
      usedManagedKey: true,
      keyRetries: { [first.id]: 1 },
    })
    const failureB = { code: 'RATE_LIMIT', message: 'busy-b1' }
    const failureA = { code: 'RATE_LIMIT', message: 'busy-a2' }
    const payload = (failure: object) => ({
      provider: 'zai-coding-cn',
      turn: 1,
      step: 1,
      failure,
      signal: { aborted: false },
      agent: { session: { id: 'session-per-key' } },
    }) as unknown as RequestErrorPayload
    linkFailure(h, 'zai-coding-cn', 'session-per-key', second.id, failureB)
    assert.deepEqual(await h.service.requestErrorListener(payload(failureB), async () => ({ kind: 'retry' as const })), { kind: 'retry' })
    const afterB = (h.service as any).stepAttempts.get(switchKey)
    assert.equal(afterB.keyId, second.id)
    assert.equal(afterB.retries, 1)
    assert.equal(afterB.keyRetries[second.id], 1)
    linkFailure(h, 'zai-coding-cn', 'session-per-key', first.id, failureA)
    assert.deepEqual(await h.service.requestErrorListener(payload(failureA), async () => ({ kind: 'retry' as const })), { kind: 'retry' })
    assert.equal(first.cooldownUntil > 0, true)
    assert.equal(second.cooldownUntil, 0)
  } finally {
    await h.close()
  }
})


test('a production retry consumes the pending step pin and clears it on success', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    await h.service.setSettings({ stickySession: false, retryCount: 1 })
    const provider = h.store.provider('zai-coding-cn')!
    const [first, second] = provider.keys
    provider.cursor = 1
    ;(h.service as any).attempts.set('session-production-pin\u0000zai-coding-cn', {
      keyId: first.id,
      retries: 0,
      at: Date.now(),
      usedManagedKey: true,
    })
    const failure = { code: 'RATE_LIMIT', message: 'busy' }
    linkFailure(h, 'zai-coding-cn', 'session-production-pin', first.id, failure)
    const payload = {
      provider: 'zai-coding-cn',
      turn: 1,
      step: 1,
      failure,
      signal: { aborted: false },
      agent: { session: { id: 'session-production-pin' } },
    } as unknown as RequestErrorPayload
    assert.deepEqual(await h.service.requestErrorListener(payload, async () => ({ kind: 'retry' as const })), { kind: 'retry' })
    h.service.noteRequestStep({ agent: { session: { id: 'session-production-pin' } }, turn: 1, step: 1 }, 'zai-coding-cn')
    let seen: { value?: string } | undefined
    const iterable = h.service.streamListener(
      { provider: 'zai-coding-cn', model: 'model', sessionId: 'session-production-pin', messages: [] },
      async function* () {
        seen = await h.credentials.raw.resolve(provider.brokerRef)
        yield { type: 'finish', reason: { kind: 'stop' } }
      } as any,
    )
    await consume(iterable)
    assert.equal(seen!.value, 'sk-existing-zai')
    assert.equal((h.service as any).retryBindings.size, 0)
  } finally {
    await h.close()
  }
})

test('failover carries a candidate key already-spent retry budget', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    await h.service.setSettings({ retryCount: 1 })
    const [first, second] = h.store.provider('zai-coding-cn')!.keys
    const switchKey = 'session-carry\u0000zai-coding-cn\u00001\u00001'
    ;(h.service as any).stepAttempts.set(switchKey, {
      keyId: first.id,
      retries: 1,
      at: Date.now(),
      turn: 1,
      step: 1,
      usedManagedKey: true,
      keyRetries: { [first.id]: 1, [second.id]: 1 },
    })
    const failure = { code: 'RATE_LIMIT', message: 'busy' }
    linkFailure(h, 'zai-coding-cn', 'session-carry', first.id, failure)
    const payload = {
      provider: 'zai-coding-cn',
      turn: 1,
      step: 1,
      failure,
      signal: { aborted: false },
      agent: { session: { id: 'session-carry' } },
    } as unknown as RequestErrorPayload
    assert.deepEqual(await h.service.requestErrorListener(payload, async () => ({ kind: 'retry' as const })), { kind: 'retry' })
    const switched = (h.service as any).stepAttempts.get(switchKey)
    assert.equal(switched.keyId, second.id)
    assert.equal(switched.retries, 1)
  } finally {
    await h.close()
  }
})


test('a selection without the recovery context does not steal a step pin', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    await h.service.setSettings({ stickySession: false, retryCount: 1 })
    const provider = h.store.provider('zai-coding-cn')!
    const [first] = provider.keys
    ;(h.service as any).attempts.set('session-not-stolen\u0000zai-coding-cn', {
      keyId: first.id,
      retries: 0,
      at: Date.now(),
      usedManagedKey: true,
    })
    const failure = { code: 'RATE_LIMIT', message: 'busy' }
    linkFailure(h, 'zai-coding-cn', 'session-not-stolen', first.id, failure)
    const payload = {
      provider: 'zai-coding-cn',
      turn: 1,
      step: 1,
      failure,
      signal: { aborted: false },
      agent: { session: { id: 'session-not-stolen' } },
    } as unknown as RequestErrorPayload
    assert.deepEqual(await h.service.requestErrorListener(payload, async () => ({ kind: 'retry' as const })), { kind: 'retry' })
    ;(h.service as any).requestSteps.delete('session-not-stolen')
    const iterable = h.service.streamListener(
      { provider: 'zai-coding-cn', model: 'model', sessionId: 'session-not-stolen', messages: [] },
      async function* () {
        await h.credentials.raw.resolve(provider.brokerRef)
        yield { type: 'text' }
      } as any,
    )
    await consume(iterable)
    assert.equal((h.service as any).retryBindings.size, 1)
    const pinned = await h.service.selectKey('zai-coding-cn', 'session-not-stolen', { turn: 1, step: 1 })
    assert.equal(pinned.key!.id, first.id)
  } finally {
    await h.close()
  }
})


test('a non-sticky three-key failover retry uses the verified alternate', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    await h.service.addKey('zai-coding-cn', 'third', 'sk-third')
    await h.service.setSettings({ stickySession: false, retryCount: 1 })
    const provider = h.store.provider('zai-coding-cn')!
    const [first, second] = provider.keys
    const switchKey = 'session-three\u0000zai-coding-cn\u00001\u00001'
    ;(h.service as any).stepAttempts.set(switchKey, {
      keyId: first.id,
      retries: 1,
      at: Date.now(),
      turn: 1,
      step: 1,
      usedManagedKey: true,
      keyRetries: { [first.id]: 1 },
    })
    provider.cursor = 1
    const failure = { code: 'RATE_LIMIT', message: 'busy' }
    linkFailure(h, 'zai-coding-cn', 'session-three', first.id, failure)
    const payload = {
      provider: 'zai-coding-cn',
      turn: 1,
      step: 1,
      failure,
      signal: { aborted: false },
      agent: { session: { id: 'session-three' } },
    } as unknown as RequestErrorPayload
    assert.deepEqual(await h.service.requestErrorListener(payload, async () => ({ kind: 'retry' as const })), { kind: 'retry' })
    h.service.noteRequestStep({ agent: { session: { id: 'session-three' } }, turn: 1, step: 1 }, 'zai-coding-cn')
    let seen: { value?: string } | undefined
    const iterable = h.service.streamListener(
      { provider: 'zai-coding-cn', model: 'model', sessionId: 'session-three', messages: [] },
      async function* () {
        seen = await h.credentials.raw.resolve(provider.brokerRef)
        yield { type: 'finish', reason: { kind: 'stop' } }
      } as any,
    )
    await consume(iterable)
    assert.equal(seen!.value, 'sk-second')
    assert.equal(second.totalUses, 1)
  } finally {
    await h.close()
  }
})

test('a new step preserves another in-flight step retry pin', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    await h.service.setSettings({ stickySession: false, retryCount: 1 })
    const [first] = h.store.provider('zai-coding-cn')!.keys
    ;(h.service as any).attempts.set('session-abandon\u0000zai-coding-cn', {
      keyId: first.id,
      retries: 0,
      at: Date.now(),
      usedManagedKey: true,
    })
    const failure = { code: 'RATE_LIMIT', message: 'busy' }
    linkFailure(h, 'zai-coding-cn', 'session-abandon', first.id, failure)
    const payload = {
      provider: 'zai-coding-cn',
      turn: 1,
      step: 1,
      failure,
      signal: { aborted: false },
      agent: { session: { id: 'session-abandon' } },
    } as unknown as RequestErrorPayload
    assert.deepEqual(await h.service.requestErrorListener(payload, async () => ({ kind: 'retry' as const })), { kind: 'retry' })
    h.service.noteRequestStep({ agent: { session: { id: 'session-abandon' } }, turn: 2, step: 1 }, 'zai-coding-cn')
    // The pin recorded for turn 1 must still be consumable by its own step
    // after a newer step has been noted.
    const pinned = await h.service.selectKey('zai-coding-cn', 'session-abandon', { turn: 1, step: 1 })
    assert.equal(pinned.key!.id, first.id)
  } finally {
    await h.close()
  }
})


test('the request-step observer records the provider the routing modifier finally selects (I-000043)', async () => {
  // The host's model-selection modifier replaces the provider inside `next()`.
  // An observer registered WITHOUT prepend runs after it, so it reads the
  // pre-routing route: the step is then keyed to a provider that never streams,
  // the retry pin is never consumed, and the wrong route's counter moves.
  const h = await pluginHarness({ modelRouting: { provider: 'deepseek-official' } })
  try {
    // Both routes must be managed: the observer ignores unmanaged providers.
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.adoptProvider('deepseek-official')
    await h.emit('agent/request', { agent: { session: { id: 'session-routing' } }, turn: 3, step: 2 }, () => ({ provider: 'zai-coding-cn' }))
    const steps = (h.service as any).requestSteps as Map<string, { turn: number; step: number }>
    assert.equal(steps.get('session-routing\u0000deepseek-official')?.turn, 3)
    assert.equal(steps.get('session-routing\u0000deepseek-official')?.step, 2)
    // The route the modifier replaced must not carry the step.
    assert.equal(steps.has('session-routing\u0000zai-coding-cn'), false)
  } finally {
    await h.close()
  }
})

test('a short-circuiting routing listener still leaves the request step recorded (I-000043)', async () => {
  // A prepended observer runs outside the modifier chain, so it observes the
  // request even when an outer listener answers without calling `next()`.
  const h = await pluginHarness({ modelRouting: { provider: 'deepseek-official', shortCircuit: true } })
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.adoptProvider('deepseek-official')
    await h.emit('agent/request', { agent: { session: { id: 'session-short-circuit' } }, turn: 1, step: 4 }, () => ({ provider: 'zai-coding-cn' }))
    const steps = (h.service as any).requestSteps as Map<string, { turn: number; step: number }>
    assert.equal(steps.get('session-short-circuit\u0000deepseek-official')?.step, 4)
    assert.equal(steps.get('session-short-circuit\u0000deepseek-official')?.turn, 1)
  } finally {
    await h.close()
  }
})

test('a failover recovery returns the failing step identity to the retry stream (I-000041)', async () => {
  // The recovery identity must survive the request boundary: the step is
  // recorded by the `agent/request` waterfall, the failing attempt reports
  // through `agent/request-error`, and the retry's `llm/stream` — not a direct
  // `selectKey` call — must consume that step's pin and land on the alternate.
  // An unrelated step running in between must neither consume nor inherit it.
  const h = await pluginHarness()
  try {
    const service = h.service
    await service.adoptProvider('zai-coding-cn')
    await service.addKey('zai-coding-cn', 'second', 'sk-second')
    await service.addKey('zai-coding-cn', 'third', 'sk-third')
    await service.setSettings({ stickySession: false, retryCount: 1 })
    const provider = service.store.provider('zai-coding-cn')!
    provider.cursor = 0
    const [first, second] = provider.keys
    const failure = { code: 'RATE_LIMIT', message: 'busy' }
    const step = { turn: 2, step: 3 }
    const seen: Array<string | undefined> = []
    const request = (at = step): unknown =>
      h.emit('agent/request', { agent: { session: { id: 'session-recovery' } }, ...at }, () => ({ provider: 'zai-coding-cn' }))
    const stream = (): Promise<void> => consume(h.emit('llm/stream', {
      provider: 'zai-coding-cn',
      model: 'model',
      sessionId: 'session-recovery',
      messages: [],
    }, async function* () {
      // Resolve inside the wrapped scope so the broker marks the attempt as
      // having used a managed credential.
      seen.push((await h.credentials.raw.resolve(provider.brokerRef))?.value)
      yield { type: 'finish', reason: { kind: 'error', failure } }
    }) as AsyncIterable<unknown>)
    const fail = (at = step): unknown => h.emit('agent/request-error', {
      provider: 'zai-coding-cn',
      ...at,
      failure,
      signal: { aborted: false },
      agent: { session: { id: 'session-recovery' } },
    }, async () => undefined)

    // Failure one spends the step's retry budget on the key that streamed.
    await request()
    await stream()
    assert.deepEqual(await fail(), { kind: 'retry' })
    // Failure two fails over and pins the alternate for this very step.
    await request()
    await stream()
    assert.deepEqual(await fail(), { kind: 'retry' })
    const pins = (service as any).retryBindings as Map<string, { keyId: string }>
    assert.equal(pins.get('session-recovery\u0000zai-coding-cn\u00002\u00003')?.keyId, second.id)

    // A concurrent step's stream advances the pool but must not touch the pin.
    await request({ turn: 2, step: 4 })
    await stream()
    assert.equal(pins.size, 1)

    // The failing step's retry reaches the alternate through the stream
    // boundary — not the third key, not the cooled one.
    await request()
    await stream()
    assert.equal(seen.at(-1), 'sk-second')
    assert.equal(pins.size, 0)
    assert.equal(provider.keys.find(key => key.id === first.id)!.cooldownUntil > 0, true)
  } finally {
    await h.close()
  }
})

test('request steps are keyed per provider', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.adoptProvider('anthropic')
    h.service.noteRequestStep({ agent: { session: { id: 'session-provider' } }, turn: 1, step: 1 }, 'zai-coding-cn')
    h.service.noteRequestStep({ agent: { session: { id: 'session-provider' } }, turn: 2, step: 1 }, 'anthropic')
    assert.equal((h.service as any).requestSteps.get('session-provider\u0000zai-coding-cn').turn, 1)
    assert.equal((h.service as any).requestSteps.get('session-provider\u0000anthropic').turn, 2)
  } finally {
    await h.close()
  }
})


test('a purpose-scoped stream leaves the agent step pin untouched', async () => {
  const h = await pluginHarness()
  try {
    const service = h.service
    await service.adoptProvider('zai-coding-cn')
    await service.addKey('zai-coding-cn', 'second', 'sk-second')
    await service.setSettings({ stickySession: false, retryCount: 1 })
    const provider = service.store.provider('zai-coding-cn')!
    provider.cursor = 0
    const failure = { code: 'RATE_LIMIT', message: 'busy' }
    const seen: Array<string | undefined> = []
    const request = (): unknown =>
      h.emit('agent/request', { agent: { session: { id: 'session-bypass' } }, turn: 1, step: 1 }, () => ({ provider: 'zai-coding-cn' }))
    const stream = (chunks: unknown[], purpose?: string): Promise<void> => consume(h.emit('llm/stream', {
      provider: 'zai-coding-cn',
      model: 'model',
      sessionId: 'session-bypass',
      ...(purpose === undefined ? {} : { purpose }),
      messages: [],
    }, async function* () {
      seen.push((await h.credentials.raw.resolve(provider.brokerRef))?.value)
      yield* chunks
    }) as AsyncIterable<unknown>)

    // A failing step pins the first key for its retry.
    await request()
    await stream([{ type: 'finish', reason: { kind: 'error', failure } }])
    assert.deepEqual(await h.emit('agent/request-error', {
      provider: 'zai-coding-cn',
      turn: 1,
      step: 1,
      failure,
      signal: { aborted: false },
      agent: { session: { id: 'session-bypass' } },
    }, async () => undefined), { kind: 'retry' })

    // A compaction bypass on the same session and provider must neither
    // consume nor clear the pending pin.
    await stream([{ type: 'finish', reason: { kind: 'stop' } }], 'compaction')

    // The retry stream still consumes the untouched pin.
    await request()
    provider.cursor = 1 // without the pin, round-robin would now pick the second key
    await stream([{ type: 'finish', reason: { kind: 'stop' } }])
    assert.deepEqual(seen, ['sk-existing-zai', 'sk-second', 'sk-existing-zai'])
  } finally {
    await h.close()
  }
})

test('unmanaged provider requests do not create step records', async () => {
  const h = await pluginHarness()
  try {
    const service = h.service
    await service.adoptProvider('zai-coding-cn')
    await service.setSettings({ stickySession: false })
    const managed = service.store.provider('zai-coding-cn')!
    // A step is noted for an unmanaged provider route, but the plugin keeps
    // no record: the stream passes through unwrapped and the broker supplies
    // no credential for it.
    await h.emit('agent/request', { agent: { session: { id: 'session-unmanaged' } }, turn: 1, step: 1 }, () => ({ provider: 'openai-codex' }))
    let resolved: { value?: string } | undefined
    const passthrough = h.emit('llm/stream', {
      provider: 'openai-codex',
      model: 'model',
      sessionId: 'session-unmanaged',
      messages: [],
    }, async function* () {
      resolved = await h.credentials.raw.resolve('OPENAI_CODEX_API_KEY')
      yield { type: 'text' }
    }) as AsyncIterable<unknown>
    await consume(passthrough)
    assert.equal(resolved, undefined)
    // Its request errors are delegated untouched: no retry is requested and
    // no pin is recorded.
    const next = vi.fn(async () => undefined)
    const action = await h.emit('agent/request-error', {
      provider: 'openai-codex',
      turn: 1,
      step: 1,
      failure: { code: 'RATE_LIMIT', message: 'busy' },
      signal: { aborted: false },
      agent: { session: { id: 'session-unmanaged' } },
    }, next)
    assert.equal(action, undefined)
    assert.equal(next.mock.calls.length, 1)
    // The same session's managed provider still resolves through the broker.
    await h.emit('agent/request', { agent: { session: { id: 'session-unmanaged' } }, turn: 1, step: 1 }, () => ({ provider: 'zai-coding-cn' }))
    let seen: { value?: string } | undefined
    const managedStream = h.emit('llm/stream', {
      provider: 'zai-coding-cn',
      model: 'model',
      sessionId: 'session-unmanaged',
      messages: [],
    }, async function* () {
      seen = await h.credentials.raw.resolve(managed.brokerRef)
      yield { type: 'text' }
    }) as AsyncIterable<unknown>
    await consume(managedStream)
    assert.equal(seen!.value, 'sk-existing-zai')
  } finally {
    await h.close()
  }
})

test('transient pruning drops expired request steps without UI traffic', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    await h.service.setSettings({ stickySession: false, retryCount: 1 })
    const provider = h.store.provider('zai-coding-cn')!
    const [first, second] = provider.keys
    provider.cursor = 1
    h.service.noteRequestStep({ agent: { session: { id: 'session-expire' } }, turn: 1, step: 1 }, 'zai-coding-cn')
    ;(h.service as any).pinRetry('zai-coding-cn', 'session-expire', 1, 1, first.id)

    // The 60-second pin window is shorter than the 1-hour request-step
    // window: after 90 seconds the pin is gone while the step record stays.
    h.service.pruneTransient(Date.now() + 90 * 1000)
    const unpinned = await h.service.selectKey('zai-coding-cn', 'session-expire', { turn: 1, step: 1 })
    assert.equal(unpinned.key!.id, second.id)

    // After 2 hours the step record is gone as well: a waterfall stream no
    // longer carries step context, so a fresh pin survives for an explicit
    // step-scoped selection instead of being consumed by the next stream.
    h.service.pruneTransient(Date.now() + 2 * 60 * 60 * 1000)
    ;(h.service as any).pinRetry('zai-coding-cn', 'session-expire', 2, 1, first.id)
    provider.cursor = 1
    let seen: { value?: string } | undefined
    const iterable = h.service.streamListener(
      { provider: 'zai-coding-cn', model: 'model', sessionId: 'session-expire', messages: [] },
      async function* () {
        seen = await h.credentials.raw.resolve(provider.brokerRef)
        yield { type: 'text' }
      } as any,
    )
    await consume(iterable)
    assert.equal(seen!.value, 'sk-second')
    const explicit = await h.service.selectKey('zai-coding-cn', 'session-expire', { turn: 2, step: 1 })
    assert.equal(explicit.key!.id, first.id)
  } finally {
    await h.close()
  }
})

test('a retry waterfall consumes exactly its own pin and lands the switched key', async () => {
  const h = await pluginHarness()
  try {
    const service = h.service
    await service.adoptProvider('zai-coding-cn')
    await service.addKey('zai-coding-cn', 'second', 'sk-second')
    await service.setSettings({ stickySession: false, retryCount: 1 })
    const provider = service.store.provider('zai-coding-cn')!
    provider.cursor = 1 // plain round-robin starts at the second key
    const failure = { code: 'RATE_LIMIT', message: 'busy' }
    const seen: Array<string | undefined> = []
    const request = (): unknown =>
      h.emit('agent/request', { agent: { session: { id: 'session-fallback' } }, turn: 1, step: 1 }, () => ({ provider: 'zai-coding-cn' }))
    const stream = (chunks: unknown[]): Promise<void> => consume(h.emit('llm/stream', {
      provider: 'zai-coding-cn',
      model: 'model',
      sessionId: 'session-fallback',
      messages: [],
    }, async function* () {
      seen.push((await h.credentials.raw.resolve(provider.brokerRef))?.value)
      yield* chunks
    }) as AsyncIterable<unknown>)
    const reportFailure = (): unknown => h.emit('agent/request-error', {
      provider: 'zai-coding-cn',
      turn: 1,
      step: 1,
      failure,
      signal: { aborted: false },
      agent: { session: { id: 'session-fallback' } },
    }, async () => undefined)

    // First attempt: round-robin picks the second key, which fails once.
    await request()
    await stream([{ type: 'finish', reason: { kind: 'error', failure } }])
    assert.deepEqual(await reportFailure(), { kind: 'retry' })
    // The retry stream must land on the pinned key, not drift with the cursor.
    await request()
    await stream([{ type: 'finish', reason: { kind: 'error', failure } }])
    assert.deepEqual(await reportFailure(), { kind: 'retry' })
    // Retry budget spent: the listener switches, pins the first key, and the
    // retry stream consumes exactly that pin before finishing cleanly.
    await request()
    await stream([{ type: 'finish', reason: { kind: 'stop' } }])
    assert.deepEqual(seen, ['sk-second', 'sk-second', 'sk-existing-zai'])
  } finally {
    await h.close()
  }
})

test('a retry pin expires after 60 seconds', async () => {
  vi.useFakeTimers({ toFake: ['Date'] })
  try {
    const h = await harness()
    try {
      await h.service.adoptProvider('zai-coding-cn')
      await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
      await h.service.setSettings({ stickySession: false, retryCount: 1 })
      const provider = h.store.provider('zai-coding-cn')!
      const [first, second] = provider.keys
      provider.cursor = 1
      ;(h.service as any).pinRetry('zai-coding-cn', 'session-pin-ttl', 1, 1, first.id)
      const within = await h.service.selectKey('zai-coding-cn', 'session-pin-ttl', { turn: 1, step: 1 })
      assert.equal(within.key!.id, first.id)
      // Re-pin, then age past the 60-second window: the pin is ignored and
      // the plain round-robin answer comes back instead.
      ;(h.service as any).pinRetry('zai-coding-cn', 'session-pin-ttl', 2, 1, first.id)
      vi.setSystemTime(Date.now() + 60_001)
      const expired = await h.service.selectKey('zai-coding-cn', 'session-pin-ttl', { turn: 2, step: 1 })
      assert.equal(expired.key!.id, second.id)
    } finally {
      await h.close()
    }
  } finally {
    vi.useRealTimers()
  }
})


function recordWithKeys(keys: KeyRecord[]): ProviderRecord {
  return {
    provider: 'anthropic',
    displayName: 'Anthropic',
    source: 'dsh',
    settingsNs: 'llm-pi-ai',
    settingsPath: ['providers', 'anthropic'],
    adapter: 'pi-ai',
    brokerRef: 'KEYSMGR_ANTHROPIC_AAAAAA',
    originalApiKeyEnv: null,
    createdProfile: false,
    hadProfile: true,
    extraId: null,
    api: null,
    baseURL: null,
    models: [],
    adoptedAt: 0,
    cursor: 0,
    keys,
  }
}

function accountRow(oauth: KeyRecord['oauth']): KeyRecord {
  return {
    id: 'acct',
    alias: 'Work account',
    ref: 'KEYSMGR_ANTHROPIC_AAAAAA_K_3FA2C1',
    kind: 'oauth',
    enabled: true,
    createdAt: 0,
    lastUsedAt: 0,
    valueMissing: false,
    cooldownUntil: 0,
    lastFailureAt: 0,
    lastFailureCode: '',
    failureLevel: 0,
    consecutiveFailures: 0,
    totalUses: 0,
    totalFailures: 0,
    importedFrom: null,
    oauth,
  }
}

test('an oauth account row round-trips through the store', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'keys-manager-oauth-'))
  try {
    const file = join(dir, 'state.json')
    const store = new KeysManagerStore(file)
    store.state.providers.anthropic = recordWithKeys([
      accountRow({
        provider: 'anthropic',
        email: 'dev@example.com',
        accountId: 'acc-1',
        expiresAt: 1_700_060_000_000,
        grantRef: 'keys-manager/anthropic-3fa2c1',
      }),
    ])
    store.touch()
    await store.flush()
    const reloaded = new KeysManagerStore(file)
    const row = reloaded.provider('anthropic')!.keys[0]
    assert.equal(row.kind, 'oauth')
    assert.deepEqual(row.oauth, {
      provider: 'anthropic',
      email: 'dev@example.com',
      accountId: 'acc-1',
      expiresAt: 1_700_060_000_000,
      grantRef: 'keys-manager/anthropic-3fa2c1',
    })
    await reloaded.close()
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
})

test('an oauth demotion marker survives a restart while an api-key read flag does not', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'keys-manager-oauth-demotion-'))
  try {
    const file = join(dir, 'state.json')
    const store = new KeysManagerStore(file)
    const cooldownUntil = Date.now() + 60_000
    // A demoted account row: the projection is gone, so `valueMissing` is the
    // only persisted indication that this row no longer serves the provider.
    const demoted = accountRow({
      provider: 'anthropic',
      grantRef: 'keys-manager/anthropic-3fa2c1',
    })
    demoted.valueMissing = true
    demoted.cooldownUntil = cooldownUntil
    // An api-key row still uses the flag for a transient read failure.
    const apiKey: KeyRecord = {
      id: 'k1',
      alias: 'Imported',
      ref: 'KEYSMGR_ANTHROPIC_AAAAAA_K_111111',
      kind: 'api-key',
      enabled: true,
      createdAt: 0,
      lastUsedAt: 0,
      cooldownUntil: 0,
      lastFailureAt: 0,
      lastFailureCode: '',
      failureLevel: 0,
      consecutiveFailures: 0,
      totalUses: 0,
      totalFailures: 0,
      valueMissing: true,
      importedFrom: null,
      oauth: null,
    }
    store.state.providers.anthropic = recordWithKeys([demoted, apiKey])
    store.touch()
    await store.flush()
    const reloaded = new KeysManagerStore(file)
    const oauthRow = reloaded.provider('anthropic')!.keys.find(row => row.kind === 'oauth')!
    assert.equal(oauthRow.valueMissing, true)
    // The marker outlives its cooldown: a restarted process cannot re-identify
    // an owner, so the row must stay missing instead of turning active again.
    assert.equal(statusOfKey(oauthRow, Date.now()), 'missing')
    assert.equal(statusOfKey(oauthRow, cooldownUntil + 1), 'missing')
    // Legacy api-key semantics are unchanged: re-probe instead of persisting.
    assert.equal(reloaded.provider('anthropic')!.keys.find(row => row.kind === 'api-key')!.valueMissing, false)
    await reloaded.close()
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
})

/**
 * R10 closure: persisting the marker is only half the contract — it must
 * clear through a RECOVERY action and nowhere else. `valueMissing` is the
 * sole durable evidence that a demoted row stopped serving (its projection is
 * gone), so a reload that dropped it, or a process that cleared it on its
 * own, would re-advertise a dead account as active. This pins both product
 * recovery paths (manual re-activation and a re-authentication harvest) and,
 * by asserting the marker still reads true immediately after each reload,
 * that the reload itself is not the thing that clears it.
 */
test('the oauth demotion marker clears only through the recovery path and stays cleared', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const accountOf = (store: KeysManagerStore): KeyRecord =>
    store.provider('anthropic')!.keys.find(row => row.id === rowId)!
  // Reload the durable document the way a restarted process would, and run
  // the checks against exactly what landed on disk.
  const reload = async (check: (row: KeyRecord) => void): Promise<void> => {
    const store = new KeysManagerStore(join(h.dir, 'state.json'))
    try {
      check(accountOf(store))
    } finally {
      await store.close()
    }
  }
  try {
    // Setup: the account owns the live projection, so the demotion below runs
    // through the product path a rotation failure takes rather than mutating
    // a flag by hand.
    await h.service.activateAccount('anthropic', rowId)
    assert.equal(statusOfKey(accountOf(h.store), Date.now()), 'active')

    // Demote: the projection is deleted and the row is marked missing.
    await h.service.fallbackToKeys('anthropic')
    assert.equal(accountOf(h.store).valueMissing, true)
    assert.equal(statusOfKey(accountOf(h.store), Date.now()), 'missing')

    // Durability boundary 1: the marker survives a restart, and so does the
    // status it renders. Recovery is manual, so a reload must NOT clear it.
    await h.store.flush()
    await reload(row => {
      assert.equal(row.valueMissing, true)
      assert.equal(statusOfKey(row, Date.now()), 'missing')
    })
    // Reading the durable document is not a recovery for the live instance
    // either: the unmarshal path is not a reset path.
    assert.equal(accountOf(h.store).valueMissing, true)

    // Recovery path 1: manual re-activation clears the marker, and the
    // cleared state is what the next restart loads.
    await h.service.activateAccount('anthropic', rowId)
    assert.equal(accountOf(h.store).valueMissing, false)
    assert.equal(statusOfKey(accountOf(h.store), Date.now()), 'active')
    await h.store.flush()
    await reload(row => {
      assert.equal(row.valueMissing, false)
      assert.equal(statusOfKey(row, Date.now()), 'active')
    })

    // Recovery path 2: a re-authentication harvest for the same row resets
    // the demotion marker the same way (the second product recovery path).
    await h.service.fallbackToKeys('anthropic')
    assert.equal(accountOf(h.store).valueMissing, true)
    await h.store.flush()
    await reload(row => assert.equal(row.valueMissing, true))
    h.credentials.records.set(GRANT_KEY, grantPayload({ refresh: 'rt-recovered-value', access: 'at-recovered-value' }))
    const view = await h.service.beginAccountLogin('anthropic', undefined, rowId)
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'ready'))
    assert.equal(accountOf(h.store).valueMissing, false)
    assert.equal(statusOfKey(accountOf(h.store), Date.now()), 'active')
    await h.store.flush()
    await reload(row => {
      assert.equal(row.valueMissing, false)
      assert.equal(statusOfKey(row, Date.now()), 'active')
    })
  } finally {
    await h.close()
  }
})

test('the persisted state document serializes without oauth token payloads', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'keys-manager-oauth-secret-'))
  try {
    const file = join(dir, 'state.json')
    const store = new KeysManagerStore(file)
    // Simulate a buggy writer handing the account a full grant payload: the
    // sanitizer must keep only the typed reference + metadata fields.
    store.state.providers.anthropic = recordWithKeys([
      accountRow({
        provider: 'anthropic',
        grantRef: 'keys-manager/anthropic-3fa2c1',
        accessToken: 'at-secret-value',
        refreshToken: 'rt-secret-value',
        idToken: 'id-secret-value',
      } as KeyRecord['oauth']),
    ])
    store.touch()
    await store.flush()
    const text = await readFile(file, 'utf8')
    assert.ok(!text.includes('at-secret-value'))
    assert.ok(!text.includes('rt-secret-value'))
    assert.ok(!text.includes('id-secret-value'))
    assert.ok(text.includes('keys-manager/anthropic-3fa2c1'))
    await store.close()
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
})

test('old state documents without account rows load unchanged', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'keys-manager-oauth-legacy-'))
  try {
    const file = join(dir, 'state.json')
    const legacy = {
      version: 1,
      settings: { retryCount: 2, baseCooldownMs: 300_000, recoveryGraceMs: 600_000, maxCooldownMs: 604_800_000, stickySession: true, autoSwitch: true },
      providers: {
        anthropic: {
          provider: 'anthropic',
          displayName: 'Anthropic',
          settingsNs: 'llm-pi-ai',
          settingsPath: ['providers', 'anthropic'],
          brokerRef: 'KEYSMGR_ANTHROPIC_AAAAAA',
          hadProfile: true,
          keys: [{ id: 'k1', alias: 'Imported', ref: 'KEYSMGR_ANTHROPIC_AAAAAA_K_111111' }],
        },
      },
      sessionBindings: {},
    }
    await writeFile(file, JSON.stringify(legacy), 'utf8')
    const store = new KeysManagerStore(file)
    const row = store.provider('anthropic')!.keys[0]
    assert.equal(row.id, 'k1')
    assert.equal(row.kind, 'api-key')
    assert.equal(row.oauth, null)
    await store.close()
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
})


/**
 * Flow-key pin. The authorization flow `llm-pi-ai/login.ts:149-171` registers
 * for a provider is keyed by `recordKeyFor(providerId)`, which is
 * `credentialKey(RECORD_SCOPE, providerId)` with `RECORD_SCOPE = 'llm-pi-ai'`
 * (`packages/llm/llm-pi-ai/src/auth.ts:29,36-38`) — i.e. the exact string
 * `llm-pi-ai/<providerId>`. Methods are sorted oauth-first
 * (login.ts:40-47: `{ id: 'oauth', ... }` is pushed before the api-key
 * method). These pins are what let the manager address
 * `ctx.authorization.begin({ key: 'llm-pi-ai/<provider>', method: 'oauth' })`
 * without probing the seam at runtime.
 */
test('the service resolves the oauth flow for every pi-ai oauth provider', async () => {
  const h = await harness()
  try {
    for (const provider of OAUTH_PROVIDERS) {
      assert.deepEqual(h.service.oauthFlowFor(provider), { key: `llm-pi-ai/${provider}`, method: 'oauth' })
    }
    // A provider with no oauth method (not in the flow table, or oauth: false
    // upstream) yields nothing: the manager must not begin a flow it cannot name.
    assert.equal(h.service.oauthFlowFor('zai-coding-cn'), undefined)
    assert.equal(h.service.oauthFlowFor('amazon-bedrock'), undefined)
    assert.equal(h.service.oauthFlowFor('no-such-provider'), undefined)
  } finally {
    await h.close()
  }
})

// C6-2: account capability requires an actually-beginable pi-ai flow, not
// merely the catalog's nativeAuth.oauth flag. The full supported set must
// stay account-capable; a nativeAuth.oauth route without a flow must be
// reported key- and account-unsupported with the truthful reason.

test('every pi-ai OAuth provider this build registers stays account-capable (C6-2)', async () => {
  const h = await harness()
  try {
    // M2 (r6): the expected set is written out HERE, independently of both
    // the fixture's flow source (`piAiFlows`) and `OAUTH_PROVIDERS` above.
    // Deriving the expectation from the same array the fixture serves only
    // proves the fixture agrees with itself: a shipped flow source that drops,
    // adds or renames a provider would stay green. This literal list is the
    // drift detector.
    const expectedFlowProviders = [
      'anthropic',
      'github-copilot',
      'kimi-coding',
      'openai-codex',
      'openrouter',
      'radius',
      'xai',
    ]
    // The flow set the seam advertises is exactly the pinned set — no extra
    // OAuth provider silently becomes account-capable.
    assert.deepEqual(
      h.authorization.list().map((flow: { key: string }) => flow.key).sort(),
      expectedFlowProviders.map(provider => `llm-pi-ai/${provider}`).sort(),
    )
    const state = h.service.buildState()
    for (const provider of expectedFlowProviders) {
      const view = state.providers.find(entry => entry.provider === provider)
      assert.ok(view !== undefined, `${provider} is missing from the directory`)
      assert.equal(view!.nativeAuth?.oauth, true)
      assert.equal(view!.accountSupported, true, `${provider} must remain account-capable`)
      assert.deepEqual(h.service.oauthFlowFor(provider), { key: `llm-pi-ai/${provider}`, method: 'oauth' })
    }
  } finally {
    await h.close()
  }
})

test('an OAuth-capable route with no registered flow is key- and account-unsupported (C6-2)', async () => {
  const h = await harness()
  try {
    const view = h.service.buildState().providers.find(entry => entry.provider === 'antigravity-cli')!
    assert.equal(view.nativeAuth?.oauth, true)
    assert.equal(view.supported, false)
    assert.equal(view.accountSupported, false)
    assert.match(String(view.reason), /no OAuth sign-in flow/)
    assert.equal(h.service.oauthFlowFor('antigravity-cli'), undefined)
    // Adoption is reachable through either capability; neither exists here,
    // so the route is refused up front with the flow gap as the reason.
    await assert.rejects(
      () => h.service.adoptProvider('antigravity-cli'),
      /no OAuth sign-in flow/,
    )
    assert.equal(h.store.provider('antigravity-cli'), undefined)
  } finally {
    await h.close()
  }
})

test('account capability is resolved lazily from the live flow list (C6-2 ordering)', async () => {
  const h = await harness()
  try {
    // Construction order can mount the authorization seam after this
    // plugin: while no flow is enumerable the route stays account-unsupported
    // instead of caching the catalog flag.
    const flows = h.authorization.flows
    h.authorization.flows = []
    try {
      const hidden = h.service.buildState().providers.find(entry => entry.provider === 'openai-codex')!
      assert.equal(hidden.accountSupported, false)
      assert.match(String(hidden.reason), /no OAuth sign-in flow/)
    } finally {
      h.authorization.flows = flows
    }
    // Once the flows are live, the next state build re-evaluates and the
    // same route is account-capable again.
    const visible = h.service.buildState().providers.find(entry => entry.provider === 'openai-codex')!
    assert.equal(visible.accountSupported, true)
  } finally {
    await h.close()
  }
})

/**
 * modifyRecord scope-acceptance pin (T1 review "Cannot verify (b)"),
 * asserted through the product write path rather than the fake's internals:
 * the manager writes both scopes it addresses — the llm-pi-ai activation
 * projection (activateAccount) and its own plugin-scope grant records
 * (harvestLogin) — through the seam's `modifyRecord`, and a subsequent
 * `readRecord` returns what was written. The real credential provider
 * imposes no ownership check on modifyRecord: it is an abstract
 * read-modify-write over any two-segment key (index.ts:236-256); scope
 * ownership ("the scope names the owning plugin", authorization
 * types.ts:126-127) is a convention between writers, which is exactly the
 * D1 arbitration contract this manager implements with shape checks. The
 * fake's mirrored key grammar also refuses digit-leading ids, which is why
 * accountRef guards digit-leading stems (commit 980b7a6); that refusal is
 * the fake's own behaviour and is no longer asserted here.
 */
test('the service writes record keys in both scopes and reads the projection back', async () => {
  const { h, rowId, grantRef } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    // Product write path 1: activation projects the account grant into the
    // llm-pi-ai scope through modifyRecord.
    await h.service.activateAccount('anthropic', rowId)
    const projected = await h.credentials.raw.readRecord('llm-pi-ai/anthropic')
    assert.equal(projected?.kind, 'grant')
    assert.equal((projected!.payload as Record<string, unknown>).refresh, 'rt-seed-value')
    assert.equal((projected!.payload as Record<string, unknown>).accountId, 'acc-9')
    // Product write path 2: a fresh login persists its grant in the
    // manager's own plugin scope, readable back afterwards.
    h.credentials.records.set(GRANT_KEY, grantPayload())
    const view = await h.service.beginAccountLogin('anthropic', 'Work account')
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'ready'))
    const newAccountId = h.service.getAccountAttempt(view.id)!.accountId!
    const newRow = h.store.provider('anthropic')!.keys.find(key => key.id === newAccountId)!
    const stored = await h.credentials.raw.readRecord(newRow.oauth!.grantRef)
    assert.notEqual(newRow.oauth!.grantRef, grantRef)
    assert.equal(stored?.kind, 'grant')
    assert.equal((stored!.payload as Record<string, unknown>).refresh, 'rt-secret-value')
  } finally {
    await h.close()
  }
})

/** Poll an async transition; the final check throws if it never happened. */
async function eventually(check: () => void): Promise<void> {
  for (let attempt = 0; attempt < 200; attempt += 1) {
    try {
      check()
      return
    } catch {
      await new Promise(resolve => setTimeout(resolve, 5))
    }
  }
  check()
}

/**
 * Drain one provider's grant-reconciliation chain.
 *
 * `onGrantRecordUpdated` is fire-and-forget (the seam event carries no
 * completion channel), so an assertion about what an echo did or did not
 * write must wait until the chain is genuinely empty — one mutation-queue
 * turn is not enough. The chain entry disappears only when its newest body
 * has settled, so an absent entry proves every echo of the mutations written
 * so far has been processed.
 */
async function drainGrantChain(h: Harness, provider: string): Promise<void> {
  const chains = (h.service as unknown as { grantReconciliations: Map<string, Promise<void>> }).grantReconciliations
  await eventually(() => assert.equal(chains.get(provider), undefined))
}

const GRANT_KEY = 'llm-pi-ai/anthropic'

function grantPayload(overrides: Record<string, unknown> = {}): FakeCredentialRecord {
  return {
    kind: 'grant',
    payload: {
      type: 'oauth',
      refresh: 'rt-secret-value',
      access: 'at-secret-value',
      expires: 1_800_000_000_000,
      accountId: 'acc-9',
      email: 'dev@example.com',
      ...overrides,
    },
  }
}

async function harnessWithManagedAnthropic() {
  const h = await harness()
  await h.service.adoptProvider('anthropic')
  return h
}

test('beginAccountLogin drives the seam with the pinned flow key and bridges the interaction', async () => {
  const h = await harnessWithManagedAnthropic()
  try {
    const view = await h.service.beginAccountLogin('anthropic', 'Work account')
    assert.equal(view.status, 'pending')
    assert.ok(view.id.length > 0)
    const request = h.authorization.beganRequests[0]!
    // The pinned flow key + method (see the flow-key pin test and
    // llm-pi-ai/login.ts:149-171).
    assert.equal(request.key, 'llm-pi-ai/anthropic')
    assert.equal(request.method, 'oauth')
    const interaction = request.interaction as { notify: (n: unknown) => void; prompt: (p: unknown) => Promise<string> }
    assert.equal(typeof interaction.notify, 'function')
    assert.equal(typeof interaction.prompt, 'function')

    // notify lands in the attempt state, never as a secret.
    interaction.notify({ message: 'Open this page to continue signing in.', url: 'https://example.com/authorize' })
    interaction.notify({ message: 'Enter this code on the verification page.', url: 'https://example.com/verify', code: 'ABC-123' })
    let current = h.service.getAccountAttempt(view.id)!
    assert.deepEqual(current.notices, [
      { message: 'Open this page to continue signing in.', url: 'https://example.com/authorize' },
      { message: 'Enter this code on the verification page.', url: 'https://example.com/verify', code: 'ABC-123' },
    ])

    // prompt parks the attempt; answerAccountPrompt resolves the flow.
    const flowAnswer = interaction.prompt({ kind: 'text', message: 'Paste the verification code' })
    current = h.service.getAccountAttempt(view.id)!
    assert.equal(current.status, 'prompt')
    assert.deepEqual(current.prompt, { kind: 'text', message: 'Paste the verification code' })
    await h.service.answerAccountPrompt(view.id, '123-456')
    assert.equal(await flowAnswer, '123-456')
    current = h.service.getAccountAttempt(view.id)!
    assert.equal(current.status, 'pending')
    assert.equal(current.prompt, undefined)

    // The attempt is listed for T3 surfaces.
    assert.ok(h.service.listAccountAttempts().some(entry => entry.id === view.id))
  } finally {
    await h.close()
  }
})

// F3 (I-000082): reopening the sign-in dialog must resume the provider's
// in-flight attempt instead of minting a competing second flow; terminal
// attempts are never resumed.

test('a second begin for a pending attempt resumes the same flow (I-000082)', async () => {
  const h = await harnessWithManagedAnthropic()
  try {
    const first = await h.service.beginAccountLogin('anthropic')
    // Reopening the dialog: same provider, same in-flight attempt.
    const second = await h.service.beginAccountLogin('anthropic')
    assert.equal(second.id, first.id)
    // The resume started no competing seam flow and no second attempt.
    assert.equal(h.authorization.beganRequests.length, 1)
    assert.equal(h.service.listAccountAttempts().length, 1)
    // Both handles observe the one flow's terminal.
    h.credentials.records.set(GRANT_KEY, grantPayload())
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await eventually(() => assert.equal(h.service.getAccountAttempt(first.id)!.status, 'ready'))
    assert.equal(h.service.getAccountAttempt(second.id)!.status, 'ready')
  } finally {
    await h.close()
  }
})

test('a terminal attempt is not resumed — a new begin starts a fresh flow (I-000082)', async () => {
  const h = await harnessWithManagedAnthropic()
  try {
    h.credentials.records.set(GRANT_KEY, grantPayload())
    const first = await h.service.beginAccountLogin('anthropic')
    h.emitEvent('authorization/settled', GRANT_KEY, 'cancelled')
    await eventually(() => assert.equal(h.service.getAccountAttempt(first.id)!.status, 'cancelled'))
    const second = await h.service.beginAccountLogin('anthropic')
    assert.notEqual(second.id, first.id)
    assert.equal(second.status, 'pending')
    assert.equal(h.service.listAccountAttempts().filter(entry => entry.status === 'pending').length, 1)
  } finally {
    await h.close()
  }
})

// ---------------------------------------------------------------------------
// In-process sign-in (issue #15, T3). kilo and zai sign in without the
// authorization seam: a bundled omp driver mints a static credential and the
// host commits it as an ordinary `kind: 'api-key'` row tagged `signin:<driver>`.
// ---------------------------------------------------------------------------

/** Deterministic driver double: no network, no real omp bundle. */
function signInDrivers(overrides: Partial<OmpOAuthAdapter> = {}): OmpOAuthAdapter {
  return {
    loginKilo: async controller => {
      controller.onAuth?.({ url: 'https://api.kilo.ai/verify', instructions: 'Enter code ABCD-1234' })
      return { refresh: '', access: 'kilo-bearer-1', expires: Date.now() + 365 * 24 * 60 * 60 * 1000 }
    },
    loginZaiCodingPlan: async controller => {
      const pasted = await controller.onManualCodeInput?.()
      return { refresh: '', access: `zai-key:${pasted}`, expires: Number.MAX_SAFE_INTEGER }
    },
    ...overrides,
  }
}

/** The injection seam T3 exposes (same pattern as `isolationWaitMs`). */
function useSignInDrivers(h: Harness, drivers: OmpOAuthAdapter): void {
  ;(h.service as unknown as { signInAdapter: OmpOAuthAdapter }).signInAdapter = drivers
}

const KILO_DRIVER = 'signin:kilo'
const ZAI_DRIVER = 'signin:zai-coding-plan'

test('signing in to kilo creates the extra route and one sign-in row', async () => {
  const h = await harness()
  try {
    useSignInDrivers(h, signInDrivers())
    const discover = vi.spyOn(h.llm, 'discoverModels')
    const view = await h.service.beginAccountLogin('kilo', 'Kilo work')
    await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'ready'))

    const record = h.store.provider('kilo')!
    assert.equal(record.source, 'extra')
    assert.equal(record.createdProfile, true)
    assert.equal(record.keys.length, 1)
    const row = record.keys[0]
    assert.equal(row.kind, 'api-key')
    assert.equal(row.importedFrom, KILO_DRIVER)
    assert.equal(row.alias, 'Kilo work')
    assert.equal(row.oauth, null)
    assert.equal(h.credentials.refs.get(row.ref), 'kilo-bearer-1')
    // The first sign-in installed the route as a normal pi-ai profile bound to
    // the broker reference, so the minted key serves the route directly.
    const profile = h.settings.valueOf('llm-pi-ai').providers.kilo
    assert.match(profile.apiKeyEnv, /^KEYSMGR_KILO_/)
    // F3: the commit seeds the catalog instead of probing the endpoint, so the
    // row appears without waiting out discovery's timeout inside the queue.
    // The call count is the point here — a seeded list would look the same if
    // discovery had run and failed.
    assert.equal(discover.mock.calls.length, 0)
    assert.ok(profile.models.length > 0)
    assert.equal(profile.models[0].id, 'anthropic/claude-opus-4.7')

    // The attempt names the row it produced; omp's instructions text reached the
    // dialog as a notice, and the secret never appears in the view.
    const settled = h.service.getAccountAttempt(view.id)!
    assert.equal(settled.accountId, row.id)
    assert.deepEqual(settled.notices, [{ message: 'Enter code ABCD-1234', url: 'https://api.kilo.ai/verify' }])
    assert.equal(JSON.stringify(settled).includes('kilo-bearer-1'), false)
    // No seam flow was begun (kilo is not in the pin's flow list), and no
    // llm-pi-ai grant record was written: the credential is a static row.
    assert.equal(h.authorization.beganRequests.length, 0)
    assert.equal(h.credentials.records.has('llm-pi-ai/kilo'), false)
  } finally {
    await h.close()
  }
})

test('signing in to zai appends one sign-in row to the adopted route', async () => {
  const h = await harness()
  try {
    useSignInDrivers(h, signInDrivers())
    h.credentials.refs.set('ZAI_API_KEY', 'sk-existing-zai')
    await h.service.adoptProvider('zai')
    const adopted = h.store.provider('zai')!.keys.length

    const view = await h.service.beginAccountLogin('zai', 'GLM')
    await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'prompt'))
    assert.deepEqual(h.service.getAccountAttempt(view.id)!.prompt, {
      // `manual-code` (not a generic text prompt) is what carries the paste
      // guidance in the dialog.
      kind: 'manual-code',
      message: 'Paste the final redirect URL or the authorization code',
    })
    await h.service.answerAccountPrompt(view.id, 'zcode://callback?code=the-code')
    await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'ready'))

    const record = h.store.provider('zai')!
    assert.equal(record.keys.length, adopted + 1)
    const row = record.keys.find(key => key.importedFrom === ZAI_DRIVER)!
    assert.equal(row.kind, 'api-key')
    assert.equal(h.credentials.refs.get(row.ref), 'zai-key:zcode://callback?code=the-code')
    // The route keeps its broker binding; the sign-in added a pool row only.
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.zai.apiKeyEnv, record.brokerRef)
    assert.equal(h.credentials.records.has('llm-pi-ai/zai'), false)
  } finally {
    await h.close()
  }
})

test('re-authenticating a sign-in row replaces its literal in place', async () => {
  const h = await harness()
  try {
    let attempt = 0
    useSignInDrivers(h, signInDrivers({
      loginKilo: async () => ({ refresh: '', access: `kilo-bearer-${++attempt}`, expires: Date.now() + 1000 }),
    }))
    const first = await h.service.beginAccountLogin('kilo', 'Kilo work')
    await eventually(() => assert.equal(h.service.getAccountAttempt(first.id)!.status, 'ready'))
    const before = h.store.provider('kilo')!.keys[0]
    // A row whose literal a demotion dropped, with a cooldown the OLD credential
    // earned still running: re-authentication must clear both.
    before.valueMissing = true
    before.cooldownUntil = Date.now() + 60_000

    const second = await h.service.beginAccountLogin('kilo', 'Kilo work', before.id)
    await eventually(() => assert.equal(h.service.getAccountAttempt(second.id)!.status, 'ready'))

    const record = h.store.provider('kilo')!
    assert.equal(record.keys.length, 1)
    const after = record.keys[0]
    assert.equal(after.id, before.id)
    assert.equal(after.ref, before.ref)
    assert.equal(after.importedFrom, KILO_DRIVER)
    assert.equal(h.credentials.refs.get(after.ref), 'kilo-bearer-2')
    assert.equal(after.valueMissing, false)
    assert.equal(after.cooldownUntil, 0)
    assert.equal(h.service.getAccountAttempt(second.id)!.accountId, before.id)
  } finally {
    await h.close()
  }
})

test('a repeat sign-in names the row it appended, not the first sign-in row', async () => {
  const h = await harness()
  try {
    useSignInDrivers(h, signInDrivers())
    h.credentials.refs.set('ZAI_API_KEY', 'sk-existing-zai')
    await h.service.adoptProvider('zai')

    const signIn = async (alias: string, code: string): Promise<string> => {
      const view = await h.service.beginAccountLogin('zai', alias)
      await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'prompt'))
      await h.service.answerAccountPrompt(view.id, code)
      await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'ready'))
      return h.service.getAccountAttempt(view.id)!.accountId!
    }

    const firstRow = await signIn('GLM 1', 'code-1')
    const secondRow = await signIn('GLM 2', 'code-2')
    // Each attempt names the row it wrote: the earlier bug reported the first
    // matching row, so a second Add account settled pointing at the first.
    assert.notEqual(secondRow, firstRow)
    const rows = h.store.provider('zai')!.keys.filter(key => key.importedFrom === ZAI_DRIVER)
    assert.equal(rows.length, 2)
    assert.equal(rows[0]!.id, firstRow)
    assert.equal(rows[1]!.id, secondRow)
    assert.equal(h.credentials.refs.get(rows[1]!.ref), 'zai-key:code-2')
  } finally {
    await h.close()
  }
})

test('cancelling a seam-driven attempt is refused', async () => {
  const h = await harnessWithManagedAnthropic()
  try {
    const view = await h.service.beginAccountLogin('anthropic')
    // The seam owns this attempt's settlement: aborting it from here could
    // leave a committed grant unharvested.
    assert.throws(
      () => h.service.cancelAccountLogin(view.id),
      /authorization seam owns this sign-in/,
    )
    assert.equal(h.service.getAccountAttempt(view.id)!.status, 'pending')
  } finally {
    await h.close()
  }
})

test('a hand-entered key is never a sign-in target', async () => {
  const h = await harness()
  try {
    useSignInDrivers(h, signInDrivers())
    h.credentials.refs.set('ZAI_API_KEY', 'sk-existing-zai')
    await h.service.adoptProvider('zai')
    const state = await h.service.addKey('zai', 'manual', 'sk-manual')
    const manual = state.providers.find(entry => entry.provider === 'zai')!.keys.find(key => key.alias === 'manual')!
    await assert.rejects(
      () => h.service.beginAccountLogin('zai', undefined, manual.id),
      /is not a sign-in credential/,
    )
    await assert.rejects(
      () => h.service.beginAccountLogin('zai', undefined, 'nope'),
      /Account "nope" not found on zai/,
    )
  } finally {
    await h.close()
  }
})

test('signing in to an unadopted non-extra route is still refused', async () => {
  const h = await harness()
  try {
    useSignInDrivers(h, signInDrivers())
    await assert.rejects(
      () => h.service.beginAccountLogin('zai'),
      /is not managed; adopt it before signing in/,
    )
  } finally {
    await h.close()
  }
})

test('a cancelled sign-in attempt writes no row', async () => {
  const h = await harness()
  try {
    useSignInDrivers(h, signInDrivers({
      loginKilo: controller => new Promise((_, reject) => {
        const abort = () => reject(new Error('cancelled'))
        if (controller.signal?.aborted === true) abort()
        else controller.signal?.addEventListener('abort', abort, { once: true })
      }),
    }))
    const view = await h.service.beginAccountLogin('kilo')
    h.service.cancelAccountLogin(view.id)
    await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'cancelled'))
    assert.equal(h.store.provider('kilo'), undefined)
  } finally {
    await h.close()
  }
})

test('a cancel that lands during the commit leaves the admitted row (documented residual)', async () => {
  const h = await harness()
  try {
    useSignInDrivers(h, signInDrivers())
    h.credentials.refs.set('ZAI_API_KEY', 'sk-existing-zai')
    await h.service.adoptProvider('zai')
    // Hold the commit's durability write open, so the cancel lands after the
    // admitted-commit check but before the attempt settles.
    const originalFlush = h.store.flush.bind(h.store)
    let flushCalls = 0
    let release!: () => void
    const gate = new Promise<void>(resolve => { release = resolve })
    ;(h.store as unknown as { flush: () => Promise<void> }).flush = async () => {
      flushCalls += 1
      await gate
      return originalFlush()
    }
    try {
      const view = await h.service.beginAccountLogin('zai', 'GLM')
      await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'prompt'))
      void h.service.answerAccountPrompt(view.id, 'zcode://callback?code=the-code')
      await eventually(() => assert.ok(flushCalls > 0))
      h.service.cancelAccountLogin(view.id)
      assert.equal(h.service.getAccountAttempt(view.id)!.status, 'cancelled')
      release()
      // Documented residual: the admitted commit still completed. The row is a
      // working credential, so keeping it is the same semantics the seam path
      // has, and the attempt above stayed `cancelled`.
      await eventually(
        () => assert.equal(h.store.provider('zai')!.keys.filter(key => key.importedFrom === ZAI_DRIVER).length, 1),
      )
    } finally {
      ;(h.store as unknown as { flush: () => Promise<void> }).flush = originalFlush
    }
  } finally {
    await h.close()
  }
})

test('a driver failure fails the attempt with the provider text and writes nothing', async () => {
  const h = await harness()
  try {
    useSignInDrivers(h, signInDrivers({
      loginKilo: async () => { throw new Error('Too many pending sign-in requests (429)') },
    }))
    const view = await h.service.beginAccountLogin('kilo')
    await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'failed'))
    assert.equal(h.service.getAccountAttempt(view.id)!.error, 'Too many pending sign-in requests (429)')
    assert.equal(h.store.provider('kilo'), undefined)
  } finally {
    await h.close()
  }
})

test('account support follows the in-process client, not the seam flow list', async () => {
  const h = await harness()
  try {
    const state = h.service.buildState()
    const kilo = state.providers.find(entry => entry.provider === 'kilo')!
    const zai = state.providers.find(entry => entry.provider === 'zai')!
    assert.equal(kilo.accountSupported, true)
    assert.equal(zai.accountSupported, true)
    // Neither route is in the authorization fake's flow list, so this verdict
    // can only come from SIGN_IN_PROVIDERS.
    const keys = h.authorization.flows.map((flow: { key: string }) => flow.key)
    assert.equal(keys.includes('llm-pi-ai/kilo'), false)
    assert.equal(keys.includes('llm-pi-ai/zai'), false)
    // A key-only fixture route is unchanged: no flow, no client, no accounts.
    const cloudflare = state.providers.find(entry => entry.provider === 'cloudflare-workers-ai')!
    assert.equal(cloudflare.accountSupported, false)
  } finally {
    await h.close()
  }
})

test('a settled login harvests the stored grant into an oauth account row', async () => {
  const h = await harnessWithManagedAnthropic()
  try {
    h.credentials.records.set(GRANT_KEY, grantPayload())
    const view = await h.service.beginAccountLogin('anthropic', 'Work account')
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'ready'))

    const providerRecord = h.store.provider('anthropic')!
    const row = providerRecord.keys.find(key => key.kind === 'oauth')!
    assert.equal(row.alias, 'Work account')
    assert.match(row.ref, /^keys-manager\/anthropic-[a-z0-9]+$/)
    assert.equal(row.oauth!.provider, 'anthropic')
    assert.equal(row.oauth!.email, 'dev@example.com')
    assert.equal(row.oauth!.accountId, 'acc-9')
    assert.equal(row.oauth!.expiresAt, 1_800_000_000_000)
    // The grant payload is persisted under the plugin-scope ref, and the
    // account metadata mirrors what the store actually holds.
    const stored = h.credentials.records.get(row.oauth!.grantRef)!
    assert.equal(stored.kind, 'grant')
    assert.equal((stored.payload as Record<string, unknown>).refresh, 'rt-secret-value')
    assert.equal((row.oauth!.expiresAt), (stored.payload as Record<string, unknown>).expires)
    // The activation projection record itself is untouched by harvest.
    assert.equal(h.credentials.records.get(GRANT_KEY)!.kind, 'grant')
    // The attempt carries the pool member id, serializable for T3.
    const settled = h.service.getAccountAttempt(view.id)!
    assert.equal(settled.accountId, row.id)
    assert.equal(settled.prompt, undefined)
  } finally {
    await h.close()
  }
})

test('harvest keeps the state document free of token payloads', async () => {
  const h = await harnessWithManagedAnthropic()
  try {
    h.credentials.records.set(GRANT_KEY, grantPayload())
    const view = await h.service.beginAccountLogin('anthropic')
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'ready'))
    h.store.touch()
    await h.store.flush()
    const text = await readFile(join(h.dir, 'state.json'), 'utf8')
    assert.ok(!text.includes('rt-secret-value'))
    assert.ok(!text.includes('at-secret-value'))
  } finally {
    await h.close()
  }
})

test('a repeated login refreshes the existing account row instead of duplicating it', async () => {
  const h = await harnessWithManagedAnthropic()
  try {
    h.credentials.records.set(GRANT_KEY, grantPayload())
    const first = await h.service.beginAccountLogin('anthropic', 'Work account')
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await eventually(() => assert.equal(h.service.getAccountAttempt(first.id)!.status, 'ready'))

    h.credentials.records.set(GRANT_KEY, grantPayload({ expires: 1_900_000_000_000, email: 'renamed@example.com' }))
    const second = await h.service.beginAccountLogin('anthropic')
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await eventually(() => assert.equal(h.service.getAccountAttempt(second.id)!.status, 'ready'))

    const rows = h.store.provider('anthropic')!.keys.filter(key => key.kind === 'oauth')
    assert.equal(rows.length, 1)
    assert.equal(rows[0]!.oauth!.expiresAt, 1_900_000_000_000)
    assert.equal(rows[0]!.oauth!.email, 'renamed@example.com')
  } finally {
    await h.close()
  }
})

// Round-9 review (I-000110, must-fix): the harvest's row lookup still ran the
// pre-fix array-order matcher — one `find` ORing grantRef, exact accountId and
// the guarded email. With an earlier email-only row and a later row carrying
// the same email plus an accountId, signing in the later account adopted the
// earlier row: it was repointed at the new grant and its own (superseded)
// record was then deleted, losing another account's credential. The harvest
// must apply the same ordered ownership matcher as the rotation reconciler:
// ref → exact accountId → guarded email.
test('a login harvest adopts the exact-accountId row, not an earlier email-only row (I-000110)', async () => {
  const h = await harnessWithManagedAnthropic()
  try {
    const emailOnly = seedOAuthAccount(h, 'anthropic', { email: 'shared@example.com', refresh: 'rt-email-only' })
    const exact = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-later', email: 'shared@example.com', refresh: 'rt-later-row' })
    h.credentials.records.set(GRANT_KEY, grantPayload({ refresh: 'rt-later-login', accountId: 'acc-later', email: 'shared@example.com' }))
    const view = await h.service.beginAccountLogin('anthropic')
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'ready'))

    // The row the payload's accountId names owns the harvested grant.
    assert.equal(h.service.getAccountAttempt(view.id)!.accountId, exact.rowId)
    const rows = h.store.provider('anthropic')!.keys.filter(key => key.kind === 'oauth')
    const adopted = rows.find(key => key.id === exact.rowId)!
    const untouched = rows.find(key => key.id === emailOnly.rowId)!
    assert.equal(adopted.oauth!.accountId, 'acc-later')
    assert.equal(adopted.oauth!.email, 'shared@example.com')
    assert.notEqual(adopted.oauth!.grantRef, exact.grantRef)
    // The earlier email-only row keeps its grant, its ref and its identity.
    assert.equal(untouched.oauth!.grantRef, emailOnly.grantRef)
    assert.equal(untouched.oauth!.accountId, undefined)
    assert.equal(untouched.oauth!.email, 'shared@example.com')
    // No other account's credential record was deleted as "superseded": the
    // email-only row's record survives, and only the adopted row's previous
    // generation was replaced.
    assert.equal(h.credentials.records.has(emailOnly.grantRef), true)
    assert.equal(h.credentials.records.has(exact.grantRef), false)
    assert.equal(h.credentials.records.has(adopted.oauth!.grantRef), true)
  } finally {
    await h.close()
  }
})

test('a failed or cancelled login marks the attempt with a reason', async () => {
  const h = await harnessWithManagedAnthropic()
  try {
    h.credentials.records.set(GRANT_KEY, grantPayload())

    const failed = await h.service.beginAccountLogin('anthropic')
    h.emitEvent('authorization/settled', GRANT_KEY, 'failed')
    await eventually(() => assert.equal(h.service.getAccountAttempt(failed.id)!.status, 'failed'))
    assert.match(h.service.getAccountAttempt(failed.id)!.error ?? '', /failed/)

    const cancelled = await h.service.beginAccountLogin('anthropic')
    h.emitEvent('authorization/settled', GRANT_KEY, 'cancelled')
    await eventually(() => assert.equal(h.service.getAccountAttempt(cancelled.id)!.status, 'cancelled'))

    const thrown = await h.service.beginAccountLogin('anthropic')
    h.authorization.failBegin = new Error('seam refused the attempt')
    // The seam rejection surfaces as a failed attempt with the reason.
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    try {
      await h.authorization.pending!.reject(new Error('seam refused the attempt'))
    } catch {
      // fake rejection bookkeeping
    }
    await eventually(() => assert.equal(h.service.getAccountAttempt(thrown.id)!.status, 'failed'))
    assert.match(h.service.getAccountAttempt(thrown.id)!.error ?? '', /seam refused/)
    assert.equal(h.store.provider('anthropic')!.keys.filter(key => key.kind === 'oauth').length, 0)
  } finally {
    await h.close()
  }
})

// SF1: the success terminal state is published only at the END of the
// harvest; begin resolving is non-terminal, so a slow or failing harvest
// can never surface "Signed in." without an account row.

test('a slow harvest keeps the login attempt pending until the grant is captured', async () => {
  const h = await harnessWithManagedAnthropic()
  try {
    h.credentials.records.set(GRANT_KEY, grantPayload())
    h.credentials.raw.readRecordDelayMs = 60
    const view = await h.service.beginAccountLogin('anthropic', 'Work account')
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    // begin resolved long ago; the attempt stays pending while the harvest
    // is still reading the grant record.
    await new Promise(resolve => setTimeout(resolve, 15))
    assert.equal(h.service.getAccountAttempt(view.id)!.status, 'pending')
    h.credentials.raw.readRecordDelayMs = 0
    await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'ready'))
    assert.equal(h.store.provider('anthropic')!.keys.filter(key => key.kind === 'oauth').length, 1)
  } finally {
    await h.close()
  }
})

test('a failing harvest flips the settled login to failed instead of ready', async () => {
  const h = await harnessWithManagedAnthropic()
  try {
    // A committed record that is not a pi-ai oauth credential: the harvest
    // must fail the attempt loudly instead of leaving "ready" with no row.
    h.credentials.records.set(GRANT_KEY, { kind: 'grant', payload: { type: 'unknown-shape' } })
    const view = await h.service.beginAccountLogin('anthropic')
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'failed'))
    assert.match(h.service.getAccountAttempt(view.id)!.error ?? '', /pi-ai OAuth credential/)
    assert.equal(h.store.provider('anthropic')!.keys.filter(key => key.kind === 'oauth').length, 0)
  } finally {
    await h.close()
  }
})

// Round-2 review step 3: the ready terminal publishes only after the
// state persistence step resolves. A rejected flush must fail the attempt
// — the terminal guard must not swallow it behind an already-published
// "Signed in.".

test('a rejected state flush fails the settled login instead of publishing ready', async () => {
  const h = await harnessWithManagedAnthropic()
  try {
    h.credentials.records.set(GRANT_KEY, grantPayload())
    const view = await h.service.beginAccountLogin('anthropic')
    // Every flush rejects: the harvest mutation itself succeeds, but its
    // persistence step (inside `run`) does not.
    ;(h.store as unknown as { flush: () => Promise<void> }).flush = async () => {
      throw new Error('disk full')
    }
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'failed'))
    assert.match(h.service.getAccountAttempt(view.id)!.error ?? '', /disk full/)
  } finally {
    await h.close()
  }
})

// Codex P2: `store.flush()` can reject AFTER the harvest callback resolved
// (the state disk filled up between the mutation and its write). The row
// upsert is already in memory and `attempt.accountId` is set, so the old
// compensation condition skipped the rollback and left a committed
// plugin-scope grant — and a live projection — with no durable owner.

test('a rejected state flush rolls the harvested account row back instead of orphaning its grant', async () => {
  const h = await harnessWithManagedAnthropic()
  try {
    h.credentials.records.set(GRANT_KEY, grantPayload())
    const view = await h.service.beginAccountLogin('anthropic', 'Work account')
    const realFlush = h.store.flush.bind(h.store)
    let rejectFlush = true
    ;(h.store as unknown as { flush: () => Promise<void> }).flush = async () => {
      if (rejectFlush) throw new Error('disk full')
      await realFlush()
    }
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'failed'))
    assert.match(h.service.getAccountAttempt(view.id)!.error ?? '', /disk full/)
    // The terminal failure advertises no row that was rolled back.
    assert.equal(h.service.getAccountAttempt(view.id)!.accountId, undefined)
    // The in-memory row upsert is undone...
    await eventually(() => assert.equal(h.store.provider('anthropic')!.keys.filter(key => key.kind === 'oauth').length, 0))
    // ...the plugin-scope copy the harvest wrote is gone (no orphan)...
    await eventually(() => assert.equal([...h.credentials.records.keys()].filter(key => key.startsWith('keys-manager/')).length, 0))
    // ...and the projection this login committed was demoted with it, so no
    // credential outlives the rolled-back row without a pool owner.
    await eventually(() => assert.equal(h.credentials.records.has(GRANT_KEY), false))
    // A later successful flush must not resurrect the rolled-back row: the
    // state document (what a restart loads) stays clean.
    rejectFlush = false
    await h.store.flush()
    const reloaded = new KeysManagerStore(join(h.dir, 'state.json'))
    try {
      assert.equal(reloaded.provider('anthropic')?.keys.filter(key => key.kind === 'oauth').length ?? 0, 0)
    } finally {
      await reloaded.close()
    }
  } finally {
    await h.close()
  }
})

// Round-8 review hardening: the flush rollback can itself fail to write. A
// caller must be able to tell "flush failed, credential surface restored"
// apart from "flush failed AND the rollback could not restore it", so the
// terminal reason carries a stable code. The in-memory rollback runs before
// any await and must therefore hold while the store keeps failing.

test('a rollback whose compensation writes fail carries the structured failure code', async () => {
  const h = await harnessWithManagedAnthropic()
  try {
    h.credentials.records.set(GRANT_KEY, grantPayload())
    // A record this login never wrote: the failing rollback must never
    // delete it in place of its own leftovers.
    const foreignRef = accountRef('openai', '0123456789ab')
    h.credentials.records.set(foreignRef, grantPayload({ refresh: 'rt-foreign-value', access: 'at-foreign-value' }))
    let flushes = 0
    ;(h.store as unknown as { flush: () => Promise<void> }).flush = async () => {
      flushes += 1
      // The state document stays broken for the whole window: the harvest's
      // own credential writes resolved before this first flush, but every
      // compensation write after it must fail too.
      if (h.store.provider('anthropic')!.keys.some(key => key.kind === 'oauth')) {
        h.credentials.raw.failModifyRecord = true
        h.credentials.raw.failDeleteRecord = true
      }
      throw new Error('disk full')
    }
    const view = await h.service.beginAccountLogin('anthropic', 'Work account')
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'failed'))
    const failed = h.service.getAccountAttempt(view.id)!
    assert.ok(
      isFlushRollbackCompensationFailure(failed.error),
      `expected the ${FLUSH_ROLLBACK_COMPENSATION_FAILED} code, got: ${failed.error ?? '<no error>'}`,
    )
    // The code leads the reason; the original flush cause stays after it.
    assert.ok(failed.error!.startsWith(`${FLUSH_ROLLBACK_COMPENSATION_FAILED}: `))
    assert.match(failed.error ?? '', /disk full/)
    // The in-memory rollback does not depend on any flush resolving: the
    // terminal advertises no row and the pool has no harvested account.
    assert.equal(failed.accountId, undefined)
    assert.equal(h.store.provider('anthropic')!.keys.filter(key => key.kind === 'oauth').length, 0)
    // The rollback's own follow-up flush (its touch schedules one) rejects
    // too — the failure is not one-shot — and must not resurrect the row.
    await eventually(() => assert.ok(flushes >= 2))
    assert.equal(h.store.provider('anthropic')!.keys.filter(key => key.kind === 'oauth').length, 0)
    // The compensation could not delete them, so its own writes survive —
    // exactly this login's committed payload — and the unrelated foreign
    // record is untouched (no silent deletion on a failed rollback).
    const writtenRef = accountRef('anthropic', createHash('sha256').update('rt-secret-value').digest('hex').slice(0, 12))
    assert.equal(h.credentials.records.get(writtenRef)?.kind, 'grant')
    assert.equal((h.credentials.records.get(writtenRef)!.payload as { refresh?: string }).refresh, 'rt-secret-value')
    assert.equal((h.credentials.records.get(GRANT_KEY)!.payload as { refresh?: string }).refresh, 'rt-secret-value')
    assert.equal(h.credentials.records.has(foreignRef), true)
    assert.equal((h.credentials.records.get(foreignRef)!.payload as { refresh?: string }).refresh, 'rt-foreign-value')
  } finally {
    await h.close()
  }
})

test('a rejected state flush during re-authentication restores the superseded grant reference', async () => {
  const { h, rowId, grantRef: oldRef } = await harnessWithSeededAccount({
    accountId: 'acc-9',
    email: 'dev@example.com',
    refresh: 'rt-old-value',
    expires: 1_800_000_000_000,
  })
  try {
    const realFlush = h.store.flush.bind(h.store)
    let rejectFlush = true
    ;(h.store as unknown as { flush: () => Promise<void> }).flush = async () => {
      if (rejectFlush) throw new Error('disk full')
      await realFlush()
    }
    // The flow commits a rotated grant for the same account.
    h.credentials.records.set(GRANT_KEY, grantPayload({
      refresh: 'rt-new-value',
      access: 'at-new-value',
      expires: 1_900_000_000_000,
    }))
    const view = await h.service.beginAccountLogin('anthropic', undefined, rowId)
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'failed'))
    assert.match(h.service.getAccountAttempt(view.id)!.error ?? '', /disk full/)
    const newRef = accountRef('anthropic', createHash('sha256').update('rt-new-value').digest('hex').slice(0, 12))
    assert.notEqual(newRef, oldRef)
    // The harvest deleted the superseded generation before its flush
    // rejected; the rollback restores it, so the reverted row cannot dangle.
    await eventually(() => assert.equal(h.credentials.records.has(oldRef), true))
    assert.equal((h.credentials.records.get(oldRef)!.payload as Record<string, unknown>).refresh, 'rt-old-value')
    // The new generation's copy is gone (no orphan)...
    await eventually(() => assert.equal(h.credentials.records.has(newRef), false))
    // ...and the row is back on the pre-harvest grant it can still resolve.
    const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
    assert.equal(row.oauth!.grantRef, oldRef)
    assert.equal(row.oauth!.expiresAt, 1_800_000_000_000)
    assert.equal(row.valueMissing, false)
    // Durability boundary: a later successful flush persists the reverted
    // row, which still matches the restored record after a restart.
    rejectFlush = false
    await h.store.flush()
    const reloaded = new KeysManagerStore(join(h.dir, 'state.json'))
    try {
      assert.equal(reloaded.provider('anthropic')!.keys.find(key => key.id === rowId)!.oauth!.grantRef, oldRef)
    } finally {
      await reloaded.close()
    }
  } finally {
    await h.close()
  }
})

// Plan key-test-recovery: a same-ref re-authentication writes over the record
// its own pre-existing row already names. When that harvest fails before the
// row upsert, the pre-upsert compensation must not delete the record the live
// row depends on — the row would survive with a dangling `oauth.grantRef`
// ("missing or unusable" on every later read).
test('a failed harvest keeps a grant a pre-existing row still references', async () => {
  const { h, rowId, grantRef } = await harnessWithSeededAccount({
    accountId: 'acc-9',
    email: 'dev@example.com',
    refresh: 'rt-seed-value',
  })
  try {
    // The re-auth committed the same-ref payload over the record...
    const reauthenticated = grantPayload({ refresh: 'rt-seed-value', access: 'at-reauthenticated' })
    h.credentials.records.set(grantRef, reauthenticated)
    // ...and the harvest failed before its row upsert (the pre-upsert
    // compensation path receives exactly these facts).
    const internals = h.service as unknown as {
      compensateFailedHarvest: (attempt: { provider: string }, harvest: unknown) => Promise<void>
    }
    await internals.compensateFailedHarvest({ provider: 'anthropic' }, {
      payload: reauthenticated.payload,
      grantRef,
      wroteRef: true,
      previousRef: grantPayload({ refresh: 'rt-seed-value', access: 'at-seed-value' }),
    })
    // The record belongs to the live row, not to the failed attempt.
    assert.equal(h.credentials.records.has(grantRef), true, 'the compensation deleted a grant a live row references')
    // The row stays usable: an activation-shaped read of its ref succeeds
    // instead of reporting "missing or unusable".
    await h.service.activateAccount('anthropic', rowId)
    assert.equal(
      (h.credentials.records.get(GRANT_KEY)!.payload as Record<string, unknown>).access,
      'at-reauthenticated',
    )
  } finally {
    await h.close()
  }
})

test('a resolved state flush keeps the harvested row and both grant records (no rollback)', async () => {
  const h = await harnessWithManagedAnthropic()
  try {
    h.credentials.records.set(GRANT_KEY, grantPayload())
    let flushes = 0
    const realFlush = h.store.flush.bind(h.store)
    h.store.flush = async () => {
      flushes += 1
      await realFlush()
    }
    const view = await h.service.beginAccountLogin('anthropic', 'Work account')
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'ready'))
    // The flush resolved before the ready terminal published.
    assert.ok(flushes >= 1)
    const row = h.store.provider('anthropic')!.keys.find(key => key.kind === 'oauth')!
    assert.equal(h.service.getAccountAttempt(view.id)!.accountId, row.id)
    assert.equal(h.credentials.records.get(GRANT_KEY)!.kind, 'grant')
    assert.equal(h.credentials.records.get(row.oauth!.grantRef)!.kind, 'grant')
    const text = await readFile(join(h.dir, 'state.json'), 'utf8')
    assert.ok(text.includes(row.id))
  } finally {
    await h.close()
  }
})

test('concurrent logins for one provider resume the in-flight attempt instead of competing (I-000082)', async () => {
  const h = await harnessWithManagedAnthropic()
  try {
    const first = await h.service.beginAccountLogin('anthropic')
    // The single-flight slot is not refused anymore: a repeat begin resumes
    // the pending attempt (same id, no second seam flow). I-000082.
    const resumed = await h.service.beginAccountLogin('anthropic')
    assert.equal(resumed.id, first.id)
    assert.equal(h.authorization.beganRequests.length, 1)
    // Once the attempt settles the slot frees and a fresh begin starts a
    // new flow.
    h.emitEvent('authorization/settled', GRANT_KEY, 'cancelled')
    await eventually(() => assert.equal(h.service.getAccountAttempt(first.id)!.status, 'cancelled'))
    const next = await h.service.beginAccountLogin('anthropic')
    assert.notEqual(next.id, first.id)
    assert.equal(h.authorization.beganRequests.length, 2)
  } finally {
    await h.close()
  }
})

// Round-4 finding 3 (I-000084): the resume short-circuit must not bypass the
// requested target. Reusing A's pending flow for a re-authentication of B
// would bind the new grant to A, so the target is validated first and a
// resume is accepted only for the SAME target.

test('a pending sign-in is not resumed for a different target (I-000084)', async () => {
  const { h, rowId: rowA } = await harnessWithSeededAccount({ accountId: 'acc-a', email: 'a@example.com' })
  try {
    const { rowId: rowB } = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-b', email: 'b@example.com', refresh: 'rt-b-value' })
    const pending = await h.service.beginAccountLogin('anthropic', undefined, rowA)
    // Asking for B while A's flow is pending is refused — never silently
    // resumed as A.
    await assert.rejects(
      () => h.service.beginAccountLogin('anthropic', undefined, rowB),
      /already pending for a different account/,
    )
    // The refusal minted no second flow and left A's attempt untouched.
    assert.equal(h.authorization.beganRequests.length, 1)
    assert.equal(h.service.getAccountAttempt(pending.id)!.status, 'pending')
    // An unknown target is validated (and refused) BEFORE the resume, not
    // hidden behind it.
    await assert.rejects(() => h.service.beginAccountLogin('anthropic', undefined, 'k_missing'), /not found/)
    // The matching target resumes the same attempt and the same seam flow.
    const resumed = await h.service.beginAccountLogin('anthropic', undefined, rowA)
    assert.equal(resumed.id, pending.id)
    assert.equal(h.authorization.beganRequests.length, 1)
  } finally {
    await h.close()
  }
})

test('a targetless begin resumes only a targetless pending sign-in (I-000084)', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9' })
  try {
    const pending = await h.service.beginAccountLogin('anthropic')
    const resumed = await h.service.beginAccountLogin('anthropic')
    assert.equal(resumed.id, pending.id)
    // A target-carrying request cannot adopt a targetless flow: that flow
    // would bind the grant to whatever the harvest's fallback picks, not to
    // the requested row.
    await assert.rejects(
      () => h.service.beginAccountLogin('anthropic', undefined, rowId),
      /already pending without a target account/,
    )
    assert.equal(h.authorization.beganRequests.length, 1)
  } finally {
    await h.close()
  }
})

// Round-2 review step 4: a harvest is compensated and gated. Releasing a
// provider revokes its in-flight sign-in, and a login whose row cannot be
// created (key capacity) never strands the grant records it touched.

test('releasing a provider revokes its in-flight sign-in attempt', async () => {
  const h = await harnessWithManagedAnthropic()
  try {
    const view = await h.service.beginAccountLogin('anthropic')
    assert.equal(h.service.getAccountAttempt(view.id)!.status, 'pending')
    await h.service.releaseProvider('anthropic')
    const settled = h.service.getAccountAttempt(view.id)!
    assert.equal(settled.status, 'failed')
    assert.match(settled.error ?? '', /released during sign-in/)
    // Re-adopting frees the single-attempt slot again.
    await h.service.adoptProvider('anthropic')
    const next = await h.service.beginAccountLogin('anthropic')
    assert.equal(next.status, 'pending')
  } finally {
    await h.close()
  }
})

test('a release that wins the race still lets the revoked login clean its projection', async () => {
  // Round-3 finding 2: start login → release the provider → authorization
  // settles. The release queues first and removes the provider; the harvest
  // queued behind it passes its settled guard (the settlement arrived before
  // the release ran), then finds no managed provider and fails — and must
  // still revert the pi-ai projection this login committed.
  const h = await harnessWithManagedAnthropic()
  try {
    // pi-ai has already committed this login's grant to the projection key.
    h.credentials.records.set(GRANT_KEY, grantPayload())
    const view = await h.service.beginAccountLogin('anthropic')
    assert.equal(h.service.getAccountAttempt(view.id)!.status, 'pending')
    // Queue the release, then let the authorized settlement arrive while
    // that release mutation is still parked in the queue.
    const release = h.service.releaseProvider('anthropic')
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await release
    assert.equal(h.service.getAccountAttempt(view.id)!.status, 'failed')
    assert.match(h.service.getAccountAttempt(view.id)!.error ?? '', /released during sign-in/)
    // The harvest running after the release must still clean the
    // projection this login's grant landed in.
    await eventually(() => assert.equal(h.credentials.records.has(GRANT_KEY), false))
  } finally {
    await h.close()
  }
})

// Codex P2 (PR #17) + I-000122: a release queued AHEAD of the harvest can
// finalize the attempt and then fail its own preflight (unreadable settings),
// leaving the provider managed. The authorized settlement arrived while that
// release body was still parked, so the harvest's pre-queue settled guard
// passed and its callback ran afterwards — and used to write the grant copy
// plus the account row while the attempt the user sees stayed failed. The
// callback must revalidate settlement immediately before its first credential
// write, and because the seam already committed this attempt's grant as the
// provider projection at that broadcast, it must also demote that projection
// before returning instead of leaving the route on a failed login's grant.

test('a queued harvest never writes credentials for an attempt a failed release already settled (P2)', async () => {
  const h = await harnessWithManagedAnthropic()
  try {
    // pi-ai has already committed this login's grant to the projection key.
    h.credentials.records.set(GRANT_KEY, grantPayload())
    const view = await h.service.beginAccountLogin('anthropic')
    assert.equal(h.service.getAccountAttempt(view.id)!.status, 'pending')
    // The release cancels the sign-in and THEN refuses its preflight, so the
    // provider survives and the queued harvest still runs against it.
    h.settings.failDescribe = true
    const release = h.service.releaseProvider('anthropic')
    // The authorized settlement arrives while the release body is still
    // parked: the harvest passes its pre-queue settled guard and lands behind
    // the release in the mutation queue.
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await assert.rejects(() => release, /unreadable/)
    assert.notEqual(h.store.provider('anthropic'), undefined)
    const failed = h.service.getAccountAttempt(view.id)!
    assert.equal(failed.status, 'failed')
    assert.match(failed.error ?? '', /released during sign-in/)
    // The next queued mutation resolves only after the harvest callback ran,
    // so the absence checks below are deterministic rather than a timing bet.
    await h.service.setSettings({})
    // No credential write and no row upsert: the settled attempt keeps the
    // terminal it already has. The projection the seam committed for this
    // attempt at the settlement broadcast is demoted through the
    // ownership-checked compensation (I-000122), so a failed login cannot
    // keep serving, while the provider itself stays managed.
    assert.equal([...h.credentials.records.keys()].filter(key => key.startsWith('keys-manager/')).length, 0)
    assert.equal(h.store.provider('anthropic')!.keys.filter(key => key.kind === 'oauth').length, 0)
    assert.notEqual(h.store.provider('anthropic'), undefined)
    assert.equal(h.credentials.records.has(GRANT_KEY), false)
    const settled = h.service.getAccountAttempt(view.id)!
    assert.equal(settled.status, 'failed')
    assert.equal(settled.accountId, undefined)
    // The normal settlement path is unchanged: a fresh sign-in for the
    // still-managed provider harvests its grant and row exactly as before.
    h.settings.failDescribe = false
    h.credentials.records.set(GRANT_KEY, grantPayload())
    const next = await h.service.beginAccountLogin('anthropic')
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await eventually(() => assert.equal(h.service.getAccountAttempt(next.id)!.status, 'ready'))
    assert.equal(h.store.provider('anthropic')!.keys.filter(key => key.kind === 'oauth').length, 1)
  } finally {
    await h.close()
  }
})

// Issue #18 (store I-000122), the named release-ahead-of-harvest regression:
// a release queued ahead of the harvest cancels the sign-in and then refuses
// its own preflight, so the provider survives while the seam has already
// committed this attempt's grant as the route's projection. The queued harvest
// must demote that projection (ownership-checked) instead of leaving the route
// authenticated against a failed login — and an account that was already
// managed must keep its row and its plugin-scope grant untouched.

test('a harvest queued behind a failed release demotes the settled projection (release-ahead-of-harvest)', async () => {
  const { h, rowId, grantRef } = await harnessWithSeededAccount({ accountId: 'acc-1', email: 'first@example.com' })
  try {
    // The seam committed THIS attempt's grant as the provider projection.
    h.credentials.records.set(GRANT_KEY, grantPayload({
      refresh: 'rt-settled-attempt',
      access: 'at-settled-attempt',
      accountId: 'acc-2',
      email: 'second@example.com',
    }))
    const view = await h.service.beginAccountLogin('anthropic')
    assert.equal(h.service.getAccountAttempt(view.id)!.status, 'pending')
    // The release queues first and then fails its preflight, so the provider
    // survives and the harvest queued behind it still runs.
    h.settings.failDescribe = true
    const release = h.service.releaseProvider('anthropic')
    // The settlement broadcast arrives while the release body is parked.
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await assert.rejects(() => release, /unreadable/)
    // The next queued mutation resolves only after the harvest callback ran.
    await h.service.setSettings({})
    // The release owns the terminal; the harvest adds nothing to it.
    const failed = h.service.getAccountAttempt(view.id)!
    assert.equal(failed.status, 'failed')
    assert.match(failed.error ?? '', /released during sign-in/)
    assert.equal(failed.accountId, undefined)
    // No plugin-scope copy and no row for the settled attempt.
    assert.equal([...h.credentials.records.keys()].filter(key => key.startsWith('keys-manager/')).length, 1)
    assert.equal(h.store.provider('anthropic')!.keys.filter(key => key.kind === 'oauth').map(key => key.id).join(','), rowId)
    // The projection this attempt committed is demoted...
    assert.equal(h.credentials.records.has(GRANT_KEY), false)
    // ...while the account that was already managed keeps its grant copy.
    assert.equal(h.credentials.records.has(grantRef), true)
  } finally {
    await h.close()
  }
})

// I-000125 (PR #23 review 5586433311): the abort-path compensation deletes the
// projection, and that deletion must register the same one-shot
// intentional-removal marker the demotion path sets. When the provider already
// serves an ACTIVATED managed account, the unmarked echo reconciles as an
// external deletion — the active row is flagged `valueMissing` and a
// misleading "removed outside Keys Manager" warning is pushed, although that
// row and its plugin-scope grant are untouched by the abort.
//
// The marker only silences that echo; it does not make the manager's state
// truthful. The route no longer holds the projection the account rows were
// claimed against, so the owner claim is invalidated: `projected` turns false,
// the route falls back to the key pool, and the surviving row keeps its row,
// its `grantRef` and `valueMissing: false` — exactly the state the "Set active"
// control needs to re-project the route.

test('a settled abort invalidates the stale projection owner and leaves the account re-activatable (I-000125)', async () => {
  const { h, rowId, grantRef } = await harnessWithSeededAccount({ accountId: 'acc-1', email: 'first@example.com' })
  try {
    const warnings = (): string => (h.service as unknown as { warnings: string[] }).warnings.join('\n')
    const markers = (h.service as unknown as { intentionalProjectionRemovals: Map<string, number> }).intentionalProjectionRemovals
    const isProjected = (): boolean => h.service.buildState().providers
      .find(entry => entry.provider === 'anthropic')!.keys
      .some(key => key.id === rowId && key.projected === true)
    await h.service.activateAccount('anthropic', rowId)
    // Let the activation echo's reconciliation round finish before the
    // attempt's grant replaces the projection, so nothing below is
    // attributable to that round.
    await drainGrantChain(h, 'anthropic')
    assert.equal(isProjected(), true)
    assert.equal(warnings().includes('removed outside Keys Manager'), false)
    // The seam commits THIS attempt's grant as the provider projection at
    // the settlement broadcast; it belongs to a different account.
    h.credentials.records.set(GRANT_KEY, grantPayload({
      refresh: 'rt-settled-attempt',
      access: 'at-settled-attempt',
      accountId: 'acc-2',
      email: 'second@example.com',
    }))
    const view = await h.service.beginAccountLogin('anthropic')
    assert.equal(h.service.getAccountAttempt(view.id)!.status, 'pending')
    // The release queues first and then fails its preflight, so the provider
    // survives and the harvest queued behind it still runs.
    h.settings.failDescribe = true
    const release = h.service.releaseProvider('anthropic')
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await assert.rejects(() => release, /unreadable/)
    // The next queued mutation resolves only after the harvest callback ran.
    await h.service.setSettings({})
    assert.equal(h.service.getAccountAttempt(view.id)!.status, 'failed')
    // The removal's echo is fire-and-forget: drain it before asserting.
    await drainGrantChain(h, 'anthropic')
    // Snapshot the warnings before any `buildState()` call — it drains them.
    const emitted = warnings()
    // The attempt's grant is gone from the route, and the surviving row is
    // untouched: same plugin-scope grant, still managed, still not demoted.
    assert.equal(h.credentials.records.has(GRANT_KEY), false)
    const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
    assert.equal(row.valueMissing, false, 'the surviving row is not demoted')
    assert.equal(row.oauth!.grantRef, grantRef)
    assert.equal(h.credentials.records.has(grantRef), true)
    // ...but the owner claim it kept is no longer true, so the manager stops
    // rendering the route as projected (and stops bypassing the key pool).
    assert.equal(isProjected(), false, 'the stale owner claim is invalidated')
    assert.equal(emitted.includes('removed outside Keys Manager'), false)
    // The one-shot marker was consumed by the removal's own echo.
    assert.equal(markers.has('anthropic'), false)
    // Re-activation: the surviving row's grant is still live, so "Set active"
    // re-projects the route and claims it again.
    await h.service.activateAccount('anthropic', rowId)
    await drainGrantChain(h, 'anthropic')
    const record = h.credentials.records.get(GRANT_KEY)
    assert.notEqual(record, undefined, 're-activation re-projects the route')
    assert.equal((record!.payload as Record<string, unknown>).refresh, 'rt-seed-value')
    assert.equal(isProjected(), true, 'the re-activated account owns the projection again')
  } finally {
    await h.close()
  }
})

// I-000125 marker hygiene (PR #23 review 5586433311 nit): a provider that holds
// no OAuth row cannot be demoted, but its own removal echo must still reach the
// handler's marker consumer. The handler used to return at "no OAuth rows"
// before reading the marker, so a first-ever login whose abort compensation
// deleted the projection left the marker armed for its whole TTL — and a
// genuine out-of-band removal inside that window was silently swallowed.

test('a settled abort on a provider with no OAuth rows spends its removal marker (I-000125)', async () => {
  const h = await harnessWithManagedAnthropic()
  try {
    const warnings = (): string => (h.service as unknown as { warnings: string[] }).warnings.join('\n')
    const markers = (h.service as unknown as { intentionalProjectionRemovals: Map<string, number> }).intentionalProjectionRemovals
    // The seam commits THIS attempt's grant as the provider projection; no
    // OAuth row exists yet, so the compensation's delete cannot demote one.
    h.credentials.records.set(GRANT_KEY, grantPayload({ refresh: 'rt-settled-attempt', access: 'at-settled-attempt' }))
    const view = await h.service.beginAccountLogin('anthropic')
    h.settings.failDescribe = true
    const release = h.service.releaseProvider('anthropic')
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await assert.rejects(() => release, /unreadable/)
    await h.service.setSettings({})
    assert.equal(h.service.getAccountAttempt(view.id)!.status, 'failed')
    // The removal's own echo ran and stayed silent: the projection is gone and
    // the one-shot marker with it.
    await drainGrantChain(h, 'anthropic')
    assert.equal(h.credentials.records.has(GRANT_KEY), false)
    assert.equal(markers.has('anthropic'), false, 'the no-row removal echo consumed its own marker')
    // A later sign-in makes a row serve the route; a genuine out-of-band
    // removal inside the marker's TTL must still warn and demote.
    h.settings.failDescribe = false
    h.credentials.records.set(GRANT_KEY, grantPayload())
    const next = await h.service.beginAccountLogin('anthropic')
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await eventually(() => assert.equal(h.service.getAccountAttempt(next.id)!.status, 'ready'))
    await drainGrantChain(h, 'anthropic')
    const rowId = h.service.getAccountAttempt(next.id)!.accountId!
    const row = (): KeyRecord => h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
    assert.equal(row().valueMissing, false)
    h.credentials.records.delete(GRANT_KEY)
    h.credentials.emitRecordUpdated(GRANT_KEY)
    await eventually(() => assert.match(warnings(), /removed outside Keys Manager/))
    assert.equal(row().valueMissing, true, 'the externally removed projection demoted its row')
  } finally {
    await h.close()
  }
})

// I-000122 provenance safety: the settled abort may only demote the projection
// while it still carries the payload captured for THIS attempt. A newer or
// native grant that replaced it before the queued harvest ran belongs to
// someone else and must survive the abort.

test('a settled abort never demotes a projection another writer replaced (I-000122)', async () => {
  const h = await harnessWithManagedAnthropic()
  const warnings: string[] = []
  h.ctx.logger.warn = (message: string) => {
    warnings.push(message)
  }
  const raw = h.credentials.raw
  const realRead = raw.readRecord.bind(raw)
  try {
    h.credentials.records.set(GRANT_KEY, grantPayload({ refresh: 'rt-settled-attempt', access: 'at-settled-attempt' }))
    const view = await h.service.beginAccountLogin('anthropic')
    // The settlement capture reads this attempt's payload; a native writer
    // replaces the projection immediately afterwards, before the queued
    // harvest runs.
    raw.readRecord = async (key: string) => {
      const record = await realRead(key)
      if (key === GRANT_KEY) {
        h.credentials.records.set(GRANT_KEY, grantPayload({ refresh: 'rt-native-replacement', access: 'at-native-replacement' }))
      }
      return record
    }
    h.settings.failDescribe = true
    const release = h.service.releaseProvider('anthropic')
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await assert.rejects(() => release, /unreadable/)
    assert.equal(h.service.getAccountAttempt(view.id)!.status, 'failed')
    await h.service.setSettings({})
    // The live projection belongs to another writer: untouched.
    const live = h.credentials.records.get(GRANT_KEY)
    assert.notEqual(live, undefined)
    assert.equal((live!.payload as Record<string, unknown>).refresh, 'rt-native-replacement')
    // The refused demotion is observable, not silent.
    assert.ok(
      warnings.some(message => message.includes('kept the projection for anthropic')),
      `expected a compensation skip warning, got: ${warnings.join(' | ')}`,
    )
  } finally {
    raw.readRecord = realRead
    await h.close()
  }
})

test('a capacity-exceeded harvest fails loudly and leaves no orphan grant records', async () => {
  const h = await harnessWithManagedAnthropic()
  try {
    // Fill the pool to the key limit with api-key rows.
    const record = h.store.provider('anthropic')!
    while (record.keys.length < KEY_LIMIT) {
      record.keys.push({
        id: `k_fill_${record.keys.length}`,
        alias: `filler ${record.keys.length}`,
        ref: `FILLER_${record.keys.length}`,
        kind: 'api-key',
        enabled: true,
        createdAt: Date.now(),
        lastUsedAt: 0,
        cooldownUntil: 0,
        lastFailureAt: 0,
        lastFailureCode: '',
        failureLevel: 0,
        consecutiveFailures: 0,
        totalUses: 0,
        totalFailures: 0,
        valueMissing: false,
        importedFrom: null,
        oauth: null,
      })
    }
    h.credentials.records.set(GRANT_KEY, grantPayload())
    const view = await h.service.beginAccountLogin('anthropic')
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'failed'))
    assert.match(h.service.getAccountAttempt(view.id)!.error ?? '', /at most 32 keys/)
    // No orphan: the plugin-scope copy was never written, the projection
    // was reverted by the ownership-checked compensation, and no row was
    // created.
    assert.equal([...h.credentials.records.keys()].filter(key => key.startsWith('keys-manager/')).length, 0)
    assert.equal(h.credentials.records.has(GRANT_KEY), false)
    assert.equal(h.store.provider('anthropic')!.keys.filter(key => key.kind === 'oauth').length, 0)
  } finally {
    await h.close()
  }
})

test('a wedged sign-in attempt times out and releases the provider slot', async () => {
  const h = await harnessWithManagedAnthropic()
  try {
    const view = await h.service.beginAccountLogin('anthropic')
    // Age the attempt past the sign-in TTL, then run the pruner.
    const internal = (h.service as unknown as { loginAttempts: Map<string, { updatedAt: number }> }).loginAttempts.get(view.id)!
    internal.updatedAt = Date.now() - 11 * 60 * 1000
    h.service.pruneTransient()
    const settled = h.service.getAccountAttempt(view.id)!
    assert.equal(settled.status, 'failed')
    assert.match(settled.error ?? '', /timed out/)
    // The single-attempt slot is free again.
    await h.service.beginAccountLogin('anthropic')
  } finally {
    await h.close()
  }
})

test('login is refused without a managed provider or an oauth flow', async () => {
  const h = await harness()
  try {
    await assert.rejects(() => h.service.beginAccountLogin('anthropic'), /not managed/)
    await h.service.adoptProvider('zai-coding-cn')
    await assert.rejects(() => h.service.beginAccountLogin('zai-coding-cn'), /no OAuth sign-in flow/)
  } finally {
    await h.close()
  }
})

/** Seed one `kind: 'oauth'` pool row plus its plugin-scope grant record. */
function seedOAuthAccount(
  h: Harness,
  provider: string,
  options: { accountId?: string; email?: string; expires?: number; refresh?: string; access?: string; alias?: string } = {},
): { rowId: string; grantRef: string } {
  const record = h.store.provider(provider)!
  const refresh = options.refresh ?? 'rt-seed-value'
  const payload: Record<string, unknown> = {
    type: 'oauth',
    refresh,
    access: options.access ?? 'at-seed-value',
    expires: options.expires ?? 1_800_000_000_000,
    ...(options.accountId === undefined ? {} : { accountId: options.accountId }),
    ...(options.email === undefined ? {} : { email: options.email }),
  }
  const grantRef = accountRef(provider, createHash('sha256').update(refresh).digest('hex').slice(0, 12))
  h.credentials.records.set(grantRef, { kind: 'grant', payload })
  const row: KeyRecord = {
    id: `k_${randomBytes(4).toString('hex')}`,
    alias: options.alias ?? options.email ?? 'Seeded account',
    ref: grantRef,
    kind: 'oauth',
    enabled: true,
    createdAt: Date.now(),
    lastUsedAt: 0,
    cooldownUntil: 0,
    lastFailureAt: 0,
    lastFailureCode: '',
    failureLevel: 0,
    consecutiveFailures: 0,
    totalUses: 0,
    totalFailures: 0,
    valueMissing: false,
    importedFrom: null,
    oauth: {
      provider,
      grantRef,
      ...(options.email === undefined ? {} : { email: options.email }),
      ...(options.accountId === undefined ? {} : { accountId: options.accountId }),
      ...(options.expires === undefined ? {} : { expiresAt: options.expires }),
    },
  }
  record.keys.push(row)
  h.store.touch()
  return { rowId: row.id, grantRef }
}

async function harnessWithSeededAccount(options: Parameters<typeof seedOAuthAccount>[2] = {}) {
  const h = await harnessWithManagedAnthropic()
  const seeded = seedOAuthAccount(h, 'anthropic', options)
  return { h, ...seeded }
}

test('activateAccount projects the grant payload into the llm-pi-ai record', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    const record = h.credentials.records.get(GRANT_KEY)!
    assert.equal(record.kind, 'grant')
    assert.equal((record.payload as Record<string, unknown>).refresh, 'rt-seed-value')
    assert.equal((record.payload as Record<string, unknown>).accountId, 'acc-9')
    // The account row is selectable again once its grant is the projection.
    assert.equal(h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!.valueMissing, false)
  } finally {
    await h.close()
  }
})

// Round-8 review (I-000106, must-fix): the activation record read and its
// projection write used to sit outside the per-provider reconciliation chain,
// so a rotation echo landing between them could repoint `row.oauth.grantRef`
// and delete the record activation was about to project. The invariant pinned
// here: at the instant the projection write lands, the row must not already
// name another generation, and the record that generation names must survive.

// Plan "Spike outcome" step 5: the row must still name the generation read
// outside the queue. A rotation echo that repointed it while the read was parked
// makes the activation refuse instead of projecting an older generation over a
// newer one.

test('a rotation echo repointing the row mid-read makes the activation refuse (I-000106)', async () => {
  const { h, rowId, grantRef: generation1 } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
  const park = parkGrantRead(h, generation1)
  const activating = h.service.activateAccount('anthropic', rowId)
  try {
    await eventually(() => assert.equal(park.parked(), true))
    // pi-ai commits a newer generation and its echo repoints the row.
    h.credentials.records.set(GRANT_KEY, {
      kind: 'grant',
      payload: { type: 'oauth', refresh: 'rt-rotated', access: 'at-rotated', expires: 1_960_000_000_000, accountId: 'acc-9', email: 'dev@example.com' },
    })
    h.credentials.emitRecordUpdated(GRANT_KEY)
    await eventually(() => assert.notEqual(row.oauth!.grantRef, generation1))
    park.release()
    await assert.rejects(
      () => activating,
      /could not be projected/,
      'an activation projected the generation the row no longer names',
    )
    const live = h.credentials.records.get(GRANT_KEY)
    assert.ok(live, 'the rotation projection was lost')
    assert.notEqual((live.payload as Record<string, unknown>).refresh, 'rt-seed-value', 'the stale generation overwrote the projection')
  } finally {
    park.release()
    await activating.catch(() => {})
    park.restore()
    await h.close()
  }
})

/**
 * Park the first `readRecord` of `key` AFTER it resolved, so a test can
 * interleave another operation while the activation body is suspended on the
 * seam. The real store returns what it read, so a removal landing in the parked
 * window cannot retract the snapshot.
 */
function parkGrantRead(h: Harness, key: string): { parked: () => boolean; release: () => void; restore: () => void } {
  const raw = h.credentials.raw
  const real = raw.readRecord.bind(raw)
  let releaseRead: (() => void) | undefined
  const gate = new Promise<void>(resolve => { releaseRead = resolve })
  let parked = false
  raw.readRecord = async (candidate: string) => {
    if (candidate === key && !parked) {
      const snapshot = await real(candidate)
      parked = true
      await gate
      return snapshot
    }
    return real(candidate)
  }
  return {
    parked: () => parked,
    release: () => releaseRead?.(),
    restore: () => { raw.readRecord = real },
  }
}

// Plan iter-pool-activate-queue, Task 2 regression: activation used to run its
// credential read and projection write INSIDE the process-wide mutation queue,
// so one slow credential store delayed every unrelated mutation. The invariant
// pinned here: while activation's grant read is parked on the seam, another
// mutation still gets its queue turn and completes.

test('a parked activation credential read does not delay an unrelated mutation', async () => {
  const { h, rowId, grantRef } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const park = parkGrantRead(h, grantRef)
  const activating = h.service.activateAccount('anthropic', rowId)
  let mutated = false
  try {
    await eventually(() => assert.equal(park.parked(), true))
    const mutation = h.service.addKey('anthropic', 'unrelated', 'sk-unrelated-value').then(() => { mutated = true })
    // Deterministic observation, no wall-clock race: the mutation's own turn
    // must complete while the read is still parked.
    await eventually(() => assert.equal(mutated, true, 'the mutation queue was held across activation credential I/O'))
    await mutation
  } finally {
    park.release()
    await activating.catch(() => {})
    park.restore()
    await h.close()
  }
})

// Plan iter-pool-activate-queue, Task 2 removal race: `removeAccount` runs on
// the mutation queue only, never on the provider's grant chain, so once the
// credential I/O leaves the queue the chain body is the only thing keeping a
// removal out of activation's read → project window. The invariant pinned
// here: a removal that lands while the grant read is parked leaves no
// projection record behind and no stale owner claim.
//
// This is a guard, not a reproduction: on the pre-split tree the queue turn
// already serializes the removal after activation, so it is green there too.

test('a removal landing during a parked activation read leaves no projection record or owner claim', async () => {
  const { h, rowId, grantRef } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const park = parkGrantRead(h, grantRef)
  const activating = h.service.activateAccount('anthropic', rowId)
  let removing: Promise<unknown> | undefined
  try {
    await eventually(() => assert.equal(park.parked(), true))
    let removalSettled = false
    removing = h.service.removeAccount('anthropic', rowId).finally(() => { removalSettled = true })
    // Observable removal turn, no fixed sleep: its delete of the row's grant
    // record (or its own settlement) is the proof it ran. On the pre-split tree
    // it is still queued behind the activation turn, so the bounded wait just
    // expires and the assertions below still decide.
    for (let i = 0; i < 200 && !removalSettled && h.credentials.records.has(grantRef); i += 1) {
      await new Promise(resolve => setTimeout(resolve, 5))
    }
    park.release()
    const [, removed] = await Promise.allSettled([activating, removing])
    assert.equal(removed!.status, 'fulfilled')
    assert.equal(h.credentials.records.has(grantRef), false, 'the removed row grant record is gone')
    assert.equal(h.credentials.records.has(GRANT_KEY), false, 'no projection record outlives the removed row')
    const owners = (h.service as unknown as { activeAccounts: Map<string, string> }).activeAccounts
    assert.equal(owners.has('anthropic'), false, 'no stale projection owner claim')
    assert.equal(h.store.provider('anthropic')!.keys.filter(key => key.kind === 'oauth').length, 0)
  } finally {
    park.release()
    await activating.catch(() => {})
    await removing?.catch(() => {})
    park.restore()
    await h.close()
  }
})

// QC MF1 (must-fix): `close()` drains the grant chains under a deadline and
// then closes the store, so an activation body abandoned by that deadline
// resumes on a closed manager. Its read may finish; its projection write, its
// owner claim and its binding sync may not.

test('an activation body resumed after close writes no projection and claims nothing', async () => {
  const { h, rowId, grantRef } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const raw = h.credentials.raw
  const realModify = raw.modifyRecord.bind(raw)
  const park = parkGrantRead(h, grantRef)
  // QA-F1: count the projection writes the abandoned body attempts AFTER the
  // store closed. Without this the case cannot tell "the body never wrote"
  // from "the body wrote and the refusal's rollback deleted it".
  let closed = false
  let projectionWritesAfterClose = 0
  raw.modifyRecord = async (key: string, mutate: unknown) => {
    if (closed && key === GRANT_KEY) projectionWritesAfterClose += 1
    return realModify(key, mutate)
  }
  ;(h.service as unknown as { grantDrainDeadlineMs: number }).grantDrainDeadlineMs = 30
  const activating = h.service.activateAccount('anthropic', rowId)
  try {
    await eventually(() => assert.equal(park.parked(), true))
    // The drain gives up on the parked body and closes the store.
    await h.service.close()
    closed = true
    park.release()
    await assert.rejects(() => activating, /shutting down/)
    assert.equal(projectionWritesAfterClose, 0, 'an abandoned body attempted a projection write after shutdown')
    assert.equal(h.credentials.records.has(GRANT_KEY), false, 'a resumed body wrote the projection into a closing store')
    const owners = (h.service as unknown as { activeAccounts: Map<string, string> }).activeAccounts
    assert.equal(owners.has('anthropic'), false, 'a resumed body claimed ownership')
  } finally {
    park.release()
    await activating.catch(() => {})
    raw.modifyRecord = realModify
    park.restore()
    await h.close()
  }
})

// QC F1 (P1): shutdown can start while the projection write is in flight. The
// write then lands after the body was abandoned, so the abort has to name what
// it persisted and withdraw it — a refused activation must not leave its grant
// serving behind the failure, nor across a restart.

// Plan "Spike outcome" step 3: `close()` awaits the mutation queue before it
// closes the store (`src/index.ts:1758-1762`), so a projection write already
// inside the turn completes instead of being abandoned. The turn has no
// post-write shutdown check — that check is what used to manufacture the orphan.

test('a close that lands during the projection write waits for the turn and keeps the activation', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const raw = h.credentials.raw
  const realModify = raw.modifyRecord.bind(raw)
  let releaseWrite: (() => void) | undefined
  const writeGate = new Promise<void>(resolve => { releaseWrite = resolve })
  let writeStarted = false
  raw.modifyRecord = async (key: string, mutate: unknown) => {
    if (key === GRANT_KEY && !writeStarted) {
      writeStarted = true
      await writeGate
    }
    return realModify(key, mutate)
  }
  const activating = h.service.activateAccount('anthropic', rowId)
  await eventually(() => assert.equal(writeStarted, true))
  let closeSettled = false
  const closing = h.service.close().then(() => { closeSettled = true })
  try {
    // close() is waiting on the queue, not racing the write.
    await new Promise(resolve => setTimeout(resolve, 40))
    assert.equal(closeSettled, false, 'close() closed the store while the turn was still writing')
    releaseWrite!()
    await activating
    await closing
    const live = h.credentials.records.get(GRANT_KEY)
    assert.ok(live, 'the completed activation lost its projection')
    assert.equal((live.payload as Record<string, unknown>).refresh, 'rt-seed-value')
    const owners = (h.service as unknown as { activeAccounts: Map<string, string> }).activeAccounts
    assert.equal(owners.get('anthropic'), rowId, 'the completed activation never claimed the projection')
    const persisted = JSON.parse(await readFile(join(h.dir, 'state.json'), 'utf8')) as any
    const row = persisted.providers.anthropic.keys.find((key: any) => key.id === rowId)
    assert.equal(row.valueMissing, false)
    assert.equal(row.cooldownUntil, 0)
  } finally {
    releaseWrite?.()
    await activating.catch(() => {})
    await closing.catch(() => {})
    raw.modifyRecord = realModify
    await h.close()
  }
})

// QC F2 (P1): the identity read and the delete are not atomic — the seam has no
// compare-and-delete (I-000090), so the proof is re-run immediately before the
// delete. A record a foreign writer replaced in that gap is left alone.

// Plan "Spike outcome" step 4: only an `absent` baseline needs a delete, and
// only while the record is still this activation's own payload. Here the foreign
// write is already in place when the compensation's identity read looks at the
// record, so the proof reports `differs` and nothing is deleted.
//
// The proof -> delete window itself is NOT covered by this case and cannot be:
// the seam's `deleteRecord(key)` takes no expected payload (host-types.ts:142,
// I-000090), so a writer that lands between the proof and the delete still loses
// its grant. Closing that needs the seam CAS, not another read here.

test('a foreign projection present when the compensation proves identity is left untouched', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
  row.cooldownUntil = 4_200
  const raw = h.credentials.raw
  const realModify = raw.modifyRecord.bind(raw)
  let identityReads = 0
  raw.modifyRecord = async (key: string, mutate: unknown) => {
    if (key === GRANT_KEY) {
      identityReads += 1
      // The foreign write lands after the proof, before the delete.
      if (identityReads === 2) {
        h.credentials.records.set(GRANT_KEY, {
          kind: 'grant',
          payload: { type: 'oauth', refresh: 'rt-foreign', access: 'at-foreign', expires: 1_900_000_000_000, accountId: 'acc-foreign' },
        })
      }
    }
    return realModify(key, mutate)
  }
  const internals = h.service as unknown as {
    activeAccounts: Map<string, string>
    foreignProjections: Set<string>
    ownershipGenerations: Map<string, number>
  }
  // The seam's echoes would bump the generation by themselves; only the claim
  // and the compensation may be observed here.
  const realEmit = raw.emitRecordUpdated.bind(raw)
  raw.emitRecordUpdated = () => undefined
  const generationBefore = internals.ownershipGenerations.get('anthropic') ?? 0
  await chmod(h.dir, 0o500)
  try {
    await assert.rejects(() => h.service.activateAccount('anthropic', rowId), /EACCES|permission denied|EPERM/)
  } finally {
    await chmod(h.dir, 0o700)
    raw.modifyRecord = realModify
    raw.emitRecordUpdated = realEmit
  }
  assert.equal(identityReads >= 2, true, 'the compensation deleted without a final identity read')
  assert.equal(row.cooldownUntil, 4_200, 'the in-memory cooldown was not restored')
  // The `foreign` outcome's own writes, not just the record it left alone.
  assert.equal(internals.activeAccounts.has('anthropic'), false, 'a foreign projection left an owner claim behind')
  assert.equal(internals.foreignProjections.has('anthropic'), true, 'a foreign projection was not classified foreign')
  assert.equal(
    internals.ownershipGenerations.get('anthropic'),
    generationBefore + 2,
    'the `foreign` outcome did not invalidate reconcilers that captured the earlier generation',
  )
  const live = h.credentials.records.get(GRANT_KEY)
  assert.ok(live, 'the compensation deleted a record it no longer owned')
  assert.equal((live.payload as Record<string, unknown>).refresh, 'rt-foreign')
  await h.close()
})

// QC MF2 (must-fix): the withdrawal goes through the delete authority, not a
// blind delete. A native writer that repoints the projection between this
// activation's write and its compensating delete keeps its grant, and that
// deletion is never classified as an out-of-band removal.

// Plan "Spike outcome" step 4: an `absent` baseline is the one case that has to
// remove a record — the projection this activation created — through the proof
// and the intentional-removal marker.

test('a rejected state flush removes the projection it created', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
  row.valueMissing = true
  row.cooldownUntil = 7_000
  await chmod(h.dir, 0o500)
  try {
    await assert.rejects(() => h.service.activateAccount('anthropic', rowId), /EACCES|permission denied|EPERM/)
  } finally {
    await chmod(h.dir, 0o700)
  }
  assert.equal(h.credentials.records.has(GRANT_KEY), false, 'the created projection outlived the failed activation')
  assert.equal(row.valueMissing, true, 'the in-memory row was not restored')
  assert.equal(row.cooldownUntil, 7_000, 'the in-memory cooldown was not restored')
  const owners = (h.service as unknown as { activeAccounts: Map<string, string> }).activeAccounts
  assert.equal(owners.has('anthropic'), false, 'the failed flush kept the owner claim')
  await h.close()
})

// Plan "Spike outcome" step 4: a present baseline is restored with the same
// compare-and-write the projection used, and a writer that replaced it is left
// alone.

test('a rejected state flush puts back the projection it replaced', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  // The route already serves a projection, so this activation overwrites one.
  h.credentials.records.set(GRANT_KEY, {
    kind: 'grant',
    payload: { type: 'oauth', refresh: 'rt-before', access: 'at-before', expires: 1_900_000_000_000, accountId: 'acc-before' },
  })
  const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
  row.valueMissing = true
  row.cooldownUntil = 5_000
  await chmod(h.dir, 0o500)
  try {
    await assert.rejects(() => h.service.activateAccount('anthropic', rowId), /EACCES|permission denied|EPERM/)
  } finally {
    await chmod(h.dir, 0o700)
  }
  const live = h.credentials.records.get(GRANT_KEY)
  assert.ok(live, 'the compensation deleted a projection it only replaced')
  assert.equal((live.payload as Record<string, unknown>).refresh, 'rt-before', 'the projection was not restored')
  assert.equal(row.valueMissing, true, 'the in-memory row was not restored')
  assert.equal(row.cooldownUntil, 5_000, 'the in-memory cooldown was not restored')
  const owners = (h.service as unknown as { activeAccounts: Map<string, string> }).activeAccounts
  assert.equal(owners.has('anthropic'), false, 'the failed flush kept the owner claim')
  await h.close()
})

// QC SF1 (should-fix): an activation whose projection was withdrawn must never
// report success. Here a removal deletes the just-written projection and then
// aborts on the grant record, so the row stays live with nothing projecting the
// route — the row-object check alone reads that as a success.

// Plan "Spike outcome" step 5: the compare baseline is read outside the queue,
// so a projection removed between that read and the turn makes the in-lock
// compare fail. The activation refuses without writing and without deleting.

test('an activation whose projection disappeared before the turn refuses and writes nothing', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  h.credentials.records.set(GRANT_KEY, {
    kind: 'grant',
    payload: { type: 'oauth', refresh: 'rt-before', access: 'at-before', expires: 1_900_000_000_000, accountId: 'acc-before' },
  })
  const park = parkGrantRead(h, GRANT_KEY)
  const activating = h.service.activateAccount('anthropic', rowId)
  try {
    await eventually(() => assert.equal(park.parked(), true))
    h.credentials.records.delete(GRANT_KEY)
    park.release()
    await assert.rejects(
      () => activating,
      /could not be projected/,
      'an activation with nothing to project reported success',
    )
    assert.equal(h.credentials.records.has(GRANT_KEY), false, 'a refused activation wrote its projection')
    const owners = (h.service as unknown as { activeAccounts: Map<string, string> }).activeAccounts
    assert.equal(owners.has('anthropic'), false, 'a refused activation kept the owner claim')
  } finally {
    park.release()
    await activating.catch(() => {})
    park.restore()
    await h.close()
  }
})

// QC SF2 (should-fix): the hoisted refusals cover the window before the
// projection, and the chain revalidates the pair after its awaited read. A
// store that turns read-only while the read is parked must leave no projection
// record and no owner claim behind the refusal.

test('a read-only flip while the activation read is parked leaves no projection or owner claim', async () => {
  const { h, rowId, grantRef } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const park = parkGrantRead(h, grantRef)
  const activating = h.service.activateAccount('anthropic', rowId)
  const store = h.store as unknown as { readOnly: boolean }
  try {
    await eventually(() => assert.equal(park.parked(), true))
    store.readOnly = true
    park.release()
    await assert.rejects(() => activating, /refusing to write over it/)
    assert.equal(h.credentials.records.has(GRANT_KEY), false, 'a refused activation left its projection behind')
    const owners = (h.service as unknown as { activeAccounts: Map<string, string> }).activeAccounts
    assert.equal(owners.has('anthropic'), false, 'a refused activation kept the owner claim')
  } finally {
    store.readOnly = false
    park.release()
    await activating.catch(() => {})
    park.restore()
    await h.close()
  }
})

// QC SF2 (fix round 2): hoisting the refusals cannot cover a `close()` that
// lands between the chain commit and the queue turn. The turn's rejection path
// rolls the commit back by identity, so the refused call leaves no orphan
// projection and no owner claim behind.

// Plan "Spike outcome": the turn is the commit point, and `close()` drains the
// queue before closing the store, so a close requested while the turn is queued
// lets it finish and persist.

test('a close requested while the turn is queued still lets the activation persist', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  // Hold the queue with a mutation so the activation's turn is submitted but
  // cannot start; the turn is already behind `closing`, which `run` reads only
  // at submission.
  const raw = h.credentials.raw
  const realModify = raw.modifyRecord.bind(raw)
  let writeAfterClose = false
  let closingSeen = false
  raw.modifyRecord = async (key: string, mutate: unknown) => {
    if (key === GRANT_KEY && closingSeen) writeAfterClose = true
    return realModify(key, mutate)
  }
  const realFlush = h.store.flush.bind(h.store)
  let releaseAdd: (() => void) | undefined
  const addGate = new Promise<void>(resolve => { releaseAdd = resolve })
  let held = false
  h.store.flush = async () => {
    if (!held) {
      held = true
      await addGate
    }
    return realFlush()
  }
  const internals = h.service as unknown as {
    run: <T>(operation: () => Promise<T>, onFailure?: (error: unknown) => Promise<void>) => Promise<T>
  }
  const realRun = internals.run.bind(h.service)
  let turns = 0
  internals.run = <T,>(operation: () => Promise<T>, onFailure?: (error: unknown) => Promise<void>): Promise<T> => {
    turns += 1
    return realRun(operation, onFailure)
  }
  const adding = h.service.addKey('anthropic', 'Queued', 'sk-queued')
  try {
    await eventually(() => assert.equal(held, true))
    const activating = h.service.activateAccount('anthropic', rowId)
    // Observable gate instead of a wall clock: the activation's own turn is the
    // second submission, so it is queued behind `adding` when this resolves.
    await eventually(() => assert.equal(turns >= 2, true))
    closingSeen = true
    const closing = h.service.close()
    releaseAdd!()
    await adding
    await activating
    await closing
    const live = h.credentials.records.get(GRANT_KEY)
    assert.ok(live, 'the activation lost its projection')
    assert.equal((live.payload as Record<string, unknown>).refresh, 'rt-seed-value')
    assert.equal(writeAfterClose, true, 'the projection was written outside the queue turn')
    const persisted = JSON.parse(await readFile(join(h.dir, 'state.json'), 'utf8')) as any
    const row = persisted.providers.anthropic.keys.find((key: any) => key.id === rowId)
    assert.equal(row.valueMissing, false)
  } finally {
    releaseAdd?.()
    internals.run = realRun
    h.store.flush = realFlush
    raw.modifyRecord = realModify
    await h.close()
  }
})

// The rollback's other half: what this activation wrote is deleted only while
// it still holds that exact payload. A native writer that repointed the route
// in the same window keeps its grant, and only the claim is withdrawn.

// P1-A: every mutation a record-updated reconciliation performs is gated by the
// ownership generation `claimProjectionOwner` bumps. A body that captured its
// snapshot before the activation committed must leave the claim, the foreign
// classification, the row state and the warnings exactly as the activation left
// them — for a branch that classifies the route foreign (a native api-key
// record) and for one that only drops the owner map entry (a foreign grant).

// The baseline compare must look at FIELDS, not at the object shape: the seam
// makes `key`/`env`/`payload` optional, and a read path that omits them while
// the write path materialises them as `undefined` is the same record. A
// structural compare refuses that route forever.
// The source revalidation must not hold the global mutation queue: a slow
// credential read on one route cannot stall an unrelated provider's mutation,
// and a mutation queued behind the activation still runs before its turn.
test('a slow source revalidation holds neither the queue nor a half-prepared activation', async () => {
  const { h, rowId, grantRef } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const raw = h.credentials.raw
  const realRead = raw.readRecord.bind(raw)
  let releaseRevalidation: (() => void) | undefined
  const gate = new Promise<void>(resolve => { releaseRevalidation = resolve })
  let parked = false
  let grantReads = 0
  try {
    await h.service.activateAccount('anthropic', rowId)
    const projection = JSON.stringify(h.credentials.records.get(GRANT_KEY)?.payload)
    await h.service.adoptProvider('zai-coding-cn')
    // The second read of the grant record is the revalidation before the turn.
    raw.readRecord = async (key: string) => {
      if (key === grantRef && ++grantReads === 2) {
        parked = true
        await gate
      }
      return realRead(key)
    }
    const activating = h.service.activateAccount('anthropic', rowId)
    await eventually(() => assert.equal(parked, true))
    // The read is parked and the turn is not submitted: an unrelated provider's
    // mutation must complete while the credential I/O is still in flight.
    const added = await Promise.race([
      h.service.addKey('zai-coding-cn', 'other', 'sk-other'),
      new Promise((resolve) => setTimeout(() => resolve('timeout'), 1_000)),
    ])
    assert.notEqual(added, 'timeout', 'a parked credential read held the mutation queue')
    // A mutation queued behind this activation still sees the pre-activation
    // world: the turn has not begun, so nothing half-prepared is published.
    assert.equal(JSON.stringify(h.credentials.records.get(GRANT_KEY)?.payload), projection)
    releaseRevalidation!()
    await activating
  } finally {
    releaseRevalidation?.()
    raw.readRecord = realRead
    await h.close()
  }
})

// A same-`grantRef` rotation: the access token refreshed, the reference did not
// move, and the projection already carries the fresh payload while the record
// the activation reads still carries the old one. Projecting the old payload
// over the fresh projection would undo the refresh.
test('a source record superseded by a same-ref rotation refuses before projecting', async () => {
  const { h, rowId, grantRef } = await harnessWithSeededAccount({
    accountId: 'acc-9',
    email: 'dev@example.com',
  })
  const raw = h.credentials.raw
  const realRead = raw.readRecord.bind(raw)
  const realEmit = raw.emitRecordUpdated.bind(raw)
  try {
    await h.service.activateAccount('anthropic', rowId)
    const stale = h.credentials.records.get(grantRef)!.payload as Record<string, unknown>
    const fresh = { ...stale, access: 'at-refreshed', expires: 1_900_000_100_000 }
    // The route already serves the refreshed payload; the reconciler has not
    // copied it back to the plugin-scope record yet.
    h.credentials.records.set(GRANT_KEY, { kind: 'grant', payload: fresh })
    let grantReads = 0
    raw.emitRecordUpdated = () => undefined
    // The second read of the grant record is the pre-write revalidation, and by
    // then the reconciler has caught up.
    raw.readRecord = async (key: string) => {
      if (key === grantRef && ++grantReads === 2) {
        h.credentials.records.set(grantRef, { kind: 'grant', payload: fresh })
      }
      return realRead(key)
    }
    await assert.rejects(
      () => h.service.activateAccount('anthropic', rowId),
      /could not be projected; activate the account again/,
      'the activation projected a stale source over a fresher projection',
    )
    // The refreshed payload still serves: nothing was written over it.
    assert.deepEqual(h.credentials.records.get(GRANT_KEY)!.payload, fresh)
  } finally {
    raw.emitRecordUpdated = realEmit
    raw.readRecord = realRead
    await h.close()
  }
})

test('a source record newer than the projection still projects normally', async () => {
  const { h, rowId, grantRef } = await harnessWithSeededAccount({
    accountId: 'acc-9',
    email: 'dev@example.com',
  })
  try {
    await h.service.activateAccount('anthropic', rowId)
    const stale = h.credentials.records.get(grantRef)!.payload as Record<string, unknown>
    const fresh = { ...stale, access: 'at-newer', expires: 1_900_000_200_000 }
    // The records are current; the projection lags behind them. Re-activating is
    // the legitimate way to publish the newer credential.
    h.credentials.records.set(grantRef, { kind: 'grant', payload: fresh })
    await h.service.activateAccount('anthropic', rowId)
    assert.deepEqual(h.credentials.records.get(GRANT_KEY)!.payload, fresh)
  } finally {
    await h.close()
  }
})

// A row that becomes an OAuth account between the locator and the turn is a
// stale locator, not a store without record support.
test('an account that changes kind before the turn reports the change, not the store', async () => {
  const { h } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    await h.service.addKey('anthropic', 'Later account', 'sk-later')
    const record = h.store.provider('anthropic')!
    const keyRow = record.keys.find(key => key.alias === 'Later account')!
    const acting = h.service.activateAccount('anthropic', keyRow.id)
    // Before the queued turn runs: the row becomes an OAuth account, so the
    // locator's "not an OAuth row" no longer holds.
    keyRow.kind = 'oauth'
    keyRow.oauth = { provider: 'anthropic', grantRef: 'keys-manager/anthropic-late' }
    await assert.rejects(
      () => acting,
      /changed before it could be activated/,
      'a transient race was blamed on the credential store',
    )
  } finally {
    await h.close()
  }
})

test('a baseline whose two read paths differ only in present keys still matches', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const raw = h.credentials.raw
  const realRead = raw.readRecord.bind(raw)
  try {
    // `readRecord` materialises the optional fields; `modifyRecord` hands back
    // the stored entry, which has only `kind` and `payload`.
    // A projection already serves the route, so the compare path runs.
    h.credentials.records.set(GRANT_KEY, grantPayload())
    raw.readRecord = async (key: string) => {
      const record = await realRead(key)
      if (key !== GRANT_KEY || record === undefined) return record
      return { ...record, key: undefined, env: undefined }
    }
    await h.service.activateAccount('anthropic', rowId)
    const live = h.credentials.records.get(GRANT_KEY)!
    assert.equal((live.payload as Record<string, unknown>).accountId, 'acc-9', 'the activation wrote nothing')
    assert.equal((h.service as unknown as { oauthOwnerFor: (provider: string) => string | null }).oauthOwnerFor('anthropic'), rowId)
  } finally {
    raw.readRecord = realRead
    await h.close()
  }
})

test('a reconcile that captured its snapshot before the activation keeps the new claim', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  h.credentials.records.set(GRANT_KEY, { kind: 'api-key', key: 'sk-native' })
  await drainGrantChain(h, 'anthropic')
  const state = h.service as unknown as {
    activeAccounts: Map<string, string>
    foreignProjections: Set<string>
    warnings: string[]
  }
  const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
  row.valueMissing = false
  const park = parkGrantRead(h, GRANT_KEY)
  h.credentials.emitRecordUpdated(GRANT_KEY)
  try {
    await eventually(() => assert.equal(park.parked(), true))
    // The reconcile has read the native record and captured its generation.
    await h.service.activateAccount('anthropic', rowId)
    assert.equal(state.activeAccounts.get('anthropic'), rowId)
    // Drain the activation's own warnings so only the stale body's can appear.
    h.service.buildState()
    park.release()
    await drainGrantChain(h, 'anthropic')
    assert.equal(state.activeAccounts.get('anthropic'), rowId, 'the stale reconcile cleared the activation claim')
    assert.equal(state.foreignProjections.has('anthropic'), false, 'the stale reconcile marked the route foreign')
    assert.equal(row.valueMissing, false, 'the stale reconcile demoted the activated row')
    assert.equal(
      state.warnings.some(warning => /natively managed|not part of the account pool/.test(warning)),
      false,
      'the stale reconcile classified the freshly claimed route out-of-band',
    )
  } finally {
    park.release()
    park.restore()
    await h.close()
  }
})

// P1-A, second shape: the stale body would merely drop the owner map entry (a
// foreign grant with no matching row). Nothing it mutates may survive.

test('a reconcile whose stale branch would only drop the owner entry keeps the claim', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  h.credentials.records.set(GRANT_KEY, grantPayload({
    refresh: 'rt-foreign',
    access: 'at-foreign',
    accountId: 'acc-foreign',
  }))
  await drainGrantChain(h, 'anthropic')
  const state = h.service as unknown as {
    activeAccounts: Map<string, string>
    foreignProjections: Set<string>
    warnings: string[]
  }
  const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
  row.valueMissing = false
  const park = parkGrantRead(h, GRANT_KEY)
  h.credentials.emitRecordUpdated(GRANT_KEY)
  try {
    await eventually(() => assert.equal(park.parked(), true))
    await h.service.activateAccount('anthropic', rowId)
    assert.equal(state.activeAccounts.get('anthropic'), rowId)
    h.service.buildState()
    park.release()
    await drainGrantChain(h, 'anthropic')
    assert.equal(state.activeAccounts.get('anthropic'), rowId, 'the stale reconcile dropped the activation claim')
    assert.equal(state.foreignProjections.has('anthropic'), false, 'the stale reconcile marked the route foreign')
    assert.equal(row.valueMissing, false, 'the stale reconcile demoted the activated row')
    assert.equal(
      state.warnings.some(warning => /not part of the account pool|unrecognized payload/.test(warning)),
      false,
      'the stale reconcile classified the freshly claimed route out-of-band',
    )
  } finally {
    park.release()
    park.restore()
    await h.close()
  }
})

// MF1: the reconcile's row commit follows the staleness probe's own awaited
// record read, so the generation that probe observed is already stale when the
// commit runs. A claim that lands inside that read must leave the row pointing
// at the activation's projection instead of the rotation's generation.

test('a claim landing in the staleness probe keeps the activation generation on the row', async () => {
  const { h, rowId, grantRef } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
  // A rotation echo for this managed row: same account, a newer refresh token.
  h.credentials.records.set(GRANT_KEY, grantPayload({
    refresh: 'rt-echo-rotation',
    access: 'at-echo-rotation',
    accountId: 'acc-9',
    email: 'dev@example.com',
  }))
  const raw = h.credentials.raw
  const realRead = raw.readRecord.bind(raw)
  let releaseProbe: (() => void) | undefined
  const probeGate = new Promise<void>(resolve => { releaseProbe = resolve })
  let probeParked = false
  let grantReads = 0
  raw.readRecord = async (key: string) => {
    if (key !== GRANT_KEY) return realRead(key)
    grantReads += 1
    const snapshot = await realRead(key)
    // The second read of the echo key is `rotationStillCurrent`'s own probe —
    // the one whose answer the generation check above it already decided.
    if (grantReads === 2) {
      probeParked = true
      await probeGate
    }
    return snapshot
  }
  const realEmit = raw.emitRecordUpdated.bind(raw)
  h.credentials.emitRecordUpdated(GRANT_KEY)
  try {
    await eventually(() => assert.equal(probeParked, true))
    // The claim lands while the probe's read is still parked. The activation's
    // own projection write echoes in this fake store, and that fresher echo
    // would reconcile the row again and mask what the stale body did — so only
    // the pre-armed echo is allowed to run.
    raw.emitRecordUpdated = () => undefined
    await h.service.activateAccount('anthropic', rowId)
    raw.emitRecordUpdated = realEmit
    assert.equal((h.service as unknown as { activeAccounts: Map<string, string> }).activeAccounts.get('anthropic'), rowId)
    releaseProbe!()
    await drainGrantChain(h, 'anthropic')
    assert.equal(row.oauth!.grantRef, grantRef, 'the stale rotation repointed the row after the activation claimed it')
    assert.equal(
      (h.service as unknown as { activeAccounts: Map<string, string> }).activeAccounts.get('anthropic'),
      rowId,
      'the stale rotation cleared the activation claim',
    )
    assert.equal(h.credentials.records.has(grantRef), true, 'the stale rotation deleted the activation generation')
  } finally {
    releaseProbe?.()
    raw.readRecord = realRead
    raw.emitRecordUpdated = realEmit
    await h.close()
  }
})

// MF2: `syncBindingAfterProjectionChange` awaits into `syncBrokerBinding`, which
// re-reads its settings descriptor before writing. A claim landing in that read
// must keep the binding derived from the pre-claim classification out of the
// profile.

test('a binding sync whose claim lands before the settings write is not written', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    const record = h.store.provider('anthropic')!
    await h.service.addKey('anthropic', 'backup', 'sk-ant-backup')
    await h.service.activateAccount('anthropic', rowId)
    // Demotion hands the route back to the pool, then the profile loses its
    // reference: the sync below is a real bind write.
    await h.service.fallbackToKeys('anthropic')
    await drainGrantChain(h, 'anthropic')
    delete h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv
    const internals = h.service as unknown as {
      ownershipGenerations: Map<string, number>
      syncBindingAfterProjectionChange: (provider: string) => Promise<void>
    }
    const realDescribe = h.settings.describe.bind(h.settings)
    let describes = 0
    h.settings.describe = () => {
      describes += 1
      // The last point before `settings.mutate`: a claim lands here.
      if (describes === 2) {
        internals.ownershipGenerations.set('anthropic', (internals.ownershipGenerations.get('anthropic') ?? 0) + 1)
      }
      return realDescribe()
    }
    try {
      await internals.syncBindingAfterProjectionChange('anthropic')
    } finally {
      h.settings.describe = realDescribe
    }
    assert.equal(describes >= 2, true, 'the settings write was never attempted')
    assert.equal(
      h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv,
      undefined,
      'the binding derived from the superseded classification was written anyway',
    )
    assert.equal(record.takeoverPending === true, false)
  } finally {
    await h.close()
  }
})

// The pre-write check cannot see a rotation commit that lands inside the
// seam's compare-and-write await: the rotation writes its own record key and
// repoints the row, while the in-lock compare only reads the projection. A
// stale payload must not land as a success.

test('a rotation repointing the row inside the projection write refuses and restores', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
  const raw = h.credentials.raw
  const realModify = raw.modifyRecord.bind(raw)
  let releaseWrite: (() => void) | undefined
  const writeGate = new Promise<void>(resolve => { releaseWrite = resolve })
  let writeParked = false
  raw.modifyRecord = async (key: string, mutate: Parameters<typeof realModify>[1]) => {
    if (key === GRANT_KEY && !writeParked) {
      writeParked = true
      await writeGate
    }
    return realModify(key, mutate)
  }
  const activating = h.service.activateAccount('anthropic', rowId)
  try {
    await eventually(() => assert.equal(writeParked, true))
    // A rotation commits while the projection write is in flight.
    row.oauth!.grantRef = `${row.oauth!.grantRef}-rotated`
    releaseWrite!()
    await assert.rejects(
      () => activating,
      /could not be projected; activate the account again/,
      'the activation projected a generation the row had already superseded',
    )
    assert.equal(h.credentials.records.has(GRANT_KEY), false, 'the stale projection survived the compensation')
    assert.equal((h.service as unknown as { activeAccounts: Map<string, string> }).activeAccounts.has('anthropic'), false,
      'the refused activation kept its claim')
  } finally {
    releaseWrite?.()
    raw.modifyRecord = realModify
    await h.close()
  }
})

// Shutdown opens after the activation's write turn started but before its tail
// runs. No new turn may be appended there (`closeOnce` already captured the
// queue reference), so the tail must join that same reference before taking its
// snapshot, and it must say that the binding could not converge.

test('an activation whose shutdown lands mid-turn waits for the queue and reports the unbinding', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    const record = h.store.provider('anthropic')!
    // A broker-bound demoted profile: the activation's tail has real work to do.
    await h.service.addKey('anthropic', 'backup', 'sk-ant-backup')
    await h.service.activateAccount('anthropic', rowId)
    await drainGrantChain(h, 'anthropic')
    h.credentials.records.set(GRANT_KEY, { kind: 'api-key', key: 'sk-native-takeover', env: { NATIVE: '1' } })
    ;(h.service as unknown as { foreignProjections: Set<string> }).foreignProjections.add('anthropic')
    h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv = record.brokerRef
    const internals = h.service as unknown as {
      run: <T>(operation: () => Promise<T>) => Promise<T>
    }
    const raw = h.credentials.raw
    const realModify = raw.modifyRecord.bind(raw)
    let releaseWrite: (() => void) | undefined
    const writeGate = new Promise<void>(resolve => { releaseWrite = resolve })
    let writeParked = false
    raw.modifyRecord = async (key: string, mutate: Parameters<typeof realModify>[1]) => {
      if (key === GRANT_KEY && !writeParked) {
        writeParked = true
        await writeGate
      }
      return realModify(key, mutate)
    }
    // A mutation submitted behind the activation's write turn, parked INSIDE its
    // turn: on the pre-fix shape the activation's snapshot would be built while
    // this is still mutating, i.e. beside the queue, not after it.
    let releaseMutation: (() => void) | undefined
    const mutationGate = new Promise<void>(resolve => { releaseMutation = resolve })
    let mutationStarted = false
    let mutationDone = false
    const activating = h.service.activateAccount('anthropic', rowId)
    let settled = false
    void activating.then(() => { settled = true }, () => { settled = true })
    let mutating: Promise<void> | undefined
    let closing: Promise<void> | undefined
    try {
      // The activation's turn must be IN the queue before the extra mutation is
      // submitted, or the mutation would run first and block the activation.
      await eventually(() => assert.equal(writeParked, true))
      mutating = internals.run(async () => {
        mutationStarted = true
        await mutationGate
        mutationDone = true
      })
      closing = h.service.close()
      releaseWrite!()
      await new Promise(resolve => setTimeout(resolve, 60))
      await eventually(() => assert.equal(mutationStarted, true))
      await new Promise(resolve => setTimeout(resolve, 40))
      // The mutation is mid-turn and its flush has not run; a snapshot taken
      // now would be a read beside the queue.
      assert.equal(mutationDone, false)
      assert.equal(settled, false, 'the activation built its snapshot beside the queue')
      releaseMutation!()
      const view = await activating
      // The snapshot came after the queued turn settled, and it names the
      // binding that could not converge during shutdown.
      assert.equal(settled, true)
      assert.equal(
        view.warnings.some(warning =>
          warning === 'The pi-ai credential reference for anthropic was not updated (Keys Manager is shutting down). Requests may use a different credential source until this is repaired.'),
        true,
        'the activation reported success for a route whose binding never converged',
      )
      assert.equal(h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv, record.brokerRef,
        'the binding was written during shutdown, so the refusal is not under test')
    } finally {
      releaseWrite?.()
      releaseMutation?.()
      raw.modifyRecord = realModify
      await mutating?.catch(() => undefined)
      await activating.catch(() => undefined)
      await closing?.catch(() => undefined)
    }
  } finally {
    await h.close()
  }
})

// The shutdown warning comes from the last-point guard itself, which is reached
// only once the route genuinely needs a write. A refusal that has its own
// reason upstream (a value Keys Manager did not write) must keep it, and a
// route that needs nothing must stay silent.

test('a shutdown-era binding refusal keeps its own reason instead of blaming shutdown', async () => {
  const { h } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    const record = h.store.provider('anthropic')!
    const internals = h.service as unknown as {
      closing: boolean
      syncBrokerBinding: (provider: string, options?: Record<string, unknown>) => Promise<boolean>
    }
    await h.service.addKey('anthropic', 'backup', 'sk-ant-backup')
    // The pool serves the route, and the profile carries a value Keys Manager
    // did not write: the sync declines it before the shutdown guard.
    await h.service.fallbackToKeys('anthropic')
    await drainGrantChain(h, 'anthropic')
    h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv = 'HAND_EDITED_BY_USER'
    internals.closing = true
    try {
      const converged = await internals.syncBrokerBinding('anthropic')
      assert.equal(converged, false)
      const warnings = h.service.getState().warnings
      assert.equal(
        warnings.some(warning => warning.includes('shutting down')),
        false,
        'a preserved-user-setting refusal was blamed on shutdown',
      )
      assert.equal(h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv, 'HAND_EDITED_BY_USER')
    } finally {
      internals.closing = false
    }
    assert.equal(record.brokerRef.length > 0, true)
  } finally {
    await h.close()
  }
})

// The compensation replaces what the route serves, so a reconciler that
// captured the generation before it must not commit its stale claim. Without
// the bump its `ownershipSuperseded` check still passes and it re-claims the
// account the compensation just unseated.

// The compensation replaces what the route serves, so it must invalidate every
// reconciler that captured the earlier generation: those bodies read a world it
// undoes and would commit a claim for the activation it just unseated. `ours`
// changes nothing, so it deliberately does not bump.

// The restore decides the generation INSIDE the seam's per-key lock: a claim
// that lands between the compensation's entry and that callback owns the route,
// so the baseline must not be written over its projection.
test('a claim landing inside the restore lock leaves the newer owner and its projection alone', async () => {
  const { h, rowId: rowA } = await harnessWithSeededAccount({
    accountId: 'acc-a',
    email: 'a@example.com',
    refresh: 'rt-a',
  })
  const b = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-b', email: 'b@example.com', refresh: 'rt-b' })
  const c = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-c', email: 'c@example.com', refresh: 'rt-c' })
  const internals = h.service as unknown as {
    oauthOwnerFor: (provider: string) => string | null
    activeAccounts: Map<string, string>
    ownershipGenerations: Map<string, number>
    restoreActivationProjection: (
      records: unknown,
      provider: string,
      prepared: unknown,
      generation: number,
    ) => Promise<string>
  }
  const raw = h.credentials.raw
  const realFlush = h.store.flush.bind(h.store)
  const realEmit = raw.emitRecordUpdated.bind(raw)
  let armedFlush = false
  h.store.flush = async () => {
    if (armedFlush) {
      armedFlush = false
      throw new Error('state file could not be written')
    }
    return realFlush()
  }
  const realRestore = internals.restoreActivationProjection.bind(h.service)
  // The payload this activation will project, for the content assertion.
  const rowAEntity = h.store.provider('anthropic')!.keys.find(key => key.id === rowA)!
  const activationPayload = h.credentials.records.get(rowAEntity.oauth!.grantRef)!.payload
  try {
    await h.service.activateAccount('anthropic', b.rowId)
    await drainGrantChain(h, 'anthropic')
    assert.equal(internals.oauthOwnerFor('anthropic'), b.rowId)
    raw.emitRecordUpdated = () => undefined
    // A newer account claims the route after the compensation's entry check and
    // before its locked callback runs.
    internals.restoreActivationProjection = async (records, provider, prepared, generation) => {
      internals.activeAccounts.set('anthropic', c.rowId)
      internals.ownershipGenerations.set('anthropic', (internals.ownershipGenerations.get('anthropic') ?? 0) + 1)
      return realRestore(records, provider, prepared, generation)
    }
    armedFlush = true
    await h.service.activateAccount('anthropic', rowA).catch(() => undefined)
  } finally {
    internals.restoreActivationProjection = realRestore
    raw.emitRecordUpdated = realEmit
    h.store.flush = realFlush
  }
  try {
    // The newer claim still owns the route, and the projection still carries the
    // activation's payload: the baseline was not written over it.
    assert.equal(internals.oauthOwnerFor('anthropic'), c.rowId, 'the undo re-classified a route a newer claim owns')
    assert.deepEqual(
      h.credentials.records.get(GRANT_KEY)?.payload,
      activationPayload,
      'the baseline was written over a projection a newer claim owns',
    )
  } finally {
    await h.close()
  }
})

test('the compensation invalidates the generation a stale reconciler captured', async () => {
  const { h, rowId: rowA } = await harnessWithSeededAccount({
    accountId: 'acc-a',
    email: 'a@example.com',
    refresh: 'rt-a',
  })
  const b = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-b', email: 'b@example.com', refresh: 'rt-b' })
  const internals = h.service as unknown as {
    oauthOwnerFor: (provider: string) => string | null
    ownershipGenerations: Map<string, number>
    ownershipSuperseded: (provider: string, generation: number) => boolean
    claimProjectionOwner: (provider: string, accountId: string) => void
    prepareActivation: (provider: string, row: KeyRecord, records: unknown) => Promise<unknown>
    compensateActivationFlush: (
      provider: string,
      accountId: string,
      prepared: unknown,
      undo: unknown,
      records: unknown,
    ) => Promise<void>
  }
  const raw = h.credentials.raw
  const realModify = raw.modifyRecord.bind(raw)
  const realEmit = raw.emitRecordUpdated.bind(raw)
  try {
    // B serves the route, so its projection is the activation's baseline.
    await h.service.activateAccount('anthropic', b.rowId)
    await drainGrantChain(h, 'anthropic')
    assert.equal(internals.oauthOwnerFor('anthropic'), b.rowId)
    // The seam's echo would claim B and bump the generation by itself, which
    // would hide whether the compensation invalidates a stale capture. The
    // subscription is optional downstream, so only the compensation's bump is
    // observable in this shape.
    raw.emitRecordUpdated = () => undefined
    const rowAEntity = h.store.provider('anthropic')!.keys.find(key => key.id === rowA)!
    // What a fresh activation would have captured before it wrote.
    const prepared = await internals.prepareActivation('anthropic', rowAEntity, raw)
    // Replay the failed activation's own effects: A's projection, its claim.
    // Exactly the payload the activation prepared: the restore's compare is the
    // record's own payload, not a reconstruction.
    await realModify(GRANT_KEY, async () => ({ kind: 'grant', payload: structuredClone((prepared as { payload: unknown }).payload) }))
    internals.claimProjectionOwner('anthropic', rowA)
    const undo = { valueMissing: false, cooldownUntil: 0, generation: internals.ownershipGenerations.get('anthropic') ?? 0 }
    // A reconciler capturing here would read A's projection and commit against
    // this generation; the compensation is what must invalidate it.
    const captured = internals.ownershipGenerations.get('anthropic') ?? 0
    await internals.compensateActivationFlush('anthropic', rowA, prepared, undo, raw)
    // Outcome: B's captured baseline serves again, with its owner.
    const live = h.credentials.records.get(GRANT_KEY)!
    assert.equal((live.payload as Record<string, unknown>).accountId, 'acc-b', 'B is not serving again')
    assert.equal(internals.oauthOwnerFor('anthropic'), b.rowId, 'the restored baseline has no owner')
    // And the stale capture no longer describes the route.
    assert.equal(
      internals.ownershipSuperseded('anthropic', captured),
      true,
      'a reconciler that captured the pre-compensation generation would still commit',
    )
  } finally {
    raw.emitRecordUpdated = realEmit
    raw.modifyRecord = realModify
    await h.close()
  }
})

// The projection turn commits and flushes before the binding/snapshot turn runs,
// so a failure of that SECOND turn must not be reported as a failed activation:
// the account already serves, and a caller would retry an activation that landed.

test('a failed post-commit snapshot turn does not fail an activation that already landed', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const internals = h.service as unknown as { oauthOwnerFor: (provider: string) => string | null }
  const realFlush = h.store.flush.bind(h.store)
  try {
    // The first turn's flush succeeds; the post-commit turn's does not.
    let flushes = 0
    h.store.flush = async () => {
      flushes += 1
      if (flushes === 2) throw new Error('state file could not be written')
      return realFlush()
    }
    const view = await h.service.activateAccount('anthropic', rowId)
    assert.equal(flushes, 2, 'the second turn did not reach its flush')
    // The activation is durable and serving, and the returned state says so
    // while naming the part that did not persist.
    assert.equal(internals.oauthOwnerFor('anthropic'), rowId)
    assert.ok(h.credentials.records.get(GRANT_KEY), 'the committed projection is gone')
    assert.equal(
      view.warnings.some(warning =>
        warning.includes('anthropic') && warning.includes('could not be persisted')),
      true,
      'a post-commit flush failure was not reported in the returned state',
    )
    assert.equal(view.warnings.some(warning => /shutting down/i.test(warning)), false)
    // One failure, one warning: the queued copy must not surface again.
    assert.equal(
      h.service.getState().warnings.some(warning => warning.includes('could not be persisted')),
      false,
      'the same post-commit failure was returned twice',
    )
  } finally {
    h.store.flush = realFlush
    await h.close()
  }
})

test('a failed post-commit body still fails the activation', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const internals = h.service as unknown as {
    syncBrokerBinding: (provider: string, options?: Record<string, unknown>) => Promise<boolean>
  }
  const realSync = internals.syncBrokerBinding.bind(h.service)
  try {
    // The body of the post-commit turn fails before the snapshot exists, so
    // there is no state to report and the failure must propagate.
    internals.syncBrokerBinding = async () => { throw new Error('snapshot unavailable') }
    await assert.rejects(
      () => h.service.activateAccount('anthropic', rowId),
      /snapshot unavailable/,
      'a post-commit body failure was swallowed',
    )
  } finally {
    internals.syncBrokerBinding = realSync
    await h.close()
  }
})

// The unbind direction is the one an activation takes (the OAuth projection
// serves, so the pool is not the source): a value Keys Manager did not write
// must decline there too, and a shutdown whose guard was never reached must not
// be blamed for it.
test('an unbind refusal over a value Keys Manager did not write keeps its silence', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    const record = h.store.provider('anthropic')!
    await h.service.activateAccount('anthropic', rowId)
    await drainGrantChain(h, 'anthropic')
    // `desired` is `undefined` now (the projection serves); the profile carries a
    // value the user wrote, so the preserved branch declines before the guard.
    h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv = 'HAND_EDITED_BY_USER'
    const internals = h.service as unknown as {
      closing: boolean
      syncBrokerBinding: (provider: string, options?: Record<string, unknown>) => Promise<boolean>
    }
    internals.closing = true
    try {
      assert.equal(await internals.syncBrokerBinding('anthropic'), false)
      assert.equal(
        h.service.getState().warnings.some(warning => warning.includes('shutting down')),
        false,
        'an unbind refusal for a user-written value was blamed on shutdown',
      )
      assert.equal(h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv, 'HAND_EDITED_BY_USER')
    } finally {
      internals.closing = false
    }
    assert.equal(record.brokerRef.length > 0, true)
  } finally {
    await h.close()
  }
})

test('a converged binding stays silent during shutdown', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    // Activated and already unbound: the sync has nothing to write.
    await h.service.activateAccount('anthropic', rowId)
    await drainGrantChain(h, 'anthropic')
    const internals = h.service as unknown as {
      closing: boolean
      syncBrokerBinding: (provider: string, options?: Record<string, unknown>) => Promise<boolean>
    }
    internals.closing = true
    try {
      assert.equal(await internals.syncBrokerBinding('anthropic'), true)
      assert.equal(
        h.service.getState().warnings.some(warning => warning.includes('shutting down')),
        false,
        'a converged route warned about a binding it never needed',
      )
    } finally {
      internals.closing = false
    }
  } finally {
    await h.close()
  }
})

// P1 (queue-owned compensation): `run` releases the queue before its
// rejection reaches the caller, so a bare compensation raced whatever mutation
// came next — that mutation flushed the pre-compensation row, and the restore
// landing afterwards never reached disk. As its own turn, a later mutation
// observes the restored row and the turn's flush makes the undo durable.

test('a failed activation compensates under the queue so a later mutation sees the restored row', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
  const internals = h.service as unknown as {
    run: <T>(operation: () => Promise<T>) => Promise<T>
  }
  const raw = h.credentials.raw
  const realDelete = raw.deleteRecord.bind(raw)
  let releaseDelete: (() => void) | undefined
  const deleteGate = new Promise<void>(resolve => { releaseDelete = resolve })
  let deleteParked = false
  raw.deleteRecord = async (key: string) => {
    if (key === GRANT_KEY && !deleteParked) {
      deleteParked = true
      await deleteGate
    }
    return realDelete(key)
  }
  // The compensation's seam I/O is where a later mutation used to squeeze in.
  h.credentials.records.delete(GRANT_KEY)
  row.valueMissing = true
  row.cooldownUntil = 3_300
  const realFlush = h.store.flush.bind(h.store)
  let armed = true
  h.store.flush = async () => {
    if (armed) {
      armed = false
      throw new Error('state file could not be written')
    }
    return realFlush()
  }
  let seen: { valueMissing: boolean; cooldownUntil: number } | undefined
  const activating = h.service.activateAccount('anthropic', rowId).catch(() => undefined)
  try {
    await eventually(() => assert.equal(deleteParked, true))
    const probe = internals.run(async () => { seen = { valueMissing: row.valueMissing, cooldownUntil: row.cooldownUntil } })
    releaseDelete!()
    await activating
    await probe
    assert.deepEqual(seen, { valueMissing: true, cooldownUntil: 3_300 },
      'a mutation queued behind the failed activation saw the pre-compensation row')
    const persisted = JSON.parse(await readFile(join(h.dir, 'state.json'), 'utf8')) as any
    const restored = persisted.providers.anthropic.keys.find((key: any) => key.id === rowId)
    assert.equal(restored.valueMissing, true, 'the compensation was not durable')
    assert.equal(restored.cooldownUntil, 3_300, 'the compensation was not durable')
  } finally {
    releaseDelete?.()
    await activating.catch(() => {})
    raw.deleteRecord = realDelete
    h.store.flush = realFlush
    await h.close()
  }
})

// The compensation runs inside the failing turn's window, so a mutation
// submitted while the flush was pending cannot run before it. A removal of the
// activated account used to delete the half-committed projection first, leaving
// the compensation to conclude "gone" and the captured baseline unrestorable.

test('a removal queued behind a failed activation cannot outrun its compensation', async () => {
  const { h, rowId: rowA } = await harnessWithSeededAccount({
    accountId: 'acc-a',
    email: 'a@example.com',
    refresh: 'rt-a',
  })
  const b = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-b', email: 'b@example.com', refresh: 'rt-b' })
  const internals = h.service as unknown as {
    oauthOwnerFor: (provider: string) => string | null
  }
  try {
    // B is the route's owner and its projection is the activation's baseline.
    await h.service.activateAccount('anthropic', b.rowId)
    await drainGrantChain(h, 'anthropic')
    assert.equal(internals.oauthOwnerFor('anthropic'), b.rowId)
    const raw = h.credentials.raw
    const realModify = raw.modifyRecord.bind(raw)
    let releaseWrite: (() => void) | undefined
    const writeGate = new Promise<void>(resolve => { releaseWrite = resolve })
    let writeParked = false
    raw.modifyRecord = async (key: string, mutate: Parameters<typeof realModify>[1]) => {
      if (key === GRANT_KEY && !writeParked) {
        writeParked = true
        await writeGate
      }
      return realModify(key, mutate)
    }
    // The activation's own flush is the one that fails.
    const realFlush = h.store.flush.bind(h.store)
    let armed = true
    h.store.flush = async () => {
      if (armed) {
        armed = false
        throw new Error('state file could not be written')
      }
      return realFlush()
    }
    let rejection: unknown
    const activating = h.service.activateAccount('anthropic', rowA).catch((error: unknown) => { rejection = error })
    let removing: Promise<unknown> | undefined
    try {
      await eventually(() => assert.equal(writeParked, true))
      // Queued while the activation's turn is still writing, i.e. before its
      // flush failure is known: it removes A, whose projection is the
      // half-committed one.
      removing = h.service.removeAccount('anthropic', rowA)
      releaseWrite!()
      await activating
      await removing
    } finally {
      releaseWrite?.()
      await activating.catch(() => {})
      await removing?.catch(() => {})
      raw.modifyRecord = realModify
      h.store.flush = realFlush
    }
    assert.match(String(rejection), /state file could not be written/)
    const live = h.credentials.records.get(GRANT_KEY)
    assert.ok(live, 'the removal destroyed the baseline the compensation had to restore')
    assert.equal((live.payload as Record<string, unknown>).accountId, 'acc-b', 'B is not serving again')
    assert.equal(internals.oauthOwnerFor('anthropic'), b.rowId, 'the restored projection has no owner')
  } finally {
    await h.close()
  }
})

// P2 (queue-owned snapshot): `buildState` prunes and drains, so taking it
// outside the queue let a mutation enter, mutate and be mid-flush while the
// activation's view was built — exposing state that was not durable yet.

test('an activation snapshot never exposes a mutation that has not flushed', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    const record = h.store.provider('anthropic')!
    await h.service.activateAccount('anthropic', rowId)
    await drainGrantChain(h, 'anthropic')
    // A broker-bound demoted shape: re-activating must strip the reference.
    h.credentials.records.set(GRANT_KEY, { kind: 'api-key', key: 'sk-native-takeover', env: { NATIVE: '1' } })
    ;(h.service as unknown as { foreignProjections: Set<string> }).foreignProjections.add('anthropic')
    h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv = record.brokerRef
    const realMutate = h.settings.mutate.bind(h.settings)
    let releaseBind: (() => void) | undefined
    const bindGate = new Promise<void>(resolve => { releaseBind = resolve })
    let bindParked = false
    h.settings.mutate = async (...args: Parameters<typeof realMutate>) => {
      if (!bindParked) {
        bindParked = true
        await bindGate
        throw new Error('settings are read-only')
      }
      return realMutate(...args)
    }
    const activating = h.service.activateAccount('anthropic', rowId)
    let added: Record<string, unknown> | undefined
    try {
      await eventually(() => assert.equal(bindParked, true))
      // A mutation submitted while the post-write turn is still working.
      const adding = h.service.addKey('anthropic', 'added', 'sk-added').then(view => { added = view as unknown as Record<string, unknown> })
      await new Promise(resolve => setTimeout(resolve, 20))
      releaseBind!()
      const view = await activating
      const keys = view.providers.find(provider => provider.provider === 'anthropic')!.keys
      assert.equal(keys.some(key => key.alias === 'added'), false,
        'the activation snapshot exposed a mutation that had not flushed')
      assert.equal(
        view.warnings.some(warning => /pi-ai credential reference|broker binding/i.test(warning)),
        true,
        'the refused binding was missing from the returned state',
      )
      await adding
      assert.ok(added)
    } finally {
      releaseBind?.()
      await activating.catch(() => {})
      h.settings.mutate = realMutate
    }
  } finally {
    await h.close()
  }
})

// P2-A: the returned view must carry the binding attempt's warning. Building it
// inside the queue turn drained the snapshot first, so a refused binding
// reported a clean activation while requests kept using the key pool.

test('a refused binding during activation is reported in the returned state', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    await h.service.addKey('anthropic', 'backup', 'sk-ant-backup')
    const record = h.store.provider('anthropic')!
    await h.service.activateAccount('anthropic', rowId)
    await drainGrantChain(h, 'anthropic')
    // The demoted state a broker-bound route is left in, written directly so no
    // binding pass can re-derive it first.
    const foreign: FakeCredentialRecord = {
      kind: 'api-key',
      key: 'sk-native-takeover',
      env: { NATIVE: '1' },
    }
    h.credentials.records.set(GRANT_KEY, foreign)
    const internalsOwner = h.service as unknown as { foreignProjections: Set<string> }
    internalsOwner.foreignProjections.add('anthropic')
    h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv = record.brokerRef
    h.settings.mutate = async () => { throw new Error('settings are read-only') }
    const view = await h.service.activateAccount('anthropic', rowId)
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv, record.brokerRef,
      'the binding was written, so the refusal is not under test')
    assert.equal(
      view.warnings.some(warning => /pi-ai credential reference|broker binding/i.test(warning)),
      true,
      'the refused binding was missing from the returned state, so the activation read as a clean success',
    )
  } finally {
    await h.close()
  }
})

// P2-B: the row rollback belongs to the outcomes that changed what serves the
// route. When the activation keeps serving (`ours`), its row must keep the live
// state instead of re-rendering as missing/cooling.

test('a flush failure that keeps the projection keeps the row live', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
  const internals = h.service as unknown as {
    activationProjectionProof: (records: unknown, provider: string, written: string) => Promise<string>
  }
  // A previously demoted account, re-activated, whose flush then fails while
  // the proof cannot establish anything.
  row.valueMissing = true
  row.cooldownUntil = Date.now() + 60_000
  h.credentials.records.delete(GRANT_KEY)
  const realProof = internals.activationProjectionProof.bind(h.service)
  internals.activationProjectionProof = async () => 'unknown'
  try {
    await chmod(h.dir, 0o500)
    try {
      await assert.rejects(() => h.service.activateAccount('anthropic', rowId), /EACCES|permission denied|EPERM/)
    } finally {
      await chmod(h.dir, 0o700)
    }
    assert.equal(row.valueMissing, false, 'a serving account was rolled back to its demoted state')
    assert.equal(row.cooldownUntil, 0, 'a serving account was rolled back to its cooling window')
  } finally {
    internals.activationProjectionProof = realProof
    await chmod(h.dir, 0o700).catch(() => undefined)
    await h.close()
  }
})

// Compensation wave: restoring the projection is only half the undo — the
// route's owner classification must match the record that ends up serving it,
// or requests pick the pool while a grant serves and failures attribute to the
// wrong account.

test('a rejected flush restores a managed baseline to its previous owner', async () => {
  const { h, rowId: rowA } = await harnessWithSeededAccount({
    accountId: 'acc-a',
    email: 'a@example.com',
    refresh: 'rt-a',
  })
  const b = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-b', email: 'b@example.com', refresh: 'rt-b' })
  const internals = h.service as unknown as {
    activeAccounts: Map<string, string>
    foreignProjections: Set<string>
    oauthOwnerFor: (provider: string) => string | null
  }
  try {
    await h.service.activateAccount('anthropic', b.rowId)
    await drainGrantChain(h, 'anthropic')
    assert.equal(internals.oauthOwnerFor('anthropic'), b.rowId)
    // No reconciliation may repair the classification: the seam's echo is what
    // would hide a compensation that forgot it (and the optional subscription
    // is not guaranteed at all).
    const raw = h.credentials.raw
    const realEmit = raw.emitRecordUpdated.bind(raw)
    raw.emitRecordUpdated = () => undefined
    try {
      await chmod(h.dir, 0o500)
      try {
        await assert.rejects(() => h.service.activateAccount('anthropic', rowA), /EACCES|permission denied|EPERM/)
      } finally {
        await chmod(h.dir, 0o700)
      }
    } finally {
      raw.emitRecordUpdated = realEmit
    }
    const live = h.credentials.records.get(GRANT_KEY)!
    assert.equal((live.payload as Record<string, unknown>).accountId, 'acc-b', 'the baseline record was not restored')
    assert.equal(internals.oauthOwnerFor('anthropic'), b.rowId, 'the route lost its previous owner after the compensation')
    assert.equal(internals.foreignProjections.has('anthropic'), false)
  } finally {
    await chmod(h.dir, 0o700).catch(() => undefined)
    await h.close()
  }
})

test('a rejected flush classifies a restored native projection as foreign', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const internals = h.service as unknown as {
    activeAccounts: Map<string, string>
    foreignProjections: Set<string>
  }
  h.credentials.records.set(GRANT_KEY, { kind: 'api-key', key: 'sk-native-before', env: { REGION: 'eu' } })
  const raw = h.credentials.raw
  const realEmit = raw.emitRecordUpdated.bind(raw)
  try {
    raw.emitRecordUpdated = () => undefined
    await chmod(h.dir, 0o500)
    try {
      await assert.rejects(() => h.service.activateAccount('anthropic', rowId), /EACCES|permission denied|EPERM/)
    } finally {
      await chmod(h.dir, 0o700)
    }
    raw.emitRecordUpdated = realEmit
    assert.equal(internals.foreignProjections.has('anthropic'), true, 'a restored native record left the route pool-served')
    assert.equal(internals.activeAccounts.has('anthropic'), false, 'the activation claim survived against a native baseline')
  } finally {
    raw.emitRecordUpdated = realEmit
    await chmod(h.dir, 0o700).catch(() => undefined)
    await h.close()
  }
})

test('a flush failure whose proof is unknown keeps the activation claim', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const internals = h.service as unknown as {
    activeAccounts: Map<string, string>
    ownershipGenerations: Map<string, number>
    activationProjectionProof: (records: unknown, provider: string, written: string) => Promise<string>
  }
  h.credentials.records.delete(GRANT_KEY)
  const realProof = internals.activationProjectionProof.bind(h.service)
  // A store failure proves nothing, so it is never permission to delete.
  const generationBefore = internals.ownershipGenerations.get('anthropic') ?? 0
  internals.activationProjectionProof = async () => 'unknown'
  try {
    await chmod(h.dir, 0o500)
    try {
      await assert.rejects(() => h.service.activateAccount('anthropic', rowId), /EACCES|permission denied|EPERM/)
    } finally {
      await chmod(h.dir, 0o700)
    }
    assert.equal(h.credentials.records.has(GRANT_KEY), true, 'an unproven projection was deleted')
    assert.equal(internals.activeAccounts.get('anthropic'), rowId, 'the live activation projection lost its claim')
    // `ours` changes nothing about what serves the route, so it must not
    // invalidate reconcilers that captured the activation's own generation.
    assert.equal(
      internals.ownershipGenerations.get('anthropic'),
      generationBefore + 1,
      'the `ours` outcome bumped a generation that still describes reality',
    )
  } finally {
    internals.activationProjectionProof = realProof
    await chmod(h.dir, 0o700).catch(() => undefined)
    await h.close()
  }
})

test('a flush failure whose restore throws keeps the activation claim', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const internals = h.service as unknown as { activeAccounts: Map<string, string> }
  h.credentials.records.set(GRANT_KEY, { kind: 'api-key', key: 'sk-native-before', env: { REGION: 'eu' } })
  const raw = h.credentials.raw
  const realModify = raw.modifyRecord.bind(raw)
  let grantWrites = 0
  raw.modifyRecord = async (key: string, mutate: Parameters<typeof realModify>[1]) => {
    // The first write is the activation's projection; the second is the
    // compensation's restore, which the seam refuses.
    if (key === GRANT_KEY && ++grantWrites === 2) throw new Error('credential store locked')
    return realModify(key, mutate)
  }
  try {
    await chmod(h.dir, 0o500)
    try {
      await assert.rejects(() => h.service.activateAccount('anthropic', rowId), /EACCES|permission denied|EPERM/)
    } finally {
      await chmod(h.dir, 0o700)
    }
    assert.equal(internals.activeAccounts.get('anthropic'), rowId, 'a failed restore dropped the claim on a live projection')
  } finally {
    raw.modifyRecord = realModify
    await chmod(h.dir, 0o700).catch(() => undefined)
    await h.close()
  }
})

// Guard, not a fix proof: on the pre-fix head the claim was deleted and the
// delete authority proved a match, so every assertion here already held. It
// pins the absent-baseline outcome against the classification rewrite above
// (a `gone` route must not keep an owner or a foreign marker).

test('a rejected flush over an absent baseline leaves the route pool-served', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const internals = h.service as unknown as {
    activeAccounts: Map<string, string>
    foreignProjections: Set<string>
    ownershipGenerations: Map<string, number>
  }
  const raw = h.credentials.raw
  const realEmit = raw.emitRecordUpdated.bind(raw)
  h.credentials.records.delete(GRANT_KEY)
  // Only the claim and the compensation may move the generation here.
  raw.emitRecordUpdated = () => undefined
  const generationBefore = internals.ownershipGenerations.get('anthropic') ?? 0
  try {
    await chmod(h.dir, 0o500)
    try {
      await assert.rejects(() => h.service.activateAccount('anthropic', rowId), /EACCES|permission denied|EPERM/)
    } finally {
      await chmod(h.dir, 0o700)
      raw.emitRecordUpdated = realEmit
    }
    assert.equal(h.credentials.records.has(GRANT_KEY), false, 'the activation projection survived the compensation')
    assert.equal(internals.activeAccounts.has('anthropic'), false, 'a gone projection left an owner claim behind')
    assert.equal(internals.foreignProjections.has('anthropic'), false, 'a gone projection was classified foreign')
    assert.equal(
      internals.ownershipGenerations.get('anthropic'),
      generationBefore + 2,
      'the `gone` outcome did not invalidate reconcilers that captured the earlier generation',
    )
  } finally {
    await chmod(h.dir, 0o700).catch(() => undefined)
    await h.close()
  }
})

// F2: a present grant no row owns is foreign by the same rule the reconciler
// applies. Classifying it `none` would call the route pool-served while the
// restored record serves.

test('a restored grant baseline no row owns is classified foreign', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const internals = h.service as unknown as {
    activeAccounts: Map<string, string>
    foreignProjections: Set<string>
  }
  // A grant this pool does not own, as a foreign sign-in would leave it.
  h.credentials.records.set(GRANT_KEY, {
    kind: 'grant',
    payload: {
      type: 'oauth',
      refresh: 'rt-unowned',
      access: 'at-unowned',
      expires: 1_800_000_000_000,
      accountId: 'acc-unowned',
    },
  })
  const raw = h.credentials.raw
  const realEmit = raw.emitRecordUpdated.bind(raw)
  try {
    raw.emitRecordUpdated = () => undefined
    await chmod(h.dir, 0o500)
    try {
      await assert.rejects(() => h.service.activateAccount('anthropic', rowId), /EACCES|permission denied|EPERM/)
    } finally {
      await chmod(h.dir, 0o700)
    }
    raw.emitRecordUpdated = realEmit
    assert.equal(h.credentials.records.get(GRANT_KEY)?.kind, 'grant')
    assert.equal(internals.foreignProjections.has('anthropic'), true,
      'an unowned grant baseline left the route reading as pool-served')
    assert.equal(internals.activeAccounts.has('anthropic'), false)
  } finally {
    raw.emitRecordUpdated = realEmit
    await chmod(h.dir, 0o700).catch(() => undefined)
    await h.close()
  }
})

// F1: the classification decides after the compensation's own I/O. A claim
// that lands inside it already settled what serves the route, so its
// classification must survive the undo untouched.

test('a claim landing inside the compensation keeps its own classification', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const other = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-other', email: 'other@example.com', refresh: 'rt-other' })
  const internals = h.service as unknown as {
    activeAccounts: Map<string, string>
    foreignProjections: Set<string>
    ownershipGenerations: Map<string, number>
  }
  h.credentials.records.delete(GRANT_KEY)
  const raw = h.credentials.raw
  const realEmit = raw.emitRecordUpdated.bind(raw)
  const realDelete = raw.deleteRecord.bind(raw)
  raw.emitRecordUpdated = () => undefined
  raw.deleteRecord = async (key: string) => {
    await realDelete(key)
    // A newer claim lands while the compensation's own delete is in flight.
    internals.activeAccounts.set('anthropic', other.rowId)
    internals.foreignProjections.delete('anthropic')
    internals.ownershipGenerations.set('anthropic', (internals.ownershipGenerations.get('anthropic') ?? 0) + 1)
  }
  try {
    await chmod(h.dir, 0o500)
    try {
      await assert.rejects(() => h.service.activateAccount('anthropic', rowId), /EACCES|permission denied|EPERM/)
    } finally {
      await chmod(h.dir, 0o700)
    }
    assert.equal(internals.activeAccounts.get('anthropic'), other.rowId,
      'the compensation overwrote a claim that landed after its own await')
    assert.equal(internals.foreignProjections.has('anthropic'), false,
      'the compensation marked a route another owner had just claimed')
  } finally {
    raw.emitRecordUpdated = realEmit
    raw.deleteRecord = realDelete
    await chmod(h.dir, 0o700).catch(() => undefined)
    await h.close()
  }
})

// F3: our own demotion can remove the projection during the compensation window
// without superseding the claim. The proof must answer "absent" there, not
// "differs": folding the two together marked the serviceless route foreign,
// which makes `keyPoolServes` false and leaves no usable credential.

test('a projection removed during the compensation leaves the route pool-served', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const internals = h.service as unknown as {
    activeAccounts: Map<string, string>
    foreignProjections: Set<string>
  }
  const raw = h.credentials.raw
  const realEmit = raw.emitRecordUpdated.bind(raw)
  const realModify = raw.modifyRecord.bind(raw)
  let grantWrites = 0
  raw.emitRecordUpdated = () => undefined
  raw.modifyRecord = async (key: string, mutate: Parameters<typeof realModify>[1]) => {
    // Call #1 is the activation's projection; call #2 is the compensation's
    // proof, and by then our own demotion has already removed the record.
    if (key === GRANT_KEY && ++grantWrites === 2) h.credentials.records.delete(GRANT_KEY)
    return realModify(key, mutate)
  }
  h.credentials.records.delete(GRANT_KEY)
  try {
    await chmod(h.dir, 0o500)
    try {
      await assert.rejects(() => h.service.activateAccount('anthropic', rowId), /EACCES|permission denied|EPERM/)
    } finally {
      await chmod(h.dir, 0o700)
    }
    assert.equal(h.credentials.records.has(GRANT_KEY), false)
    assert.equal(internals.foreignProjections.has('anthropic'), false,
      'a record nobody serves marked the route foreign, so no credential can serve it')
    assert.equal(internals.activeAccounts.has('anthropic'), false)
  } finally {
    raw.modifyRecord = realModify
    raw.emitRecordUpdated = realEmit
    await chmod(h.dir, 0o700).catch(() => undefined)
    await h.close()
  }
})

// F4: a delete that removes the record and then throws is real (R14-SF2), so the
// compensation re-proves the outcome instead of assuming the record survived.

test('a throwing delete that removed the projection still leaves the route pool-served', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const internals = h.service as unknown as {
    activeAccounts: Map<string, string>
    foreignProjections: Set<string>
  }
  const raw = h.credentials.raw
  const realEmit = raw.emitRecordUpdated.bind(raw)
  const realDelete = raw.deleteRecord.bind(raw)
  raw.emitRecordUpdated = () => undefined
  raw.deleteRecord = async (key: string) => {
    await realDelete(key)
    throw new Error('credential store locked')
  }
  h.credentials.records.delete(GRANT_KEY)
  try {
    await chmod(h.dir, 0o500)
    try {
      await assert.rejects(() => h.service.activateAccount('anthropic', rowId), /EACCES|permission denied|EPERM/)
    } finally {
      await chmod(h.dir, 0o700)
    }
    assert.equal(h.credentials.records.has(GRANT_KEY), false)
    assert.equal(internals.activeAccounts.has('anthropic'), false,
      'the claim survived a projection the throwing delete had already removed')
    assert.equal(internals.foreignProjections.has('anthropic'), false)
  } finally {
    raw.deleteRecord = realDelete
    raw.emitRecordUpdated = realEmit
    await chmod(h.dir, 0o700).catch(() => undefined)
    await h.close()
  }
})

// F5: the restored record decides its owner. A captured owner id that the
// baseline payload does not match must not be put back.

test('a restored baseline is grouped by its payload, not a captured owner id', async () => {
  const { h, rowId: rowA } = await harnessWithSeededAccount({
    accountId: 'acc-a',
    email: 'a@example.com',
    refresh: 'rt-a',
  })
  const b = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-b', email: 'b@example.com', refresh: 'rt-b' })
  const internals = h.service as unknown as {
    activeAccounts: Map<string, string>
    foreignProjections: Set<string>
  }
  try {
    await h.service.activateAccount('anthropic', b.rowId)
    await drainGrantChain(h, 'anthropic')
    // The owner map names A while the projection serves B's generation.
    internals.activeAccounts.set('anthropic', rowA)
    const raw = h.credentials.raw
    const realEmit = raw.emitRecordUpdated.bind(raw)
    raw.emitRecordUpdated = () => undefined
    try {
      await chmod(h.dir, 0o500)
      try {
        await assert.rejects(() => h.service.activateAccount('anthropic', b.rowId), /EACCES|permission denied|EPERM/)
      } finally {
        await chmod(h.dir, 0o700)
      }
    } finally {
      raw.emitRecordUpdated = realEmit
    }
    assert.equal(internals.activeAccounts.get('anthropic'), b.rowId,
      'the compensation restored an owner the baseline record does not match')
    assert.equal(internals.foreignProjections.has('anthropic'), false)
  } finally {
    await chmod(h.dir, 0o700).catch(() => undefined)
    await h.close()
  }
})

// F6: the repair's own sync can still commit a binding derived from the
// pre-claim classification unless it carries the same stamp.

test('a repair whose claim lands during the bind does not write the binding', async () => {
  const { h } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const record = h.store.provider('anthropic')!
  const internals = h.service as unknown as {
    ownershipGenerations: Map<string, number>
    repairBinding: (provider: string) => Promise<void>
  }
  record.takeoverPending = true
  delete h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv
  const realDescribe = h.settings.describe.bind(h.settings)
  let describes = 0
  h.settings.describe = () => {
    describes += 1
    // The last point before `settings.mutate`: a claim lands here.
    if (describes === 2) {
      internals.ownershipGenerations.set('anthropic', (internals.ownershipGenerations.get('anthropic') ?? 0) + 1)
    }
    return realDescribe()
  }
  try {
    await internals.repairBinding('anthropic')
  } finally {
    h.settings.describe = realDescribe
  }
  assert.equal(describes >= 2, true, 'the settings write was never attempted')
  assert.equal(h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv, undefined,
    'the repair wrote a binding derived from a superseded classification')
  assert.equal(record.takeoverPending, true)
  await h.close()
})

// Addendum: `repairBinding` settles the takeover debt after an awaited sync, so
// it carries the same stale-owner window the activation's sync had.

test('a repair whose claim lands during the awaited sync keeps its takeover debt', async () => {
  const { h } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const record = h.store.provider('anthropic')!
  const internals = h.service as unknown as {
    ownershipGenerations: Map<string, number>
    repairBinding: (provider: string) => Promise<void>
    syncBrokerBinding: (provider: string, options?: Record<string, unknown>) => Promise<boolean>
  }
  record.takeoverPending = true
  delete h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv
  const realSync = internals.syncBrokerBinding.bind(h.service)
  internals.syncBrokerBinding = async (provider: string, options?: Record<string, unknown>) => {
    const bound = await realSync(provider, options)
    // A claim lands after the awaited sync resolved, before the debt is settled.
    internals.ownershipGenerations.set(provider, (internals.ownershipGenerations.get(provider) ?? 0) + 1)
    return bound
  }
  try {
    await internals.repairBinding('anthropic')
  } finally {
    internals.syncBrokerBinding = realSync
  }
  assert.equal(record.takeoverPending, true, 'the takeover debt was cleared for a superseded generation')
  await h.close()
})

// D2: the takeover debt is cleared only after `syncBrokerBinding` resolves,
// and a claim that lands inside that awaited write means the binding this sync
// committed no longer describes the route's owner. The recheck is what keeps
// the debt armed for the next repair pass instead of recording a takeover that,
// by the time it is recorded, belonged to a superseded generation.

test('a takeover whose claim lands during the bind keeps its pending debt', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    const record = h.store.provider('anthropic')!
    await h.service.addKey('anthropic', 'backup', 'sk-ant-backup')
    await h.service.activateAccount('anthropic', rowId)
    await h.service.fallbackToKeys('anthropic')
    await drainGrantChain(h, 'anthropic')
    delete h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv
    record.takeoverPending = true
    const internals = h.service as unknown as {
      ownershipGenerations: Map<string, number>
      syncBindingAfterProjectionChange: (provider: string) => Promise<void>
    }
    const realMutate = h.settings.mutate.bind(h.settings)
    h.settings.mutate = async (ns: string, ops: unknown[], expected?: number) => {
      const result = await realMutate(ns, ops, expected)
      // The claim lands after the bind committed but before the sync records
      // that the takeover debt is settled.
      internals.ownershipGenerations.set('anthropic', (internals.ownershipGenerations.get('anthropic') ?? 0) + 1)
      return result
    }
    try {
      await internals.syncBindingAfterProjectionChange('anthropic')
    } finally {
      h.settings.mutate = realMutate
    }
    assert.equal(
      h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv,
      record.brokerRef,
      'the bind did not land, so the debt is not the thing under test',
    )
    assert.equal(record.takeoverPending, true, 'the takeover debt was cleared for a superseded generation')
  } finally {
    await h.close()
  }
})

// P1-B: an api-key projection carries its secret in `key`/`env` with no
// `payload`. A compare limited to `kind` + `payload` would read a rotated native
// credential as unchanged and overwrite it.

test('a native credential rotated between the read and the turn refuses and survives', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  h.credentials.records.set(GRANT_KEY, { kind: 'api-key', key: 'sk-native-1', env: { REGION: 'eu' } })
  const park = parkGrantRead(h, GRANT_KEY)
  const activating = h.service.activateAccount('anthropic', rowId)
  try {
    await eventually(() => assert.equal(park.parked(), true))
    h.credentials.records.set(GRANT_KEY, { kind: 'api-key', key: 'sk-native-2', env: { REGION: 'us' } })
    park.release()
    await assert.rejects(
      () => activating,
      /could not be projected/,
      'a rotated native credential was overwritten by the projection',
    )
    const live = h.credentials.records.get(GRANT_KEY)!
    assert.equal(live.kind, 'api-key')
    assert.equal(live.key, 'sk-native-2', 'the newer native secret was lost')
    assert.deepEqual(live.env, { REGION: 'us' })
  } finally {
    park.release()
    await activating.catch(() => {})
    park.restore()
    await h.close()
  }
})

// P1-C: the flush-failure compensation restores the captured record itself.
// Rebuilding it from `kind` + `payload` drops an api-key projection's secret.

test('a rejected flush restores a native api-key projection with its secret', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const baseline = { kind: 'api-key' as const, key: 'sk-native-before', env: { REGION: 'eu' } }
  h.credentials.records.set(GRANT_KEY, baseline)
  try {
    await chmod(h.dir, 0o500)
    try {
      await assert.rejects(() => h.service.activateAccount('anthropic', rowId), /EACCES|permission denied|EPERM/)
    } finally {
      await chmod(h.dir, 0o700)
    }
    const live = h.credentials.records.get(GRANT_KEY)!
    assert.deepEqual(live, { kind: 'api-key', key: 'sk-native-before', env: { REGION: 'eu' } })
  } finally {
    await chmod(h.dir, 0o700).catch(() => undefined)
    await h.close()
  }
})

// N1: an own-removal marker is armed by a deletion this manager already
// performed (a demotion or an aborted login) and is consumed one-shot by that
// deletion's echo. A refused compare writes nothing, so it must leave the marker
// armed — clearing it there would let the echo land as an out-of-band removal.

test('a refused compare keeps a pending own-removal marker', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  h.credentials.records.set(GRANT_KEY, {
    kind: 'grant',
    payload: { type: 'oauth', refresh: 'rt-before', access: 'at-before', expires: 1_900_000_000_000, accountId: 'acc-before' },
  })
  const markers = (h.service as unknown as { intentionalProjectionRemovals: Map<string, number> }).intentionalProjectionRemovals
  const park = parkGrantRead(h, GRANT_KEY)
  const activating = h.service.activateAccount('anthropic', rowId)
  try {
    await eventually(() => assert.equal(park.parked(), true))
    // A removal this manager already performed is waiting for its echo.
    const armedAt = Date.now()
    markers.set('anthropic', armedAt)
    // A foreign writer replaces the projection, so the compare will refuse.
    h.credentials.records.set(GRANT_KEY, {
      kind: 'grant',
      payload: { type: 'oauth', refresh: 'rt-foreign', access: 'at-foreign', expires: 1_900_000_000_000, accountId: 'acc-foreign' },
    })
    park.release()
    await assert.rejects(() => activating, /could not be projected/)
    assert.equal(
      markers.get('anthropic'),
      armedAt,
      'a refused compare cleared the marker its own removal was waiting on',
    )
    assert.equal((h.credentials.records.get(GRANT_KEY)!.payload as Record<string, unknown>).refresh, 'rt-foreign')
  } finally {
    park.release()
    await activating.catch(() => {})
    park.restore()
    await h.close()
  }
})

// Plan "Spike outcome" step 5: a foreign writer that replaced the projection
// between the baseline read and the turn is detected inside the lock and left
// byte-identical.

test('a projection replaced before the turn refuses without touching the foreign grant', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  h.credentials.records.set(GRANT_KEY, {
    kind: 'grant',
    payload: { type: 'oauth', refresh: 'rt-before', access: 'at-before', expires: 1_900_000_000_000, accountId: 'acc-before' },
  })
  const park = parkGrantRead(h, GRANT_KEY)
  const activating = h.service.activateAccount('anthropic', rowId)
  try {
    await eventually(() => assert.equal(park.parked(), true))
    h.credentials.records.set(GRANT_KEY, {
      kind: 'grant',
      payload: { type: 'oauth', refresh: 'rt-foreign', access: 'at-foreign', expires: 1_900_000_000_000, accountId: 'acc-foreign' },
    })
    park.release()
    await assert.rejects(() => activating, /could not be projected/)
    const live = h.credentials.records.get(GRANT_KEY)
    assert.ok(live, 'the refused activation deleted the foreign grant')
    assert.equal((live.payload as Record<string, unknown>).refresh, 'rt-foreign')
    assert.equal((live.payload as Record<string, unknown>).access, 'at-foreign')
    const owners = (h.service as unknown as { activeAccounts: Map<string, string> }).activeAccounts
    assert.equal(owners.has('anthropic'), false, 'a refused activation claimed the foreign projection')
  } finally {
    park.release()
    await activating.catch(() => {})
    park.restore()
    await h.close()
  }
})

// QC R1 (regression): the row the turn resolves must be the generation the
// projection was built from. A removal + re-add under the same id inside the
// window the binding sync widens would otherwise be accepted with the removed
// row's grant and reported as a healthy active account.

// Plan "Spike outcome" step 5, second half: the row must still name the
// generation this activation read. A row re-created under the same id while the
// read ran belongs to another grant, so the activation refuses rather than
// projecting the removed row's payload.

test('an activation whose account row names another generation by the turn is refused', async () => {
  const { h, rowId, grantRef } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const park = parkGrantRead(h, grantRef)
  const activating = h.service.activateAccount('anthropic', rowId)
  try {
    await eventually(() => assert.equal(park.parked(), true))
    const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
    const rotatedRef = 'keys-manager/anthropic-rotated'
    h.credentials.records.set(rotatedRef, {
      kind: 'grant',
      payload: { type: 'oauth', refresh: 'rt-rotated', access: 'at-rotated', expires: 1_900_000_000_000, accountId: 'acc-9', email: 'dev@example.com' },
    })
    row.oauth = { ...row.oauth!, grantRef: rotatedRef }
    h.store.touch()
    park.release()
    await assert.rejects(
      () => activating,
      /could not be projected/,
      'an activation for a repointed row reported success',
    )
    assert.equal(h.credentials.records.has(GRANT_KEY), false, 'the stale projection was written anyway')
    const owners = (h.service as unknown as { activeAccounts: Map<string, string> }).activeAccounts
    assert.equal(owners.has('anthropic'), false, 'the refused activation kept the owner claim')
  } finally {
    park.release()
    await activating.catch(() => {})
    park.restore()
    await h.close()
  }
})

// QC R2: the rollback's proof read is a seam read that can fail (a closed
// seam, an unreadable record). Unproven identity is not permission: the caller
// must still get the frozen refusal, and neither the record nor the claim may
// be touched.

// Plan "Spike outcome" step 4: the proof that guards the only remaining delete
// can itself fail. Unproven identity authorizes nothing — the caller keeps the
// original flush error, and the record stays.

test('a failed flush whose proof read throws keeps the projection and the claim untouched', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const raw = h.credentials.raw
  const realModify = raw.modifyRecord.bind(raw)
  let modifies = 0
  raw.modifyRecord = async (key: string, mutate: unknown) => {
    if (key === GRANT_KEY) {
      modifies += 1
      // The write lands; the compensation's identity proof cannot answer.
      if (modifies > 1) throw new Error('credential store unavailable')
    }
    return realModify(key, mutate)
  }
  const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
  row.cooldownUntil = 3_300
  await chmod(h.dir, 0o500)
  try {
    await assert.rejects(
      () => h.service.activateAccount('anthropic', rowId),
      /EACCES|permission denied|EPERM/,
      'the proof error replaced the flush error',
    )
  } finally {
    await chmod(h.dir, 0o700)
    raw.modifyRecord = realModify
  }
  assert.equal(modifies, 2, 'the compensation never ran its identity proof')
  assert.equal(h.credentials.records.has(GRANT_KEY), true, 'an unproven projection was deleted')
  // The unproven proof keeps the projection and the claim (`ours`), and the
  // account is serving, so the row keeps the live state the activation wrote —
  // only outcomes that changed what serves roll the row back.
  assert.equal(row.cooldownUntil, 0, 'a serving account was rolled back to its pre-activation cooling window')
  assert.equal(row.valueMissing, false)
  await h.close()
})

// Round-2 review step 6: the projection owner is surfaced through the
// state view — the provider names the owning row, and exactly one account
// row is badged as the projected one.

test('buildState surfaces the projection owner on the provider and badges exactly one account row', async () => {
  const { h, rowId, grantRef: refA } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    // A second account competes for the same provider.
    seedOAuthAccount(h, 'anthropic', { accountId: 'acc-8', email: 'other@example.com', refresh: 'rt-other-account' })
    let state = h.service.buildState()
    const provider = state.providers.find(entry => entry.provider === 'anthropic')!
    // Round-3 N3: the per-key flag is the only wire carrier of ownership —
    // exactly one row is badged.
    const projected = provider.keys.filter(key => key.projected === true)
    assert.equal(projected.length, 1)
    assert.equal(projected[0]!.id, rowId)
    // After removing the projected account, no row is projected.
    await h.service.removeAccount('anthropic', rowId)
    void refA
    state = h.service.buildState()
    const emptied = state.providers.find(entry => entry.provider === 'anthropic')!
    assert.equal(emptied.keys.some(key => key.projected === true), false)
  } finally {
    await h.close()
  }
})

test('activateAccount refuses unknown rows and api-key rows', async () => {
  const { h, rowId } = await harnessWithSeededAccount()
  try {
    await assert.rejects(() => h.service.activateAccount('anthropic', 'k_missing'), /not found/)
    await assert.rejects(() => h.service.activateAccount('no-such-provider', rowId), /not managed/)
    // An api-key row cannot be activated as an account.
    const apiKeyRow = h.store.provider('anthropic')!.keys.find(key => key.kind === 'api-key')
    if (apiKeyRow !== undefined) {
      await assert.rejects(() => h.service.activateAccount('anthropic', apiKeyRow.id), /not an OAuth account/)
    }
  } finally {
    await h.close()
  }
})

test('fallbackToKeys deletes the projection so resolution reaches the key pool', async () => {
  const { h, rowId, grantRef } = await harnessWithSeededAccount({ accountId: 'acc-9' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    assert.ok(h.credentials.records.has(GRANT_KEY))
    await h.service.fallbackToKeys('anthropic')
    // pi-ai's resolution falls through to the broker apiKeyEnv once the
    // stored credential is gone (resolve.js:26-55 order).
    assert.equal(h.credentials.records.has(GRANT_KEY), false)
    // The account keeps its own payload but is not cascade-selectable until
    // it is re-activated or a new login happens (manual recovery, by design:
    // see fallbackToKeys in src/index.ts).
    const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
    assert.equal(row.valueMissing, true)
    assert.ok(h.credentials.records.has(grantRef))
    // Fallback without any projection is a no-op.
    await h.service.fallbackToKeys('anthropic')
  } finally {
    await h.close()
  }
})

// Round-7 review (R7-MF): a failure is attributed to the row that SERVED the
// request. The demotion is queued, so it must carry that row's identity
// instead of re-resolving "the active account" when it executes: activating
// another account while the failing request is still in flight must never
// delete the new account's healthy projection.

test('a failing account demotes its own projection, never the newly activated one (R7-MF)', async () => {
  const { h, rowId: rowA } = await harnessWithSeededAccount({ accountId: 'acc-a', email: 'a@example.com' })
  try {
    await h.service.activateAccount('anthropic', rowA)
    // Account B takes over the projection while A's request is in flight.
    const b = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-b', email: 'b@example.com', refresh: 'rt-b' })
    await h.service.activateAccount('anthropic', b.rowId)
    const projectedPayload = JSON.stringify(h.credentials.records.get(GRANT_KEY)!.payload)
    const internals = h.service as unknown as {
      markFailure: (provider: string, keyId: string, failure: unknown) => void
      run: (operation: () => Promise<void>) => Promise<void>
    }
    // The in-flight request finally fails with the pinned pi-ai oauth code.
    internals.markFailure('anthropic', rowA, { code: 'oauth', message: 'OAuth refresh failed for anthropic' })
    // Drain the mutation queue: the queued demotion has actually run by now.
    await internals.run(async () => {})
    // A cools down; B's projection and owner claim survive untouched.
    const rowOfA = h.store.provider('anthropic')!.keys.find(key => key.id === rowA)!
    assert.ok(rowOfA.cooldownUntil > Date.now(), 'the failing account is cooled')
    assert.equal(h.credentials.records.has(GRANT_KEY), true, 'the healthy projection is not deleted')
    assert.equal(JSON.stringify(h.credentials.records.get(GRANT_KEY)!.payload), projectedPayload)
    // The route still serves through B: healthy, unmarked, and badged.
    const provider = h.service.buildState().providers.find(entry => entry.provider === 'anthropic')!
    const rowOfB = provider.keys.find(key => key.id === b.rowId)!
    assert.equal(rowOfB.valueMissing, false)
    assert.equal(rowOfB.status, 'active')
    assert.equal(rowOfB.projected, true)
    assert.equal(provider.keys.filter(key => key.projected === true).length, 1)
    assert.ok(provider.healthyKeyCount >= 1)
  } finally {
    await h.close()
  }
})

/**
 * Round-3 finding 1: land a native sign-in's grant inside the ownership
 * window. `afterReads` counts how many `readRecord` calls for `key` must
 * pass before the native write lands — 1 puts it right after the legacy
 * ownership read (the read-then-delete window the fix closes); 2 puts it
 * after the harvest compensation's re-read. The fixed decide-and-delete
 * never calls `readRecord` for the projection, so on fixed code the write
 * can only land through the `modifyRecord` hook — i.e. before the locked
 * compare, where the ownership oracle sees the native payload and skips.
 */
function interleaveNativeSignIn(
  h: Harness,
  key: string,
  refresh: string,
  afterReads = 1,
): { landed: () => boolean } {
  let landed = false
  let reads = 0
  const land = (): void => {
    if (landed) return
    landed = true
    h.credentials.records.set(key, {
      kind: 'grant',
      payload: { type: 'oauth', refresh, access: 'at-native-value', expires: 1_800_000_000_000 },
    })
  }
  const raw = h.credentials.raw
  const realRead = raw.readRecord.bind(raw)
  raw.readRecord = async (k: string) => {
    const record = await realRead(k)
    if (k === key) {
      reads += 1
      if (reads >= afterReads) land()
    }
    return record
  }
  const realModify = raw.modifyRecord.bind(raw)
  raw.modifyRecord = async (k: string, mutate: (current: any) => Promise<any>) => {
    if (k === key) land()
    return realModify(k, mutate)
  }
  return { landed: () => landed }
}

test('a re-authentication with an explicit target row re-binds a metadata-poor rotation in place', async () => {
  // Round-3 finding 6: a rotated token carrying no identity metadata
  // matches nothing; the validated target row receives the grant instead of
  // the harvest minting a duplicate account.
  const { h, rowId, grantRef: originalRef } = await harnessWithSeededAccount({ refresh: 'rt-original-token' })
  try {
    h.credentials.records.set(GRANT_KEY, grantPayload({ refresh: 'rt-rotated-token', access: 'at-rotated', accountId: undefined, email: undefined }))
    const view = await h.service.beginAccountLogin('anthropic', undefined, rowId)
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'ready'))
    // The SAME row was updated — no duplicate.
    assert.equal(h.service.getAccountAttempt(view.id)!.accountId, rowId)
    const rows = h.store.provider('anthropic')!.keys.filter(key => key.kind === 'oauth')
    assert.equal(rows.length, 1)
    assert.equal(rows[0]!.id, rowId)
    const rotatedRef = accountRef('anthropic', createHash('sha256').update('rt-rotated-token').digest('hex').slice(0, 12))
    assert.equal(rows[0]!.oauth!.grantRef, rotatedRef)
    assert.ok(h.credentials.records.has(rotatedRef))
    // The superseded generation's plugin-scope record is gone.
    assert.equal(h.credentials.records.has(originalRef), false)
    // The target row is unknown / not an account: refused up front.
    await assert.rejects(() => h.service.beginAccountLogin('anthropic', undefined, 'k_missing'), /not found/)
  } finally {
    await h.close()
  }
})

test('re-authenticating a demoted account clears the missing flag', async () => {
  // Round-3 finding 5: a demotion marks the row value-missing; a successful
  // re-authentication must recover it — no missing pill, included in the
  // healthy counts.
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    await h.service.fallbackToKeys('anthropic')
    assert.equal(h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!.valueMissing, true)
    // Re-authentication commits the same account's grant again.
    h.credentials.records.set(GRANT_KEY, grantPayload())
    const view = await h.service.beginAccountLogin('anthropic')
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'ready'))
    // The same row was re-bound, not duplicated.
    assert.equal(h.service.getAccountAttempt(view.id)!.accountId, rowId)
    const state = h.service.buildState()
    const provider = state.providers.find(entry => entry.provider === 'anthropic')!
    const row = provider.keys.find(key => key.id === rowId)!
    assert.equal(row.valueMissing, false)
    assert.equal(row.status, 'active')
    assert.equal(provider.healthyKeyCount, provider.keys.filter(key => key.status === 'active').length)
    assert.ok(provider.healthyKeyCount >= 1)
  } finally {
    await h.close()
  }
})

// Round-7 review (R7-SF3): "retiring" (removal in progress) and "demoted"
// (no longer serving, still managed) are different states. The ownership
// check before the claim rejected `valueMissing` rows outright, so a demoted
// row whose projection reappeared — a native sign-in, a pi-ai write — was
// never re-adopted, and the successful path never cleared the flag either.

test('a demoted row is re-adopted when its projection reappears (R7-SF3)', async () => {
  const { h, rowId, grantRef } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    await h.service.fallbackToKeys('anthropic')
    const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
    assert.equal(row.valueMissing, true)
    assert.equal(h.service.buildState().providers.find(entry => entry.provider === 'anthropic')!.keys.some(key => key.projected === true), false)
    // Let the demotion's own echo settle before the projection returns.
    await new Promise(resolve => setTimeout(resolve, 20))
    // A native sign-in / pi-ai write re-projects this exact account's grant.
    h.credentials.records.set(GRANT_KEY, structuredClone(h.credentials.records.get(grantRef)!))
    h.credentials.emitRecordUpdated(GRANT_KEY)
    // The proven owner is re-adopted: claim restored, missing flag cleared.
    await eventually(() => assert.equal(row.valueMissing, false))
    const state = h.service.buildState()
    const provider = state.providers.find(entry => entry.provider === 'anthropic')!
    const revived = provider.keys.find(key => key.id === rowId)!
    assert.equal(revived.projected, true)
    assert.equal(revived.status, 'active')
    assert.ok(provider.healthyKeyCount >= 1)
    assert.equal(provider.keys.filter(key => key.projected === true).length, 1)
    // The cleared flag is persisted, not only held in memory.
    await h.store.flush()
    const saved = JSON.parse(await readFile(join(h.dir, 'state.json'), 'utf8')) as {
      providers: Record<string, { keys: Array<{ id: string; valueMissing: boolean }> }>
    }
    assert.equal(saved.providers['anthropic']!.keys.find(key => key.id === rowId)!.valueMissing, false)
  } finally {
    await h.close()
  }
})

// Round-14 review (R14-SF3): the R7-SF3 re-adoption cleared `valueMissing`
// but not the cooldown the demoting `markFailure` had just written, so the
// resurrected row rendered "cooling" and stayed out of the healthy counts
// until the old window expired — the third instance of the C3/M1 symptom
// (re-authentication and activateAccount both end the window).

test('a demoted-and-cooling row is not cooling after re-adoption (R14-SF3)', async () => {
  const { h, rowId, grantRef } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    // The real demotion path: the failure cools the row AND starts the
    // projection delete.
    ;(h.service as unknown as { markFailure: (p: string, k: string, f: unknown) => void })
      .markFailure('anthropic', rowId, { code: 'oauth', message: 'OAuth refresh failed for anthropic' })
    const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
    assert.ok(row.cooldownUntil > Date.now())
    await eventually(() => assert.equal(h.credentials.records.has(GRANT_KEY), false))
    assert.equal(row.valueMissing, true)
    assert.equal(h.service.buildState().providers.find(entry => entry.provider === 'anthropic')!.keys.find(key => key.id === rowId)!.status, 'missing')

    // A native sign-in / pi-ai write re-projects this exact account's grant.
    h.credentials.records.set(GRANT_KEY, structuredClone(h.credentials.records.get(grantRef)!))
    h.credentials.emitRecordUpdated(GRANT_KEY)

    // Re-adoption ends the window the demotion earned: the live projection
    // proves the row is serving again.
    await eventually(() => assert.equal(row.valueMissing, false))
    assert.equal(row.cooldownUntil, 0)
    const provider = h.service.buildState().providers.find(entry => entry.provider === 'anthropic')!
    const revived = provider.keys.find(key => key.id === rowId)!
    assert.equal(revived.projected, true)
    assert.equal(revived.status, 'active')
    assert.ok(provider.healthyKeyCount >= 1)
    assert.equal(provider.healthyKeyCount, provider.keys.filter(key => key.status === 'active').length)
  } finally {
    await h.close()
  }
})

test('re-authenticating a cooling account clears the stale cooldown (C3)', async () => {
  // Round-5 finding C3: the re-auth recovery cleared valueMissing but left the
  // old cooldown timer, so the freshly projected grant still reported cooling
  // and stayed out of the healthy counts until that timer expired.
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    // The demotion path cools the account AND removes the projection.
    ;(h.service as unknown as { markFailure: (p: string, k: string, f: unknown) => void })
      .markFailure('anthropic', rowId, { code: 'oauth', message: 'OAuth refresh failed for anthropic' })
    const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
    assert.ok(row.cooldownUntil > Date.now())
    await eventually(() => assert.equal(h.credentials.records.has(GRANT_KEY), false))
    assert.equal(h.service.buildState().providers.find(entry => entry.provider === 'anthropic')!.keys.find(key => key.id === rowId)!.status, 'missing')

    // Re-authentication commits the same account's grant again.
    h.credentials.records.set(GRANT_KEY, grantPayload())
    const view = await h.service.beginAccountLogin('anthropic')
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'ready'))
    assert.equal(h.service.getAccountAttempt(view.id)!.accountId, rowId)

    // The current window is over: no cooling state, included in the healthy
    // counts.
    assert.equal(row.cooldownUntil, 0)
    const provider = h.service.buildState().providers.find(entry => entry.provider === 'anthropic')!
    assert.equal(provider.keys.find(key => key.id === rowId)!.status, 'active')
    assert.equal(provider.healthyKeyCount, provider.keys.filter(key => key.status === 'active').length)
    assert.ok(provider.keys.some(key => key.id === rowId && key.status === 'active'))
    // Round-5 finding M2: the previous assertions here echoed the preserved
    // `failureLevel`/`consecutiveFailures` shape and claimed a later failure
    // would still escalate per the grace window. That claim was false:
    // `applyFailureCooldown` derives the level only from the previous
    // `cooldownUntil`, so zeroing the window also resets escalation. Assert
    // the real behaviour — the next failure starts at level 0 / the base
    // cooldown instead of "previous level + 1".
    const next = applyFailureCooldown(row, h.store.settings, Date.now(), undefined)
    assert.equal(next.level, 0)
    assert.equal(next.cooldownMs, DEFAULT_SETTINGS.baseCooldownMs)
  } finally {
    await h.close()
  }
})

// Round-5 review (R5-SF3): the C3/M1 clear ends the OLD grant's window, but it
// ran unconditionally after the harvest's awaited credential writes. A
// failure of the freshly committed grant landing inside that window found its
// cooldown zeroed, so the route kept retrying a grant that had just failed and
// the healthy counts were wrong. Only a cooldown that predates the harvest's
// own write is cleared.

test('a failure landing inside the harvest write keeps the cooldown it earned (R5-SF3)', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    // Re-login of the seeded account commits grantPayload()'s refresh token,
    // so the harvest writes the plugin-scope record for that generation.
    h.credentials.records.set(GRANT_KEY, grantPayload())
    const committedRef = accountRef('anthropic', createHash('sha256').update('rt-secret-value').digest('hex').slice(0, 12))
    const held = holdRotationWrite(h, committedRef)
    const view = await h.service.beginAccountLogin('anthropic')
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await held.started
    const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
    // The freshly committed grant already failed while the harvest write is
    // parked: that cooldown belongs to the new generation.
    ;(h.service as unknown as { markFailure: (p: string, k: string, f: unknown) => void })
      .markFailure('anthropic', rowId, { code: 'server_error', message: 'upstream 500' })
    const earned = row.cooldownUntil
    assert.ok(earned > Date.now(), 'the fresh failure cools the row')
    held.release()
    await held.finished
    await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'ready'))
    // The harvest must not wipe the window its own grant already earned.
    assert.equal(row.cooldownUntil, earned)
    assert.ok(row.lastFailureAt > 0)
    assert.equal(row.oauth!.grantRef, committedRef)
    assert.equal(h.credentials.records.has(committedRef), true)
  } finally {
    await h.close()
  }
})

// Round-6 review (R6-SF1): the R5-SF3 boundary was the plugin-copy write's
// start time, which sits too late. The harvest also waits behind the mutation
// queue and the settlement-time projection read, and the freshly committed
// grant is already projected and serving during those waits. A failure it
// produces there belongs to the NEW projection generation and must keep its
// window instead of being cleared as the previous grant's.

test('a failure landing while the harvest still waits for the projection keeps its cooldown (R6-SF1)', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    h.credentials.records.set(GRANT_KEY, grantPayload())
    // Park the settlement-time projection read: the harvest cannot start its
    // plugin-copy write until this read resolves, while pi-ai has already
    // committed the grant the seam reported at the settlement broadcast.
    h.credentials.raw.readRecordDelayMs = 80
    const view = await h.service.beginAccountLogin('anthropic')
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await new Promise(resolve => setTimeout(resolve, 10))
    // Still in the projection wait: the attempt has not reached ready.
    assert.equal(h.service.getAccountAttempt(view.id)!.status, 'pending')
    const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
    // The freshly committed grant already failed while the harvest waits.
    ;(h.service as unknown as { markFailure: (p: string, k: string, f: unknown) => void })
      .markFailure('anthropic', rowId, { code: 'server_error', message: 'upstream 500' })
    const earned = row.cooldownUntil
    assert.ok(earned > Date.now(), 'the fresh failure cools the row')
    h.credentials.raw.readRecordDelayMs = 0
    await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'ready'))
    // The window belongs to the projection the harvest just adopted, so the
    // harvest must not wipe it.
    assert.equal(row.cooldownUntil, earned)
    const provider = h.service.buildState().providers.find(entry => entry.provider === 'anthropic')!
    assert.equal(provider.keys.find(key => key.id === rowId)!.status, 'cooling')
    assert.equal(provider.healthyKeyCount, provider.keys.filter(key => key.status === 'active').length)
  } finally {
    h.credentials.raw.readRecordDelayMs = 0
    await h.close()
  }
})

// Round-6 review (R6-SF1), second half: the old strict "<" comparison kept a
// stale cooldown cooling when the old failure's stamp equalled the harvest
// write's millisecond. Attribution by projection generation does not depend on
// timestamps at all, so recovery must not stall on an equal instant.

test('a stale cooldown stamped in the same millisecond still recovers (R6-SF1)', async () => {
  vi.useFakeTimers({ toFake: ['Date'] })
  try {
    const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
    try {
      // Freeze the clock so the old failure and the harvest's write land in
      // exactly the same millisecond.
      const frozen = Date.now()
      const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
      ;(h.service as unknown as { markFailure: (p: string, k: string, f: unknown) => void })
        .markFailure('anthropic', rowId, { code: 'server_error', message: 'upstream 500' })
      assert.equal(row.lastFailureAt, frozen)
      assert.ok(row.cooldownUntil > frozen)

      // Re-authentication re-projects the same account's grant.
      h.credentials.records.set(GRANT_KEY, grantPayload())
      const view = await h.service.beginAccountLogin('anthropic')
      h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
      h.authorization.pending!.resolve({ status: 'authorized' })
      await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'ready'))
      // The window was the old grant's: recovery must not stall on the equal
      // millisecond.
      assert.equal(row.cooldownUntil, 0)
      const provider = h.service.buildState().providers.find(entry => entry.provider === 'anthropic')!
      assert.equal(provider.keys.find(key => key.id === rowId)!.status, 'active')
      assert.ok(provider.healthyKeyCount >= 1)
    } finally {
      await h.close()
    }
  } finally {
    vi.useRealTimers()
  }
})

// Round-7 review (R7-SF1): `markFailure` returned inside the 10s dedupe
// window BEFORE stamping `cooldownGenerations`, so a failure of the freshly
// projected grant that arrived while the harvest was still parked kept the
// PREVIOUS generation's stamp — and the harvest then cleared a window the new
// projection had earned. The dedupe may skip extending the cooldown, but the
// attribution stamp must follow the projection.

test('a deduped failure still stamps the new projection generation (R7-SF1)', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
    const internals = h.service as unknown as {
      markFailure: (provider: string, keyId: string, failure: unknown) => void
    }
    // The previous projection already earned a cooling window.
    internals.markFailure('anthropic', rowId, { code: 'server_error', message: 'upstream 500' })
    const oldWindow = row.cooldownUntil
    assert.ok(oldWindow > Date.now(), 'the old window is cooling the row')
    // Re-authentication re-projects the account; park the harvest before its
    // plugin-copy write so the new generation is already serving.
    h.credentials.records.set(GRANT_KEY, grantPayload())
    h.credentials.raw.readRecordDelayMs = 80
    const view = await h.service.beginAccountLogin('anthropic')
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await new Promise(resolve => setTimeout(resolve, 10))
    assert.equal(h.service.getAccountAttempt(view.id)!.status, 'pending')
    // The new grant fails inside the dedupe window: it does not extend the
    // cooldown (that is what the dedupe is for), but the window is now the
    // NEW projection's.
    internals.markFailure('anthropic', rowId, { code: 'server_error', message: 'upstream 500' })
    h.credentials.raw.readRecordDelayMs = 0
    await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'ready'))
    // The harvest must not wipe a window its freshly projected grant earned.
    assert.ok(row.cooldownUntil > Date.now(), 'the window survives the harvest')
    const provider = h.service.buildState().providers.find(entry => entry.provider === 'anthropic')!
    assert.equal(provider.keys.find(key => key.id === rowId)!.status, 'cooling')
    assert.equal(provider.healthyKeyCount, provider.keys.filter(key => key.status === 'active').length)
  } finally {
    h.credentials.raw.readRecordDelayMs = 0
    await h.close()
  }
})

// Round-14 review (R14-M1): the 10s dedupe returned BEFORE the OAuth
// demotion branch, so a duplicate oauth failure neither extended the window
// nor re-ran the demotion. When the first demotion's delete threw, the
// projection stayed live while C1's await was attached to that already
// settled attempt; the duplicate must retry the idempotent demotion.

test('a deduped oauth failure still demotes the projection (R14-M1)', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
    const internals = h.service as unknown as {
      markFailure: (p: string, k: string, f: unknown) => void
      settleProjectionDemotion: (p: string) => Promise<void>
    }
    const failure = { code: 'oauth', message: 'OAuth refresh failed for anthropic' }
    // First failure: the cooldown lands and the demotion runs, but its
    // projection delete throws, so the grant keeps serving.
    h.credentials.raw.failDeleteRecord = true
    internals.markFailure('anthropic', rowId, failure)
    assert.ok(row.cooldownUntil > Date.now())
    const window = row.cooldownUntil
    await internals.settleProjectionDemotion('anthropic')
    assert.equal(h.credentials.records.has(GRANT_KEY), true)
    assert.equal(row.valueMissing, false)

    // A duplicate failure inside the dedupe window would previously return
    // before the demotion branch.
    h.credentials.raw.failDeleteRecord = false
    internals.markFailure('anthropic', rowId, failure)
    // The dedupe still suppresses the cooldown extension...
    assert.equal(row.cooldownUntil, window)
    // ...but the demotion is not part of that extension: it re-runs and
    // removes the projection the failed attempt left behind.
    await internals.settleProjectionDemotion('anthropic')
    assert.equal(h.credentials.records.has(GRANT_KEY), false)
    assert.equal(row.valueMissing, true)
    assert.equal(row.cooldownUntil, window)
  } finally {
    h.credentials.raw.failDeleteRecord = false
    await h.close()
  }
})

test('activating a cooling account clears its stale cooldown (M1)', async () => {
  // Round-5 finding M1: re-authentication clears the stale cooldown, but the
  // manual "Set active" recovery did not, so the re-projected grant kept
  // rendering as cooling and stayed out of the healthy counts until the timer
  // expired. Both manual recovery paths must end the window.
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    // The demotion path cools the account AND removes the projection.
    ;(h.service as unknown as { markFailure: (p: string, k: string, f: unknown) => void })
      .markFailure('anthropic', rowId, { code: 'oauth', message: 'OAuth refresh failed for anthropic' })
    const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
    assert.ok(row.cooldownUntil > Date.now())
    await eventually(() => assert.equal(h.credentials.records.has(GRANT_KEY), false))
    assert.equal(h.service.buildState().providers.find(entry => entry.provider === 'anthropic')!.keys.find(key => key.id === rowId)!.status, 'missing')

    // Manual recovery: "Set active" re-projects the grant and ends the window.
    await h.service.activateAccount('anthropic', rowId)
    assert.equal(row.cooldownUntil, 0)
    assert.equal(row.valueMissing, false)
    const provider = h.service.buildState().providers.find(entry => entry.provider === 'anthropic')!
    assert.equal(provider.keys.find(key => key.id === rowId)!.status, 'active')
    assert.equal(provider.healthyKeyCount, provider.keys.filter(key => key.status === 'active').length)
    assert.ok(provider.keys.some(key => key.id === rowId && key.status === 'active'))
  } finally {
    await h.close()
  }
})

test('a successful demotion stops naming the row it stopped serving', async () => {
  // Round-3 finding 4: after the manager's own demotion, no row may still
  // be named the live projection — oauthOwnerFor must resolve to null so
  // the badge and the "Set active" gate fall back to the not-serving state.
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    let state = h.service.buildState()
    const serving = state.providers.find(entry => entry.provider === 'anthropic')!
    assert.equal(serving.keys.filter(key => key.projected === true).length, 1)
    await h.service.fallbackToKeys('anthropic')
    state = h.service.buildState()
    const demoted = state.providers.find(entry => entry.provider === 'anthropic')!
    assert.equal(demoted.keys.some(key => key.projected === true), false)
    // The demoted row renders as missing, not as serving.
    const row = demoted.keys.find(key => key.id === rowId)!
    assert.equal(row.valueMissing, true)
    assert.equal(row.status, 'missing')
  } finally {
    await h.close()
  }
})

test('a native sign-in landing between the ownership check and the delete keeps its record', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    assert.equal((h.credentials.records.get(GRANT_KEY)!.payload as Record<string, unknown>).refresh, 'rt-seed-value')
    const native = interleaveNativeSignIn(h, GRANT_KEY, 'rt-native-value')
    await h.service.fallbackToKeys('anthropic')
    // The native sign-in won the race: the decide ran inside the seam lock
    // against the native payload, no row owns it, and the delete was
    // skipped — the native record must survive.
    assert.ok(native.landed())
    assert.equal(h.credentials.records.has(GRANT_KEY), true)
    assert.equal((h.credentials.records.get(GRANT_KEY)!.payload as Record<string, unknown>).refresh, 'rt-native-value')
  } finally {
    await h.close()
  }
})

test('a native replacement landing inside the harvest compensation window keeps its record', async () => {
  const h = await harnessWithManagedAnthropic()
  try {
    // Fill the pool so the harvest fails after the settlement-time capture.
    const record = h.store.provider('anthropic')!
    while (record.keys.length < KEY_LIMIT) {
      record.keys.push({
        id: `k_fill_${record.keys.length}`,
        alias: `filler ${record.keys.length}`,
        ref: `FILLER_${record.keys.length}`,
        kind: 'api-key',
        enabled: true,
        createdAt: Date.now(),
        lastUsedAt: 0,
        cooldownUntil: 0,
        lastFailureAt: 0,
        lastFailureCode: '',
        failureLevel: 0,
        consecutiveFailures: 0,
        totalUses: 0,
        totalFailures: 0,
        valueMissing: false,
        importedFrom: null,
        oauth: null,
      })
    }
    h.credentials.records.set(GRANT_KEY, grantPayload())
    const native = interleaveNativeSignIn(h, GRANT_KEY, 'rt-native-value', 2)
    const view = await h.service.beginAccountLogin('anthropic')
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'failed'))
    // ROUND-4 F2 (I-000083): provenance is the payload captured at the
    // settlement broadcast, not the harvest's live read. The native grant
    // landed after that capture, so the compensation's compare sees a
    // different payload and skips the delete even though the projection is
    // the record the native writer owns.
    assert.ok(native.landed())
    assert.equal(h.credentials.records.has(GRANT_KEY), true)
    assert.equal((h.credentials.records.get(GRANT_KEY)!.payload as Record<string, unknown>).refresh, 'rt-native-value')
  } finally {
    await h.close()
  }
})

test('a foreign grant written before the queued harvest runs is never compensation-deleted (F2)', async () => {
  const h = await harnessWithManagedAnthropic()
  try {
    const warnings: string[] = []
    ;(h.ctx.logger as { warn: (message: string) => void }).warn = message => warnings.push(message)
    // The attempt's own grant is the projection when the seam settles.
    h.credentials.records.set(GRANT_KEY, grantPayload())
    const view = await h.service.beginAccountLogin('anthropic')
    // Park the release inside its queued mutation (its durability flush),
    // then settle: the harvest is queued behind the release, so its mutation
    // runs AFTER any foreign write that lands meanwhile. A bare timer used
    // to leave this to event-loop luck — the harvest could win the race and
    // compensation would then delete its own projection, making the test
    // flaky. The parked flush makes the interleaving deterministic.
    let releaseFlush!: () => void
    const flushGate = new Promise<void>(resolve => { releaseFlush = resolve })
    let parkedResolve!: () => void
    const parked = new Promise<void>(resolve => { parkedResolve = resolve })
    let firstFlush = true
    const realFlush = h.store.flush.bind(h.store)
    h.store.flush = async () => {
      if (firstFlush) {
        firstFlush = false
        parkedResolve()
        await flushGate
      }
      return realFlush()
    }
    const release = h.service.releaseProvider('anthropic')
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    // The settlement-time provenance capture (not queued) has resolved by
    // now; a foreign native sign-in replaces the projection while the
    // release still holds the queue.
    await parked
    h.credentials.records.set(GRANT_KEY, {
      kind: 'grant',
      payload: { type: 'oauth', refresh: 'rt-foreign-grant', access: 'at-foreign', expires: 1_800_000_000_000 },
    })
    releaseFlush()
    await release
    await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'failed'))
    // Compensation compares the live foreign payload with THIS attempt's
    // committed payload: mismatch → no delete, the foreign grant survives.
    await eventually(() => assert.ok(warnings.some(message => /harvest compensation kept the projection/.test(message))))
    assert.equal(h.credentials.records.has(GRANT_KEY), true)
    assert.equal((h.credentials.records.get(GRANT_KEY)!.payload as Record<string, unknown>).refresh, 'rt-foreign-grant')
  } finally {
    await h.close()
  }
})

test('compensation refuses to touch the projection when provenance is unknown (F2)', async () => {
  const h = await harnessWithManagedAnthropic()
  try {
    const warnings: string[] = []
    ;(h.ctx.logger as { warn: (message: string) => void }).warn = message => warnings.push(message)
    // The seam settled "authorized" but the projection holds no OAuth grant:
    // there is no payload this attempt can prove it committed.
    h.credentials.records.set(GRANT_KEY, { kind: 'grant', payload: { type: 'unknown-shape' } })
    const view = await h.service.beginAccountLogin('anthropic')
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'failed'))
    // Unknown provenance: no compensation delete, and the refusal is loud.
    await eventually(() => assert.ok(warnings.some(message => /harvest compensation refused/.test(message))))
    assert.equal(h.credentials.records.has(GRANT_KEY), true)
    assert.ok(warnings.some(message => /harvest compensation refused/.test(message)))
  } finally {
    await h.close()
  }
})

/**
 * F2 (step-1 removal window): land a native grant AFTER the decide's locked
 * compare resolves and BEFORE the delete — the exact gap the fix narrows.
 * On pre-fix code the delete runs unconditionally after the decide and
 * destroys the native grant; on fixed code the pre-delete re-read sees the
 * native payload and the delete is skipped.
 */
function landNativeAfterFirstModify(
  h: Harness,
  key: string,
  refresh: string,
): { landed: () => boolean } {
  let landed = false
  let modifies = 0
  const land = (): void => {
    if (landed) return
    landed = true
    h.credentials.records.set(key, {
      kind: 'grant',
      payload: { type: 'oauth', refresh, access: 'at-native-value', expires: 1_800_000_000_000 },
    })
  }
  const raw = h.credentials.raw
  const realModify = raw.modifyRecord.bind(raw)
  raw.modifyRecord = async (k: string, mutate: (current: any) => Promise<any>) => {
    const result = await realModify(k, mutate)
    if (k === key) {
      modifies += 1
      if (modifies === 1) land()
    }
    return result
  }
  return { landed: () => landed }
}

test('a native grant landing between decide and delete survives the demotion (step-1)', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    const native = landNativeAfterFirstModify(h, GRANT_KEY, 'rt-native-value')
    await h.service.fallbackToKeys('anthropic')
    // The decide matched this row's own payload, then the native sign-in's
    // grant landed before the delete: the pre-delete re-read must skip the
    // delete so the native record survives.
    assert.ok(native.landed())
    assert.equal(h.credentials.records.has(GRANT_KEY), true)
    assert.equal((h.credentials.records.get(GRANT_KEY)!.payload as Record<string, unknown>).refresh, 'rt-native-value')
  } finally {
    await h.close()
  }
})

test('without interleaving the demotion still deletes the projection (step-1 control)', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    await h.service.fallbackToKeys('anthropic')
    assert.equal(h.credentials.records.has(GRANT_KEY), false)
  } finally {
    await h.close()
  }
})

test('a native grant landing between the compensation decide and delete survives (step-1)', async () => {
  const h = await harnessWithManagedAnthropic()
  try {
    // Fill the pool so the harvest fails after reading the projection.
    const record = h.store.provider('anthropic')!
    while (record.keys.length < KEY_LIMIT) {
      record.keys.push({
        id: `k_fill_${record.keys.length}`,
        alias: `filler ${record.keys.length}`,
        ref: `FILLER_${record.keys.length}`,
        kind: 'api-key',
        enabled: true,
        createdAt: Date.now(),
        lastUsedAt: 0,
        cooldownUntil: 0,
        lastFailureAt: 0,
        lastFailureCode: '',
        failureLevel: 0,
        consecutiveFailures: 0,
        totalUses: 0,
        totalFailures: 0,
        valueMissing: false,
        importedFrom: null,
        oauth: null,
      })
    }
    h.credentials.records.set(GRANT_KEY, grantPayload())
    const native = landNativeAfterFirstModify(h, GRANT_KEY, 'rt-native-value')
    const view = await h.service.beginAccountLogin('anthropic')
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'failed'))
    // The compensation's decide matched this login's refresh, then the
    // native grant landed before the delete: the re-read skipped it and the
    // native record survived.
    assert.ok(native.landed())
    assert.equal(h.credentials.records.has(GRANT_KEY), true)
    assert.equal((h.credentials.records.get(GRANT_KEY)!.payload as Record<string, unknown>).refresh, 'rt-native-value')
  } finally {
    await h.close()
  }
})

/**
 * F1 (I-000090 residual): land a native grant in the one gap the seam's
 * primitives cannot close — after the final `projectionStillMatches` re-read
 * released the per-key lock and as the `deleteRecord` queue entry is taken.
 * The decision is already made, so the unconditional delete removes the
 * native grant. This test pins the exact documented outcome; when the seam
 * gains a compare-and-delete / versioned delete primitive (I-000090), the
 * assertion must flip to "the native grant survives".
 */
function landNativeOnDelete(h: Harness, key: string, refresh: string): { landed: () => boolean } {
  let landed = false
  const raw = h.credentials.raw
  const realDelete = raw.deleteRecord.bind(raw)
  raw.deleteRecord = async (k: string) => {
    if (k === key && !landed) {
      landed = true
      h.credentials.records.set(key, {
        kind: 'grant',
        payload: { type: 'oauth', refresh, access: 'at-native-value', expires: 1_800_000_000_000 },
      })
    }
    return realDelete(k)
  }
  return { landed: () => landed }
}

test('a native grant landing after the final comparison is still lost (I-000090 residual)', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    const native = landNativeOnDelete(h, GRANT_KEY, 'rt-native-value')
    await h.service.fallbackToKeys('anthropic')
    // The injection landed between the final re-read and the delete's own
    // queue entry: the compare had already passed and the seam offers no
    // conditional delete, so the native record is removed. Documented in
    // docs/known-limits.md and tracked as I-000090.
    assert.ok(native.landed())
    assert.equal(h.credentials.records.has(GRANT_KEY), false)
  } finally {
    await h.close()
  }
})

test('an oauth failure cools the account down and demotes the cascade to keys', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
    // The pi-ai ModelsError("oauth", …) shape pinned in tests/core.test.ts.
    ;(h.service as unknown as { markFailure: (p: string, k: string, f: unknown) => void })
      .markFailure('anthropic', rowId, { code: 'oauth', message: 'OAuth refresh failed for anthropic' })
    assert.ok(row.cooldownUntil > Date.now())
    await eventually(() => assert.equal(h.credentials.records.has(GRANT_KEY), false))
    // A plain key failure on an oauth row does not demote (only the pinned
    // code does), and api-key rows never demote.
    await h.service.activateAccount('anthropic', rowId)
    ;(h.service as unknown as { markFailure: (p: string, k: string, f: unknown) => void })
      .markFailure('anthropic', rowId, { code: 'RATE_LIMIT' })
    await new Promise(resolve => setTimeout(resolve, 20))
    assert.equal(h.credentials.records.has(GRANT_KEY), true)
  } finally {
    await h.close()
  }
})

// MF2: a real request served by the projected grant must attribute its
// oauth-coded failure to the owning account row, so the demotion branch is
// reachable from the stream path instead of being dead code.

test('an oauth-coded stream failure under an active projection cools the account and fails over to keys', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    // Public stream path: the request scope captures the projection owner,
    // then the stream finishes with the pi-ai oauth failure code.
    await consume(streamFailure(h, 'anthropic', 'session-oauth', { code: 'oauth', message: 'OAuth refresh failed for anthropic' }))
    const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
    assert.ok(row.cooldownUntil > Date.now(), 'the owning account row must be cooled')
    await eventually(() => assert.equal(h.credentials.records.has(GRANT_KEY), false))
    // The next selection lands on the broker key pool, not the demoted account.
    const selection = await h.service.selectKey('anthropic', 'session-oauth-next')
    assert.equal(selection.key!.kind, 'api-key')
  } finally {
    await h.close()
  }
})

test('a non-oauth stream failure on the same path does not demote the projection', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    await consume(streamFailure(h, 'anthropic', 'session-plain', { code: 'RATE_LIMIT', message: 'rate limited' }))
    const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
    assert.equal(row.cooldownUntil, 0)
    assert.equal(h.credentials.records.has(GRANT_KEY), true)
  } finally {
    await h.close()
  }
})

// Codex P2: symmetric to the failure attribution — a request served by the
// projected grant records its success on the owning account row
// (lastUsedAt/totalUses move, the failure streak resets).

test('a projection-served success records success on the owning account row (Codex P2)', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
    // A stale failure streak proves the success resets it.
    row.consecutiveFailures = 2
    const stream = h.service.streamListener(
      { provider: 'anthropic', model: 'model', sessionId: 'session-proj-success', messages: [] },
      async function* () {
        yield { type: 'finish', reason: { kind: 'stop' } }
      } as any,
    )
    await consume(stream)
    assert.equal(row.totalUses, 1)
    assert.ok(row.lastUsedAt > 0)
    assert.equal(row.consecutiveFailures, 0)
  } finally {
    await h.close()
  }
})

test('a projection-served request leaves the key pool untouched (C4)', async () => {
  // Round-5 finding C4: pi-ai serves the stored grant while a projection
  // exists, so selecting a key here would only mutate unused key state (the
  // cursor, lastUsedAt, and a sticky binding) on every OAuth-backed request.
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    const provider = h.store.provider('anthropic')!
    const pool = provider.keys.filter(key => key.kind === 'api-key')
    assert.ok(pool.length > 0, 'the pool must hold a key for the skip to be observable')
    const cursor = provider.cursor
    const lastUsed = pool.map(key => key.lastUsedAt)
    const stream = h.service.streamListener(
      { provider: 'anthropic', model: 'model', sessionId: 'session-proj-c4', messages: [] },
      async function* () {
        yield { type: 'finish', reason: { kind: 'stop' } }
      } as any,
    )
    await consume(stream)
    // No cursor advance, no lastUsedAt mutation, no sticky binding on any key.
    assert.equal(provider.cursor, cursor)
    assert.deepEqual(pool.map(key => key.lastUsedAt), lastUsed)
    assert.equal(h.store.binding('session-proj-c4', 'anthropic'), undefined)
    // The projection owner still records its own use.
    const owner = provider.keys.find(key => key.id === rowId)!
    assert.ok(owner.lastUsedAt > 0)
    assert.equal(owner.totalUses, 1)
  } finally {
    await h.close()
  }
})

test('a broker-key request still advances the key pool (C4)', async () => {
  // The C4 skip is scoped to projection-served requests: without a
  // projection the broker path selects, marks, and binds exactly as before.
  const h = await harnessWithManagedAnthropic()
  try {
    await h.service.addKey('anthropic', 'second', 'sk-ant-second')
    const provider = h.store.provider('anthropic')!
    const cursor = provider.cursor
    const selected = provider.keys[0]!
    const before = selected.lastUsedAt
    const stream = h.service.streamListener(
      { provider: 'anthropic', model: 'model', sessionId: 'session-key-c4', messages: [] },
      async function* () {
        // Resolve inside the wrapped scope so the broker marks this request as
        // having actually used a managed credential.
        await h.credentials.raw.resolve(provider.brokerRef)
        yield { type: 'finish', reason: { kind: 'stop' } }
      } as any,
    )
    await consume(stream)
    assert.notEqual(provider.cursor, cursor)
    assert.ok(selected.lastUsedAt > before)
    assert.equal(h.store.binding('session-key-c4', 'anthropic')!.keyId, selected.id)
  } finally {
    await h.close()
  }
})

/**
 * Hold one projection `deleteRecord` open (C1 ordering pin, round-5 finding
 * M3): the demotion cannot settle until `release()` runs, so a caller that
 * truly awaits `settleProjectionDemotion` stays pending while the gate is
 * shut.
 */
function deferProjectionDelete(h: Harness, key: string): { started: () => boolean; release: () => void } {
  const raw = h.credentials.raw
  const realDelete = raw.deleteRecord.bind(raw)
  let opened = false
  let open = (): void => {}
  const gate = new Promise<void>(resolve => {
    open = resolve
  })
  raw.deleteRecord = async (k: string) => {
    if (k === key && !opened) {
      opened = true
      await gate
    }
    return realDelete(k)
  }
  return { started: () => opened, release: () => open() }
}

test('an oauth-coded stream failure fails over to a key within the same request (C1)', async () => {
  // Round-5 finding C1: demoting the projection only helped a LATER request.
  // The failure must carry request-scoped evidence in the same linked form
  // the key paths produce, and the retry decision must wait for the demotion
  // to settle so the retry attempt actually resolves through the key pool.
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    const failure = { code: 'oauth', message: 'OAuth refresh failed for anthropic' }
    // The public stream path attributes the failure, cools the account, and
    // starts the demotion; the agent loop then forwards this exact failure
    // object to agent/request-error.
    await consume(streamFailure(h, 'anthropic', 'session-c1', failure))
    const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
    assert.ok(row.cooldownUntil > Date.now(), 'the owning account row must be cooled')

    let nextCalled = false
    const action = await h.service.requestErrorListener({
      provider: 'anthropic',
      turn: 1,
      step: 1,
      failure,
      signal: { aborted: false },
      agent: { session: { id: 'session-c1' } },
    } as unknown as RequestErrorPayload, async () => {
      nextCalled = true
      return undefined
    })
    // A retry is requested inside this same request/step.
    assert.deepEqual(action, { kind: 'retry' })
    assert.equal(nextCalled, false)
    // The retry decision waited for the demotion: the projection is gone, so
    // the retried attempt resolves through the key pool instead of the grant.
    assert.equal(h.credentials.records.has(GRANT_KEY), false)

    // The second attempt of the same step lands on a pool key.
    h.service.noteRequestStep({ agent: { session: { id: 'session-c1' } }, turn: 1, step: 1 }, 'anthropic')
    const retry = h.service.streamListener(
      { provider: 'anthropic', model: 'model', sessionId: 'session-c1', messages: [] },
      async function* () {
        await h.credentials.raw.resolve(h.store.provider('anthropic')!.brokerRef)
        yield { type: 'finish', reason: { kind: 'stop' } }
      } as any,
    )
    await consume(retry)
    const bound = h.store.binding('session-c1', 'anthropic')!
    assert.equal(h.store.provider('anthropic')!.keys.find(key => key.id === bound.keyId)!.kind, 'api-key')
    // The account stays demoted: recovery is manual.
    assert.equal(row.valueMissing, true)
  } finally {
    await h.close()
  }
})

test('the retry decision waits for a deferred projection demotion (C1 ordering)', async () => {
  // Round-5 finding M3: the C1 test above observes the ordering only after the
  // fact. Pin the `requestErrorListener` await itself — gate the demotion's
  // `deleteRecord`, fire the oauth failure, and prove the retry decision stays
  // pending (the grant still serves) until the deferred delete resolves.
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9' })
  let releaseDelete = (): void => {}
  try {
    await h.service.activateAccount('anthropic', rowId)
    const deferred = deferProjectionDelete(h, GRANT_KEY)
    releaseDelete = deferred.release
    const failure = { code: 'oauth', message: 'OAuth refresh failed for anthropic' }
    await consume(streamFailure(h, 'anthropic', 'session-c1-order', failure))
    // The demotion is in flight AND parked on the gate.
    await eventually(() => assert.equal(deferred.started(), true))
    assert.equal(h.credentials.records.has(GRANT_KEY), true)

    let settled = false
    const pending = h.service.requestErrorListener({
      provider: 'anthropic',
      turn: 1,
      step: 1,
      failure,
      signal: { aborted: false },
      agent: { session: { id: 'session-c1-order' } },
    } as unknown as RequestErrorPayload, async () => undefined).then(action => {
      settled = true
      return action
    })
    // Without the `await settleProjectionDemotion` the retry decision resolves
    // in microtasks; it must still be pending after a whole macrotask turn.
    await new Promise(resolve => setTimeout(resolve, 25))
    assert.equal(settled, false)
    // A retry started now would still resolve through the stored grant.
    assert.equal(h.credentials.records.has(GRANT_KEY), true)

    deferred.release()
    assert.deepEqual(await pending, { kind: 'retry' })
    assert.equal(h.credentials.records.has(GRANT_KEY), false)

    // The attempt this retry decision authorizes resolves through the pool.
    h.service.noteRequestStep({ agent: { session: { id: 'session-c1-order' } }, turn: 1, step: 1 }, 'anthropic')
    await consume(h.service.streamListener(
      { provider: 'anthropic', model: 'model', sessionId: 'session-c1-order', messages: [] },
      async function* () {
        await h.credentials.raw.resolve(h.store.provider('anthropic')!.brokerRef)
        yield { type: 'finish', reason: { kind: 'stop' } }
      } as any,
    ))
    const bound = h.store.binding('session-c1-order', 'anthropic')!
    assert.equal(h.store.provider('anthropic')!.keys.find(key => key.id === bound.keyId)!.kind, 'api-key')
  } finally {
    releaseDelete()
    await h.close()
  }
})

test('an oauth-coded stream failure with no usable pool key still delegates (C1)', async () => {
  // The C1 evidence is recorded only when the pool can serve the retry: with
  // no candidate, neither the demoted account nor a key can succeed, so the
  // retry would be a phantom loop and delegation stays the answer.
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    const provider = h.store.provider('anthropic')!
    for (const key of provider.keys) {
      if (key.kind !== 'oauth') key.enabled = false
    }
    h.store.touch()
    const failure = { code: 'oauth', message: 'OAuth refresh failed for anthropic' }
    await consume(streamFailure(h, 'anthropic', 'session-c1-empty', failure))
    let nextCalled = false
    const action = await h.service.requestErrorListener({
      provider: 'anthropic',
      turn: 1,
      step: 1,
      failure,
      signal: { aborted: false },
      agent: { session: { id: 'session-c1-empty' } },
    } as unknown as RequestErrorPayload, async () => {
      nextCalled = true
      return undefined
    })
    assert.equal(action, undefined)
    assert.equal(nextCalled, true)
  } finally {
    await h.close()
  }
})

test('an oauth-coded stream failure without an active projection attributes to nothing', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9' })
  try {
    // Seeded but never activated: no projection, no ownership, no demotion.
    await consume(streamFailure(h, 'anthropic', 'session-unowned', { code: 'oauth', message: 'OAuth refresh failed for anthropic' }))
    const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
    assert.equal(row.cooldownUntil, 0)
    const warnings = (h.service as unknown as { warnings: string[] }).warnings.join('\n')
    assert.equal(warnings.includes('demoting'), false)
  } finally {
    await h.close()
  }
})

test('record-updated rotations sync back into the owning account row', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    // pi-ai rotated the grant inside its own record (per-request refresh,
    // research resolve.js:62-94): the projection payload changed underneath.
    h.credentials.records.set(GRANT_KEY, {
      kind: 'grant',
      payload: { type: 'oauth', refresh: 'rt-seed-value', access: 'at-rotated', expires: 1_950_000_000_000, accountId: 'acc-9', email: 'dev@example.com' },
    })
    h.credentials.emitRecordUpdated(GRANT_KEY)
    const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
    await eventually(() => assert.equal(row.oauth!.expiresAt, 1_950_000_000_000))
    assert.equal(row.oauth!.accountId, 'acc-9')
  } finally {
    await h.close()
  }
})

// Round-2 review step 5: the rotation writes the plugin-scope record
// FIRST and commits the row's grantRef only after that write resolves. A
// failed write keeps the old, still-present ref, so Remove still deletes
// the live grant.

test('a failed rotation write keeps the old grantRef so Remove still deletes the live grant', async () => {
  const { h, rowId, grantRef: refA } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    // The plugin-scope write itself fails during the rotation echo.
    h.credentials.raw.failModifyRecord = true
    h.credentials.records.set(GRANT_KEY, {
      kind: 'grant',
      payload: { type: 'oauth', refresh: 'rt-rotate-fail', access: 'at-rotate-fail', expires: 1_950_000_000_000, accountId: 'acc-9', email: 'dev@example.com' },
    })
    h.credentials.emitRecordUpdated(GRANT_KEY)
    await new Promise(resolve => setTimeout(resolve, 40))
    const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
    // The row still points at the old, still-present record; the failed
    // generation's ref was never materialized.
    assert.equal(row.oauth!.grantRef, refA)
    assert.ok(h.credentials.records.has(refA))
    assert.equal(h.credentials.records.has(accountRef('anthropic', createHash('sha256').update('rt-rotate-fail').digest('hex').slice(0, 12))), false)
    // Remove still works against the old ref: the live grant goes away.
    h.credentials.raw.failModifyRecord = false
    await h.service.removeAccount('anthropic', rowId)
    assert.equal(h.credentials.records.has(refA), false)
    assert.equal(h.credentials.records.has(GRANT_KEY), false)
  } finally {
    await h.close()
  }
})

test('a rotated refresh token re-associates its row and syncs the rotated payload back (W1)', async () => {  const { h, rowId, grantRef: refA } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    // pi-ai rotated the refresh token inside its own record: the payload's
    // digest no longer names the row's grantRef.
    h.credentials.records.set(GRANT_KEY, {
      kind: 'grant',
      payload: { type: 'oauth', refresh: 'rt-rotated-token', access: 'at-rotated-token', expires: 1_950_000_000_000, accountId: 'acc-9', email: 'dev@example.com' },
    })
    h.credentials.emitRecordUpdated(GRANT_KEY)
    const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
    // The row is re-associated via the payload's identity metadata: the
    // grantRef re-hashes to the rotated refresh token. SF2: the superseded
    // generation's plugin-scope record is deleted once the new payload
    // persists, so the old refresh token cannot strand as an orphan.
    const newRef = accountRef('anthropic', createHash('sha256').update('rt-rotated-token').digest('hex').slice(0, 12))
    await eventually(() => {
      assert.equal(row.oauth!.grantRef, newRef)
      assert.equal(h.credentials.records.has(refA), false)
    })
    assert.equal(row.oauth!.accountId, 'acc-9')
    assert.equal(row.oauth!.email, 'dev@example.com')
    assert.equal(row.oauth!.expiresAt, 1_950_000_000_000)
    // The rotated payload itself was written back to the owning
    // plugin-scope grant record, so a later re-activation cannot resurrect
    // the stale harvest-time snapshot.
    const stored = h.credentials.records.get(newRef)!
    assert.equal(stored.kind, 'grant')
    assert.equal((stored.payload as Record<string, unknown>).refresh, 'rt-rotated-token')
    assert.equal((stored.payload as Record<string, unknown>).access, 'at-rotated-token')
    // The write-back is keys-manager/-scope, which the handler's
    // llm-pi-ai/-scope filter ignores — no handler re-entry, and no false
    // native-management or unrecognized-payload warning.
    await new Promise(resolve => setTimeout(resolve, 20))
    const warnings = (h.service as unknown as { warnings: string[] }).warnings.join('\n')
    assert.equal(warnings.includes('managed natively outside'), false)
    assert.equal(warnings.includes('unrecognized payload'), false)
  } finally {
    await h.close()
  }
})

/**
 * C6-1 test hook: defer the plugin-scope write for one key until released,
 * so a removal can be requested while the rotated-record write is in
 * flight. Everything else about the fake store is unchanged.
 */
function holdRotationWrite(h: Harness, key: string, options: { times?: number } = {}): {
  started: Promise<void>
  finished: Promise<void>
  release: () => void
} {
  const limit = options.times ?? Number.POSITIVE_INFINITY
  let held = 0
  let release!: () => void
  const gate = new Promise<void>(resolve => { release = resolve })
  let markStarted!: () => void
  const started = new Promise<void>(resolve => { markStarted = resolve })
  let markFinished!: () => void
  const finished = new Promise<void>(resolve => { markFinished = resolve })
  const raw = h.credentials.raw
  const realModify = raw.modifyRecord.bind(raw)
  raw.modifyRecord = async (k: string, mutate: (current: any) => Promise<any>) => {
    const park = k === key && held < limit
    const first = park && held === 0
    if (park) {
      // R5-MF1: a limit of 1 parks exactly the caller's write, so a second
      // writer of the same key (the settled harvest) lands first on purpose.
      held += 1
      if (first) markStarted()
      await gate
    }
    const result = await realModify(k, mutate)
    if (park && first) markFinished()
    return result
  }
  return { started, finished, release }
}

// C6-1 (P1): the reconciliation captures its owning row, then awaits a
// rotated-record write. A removeAccount / releaseProvider that lands in that
// window used to let the write recreate the record for a gone row — an
// orphaned refresh/access-token record nothing owns. The reconciliation now
// revalidates the row before and after the write, compensating with a delete
// when the account was removed. The normal rotation path (no race) is pinned
// by the W1 test above.

/**
 * C6-1/M3 deterministic control: resolve with the first record the seam
 * deletes after installation. The reconciliation's post-write continuation
 * always deletes exactly one grant record — the rotated generation (the
 * compensation branch) or the superseded generation (the commit branch) — so
 * the race tests can await the branch taken by name instead of a timer hop.
 */
function nextDeleteRecord(h: Harness): Promise<string> {
  return new Promise(resolve => {
    const raw = h.credentials.raw
    const realDelete = raw.deleteRecord.bind(raw)
    raw.deleteRecord = async (k: string) => {
      await realDelete(k)
      resolve(k)
    }
  })
}

/**
 * C6-1/I1 test hook: park the seam delete of one record until released, so a
 * multi-row release can be frozen between row X's grant delete and the
 * provider-record delete that ends the release.
 */
function holdDeleteRecord(h: Harness, key: string): {
  started: Promise<void>
  finished: Promise<void>
  release: () => void
} {
  let release!: () => void
  const gate = new Promise<void>(resolve => { release = resolve })
  let markStarted!: () => void
  const started = new Promise<void>(resolve => { markStarted = resolve })
  let markFinished!: () => void
  const finished = new Promise<void>(resolve => { markFinished = resolve })
  const raw = h.credentials.raw
  const realDelete = raw.deleteRecord.bind(raw)
  raw.deleteRecord = async (k: string) => {
    if (k === key) {
      markStarted()
      await gate
    }
    await realDelete(k)
    if (k === key) markFinished()
  }
  return { started, finished, release }
}

/**
 * R5-SF1 test hook: park one read of `key` and resolve it with the snapshot
 * the read observed when it STARTED, so a removal can complete inside the
 * read's in-flight window and the reader still sees the pre-removal record —
 * exactly what a real store read that began earlier returns.
 */
function holdStaleGrantRead(h: Harness, key: string, occurrence: number): {
  parked: Promise<void>
  release: () => void
} {
  let release!: () => void
  const gate = new Promise<void>(resolve => { release = resolve })
  let markParked!: () => void
  const parked = new Promise<void>(resolve => { markParked = resolve })
  const raw = h.credentials.raw
  const realRead = raw.readRecord.bind(raw)
  let seen = 0
  raw.readRecord = async (k: string) => {
    const snapshot = await realRead(k)
    if (k !== key) return snapshot
    seen += 1
    if (seen !== occurrence) return snapshot
    markParked()
    await gate
    return snapshot
  }
  return { parked, release }
}

test('a rotation write racing removeAccount leaves no orphan record (C6-1)', async () => {
  const { h, rowId, grantRef: seededRef } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    const rotatedRef = accountRef('anthropic', createHash('sha256').update('rt-raced-token').digest('hex').slice(0, 12))
    const held = holdRotationWrite(h, rotatedRef)
    // pi-ai rotates the grant; the echo's sync-back write is the deferred one.
    h.credentials.records.set(GRANT_KEY, grantPayload({ refresh: 'rt-raced-token', access: 'at-raced' }))
    h.credentials.emitRecordUpdated(GRANT_KEY)
    await held.started
    // The removal COMPLETES while that write is still in flight: the row and
    // its stored grant are already gone when the write finally lands.
    await h.service.removeAccount('anthropic', rowId)
    assert.equal(h.credentials.records.has(rotatedRef), false)
    // Await the reconciliation's continuation by name (M3): it always deletes
    // exactly one grant record — the rotated generation when it compensates,
    // the superseded one when it commits — so the branch taken is asserted
    // directly instead of waiting one timer hop.
    const continuationDelete = nextDeleteRecord(h)
    held.release()
    await held.finished
    assert.equal(await continuationDelete, rotatedRef)
    assert.equal(h.credentials.records.has(rotatedRef), false)
    // The removed account leaves no record behind — neither the rotated
    // generation nor its superseded seed, and not the projection.
    assert.equal(h.credentials.records.has(seededRef), false)
    assert.equal(h.credentials.records.has(GRANT_KEY), false)
    // Never resurrect the removed row.
    const providerRecord = h.store.provider('anthropic')!
    assert.equal(providerRecord.keys.some(key => key.id === rowId), false)
    assert.equal(providerRecord.keys.filter(key => key.kind === 'oauth').length, 0)
  } finally {
    await h.close()
  }
})

test('a rotation write racing releaseProvider leaves no orphan record (C6-1)', async () => {
  const { h, rowId, grantRef: seededRef } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    const rotatedRef = accountRef('anthropic', createHash('sha256').update('rt-raced-release').digest('hex').slice(0, 12))
    const held = holdRotationWrite(h, rotatedRef)
    h.credentials.records.set(GRANT_KEY, grantPayload({ refresh: 'rt-raced-release', access: 'at-raced-release' }))
    h.credentials.emitRecordUpdated(GRANT_KEY)
    await held.started
    // Release the whole provider while that write is still in flight; the
    // release completes before the write lands.
    await h.service.releaseProvider('anthropic')
    assert.equal(h.store.provider('anthropic'), undefined)
    assert.equal(h.credentials.records.has(rotatedRef), false)
    // Same named continuation as the removeAccount case (M3): the branch is
    // awaited through the record it deletes, not a timer hop.
    const continuationDelete = nextDeleteRecord(h)
    held.release()
    await held.finished
    assert.equal(await continuationDelete, rotatedRef)
    assert.equal(h.credentials.records.has(rotatedRef), false)
    assert.equal(h.credentials.records.has(seededRef), false)
    assert.equal(h.credentials.records.has(GRANT_KEY), false)
    assert.equal(h.store.provider('anthropic'), undefined)
    // No secret-bearing record outlives the released route.
    assert.equal([...h.credentials.records.keys()].filter(key => key.startsWith('keys-manager/')).length, 0)
  } finally {
    await h.close()
  }
})

// C6-1/I1: the release of a provider with more than one key is not atomic.
// `releaseLocked` deletes every row's credential first and the provider
// record last, and it never splices the rows, so while it awaits a later row
// the provider record and row X both still look live — even though row X's
// grant is already gone. A rotation write landing in that window used to pass
// the row-identity revalidation, commit `owner.oauth.grantRef = rotatedRef`
// and be orphaned by the release's final provider deletion (no crash needed;
// normal FIFO ordering reaches it). The revalidation is removal-aware now:
// a row is marked before its removal's first awaited delete and a row already
// flagged `valueMissing` is rejected.

test('a rotation write landing mid-release leaves no orphan record (C6-1/I1)', async () => {
  const { h, rowId: rowA, grantRef: seededA } = await harnessWithSeededAccount({
    accountId: 'acc-a', email: 'a@example.com', refresh: 'rt-seed-a',
  })
  try {
    // A second account keeps the release running past row A: the release
    // reaches row B's grant only after row A is fully processed.
    const rowB = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-b', email: 'b@example.com', refresh: 'rt-seed-b' })
    await h.service.activateAccount('anthropic', rowA)
    const rowAObject = h.store.provider('anthropic')!.keys.find(key => key.id === rowA)!
    const rotatedRef = accountRef('anthropic', createHash('sha256').update('rt-mid-release').digest('hex').slice(0, 12))
    const heldWrite = holdRotationWrite(h, rotatedRef)
    // pi-ai rotates account A's grant; the echo's sync-back write is parked.
    h.credentials.records.set(GRANT_KEY, grantPayload({ refresh: 'rt-mid-release', access: 'at-mid-release', accountId: 'acc-a', email: 'a@example.com' }))
    h.credentials.emitRecordUpdated(GRANT_KEY)
    await heldWrite.started

    // Park the release on row B's grant delete. By then row A's projection
    // and grant are deleted and row A is flagged, while the provider record
    // (deleted last) still exists — the exact mid-release window.
    const heldDelete = holdDeleteRecord(h, rowB.grantRef)
    const release = h.service.releaseProvider('anthropic')
    await heldDelete.started
    assert.notEqual(h.store.provider('anthropic'), undefined)
    assert.equal(h.credentials.records.has(seededA), false)
    assert.equal(h.credentials.records.has(GRANT_KEY), false)

    // The parked rotation write now lands inside that window.
    heldWrite.release()
    await heldWrite.finished
    // Removal-aware revalidation: the write must not be committed, and the
    // record it wrote must be compensated. The row is never resurrected.
    await eventually(() => assert.equal(h.credentials.records.has(rotatedRef), false))
    assert.equal(rowAObject.oauth!.grantRef, seededA)

    // Finish the release; the route and every manager record are gone.
    heldDelete.release()
    await heldDelete.finished
    await release
    assert.equal(h.store.provider('anthropic'), undefined)
    assert.equal(h.credentials.records.has(rotatedRef), false)
    assert.equal([...h.credentials.records.keys()].filter(key => key.startsWith('keys-manager/')).length, 0)
  } finally {
    await h.close()
  }
})

// Round-9 finding P1: reconciliation is fire-and-forget, so two refresh
// echoes for one account arriving before the first write-back settles used to
// run concurrently. Each captured the same old `grantRef`, the writes
// completed out of order, and the older callback committed its generation
// after the newer one — moving the row onto a stale ref and leaving the newer
// record unreachable by normal removal. The bodies are now chained per
// provider and a commit whose observed generation was superseded is rejected
// (the write it made is cleaned up).

test('out-of-order rotation echoes keep the newest generation and leave no unreachable record (P1)', async () => {
  const { h, rowId, grantRef: seededRef } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
    const olderRef = accountRef('anthropic', createHash('sha256').update('rt-gen-old').digest('hex').slice(0, 12))
    const newerRef = accountRef('anthropic', createHash('sha256').update('rt-gen-new').digest('hex').slice(0, 12))
    // Park the OLD generation's write-back so the interleaving is exact: the
    // newer echo's body would run and commit first on the unfixed tree.
    const heldOlder = holdRotationWrite(h, olderRef)
    h.credentials.records.set(GRANT_KEY, grantPayload({ refresh: 'rt-gen-old', access: 'at-gen-old', accountId: 'acc-9', email: 'dev@example.com' }))
    h.credentials.emitRecordUpdated(GRANT_KEY)
    await heldOlder.started
    // pi-ai refreshes again before the first sync-back settles.
    h.credentials.records.set(GRANT_KEY, grantPayload({ refresh: 'rt-gen-new', access: 'at-gen-new', accountId: 'acc-9', email: 'dev@example.com' }))
    h.credentials.emitRecordUpdated(GRANT_KEY)
    // Give the newer echo every chance to overtake the parked body without
    // releasing it — on the unfixed tree it commits here, out of order.
    await new Promise(resolve => setTimeout(resolve, 25))
    heldOlder.release()
    await heldOlder.finished
    // The held write's continuation (row commit) lands a few microtasks after
    // the seam write resolves; give it a turn so the assertion below sees the
    // settled row, not the mid-flight one.
    await new Promise(resolve => setTimeout(resolve, 20))

    await eventually(() => assert.equal(row.oauth!.grantRef, newerRef))
    // The projection plus the newest generation are the only grant records:
    // the older generation was cleaned up instead of stranded.
    assert.deepEqual(
      [...h.credentials.records.keys()].filter(key => key.startsWith('keys-manager/')),
      [newerRef],
    )
    assert.equal(h.credentials.records.has(olderRef), false)
    assert.equal(h.credentials.records.has(seededRef), false)
    const newest = h.credentials.records.get(newerRef)!
    assert.equal((newest.payload as Record<string, unknown>).refresh, 'rt-gen-new')
    // Removal reaches the record the row names, so nothing is left behind.
    await h.service.removeAccount('anthropic', rowId)
    assert.equal(h.credentials.records.has(newerRef), false)
    assert.equal([...h.credentials.records.keys()].filter(key => key.startsWith('keys-manager/')).length, 0)
  } finally {
    await h.close()
  }
})

test('sequential rotation echoes still sync each generation in order (P1)', async () => {
  const { h, rowId, grantRef: seededRef } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
    const refOne = accountRef('anthropic', createHash('sha256').update('rt-seq-one').digest('hex').slice(0, 12))
    const refTwo = accountRef('anthropic', createHash('sha256').update('rt-seq-two').digest('hex').slice(0, 12))
    h.credentials.records.set(GRANT_KEY, grantPayload({ refresh: 'rt-seq-one', access: 'at-seq-one', accountId: 'acc-9', email: 'dev@example.com' }))
    h.credentials.emitRecordUpdated(GRANT_KEY)
    await eventually(() => assert.equal(row.oauth!.grantRef, refOne))
    assert.equal(h.credentials.records.has(seededRef), false)
    h.credentials.records.set(GRANT_KEY, grantPayload({ refresh: 'rt-seq-two', access: 'at-seq-two', accountId: 'acc-9', email: 'dev@example.com' }))
    h.credentials.emitRecordUpdated(GRANT_KEY)
    await eventually(() => assert.equal(row.oauth!.grantRef, refTwo))
    assert.equal(h.credentials.records.has(refOne), false)
    assert.deepEqual(
      [...h.credentials.records.keys()].filter(key => key.startsWith('keys-manager/')),
      [refTwo],
    )
    const stored = h.credentials.records.get(refTwo)!
    assert.equal((stored.payload as Record<string, unknown>).refresh, 'rt-seq-two')
  } finally {
    await h.close()
  }
})

// Round-5 review (R5-MF1): the P1 superseded-commit cleanup deletes the
// generation the reconciliation itself wrote. A settled harvest can adopt that
// very generation into the row while the cleanup's staleness probe is in
// flight — the harvest re-authenticates the same account and its committed
// refresh token hashes to the parked ref, so the row's `grantRef` moves onto
// the record the reconciler is about to delete. Deleting it destroys the
// account's own live grant: the row names a record nothing serves and Remove
// can no longer reach it. The cleanup therefore keeps a ref that a live row
// still references.

test('the superseded cleanup keeps a grant the settled harvest adopted (R5-MF1)', async () => {
  const { h, rowId, grantRef: seededRef } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
    const adoptedRef = accountRef('anthropic', createHash('sha256').update('rt-adopted-generation').digest('hex').slice(0, 12))
    // Only the reconciler's write is parked (times: 1): the harvest's write of
    // the same generation must land so it can adopt the ref first.
    const held = holdRotationWrite(h, adoptedRef, { times: 1 })
    h.credentials.records.set(GRANT_KEY, grantPayload({
      refresh: 'rt-adopted-generation',
      access: 'at-adopted-generation',
      accountId: 'acc-9',
      email: 'dev@example.com',
    }))
    h.credentials.emitRecordUpdated(GRANT_KEY)
    await held.started
    // The settled harvest for the same account commits the same generation,
    // adopts it into the row and claims a newer ownership generation.
    const view = await h.service.beginAccountLogin('anthropic')
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'ready'))
    assert.equal(row.oauth!.grantRef, adoptedRef)
    // The reconciler now resumes and sees its observed generation superseded.
    // Await its per-provider chain so the branch taken is observed, not a
    // timer hop away.
    const chain = (h.service as unknown as { grantReconciliations: Map<string, Promise<void>> })
      .grantReconciliations.get('anthropic')
    held.release()
    await held.finished
    if (chain !== undefined) await chain
    // The cleanup must keep the record the row serves.
    assert.equal(row.oauth!.grantRef, adoptedRef)
    assert.equal(h.credentials.records.has(adoptedRef), true)
    const stored = h.credentials.records.get(adoptedRef)!
    assert.equal((stored.payload as Record<string, unknown>).refresh, 'rt-adopted-generation')
    assert.equal((stored.payload as Record<string, unknown>).access, 'at-adopted-generation')
    // No unreachable record: the harvest-cleaned seed is gone, and the adopted
    // generation is the only plugin-scope record left.
    assert.equal(h.credentials.records.has(seededRef), false)
    assert.deepEqual(
      [...h.credentials.records.keys()].filter(key => key.startsWith('keys-manager/')),
      [adoptedRef],
    )
    // Removal reaches the record the row names — nothing was stranded.
    await h.service.removeAccount('anthropic', rowId)
    assert.equal(h.credentials.records.has(adoptedRef), false)
  } finally {
    await h.close()
  }
})

// Round-5 review (R5-SF1): the removal-aware revalidation ran right after the
// plugin-scope write, but the commit lands after a SECOND awaited credential
// read (the generation staleness probe). A removal that completes during that
// read is invisible to the earlier check, and the stale probe can still
// return the pre-removal record — so the reconciliation used to commit
// `grantRef` onto a detached row and strand the record it wrote. The check
// runs again immediately before the commit and compensates the write.

test('a removal landing inside the final staleness read leaves no orphan rotation record (R5-SF1)', async () => {
  const { h, rowId, grantRef: seededRef } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
    const rotatedRef = accountRef('anthropic', createHash('sha256').update('rt-late-removal').digest('hex').slice(0, 12))
    // The second read is the staleness probe; it resolves with the snapshot it
    // started from, so the removal below cannot invalidate it.
    const heldRead = holdStaleGrantRead(h, GRANT_KEY, 2)
    h.credentials.records.set(GRANT_KEY, grantPayload({
      refresh: 'rt-late-removal',
      access: 'at-late-removal',
      accountId: 'acc-9',
      email: 'dev@example.com',
    }))
    h.credentials.emitRecordUpdated(GRANT_KEY)
    await heldRead.parked
    // The removal completes while that probe is still in flight.
    await h.service.removeAccount('anthropic', rowId)
    assert.equal(h.store.provider('anthropic')!.keys.some(key => key.id === rowId), false)
    heldRead.release()
    // The stale probe cannot prove the row is gone, so the check before the
    // commit must: no grantRef commit onto the detached row, and the record
    // this reconciliation wrote is compensated.
    await eventually(() => assert.equal(h.credentials.records.has(rotatedRef), false))
    assert.equal(row.oauth!.grantRef, seededRef)
    assert.equal(h.store.provider('anthropic')!.keys.some(key => key.id === rowId), false)
    assert.equal([...h.credentials.records.keys()].filter(key => key.startsWith('keys-manager/')).length, 0)
  } finally {
    await h.close()
  }
})

// Round-7 re-review minor: removeOAuthGrant marks the row before its first
// awaited delete so a rotation write landing mid-removal is rejected. When
// that delete THROWS, though, the removal never completes — removeAccount /
// deleteKey rethrow before splicing, a release before its final provider
// delete — so the row is still live and still managed. The mark must not
// outlive the failed removal: keeping it skipped rotation sync for a serving
// row until a restart, which the old "never cleared is safe" comment claimed
// could not happen.

test('a removal whose grant delete throws clears the retiring mark (R7 minor)', async () => {
  const { h, rowId, grantRef } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    // Fail exactly this row's grant delete, once: the projection delete that
    // precedes it succeeds, so the removal reaches the row's own await.
    const raw = h.credentials.raw
    const realDelete = raw.deleteRecord.bind(raw)
    let failures = 1
    raw.deleteRecord = async (key: string): Promise<void> => {
      if (key === grantRef && failures > 0) {
        failures -= 1
        throw new Error('credential store locked')
      }
      return realDelete(key)
    }
    await assert.rejects(h.service.removeAccount('anthropic', rowId), /credential store locked/)
    // The failed removal left a live, still-managed row and its grant.
    const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)
    assert.ok(row, 'the row survives the failed removal')
    assert.equal(h.credentials.records.has(grantRef), true)
    // Recovery runs through the public re-activation path. After it, a
    // rotation echo must sync into the row again — with a stale retiring
    // mark the echo is silently skipped and the grantRef never moves.
    raw.deleteRecord = realDelete
    await h.service.activateAccount('anthropic', rowId)
    assert.equal(row!.valueMissing, false)
    const rotatedRef = accountRef('anthropic', createHash('sha256').update('rt-after-failed-remove').digest('hex').slice(0, 12))
    h.credentials.records.set(GRANT_KEY, grantPayload({
      refresh: 'rt-after-failed-remove',
      access: 'at-after-failed-remove',
      accountId: 'acc-9',
      email: 'dev@example.com',
    }))
    h.credentials.emitRecordUpdated(GRANT_KEY)
    await eventually(() => assert.equal(row!.oauth!.grantRef, rotatedRef))
  } finally {
    await h.close()
  }
})

// F1 (I-000081): an echo-served rotation whose payload matches a pool row
// must REGISTER that row as the projection owner. After a restart the pool
// row is hydrated but no in-process login or activation ran, so nothing
// else claims the owner; without the claim, request attribution
// (oauthOwnerFor), cooling, and demotion all point nowhere while the
// projection serves every request.

test('an echo rotation with no in-process owner registers the matched row as the projection owner (I-000081)', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    // Post-restart shape: the row exists but nothing projected it in this
    // process (no activation, no login). pi-ai then rewrites its own record
    // with a rotated token and the reconciler sees the echo.
    h.credentials.records.set(GRANT_KEY, {
      kind: 'grant',
      payload: { type: 'oauth', refresh: 'rt-echo-rotated', access: 'at-echo-rotated', expires: 1_950_000_000_000, accountId: 'acc-9', email: 'dev@example.com' },
    })
    h.credentials.emitRecordUpdated(GRANT_KEY)
    const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
    const rotatedRef = accountRef('anthropic', createHash('sha256').update('rt-echo-rotated').digest('hex').slice(0, 12))
    await eventually(() => assert.equal(row.oauth!.grantRef, rotatedRef))
    // Public failure path: the projection now serves requests, so an
    // oauth-coded stream failure must attribute to THIS row — cool it,
    // demote the projection, and fail over to the key pool. That path is
    // reachable only through the registered owner.
    await consume(streamFailure(h, 'anthropic', 'session-echo-owner', { code: 'oauth', message: 'OAuth refresh failed for anthropic' }))
    assert.ok(row.cooldownUntil > Date.now(), 'the echo-registered owner must be cooled')
    await eventually(() => assert.equal(h.credentials.records.has(GRANT_KEY), false))
    const selection = await h.service.selectKey('anthropic', 'session-echo-owner-next')
    assert.equal(selection.key!.kind, 'api-key')
  } finally {
    await h.close()
  }
})

test('a foreign echo payload is never adopted as the projection owner (I-000081 guard)', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    // A payload matching no pool row: the round-2 warn-and-clear path must
    // survive F1 — ownership is never adopted for a foreign grant.
    h.credentials.records.set(GRANT_KEY, {
      kind: 'grant',
      payload: { type: 'oauth', refresh: 'rt-foreign-echo', access: 'at-foreign-echo', expires: 1_950_000_000_000, accountId: 'acc-foreign', email: 'foreign@example.com' },
    })
    h.credentials.emitRecordUpdated(GRANT_KEY)
    const warnings = (): string => (h.service as unknown as { warnings: string[] }).warnings.join('\n')
    await eventually(() => assert.match(warnings(), /managed natively outside/))
    // Attribution resolved to nothing: an oauth-coded stream failure after
    // the foreign echo must not cool or demote the previously active row.
    await consume(streamFailure(h, 'anthropic', 'session-foreign-echo', { code: 'oauth', message: 'OAuth refresh failed for anthropic' }))
    const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
    assert.equal(row.cooldownUntil, 0)
    assert.equal(h.credentials.records.has(GRANT_KEY), true)
  } finally {
    await h.close()
  }
})

test('rotation-sync email fallback skips accountId-bearing rows (harvestLogin parity)', async () => {
  const { h, rowId: idA, grantRef: refA } = await harnessWithSeededAccount({ accountId: 'acc-a', email: 'shared@example.com', refresh: 'rt-a', access: 'at-a' })
  try {
    const { rowId: idB, grantRef: refB } = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-b', email: 'shared@example.com', refresh: 'rt-b', access: 'at-b' })
    const warnings = (): string =>
      (h.service as unknown as { warnings: string[] }).warnings.join('\n')
    // A rotation echo whose payload accountId matches neither row must not
    // be swallowed by the shared email: both rows are accountId-bearing, so
    // the email-only fallback stays guarded exactly as harvestLogin's.
    h.credentials.records.set(GRANT_KEY, {
      kind: 'grant',
      payload: { type: 'oauth', refresh: 'rt-echo-third', access: 'at-echo-third', expires: 1_950_000_000_000, accountId: 'acc-neither', email: 'shared@example.com' },
    })
    h.credentials.emitRecordUpdated(GRANT_KEY)
    await eventually(() => assert.match(warnings(), /managed natively outside/))
    const rowA = h.store.provider('anthropic')!.keys.find(key => key.id === idA)!
    const rowB = h.store.provider('anthropic')!.keys.find(key => key.id === idB)!
    // No owner attribution: neither row was re-pointed or synced.
    assert.equal(rowA.oauth!.grantRef, refA)
    assert.equal(rowA.oauth!.expiresAt, undefined)
    assert.equal(rowB.oauth!.grantRef, refB)
    assert.equal(rowB.oauth!.expiresAt, undefined)

    // A payload with no accountId still resolves through the email fallback
    // onto the one row that never carried an accountId.
    const seededC = seedOAuthAccount(h, 'anthropic', { email: 'shared@example.com', refresh: 'rt-c', access: 'at-c' })
    h.credentials.records.set(GRANT_KEY, {
      kind: 'grant',
      payload: { type: 'oauth', refresh: 'rt-c-rotated', access: 'at-c-rotated', expires: 1_960_000_000_000, email: 'shared@example.com' },
    })
    h.credentials.emitRecordUpdated(GRANT_KEY)
    const rowC = h.store.provider('anthropic')!.keys.find(key => key.id === seededC.rowId)!
    const refC = accountRef('anthropic', createHash('sha256').update('rt-c-rotated').digest('hex').slice(0, 12))
    await eventually(() => assert.equal(rowC.oauth!.grantRef, refC))
    assert.equal(rowC.oauth!.expiresAt, 1_960_000_000_000)
    // The payload was written back to the owning row's grant record, and the
    // accountId-bearing rows stayed untouched.
    const stored = h.credentials.records.get(refC)!
    assert.equal((stored.payload as Record<string, unknown>).refresh, 'rt-c-rotated')
    assert.equal(rowA.oauth!.grantRef, refA)
    assert.equal(rowB.oauth!.grantRef, refB)
  } finally {
    await h.close()
  }
})

// Round-8 review (I-000107): the guarded email fallback must be a FALLBACK.
// With two rows sharing a login email — an earlier email-only row and a later
// row carrying the exact accountId — the exact match wins regardless of array
// order, so the rotated grant is never written into the wrong account.

test('rotation-sync prefers an exact accountId over an earlier email-only row (I-000107)', async () => {
  const h = await harnessWithManagedAnthropic()
  try {
    // Seeded first, so it precedes the exact match in the row array.
    const emailOnly = seedOAuthAccount(h, 'anthropic', { email: 'shared@example.com', refresh: 'rt-email-only', access: 'at-email-only' })
    const exact = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-b', email: 'shared@example.com', refresh: 'rt-b', access: 'at-b' })
    const rotatedRef = accountRef('anthropic', createHash('sha256').update('rt-rotated-b').digest('hex').slice(0, 12))
    h.credentials.records.set(GRANT_KEY, {
      kind: 'grant',
      payload: { type: 'oauth', refresh: 'rt-rotated-b', access: 'at-rotated-b', expires: 1_960_000_000_000, accountId: 'acc-b', email: 'shared@example.com' },
    })
    h.credentials.emitRecordUpdated(GRANT_KEY)
    const provider = h.store.provider('anthropic')!
    const emailOnlyRow = provider.keys.find(key => key.id === emailOnly.rowId)!
    const exactRow = provider.keys.find(key => key.id === exact.rowId)!
    await eventually(() => assert.equal(exactRow.oauth!.grantRef, rotatedRef))
    // The exact owner was synced; the email-only row was never repointed.
    assert.equal(emailOnlyRow.oauth!.grantRef, emailOnly.grantRef)
    assert.equal(emailOnlyRow.oauth!.expiresAt, undefined)
    assert.ok(h.credentials.records.has(emailOnly.grantRef), 'the email-only row keeps its own grant')
    // The exact owner's superseded generation is gone, its record holds the
    // rotated payload.
    assert.equal(h.credentials.records.has(exact.grantRef), false)
    const stored = h.credentials.records.get(rotatedRef)!
    assert.equal((stored.payload as Record<string, unknown>).refresh, 'rt-rotated-b')
    // The fallback itself still works when no exact row exists (single
    // email-only row, payload without accountId).
    const fallback = seedOAuthAccount(h, 'anthropic', { email: 'fallback@example.com', refresh: 'rt-fallback', access: 'at-fallback' })
    const fallbackRef = accountRef('anthropic', createHash('sha256').update('rt-fallback-rotated').digest('hex').slice(0, 12))
    h.credentials.records.set(GRANT_KEY, {
      kind: 'grant',
      payload: { type: 'oauth', refresh: 'rt-fallback-rotated', access: 'at-fallback-rotated', expires: 1_970_000_000_000, email: 'fallback@example.com' },
    })
    h.credentials.emitRecordUpdated(GRANT_KEY)
    const fallbackRow = provider.keys.find(key => key.id === fallback.rowId)!
    await eventually(() => assert.equal(fallbackRow.oauth!.grantRef, fallbackRef))
  } finally {
    await h.close()
  }
})

test('a re-login with a changed refresh token removes the superseded grant record (W2)', async () => {
  const h = await harnessWithManagedAnthropic()
  try {
    h.credentials.records.set(GRANT_KEY, grantPayload())
    const first = await h.service.beginAccountLogin('anthropic')
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await eventually(() => assert.equal(h.service.getAccountAttempt(first.id)!.status, 'ready'))
    const row = h.store.provider('anthropic')!.keys.find(key => key.kind === 'oauth')!
    const firstRef = row.oauth!.grantRef
    assert.ok(h.credentials.records.has(firstRef))

    // Re-login: pi-ai committed a fresh grant with a rotated refresh token,
    // so harvest hashes a different ref for the same account (matched by
    // accountId).
    h.credentials.records.set(GRANT_KEY, grantPayload({ refresh: 'rt-relogin-value', access: 'at-relogin' }))
    const second = await h.service.beginAccountLogin('anthropic')
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await eventually(() => assert.equal(h.service.getAccountAttempt(second.id)!.status, 'ready'))
    const secondRef = row.oauth!.grantRef
    assert.notEqual(secondRef, firstRef)
    // The superseded grant payload is gone; the new one is in place, and
    // the re-login kept exactly one account row.
    assert.equal(h.credentials.records.has(firstRef), false)
    assert.ok(h.credentials.records.has(secondRef))
    assert.equal(h.store.provider('anthropic')!.keys.filter(key => key.kind === 'oauth').length, 1)
  } finally {
    await h.close()
  }
})

test('a login lands its account as the active projection', async () => {
  const h = await harnessWithManagedAnthropic()
  try {
    h.credentials.records.set(GRANT_KEY, grantPayload())
    const view = await h.service.beginAccountLogin('anthropic', 'Work account')
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'ready'))
    const row = h.store.provider('anthropic')!.keys.find(key => key.kind === 'oauth')!
    // The logged-in grant already IS the projection (pi-ai wrote it), so a
    // rotation right after login must sync into the new row.
    h.credentials.records.set(GRANT_KEY, grantPayload({ expires: 1_960_000_000_000 }))
    h.credentials.emitRecordUpdated(GRANT_KEY)
    await eventually(() => assert.equal(row.oauth!.expiresAt, 1_960_000_000_000))
  } finally {
    await h.close()
  }
})

test('an out-of-band account change surfaces a native-management warning', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9' })
  try {
    const pendingWarnings = (): string =>
      (h.service as unknown as { warnings: string[] }).warnings.join('\n')
    // Someone signed a different account in through another surface: no row
    // owns that payload and the manager did not write the projection.
    h.credentials.records.set(GRANT_KEY, {
      kind: 'grant',
      payload: { type: 'oauth', refresh: 'rt-other-account', access: 'at-other', expires: 1_800_000_000_000, accountId: 'acc-out-of-band' },
    })
    h.credentials.emitRecordUpdated(GRANT_KEY)
    await eventually(() => {
      const warnings = pendingWarnings()
      assert.match(warnings, /anthropic/)
      assert.match(warnings, /native/i)
    })
    // An api-key record landing on an account-managed route is the same story.
    h.credentials.records.set(GRANT_KEY, { kind: 'api-key', key: 'sk-native' })
    h.credentials.emitRecordUpdated(GRANT_KEY)
    await eventually(() => assert.match(pendingWarnings(), /natively managed API-key/i))
    // The warnings ride the next state response.
    assert.match(h.service.buildState().warnings.join('\n'), /native/i)
    // The manager's own fallback deletion is not a warning.
    await h.service.activateAccount('anthropic', rowId)
    await h.service.fallbackToKeys('anthropic')
    assert.equal(h.service.buildState().warnings.join('\n').includes('native'), false)
  } finally {
    await h.close()
  }
})

/**
 * I-1 pin: the fake seam now echoes deletions through
 * `credentials/record-updated` like the real store does. The manager's own
 * fallbackToKeys deletion arrives as that event and must not read back as an
 * out-of-band removal; the guard is one-shot, so a later genuinely
 * out-of-band removal still warns.
 */
test('a fallback deletion echoed as record-updated stays silent and keeps the cascade demoted', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9' })
  try {
    const pendingWarnings = (): string =>
      (h.service as unknown as { warnings: string[] }).warnings.join('\n')
    await h.service.activateAccount('anthropic', rowId)
    // fallbackToKeys deletes the projection; the seam echoes the deletion.
    // The echoed reconciliation round must not produce the out-of-band
    // warning and must not flip the account row's missing marker.
    await h.service.fallbackToKeys('anthropic')
    await eventually(() => assert.equal(h.credentials.records.has(GRANT_KEY), false))
    await new Promise(resolve => setTimeout(resolve, 20))
    assert.equal(pendingWarnings().includes('removed outside Keys Manager'), false)
    // Cascade skip behavior holds: the account row stays demoted, so
    // selection resolves through the API-key pool, not the deleted
    // projection's account.
    const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
    assert.equal(row.valueMissing, true)
    const selection = await h.service.selectKey('anthropic', 'session-fallback-echo')
    assert.equal(selection.key!.kind, 'api-key')
    // The guard is one-shot: after re-activation, a genuinely out-of-band
    // removal still surfaces the warning.
    await h.service.activateAccount('anthropic', rowId)
    h.credentials.records.delete(GRANT_KEY)
    h.credentials.emitRecordUpdated(GRANT_KEY)
    await eventually(() => assert.match(pendingWarnings(), /removed outside Keys Manager/))
  } finally {
    await h.close()
  }
})

// Round-31 review (P1): a deletion reconciliation reads the projection from
// outside the mutation queue, so an OAuth harvest (which claims on the
// mutation queue) can commit and claim a newer projection while that read is
// in flight. The read then answers a stale absence; deciding the removal on it
// deleted the NEWER owner claim and rebound the broker over a projection that
// was still serving.

test('a deletion read superseded by a newer claim leaves the newer owner and projection alone (P1)', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    const pendingWarnings = (): string =>
      (h.service as unknown as { warnings: string[] }).warnings.join('\n')
    await h.service.activateAccount('anthropic', rowId)
    const other = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-other', email: 'other@example.com', refresh: 'rt-other-value' })
    // Park the removal echo's read once it has begun. The projection is already
    // gone, so its snapshot is the stale `undefined` the decision is made on.
    const raw = h.credentials.raw
    const realRead = raw.readRecord.bind(raw)
    let releaseRead!: () => void
    const gate = new Promise<void>(resolve => { releaseRead = resolve })
    let markParked!: () => void
    const parked = new Promise<void>(resolve => { markParked = resolve })
    let parkedOnce = false
    raw.readRecord = async (key: string) => {
      const snapshot = await realRead(key)
      if (parkedOnce || key !== GRANT_KEY || snapshot !== undefined) return snapshot
      parkedOnce = true
      markParked()
      await gate
      return snapshot
    }
    // Out-of-band removal: the projection is gone when that read starts.
    h.credentials.records.delete(GRANT_KEY)
    h.credentials.emitRecordUpdated(GRANT_KEY)
    await parked
    // A sign-in harvest commits a newer projection and claims it while the
    // deletion's read is still in flight.
    h.credentials.records.set(GRANT_KEY, grantPayload({
      refresh: 'rt-other-value',
      accountId: 'acc-other',
      email: 'other@example.com',
    }))
    const view = await h.service.beginAccountLogin('anthropic')
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'ready'))
    releaseRead()
    await drainGrantChain(h, 'anthropic')
    // The stale absence decided nothing: the newer claim still owns the route,
    // its projection still serves, and the broker was not bound over it.
    assert.equal(h.credentials.records.has(GRANT_KEY), true)
    const view2 = h.service.getState().providers.find(entry => entry.provider === 'anthropic')!
    assert.equal(view2.keys.find(key => key.id === other.rowId)!.projected, true)
    assert.equal(h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!.valueMissing, false)
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv, undefined)
    assert.equal(pendingWarnings().includes('removed outside Keys Manager'), false)
  } finally {
    await h.close()
  }
})

test('an expired intentional-removal marker no longer masks an out-of-band removal (W5)', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9' })
  try {
    const pendingWarnings = (): string =>
      (h.service as unknown as { warnings: string[] }).warnings.join('\n')
    await h.service.activateAccount('anthropic', rowId)
    // Age the pending marker past its TTL window: whatever the echo
    // scheduling, an entry this old can no longer absorb a removal echo —
    // silence is bounded in time, not decided by a microtask race.
    const markers = (h.service as unknown as { intentionalProjectionRemovals: Map<string, number> }).intentionalProjectionRemovals
    markers.set('anthropic', Date.now() - 6_000)
    h.credentials.records.delete(GRANT_KEY)
    h.credentials.emitRecordUpdated(GRANT_KEY)
    await eventually(() => assert.match(pendingWarnings(), /removed outside Keys Manager/))
    // The expired marker was consumed for hygiene.
    assert.equal(markers.has('anthropic'), false)
  } finally {
    await h.close()
  }
})

// Round-7 review (R7-SF2): the intentional-removal marker is set just before
// `deleteRecord` because the removal's own echo must stay silent. A delete
// that THROWS never removed anything, so its marker must be revoked — left in
// place it would consume an unrelated out-of-band removal as the manager's own
// for the whole TTL, hiding the warning, the missing mark, and the stale owner.

test('a failed projection delete does not mask a later out-of-band removal (R7-SF2)', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9' })
  try {
    const pendingWarnings = (): string =>
      (h.service as unknown as { warnings: string[] }).warnings.join('\n')
    const markers = (h.service as unknown as { intentionalProjectionRemovals: Map<string, number> }).intentionalProjectionRemovals
    await h.service.activateAccount('anthropic', rowId)
    h.credentials.raw.failDeleteRecord = true
    await assert.rejects(() => h.service.fallbackToKeys('anthropic'), /credential store locked/)
    h.credentials.raw.failDeleteRecord = false
    // The failed delete produced no echo and no removal: its marker is gone.
    assert.equal(markers.has('anthropic'), false, 'the failed call revoked its marker')
    // A genuine out-of-band removal inside the TTL still surfaces.
    h.credentials.records.delete(GRANT_KEY)
    h.credentials.emitRecordUpdated(GRANT_KEY)
    await eventually(() => assert.match(pendingWarnings(), /removed outside Keys Manager/))
    const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
    assert.equal(row.valueMissing, true)
    // The stale owner entry is dropped with it.
    assert.equal(h.service.buildState().providers.find(entry => entry.provider === 'anthropic')!.keys.some(key => key.projected === true), false)
  } finally {
    h.credentials.raw.failDeleteRecord = false
    await h.close()
  }
})

// I-000125 (second producer of the one-shot marker): `revertHarvestProjection`
// registers the same marker as `decideAndDeleteProjection` and revokes it —
// identity-checked — when the delete throws. The shared consumer's one-shot
// and expiry behaviour is already pinned by the W5 expiry test and the R7-SF2
// failed-delete test above; this case proves the NEW call site revokes its own
// marker too, so the abort path cannot mask a later genuine out-of-band
// removal for the rest of the TTL.

test('a throwing abort-path projection revoke leaves no marker masking a later removal (I-000125)', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-1', email: 'first@example.com' })
  try {
    const warnings = (): string => (h.service as unknown as { warnings: string[] }).warnings.join('\n')
    // `warn()` logs through the host logger; `pushWarning()` rides the state
    // response. The compensation failure is a log line, the out-of-band
    // removal is a state warning — capture both.
    const logged: string[] = []
    h.ctx.logger.warn = (message: string) => { logged.push(message) }
    const markers = (h.service as unknown as { intentionalProjectionRemovals: Map<string, number> }).intentionalProjectionRemovals
    await h.service.activateAccount('anthropic', rowId)
    await drainGrantChain(h, 'anthropic')
    // The seam commits THIS attempt's grant as the route projection.
    h.credentials.records.set(GRANT_KEY, grantPayload({
      refresh: 'rt-settled-attempt',
      access: 'at-settled-attempt',
      accountId: 'acc-2',
      email: 'second@example.com',
    }))
    const view = await h.service.beginAccountLogin('anthropic')
    h.settings.failDescribe = true
    const release = h.service.releaseProvider('anthropic')
    // Fail the compensation's projection delete: the marker is set right
    // before it and must be revoked before the failure leaves the method.
    h.credentials.raw.failDeleteRecord = true
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await assert.rejects(() => release, /unreadable/)
    await h.service.setSettings({})
    h.credentials.raw.failDeleteRecord = false
    await drainGrantChain(h, 'anthropic')
    assert.equal(h.service.getAccountAttempt(view.id)!.status, 'failed')
    // The failed revoke is observable and left no marker behind.
    assert.ok(
      logged.some(message => message.includes('could not revert the projection for anthropic')),
      `expected a compensation failure log, got: ${logged.join(' | ')}`,
    )
    assert.equal(markers.has('anthropic'), false, 'the failed revoke revoked its marker')
    // The delete threw, so the record is still live; a genuine out-of-band
    // removal inside the TTL window still surfaces the demotion warning.
    assert.equal(h.credentials.records.has(GRANT_KEY), true)
    h.credentials.records.delete(GRANT_KEY)
    h.credentials.emitRecordUpdated(GRANT_KEY)
    await eventually(() => assert.match(warnings(), /removed outside Keys Manager/))
    assert.equal(h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!.valueMissing, true)
  } finally {
    h.credentials.raw.failDeleteRecord = false
    await h.close()
  }
})

// I-000125 / PR #23 review (Minor 1): the abort compensation arms its removal
// marker while the provider is managed, but the echo that consumes that marker
// is fire-and-forget. A release landing before the echo's body runs makes the
// provider unmanaged at echo time — the reconciliation is dropped, so nothing
// spends the marker and it stays armed for its whole TTL. A provider re-adopted
// inside that window then reads a genuine out-of-band removal as the manager's
// own: no warning, no `valueMissing`, no stale-owner cleanup.
//
// Shape: a failed release (unreadable settings) queues the harvest behind it,
// so the provider is still managed when the compensation arms. The provider's
// grant-reconciliation chain is held open, the state an in-flight echo leaves
// behind, so the removal echo cannot run yet. A successful release then removes
// the provider — and must drop the marker it can no longer have consumed.

test('a release between arming the removal marker and its echo drops the marker', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-1', email: 'first@example.com' })
  let unpark: (() => void) | undefined
  try {
    const warnings = (): string => (h.service as unknown as { warnings: string[] }).warnings.join('\n')
    const markers = (h.service as unknown as { intentionalProjectionRemovals: Map<string, number> }).intentionalProjectionRemovals
    const chains = (h.service as unknown as { grantReconciliations: Map<string, Promise<void>> }).grantReconciliations
    await h.service.activateAccount('anthropic', rowId)
    await drainGrantChain(h, 'anthropic')
    // The seam commits THIS attempt's grant as the provider projection at the
    // settlement broadcast.
    h.credentials.records.set(GRANT_KEY, grantPayload({
      refresh: 'rt-settled-attempt',
      access: 'at-settled-attempt',
      accountId: 'acc-2',
      email: 'second@example.com',
    }))
    const view = await h.service.beginAccountLogin('anthropic')
    assert.equal(h.service.getAccountAttempt(view.id)!.status, 'pending')
    // Park the provider's grant chain: the removal echo the abort compensation
    // is about to schedule stays queued behind this body, exactly as it does
    // behind an echo whose record read is still in flight.
    const parked = new Promise<void>(resolve => { unpark = resolve })
    chains.set('anthropic', parked)
    // Release-ahead-of-harvest (I-000122 shape): the release cancels the
    // sign-in and THEN refuses its preflight, leaving the provider managed, so
    // the harvest queued behind it arms the marker as a managed provider's.
    h.settings.failDescribe = true
    const failedRelease = h.service.releaseProvider('anthropic')
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await assert.rejects(() => failedRelease, /unreadable/)
    // The next queued mutation resolves only after the harvest callback ran.
    await h.service.setSettings({})
    assert.equal(h.service.getAccountAttempt(view.id)!.status, 'failed')
    // The compensation removed the projection and armed its one-shot marker.
    assert.equal(h.credentials.records.has(GRANT_KEY), false)
    assert.equal(markers.has('anthropic'), true, 'the abort compensation armed its own removal marker')
    // The release that follows succeeds before the parked echo drains.
    h.settings.failDescribe = false
    await h.service.releaseProvider('anthropic')
    assert.equal(h.store.provider('anthropic'), undefined)
    // The echo for an unmanaged provider is dropped, so the marker must not
    // outlive the release.
    assert.equal(markers.has('anthropic'), false, 'the successful release drops the armed marker')
    unpark?.()
    await drainGrantChain(h, 'anthropic')
    assert.equal(markers.has('anthropic'), false, 'the dropped echo cannot re-arm the marker')
    // Re-adopt inside the marker's TTL and let a fresh sign-in make a row
    // serve the route again.
    await h.service.adoptProvider('anthropic')
    h.credentials.records.set(GRANT_KEY, grantPayload())
    const next = await h.service.beginAccountLogin('anthropic')
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await eventually(() => assert.equal(h.service.getAccountAttempt(next.id)!.status, 'ready'))
    await drainGrantChain(h, 'anthropic')
    const accountId = h.service.getAccountAttempt(next.id)!.accountId!
    const row = (): KeyRecord => h.store.provider('anthropic')!.keys.find(key => key.id === accountId)!
    assert.equal(row().valueMissing, false)
    // A genuine out-of-band removal inside the 5 s window is still external:
    // the row is marked missing and the warning is pushed.
    h.credentials.records.delete(GRANT_KEY)
    h.credentials.emitRecordUpdated(GRANT_KEY)
    await eventually(() => assert.match(warnings(), /removed outside Keys Manager/))
    assert.equal(row().valueMissing, true, 'the externally removed projection demoted its row')
    assert.equal(
      h.service.buildState().providers.find(entry => entry.provider === 'anthropic')!.keys.some(key => key.projected === true),
      false,
      'the stale owner claim was dropped with it',
    )
  } finally {
    unpark?.()
    await h.close()
  }
})

test('removeAccount drops the row, its plugin-scope payload, and falls back when active', async () => {
  const { h, rowId, grantRef } = await harnessWithSeededAccount({ accountId: 'acc-9' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    await h.service.removeAccount('anthropic', rowId)
    const providerRecord = h.store.provider('anthropic')!
    assert.equal(providerRecord.keys.some(key => key.id === rowId), false)
    assert.equal(h.credentials.records.has(grantRef), false)
    assert.equal(h.credentials.records.has(GRANT_KEY), false)
    await assert.rejects(() => h.service.removeAccount('anthropic', rowId), /not found/)
  } finally {
    await h.close()
  }
})

// Round-2 review step 1: credential ownership must be PROVEN at delete
// time. A natively replaced projection (another account signed in outside
// the manager) belongs to that account — removing the stale row must not
// delete the native grant, and an oauth-coded failure must not cool the
// stale row or demote the native projection.

test('removing a stale account leaves a natively replaced projection untouched', async () => {
  const { h, rowId, grantRef } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    assert.ok(h.credentials.records.has(GRANT_KEY))
    // Native sign-in as account B: pi-ai rewrote the projection with B's
    // grant; the echo surfaces the native-management warning.
    h.credentials.records.set(GRANT_KEY, {
      kind: 'grant',
      payload: { type: 'oauth', refresh: 'rt-native-b', access: 'at-native-b', expires: 1_950_000_000_000, accountId: 'acc-native-b', email: 'b@example.com' },
    })
    h.credentials.emitRecordUpdated(GRANT_KEY)
    await eventually(() => assert.match(
      (h.service as unknown as { warnings: string[] }).warnings.join('\n'),
      /managed natively outside/,
    ))
    // Removing stale account A keeps B's projection and only drops A's own
    // plugin-scope record: ownership is verified against the LIVE record.
    await h.service.removeAccount('anthropic', rowId)
    assert.equal(h.store.provider('anthropic')!.keys.some(key => key.id === rowId), false)
    assert.equal(h.credentials.records.has(grantRef), false)
    assert.ok(h.credentials.records.has(GRANT_KEY), 'the natively replaced projection must survive')
    const live = h.credentials.records.get(GRANT_KEY)!
    assert.equal((live.payload as Record<string, unknown>).accountId, 'acc-native-b')
  } finally {
    await h.close()
  }
})

test('an oauth-coded failure after a native replacement attributes to nothing', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    // Native replacement lands first: the reconciliation echo drops the
    // stale owner entry, so the route is no longer owned by this row.
    h.credentials.records.set(GRANT_KEY, {
      kind: 'grant',
      payload: { type: 'oauth', refresh: 'rt-native-c', access: 'at-native-c', expires: 1_950_000_000_000, accountId: 'acc-native-c' },
    })
    h.credentials.emitRecordUpdated(GRANT_KEY)
    await eventually(() => assert.match(
      (h.service as unknown as { warnings: string[] }).warnings.join('\n'),
      /managed natively outside/,
    ))
    // A projection-served request then fails with the oauth code: the
    // request scope no longer names a manager-owned account, so the stale
    // row is neither cooled nor demoted, and the native grant survives.
    await consume(streamFailure(h, 'anthropic', 'session-stale', { code: 'oauth', message: 'OAuth refresh failed for anthropic' }))
    const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
    assert.equal(row.cooldownUntil, 0)
    assert.ok(h.credentials.records.has(GRANT_KEY), 'the native projection must survive the stale row failure')
    const warnings = (h.service as unknown as { warnings: string[] }).warnings.join('\n')
    assert.equal(warnings.includes('demoting'), false)
  } finally {
    await h.close()
  }
})

// Round-2 review step 2: removal must not depend on the async hydration
// window. The deletion re-reads the live record inside its own mutation,
// so a removeAccount issued while the constructor hydration is still
// awaiting the credential read still demotes a projection the row owns.

test('removeAccount racing a pending hydration still removes a projection the row owns', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('anthropic')
    const seeded = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-9', email: 'dev@example.com', refresh: 'rt-secret-value', access: 'at-secret-value' })
    // The live projection carries exactly the payload the row owns.
    h.credentials.records.set(GRANT_KEY, grantPayload())
    h.credentials.raw.readRecordDelayMs = 40
    const restarted = new KeysManagerService(h.ctx as unknown as HostContext, h.store)
    // removeAccount fires while the hydration read is still pending.
    await restarted.removeAccount('anthropic', seeded.rowId)
    h.credentials.raw.readRecordDelayMs = 0
    // After everything settles: the projection is gone, the row is gone,
    // and the late hydration has not resurrected the removed grant.
    await new Promise(resolve => setTimeout(resolve, 80))
    assert.equal(h.credentials.records.has(GRANT_KEY), false)
    assert.equal(h.credentials.records.has(seeded.grantRef), false)
    assert.equal(h.store.provider('anthropic')!.keys.some(key => key.id === seeded.rowId), false)
  } finally {
    await h.close()
  }
})

// MF3: projection ownership must survive restarts. A fresh service
// re-derives the active projection from the persisted record payload; an
// orphan projection (no matching row) is never adopted and keeps warning.

test('a restarted service rehydrates projection ownership and demotes on removal', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    assert.ok(h.credentials.records.has(GRANT_KEY))
    // "Restart": a fresh service over the same store and seam. The
    // rehydration is observed through product behaviour only: removing the
    // row must drop the projection the hydration re-associated with it.
    const restarted = new KeysManagerService(h.ctx as unknown as HostContext, h.store)
    await restarted.removeAccount('anthropic', rowId)
    assert.equal(h.credentials.records.has(GRANT_KEY), false)
    assert.equal(h.store.provider('anthropic')!.keys.some(key => key.id === rowId), false)
    // After everything settles nothing resurrects the removed projection.
    await new Promise(resolve => setTimeout(resolve, 40))
    assert.equal(h.credentials.records.has(GRANT_KEY), false)
  } finally {
    await h.close()
  }
})

// Plan key-test-recovery: observed live damage — the row's `oauth.grantRef`
// record is gone while its projection still serves and still matches the row.
// The read path (here: a row test) restores the record from the projection, so
// the user does not have to restart DSH before the connection test works.
test('a row test restores a missing grant record from its owning projection', async () => {
  const { h, rowId, grantRef } = await harnessWithSeededAccount({
    accountId: 'acc-9',
    email: 'dev@example.com',
    refresh: 'rt-seed-value',
  })
  try {
    const profiles = h.settings.valueOf('llm-pi-ai').providers
    profiles['anthropic'] = { ...(profiles['anthropic'] ?? {}), models: [{ id: 'claude-test-model' }] }
    await h.service.activateAccount('anthropic', rowId)
    // The projection still serves this row's grant; its plugin-scope record was lost.
    h.credentials.records.delete(grantRef)
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      yield { type: 'finish', reason: { kind: 'max-tokens' } }
    } as any)

    const result = await h.service.testKey('anthropic', rowId)
    assert.equal(result.ok, true, String(result.error))
    // The repair wrote the projection payload back to the row's own ref.
    const restored = h.credentials.records.get(grantRef)
    assert.equal(restored?.kind, 'grant')
    assert.equal((restored!.payload as Record<string, unknown>).refresh, 'rt-seed-value')
  } finally {
    await h.close()
  }
})

// The recovery is only for a projection a row owns: a grant no row matches is
// not adopted, and the read keeps its original failure.
test('a row test does not adopt a projection no account row owns', async () => {
  const { h, rowId, grantRef } = await harnessWithSeededAccount({
    accountId: 'acc-9',
    email: 'dev@example.com',
    refresh: 'rt-seed-value',
  })
  try {
    const profiles = h.settings.valueOf('llm-pi-ai').providers
    profiles['anthropic'] = { ...(profiles['anthropic'] ?? {}), models: [{ id: 'claude-test-model' }] }
    await h.service.activateAccount('anthropic', rowId)
    h.credentials.records.set(GRANT_KEY, grantPayload({
      refresh: 'rt-orphan',
      access: 'at-orphan',
      accountId: 'acc-orphan',
      email: 'orphan@example.com',
    }))
    h.credentials.records.delete(grantRef)

    const result = await h.service.testKey('anthropic', rowId)
    assert.equal(result.ok, false)
    assert.match(String(result.error), /missing or unusable/)
    assert.equal(h.credentials.records.has(grantRef), false, 'the test adopted a projection no account row owns')
  } finally {
    await h.close()
  }
})

// The recovery's ownership check is row identity, not mere ownership: a
// projection ANOTHER live account row owns is neither borrowed by nor written
// into the targeted row's ref.
test('a row test does not adopt a projection another account row owns', async () => {
  const { h, rowId, grantRef } = await harnessWithSeededAccount({
    accountId: 'acc-9',
    email: 'dev@example.com',
    refresh: 'rt-seed-value',
  })
  try {
    const other = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-other', email: 'other@example.com', refresh: 'rt-other-value' })
    const profiles = h.settings.valueOf('llm-pi-ai').providers
    profiles['anthropic'] = { ...(profiles['anthropic'] ?? {}), models: [{ id: 'claude-test-model' }] }
    // The other account serves the route's projection, and the targeted row's
    // own record is gone.
    await h.service.activateAccount('anthropic', other.rowId)
    h.credentials.records.delete(grantRef)

    const result = await h.service.testKey('anthropic', rowId)
    assert.equal(result.ok, false)
    assert.match(String(result.error), /missing or unusable/)
    assert.equal(h.credentials.records.has(grantRef), false, 'the test adopted a projection another account row owns')
    // The other account's projection was left serving the route.
    assert.equal(
      (h.credentials.records.get(GRANT_KEY)!.payload as Record<string, unknown>).refresh,
      'rt-other-value',
    )
  } finally {
    await h.close()
  }
})

// The recovery reads the row's ref BEFORE its seam reads and compares it with
// the store afterwards: a row repointed during those reads names another
// generation, so the projection that still matched the old ref must not be
// borrowed as this row's credential (activation's source fallback would then
// revive a stale grant). The test reports the original failure instead.
test('a row repointed while its grant read is parked does not lend its old projection', async () => {
  const { h, first } = await harnessWithTwoProjectedAccounts()
  let park: ReturnType<typeof parkGrantRead> | undefined
  let testing: Promise<KeyTestResult> | undefined
  let calls = 0
  try {
    // The tested row's own record is gone; its projection is the only copy.
    await h.service.activateAccount('anthropic', first.rowId)
    h.credentials.records.delete(first.grantRef)
    park = parkGrantRead(h, first.grantRef)
    h.llm.stream = (options: Record<string, any>) => {
      calls += 1
      return h.service.streamListener(options as any, async function* () {
        yield { type: 'finish', reason: { kind: 'max-tokens' } }
      } as any)
    }
    testing = h.service.testKey('anthropic', first.rowId)
    await eventually(() => assert.equal(park!.parked(), true))
    // A re-sign-in repoints the row while the grant read is parked.
    const row = h.store.provider('anthropic')!.keys.find(candidate => candidate.id === first.rowId)!
    row.oauth!.grantRef = accountRef('anthropic', 'repointed')
    park.release()
    const result = await testing
    assert.equal(result.ok, false)
    assert.match(String(result.error), /missing or unusable/)
    assert.equal(calls, 0, 'the test streamed with a projection its row no longer names')
    assert.equal(liveProjectionRefresh(h), 'rt-first', 'the pre-test projection was replaced')
    // The refused test neither borrowed nor demoted the grant its row still
    // owns: the route keeps serving it.
    const rows = h.service.getState().providers.find(entry => entry.provider === 'anthropic')!.keys
    assert.equal(rows.find(row => row.id === first.rowId)!.projected, true)
  } finally {
    park?.release()
    await testing?.catch(() => undefined)
    park?.restore()
    await h.close()
  }
})

// PR #37 review (should-fix, I-000234): a repair updater that DECLINES is not
// "the ref is occupied by an unusable record". A re-sign-in that repoints the
// row between the pre-write check and the updater leaves the recovery holding
// the previous generation's projection, and the test must report its own
// "missing or unusable" failure instead of borrowing that payload.
test('a row repointed between the pre-write check and the repair does not lend its old projection', async () => {
  const { h, first } = await harnessWithTwoProjectedAccounts()
  const raw = h.credentials.raw
  const realModify = raw.modifyRecord.bind(raw)
  let calls = 0
  try {
    // The tested row's own record is gone; its projection is the only copy.
    await h.service.activateAccount('anthropic', first.rowId)
    h.credentials.records.delete(first.grantRef)
    raw.modifyRecord = async (key: string, mutate: Parameters<typeof realModify>[1]) => {
      // The recovery's pre-write check already passed; the re-sign-in repoints
      // the row before the repair takes the seam's per-key lock.
      if (key === first.grantRef) {
        const row = h.store.provider('anthropic')!.keys.find(candidate => candidate.id === first.rowId)!
        row.oauth!.grantRef = accountRef('anthropic', 'repointed')
      }
      return realModify(key, mutate)
    }
    h.llm.stream = (options: Record<string, any>) => {
      calls += 1
      return h.service.streamListener(options as any, async function* () {
        yield { type: 'finish', reason: { kind: 'max-tokens' } }
      } as any)
    }

    const result = await h.service.testKey('anthropic', first.rowId)

    assert.equal(result.ok, false)
    assert.match(String(result.error), /missing or unusable/)
    assert.equal(calls, 0, 'the test streamed with the previous generation\'s projection')
    assert.equal(liveProjectionRefresh(h), 'rt-first', 'the pre-test projection was replaced')
  } finally {
    raw.modifyRecord = realModify
    await h.close()
  }
})

// PR #37 review (should-fix, I-000235): the seam may hand back its own live
// projection record, and the repair re-read it after the ownership check. An
// in-place update landing in the repair gap must not make the write persist a
// payload that was never verified: the repair writes the snapshot it checked.
test('an in-place projection update during the repair does not land in the repair write', async () => {
  const { h, rowId, grantRef } = await harnessWithSeededAccount({
    accountId: 'acc-9',
    email: 'dev@example.com',
    refresh: 'rt-seed-value',
  })
  const raw = h.credentials.raw
  const realRead = raw.readRecord.bind(raw)
  const realModify = raw.modifyRecord.bind(raw)
  let projection: FakeCredentialRecord | undefined
  let swapped = false
  try {
    const profiles = h.settings.valueOf('llm-pi-ai').providers
    profiles['anthropic'] = { ...(profiles['anthropic'] ?? {}), models: [{ id: 'claude-test-model' }] }
    await h.service.activateAccount('anthropic', rowId)
    h.credentials.records.delete(grantRef)
    // The fake seam returns the map's live record, as a shared credential host
    // may: remember the object the ownership check validated.
    raw.readRecord = async (key: string) => {
      const record = await realRead(key)
      if (key === GRANT_KEY) projection = record as FakeCredentialRecord | undefined
      return record
    }
    raw.modifyRecord = async (key: string, mutate: Parameters<typeof realModify>[1]) => {
      // The check already passed on this object; the update lands in place in
      // the gap before the repair writes.
      if (key === grantRef && !swapped) {
        swapped = true
        ;(projection!.payload as Record<string, unknown>).refresh = 'rt-unverified-value'
      }
      return realModify(key, mutate)
    }
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      yield { type: 'finish', reason: { kind: 'max-tokens' } }
    } as any)

    const result = await h.service.testKey('anthropic', rowId)
    assert.equal(swapped, true, 'the in-place update did not land inside the repair')
    // The repair persisted the payload it ownership-verified, not the one an
    // in-place update slipped in after that check.
    assert.equal(
      (h.credentials.records.get(grantRef)!.payload as Record<string, unknown>).refresh,
      'rt-seed-value',
      'the repair wrote a payload that was never ownership-verified',
    )
    // The verified baseline is what the borrow compares against, so the test
    // refuses the live projection that no longer matches it instead of
    // borrowing the unverified update.
    assert.equal(result.ok, false)
    assert.match(String(result.error), /projection for anthropic changed/)
  } finally {
    raw.readRecord = realRead
    raw.modifyRecord = realModify
    await h.close()
  }
})

// PR #37 review (must-fix): the recovery's seam round trip sits between the
// entry gate and the borrow, and it can outlive the isolation deadline. The
// watchdog then cleans and RELEASES the window, whose late-borrow compensation
// is identity-guarded by that released entry — a resumed continuation would
// borrow the tested account into the route and never put the pre-test
// projection back. The gate is re-run after the recovery: the test reports
// abandoned and the route keeps serving the account it served before.
test('a grant read that outlives the deadline leaves the pre-test projection serving', async () => {
  const { h, first } = await harnessWithTwoProjectedAccounts()
  const park = parkGrantRead(h, first.grantRef)
  ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 30
  const testing = h.service.testKey('anthropic', first.rowId)
  try {
    await eventually(() => assert.equal(park.parked(), true))
    // The watchdog abandoned the window while the read was parked, and its
    // cleanup (nothing borrowed yet) released the provider: the window entry
    // goes only with that release, while the test itself is still parked.
    await eventually(() => assert.equal(
      (h.service as unknown as { testWindows: Map<string, unknown> }).testWindows.has('anthropic'),
      false,
    ))
    park.release()
    const result = await testing
    assert.equal(result.ok, false)
    assert.match(String(result.error), /abandoned after 30ms/)
    // The borrow never landed: the second account still serves the route.
    assert.equal(
      (h.credentials.records.get(GRANT_KEY)!.payload as Record<string, unknown>).refresh,
      'rt-second',
      'the abandoned test borrowed the tested account into the route',
    )
    assert.equal(
      (h.service as unknown as { testBindingBorrows: Set<string> }).testBindingBorrows.has('anthropic'),
      false,
      'the abandoned test left its borrow marker behind',
    )
  } finally {
    park.release()
    await testing.catch(() => undefined)
    park.restore()
    await h.close()
  }
})

// PR #37 review (should-fix): when the row's grant record is gone and the
// compare-at-absent repair write fails, the recovery serves the
// ownership-verified projection payload. Activation's source re-check must
// accept exactly that state — otherwise its own documented fallback is dead and
// the user is told to sign in again over a live credential.
test('an activation whose repair write failed activates from the verified projection', async () => {
  const { h, rowId, grantRef } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const raw = h.credentials.raw
  const realModify = raw.modifyRecord.bind(raw)
  try {
    await h.service.activateAccount('anthropic', rowId)
    h.credentials.records.delete(grantRef)
    raw.modifyRecord = async (key: string, mutate: Parameters<typeof realModify>[1]) => {
      if (key === grantRef) throw new Error('the credential store refused the repair write')
      return realModify(key, mutate)
    }
    await h.service.activateAccount('anthropic', rowId)
    // The projection the recovery read still serves the route…
    assert.equal(
      (h.credentials.records.get(GRANT_KEY)!.payload as Record<string, unknown>).refresh,
      'rt-seed-value',
    )
    // …and the refused repair write wrote nothing.
    assert.equal(h.credentials.records.has(grantRef), false, 'the failed repair write landed anyway')
  } finally {
    raw.modifyRecord = realModify
    await h.close()
  }
})

// PR #37 review (should-fix, I-000231): a projection-only recovery must carry
// the record it validated into the preparation's baseline. Re-reading the
// projection opened a gap: a same-ref rotation landing in it left the payload
// from the first read and the baseline from the second, so the compare passed
// and the older access token overwrote the fresh projection.
test('a rotation between the recovery read and the preparation read refuses the stale payload', async () => {
  const { h, rowId, grantRef } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const raw = h.credentials.raw
  const realRead = raw.readRecord.bind(raw)
  const realModify = raw.modifyRecord.bind(raw)
  try {
    await h.service.activateAccount('anthropic', rowId)
    const stale = h.credentials.records.get(GRANT_KEY)!.payload as Record<string, unknown>
    const fresh = { ...stale, access: 'at-rotated', expires: 1_900_000_300_000 }
    h.credentials.records.delete(grantRef)
    // The repair write does not persist, so the recovery serves the projection.
    raw.modifyRecord = async (key: string, mutate: Parameters<typeof realModify>[1]) => (
      key === grantRef ? undefined : realModify(key, mutate))
    let projectionReads = 0
    raw.readRecord = async (key: string) => {
      const record = await realRead(key)
      if (key !== GRANT_KEY || ++projectionReads !== 1) return record
      // Same refresh token, new access/expires: the rotation lands exactly
      // between the recovery's projection read and any later one.
      h.credentials.records.set(GRANT_KEY, { kind: 'grant', payload: fresh })
      return record
    }
    await assert.rejects(
      () => h.service.activateAccount('anthropic', rowId),
      /could not be projected; activate the account again/,
      'the activation wrote the recovered payload over a newer projection',
    )
    assert.deepEqual(
      h.credentials.records.get(GRANT_KEY)!.payload,
      fresh,
      'the recovered older payload replaced the rotated projection',
    )
  } finally {
    raw.readRecord = realRead
    raw.modifyRecord = realModify
    await h.close()
  }
})

// PR #37 review (should-fix, I-000232): the repair's liveness check is not the
// state its write commits against. A removal landing between the check and the
// compare-at-absent write used to be undone by that write, leaving a live
// refresh credential at rest for an account that no longer exists.
test('a removal landing before the repair write leaves no recreated grant record', async () => {
  const { h, rowId, grantRef } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const raw = h.credentials.raw
  const realModify = raw.modifyRecord.bind(raw)
  try {
    await h.service.activateAccount('anthropic', rowId)
    h.credentials.records.delete(grantRef)
    let removed = false
    raw.modifyRecord = async (key: string, mutate: Parameters<typeof realModify>[1]) => {
      // The repair's row/grantRef check already passed; the removal deletes the
      // ref (and its row) before the repair takes the seam's per-key lock.
      if (key === grantRef && !removed) {
        removed = true
        await h.service.removeAccount('anthropic', rowId)
      }
      return realModify(key, mutate)
    }
    await assert.rejects(() => h.service.activateAccount('anthropic', rowId))
    assert.equal(h.credentials.records.has(grantRef), false, 'the repair recreated the grant of a removed account')
    assert.deepEqual(
      h.store.provider('anthropic')!.keys.filter(key => key.oauth?.grantRef === grantRef),
      [],
      'a live row still references the recreated grant',
    )
  } finally {
    raw.modifyRecord = realModify
    await h.close()
  }
})

// PR #37 review (should-fix, I-000233): the repair's old post-write
// compensation proved what the repair wrote, not that the ref still held it. A
// same-ref sign-in that commits a fresh record after the repair — before its
// row is attached — must survive: the removal path owns the ref it retires.
test('a same-ref sign-in landing after the repair commit keeps its record', async () => {
  const { h, rowId, grantRef } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const raw = h.credentials.raw
  const realModify = raw.modifyRecord.bind(raw)
  try {
    await h.service.activateAccount('anthropic', rowId)
    h.credentials.records.delete(grantRef)
    let interleaved = false
    raw.modifyRecord = async (key: string, mutate: Parameters<typeof realModify>[1]) => {
      const written = await realModify(key, mutate)
      // The repair committed for this row; the account is then removed (its
      // removal deletes the ref), and a same-ref sign-in commits a fresh grant
      // before its row is attached.
      if (key === grantRef && !interleaved) {
        interleaved = true
        await h.service.removeAccount('anthropic', rowId)
        h.credentials.records.set(grantRef, {
          kind: 'grant',
          payload: { type: 'oauth', refresh: 'rt-signin-value', access: 'at-signin-value', expires: 1_800_000_000_000 },
        })
      }
      return written
    }
    await assert.rejects(() => h.service.activateAccount('anthropic', rowId))
    assert.equal(interleaved, true, 'the sign-in did not land inside the repair')
    assert.equal(
      (h.credentials.records.get(grantRef)?.payload as Record<string, unknown> | undefined)?.refresh,
      'rt-signin-value',
      'the repair deleted the sign-in record it had not written',
    )
  } finally {
    raw.modifyRecord = realModify
    await h.close()
  }
})

test('a hydration read superseded by a newer activation is discarded', async () => {
  // Round-3 finding 3: the hydration read is awaited, and an activation
  // landing while it is in flight must win — the stale read lands last and
  // must not overwrite B's claim with A.
  const h = await harness()
  try {
    await h.service.adoptProvider('anthropic')
    seedOAuthAccount(h, 'anthropic', { accountId: 'acc-a', email: 'a@example.com', refresh: 'rt-account-a' })
    const b = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-b', email: 'b@example.com', refresh: 'rt-account-b' })
    // The persisted projection still carries A's grant (pre-restart state).
    const staleRecord = grantPayload({ refresh: 'rt-account-a', access: 'at-account-a', accountId: 'acc-a', email: 'a@example.com' })
    h.credentials.records.set(GRANT_KEY, structuredClone(staleRecord))
    // The hydration read snapshots A at t0 and resolves late — exactly the
    // in-flight window a real credential store's read latency opens. Only
    // THAT first read is stale: a real store's readRecord never returns a
    // value older than an already-resolved write, so later reads (the
    // rotation reconciler's echo re-read) observe the live record.
    const raw = h.credentials.raw
    const realRead = raw.readRecord.bind(raw)
    let grantReads = 0
    raw.readRecord = async (key: string) => {
      if (key === GRANT_KEY) {
        grantReads += 1
        if (grantReads === 1) {
          await new Promise(resolve => setTimeout(resolve, 60))
          return structuredClone(staleRecord)
        }
      }
      return realRead(key)
    }
    const restarted = new KeysManagerService(h.ctx as unknown as HostContext, h.store)
    // The user activates B while the hydration read of A is still pending.
    await restarted.activateAccount('anthropic', b.rowId)
    // The stale read lands; after everything settles...
    await new Promise(resolve => setTimeout(resolve, 120))
    // ...exactly B's row is badged, and A's stale read was discarded.
    const state = restarted.buildState()
    const provider = state.providers.find(entry => entry.provider === 'anthropic')!
    const projected = provider.keys.filter(key => key.projected === true)
    assert.equal(projected.length, 1)
    assert.equal(projected[0]!.id, b.rowId)
  } finally {
    await h.close()
  }
})

// Round-8 review (I-000108, high): a restarted process serves a projection
// that outlived the previous run, but the ownership hydration is async. A
// stream running before it settles sees an empty `activeAccounts`, so it
// selects and mutates a key even though pi-ai serves the stored grant, and an
// OAuth failure is attributed as externally authenticated (no cooling, no
// demotion). The first request must await the hydration result.

test('a stream waits for projection hydration before attributing the request (I-000108)', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    // An API-key row makes a premature selection observable.
    await h.service.addKey('anthropic', 'backup', 'sk-ant-backup')
    // The projection persisted by the previous run.
    h.credentials.records.set(GRANT_KEY, grantPayload())
    h.credentials.raw.readRecordDelayMs = 40
    const restarted = new KeysManagerService(h.ctx as unknown as HostContext, h.store)
    const provider = h.store.provider('anthropic')!
    const apiKeyRow = provider.keys.find(key => key.kind === 'api-key')!
    const cursorBefore = provider.cursor
    const usedBefore = apiKeyRow.lastUsedAt
    await consume(restarted.streamListener(
      { provider: 'anthropic', model: 'model', sessionId: 'session-hydration', messages: [] },
      async function* () {
        yield { type: 'finish', reason: { kind: 'error', failure: { code: 'oauth', message: 'OAuth refresh failed for anthropic' } } }
      } as any,
    ))
    h.credentials.raw.readRecordDelayMs = 0
    // pi-ai served the stored grant: no key cursor, usage or binding moved.
    assert.equal(provider.cursor, cursorBefore)
    assert.equal(apiKeyRow.lastUsedAt, usedBefore)
    assert.equal(h.store.binding('session-hydration', 'anthropic'), undefined)
    // The failure belongs to the hydrated account: it cools and the stale
    // projection is demoted.
    const row = provider.keys.find(key => key.id === rowId)!
    assert.ok(row.cooldownUntil > Date.now(), 'the hydrated account is cooled')
    await eventually(() => assert.equal(h.credentials.records.has(GRANT_KEY), false))
  } finally {
    h.credentials.raw.readRecordDelayMs = 0
    await h.close()
  }
})

// Round-9 review (should-fix, I-000110): the hydration promise never rejects,
// but it can stay pending forever — `readRecord` has no timeout and the
// hydration read runs per provider, serially. Awaiting it unbounded let one
// stalled read block every managed stream, API-key-only providers included.
// The attribution wait is now bounded: on timeout the request proceeds with NO
// owner and without selecting/mutating key state (a projection may be serving,
// so mutating would repeat the I-000108 corruption), and the hydration itself
// is never cancelled — a late result still lands through the generation guard.

test('a stalled projection read does not block a stream and attributes no owner (R9 SF)', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    // The projection persisted by the previous run would belong to this row;
    // the read that would prove it never settles.
    h.credentials.records.set(GRANT_KEY, grantPayload())
    const provider = h.store.provider('anthropic')!
    const row = provider.keys.find(key => key.id === rowId)!
    const rowBefore = structuredClone(row)
    const cursorBefore = provider.cursor
    const realRead = h.credentials.raw.readRecord.bind(h.credentials.raw)
    let stalled = false
    h.credentials.raw.readRecord = async (key: string): Promise<FakeCredentialRecord | undefined> => {
      if (key === GRANT_KEY) {
        stalled = true
        return new Promise<FakeCredentialRecord | undefined>(() => {})
      }
      return realRead(key)
    }
    try {
      const restarted = new KeysManagerService(h.ctx as unknown as HostContext, h.store)
      ;(restarted as unknown as { hydrationWaitMs: number }).hydrationWaitMs = 40
      assert.equal(stalled, true, 'the stalled hydration read was exercised')

      const startedAt = Date.now()
      await consume(restarted.streamListener(
        { provider: 'anthropic', model: 'model', sessionId: 'session-stalled', messages: [] },
        async function* () {
          yield { type: 'finish', reason: { kind: 'stop' } }
        } as any,
      ))
      // It returned at all: the wait was bounded, not the stalled read.
      assert.ok(Date.now() - startedAt < 2000, 'the request was not blocked by the stalled read')
      // No owner: attribution stayed unknown, so nothing about the row or the
      // key selection moved.
      assert.deepEqual(row, rowBefore)
      assert.equal(provider.cursor, cursorBefore)
      assert.equal(h.store.binding('session-stalled', 'anthropic'), undefined)
      // The plugin-scope projection is untouched (nothing demoted or deleted).
      assert.equal(h.credentials.records.has(GRANT_KEY), true)
    } finally {
      h.credentials.raw.readRecord = realRead
    }
  } finally {
    await h.close()
  }
})

test('a provider without OAuth rows is not delayed by another provider\'s stalled hydration (R9 SF)', async () => {
  const h = await harness()
  try {
    // A stalled OAuth read for anthropic...
    await h.service.adoptProvider('anthropic')
    seedOAuthAccount(h, 'anthropic', { accountId: 'acc-9', email: 'dev@example.com' })
    h.credentials.records.set(GRANT_KEY, grantPayload())
    // ...while the request targets an API-key-only provider that can never
    // own a projection.
    await h.service.adoptProvider('deepseek-official')
    await h.service.addKey('deepseek-official', 'peer', 'sk-deepseek-peer')
    const realRead = h.credentials.raw.readRecord.bind(h.credentials.raw)
    h.credentials.raw.readRecord = async (key: string): Promise<FakeCredentialRecord | undefined> => {
      if (key === GRANT_KEY) return new Promise<FakeCredentialRecord | undefined>(() => {})
      return realRead(key)
    }
    try {
      const restarted = new KeysManagerService(h.ctx as unknown as HostContext, h.store)
      ;(restarted as unknown as { hydrationWaitMs: number }).hydrationWaitMs = 1000
      const startedAt = Date.now()
      await consume(restarted.streamListener(
        { provider: 'deepseek-official', model: 'model', sessionId: 'session-peer', messages: [] },
        async function* () {
          yield { type: 'finish', reason: { kind: 'stop' } }
        } as any,
      ))
      // Each provider's own projection read lands independently (PR review
      // round 13), so this route must not wait for anthropic's stalled read —
      // let alone its bound.
      assert.ok(Date.now() - startedAt < 400, `the API-key-only request waited ${Date.now() - startedAt}ms`)
      // It still selected (and marked) a key from the pool as before.
      assert.ok(h.store.provider('deepseek-official')!.keys[0]!.lastUsedAt > 0)
    } finally {
      h.credentials.raw.readRecord = realRead
    }
  } finally {
    await h.close()
  }
})


// Round-10 review (should-fix SF1): hydration writes owners progressively,
// one provider's read at a time, but the bounded wait raced the SINGLE global
// hydration promise. When provider B's read stalled, provider A's already
// confirmed owner was discarded on the timeout: A lost attribution entirely
// (OAuth failures stopped cooling/demoting it). Readiness is decided per
// provider: a provider whose own read has landed needs no wait, and the
// "unknown" fallback applies only while its own read has not landed.

test('a hydrated provider keeps its owner while another provider\'s read stalls (R10 SF1)', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    // Provider B is adopted after A, so hydration reads A first and then
    // stalls on B. Both providers own a persisted projection.
    await h.service.adoptProvider('xai')
    const b = seedOAuthAccount(h, 'xai', { accountId: 'acc-x', email: 'x@example.com', refresh: 'rt-xai-row' })
    h.credentials.records.set(GRANT_KEY, grantPayload())
    const bGrantKey = 'llm-pi-ai/xai'
    h.credentials.records.set(bGrantKey, grantPayload({ refresh: 'rt-xai-row', access: 'at-xai-row', accountId: 'acc-x', email: 'x@example.com' }))
    const realRead = h.credentials.raw.readRecord.bind(h.credentials.raw)
    h.credentials.raw.readRecord = async (key: string): Promise<FakeCredentialRecord | undefined> => {
      if (key === bGrantKey) return new Promise<FakeCredentialRecord | undefined>(() => {})
      return realRead(key)
    }
    try {
      const restarted = new KeysManagerService(h.ctx as unknown as HostContext, h.store)
      ;(restarted as unknown as { hydrationWaitMs: number }).hydrationWaitMs = 20
      // Let A's own read land while B's stays pending.
      await new Promise(resolve => setTimeout(resolve, 20))
      // A's OAuth failure is attributed to its hydrated owner: it cools and
      // the stale projection is demoted, exactly as before B stalled.
      await consume(restarted.streamListener(
        { provider: 'anthropic', model: 'model', sessionId: 'session-a', messages: [] },
        async function* () {
          yield { type: 'finish', reason: { kind: 'error', failure: { code: 'oauth', message: 'OAuth refresh failed for anthropic' } } }
        } as any,
      ))
      const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
      assert.ok(row.cooldownUntil > Date.now(), 'the hydrated account is cooled while B stalls')
      await eventually(() => assert.equal(h.credentials.records.has(GRANT_KEY), false))
      // B's own read has not landed: its request stays unowned and mutates
      // nothing — the I-000108 guard for a provider whose readiness is unknown.
      const providerB = h.store.provider('xai')!
      const rowB = providerB.keys.find(key => key.id === b.rowId)!
      const rowBBefore = structuredClone(rowB)
      const cursorBefore = providerB.cursor
      await consume(restarted.streamListener(
        { provider: 'xai', model: 'model', sessionId: 'session-b', messages: [] },
        async function* () {
          yield { type: 'finish', reason: { kind: 'stop' } }
        } as any,
      ))
      assert.deepEqual(rowB, rowBBefore)
      assert.equal(providerB.cursor, cursorBefore)
      assert.equal(h.store.binding('session-b', 'xai'), undefined)
      assert.equal(h.credentials.records.has(bGrantKey), true)
    } finally {
      h.credentials.raw.readRecord = realRead
    }
  } finally {
    await h.close()
  }
})

// Round-10 review (should-fix SF2): `raceTimeout` attached one reaction
// (`promise.then`) to the shared hydration promise PER REQUEST and the timeout
// path only cleared its timer, so every timed-out wait left a reaction behind
// on a read that never settles — retained for the life of the process. The
// wait now registers one waiter entry per provider that removes itself when it
// ends (timeout or late landing), and the hydration promise itself is never
// subscribed to per request.

test('a timed-out hydration wait retains nothing per request (R10 SF2)', async () => {
  const { h } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    h.credentials.records.set(GRANT_KEY, grantPayload())
    const realRead = h.credentials.raw.readRecord.bind(h.credentials.raw)
    h.credentials.raw.readRecord = async (key: string): Promise<FakeCredentialRecord | undefined> => {
      if (key === GRANT_KEY) return new Promise<FakeCredentialRecord | undefined>(() => {})
      return realRead(key)
    }
    try {
      const restarted = new KeysManagerService(h.ctx as unknown as HostContext, h.store)
      const seam = restarted as unknown as {
        hydrationWaitMs: number
        projectionHydration: unknown
        hydrationWaiterCount?: () => number
      }
      seam.hydrationWaitMs = 15
      // The startup repair registered its own bounded wait for this provider.
      // It is not per-request retention, so let it expire before counting what
      // the requests leave behind (PR review round 3 gave the repair a
      // per-provider readiness wait).
      await eventually(() => assert.equal(
        (restarted as unknown as { hydrationWaiterCount?: () => number }).hydrationWaiterCount?.() ?? 0,
        0,
      ))
      // Count reactions attached to the shared hydration promise: the pre-fix
      // wait called `then` once per request on a promise that never settles.
      let reactions = 0
      seam.projectionHydration = {
        then: () => {
          reactions += 1
          return new Promise(() => {})
        },
      }
      const waits = 5
      const retainedEntries: number[] = []
      for (let attempt = 0; attempt < waits; attempt += 1) {
        const startedAt = Date.now()
        await consume(restarted.streamListener(
          { provider: 'anthropic', model: 'model', sessionId: `session-leak-${attempt}`, messages: [] },
          async function* () {
            yield { type: 'finish', reason: { kind: 'stop' } }
          } as any,
        ))
        // Proves the wait was bounded (the stalled read itself never settles).
        assert.ok(Date.now() - startedAt < 2000, 'the wait was bounded, not the stalled read')
        const counter = (restarted as unknown as { hydrationWaiterCount?: () => number }).hydrationWaiterCount
        retainedEntries.push(typeof counter === 'function' ? counter.call(restarted) : -1)
      }
      assert.equal(reactions, 0, 'no reaction is attached to the shared hydration promise')
      assert.deepEqual(retainedEntries, new Array<number>(waits).fill(0), 'no waiter entry survives its wait')
    } finally {
      h.credentials.raw.readRecord = realRead
    }
  } finally {
    await h.close()
  }
})

// I-000116: the per-request wait timer is a bare `setTimeout`, so a request
// waiting on hydration kept the whole process alive for the rest of the wait.
// The wait must not hold the event loop: the timer is unref'd on creation while
// every cleanup path (late landing, timeout) still clears it.

test('a hydration wait timer does not keep the process alive (I-000116)', async () => {
  const { h } = await harnessWithSeededAccount({ accountId: 'acc-unref', email: 'dev@example.com' })
  try {
    h.credentials.records.set(GRANT_KEY, grantPayload())
    const realRead = h.credentials.raw.readRecord.bind(h.credentials.raw)
    h.credentials.raw.readRecord = async (key: string): Promise<FakeCredentialRecord | undefined> => {
      if (key === GRANT_KEY) return new Promise<FakeCredentialRecord | undefined>(() => {})
      return realRead(key)
    }
    try {
      const restarted = new KeysManagerService(h.ctx as unknown as HostContext, h.store)
      const seam = restarted as unknown as { hydrationWaitMs: number }
      seam.hydrationWaitMs = 250
      // Observe what the wait timer itself does: wrap the handle the wait
      // creates and record whether `unref` was reached before it expired.
      const realSetTimeout = globalThis.setTimeout
      const timers: { ms: number | undefined; unrefCalled: boolean }[] = []
      globalThis.setTimeout = ((callback: (...args: never[]) => void, ms?: number, ...args: never[]) => {
        const handle = realSetTimeout(callback, ms, ...args) as unknown as { unref?: () => void }
        const record = { ms, unrefCalled: false }
        timers.push(record)
        const unref = handle.unref?.bind(handle)
        handle.unref = () => {
          record.unrefCalled = true
          unref?.()
        }
        return handle as unknown as ReturnType<typeof setTimeout>
      }) as unknown as typeof setTimeout
      try {
        await consume(restarted.streamListener(
          { provider: 'anthropic', model: 'model', sessionId: 'session-unref', messages: [] },
          async function* () {
            yield { type: 'finish', reason: { kind: 'stop' } }
          } as any,
        ))
      } finally {
        globalThis.setTimeout = realSetTimeout
      }
      const waitTimers = timers.filter(candidate => candidate.ms === seam.hydrationWaitMs)
      assert.ok(waitTimers.length > 0, 'the request exercised the bounded hydration wait')
      assert.deepEqual(
        waitTimers.map(candidate => candidate.unrefCalled),
        waitTimers.map(() => true),
        'the hydration wait timer is unref\'d, so it holds no process reference',
      )
    } finally {
      h.credentials.raw.readRecord = realRead
    }
  } finally {
    await h.close()
  }
})

// Readiness follows the read, not the recovery: a `record-updated` reconcile can
// answer the projection while startup hydration is still pending for another
// provider. Before the fix only a provider that had previously failed was marked
// hydrated, so these waits kept timing out and requests stayed unattributed.

// The recovery half must not regress: a read that answers after a prior failure
// marks the provider ready and re-derives the binding the startup repair skipped.

test('a reconcile read after a failed hydration mark still re-derives the binding', async () => {
  const { h } = await harnessWithSeededAccount({ accountId: 'acc-recovered', email: 'dev@example.com' })
  const realRead = h.credentials.raw.readRecord.bind(h.credentials.raw)
  let failGrantReads = true
  try {
    const record = h.store.provider('anthropic')!
    h.credentials.records.set(GRANT_KEY, grantPayload())
    h.credentials.raw.readRecord = async (key: string): Promise<FakeCredentialRecord | undefined> => {
      if (failGrantReads && key === GRANT_KEY) throw new Error('credential store unavailable')
      return realRead(key)
    }
    const restarted = new KeysManagerService(h.ctx as unknown as HostContext, h.store)
    const internals = restarted as unknown as {
      awaitProjectionOwnership: (provider: string) => Promise<boolean>
      hydratedProviders: Set<string>
      syncBindingAfterProjectionChange: (provider: string) => Promise<void>
    }
    // Count the re-derives: the reconcile ends with one of its own, and the
    // recovery branch schedules a second because the startup repair skipped it.
    const realSync = internals.syncBindingAfterProjectionChange.bind(restarted)
    let syncs = 0
    internals.syncBindingAfterProjectionChange = async (provider: string) => {
      syncs += 1
      return realSync(provider)
    }
    // The failed read decided nothing, so ownership is unknown and the startup
    // repair skipped this route.
    assert.equal(await internals.awaitProjectionOwnership('anthropic'), false)
    h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv = record.brokerRef
    failGrantReads = false
    h.credentials.emitRecordUpdated(GRANT_KEY)
    await drainGrantChain(h, 'anthropic')
    assert.equal(internals.hydratedProviders.has('anthropic'), true, 'the recovering read did not mark the provider ready')
    assert.equal(await internals.awaitProjectionOwnership('anthropic'), true, 'ownership stayed unknown after a successful read')
    await eventually(() => assert.equal(
      h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv,
      undefined,
      'the recovery path stopped re-deriving the binding',
    ))
    assert.equal(syncs > 1, true, 'the recovery branch scheduled no binding re-derive of its own')
  } finally {
    failGrantReads = false
    h.credentials.raw.readRecord = realRead
    await h.close()
  }
})

test('a reconcile that answers the projection while hydration is pending marks the provider ready', async () => {
  const { h } = await harnessWithSeededAccount({ accountId: 'acc-echo-ready', email: 'dev@example.com' })
  const realRead = h.credentials.raw.readRecord.bind(h.credentials.raw)
  let releaseHydration: (() => void) | undefined
  const hydrationGate = new Promise<void>(resolve => { releaseHydration = resolve })
  let grantReads = 0
  try {
    h.credentials.records.set(GRANT_KEY, grantPayload())
    h.credentials.raw.readRecord = async (key: string): Promise<FakeCredentialRecord | undefined> => {
      // The first read of the projection key is the startup pass, which stays
      // pending; the reconcile's own read is authoritative and answers.
      if (key === GRANT_KEY && ++grantReads === 1) await hydrationGate
      return realRead(key)
    }
    const restarted = new KeysManagerService(h.ctx as unknown as HostContext, h.store)
    const internals = restarted as unknown as {
      awaitProjectionOwnership: (provider: string) => Promise<boolean>
      hydratedProviders: Set<string>
      hydrationWaitMs: number
    }
    internals.hydrationWaitMs = 20
    assert.equal(internals.hydratedProviders.has('anthropic'), false, 'the startup pass already decided this route')
    // A reconcile outside the startup pass answers the projection.
    h.credentials.emitRecordUpdated(GRANT_KEY)
    await drainGrantChain(h, 'anthropic')
    assert.equal(internals.hydratedProviders.has('anthropic'), true, 'an answered read did not make the provider ready')
    assert.equal(await internals.awaitProjectionOwnership('anthropic'), true, 'the wait still timed out after an authoritative read')
    // Routing proceeds normally, so a served request stays attributed.
    await consume(restarted.streamListener(
      { provider: 'anthropic', model: 'model', sessionId: 'session-echo-ready', messages: [] },
      async function* () { yield { type: 'finish', reason: { kind: 'stop' } } } as any,
    ))
    assert.equal(
      restarted.getState().providers.find(entry => entry.provider === 'anthropic')!.unattributedRequests ?? 0,
      0,
      'an attributed request was counted as unattributed',
    )
  } finally {
    releaseHydration?.()
    h.credentials.raw.readRecord = realRead
    await h.close()
  }
})

// I-000201: the count is raised only once downstream actually has an iterator.
// A routing/adapter failure that throws before dispatch served nothing, so it
// must not inflate the unattributed count — and repeating it must not either.

test('a request whose downstream setup throws is not counted as unattributed', async () => {
  const { h } = await harnessWithSeededAccount({ accountId: 'acc-setup-throws', email: 'dev@example.com' })
  const realRead = h.credentials.raw.readRecord.bind(h.credentials.raw)
  try {
    h.credentials.records.set(GRANT_KEY, grantPayload())
    // An ownership read that failed answers `false` immediately: the route is
    // unambiguously unattributed for this request.
    h.credentials.raw.readRecord = async (key: string): Promise<FakeCredentialRecord | undefined> => {
      if (key === GRANT_KEY) throw new Error('credential store unavailable')
      return realRead(key)
    }
    const restarted = new KeysManagerService(h.ctx as unknown as HostContext, h.store)
    const unattributed = (): number =>
      restarted.getState().providers.find(entry => entry.provider === 'anthropic')!.unattributedRequests ?? 0
    const failingFactory = (() => { throw new Error('routing failed') }) as unknown as () => AsyncIterable<never>
    for (let attempt = 0; attempt < 2; attempt += 1) {
      await assert.rejects(
        () => consume(restarted.streamListener(
          { provider: 'anthropic', model: 'model', sessionId: `session-setup-${attempt}`, messages: [] },
          failingFactory,
        )),
        /routing failed/,
      )
      assert.equal(unattributed(), 0, 'a request that never dispatched was counted as served')
    }
    // The behaviour that must survive: a served unattributed request counts once.
    await consume(restarted.streamListener(
      { provider: 'anthropic', model: 'model', sessionId: 'session-setup-served', messages: [] },
      async function* () { yield { type: 'finish', reason: { kind: 'stop' } } } as any,
    ))
    assert.equal(unattributed(), 1, 'a served unattributed request stopped counting')
  } finally {
    h.credentials.raw.readRecord = realRead
    await h.close()
  }
})

// I-000120 / D8: a request served without an account owner is counted per
// provider in the state view, not only warned about once per provider. Both
// causes converge on the same `false` from `awaitProjectionOwnership`: the
// ownership read had not landed (bounded wait expired) and the read had failed.

test('a timed-out hydration wait counts one unattributed request per served stream and a late landing clears it', async () => {
  const { h } = await harnessWithSeededAccount({ accountId: 'acc-unattributed', email: 'dev@example.com' })
  const realRead = h.credentials.raw.readRecord.bind(h.credentials.raw)
  let releaseHydration: (() => void) | undefined
  const hydrationGate = new Promise<void>(resolve => { releaseHydration = resolve })
  let stallHydration = true
  try {
    h.credentials.records.set(GRANT_KEY, grantPayload())
    h.credentials.raw.readRecord = async (key: string): Promise<FakeCredentialRecord | undefined> => {
      if (stallHydration && key === GRANT_KEY) await hydrationGate
      return realRead(key)
    }
    const restarted = new KeysManagerService(h.ctx as unknown as HostContext, h.store)
    ;(restarted as unknown as { hydrationWaitMs: number }).hydrationWaitMs = 15
    const unattributed = (): number =>
      restarted.getState().providers.find(entry => entry.provider === 'anthropic')!.unattributedRequests ?? 0
    assert.equal(unattributed(), 0, 'no request has been served yet')

    let served = 0
    for (let attempt = 0; attempt < 3; attempt += 1) {
      await consume(restarted.streamListener(
        { provider: 'anthropic', model: 'model', sessionId: `session-unattributed-${attempt}`, messages: [] },
        async function* () {
          yield { type: 'finish', reason: { kind: 'stop' } }
        } as any,
      ))
      served += 1
      assert.equal(unattributed(), served, 'one increment per request served without an attributed account')
    }

    // The read lands: this provider is attributable now, so the count clears.
    stallHydration = false
    releaseHydration?.()
    await eventually(() => assert.equal(unattributed(), 0))
  } finally {
    stallHydration = false
    releaseHydration?.()
    h.credentials.raw.readRecord = realRead
    await h.close()
  }
})

test('a failed hydration read counts every later request fast, and only an authoritative read clears it', async () => {
  const { h } = await harnessWithSeededAccount({ accountId: 'acc-failed', email: 'dev@example.com' })
  const realRead = h.credentials.raw.readRecord.bind(h.credentials.raw)
  let failGrantReads = true
  try {
    h.credentials.records.set(GRANT_KEY, grantPayload())
    h.credentials.raw.readRecord = async (key: string): Promise<FakeCredentialRecord | undefined> => {
      if (failGrantReads && key === GRANT_KEY) throw new Error('credential store unavailable')
      return realRead(key)
    }
    const restarted = new KeysManagerService(h.ctx as unknown as HostContext, h.store)
    const seam = restarted as unknown as { hydrationWaitMs: number }
    // A failed read answers false immediately instead of spending this bound.
    seam.hydrationWaitMs = 500
    const unattributed = (): number =>
      restarted.getState().providers.find(entry => entry.provider === 'anthropic')!.unattributedRequests ?? 0

    let served = 0
    for (let attempt = 0; attempt < 2; attempt += 1) {
      const startedAt = Date.now()
      await consume(restarted.streamListener(
        { provider: 'anthropic', model: 'model', sessionId: `session-failed-${attempt}`, messages: [] },
        async function* () {
          yield { type: 'finish', reason: { kind: 'stop' } }
        } as any,
      ))
      served += 1
      assert.ok(Date.now() - startedAt < seam.hydrationWaitMs / 2, 'the failed read was answered without spending the wait budget')
      assert.equal(unattributed(), served, 'every later request is unattributed and counts again')
    }

    // Only a later read that decides the route's attribution clears the count.
    failGrantReads = false
    h.credentials.emitRecordUpdated(GRANT_KEY)
    await eventually(() => assert.equal(unattributed(), 0))

    // The route is attributable now, so serving it again does not count.
    await consume(restarted.streamListener(
      { provider: 'anthropic', model: 'model', sessionId: 'session-failed-cleared', messages: [] },
      async function* () {
        yield { type: 'finish', reason: { kind: 'stop' } }
      } as any,
    ))
    assert.equal(unattributed(), 0)
  } finally {
    failGrantReads = false
    h.credentials.raw.readRecord = realRead
    await h.close()
  }
})

// PR review round 13: hydration used to skip every provider that holds no
// OAuth rows, so a native grant persisted under `llm-pi-ai/<provider>` on a
// key-only managed route stayed invisible to the startup repair — which then
// bound the broker reference over it and took the grant out of service.
// Ownership must be decided from the projection for EVERY managed provider.

test('a key-only provider with a persisted native grant stays unbound after startup', async () => {
  const h = await harness()
  try {
    h.settings.valueOf('llm-pi-ai').providers['anthropic'] = { models: [{ id: 'claude-test-model' }] }
    await h.service.adoptProvider('anthropic')
    await h.service.addKey('anthropic', 'route-key', 'sk-ant-route-key')
    const record = h.store.provider('anthropic')!
    // The route is served by its API-key pool: a broker-bound profile.
    assert.ok(record.keys.length > 0)
    assert.ok(record.keys.every(row => row.kind === 'api-key'), 'the route holds no OAuth rows')
    assert.equal(h.settings.valueOf('llm-pi-ai').providers['anthropic'].apiKeyEnv, record.brokerRef)
    // A native sign-in persisted its own grant for the same route.
    h.credentials.records.set(GRANT_KEY, grantPayload({ refresh: 'rt-native', accountId: 'acc-native', email: 'native@example.com' }))

    const restarted = new KeysManagerService(h.ctx as unknown as HostContext, h.store)
    await new Promise(resolve => setTimeout(resolve, 80))

    // The live projection still serves the route, so the startup repair must
    // not bind the broker over it…
    assert.equal(h.settings.valueOf('llm-pi-ai').providers['anthropic'].apiKeyEnv, undefined)
    // …and the native grant is untouched and remains the route's credential.
    assert.equal(liveProjectionRefresh(h), 'rt-native')
    assert.equal(restarted.getState().providers.find(entry => entry.provider === 'anthropic')!.bindingHealthy, true)
  } finally {
    await h.close()
  }
})

// PR review round 13: a transient startup read failure pinned ownership
// unknown for the life of the process, even after a later reconciliation read
// the projection successfully: no attribution, no key selection, and every
// row test refused with "ownership is still loading". An authoritative read
// must clear the failure.

test('a successful reconciliation clears a failed hydration read', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const realRead = h.credentials.raw.readRecord.bind(h.credentials.raw)
  let failGrantReads = true
  try {
    h.settings.valueOf('llm-pi-ai').providers['anthropic'].models = [{ id: 'claude-test-model' }]
    // A key row makes the broker-bound profile observable before the restart.
    await h.service.addKey('anthropic', 'backup', 'sk-ant-backup')
    const brokerRef = h.store.provider('anthropic')!.brokerRef
    h.credentials.records.set(GRANT_KEY, grantPayload())
    // The startup hydration cannot read the projection at all.
    h.credentials.raw.readRecord = async (key: string): Promise<FakeCredentialRecord | undefined> => {
      if (failGrantReads && key === GRANT_KEY) throw new Error('credential store unavailable')
      return realRead(key)
    }
    const restarted = new KeysManagerService(h.ctx as unknown as HostContext, h.store)
    ;(restarted as unknown as { hydrationWaitMs: number }).hydrationWaitMs = 20
    await new Promise(resolve => setTimeout(resolve, 40))
    // Nothing was repaired from a guessed shape: the profile still binds the
    // pool while the projection is unread.
    assert.equal(h.settings.valueOf('llm-pi-ai').providers['anthropic'].apiKeyEnv, brokerRef)

    // A later record-updated reconciliation reads the projection successfully.
    failGrantReads = false
    h.credentials.emitRecordUpdated(GRANT_KEY)
    await eventually(() => {
      const rows = restarted.getState().providers.find(entry => entry.provider === 'anthropic')!.keys
      assert.equal(rows.find(row => row.id === rowId)!.projected, true)
    })
    // The binding converges on the now-known projection…
    await eventually(() => assert.equal(h.settings.valueOf('llm-pi-ai').providers['anthropic'].apiKeyEnv, undefined))
    // …and the row test no longer refuses with an ownership that is "loading".
    h.llm.stream = (options: Record<string, any>) => restarted.streamListener(options as any, async function* () {
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)
    const result = await restarted.testKey('anthropic', rowId)
    assert.doesNotMatch(String(result.error), /ownership is still loading/)
    assert.equal(result.ok, true)
  } finally {
    h.credentials.raw.readRecord = realRead
    await h.close()
  }
})

test('a restarted service does not adopt an orphan projection and still warns on its updates', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('anthropic')
    // One unrelated account row: the projection's payload matches neither
    // it nor anything else — an orphan (foreign or stale) projection.
    const seeded = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-other-row', email: 'other@example.com', refresh: 'rt-other-row' })
    h.credentials.records.set(GRANT_KEY, {
      kind: 'grant',
      payload: { type: 'oauth', refresh: 'rt-foreign', access: 'at-foreign', expires: 1_800_000_000_000, accountId: 'acc-foreign' },
    })
    const restarted = new KeysManagerService(h.ctx as unknown as HostContext, h.store)
    // Out-of-band updates on the orphan projection surface the warning.
    h.credentials.records.set(GRANT_KEY, {
      kind: 'grant',
      payload: { type: 'oauth', refresh: 'rt-foreign-2', access: 'at-foreign-2', expires: 1_800_000_000_000, accountId: 'acc-foreign' },
    })
    h.credentials.emitRecordUpdated(GRANT_KEY)
    await eventually(() => {
      const warnings = (restarted as unknown as { warnings: string[] }).warnings.join('\n')
      assert.match(warnings, /managed natively outside/)
    })
    // Product behaviour instead of a private map: removing the only row
    // must NOT delete the foreign projection it does not own.
    await restarted.removeAccount('anthropic', seeded.rowId)
    assert.ok(h.credentials.records.has(GRANT_KEY), 'the foreign projection is not owned by the removed row')
  } finally {
    await h.close()
  }
})

test('releasing a provider with an active oauth account demotes the projection and removes the grant (W3)', async () => {
  const { h, rowId, grantRef } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    assert.ok(h.credentials.records.has(GRANT_KEY))
    // Release drops every managed credential: the activation projection
    // first (so the route resolves through the restored apiKeyEnv, never a
    // managerless grant), then each row's plugin-scope grant payload.
    await h.service.releaseProvider('anthropic')
    assert.equal(h.credentials.records.has(GRANT_KEY), false)
    assert.equal(h.credentials.records.has(grantRef), false)
    assert.equal(h.store.provider('anthropic'), undefined)
    // The manager's own demotion echo must not read back as an out-of-band
    // removal warning.
    await new Promise(resolve => setTimeout(resolve, 20))
    assert.equal((h.service as unknown as { warnings: string[] }).warnings.join('\n').includes('removed outside Keys Manager'), false)
  } finally {
    await h.close()
  }
})

test('an oauth demotion persists the cooldown even when the projection delete fails (W7)', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    const row = h.store.provider('anthropic')!.keys.find(key => key.id === rowId)!
    h.credentials.raw.failDeleteRecord = true
    ;(h.service as unknown as { markFailure: (p: string, k: string, f: unknown) => void })
      .markFailure('anthropic', rowId, { code: 'oauth', message: 'OAuth refresh failed for anthropic' })
    // The oauth branch applied the cooldown AND marked the store dirty
    // before returning: the deferred fallbackToKeys touch cannot be relied
    // on (its deleteRecord is the thing that just failed), so the demotion
    // branch touches on its own.
    assert.ok(row.cooldownUntil > Date.now())
    assert.equal((h.store as unknown as { dirty: boolean }).dirty, true)
    await assert.rejects(() => h.service.fallbackToKeys('anthropic'), /credential store locked/)
    // The cooldown is durable from the markFailure touch alone.
    await h.store.flush()
    const saved = JSON.parse(await readFile(join(h.dir, 'state.json'), 'utf8')) as { providers: Record<string, { keys: Array<{ id: string; cooldownUntil: number }> }> }
    const savedRow = saved.providers['anthropic']!.keys.find(key => key.id === rowId)!
    assert.ok(savedRow.cooldownUntil > Date.now() - 60_000)
  } finally {
    await h.close()
  }
})

test('deleting an account through the key surface cleans up its grant payload', async () => {
  const { h, rowId, grantRef } = await harnessWithSeededAccount({ accountId: 'acc-9' })
  try {
    await h.service.activateAccount('anthropic', rowId)
    await h.service.deleteKey('anthropic', rowId)
    assert.equal(h.store.provider('anthropic')!.keys.some(key => key.id === rowId), false)
    assert.equal(h.credentials.records.has(grantRef), false)
    assert.equal(h.credentials.records.has(GRANT_KEY), false)
  } finally {
    await h.close()
  }
})

test('state views expose oauth identity without the grant reference', async () => {
  const { h } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com', expires: 1_800_000_000_000 })
  try {
    const state = h.service.buildState()
    const view = state.providers.find(provider => provider.provider === 'anthropic')!
    const oauthRow = view.keys.find(key => key.kind === 'oauth')!
    assert.deepEqual(oauthRow.oauth, { provider: 'anthropic', email: 'dev@example.com', accountId: 'acc-9', expiresAt: 1_800_000_000_000 })
    const text = JSON.stringify(state)
    assert.ok(!text.includes('grantRef'))
    assert.ok(!text.includes('rt-seed-value'))
    // API-key rows carry no oauth field at all.
    const apiKeyRow = view.keys.find(key => key.kind === 'api-key')!
    assert.equal(apiKeyRow.oauth, undefined)
  } finally {
    await h.close()
  }
})

test('the endpoint registry exposes the oauth account invocations', async () => {
  const h = await pluginHarness()
  try {
    assert.equal(h.typertRegistrations.length, 1)
    const contribution = h.typertRegistrations[0]!
    assert.equal(contribution.package, 'dsh-keys-manager')
    const invocations = contribution.invocations
    // The pre-existing surface is untouched, and the T2 service methods are
    // each reachable under exactly the parameters the client sends.
    assert.deepEqual(invocations.map(invocation => invocation.method), [
      'getState',
      'adoptProvider',
      'addKey',
      'updateKey',
      'deleteKey',
      'releaseProvider',
      'addExtraProvider',
      'setSettings',
      'beginAccountLogin',
      'answerAccountPrompt',
      'cancelAccountLogin',
      'accountAttempt',
      'listAccountAttempts',
      'activateAccount',
      'removeAccount',
      // Task 2: the per-row connection test rides the same Remote surface.
      'testKey',
      // Quota visibility (issue #22): pull-only plan usage for one provider.
      'quotaRefresh',
      'beginTransportLogin',
      'activateTransportAccount',
      'removeTransportAccount',
      // The transport card's model picker: its catalog and allow-list.
      'transportModels',
      'saveTransportModels',
    ])
    const params = (method: string): string[] =>
      invocations.find(invocation => invocation.method === method)!.parameters.map(parameter => parameter.name)
    assert.deepEqual(params('beginAccountLogin'), ['provider', 'alias', 'targetAccountId'])
    assert.deepEqual(params('answerAccountPrompt'), ['attemptId', 'value'])
    assert.deepEqual(params('cancelAccountLogin'), ['attemptId'])
    assert.deepEqual(params('accountAttempt'), ['attemptId'])
    assert.deepEqual(params('listAccountAttempts'), [])
    assert.deepEqual(params('activateAccount'), ['provider', 'accountId'])
    assert.deepEqual(params('removeAccount'), ['provider', 'accountId'])
    assert.deepEqual(params('testKey'), ['provider', 'keyId'])
    assert.deepEqual(params('quotaRefresh'), ['provider'])
    // Transport routes are addressed by route, plus the flow's own method id
    // when the route offers more than one way in (Devin: browser, or the seat
    // key its CLI already stores). The attempt is polled through the same
    // accountAttempt record the pi-ai dialog uses.
    assert.deepEqual(params('beginTransportLogin'), ['provider', 'method'])
    assert.deepEqual(params('activateTransportAccount'), ['provider'])
    assert.deepEqual(params('removeTransportAccount'), ['provider'])
    assert.deepEqual(params('transportModels'), ['provider'])
    assert.deepEqual(params('saveTransportModels'), ['provider', 'models'])
    // Every registered invocation names a real service method, so the
    // gateway's `service[invocation.method]` dispatch cannot drift from the
    // registry (typertRemote binds the service instance directly).
    for (const invocation of invocations) {
      assert.equal(typeof (h.service as unknown as Record<string, unknown>)[invocation.method], 'function', invocation.method)
    }
  } finally {
    await h.close()
  }
})

test('account endpoints carry the begin → prompt → answer → ready walk and state-returning mutations', async () => {
  const h = await harnessWithManagedAnthropic()
  try {
    h.credentials.records.set(GRANT_KEY, grantPayload())
    // begin → attempt view (the pollable serializable attempt state).
    const view = await h.service.beginAccountLogin('anthropic', 'Work account')
    assert.equal(view.status, 'pending')
    const interaction = h.authorization.beganRequests[0]!.interaction as { prompt: (p: unknown) => Promise<string> }
    const flowAnswer = interaction.prompt({ kind: 'text', message: 'Paste the verification code' })

    // Poll the attempt exactly as the browser dialog will: the parked prompt
    // (message only, no secret material) is visible through the endpoint method.
    let polled = h.service.accountAttempt(view.id)!
    assert.equal(polled.status, 'prompt')
    assert.deepEqual(polled.prompt, { kind: 'text', message: 'Paste the verification code' })
    assert.equal(polled.id, view.id)

    await h.service.answerAccountPrompt(view.id, '123-456')
    assert.equal(await flowAnswer, '123-456')
    polled = h.service.accountAttempt(view.id)!
    assert.equal(polled.status, 'pending')
    assert.equal(polled.prompt, undefined)
    assert.ok(h.service.listAccountAttempts().some(entry => entry.id === view.id))

    // Settle → harvest → ready with the pool member id attached.
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await eventually(() => assert.equal(h.service.accountAttempt(view.id)!.status, 'ready'))
    const settled = h.service.accountAttempt(view.id)!
    const rowId = h.store.provider('anthropic')!.keys.find(key => key.kind === 'oauth')!.id
    assert.equal(settled.accountId, rowId)
    assert.equal(settled.error, undefined)

    // activate/remove return the refreshed StateView so a client mutation
    // updates its snapshot without a second round trip (addKey/deleteKey
    // precedent).
    const activated = await h.service.activateAccount('anthropic', rowId)
    const activatedRow = activated.providers.find(provider => provider.provider === 'anthropic')!.keys.find(key => key.id === rowId)!
    assert.equal(activatedRow.valueMissing, false)
    assert.deepEqual(activatedRow.oauth, { provider: 'anthropic', email: 'dev@example.com', accountId: 'acc-9', expiresAt: 1_800_000_000_000 })
    const removed = await h.service.removeAccount('anthropic', rowId)
    assert.equal(removed.providers.find(provider => provider.provider === 'anthropic')!.keys.some(key => key.id === rowId), false)

    // Unknown attempt ids poll to undefined (not an error): the dialog can
    // stop polling on a miss.
    assert.equal(h.service.accountAttempt('la_missing'), undefined)
  } finally {
    await h.close()
  }
})

test('a seam-side prompt-signal abort rejects the parked flow promise (S1)', async () => {
  const h = await harnessWithManagedAnthropic()
  try {
    const view = await h.service.beginAccountLogin('anthropic')
    const interaction = h.authorization.beganRequests[0]!.interaction as { prompt: (p: unknown) => Promise<string> }
    const controller = new AbortController()
    const flowAnswer = interaction.prompt({ kind: 'text', message: 'Paste the verification code', signal: controller.signal })
    assert.equal(h.service.getAccountAttempt(view.id)!.status, 'prompt')
    // The seam withdraws the prompt: the awaited promise rejects instead of
    // pending forever.
    controller.abort()
    await assert.rejects(() => flowAnswer, /withdrawn/)
    // The attempt still ends through its own begin outcome; the flow error
    // above already released the human-facing await.
    await h.authorization.pending!.reject(new Error('seam aborted'))
    await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'failed'))
  } finally {
    await h.close()
  }
})

test('a TTL-expired attempt rejects its parked prompt and releases the single-flight slot (S1)', async () => {
  const h = await harnessWithManagedAnthropic()
  try {
    const view = await h.service.beginAccountLogin('anthropic')
    const interaction = h.authorization.beganRequests[0]!.interaction as { prompt: (p: unknown) => Promise<string> }
    const flowAnswer = interaction.prompt({ kind: 'text', message: 'Paste the verification code' })
    assert.equal(h.service.getAccountAttempt(view.id)!.status, 'prompt')
    // The TTL sweep aborts the wedged attempt: the parked prompt rejects
    // (dropPrompt passes a reason) and the single-flight slot is released.
    h.service.pruneTransient(Date.now() + 11 * 60_000)
    await assert.rejects(() => flowAnswer, /timed out/)
    assert.equal(h.service.getAccountAttempt(view.id)!.status, 'failed')
    // A new sign-in for the same provider can begin immediately.
    const next = await h.service.beginAccountLogin('anthropic')
    assert.notEqual(next.id, view.id)
  } finally {
    await h.close()
  }
})

test('the attempt cache evicts oldest settled entries past the 128 cap (S3)', async () => {
  const h = await harnessWithManagedAnthropic()
  try {
    const attempts = (h.service as unknown as { loginAttempts: Map<string, Record<string, unknown>> }).loginAttempts
    for (let index = 0; index < 130; index += 1) {
      attempts.set(`la_${index}`, {
        id: `la_${index}`,
        provider: 'anthropic',
        status: 'failed',
        notices: [],
        createdAt: index,
        updatedAt: index,
        settledAt: index,
        controller: new AbortController(),
      })
    }
    // A fresh begin trims the cache back to the cap by dropping the oldest
    // settled entries; in-flight attempts are never candidates.
    const view = await h.service.beginAccountLogin('anthropic')
    assert.equal(attempts.size, 128)
    assert.equal(attempts.has('la_0'), false)
    assert.equal(attempts.has('la_1'), false)
    assert.equal(attempts.has('la_2'), false)
    assert.equal(attempts.has('la_3'), true)
    assert.ok(attempts.has(view.id))
  } finally {
    await h.close()
  }
})

// A per-row connection test runs one real `ctx.llm.stream` request under a
// test-only request scope: the broker answers with the pinned credential and
// the stream listener skips selection, cursor movement and every health write.

test('testKey pins the selected api-key and never touches health state', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].models = [{ id: 'zai-test-model' }]
    const provider = h.store.provider('zai-coding-cn')!
    const target = provider.keys[1]!
    const before = {
      row: structuredClone(target),
      cursor: provider.cursor,
      bindings: structuredClone(h.store.state.sessionBindings),
    }
    const requests: Array<Record<string, any>> = []
    const resolved: Array<string | undefined> = []
    h.llm.stream = (options: Record<string, any>) => {
      requests.push(options)
      return h.service.streamListener(options as any, async function* () {
        resolved.push((await h.credentials.raw.resolve(provider.brokerRef))?.value)
        yield { type: 'finish', reason: { kind: 'stop' } }
      } as any)
    }

    const result = await h.service.testKey('zai-coding-cn', target.id)

    assert.equal(result.ok, true)
    assert.ok(result.latencyMs >= 0)
    assert.equal(requests.length, 1)
    assert.equal(requests[0]!.provider, 'zai-coding-cn')
    assert.equal(requests[0]!.model, 'zai-test-model')
    assert.equal(requests[0]!.maxTokens, 1)
    assert.deepEqual(requests[0]!.messages, [{ role: 'user', content: [{ type: 'text', text: 'ping' }] }])
    // The test scope — not the cursor — decided the credential.
    assert.deepEqual(resolved, ['sk-second'])
    assert.deepEqual(structuredClone(h.store.provider('zai-coding-cn')!.keys[1]), before.row)
    assert.equal(h.store.provider('zai-coding-cn')!.cursor, before.cursor)
    assert.deepEqual(structuredClone(h.store.state.sessionBindings), before.bindings)
  } finally {
    await h.close()
  }
})

test('a failing key test reports the provider failure without cooling the key', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].models = [{ id: 'zai-test-model' }]
    const target = h.store.provider('zai-coding-cn')!.keys[0]!
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      yield { type: 'finish', reason: { kind: 'error', failure: { code: 'AUTH', message: 'invalid api key' } } }
    } as any)

    const result = await h.service.testKey('zai-coding-cn', target.id)

    assert.equal(result.ok, false)
    assert.match(String(result.error), /invalid api key/)
    assert.equal(target.cooldownUntil, 0)
    assert.equal(target.totalFailures, 0)
    assert.equal(target.consecutiveFailures, 0)
    assert.equal(target.failureLevel, 0)
  } finally {
    await h.close()
  }
})

test('an oauth row test restores the previous projection', async () => {
  const h = await harness()
  try {
    h.settings.valueOf('llm-pi-ai').providers['anthropic'] = { models: [{ id: 'claude-test-model' }] }
    await h.service.adoptProvider('anthropic')
    const first = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-first', email: 'first@example.com', refresh: 'rt-first' })
    const second = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-second', email: 'second@example.com', refresh: 'rt-second' })
    // The user's live projection is the second account.
    h.credentials.records.set(GRANT_KEY, grantPayload({ refresh: 'rt-second', accountId: 'acc-second', email: 'second@example.com' }))
    await h.service.activateAccount('anthropic', second.rowId)
    const seenDuringTest: Array<string | undefined> = []
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      const projection = h.credentials.records.get(GRANT_KEY)
      seenDuringTest.push((projection?.payload as Record<string, unknown> | undefined)?.refresh as string | undefined)
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)

    const result = await h.service.testKey('anthropic', first.rowId)

    assert.equal(result.ok, true)
    // The row under test served the request…
    assert.deepEqual(seenDuringTest, ['rt-first'])
    // …and the previous projection is back afterwards.
    const restored = h.credentials.records.get(GRANT_KEY)
    assert.equal(restored?.kind, 'grant')
    assert.equal((restored?.payload as Record<string, unknown>).refresh, 'rt-second')
    const rows = h.service.getState().providers.find(entry => entry.provider === 'anthropic')!.keys
    assert.notEqual(rows.find(row => row.id === first.rowId)!.projected, true)
    assert.equal(rows.find(row => row.id === second.rowId)!.projected, true)
  } finally {
    await h.close()
  }
})

test('a provider whose catalog cannot supply models refuses the test without sending a request', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    // The row test fills missing models from the installed catalog; without
    // that answer the route stays model-less and must not send anything.
    vi.spyOn(h.llm, 'discoverModels').mockRejectedValue(new Error('no model discovery is registered'))
    const target = h.store.provider('zai-coding-cn')!.keys[0]!
    let calls = 0
    h.llm.stream = () => {
      calls += 1
      return (async function* () {})()
    }
    const result = await h.service.testKey('zai-coding-cn', target.id)
    assert.equal(result.ok, false)
    assert.match(String(result.error), /No model is configured/)
    assert.equal(calls, 0)
  } finally {
    await h.close()
  }
})

test('a concurrent test on the same provider is refused with a clear message', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].models = [{ id: 'zai-test-model' }]
    const target = h.store.provider('zai-coding-cn')!.keys[0]!
    let release: (() => void) | undefined
    const gate = new Promise<void>(resolve => { release = resolve })
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      await gate
      await h.credentials.raw.resolve(h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].apiKeyEnv)
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)

    const first = h.service.testKey('zai-coding-cn', target.id)
    // M2: every expected refusal is a structured result, so the row's inline
    // line is the only failure surface (no thrown RPC error / page banner).
    const refusal = await h.service.testKey('zai-coding-cn', target.id)
    assert.equal(refusal.ok, false)
    assert.match(String(refusal.error), /already running/)
    release!()
    assert.equal((await first).ok, true)
  } finally {
    await h.close()
  }
})

test('an oauth row test removes the borrowed projection when the route had none', async () => {
  const h = await harness()
  try {
    h.settings.valueOf('llm-pi-ai').providers['anthropic'] = { models: [{ id: 'claude-test-model' }] }
    await h.service.adoptProvider('anthropic')
    const seeded = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-only', email: 'only@example.com', refresh: 'rt-only' })
    assert.equal(h.credentials.records.has(GRANT_KEY), false)
    const seen: Array<string | undefined> = []
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      const projection = h.credentials.records.get(GRANT_KEY)
      seen.push((projection?.payload as Record<string, unknown> | undefined)?.refresh as string | undefined)
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)

    const result = await h.service.testKey('anthropic', seeded.rowId)

    assert.equal(result.ok, true)
    assert.deepEqual(seen, ['rt-only'])
    assert.equal(h.credentials.records.has(GRANT_KEY), false)
    const rows = h.service.getState().providers.find(entry => entry.provider === 'anthropic')!.keys
    assert.notEqual(rows.find(row => row.id === seeded.rowId)!.projected, true)
  } finally {
    await h.close()
  }
})

test('a native grant landing during the projection cleanup survives the test', async () => {
  // PR review MF2: removing the projection this test created is a
  // compare-and-delete. A native writer's new grant landing between the
  // restore's re-read and the removal is not the test's leftover, so it must
  // survive and own the route — and the restore did not complete, so the test
  // must not report a pass.
  const h = await harness()
  const realRead = h.credentials.raw.readRecord.bind(h.credentials.raw)
  try {
    h.settings.valueOf('llm-pi-ai').providers['anthropic'] = { models: [{ id: 'claude-test-model' }] }
    await h.service.adoptProvider('anthropic')
    const seeded = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-only', email: 'only@example.com', refresh: 'rt-only' })
    const native = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-native', email: 'native@example.com', refresh: 'rt-native' })
    assert.equal(h.credentials.records.has(GRANT_KEY), false)
    let pinged = false
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      if (options.maxTokens === 1) pinged = true
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)
    // The native sign-in lands right after the restore's re-read returned the
    // borrowed payload — inside the re-read/delete window of the unfixed code.
    let landed = false
    h.credentials.raw.readRecord = async (key: string): Promise<FakeCredentialRecord | undefined> => {
      const record = await realRead(key)
      if (!landed && pinged && key === GRANT_KEY && (record?.payload as Record<string, unknown> | undefined)?.refresh === 'rt-only') {
        landed = true
        h.credentials.records.set(GRANT_KEY, grantPayload({ refresh: 'rt-native', accountId: 'acc-native', email: 'native@example.com' }))
      }
      return record
    }

    const result = await h.service.testKey('anthropic', seeded.rowId)

    assert.equal(landed, true)
    // The native grant survives the cleanup…
    assert.equal(liveProjectionRefresh(h), 'rt-native')
    // …and the owner map follows it, not the tested row.
    const rows = h.service.getState().providers.find(entry => entry.provider === 'anthropic')!.keys
    assert.equal(rows.find(row => row.id === native.rowId)!.projected, true)
    assert.notEqual(rows.find(row => row.id === seeded.rowId)!.projected, true)
    // The borrow could not be removed, so the test reports a failure.
    assert.equal(result.ok, false)
    assert.match(String(result.error), /changed during the test/)
  } finally {
    h.credentials.raw.readRecord = realRead
    await h.close()
  }
})

// PR review round 13: the borrow write is a compare-and-swap against the
// record the pre-borrow read captured. A native or manager sign-in that
// commits a newer projection between that read and the write used to be
// overwritten by the borrow — and the window's cleanup then restored the
// stale pre-borrow payload, dropping the sign-in for good.

test('a native sign-in landing before the borrow write is not overwritten', async () => {
  const { h, first } = await harnessWithTwoProjectedAccounts()
  const realRead = h.credentials.raw.readRecord.bind(h.credentials.raw)
  let armed = false
  let landed = false
  let calls = 0
  try {
    await drainGrantChain(h, 'anthropic')
    await new Promise(resolve => setTimeout(resolve, 0))
    armed = true
    h.llm.stream = (options: Record<string, any>) => {
      calls += 1
      return h.service.streamListener(options as any, async function* () {
        await h.credentials.raw.resolve(h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].apiKeyEnv)
        yield { type: 'finish', reason: { kind: 'stop' } }
      } as any)
    }
    // The pre-borrow read returns the user's projection, then the native
    // sign-in commits a new grant before the borrow's write runs.
    h.credentials.raw.readRecord = async (key: string): Promise<FakeCredentialRecord | undefined> => {
      const record = await realRead(key)
      if (armed && !landed && key === GRANT_KEY) {
        landed = true
        h.credentials.records.set(GRANT_KEY, grantPayload({ refresh: 'rt-native', accountId: 'acc-native', email: 'native@example.com' }))
      }
      return record
    }

    const result = await h.service.testKey('anthropic', first.rowId)

    assert.equal(landed, true, 'the native sign-in landed inside the borrow window')
    assert.equal(result.ok, false)
    // The borrow refused instead of overwriting the newer projection…
    assert.match(String(result.error), /changed while the test was starting/)
    // …so the native grant survives and nothing was sent for the tested row.
    assert.equal(liveProjectionRefresh(h), 'rt-native')
    assert.equal(calls, 0)
    const rows = h.service.getState().providers.find(entry => entry.provider === 'anthropic')!.keys
    assert.notEqual(rows.find(row => row.id === first.rowId)!.projected, true)
  } finally {
    h.credentials.raw.readRecord = realRead
    await h.close()
  }
})

// PR review round 14: the CAS above compared against the pre-borrow record by
// reference, so a writer that mutated that stored object in place made
// `current` and `previous` serialise identically and the borrow passed. The
// snapshot and its comparison key are frozen at capture instead.

test('an in-place mutation of the captured projection refuses the borrow', async () => {
  const { h, first } = await harnessWithTwoProjectedAccounts()
  const realModify = h.credentials.raw.modifyRecord.bind(h.credentials.raw)
  let armed = false
  let mutated = false
  let calls = 0
  try {
    await drainGrantChain(h, 'anthropic')
    await new Promise(resolve => setTimeout(resolve, 0))
    armed = true
    h.llm.stream = (options: Record<string, any>) => {
      calls += 1
      return h.service.streamListener(options as any, async function* () {
        await h.credentials.raw.resolve(h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].apiKeyEnv)
        yield { type: 'finish', reason: { kind: 'stop' } }
      } as any)
    }
    // The stored projection object is mutated in place — same identity in the
    // records map — after the pre-borrow read resolved and before the borrow's
    // updater runs.
    h.credentials.raw.modifyRecord = async (key: string, mutate: any): Promise<FakeCredentialRecord | undefined> => {
      if (armed && !mutated && key === GRANT_KEY) {
        mutated = true
        const stored = h.credentials.records.get(GRANT_KEY)!
        ;(stored.payload as Record<string, unknown>).refresh = 'rt-mutated'
      }
      return realModify(key, mutate)
    }

    const result = await h.service.testKey('anthropic', first.rowId)

    assert.equal(mutated, true, 'the in-place mutation landed inside the borrow window')
    assert.equal(result.ok, false)
    // The borrow refused instead of treating the mutated record as unchanged…
    assert.match(String(result.error), /changed while the test was starting/)
    // …the mutated payload stays, and nothing was borrowed or sent.
    assert.equal(liveProjectionRefresh(h), 'rt-mutated')
    assert.equal(calls, 0)
    const borrows = (h.service as unknown as { testBindingBorrows: Set<string> }).testBindingBorrows
    assert.equal(borrows.has('anthropic'), false, 'the refused borrow left its marker behind')
  } finally {
    h.credentials.raw.modifyRecord = realModify
    await h.close()
  }
})

test('an aborted finish fails the row test and a max-tokens finish passes it', async () => {
  // PR review SF3: only a real completion ends the probe as a pass. The ping
  // asks for one token, so `max-tokens` is the expected completion; `aborted`
  // means the provider stopped the request, not that it answered.
  const { h, first } = await harnessWithTwoProjectedAccounts()
  try {
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      yield { type: 'finish', reason: { kind: 'aborted' } }
    } as any)
    const aborted = await h.service.testKey('anthropic', first.rowId)
    assert.equal(aborted.ok, false)
    assert.match(String(aborted.error), /aborted/)

    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      yield { type: 'finish', reason: { kind: 'max-tokens' } }
    } as any)
    const limited = await h.service.testKey('anthropic', first.rowId)
    assert.equal(limited.ok, true)
    assert.equal(liveProjectionRefresh(h), 'rt-second')
  } finally {
    await h.close()
  }
})

// Plan key-test-recovery: the installed `@deepseek-ai/dsh-llm` finish union is
// `stop | tool-calls | max-tokens | aborted | error`, so a healthy real
// one-token answer ends with `max-tokens` and must be reported as a pass.
test('a stream ending with max-tokens reports the row test as a pass', async () => {
  const { h, first } = await harnessWithTwoProjectedAccounts()
  try {
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      yield { type: 'finish', reason: { kind: 'max-tokens' } }
    } as any)
    const result = await h.service.testKey('anthropic', first.rowId)
    assert.equal(result.ok, true, String(result.error))
    assert.equal(liveProjectionRefresh(h), 'rt-second')
  } finally {
    await h.close()
  }
})

// A row test borrows a projection for its provider. These cases pin the
// isolation and the compare-by-payload restoration: an ordinary request must
// not be served by (or attributed to) the borrowed grant, a rotation the ping
// caused must reach the tested row, a foreign payload must survive, and a
// restoration that did not land must fail the test.

/**
 * Two seeded anthropic accounts with the second one projected — the setup
 * every OAuth-row test case needs: an account to test and a user projection
 * to restore.
 */
async function harnessWithTwoProjectedAccounts() {
  const h = await harness()
  h.settings.valueOf('llm-pi-ai').providers['anthropic'] = { models: [{ id: 'claude-test-model' }] }
  await h.service.adoptProvider('anthropic')
  const first = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-first', email: 'first@example.com', refresh: 'rt-first' })
  const second = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-second', email: 'second@example.com', refresh: 'rt-second' })
  h.credentials.records.set(GRANT_KEY, grantPayload({ refresh: 'rt-second', accountId: 'acc-second', email: 'second@example.com' }))
  await h.service.activateAccount('anthropic', second.rowId)
  return { h, first, second }
}

// C1: a route served by a projected OAuth account resolves the account's
// stored grant. The adapter only hands pi-ai an `apiKey` override when the
// profile names an `apiKeyEnv`, and Task 1 deliberately unsets that reference
// while a projection is live, so the test scope's pinned literal is never
// consulted: an api-key row test here would report a pass for a key the
// request did not carry. The row is refused with the serving source instead,
// without a request and without borrowing or deleting the projection.
test('an api-key test is refused while the oauth account serves the route', async () => {
  const h = await harness()
  try {
    h.settings.valueOf('llm-pi-ai').providers['anthropic'] = { models: [{ id: 'claude-test-model' }] }
    await h.service.adoptProvider('anthropic')
    const account = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-first', email: 'first@example.com', refresh: 'rt-first' })
    h.credentials.records.set(GRANT_KEY, grantPayload({ refresh: 'rt-first', accountId: 'acc-first', email: 'first@example.com' }))
    await h.service.activateAccount('anthropic', account.rowId)
    const keyRow = h.store.provider('anthropic')!.keys.find(row => row.kind === 'api-key')!
    let calls = 0
    // A route that answers successfully: on the pre-fix path this yielded a
    // false pass for a key the request never carried.
    h.llm.stream = (options: Record<string, any>) => {
      calls += 1
      return h.service.streamListener(options as any, async function* () {
        await h.credentials.raw.resolve(h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].apiKeyEnv)
        yield { type: 'finish', reason: { kind: 'stop' } }
      } as any)
    }

    const result = await h.service.testKey('anthropic', keyRow.id)

    assert.equal(result.ok, false)
    assert.equal(result.latencyMs, 0)
    // The refusal names the credential actually serving the route.
    assert.match(String(result.error), /served by its OAuth account/)
    assert.match(String(result.error), /API key pool is not in use/)
    // No request was sent for a key this route cannot carry…
    assert.equal(calls, 0)
    // …and the account's projection is untouched (no borrow, no delete).
    const live = h.credentials.records.get(GRANT_KEY)!
    assert.equal((live.payload as Record<string, unknown>).refresh, 'rt-first')
    const rows = h.service.getState().providers.find(entry => entry.provider === 'anthropic')!.keys
    assert.equal(rows.find(row => row.id === account.rowId)!.projected, true)
    assert.notEqual(rows.find(row => row.id === keyRow.id)!.projected, true)
    assert.equal(h.store.provider('anthropic')!.keys.find(row => row.id === keyRow.id)!.totalUses, 0)
  } finally {
    await h.close()
  }
})

// The refusal above is about the serving source, not the row: once the
// account is demoted the profile is bound to the pool again, so the very same
// api-key row is testable and carries its own literal.
test('an api-key test works again after the projection is demoted', async () => {
  const h = await harness()
  try {
    h.settings.valueOf('llm-pi-ai').providers['anthropic'] = { models: [{ id: 'claude-test-model' }] }
    await h.service.adoptProvider('anthropic')
    const account = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-first', email: 'first@example.com', refresh: 'rt-first' })
    h.credentials.records.set(GRANT_KEY, grantPayload({ refresh: 'rt-first', accountId: 'acc-first', email: 'first@example.com' }))
    await h.service.activateAccount('anthropic', account.rowId)
    const provider = h.store.provider('anthropic')!
    const keyRow = provider.keys.find(row => row.kind === 'api-key')!
    const literal = h.credentials.refs.get(keyRow.ref)!
    await h.service.fallbackToKeys('anthropic')
    assert.equal(h.credentials.records.has(GRANT_KEY), false)
    const resolved: Array<string | undefined> = []
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      resolved.push((await h.credentials.raw.resolve(provider.brokerRef))?.value)
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)

    const result = await h.service.testKey('anthropic', keyRow.id)

    assert.equal(result.ok, true)
    assert.deepEqual(resolved, [literal])
  } finally {
    await h.close()
  }
})

test('an oauth test keeps the borrowed projection away from ordinary requests', async () => {
  const { h, first, second } = await harnessWithTwoProjectedAccounts()
  try {
    const provider = h.store.provider('anthropic')!
    let releaseTest!: () => void
    const testGate = new Promise<void>(resolve => { releaseTest = resolve })
    let enterTest!: () => void
    const testEntered = new Promise<void>(resolve => { enterTest = resolve })
    const projections: Array<string | undefined> = []
    const ordinaryStarted: Array<string | undefined> = []
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      const projection = h.credentials.records.get(GRANT_KEY)
      const refresh = (projection?.payload as Record<string, unknown> | undefined)?.refresh as string | undefined
      if (options.maxTokens === 1) {
        projections.push(refresh)
        enterTest()
        await testGate
        yield { type: 'finish', reason: { kind: 'stop' } }
        return
      }
      ordinaryStarted.push(refresh)
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)

    const testRun = h.service.testKey('anthropic', first.rowId)
    await testEntered
    // The test window is open: the borrowed grant is the live projection.
    assert.deepEqual(projections, ['rt-first'])

    const ordinary = h.llm.stream({
      provider: 'anthropic',
      model: 'claude-test-model',
      messages: [{ role: 'user', content: [{ type: 'text', text: 'hello' }] }],
      maxTokens: 64,
    })
    const iterator = ordinary[Symbol.asyncIterator]()
    const ordinaryNext = iterator.next()
    await new Promise(resolve => setTimeout(resolve, 20))
    // The ordinary request waits for the test; it is not served by the
    // borrowed grant.
    assert.deepEqual(ordinaryStarted, [])
    assert.deepEqual(projections, ['rt-first'])

    releaseTest()
    assert.equal((await testRun).ok, true)
    await ordinaryNext
    // After the restore it runs on the user's own projection…
    assert.deepEqual(ordinaryStarted, ['rt-second'])
    // …and its outcome is not attributed to the tested account.
    const rows = h.store.provider('anthropic')!.keys
    assert.equal(rows.find(row => row.id === first.rowId)!.totalUses, 0)
    assert.equal(rows.find(row => row.id === second.rowId)!.totalUses, 1)
    assert.ok(provider.keys.find(row => row.id === second.rowId)!.lastUsedAt > 0)
  } finally {
    await h.close()
  }
})

test('a rotation during an oauth test is written back before the projection is restored', async () => {
  const { h, first, second } = await harnessWithTwoProjectedAccounts()
  try {
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      if (options.maxTokens === 1) {
        // pi-ai refreshes the borrowed grant during the ping and commits the
        // rotated payload to the projection.
        h.credentials.records.set(GRANT_KEY, grantPayload({
          refresh: 'rt-first-rotated',
          access: 'at-rotated',
          accountId: 'acc-first',
          email: 'first@example.com',
        }))
        h.emitEvent('credentials/record-updated', GRANT_KEY)
      }
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)

    const result = await h.service.testKey('anthropic', first.rowId)

    assert.equal(result.ok, true)
    // The rotation reached the tested row before the previous projection
    // returned: its grant reference follows the rotated payload…
    const rotatedRef = accountRef('anthropic', createHash('sha256').update('rt-first-rotated').digest('hex').slice(0, 12))
    const row = h.store.provider('anthropic')!.keys.find(candidate => candidate.id === first.rowId)!
    assert.equal(row.oauth!.grantRef, rotatedRef)
    const stored = h.credentials.records.get(rotatedRef)!
    assert.equal(stored.kind, 'grant')
    assert.equal((stored.payload as Record<string, unknown>).refresh, 'rt-first-rotated')
    // …the superseded pre-test generation is gone…
    assert.equal(h.credentials.records.has(first.grantRef), false)
    // …and the user's projection is back on their account.
    const restored = h.credentials.records.get(GRANT_KEY)!
    assert.equal((restored.payload as Record<string, unknown>).refresh, 'rt-second')
    const rows = h.service.getState().providers.find(entry => entry.provider === 'anthropic')!.keys
    assert.equal(rows.find(candidate => candidate.id === second.rowId)!.projected, true)
    assert.notEqual(rows.find(candidate => candidate.id === first.rowId)!.projected, true)
  } finally {
    await h.close()
  }
})

test('a foreign projection written during the test window is not overwritten', async () => {
  const { h, first } = await harnessWithTwoProjectedAccounts()
  try {
    const other = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-other', email: 'other@example.com', refresh: 'rt-other' })
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      if (options.maxTokens === 1) {
        // A native writer (another sign-in) replaces the projection while the
        // test request runs.
        h.credentials.records.set(GRANT_KEY, grantPayload({
          refresh: 'rt-other',
          access: 'at-other',
          accountId: 'acc-other',
          email: 'other@example.com',
        }))
        h.emitEvent('credentials/record-updated', GRANT_KEY)
      }
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)

    const result = await h.service.testKey('anthropic', first.rowId)

    assert.equal(result.ok, true)
    // The foreign payload survives untouched…
    const live = h.credentials.records.get(GRANT_KEY)!
    assert.equal(live.kind, 'grant')
    assert.equal((live.payload as Record<string, unknown>).refresh, 'rt-other')
    // …and the owner follows what is actually stored.
    const rows = h.service.getState().providers.find(entry => entry.provider === 'anthropic')!.keys
    assert.equal(rows.find(candidate => candidate.id === other.rowId)!.projected, true)
    assert.notEqual(rows.find(candidate => candidate.id === first.rowId)!.projected, true)
  } finally {
    await h.close()
  }
})

test('an externally removed projection is not resurrected by an oauth test', async () => {
  const { h, first } = await harnessWithTwoProjectedAccounts()
  try {
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      if (options.maxTokens === 1) {
        // The projection is removed during the ping by a writer outside the
        // provider's grant chain (a release, a native sign-out); the seam
        // broadcasts the post-commit removal like any other record write.
        await h.credentials.raw.deleteRecord(GRANT_KEY)
      }
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)

    const result = await h.service.testKey('anthropic', first.rowId)

    assert.equal(result.ok, true)
    // The removal stands: the pre-test projection is not written back.
    assert.equal(h.credentials.records.has(GRANT_KEY), false)
    // No row is projected any more — the owner map follows the empty store.
    const rows = h.service.getState().providers.find(entry => entry.provider === 'anthropic')!.keys
    assert.equal(rows.filter(candidate => candidate.projected === true).length, 0)
  } finally {
    await h.close()
  }
})

test('a failed restore fails the test and keeps the owner on the live grant', async () => {
  const { h, first, second } = await harnessWithTwoProjectedAccounts()
  try {
    let failFirstRestore = true
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      if (options.maxTokens === 1 && failFirstRestore) {
        // The projection write that puts the pre-test payload back fails.
        failFirstRestore = false
        h.credentials.raw.failModifyRecord = true
      }
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)

    const result = await h.service.testKey('anthropic', first.rowId)

    assert.equal(result.ok, false)
    assert.match(String(result.error), /could not be restored/)
    // The store still holds the borrowed grant: the owner must name that row,
    // not the pre-test account.
    const live = h.credentials.records.get(GRANT_KEY)!
    assert.equal((live.payload as Record<string, unknown>).refresh, 'rt-first')
    const state = h.service.getState()
    const rows = state.providers.find(entry => entry.provider === 'anthropic')!.keys
    assert.equal(rows.find(candidate => candidate.id === first.rowId)!.projected, true)
    assert.notEqual(rows.find(candidate => candidate.id === second.rowId)!.projected, true)
    assert.ok(state.warnings.some(warning => /could not be restored/.test(warning)))

    // PR review MF1: a cleanup that failed on the normal path must leave the
    // provider fenced and isolated exactly as an abandoned window does. The
    // borrow marker is still set, so serving this route would use the tested
    // account's credential.
    await assert.rejects(
      () => consume(h.llm.stream({ provider: 'anthropic', model: 'claude-test-model', messages: [], maxTokens: 64 })),
      /still being cleaned up/,
    )
    // A second test is refused too, instead of borrowing the unreconciled
    // route again.
    const refused = await h.service.testKey('anthropic', second.rowId)
    assert.equal(refused.ok, false)
    assert.match(String(refused.error), /still being cleaned up/)

    // Once the seam answers again, the recovery the fence relies on
    // converges: the pre-test projection is back and the route serves again.
    h.credentials.raw.failModifyRecord = false
    const retried = await h.service.testKey('anthropic', first.rowId)
    assert.equal(retried.ok, true)
    assert.equal(liveProjectionRefresh(h), 'rt-second')
    const converged = h.service.getState().providers.find(entry => entry.provider === 'anthropic')!.keys
    assert.equal(converged.find(candidate => candidate.id === second.rowId)!.projected, true)
    assert.notEqual(converged.find(candidate => candidate.id === first.rowId)!.projected, true)
    await consume(h.llm.stream({ provider: 'anthropic', model: 'claude-test-model', messages: [], maxTokens: 64 }))
  } finally {
    h.credentials.raw.failModifyRecord = false
    await h.close()
  }
})

// QC fix wave — the row test must prove the route actually serves the tested
// credential (B1), never revert a rotation of the serving account (B2), keep
// its isolation bounded (B3) and invisible to the binding authority (B4),
// defer the provider stream on both isolation branches (B5), and refuse while
// account ownership is still loading (B6).

test('an oauth row test borrows a broker-bound route and restores the binding', async () => {
  const h = await harness()
  try {
    h.settings.valueOf('llm-pi-ai').providers['anthropic'] = { models: [{ id: 'claude-test-model' }] }
    await h.service.adoptProvider('anthropic')
    const record = h.store.provider('anthropic')!
    // The key pool serves the route: adoption bound the profile to the broker.
    assert.equal(h.settings.valueOf('llm-pi-ai').providers['anthropic'].apiKeyEnv, record.brokerRef)
    const account = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-only', email: 'only@example.com', refresh: 'rt-only' })
    const seen: Array<{ apiKeyEnv: string | undefined; projection: string | undefined }> = []
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      const profile = h.settings.valueOf('llm-pi-ai').providers['anthropic'] as Record<string, any>
      const projection = h.credentials.records.get(GRANT_KEY)
      seen.push({
        apiKeyEnv: profile.apiKeyEnv as string | undefined,
        projection: (projection?.payload as Record<string, unknown> | undefined)?.refresh as string | undefined,
      })
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)

    const result = await h.service.testKey('anthropic', account.rowId)

    assert.equal(result.ok, true)
    // The request ran on the account grant, not on the broker reference…
    assert.deepEqual(seen, [{ apiKeyEnv: undefined, projection: 'rt-only' }])
    // …and the binding the route had before the test is back.
    assert.equal(h.settings.valueOf('llm-pi-ai').providers['anthropic'].apiKeyEnv, record.brokerRef)
    assert.equal(h.credentials.records.has(GRANT_KEY), false)
    const view = h.service.getState().providers.find(entry => entry.provider === 'anthropic')!
    assert.equal(view.bindingHealthy, true)

    // An ordinary request after the test still resolves the pool key.
    const keyRow = record.keys.find(candidate => candidate.kind === 'api-key')!
    const resolved: Array<string | undefined> = []
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      resolved.push((await h.credentials.raw.resolve(record.brokerRef))?.value)
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)
    await consume(h.llm.stream({ provider: 'anthropic', model: 'claude-test-model', messages: [], maxTokens: 64 }))
    assert.deepEqual(resolved, [h.credentials.refs.get(keyRow.ref)])
  } finally {
    await h.close()
  }
})

test('an api-key test is refused on a mismatch route', async () => {
  const h = await harness()
  try {
    h.settings.valueOf('llm-pi-ai').providers['anthropic'] = { models: [{ id: 'claude-test-model' }] }
    await h.service.adoptProvider('anthropic')
    const account = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-only', email: 'only@example.com', refresh: 'rt-only' })
    // The user took the profile back in Models: a reference Keys Manager never
    // wrote. pi-ai resolves it before the pinned literal, so a test here could
    // report a pass for a key the request never carried.
    h.settings.valueOf('llm-pi-ai').providers['anthropic'].apiKeyEnv = 'ANTHROPIC_AUTH_TOKEN'
    const keyRow = h.store.provider('anthropic')!.keys.find(candidate => candidate.kind === 'api-key')!
    let calls = 0
    // A route that answers successfully: on the pre-fix path this yielded a
    // false pass for a key the request never carried.
    h.llm.stream = (options: Record<string, any>) => {
      calls += 1
      return h.service.streamListener(options as any, async function* () {
        await h.credentials.raw.resolve(h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].apiKeyEnv)
        yield { type: 'finish', reason: { kind: 'stop' } }
      } as any)
    }

    const result = await h.service.testKey('anthropic', keyRow.id)

    assert.equal(result.ok, false)
    assert.equal(result.latencyMs, 0)
    // The refusal names the credential reference that actually serves the route.
    assert.match(String(result.error), /ANTHROPIC_AUTH_TOKEN/)
    assert.equal(calls, 0)
    assert.equal(h.settings.valueOf('llm-pi-ai').providers['anthropic'].apiKeyEnv, 'ANTHROPIC_AUTH_TOKEN')

    // The mismatch is about the serving source, not the row: an OAuth row is
    // refused with the same named source (and without borrowing anything).
    const accountResult = await h.service.testKey('anthropic', account.rowId)
    assert.equal(accountResult.ok, false)
    assert.match(String(accountResult.error), /ANTHROPIC_AUTH_TOKEN/)
    assert.equal(calls, 0)
    assert.equal(h.credentials.records.has(GRANT_KEY), false)

    // The same route with no managed binding at all: no `apiKeyEnv` override
    // means pi-ai reads its own stored credential, so the pinned literal never
    // reaches the request either.
    delete h.settings.valueOf('llm-pi-ai').providers['anthropic'].apiKeyEnv
    const unbound = await h.service.testKey('anthropic', keyRow.id)
    assert.equal(unbound.ok, false)
    assert.equal(calls, 0)
  } finally {
    await h.close()
  }
})

test('a rotation of the serving account during its own test survives', async () => {
  const { h, rowId, grantRef } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    h.settings.valueOf('llm-pi-ai').providers['anthropic'].models = [{ id: 'claude-test-model' }]
    // The tested row IS the route's projection: the case restoring the
    // pre-test payload would revert.
    await h.service.activateAccount('anthropic', rowId)
    const rotatedRef = accountRef('anthropic', createHash('sha256').update('rt-serving-rotated').digest('hex').slice(0, 12))
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      if (options.maxTokens === 1) {
        h.credentials.records.set(GRANT_KEY, grantPayload({
          refresh: 'rt-serving-rotated',
          access: 'at-rotated',
          accountId: 'acc-9',
          email: 'dev@example.com',
        }))
        h.emitEvent('credentials/record-updated', GRANT_KEY)
      }
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)

    const result = await h.service.testKey('anthropic', rowId)

    assert.equal(result.ok, true)
    // The queued echoes run after the test body; the account must end on the
    // rotated generation either way.
    await eventually(() => {
      const row = h.store.provider('anthropic')!.keys.find(candidate => candidate.id === rowId)!
      assert.equal(row.oauth!.grantRef, rotatedRef)
      const stored = h.credentials.records.get(rotatedRef)!
      assert.equal(stored.kind, 'grant')
      assert.equal((stored.payload as Record<string, unknown>).refresh, 'rt-serving-rotated')
      // The superseded generation is gone and the projection is the rotation.
      assert.equal(h.credentials.records.has(grantRef), false)
      const live = h.credentials.records.get(GRANT_KEY)!
      assert.equal((live.payload as Record<string, unknown>).refresh, 'rt-serving-rotated')
    })
  } finally {
    await h.close()
  }
})

// PR #26 review round 28 (Codex P1): the QC B2 rule ("the pre-test projection
// belonged to the tested row, so keep the live payload") cannot read a
// different generation of the SAME account as the row's own. A re-authentication
// that projected a newer payload before the borrow is captured as `previous`,
// the borrow's compare-and-swap then replaces it with the older stored grant,
// and keeping that borrow stranded the route on the stale generation — the next
// echo adopted it and deleted the newer one.
test('a borrow over a newer projection of the same account restores that newer one', async () => {
  const { h, rowId, grantRef: storedRef } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com', refresh: 'rt-seed-value' })
  try {
    h.settings.valueOf('llm-pi-ai').providers['anthropic'].models = [{ id: 'claude-test-model' }]
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)
    // The re-authentication's generation is the route's projection; the row
    // still names the generation it stored before that sign-in.
    const newerRef = accountRef('anthropic', createHash('sha256').update('rt-newer-value').digest('hex').slice(0, 12))
    const newer = grantPayload({ refresh: 'rt-newer-value', access: 'at-newer', accountId: 'acc-9', email: 'dev@example.com' })
    h.credentials.records.set(newerRef, structuredClone(newer))
    h.credentials.records.set(GRANT_KEY, structuredClone(newer))

    const result = await h.service.testKey('anthropic', rowId)

    assert.equal(result.ok, true)
    // The route carries the newer projection the borrow stood on…
    await eventually(() => assert.equal(liveProjectionRefresh(h), 'rt-newer-value'))
    // …and the row follows it, so the newer generation's record survives while
    // the older stored generation is the one cleaned up.
    await drainGrantChain(h, 'anthropic')
    const row = h.store.provider('anthropic')!.keys.find(candidate => candidate.id === rowId)!
    assert.equal(row.oauth!.grantRef, newerRef)
    assert.equal(h.credentials.records.has(newerRef), true)
    assert.equal((h.credentials.records.get(newerRef)!.payload as Record<string, unknown>).refresh, 'rt-newer-value')
    assert.equal(h.credentials.records.has(storedRef), false)
  } finally {
    await h.close()
  }
})

test('a stalled credential read in an oauth test does not park ordinary requests past the isolation deadline', async () => {
  const { h, first } = await harnessWithTwoProjectedAccounts()
  let testRun: Promise<KeyTestResult> | undefined
  let releaseRead: (() => void) | undefined
  const realRead = h.credentials.raw.readRecord.bind(h.credentials.raw)
  try {
    const provider = h.store.provider('anthropic')!
    const row = provider.keys.find(candidate => candidate.id === first.rowId)!
    const readGate = new Promise<void>(resolve => { releaseRead = resolve })
    let stalled = false
    h.credentials.raw.readRecord = async (key: string): Promise<FakeCredentialRecord | undefined> => {
      if (key === row.oauth!.grantRef && !stalled) {
        stalled = true
        await readGate
      }
      return realRead(key)
    }
    ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 40
    const ordinaryStarted: Array<string | undefined> = []
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      const projection = h.credentials.records.get(GRANT_KEY)
      ordinaryStarted.push((projection?.payload as Record<string, unknown> | undefined)?.refresh as string | undefined)
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)

    testRun = h.service.testKey('anthropic', first.rowId)
    await eventually(() => assert.equal(stalled, true))
    // The test is parked on an untimed credential read; the ordinary request
    // must resume after the bounded wait instead of waiting for it.
    const resumed = await Promise.race([
      consume(h.llm.stream({ provider: 'anthropic', model: 'claude-test-model', messages: [], maxTokens: 64 })).then(() => true),
      new Promise<boolean>(resolve => setTimeout(() => resolve(false), 1500)),
    ])
    assert.equal(resumed, true, 'the ordinary request resumed after the bounded wait')
    // The borrow never landed: the request ran on the user's own projection.
    assert.deepEqual(ordinaryStarted, ['rt-second'])
  } finally {
    h.credentials.raw.readRecord = realRead
    releaseRead?.()
    await testRun?.catch(() => undefined)
    await h.close()
  }
})

test('an addKey during an oauth test window does not persist an unbind', async () => {
  const h = await harness()
  try {
    h.settings.valueOf('llm-pi-ai').providers['anthropic'] = { models: [{ id: 'claude-test-model' }] }
    await h.service.adoptProvider('anthropic')
    const account = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-only', email: 'only@example.com', refresh: 'rt-only' })
    const record = h.store.provider('anthropic')!
    let releaseTest!: () => void
    const testGate = new Promise<void>(resolve => { releaseTest = resolve })
    let enterTest!: () => void
    const testEntered = new Promise<void>(resolve => { enterTest = resolve })
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      if (options.maxTokens === 1) {
        enterTest()
        await testGate
      }
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)

    const testRun = h.service.testKey('anthropic', account.rowId)
    await testEntered
    // A mutation landing inside the borrowed window must not persist a binding
    // decision derived from the borrowed world.
    await h.service.addKey('anthropic', 'during-test', 'sk-during-test')
    releaseTest()
    assert.equal((await testRun).ok, true)
    // The restored state re-syncs at window end: the pool serves again, so the
    // profile is bound to the broker exactly as before the test.
    assert.equal(h.settings.valueOf('llm-pi-ai').providers['anthropic'].apiKeyEnv, record.brokerRef)
    const view = h.service.getState().providers.find(entry => entry.provider === 'anthropic')!
    assert.equal(view.bindingHealthy, true)
  } finally {
    await h.close()
  }
})

test('a mismatch route builds its provider stream only when the request starts', async () => {
  const h = await harness()
  try {
    h.settings.valueOf('llm-pi-ai').providers['anthropic'] = { models: [{ id: 'claude-test-model' }] }
    await h.service.adoptProvider('anthropic')
    // The user took the profile back: `mismatch` is the isolation branch whose
    // stream used to be constructed before the wait.
    h.settings.valueOf('llm-pi-ai').providers['anthropic'].apiKeyEnv = 'ANTHROPIC_AUTH_TOKEN'
    assert.equal(h.service.getState().providers.find(entry => entry.provider === 'anthropic')!.bindingHealthy, false)

    let opened = 0
    const open = (): AsyncIterable<unknown> => {
      opened += 1
      return {
        [Symbol.asyncIterator]: () => ({
          async next(): Promise<IteratorResult<unknown>> { return { done: true, value: undefined } },
        }),
      }
    }
    const stream = h.service.streamListener(
      { provider: 'anthropic', model: 'claude-test-model', messages: [], maxTokens: 8 } as any,
      open as any,
    )
    // Construction is deferred until the wrapper's first pull.
    assert.equal(opened, 0)
    for await (const _chunk of stream) {
      // drain
    }
    assert.equal(opened, 1)

    // A consumer that never starts must not construct (or leak) the provider
    // stream at all.
    let abandoned = 0
    const cancelled = h.service.streamListener(
      { provider: 'anthropic', model: 'claude-test-model', messages: [], maxTokens: 8 } as any,
      (() => {
        abandoned += 1
        return {
          [Symbol.asyncIterator]: () => ({
            async next(): Promise<IteratorResult<unknown>> { return { done: true, value: undefined } },
          }),
        }
      }) as any,
    )
    await cancelled[Symbol.asyncIterator]().return?.()
    assert.equal(abandoned, 0)
  } finally {
    await h.close()
  }
})

test('an oauth test refuses while account ownership is still loading', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const realRead = h.credentials.raw.readRecord.bind(h.credentials.raw)
  try {
    h.settings.valueOf('llm-pi-ai').providers['anthropic'].models = [{ id: 'claude-test-model' }]
    // The ownership hydration read is the slow one: the test must not decide a
    // serving source from an ownership map that has not landed yet.
    h.credentials.raw.readRecord = async (key: string): Promise<FakeCredentialRecord | undefined> => {
      if (key === GRANT_KEY) {
        await new Promise(resolve => setTimeout(resolve, 60))
        return undefined
      }
      return realRead(key)
    }
    let calls = 0
    h.llm.stream = () => {
      calls += 1
      return (async function* () {})()
    }
    const restarted = new KeysManagerService(h.ctx as unknown as HostContext, h.store)
    ;(restarted as unknown as { hydrationWaitMs: number }).hydrationWaitMs = 10

    const result = await restarted.testKey('anthropic', rowId)

    assert.equal(result.ok, false)
    assert.equal(result.latencyMs, 0)
    assert.match(String(result.error), /ownership is still loading/)
    assert.equal(calls, 0)
  } finally {
    h.credentials.raw.readRecord = realRead
    await h.close()
  }
})

test('an unreadable settings snapshot is distinguished from a missing model', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    const target = h.store.provider('zai-coding-cn')!.keys[0]!
    h.settings.failDescribe = true
    let calls = 0
    h.llm.stream = () => {
      calls += 1
      return (async function* () {})()
    }
    const result = await h.service.testKey('zai-coding-cn', target.id)
    assert.equal(result.ok, false)
    assert.match(String(result.error), /settings could not be read/)
    assert.doesNotMatch(String(result.error), /No model is configured/)
    assert.equal(calls, 0)
  } finally {
    h.settings.failDescribe = false
    await h.close()
  }
})

// QC fix wave 2 (B3 follow-up): the watchdog released the provider's slot
// without putting back what the abandoned test had borrowed, so ordinary
// traffic resumed against the tested account's grant. These four cases pin the
// abandon-safe window: the cleanup, the isolation ordering, the fence and the
// late settlement.

/** The refresh token the live anthropic projection carries, if any. */
function liveProjectionRefresh(h: Harness): string | undefined {
  const record = h.credentials.records.get(GRANT_KEY)
  return (record?.payload as Record<string, unknown> | undefined)?.refresh as string | undefined
}

test('an abandoned oauth test does not leave the borrowed grant serving ordinary requests', async () => {
  const { h, first } = await harnessWithTwoProjectedAccounts()
  let releaseTest: (() => void) | undefined
  let testRun: Promise<KeyTestResult> | undefined
  try {
    const testGate = new Promise<void>(resolve => { releaseTest = resolve })
    let testEntered!: () => void
    const entered = new Promise<void>(resolve => { testEntered = resolve })
    const ordinaryStarted: Array<string | undefined> = []
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      const projection = h.credentials.records.get(GRANT_KEY)
      const refresh = (projection?.payload as Record<string, unknown> | undefined)?.refresh as string | undefined
      if (options.maxTokens === 1) {
        testEntered()
        // The test request itself never settles: the seam offers no
        // cancellation, so the watchdog is the only thing that ends the window.
        await testGate
        yield { type: 'finish', reason: { kind: 'stop' } }
        return
      }
      ordinaryStarted.push(refresh)
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)
    ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 30

    testRun = h.service.testKey('anthropic', first.rowId)
    await entered
    // The window is open: the tested account's grant IS the live projection.
    assert.equal(liveProjectionRefresh(h), 'rt-first')
    // The abandoned window puts the borrowed projection back on its own…
    await eventually(() => assert.equal(liveProjectionRefresh(h), 'rt-second'))
    // …but its request is still running and can rewrite that projection, so the
    // provider stays isolated: ordinary traffic is refused instead of being
    // served by the credential the abandoned test borrowed (PR review round 21).
    await assert.rejects(
      () => consume(h.llm.stream({ provider: 'anthropic', model: 'claude-test-model', messages: [], maxTokens: 64 })),
      /still being cleaned up/,
    )
    assert.deepEqual(ordinaryStarted, [])
    // Once that request settles the route is handed back, and ordinary traffic
    // is served by the user's account again.
    releaseTest?.()
    await testRun!
    await consume(h.llm.stream({ provider: 'anthropic', model: 'claude-test-model', messages: [], maxTokens: 64 }))
    assert.deepEqual(ordinaryStarted, ['rt-second'])
  } finally {
    releaseTest?.()
    await testRun?.catch(() => undefined)
    await h.close()
  }
})

test('an abandoned oauth test restores the binding it released', async () => {
  const h = await harness()
  let releaseTest: (() => void) | undefined
  let testRun: Promise<KeyTestResult> | undefined
  try {
    h.settings.valueOf('llm-pi-ai').providers['anthropic'] = { models: [{ id: 'claude-test-model' }] }
    await h.service.adoptProvider('anthropic')
    const record = h.store.provider('anthropic')!
    const account = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-first', email: 'first@example.com', refresh: 'rt-first' })
    // The key pool serves this route, so an oauth row test releases the broker
    // reference for its window (QC B1).
    assert.equal(h.settings.valueOf('llm-pi-ai').providers['anthropic'].apiKeyEnv, record.brokerRef)

    const testGate = new Promise<void>(resolve => { releaseTest = resolve })
    let testEntered!: () => void
    const entered = new Promise<void>(resolve => { testEntered = resolve })
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      if (options.maxTokens === 1) {
        testEntered()
        await testGate
      }
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)
    ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 30

    testRun = h.service.testKey('anthropic', account.rowId)
    await entered
    // The window released the binding and borrowed the account's grant.
    assert.equal(h.settings.valueOf('llm-pi-ai').providers['anthropic'].apiKeyEnv, undefined)
    assert.equal(liveProjectionRefresh(h), 'rt-first')
    // The abandoned window must hand the route back exactly as it found it.
    await eventually(() => assert.equal(h.settings.valueOf('llm-pi-ai').providers['anthropic'].apiKeyEnv, record.brokerRef))
    assert.equal(liveProjectionRefresh(h), undefined)
  } finally {
    releaseTest?.()
    await testRun?.catch(() => undefined)
    await h.close()
  }
})

// PR review round 13: an OAuth adapter that ignores the abort can refresh the
// borrowed grant AFTER the watchdog's cleanup already restored the user's
// projection and released the provider. The abandoned window then skipped its
// cleanup when the request finally settled, leaving the tested account
// projected and serving ordinary traffic. The settlement now reconciles the
// late write: the newer generation is written back to the tested row and the
// route is projected back to what the test found.

test('an abandoned test reconciles the projection its late request rewrote', async () => {
  const { h, first } = await harnessWithTwoProjectedAccounts()
  let releaseTest: (() => void) | undefined
  let testRun: Promise<KeyTestResult> | undefined
  try {
    const testGate = new Promise<void>(resolve => { releaseTest = resolve })
    let testEntered!: () => void
    const entered = new Promise<void>(resolve => { testEntered = resolve })
    const ordinaryStarted: Array<string | undefined> = []
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      if (options.maxTokens === 1) {
        testEntered()
        await testGate
        // The adapter ignored the abort and rewrote the borrowed projection
        // past the cleanup that already put the user's projection back.
        await h.credentials.raw.modifyRecord(GRANT_KEY, () => Promise.resolve(grantPayload({
          refresh: 'rt-first-refreshed',
          access: 'at-refreshed',
          accountId: 'acc-first',
          email: 'first@example.com',
        })))
        yield { type: 'finish', reason: { kind: 'stop' } }
        return
      }
      ordinaryStarted.push(liveProjectionRefresh(h))
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)
    ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 30

    testRun = h.service.testKey('anthropic', first.rowId)
    await entered
    // The watchdog already restored the user's projection before the late
    // write, so the late write is what puts the tested grant in service.
    await eventually(() => assert.equal(liveProjectionRefresh(h), 'rt-second'))
    releaseTest?.()
    const result = await testRun!

    // The settlement reconciles the late write away from the tested account…
    await eventually(() => assert.equal(liveProjectionRefresh(h), 'rt-second'))
    // …without losing the newer generation: it was written back to the row.
    const row = h.store.provider('anthropic')!.keys.find(key => key.id === first.rowId)!
    const rotatedRef = accountRef('anthropic', createHash('sha256').update('rt-first-refreshed').digest('hex').slice(0, 12))
    assert.equal(row.oauth!.grantRef, rotatedRef)
    assert.ok(h.credentials.records.has(rotatedRef))
    // Ordinary traffic is served by the user's account, never by the account
    // the abandoned test borrowed.
    await consume(h.llm.stream({ provider: 'anthropic', model: 'claude-test-model', messages: [], maxTokens: 64 }))
    assert.deepEqual(ordinaryStarted, ['rt-second'])
    // The wedged request never reports the pass it eventually produced.
    assert.equal(result.ok, false)
    assert.match(String(result.error), /abandoned/)
  } finally {
    releaseTest?.()
    await testRun?.catch(() => undefined)
    await h.close()
  }
})

// PR review round 21 (Codex P1): the cleanup can complete while the abandoned
// request is still running. Releasing the provider there admits ordinary
// traffic in the interval where the adapter can still refresh and rewrite the
// borrowed grant — and the record-updated reconciliation of that write queues
// behind the still-running request body. The isolation is therefore held until
// the request settles, which reconciles the late write before releasing.

test('an abandoned test holds the provider until its late request settles', async () => {
  const { h, first } = await harnessWithTwoProjectedAccounts()
  let releaseTest: (() => void) | undefined
  let testRun: Promise<KeyTestResult> | undefined
  try {
    const testGate = new Promise<void>(resolve => { releaseTest = resolve })
    let testEntered!: () => void
    const entered = new Promise<void>(resolve => { testEntered = resolve })
    const ordinaryStarted: Array<string | undefined> = []
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      if (options.maxTokens === 1) {
        testEntered()
        await testGate
        // The adapter ignored the abort and rewrites the borrowed projection
        // long after the watchdog's cleanup put the user's one back.
        await h.credentials.raw.modifyRecord(GRANT_KEY, () => Promise.resolve(grantPayload({
          refresh: 'rt-first-refreshed',
          access: 'at-refreshed',
          accountId: 'acc-first',
          email: 'first@example.com',
        })))
        yield { type: 'finish', reason: { kind: 'stop' } }
        return
      }
      ordinaryStarted.push(liveProjectionRefresh(h))
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)
    ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 30

    testRun = h.service.testKey('anthropic', first.rowId)
    await entered
    // The cleanup completed while the request is still parked: the borrowed
    // projection is back, but that request can still rewrite it.
    await eventually(() => assert.equal(liveProjectionRefresh(h), 'rt-second'))
    // An ordinary request is refused instead of being served during that
    // interval — never by the tested account's grant, and never through a route
    // whose projection the late write can still change.
    await assert.rejects(
      () => consume(h.llm.stream({ provider: 'anthropic', model: 'claude-test-model', messages: [], maxTokens: 64 })),
      /still being cleaned up/,
    )
    assert.deepEqual(ordinaryStarted, [], 'ordinary traffic was served while the abandoned request could still rewrite the projection')

    // The abandoned request now writes the tested grant back into service.
    releaseTest?.()
    const result = await testRun!
    // The settlement reconciled the late write before the provider was handed
    // back, so ordinary traffic is served by the user's account again.
    await eventually(() => assert.equal(liveProjectionRefresh(h), 'rt-second'))
    await consume(h.llm.stream({ provider: 'anthropic', model: 'claude-test-model', messages: [], maxTokens: 64 }))
    assert.deepEqual(ordinaryStarted, ['rt-second'])
    // The wedged request never reports the pass it eventually produced.
    assert.equal(result.ok, false)
    assert.match(String(result.error), /abandoned/)
  } finally {
    releaseTest?.()
    await testRun?.catch(() => undefined)
    await h.close()
  }
})

// PR #26 review round 28 (Codex P1): the mirror race of the held window. The
// request settles while the cleanup is still running, so `window.held` is not
// set yet and the settlement's reconcile reads the running cleanup as the
// route's owner and skips. The cleanup then observed a settled window, released
// the fence, and never re-read the write the adapter made after its own restore
// — ordinary traffic was served by the tested account's grant.
test('a settlement racing an active cleanup is reconciled before the provider is released', async () => {
  const { h, first } = await harnessWithTwoProjectedAccounts()
  let releaseTest: (() => void) | undefined
  let testRun: Promise<KeyTestResult> | undefined
  const realModify = h.credentials.raw.modifyRecord.bind(h.credentials.raw)
  let parked = false
  let releaseCleanup: (() => void) | undefined
  try {
    const testGate = new Promise<void>(resolve => { releaseTest = resolve })
    let testEntered!: () => void
    const entered = new Promise<void>(resolve => { testEntered = resolve })
    let restoreWritten!: () => void
    const restored = new Promise<void>(resolve => { restoreWritten = resolve })
    const cleanupGate = new Promise<void>(resolve => { releaseCleanup = resolve })
    const ordinaryStarted: Array<string | undefined> = []
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      if (options.maxTokens === 1) {
        testEntered()
        await testGate
        // The adapter ignored the abort and rewrote the borrowed projection.
        await h.credentials.raw.modifyRecord(GRANT_KEY, () => Promise.resolve(grantPayload({
          refresh: 'rt-first-refreshed',
          access: 'at-refreshed',
          accountId: 'acc-first',
          email: 'first@example.com',
        })))
        yield { type: 'finish', reason: { kind: 'stop' } }
        return
      }
      ordinaryStarted.push(liveProjectionRefresh(h))
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)
    ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 30
    // Park the watchdog's cleanup right after its restore write, so the late
    // write is exactly what a re-read after the restore would see.
    h.credentials.raw.modifyRecord = async (key: string, mutate: any): Promise<FakeCredentialRecord | undefined> => {
      const result = await realModify(key, mutate)
      const cleaning = (h.service as unknown as { cleaningTests: Set<string> }).cleaningTests
      if (key === GRANT_KEY && !parked && cleaning.has('anthropic')) {
        parked = true
        restoreWritten()
        await cleanupGate
      }
      return result
    }

    testRun = h.service.testKey('anthropic', first.rowId)
    await entered
    // The cleanup has put the projection back and now stops mid-flight.
    await restored
    // The abandoned request settles WHILE that cleanup is still running.
    releaseTest?.()
    const result = await testRun!
    assert.equal(parked, true, 'the abandoned window\'s cleanup did not reach its restore write')
    assert.equal(liveProjectionRefresh(h), 'rt-first-refreshed')
    // The cleanup now finishes and must reconcile the late write before it
    // releases the provider.
    releaseCleanup?.()
    await eventually(() => assert.equal(liveProjectionRefresh(h), 'rt-second'))
    await consume(h.llm.stream({ provider: 'anthropic', model: 'claude-test-model', messages: [], maxTokens: 64 }))
    assert.deepEqual(ordinaryStarted, ['rt-second'], 'the released route served the abandoned test\'s late projection')
    assert.equal(result.ok, false)
    assert.match(String(result.error), /abandoned/)
  } finally {
    releaseTest?.()
    releaseCleanup?.()
    h.credentials.raw.modifyRecord = realModify
    await testRun?.catch(() => undefined)
    await h.close()
  }
})

test('a new test is refused while a previous window is being cleaned up', async () => {
  const { h, first, second } = await harnessWithTwoProjectedAccounts()
  let releaseTest: (() => void) | undefined
  let testRun: Promise<KeyTestResult> | undefined
  const realRead = h.credentials.raw.readRecord.bind(h.credentials.raw)
  let stallCleanup = false
  try {
    const testGate = new Promise<void>(resolve => { releaseTest = resolve })
    let testEntered!: () => void
    const entered = new Promise<void>(resolve => { testEntered = resolve })
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      if (options.maxTokens === 1) {
        testEntered()
        await testGate
      }
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)
    ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 30
    ;(h.service as unknown as { testCleanupDeadlineMs: number }).testCleanupDeadlineMs = 50

    testRun = h.service.testKey('anthropic', first.rowId)
    await entered
    // From here the cleanup cannot read the projection at all: it needs the
    // same untimed seam the wedged test is parked in.
    stallCleanup = true
    h.credentials.raw.readRecord = async (key: string): Promise<FakeCredentialRecord | undefined> => {
      if (stallCleanup && key === GRANT_KEY) await new Promise<never>(() => {})
      return realRead(key)
    }
    await new Promise(resolve => setTimeout(resolve, 300))

    // The provider is still fenced: the aborted window never got its
    // projection back, so a second test must not borrow the route.
    const refusal = await Promise.race([
      h.service.testKey('anthropic', second.rowId),
      new Promise<KeyTestResult>(resolve => setTimeout(() => resolve({ ok: true, latencyMs: 0, error: 'the second test was not refused' }), 300)),
    ])
    assert.equal(refusal.ok, false)
    assert.match(String(refusal.error), /still being cleaned up/)

    // Ordinary traffic is refused too: the borrowed grant may still be live,
    // so waiting a bounded time and then serving the request would cross-use
    // the tested account's credential.
    await assert.rejects(
      () => consume(h.llm.stream({ provider: 'anthropic', model: 'claude-test-model', messages: [], maxTokens: 64 })),
      /still being cleaned up/,
    )
  } finally {
    stallCleanup = false
    h.credentials.raw.readRecord = realRead
    releaseTest?.()
    await testRun?.catch(() => undefined)
    await h.close()
  }
})

// QC fix wave 3 (W-001, W-002, S-004, S-003): the abandon window must not call
// itself clean while the borrow it recorded is still in flight, the fence must
// be able to clear itself from a later attempt, an already-known fence must not
// put the isolation deadline on the refusal path, and the window-end binding
// sync must run even when the test did not release the binding.

test('an abandoned test whose borrow write lands after the deadline keeps the provider isolated', async () => {
  const { h, first } = await harnessWithTwoProjectedAccounts()
  let releaseTest: (() => void) | undefined
  let releaseBorrow: (() => void) | undefined
  let releaseLanding: (() => void) | undefined
  let testRun: Promise<KeyTestResult> | undefined
  const realModify = h.credentials.raw.modifyRecord.bind(h.credentials.raw)
  let borrowStalled = false
  try {
    const borrowGate = new Promise<void>(resolve => { releaseBorrow = resolve })
    const landingGate = new Promise<void>(resolve => { releaseLanding = resolve })
    // The borrow write is parked BEFORE it lands, then held AFTER it landed and
    // before its promise resolves: the projection carries the tested account's
    // grant while the test's own continuation has not run yet.
    h.credentials.raw.modifyRecord = async (key: string, mutate: any): Promise<FakeCredentialRecord | undefined> => {
      if (key === GRANT_KEY && !borrowStalled) {
        borrowStalled = true
        await borrowGate
        const landed = await realModify(key, mutate)
        await landingGate
        return landed
      }
      return realModify(key, mutate)
    }
    const testGate = new Promise<void>(resolve => { releaseTest = resolve })
    let testEntered!: () => void
    const entered = new Promise<void>(resolve => { testEntered = resolve })
    const ordinaryStarted: Array<string | undefined> = []
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      const refresh = liveProjectionRefresh(h)
      if (options.maxTokens === 1) {
        testEntered()
        await testGate
        yield { type: 'finish', reason: { kind: 'stop' } }
        return
      }
      ordinaryStarted.push(refresh)
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)
    ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 30
    ;(h.service as unknown as { testCleanupDeadlineMs: number }).testCleanupDeadlineMs = 50

    testRun = h.service.testKey('anthropic', first.rowId)
    await eventually(() => assert.equal(borrowStalled, true))
    // The watchdog fired and the cleanup deadline passed while the borrow write
    // was still parked: a re-read can only see the pre-borrow payload, which
    // looks exactly like a foreign projection.
    await new Promise(resolve => setTimeout(resolve, 300))
    assert.equal(liveProjectionRefresh(h), 'rt-second')
    // The provider is its own until the borrow is reconciled: an ordinary
    // request may not be served from a route whose borrow has not landed.
    await assert.rejects(
      () => consume(h.llm.stream({ provider: 'anthropic', model: 'claude-test-model', messages: [], maxTokens: 64 })),
      /still being cleaned up/,
    )
    // Now the write lands. Its payload IS the tested account's grant until a
    // cleanup succeeds, so ordinary traffic must still not reach it.
    releaseBorrow?.()
    await eventually(() => assert.equal(liveProjectionRefresh(h), 'rt-first'))
    await assert.rejects(
      () => consume(h.llm.stream({ provider: 'anthropic', model: 'claude-test-model', messages: [], maxTokens: 64 })),
      /still being cleaned up/,
    )
    assert.deepEqual(ordinaryStarted, [])
    // The late settlement retries the cleanup, and only then does the route
    // serve the user's account again.
    releaseLanding?.()
    releaseTest?.()
    await eventually(() => assert.equal(liveProjectionRefresh(h), 'rt-second'))
    await consume(h.llm.stream({ provider: 'anthropic', model: 'claude-test-model', messages: [], maxTokens: 64 }))
    assert.deepEqual(ordinaryStarted, ['rt-second'])
  } finally {
    releaseBorrow?.()
    releaseLanding?.()
    releaseTest?.()
    h.credentials.raw.modifyRecord = realModify
    await testRun?.catch(() => undefined)
    await h.close()
  }
})

/* ------------------------------------------------------------------------- *
 * Transport accounts (`llm-omp-transports/<route>`)
 *
 * The transports package owns the record, the flow and the adapter that reads
 * it. Keys Manager lists/activates/removes the account beside the pi-ai pool
 * and must never route it through that pool: no `llm-pi-ai/<route>` record and
 * no `providers.<route>` profile may appear from any of these actions.
 * ------------------------------------------------------------------------- */

/** The flow the llm-omp-transports package registers for its gitlab-duo route. */
const TRANSPORT_FLOW = {
  key: 'llm-omp-transports/gitlab-duo',
  label: 'GitLab Duo',
  methods: [{ id: 'oauth', label: 'Sign in with GitLab Duo' }],
}

const DEVIN_FLOW = {
  key: 'llm-omp-transports/devin',
  label: 'Devin',
  methods: [
    { id: 'oauth', label: 'Sign in with Devin' },
    { id: 'devin-cli', label: 'Import from Devin CLI' },
  ],
}

const GITLAB_DUO_SCOPE = 'llm-omp-transports/gitlab-duo'
const TRANSPORT_NS = 'llm-omp-transports'

/** The grant payload the transports package writes for the gitlab-duo route. */
function transportGrant(overrides: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    access: 'gitlab-access',
    refresh: 'gitlab-refresh',
    expires: Date.now() + 3_600_000,
    email: 'dev@gitlab.example',
    accountId: 'user_1',
    ...overrides,
  }
}

function transportHarness(): Promise<Harness> {
  return harness([...piAiFlows(), TRANSPORT_FLOW])
}

/** A transport action may never write into the pi-ai pool. */
function assertNoPiAiProjection(h: Harness): void {
  assert.equal(h.credentials.records.has('llm-pi-ai/anthropic'), false)
  assert.equal((h.settings.valueOf('llm-pi-ai') as { providers: Record<string, unknown> }).providers.anthropic, undefined)
}

test('lists the gitlab-duo transport account from its own grant record', async () => {
  const h = await transportHarness()
  try {
    const payload = transportGrant()
    h.credentials.records.set(GITLAB_DUO_SCOPE, { kind: 'grant', payload })
    await h.service.refreshTransportAccounts()

    const state = h.service.buildState()
    assert.deepEqual(state.transportAccounts, [{
      id: 'gitlab-duo',
      scope: GITLAB_DUO_SCOPE,
      displayName: 'GitLab Duo',
      // The flow's own methods travel with the row so the card can offer one
      // button per way in, instead of assuming the pi-ai `oauth` literal.
      methods: [{ id: 'oauth', label: 'Sign in with GitLab Duo' }],
      email: 'dev@gitlab.example',
      accountId: 'user_1',
      expiresAt: payload.expires,
      status: 'active',
      active: true,
    }])
    // The route is a provider card of its own, but never a pi-ai pool member:
    // no managed record and no key row behind it.
    const gitlab = state.providers.find(provider => provider.provider === 'gitlab-duo')
    assert.equal(gitlab?.managed, false)
    assert.equal(gitlab?.keys.length, 0)
    // The snapshot never carries the grant payload itself.
    const text = JSON.stringify(state)
    assert.ok(!text.includes('gitlab-access'))
    assert.ok(!text.includes('gitlab-refresh'))
    assertNoPiAiProjection(h)
  } finally {
    await h.close()
  }
})

test('a transport route is a plugin route and is never key- or account-adoptable', async () => {
  const h = await transportHarness()
  try {
    const state = h.service.buildState()
    const view = state.providers.find(provider => provider.provider === 'gitlab-duo')
    assert.ok(view !== undefined)
    assert.equal(view.origin, 'plugin')
    assert.equal(view.transport, true)
    assert.equal(view.supported, false)
    assert.equal(view.accountSupported, false)
    assert.equal(view.managed, false)
    assert.match(view.reason ?? '', /transport plugin/i)
    // The card renders in the 已接管 section, but the published count stays
    // managed-only: the client derives its own number from the provider list.
    assert.equal(state.managedCount, 0)
  } finally {
    await h.close()
  }
})

test('adopting a transport route is refused before any settings write', async () => {
  const h = await transportHarness()
  try {
    // Declare the transport namespace: without it the call would abort on a
    // missing namespace and the no-write assertion below would prove nothing.
    h.settings.namespaces.push({ ns: TRANSPORT_NS, value: {}, revision: 1 })
    await assert.rejects(() => h.service.adoptProvider('devin'), /transport plugin/i)
    // The refusal lands before the settings layer is asked to write anything.
    assert.equal(h.settings.mutateCalls.length, 0)
    assert.deepEqual(h.settings.valueOf(TRANSPORT_NS), {})
    assert.equal(h.store.providers['devin'], undefined)
  } finally {
    await h.close()
  }
})

test('a fenced provider is cleaned up by the next test attempt', async () => {
  const { h, first, second } = await harnessWithTwoProjectedAccounts()
  let releaseTest: (() => void) | undefined
  let releaseReads: (() => void) | undefined
  let testRun: Promise<KeyTestResult> | undefined
  const realRead = h.credentials.raw.readRecord.bind(h.credentials.raw)
  let stallCleanup = false
  try {
    const testGate = new Promise<void>(resolve => { releaseTest = resolve })
    const readGate = new Promise<void>(resolve => { releaseReads = resolve })
    let testEntered!: () => void
    const entered = new Promise<void>(resolve => { testEntered = resolve })
    let testCalls = 0
    const logged: string[] = []
    ;(h.ctx.logger as { warn: (message: string) => void }).warn = message => logged.push(String(message))
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      if (options.maxTokens === 1) {
        testCalls += 1
        if (testCalls === 1) {
          testEntered()
          await testGate
        }
      }
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)
    ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 30
    ;(h.service as unknown as { testCleanupDeadlineMs: number }).testCleanupDeadlineMs = 50

    testRun = h.service.testKey('anthropic', first.rowId)
    await entered
    // From here the cleanup cannot read the projection: the fence can only
    // clear once the seam answers again.
    stallCleanup = true
    h.credentials.raw.readRecord = async (key: string): Promise<FakeCredentialRecord | undefined> => {
      if (stallCleanup && key === GRANT_KEY) await readGate
      return realRead(key)
    }
    await new Promise(resolve => setTimeout(resolve, 300))
    // The wedged test settles while the seam is still stalled, so the retry its
    // settlement triggers fails too: the fence now has nothing left to ride on.
    releaseTest?.()
    await testRun
    // One cleanup deadline past the settlement, so the retry the settlement
    // triggers has failed instead of clearing the fence.
    await new Promise(resolve => setTimeout(resolve, 200))
    // The seam recovers: the parked reads and the echoes queued behind them
    // drain, and only the fence is left to clear.
    stallCleanup = false
    h.credentials.raw.readRecord = realRead
    releaseReads?.()
    await new Promise(resolve => setTimeout(resolve, 100))

    const result = await h.service.testKey('anthropic', second.rowId)

    assert.equal(result.ok, true)
    assert.equal(testCalls, 2)
    // The fence is gone: the route serves ordinary traffic again.
    await consume(h.llm.stream({ provider: 'anthropic', model: 'claude-test-model', messages: [], maxTokens: 64 }))
    // Each failed attempt is reported, not only the first watchdog one.
    assert.ok(logged.some(message => /is still fenced/.test(message)), `no failed-attempt warning in: ${logged.join(' | ')}`)
  } finally {
    stallCleanup = false
    h.credentials.raw.readRecord = realRead
    releaseReads?.()
    releaseTest?.()
    await testRun?.catch(() => undefined)
    await h.close()
  }
})

test('ordinary traffic is refused immediately while the fence is known', async () => {
  const { h, first } = await harnessWithTwoProjectedAccounts()
  let releaseTest: (() => void) | undefined
  let testRun: Promise<KeyTestResult> | undefined
  const realRead = h.credentials.raw.readRecord.bind(h.credentials.raw)
  let stallCleanup = false
  try {
    const testGate = new Promise<void>(resolve => { releaseTest = resolve })
    let testEntered!: () => void
    const entered = new Promise<void>(resolve => { testEntered = resolve })
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      if (options.maxTokens === 1) {
        testEntered()
        await testGate
      }
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)
    ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 30
    ;(h.service as unknown as { testCleanupDeadlineMs: number }).testCleanupDeadlineMs = 50

    testRun = h.service.testKey('anthropic', first.rowId)
    await entered
    stallCleanup = true
    h.credentials.raw.readRecord = async (key: string): Promise<FakeCredentialRecord | undefined> => {
      if (stallCleanup && key === GRANT_KEY) await new Promise<never>(() => {})
      return realRead(key)
    }
    await new Promise(resolve => setTimeout(resolve, 300))
    // The fence is known at entry: the isolation deadline is no longer what a
    // request pays before it is refused, so raise it far past the assertion.
    ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 2_000

    const started = Date.now()
    const outcome = await Promise.race([
      consume(h.llm.stream({ provider: 'anthropic', model: 'claude-test-model', messages: [], maxTokens: 64 }))
        .then(() => 'served', () => 'refused'),
      new Promise<string>(resolve => setTimeout(() => resolve('still waiting'), 500)),
    ])
    const elapsed = Date.now() - started

    assert.equal(outcome, 'refused')
    assert.ok(elapsed < 500, `the refusal took ${elapsed}ms; it waited on the isolation deadline`)
  } finally {
    stallCleanup = false
    h.credentials.raw.readRecord = realRead
    releaseTest?.()
    await testRun?.catch(() => undefined)
    await h.close()
  }
})

test('a key added during the window converges the binding at window end', async () => {
  const h = await harness()
  let releaseTest: (() => void) | undefined
  try {
    h.settings.valueOf('llm-pi-ai').providers['anthropic'] = { models: [{ id: 'claude-test-model' }] }
    await h.service.adoptProvider('anthropic')
    const record = h.store.provider('anthropic')!
    const account = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-only', email: 'only@example.com', refresh: 'rt-only' })
    // Dropping the pool's last usable key and projecting nothing leaves the
    // route with no broker reference: this test's window releases no binding.
    const keyRow = record.keys.find(candidate => candidate.kind === 'api-key' && candidate.valueMissing !== true)!
    await h.service.deleteKey('anthropic', keyRow.id)
    assert.equal(h.settings.valueOf('llm-pi-ai').providers['anthropic'].apiKeyEnv, undefined)

    const testGate = new Promise<void>(resolve => { releaseTest = resolve })
    let testEntered!: () => void
    const entered = new Promise<void>(resolve => { testEntered = resolve })
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      if (options.maxTokens === 1) {
        testEntered()
        await testGate
      }
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)

    const testRun = h.service.testKey('anthropic', account.rowId)
    await entered
    assert.equal(liveProjectionRefresh(h), 'rt-only')
    // The key add inside the window is skipped by the borrow guard, so the
    // binding decision it implies is only observable at window end.
    await h.service.addKey('anthropic', 'during-test', 'sk-during-test')
    assert.equal(h.settings.valueOf('llm-pi-ai').providers['anthropic'].apiKeyEnv, undefined)
    releaseTest?.()
    const result = await testRun

    assert.equal(result.ok, true)
    // The pool serves again once the borrow is restored, so the window-end
    // sync must bind the profile even though the test never released it.
    assert.equal(h.settings.valueOf('llm-pi-ai').providers['anthropic'].apiKeyEnv, record.brokerRef)
  } finally {
    releaseTest?.()
    await h.close()
  }
})

test('a transport row reports active, expired, needs-reauth and signed-out', async () => {
  const h = await transportHarness()
  const rowOf = async (): Promise<{ status?: string; active?: boolean; expiresAt?: number }> => {
    await h.service.refreshTransportAccounts()
    return h.service.buildState().transportAccounts?.[0] ?? {}
  }
  const statusOf = async (): Promise<string | undefined> => (await rowOf()).status
  try {
    // A route with a registered flow but no record still gets a row, so the
    // UI can offer the sign-in that writes it.
    assert.equal(await statusOf(), 'signed-out')

    h.credentials.records.set(GITLAB_DUO_SCOPE, { kind: 'grant', payload: transportGrant() })
    const live = await rowOf()
    assert.equal(live.status, 'active')
    assert.equal(live.active, true)

    // Expired but refreshable: the route's adapter renews it on the next
    // request, but the stored grant is not the live credential right now.
    h.credentials.records.set(GITLAB_DUO_SCOPE, { kind: 'grant', payload: transportGrant({ expires: Date.now() - 1000 }) })
    const expired = await rowOf()
    assert.equal(expired.status, 'expired')
    assert.equal(expired.active, false)

    // Expired with no refresh token: only a new sign-in restores service.
    h.credentials.records.set(GITLAB_DUO_SCOPE, { kind: 'grant', payload: transportGrant({ expires: Date.now() - 1000, refresh: undefined }) })
    assert.equal(await statusOf(), 'needs-reauth')
    assert.equal((await rowOf()).active, false)

    // F2: an expiry-less record is the static bearer the DEVIN resolver serves;
    // the dated-grant routes need a dated grant, so there the row is not
    // usable. The devin half is pinned by
    // 'a static-bearer grant is active only on the devin route'.
    h.credentials.records.set(GITLAB_DUO_SCOPE, { kind: 'grant', payload: { access: 'gitlab-access' } })
    const expiryLess = await rowOf()
    assert.equal(expiryLess.status, 'needs-reauth')
    assert.equal(expiryLess.active, false)
    assert.equal(expiryLess.expiresAt, undefined)

    // A PRESENT but unreadable expiry is a corrupt record, not a static bearer.
    h.credentials.records.set(GITLAB_DUO_SCOPE, { kind: 'grant', payload: { access: 'gitlab-access', expires: 'soon' } })
    assert.equal(await statusOf(), 'needs-reauth')
    assert.equal((await rowOf()).active, false)

    h.credentials.records.delete(GITLAB_DUO_SCOPE)
    assert.equal(await statusOf(), 'signed-out')
    assert.equal((await rowOf()).active, false)
    assertNoPiAiProjection(h)
  } finally {
    await h.close()
  }
})

test('a static-bearer grant is active only on the devin route', async () => {
  const h = await harness([...piAiFlows(), TRANSPORT_FLOW, DEVIN_FLOW])
  const rowOf = async (id: string): Promise<{ status?: string; active?: boolean; expiresAt?: number }> => {
    await h.service.refreshTransportAccounts()
    return h.service.buildState().transportAccounts?.find(account => account.id === id) ?? {}
  }
  try {
    // F2: devin's resolver serves an expiry-less record as a static bearer.
    h.credentials.records.set('llm-omp-transports/devin', { kind: 'grant', payload: { access: 'devin-access' } })
    const devin = await rowOf('devin')
    assert.equal(devin.status, 'active')
    assert.equal(devin.active, true)
    assert.equal(devin.expiresAt, undefined)

    // The same shape on a dated-grant route is not usable: its resolver can
    // only serve a dated grant, so the row points the user back at sign-in.
    h.credentials.records.set(GITLAB_DUO_SCOPE, { kind: 'grant', payload: { access: 'gitlab-access' } })
    const gitlab = await rowOf('gitlab-duo')
    assert.equal(gitlab.status, 'needs-reauth')
    assert.equal(gitlab.active, false)
  } finally {
    await h.close()
  }
})

// PR #26 review round 2 (Codex P1/P2 + must-fix): a projection that goes away
// hands the route back to its API-key pool, and the binding must follow the
// serving source — otherwise pi-ai resolves its own stored credential (a bare
// passthrough) instead of the broker reference the profile names.
//
// The compensated mixed-provider sign-in is the review's must-fix: the aborted
// harvest deletes its projection and restores the owner map, leaving the route
// key-pool-served while its profile stays unbound.

test('a compensated mixed-provider sign-in returns the route to its key pool', async () => {
  const h = await harness()
  try {
    h.settings.valueOf('llm-pi-ai').providers['anthropic'] = { models: [{ id: 'claude-test-model' }] }
    await h.service.adoptProvider('anthropic')
    const record = h.store.provider('anthropic')!
    const brokerRef = record.brokerRef
    const keyRow = record.keys.find(candidate => candidate.kind === 'api-key')!
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv, brokerRef)

    // One live account already serves this mixed route as its projection.
    const live = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-live', email: 'live@example.com', refresh: 'rt-live' })
    h.credentials.records.set(GRANT_KEY, grantPayload({ refresh: 'rt-live', accountId: 'acc-live', email: 'live@example.com' }))
    await h.service.activateAccount('anthropic', live.rowId)
    await drainGrantChain(h, 'anthropic')
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv, undefined)

    // A second sign-in commits its grant, then its state flush rejects: the
    // harvest rollback removes the row and this attempt's projection.
    h.credentials.records.set(GRANT_KEY, grantPayload({
      refresh: 'rt-abort',
      access: 'at-abort',
      accountId: 'acc-abort',
      email: 'abort@example.com',
    }))
    const view = await h.service.beginAccountLogin('anthropic')
    ;(h.store as unknown as { flush: () => Promise<void> }).flush = async () => {
      throw new Error('disk full')
    }
    h.emitEvent('authorization/settled', GRANT_KEY, 'authorized')
    h.authorization.pending!.resolve({ status: 'authorized' })
    await eventually(() => assert.equal(h.service.getAccountAttempt(view.id)!.status, 'failed'))
    await drainGrantChain(h, 'anthropic')
    assert.equal(h.credentials.records.has(GRANT_KEY), false)

    // The route serves from its pool again, and the persisted binding says so.
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv, brokerRef)
    const state = h.service.getState().providers.find(entry => entry.provider === 'anthropic')!
    assert.equal(state.bindingHealthy, true)

    // An ordinary request now resolves the managed broker reference, not a
    // bare passthrough to pi-ai's own credential.
    const served: Array<string | undefined> = []
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      const profile = h.settings.valueOf('llm-pi-ai').providers.anthropic
      served.push((await h.credentials.raw.resolve(profile.apiKeyEnv))?.value)
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)
    await consume(h.llm.stream({ provider: 'anthropic', model: 'claude-test-model', messages: [] }))
    assert.deepEqual(served, [h.credentials.refs.get(keyRow.ref)])
  } finally {
    await h.close()
  }
})

// PR #26 review round 2 (Codex P1): the settings mount repaired every managed
// provider immediately. A persisted OAuth projection is only recognisable once
// ownership hydration has landed, so a mount landing first read it as
// key-pool-served and bound the route to the broker for the rest of the
// process. Round 3 kept the guard per provider: a key-pool route needs no
// projection read and repairs at once, an OAuth route still waits for its own.

test('a settings mount repairs a key-pool route without waiting for another provider\'s hydration (R3)', async () => {
  const h = await harness()
  const realRead = h.credentials.raw.readRecord.bind(h.credentials.raw)
  let releaseHydration: (() => void) | undefined
  let stallHydration = false
  try {
    h.settings.valueOf('llm-pi-ai').providers['anthropic'] = { models: [{ id: 'claude-test-model' }] }
    // A key-pool route whose persisted profile lost its broker binding: the
    // mount repair is what re-binds it.
    await h.service.adoptProvider('zai-coding-cn')
    const poolBrokerRef = h.store.provider('zai-coding-cn')!.brokerRef
    h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'] = {}
    // A projection-served route whose profile must stay unbound.
    await h.service.adoptProvider('anthropic')
    const projected = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-live', email: 'live@example.com', refresh: 'rt-live' })
    h.credentials.records.set(GRANT_KEY, grantPayload({ refresh: 'rt-live', accountId: 'acc-live', email: 'live@example.com' }))
    await h.service.activateAccount('anthropic', projected.rowId)
    await drainGrantChain(h, 'anthropic')
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv, undefined)

    // Restart with the settings service unmounted. Hydration starts at
    // construction and its anthropic read is parked, so the owner map is still
    // empty when the mount lands.
    stallHydration = true
    const hydrationGate = new Promise<void>(resolve => { releaseHydration = resolve })
    h.credentials.raw.readRecord = async (key: string) => {
      if (stallHydration && key === GRANT_KEY) await hydrationGate
      return realRead(key)
    }
    const ctxWithoutSettings = {
      ...(h.ctx as unknown as Record<string, unknown>),
      get: (name: string) => (name === 'settings' ? undefined : (h.ctx as unknown as { get: (key: string) => unknown }).get(name)),
    } as unknown as HostContext
    const restarted = new KeysManagerService(ctxWithoutSettings, h.store)
    restarted.attachSettings(h.settings)
    await new Promise(resolve => setTimeout(resolve, 30))

    assert.equal(
      h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv,
      undefined,
      'the mount bound a projection-served route from an empty owner map',
    )
    // Readiness is per provider (PR review round 3): the key-pool route needs
    // no projection read at all, so it is repaired without waiting for the
    // parked OAuth provider.
    assert.equal(
      h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].apiKeyEnv,
      poolBrokerRef,
      'the mount delayed a pure key-pool route behind another provider\'s hydration',
    )

    // Hydration lands: the projection-served route stays unbound.
    stallHydration = false
    releaseHydration?.()
    await new Promise(resolve => setTimeout(resolve, 20))
    assert.equal(h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].apiKeyEnv, poolBrokerRef)
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv, undefined)
  } finally {
    stallHydration = false
    releaseHydration?.()
    h.credentials.raw.readRecord = realRead
    await h.close()
  }
})

// PR #26 review round 2 (Codex P1): an attempt that outlived the cleanup
// deadline keeps writing while a later attempt for the same window starts. The
// older attempt used to delete the provider-wide borrow marker (and fence)
// unconditionally, so it could release isolation the newer window owns.

test('a superseded cleanup attempt cannot release the newer window\'s borrow marker', async () => {
  const { h, first, second } = await harnessWithTwoProjectedAccounts()
  let releaseAttemptOne: (() => void) | undefined
  let releaseTestOne: (() => void) | undefined
  let releaseTestTwo: (() => void) | undefined
  let testOne: Promise<KeyTestResult> | undefined
  let testTwo: Promise<KeyTestResult> | undefined
  const realModify = h.credentials.raw.modifyRecord.bind(h.credentials.raw)
  let stallNextRestore = false
  try {
    let attemptOneParked!: () => void
    const attemptOneReached = new Promise<void>(resolve => { attemptOneParked = resolve })
    const attemptOneGate = new Promise<void>(resolve => { releaseAttemptOne = resolve })
    h.credentials.raw.modifyRecord = async (key: string, mutate: any): Promise<FakeCredentialRecord | undefined> => {
      if (stallNextRestore && key === GRANT_KEY) {
        // Park the FIRST cleanup's restore write, and only that one: the
        // superseded attempt must still be running when the newer window owns
        // the route.
        stallNextRestore = false
        attemptOneParked()
        await attemptOneGate
      }
      return realModify(key, mutate)
    }
    const testOneGate = new Promise<void>(resolve => { releaseTestOne = resolve })
    const testTwoGate = new Promise<void>(resolve => { releaseTestTwo = resolve })
    let testOneEntered!: () => void
    let testTwoEntered!: () => void
    const enteredOne = new Promise<void>(resolve => { testOneEntered = resolve })
    const enteredTwo = new Promise<void>(resolve => { testTwoEntered = resolve })
    let testCalls = 0
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      if (options.maxTokens === 1) {
        testCalls += 1
        if (testCalls === 1) {
          testOneEntered()
          await testOneGate
        } else {
          testTwoEntered()
          await testTwoGate
        }
      }
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)
    ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 30
    ;(h.service as unknown as { testCleanupDeadlineMs: number }).testCleanupDeadlineMs = 50

    testOne = h.service.testKey('anthropic', first.rowId)
    await enteredOne
    // The window is abandoned by the watchdog; its cleanup parks in the
    // restore write and outlives the cleanup deadline, so the fence stays.
    stallNextRestore = true
    await attemptOneReached
    await new Promise(resolve => setTimeout(resolve, 150))

    // The wedged test settles: its body leaves the provider's grant chain and
    // the fence alone still isolates the route.
    releaseTestOne?.()
    await testOne
    // The next test attempt runs a second cleanup, which completes and hands
    // the provider to a fresh window. That window borrows the route and is
    // held open deliberately, so the isolation deadline is lifted for it.
    ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 2_000
    testTwo = h.service.testKey('anthropic', second.rowId)
    await enteredTwo
    const borrows = (h.service as unknown as { testBindingBorrows: Set<string> }).testBindingBorrows
    assert.equal(borrows.has('anthropic'), true, 'the newer window owns the borrow marker')

    // The superseded attempt resumes now and must not release it.
    releaseAttemptOne?.()
    await new Promise(resolve => setTimeout(resolve, 150))
    assert.equal(borrows.has('anthropic'), true, 'a superseded cleanup released the newer window\'s borrow marker')

    releaseTestTwo?.()
    const outcome = await testTwo
    assert.equal(outcome.ok, true)
  } finally {
    releaseAttemptOne?.()
    releaseTestOne?.()
    releaseTestTwo?.()
    h.credentials.raw.modifyRecord = realModify
    await testOne?.catch(() => undefined)
    await testTwo?.catch(() => undefined)
    await h.close()
  }
})

// PR #26 review round 2 (Codex P1): adoption recorded the provider as managed
// and imported its credential BEFORE the binding write. A refused write left
// that managed record and its plugin-scope copy behind, and every later repair
// (no takeover) read the pre-adoption reference as a hand edit.

test('a refused adoption binding write rolls the adoption back entirely', async () => {
  const h = await harness()
  try {
    h.settings.valueOf('llm-pi-ai').providers['anthropic'] = { models: [{ id: 'claude-test-model' }] }
    const before = structuredClone(h.settings.valueOf('llm-pi-ai').providers.anthropic)
    h.settings.failMutate = true

    await assert.rejects(() => h.service.adoptProvider('anthropic'), /adoption was rolled back|refused the credential binding/i)

    // No managed provider, no broker owner…
    assert.equal(h.store.provider('anthropic'), undefined)
    assert.equal(h.service.getState().providers.find(entry => entry.provider === 'anthropic')!.managed, false)
    // …no plugin-scope copy of the imported credential…
    assert.deepEqual([...h.credentials.refs.keys()].filter(ref => ref.startsWith('KEYSMGR_')), [])
    // …and the pre-adoption profile is exactly as it was.
    assert.deepEqual(h.settings.valueOf('llm-pi-ai').providers.anthropic, before)
    // The source credential was only read, never consumed.
    assert.equal(h.credentials.refs.get('ANTHROPIC_AUTH_TOKEN'), 'oauth-auth-token')
  } finally {
    h.settings.failMutate = false
    await h.close()
  }
})

// PR #26 review round 28 (must-fix, I-000186): a projection event reconciled
// while the adoption reads its projection makes that read "superseded", and a
// superseded read used to bind nothing. The reconciliation queued behind it
// repairs the binding WITHOUT the takeover that only adoption may perform, so
// a non-empty pre-adoption reference stayed in place forever: the managed key
// never served, and re-adopting returned at once because the provider was
// already managed.
test('an adoption whose projection read is superseded still completes its binding takeover', async () => {
  const h = await harness()
  const realRead = h.credentials.raw.readRecord.bind(h.credentials.raw)
  let intervened = false
  try {
    // A pre-adoption reference the profile already carries — the one only the
    // adoption's takeover may replace.
    h.settings.valueOf('llm-pi-ai').providers['anthropic'] = {
      apiKeyEnv: 'ANTHROPIC_AUTH_TOKEN',
      models: [{ id: 'claude-test-model' }],
    }
    // A native projection serves the route until the sign-out below.
    h.credentials.records.set(GRANT_KEY, grantPayload({ accountId: 'acc-native', email: 'native@example.com' }))
    h.credentials.raw.readRecord = async (key: string): Promise<FakeCredentialRecord | undefined> => {
      if (key === GRANT_KEY && !intervened) {
        intervened = true
        const snapshot = await realRead(key)
        // The native session ends while the adoption's read is outstanding.
        h.credentials.records.delete(key)
        h.credentials.emitRecordUpdated(key)
        return snapshot
      }
      return realRead(key)
    }

    await h.service.adoptProvider('anthropic')

    const brokerRef = h.store.provider('anthropic')!.brokerRef
    assert.match(brokerRef, /^KEYSMGR_ANTHROPIC_/)
    // The takeover completed: the pool serves the adopted route…
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv, brokerRef)
    // …the state agrees…
    const view = h.service.getState().providers.find(entry => entry.provider === 'anthropic')!
    assert.equal(view.managed, true)
    assert.equal(view.bindingHealthy, true)
    assert.equal(h.store.provider('anthropic')!.originalApiKeyEnv, 'ANTHROPIC_AUTH_TOKEN')
    assert.equal(h.credentials.refs.get('ANTHROPIC_AUTH_TOKEN'), 'oauth-auth-token')
  } finally {
    h.credentials.raw.readRecord = realRead
    await h.close()
  }
})

// PR #26 review round 3, must-fix: a cleanup attempt that outlived its deadline
// keeps running after a newer window took the provider over. Both windows test
// the SAME account, so the superseded attempt's compare-by-payload still
// matches the newer window's borrow and its restore rewrites the projection
// (and the owner) out from under that window.

test('a superseded cleanup cannot rewrite the newer window\'s projection or owner', async () => {
  const { h, first } = await harnessWithTwoProjectedAccounts()
  let releaseAttemptOne: (() => void) | undefined
  let releaseTestOne: (() => void) | undefined
  let releaseTestTwo: (() => void) | undefined
  let testOne: Promise<KeyTestResult> | undefined
  let testTwo: Promise<KeyTestResult> | undefined
  const realModify = h.credentials.raw.modifyRecord.bind(h.credentials.raw)
  let stallNextRestore = false
  try {
    let attemptOneParked!: () => void
    const attemptOneReached = new Promise<void>(resolve => { attemptOneParked = resolve })
    const attemptOneGate = new Promise<void>(resolve => { releaseAttemptOne = resolve })
    h.credentials.raw.modifyRecord = async (key: string, mutate: any): Promise<FakeCredentialRecord | undefined> => {
      if (stallNextRestore && key === GRANT_KEY) {
        // Park the FIRST cleanup's restore write, and only that one: the
        // superseded attempt must still be running when the newer window owns
        // the route.
        stallNextRestore = false
        attemptOneParked()
        await attemptOneGate
      }
      return realModify(key, mutate)
    }
    const testOneGate = new Promise<void>(resolve => { releaseTestOne = resolve })
    const testTwoGate = new Promise<void>(resolve => { releaseTestTwo = resolve })
    let testOneEntered!: () => void
    let testTwoEntered!: () => void
    const enteredOne = new Promise<void>(resolve => { testOneEntered = resolve })
    const enteredTwo = new Promise<void>(resolve => { testTwoEntered = resolve })
    let testCalls = 0
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      if (options.maxTokens === 1) {
        testCalls += 1
        if (testCalls === 1) {
          testOneEntered()
          await testOneGate
        } else {
          testTwoEntered()
          await testTwoGate
        }
      }
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)
    ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 30
    ;(h.service as unknown as { testCleanupDeadlineMs: number }).testCleanupDeadlineMs = 50
    const projectedRows = (): string[] => h.service.getState().providers
      .find(entry => entry.provider === 'anthropic')!.keys
      .filter(key => key.projected === true)
      .map(key => key.id)

    testOne = h.service.testKey('anthropic', first.rowId)
    await enteredOne
    // The watchdog abandons the window; its cleanup parks in the restore write
    // and outlives the cleanup deadline.
    stallNextRestore = true
    await attemptOneReached
    await new Promise(resolve => setTimeout(resolve, 150))

    releaseTestOne?.()
    await testOne
    await new Promise(resolve => setTimeout(resolve, 50))
    // The next attempt cleans the abandoned window up and hands the provider
    // to a second window on the SAME account, held open deliberately.
    ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 2_000
    testTwo = h.service.testKey('anthropic', first.rowId)
    await enteredTwo
    assert.equal(liveProjectionRefresh(h), 'rt-first', 'the newer window borrowed its grant')
    assert.deepEqual(projectedRows(), [first.rowId], 'the newer window owns the route')

    // The superseded attempt resumes inside the newer window.
    releaseAttemptOne?.()
    await new Promise(resolve => setTimeout(resolve, 80))
    assert.equal(liveProjectionRefresh(h), 'rt-first', 'a superseded cleanup rewrote the newer window\'s projection')
    assert.deepEqual(projectedRows(), [first.rowId], 'a superseded cleanup rewrote the newer window\'s owner')

    releaseTestTwo?.()
    const outcome = await testTwo
    assert.equal(outcome.ok, true)
    // The second window restored what it found: the user's own projection.
    assert.equal(liveProjectionRefresh(h), 'rt-second')
  } finally {
    releaseAttemptOne?.()
    releaseTestOne?.()
    releaseTestTwo?.()
    h.credentials.raw.modifyRecord = realModify
    await testOne?.catch(() => undefined)
    await testTwo?.catch(() => undefined)
    await h.close()
  }
})

// PR #26 review round 6, must-fix: the rotation write-back is an await inside
// the cleanup. A cleanup parked in it can outlive its deadline while a newer
// window borrows ANOTHER account; when it resumes, its compare-by-payload
// still matches its own rotation, so the unfenced owner reconcile claims the
// tested row back over the newer window's borrow.

test('a superseded rotation write-back cannot claim the owner for its own row', async () => {
  const { h, first, second } = await harnessWithTwoProjectedAccounts()
  const rotatedRefresh = 'rt-second-rotated'
  const rotatedRef = accountRef('anthropic', createHash('sha256').update(rotatedRefresh).digest('hex').slice(0, 12))
  let releaseAttemptOne: (() => void) | undefined
  let releaseTestOne: (() => void) | undefined
  let releaseTestTwo: (() => void) | undefined
  let testOne: Promise<KeyTestResult> | undefined
  let testTwo: Promise<KeyTestResult> | undefined
  const realModify = h.credentials.raw.modifyRecord.bind(h.credentials.raw)
  const logged: string[] = []
  h.ctx.logger.warn = (message: string) => { logged.push(String(message)) }
  let stallRotationWriteBack = false
  try {
    let attemptOneParked!: () => void
    const attemptOneReached = new Promise<void>(resolve => { attemptOneParked = resolve })
    const attemptOneGate = new Promise<void>(resolve => { releaseAttemptOne = resolve })
    h.credentials.raw.modifyRecord = async (key: string, mutate: any): Promise<FakeCredentialRecord | undefined> => {
      if (stallRotationWriteBack && key === rotatedRef) {
        // Park the FIRST cleanup's rotation write-back only: the superseded
        // attempt must still be running when the newer window owns the route.
        stallRotationWriteBack = false
        attemptOneParked()
        await attemptOneGate
      }
      return realModify(key, mutate)
    }
    const testOneGate = new Promise<void>(resolve => { releaseTestOne = resolve })
    const testTwoGate = new Promise<void>(resolve => { releaseTestTwo = resolve })
    let testOneEntered!: () => void
    let testTwoEntered!: () => void
    const enteredOne = new Promise<void>(resolve => { testOneEntered = resolve })
    const enteredTwo = new Promise<void>(resolve => { testTwoEntered = resolve })
    let testCalls = 0
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      if (options.maxTokens === 1) {
        testCalls += 1
        if (testCalls === 1) {
          testOneEntered()
          // The serving account's own generation rotates during its window,
          // so its restore takes the rotation write-back branch.
          h.credentials.records.set(GRANT_KEY, grantPayload({
            refresh: rotatedRefresh,
            access: 'at-rotated',
            accountId: 'acc-second',
            email: 'second@example.com',
          }))
          await testOneGate
        } else {
          testTwoEntered()
          await testTwoGate
        }
      }
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)
    ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 30
    ;(h.service as unknown as { testCleanupDeadlineMs: number }).testCleanupDeadlineMs = 500
    const projectedRows = (): string[] => h.service.getState().providers
      .find(entry => entry.provider === 'anthropic')!.keys
      .filter(key => key.projected === true)
      .map(key => key.id)

    testOne = h.service.testKey('anthropic', second.rowId)
    await enteredOne
    // The watchdog abandons the window; its cleanup sees the rotation of the
    // tested row and parks in the rotation write-back.
    stallRotationWriteBack = true
    await attemptOneReached
    // The wedged request still holds the provider's grant chain; let it settle
    // so the next test can enter (the parked cleanup is not on that chain).
    releaseTestOne?.()
    await testOne
    // A later test attempt cleans the abandoned window up and hands the
    // provider to a second window on the OTHER account, held open deliberately
    // (lift the isolation deadline so that window is not abandoned too).
    ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 2_000
    testTwo = h.service.testKey('anthropic', first.rowId)
    await enteredTwo
    assert.equal(liveProjectionRefresh(h), 'rt-first', 'the newer window borrowed the other account')
    assert.deepEqual(projectedRows(), [first.rowId], 'the newer window owns the route')

    // The superseded attempt resumes: its write-back completes, but it may not
    // reconcile or claim the owner away from the newer window. Its takeover
    // report is the signal that it has finished writing.
    releaseAttemptOne?.()
    await eventually(() => assert.ok(logged.some(message => /took over/.test(message)),
      'the superseded cleanup did not report the takeover'))
    assert.deepEqual(projectedRows(), [first.rowId],
      'a superseded rotation write-back claimed the owner for its own row')

    releaseTestTwo?.()
    const outcome = await testTwo
    assert.equal(outcome.ok, true)
    // The second window restored what it found: the rotated generation.
    assert.equal(liveProjectionRefresh(h), rotatedRefresh)
    assert.deepEqual(projectedRows(), [second.rowId])
  } finally {
    stallRotationWriteBack = false
    releaseAttemptOne?.()
    releaseTestOne?.()
    releaseTestTwo?.()
    h.credentials.raw.modifyRecord = realModify
    await testOne?.catch(() => undefined)
    await testTwo?.catch(() => undefined)
    await h.close()
  }
})

// PR #26 review round 7, must-fix: the rotation write-back can also REJECT
// after the attempt outlived its deadline. Its failure branch keeps the live
// rotation and claims the tested row so the route keeps serving it; a
// superseded attempt used to take that claim from the newer window's borrow.

test('a superseded rotation write-back that rejects cannot claim the owner', async () => {
  const { h, first, second } = await harnessWithTwoProjectedAccounts()
  const rotatedRefresh = 'rt-second-rotated'
  const rotatedRef = accountRef('anthropic', createHash('sha256').update(rotatedRefresh).digest('hex').slice(0, 12))
  let releaseAttemptOne: (() => void) | undefined
  let releaseTestOne: (() => void) | undefined
  let releaseTestTwo: (() => void) | undefined
  let testOne: Promise<KeyTestResult> | undefined
  let testTwo: Promise<KeyTestResult> | undefined
  const realModify = h.credentials.raw.modifyRecord.bind(h.credentials.raw)
  let stallRotationWriteBack = false
  try {
    let attemptOneParked!: () => void
    const attemptOneReached = new Promise<void>(resolve => { attemptOneParked = resolve })
    const attemptOneGate = new Promise<void>(resolve => { releaseAttemptOne = resolve })
    h.credentials.raw.modifyRecord = async (key: string, mutate: any): Promise<FakeCredentialRecord | undefined> => {
      if (stallRotationWriteBack && key === rotatedRef) {
        // Park the FIRST cleanup's rotation write-back only. Its failure lands
        // after the newer window borrowed the other account.
        stallRotationWriteBack = false
        attemptOneParked()
        await attemptOneGate
        throw new Error('the credential store refused the rotation write-back')
      }
      return realModify(key, mutate)
    }
    const testOneGate = new Promise<void>(resolve => { releaseTestOne = resolve })
    const testTwoGate = new Promise<void>(resolve => { releaseTestTwo = resolve })
    let testOneEntered!: () => void
    let testTwoEntered!: () => void
    const enteredOne = new Promise<void>(resolve => { testOneEntered = resolve })
    const enteredTwo = new Promise<void>(resolve => { testTwoEntered = resolve })
    let testCalls = 0
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      if (options.maxTokens === 1) {
        testCalls += 1
        if (testCalls === 1) {
          testOneEntered()
          // The serving account's own generation rotates during its window,
          // so its restore takes the rotation write-back branch.
          h.credentials.records.set(GRANT_KEY, grantPayload({
            refresh: rotatedRefresh,
            access: 'at-rotated',
            accountId: 'acc-second',
            email: 'second@example.com',
          }))
          await testOneGate
        } else {
          testTwoEntered()
          await testTwoGate
        }
      }
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)
    ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 30
    ;(h.service as unknown as { testCleanupDeadlineMs: number }).testCleanupDeadlineMs = 500
    const projectedRows = (): string[] => h.service.getState().providers
      .find(entry => entry.provider === 'anthropic')!.keys
      .filter(key => key.projected === true)
      .map(key => key.id)

    testOne = h.service.testKey('anthropic', second.rowId)
    await enteredOne
    // The watchdog abandons the window; its cleanup sees the rotation of the
    // tested row and parks in the rotation write-back.
    stallRotationWriteBack = true
    await attemptOneReached
    releaseTestOne?.()
    await testOne
    // A later test attempt cleans the abandoned window up and hands the
    // provider to a second window on the OTHER account, held open deliberately.
    ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 2_000
    testTwo = h.service.testKey('anthropic', first.rowId)
    await enteredTwo
    assert.equal(liveProjectionRefresh(h), 'rt-first', 'the newer window borrowed the other account')
    assert.deepEqual(projectedRows(), [first.rowId], 'the newer window owns the route')

    // The superseded attempt resumes: its write-back rejects, but it may not
    // claim the owner from the newer window.
    releaseAttemptOne?.()
    await new Promise(resolve => setTimeout(resolve, 80))
    assert.deepEqual(projectedRows(), [first.rowId],
      'a superseded rotation write-back failure claimed the owner for its own row')

    releaseTestTwo?.()
    const outcome = await testTwo
    assert.equal(outcome.ok, true)
  } finally {
    stallRotationWriteBack = false
    releaseAttemptOne?.()
    releaseTestOne?.()
    releaseTestTwo?.()
    h.credentials.raw.modifyRecord = realModify
    await testOne?.catch(() => undefined)
    await testTwo?.catch(() => undefined)
    await h.close()
  }
})

// PR #26 review round 7: the reconcile that follows the awaited re-read /
// projectionStillMatches belongs to the attempt that read it. A cleanup that
// outlived its deadline resumes into a newer window's world; its owner write
// must not clear the owner that window holds.

test('a superseded cleanup cannot reconcile the owner from its awaited re-read', async () => {
  const h = await harness()
  let releaseAttemptOne: (() => void) | undefined
  let releaseTestOne: (() => void) | undefined
  let releaseTestTwo: (() => void) | undefined
  let testOne: Promise<KeyTestResult> | undefined
  let testTwo: Promise<KeyTestResult> | undefined
  const realModify = h.credentials.raw.modifyRecord.bind(h.credentials.raw)
  let stallStalenessProbe = false
  let grantModifies = 0
  try {
    h.settings.valueOf('llm-pi-ai').providers['anthropic'] = { models: [{ id: 'claude-test-model' }] }
    await h.service.adoptProvider('anthropic')
    const first = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-first', email: 'first@example.com', refresh: 'rt-first' })
    const second = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-second', email: 'second@example.com', refresh: 'rt-second' })
    // The route has no projection before the window, so its restore takes the
    // branch that owns the test's own borrow.
    assert.equal(h.credentials.records.has(GRANT_KEY), false)

    let attemptOneParked!: () => void
    const attemptOneReached = new Promise<void>(resolve => { attemptOneParked = resolve })
    const attemptOneGate = new Promise<void>(resolve => { releaseAttemptOne = resolve })
    h.credentials.raw.modifyRecord = async (key: string, mutate: any): Promise<FakeCredentialRecord | undefined> => {
      if (stallStalenessProbe && key === GRANT_KEY) {
        // The first cleanup's restore touches the projection twice: the
        // removal decision, then the staleness probe it awaits before the
        // re-read that follows. Park the probe only, so the attempt is
        // superseded while it waits there.
        grantModifies += 1
        if (grantModifies === 2) {
          stallStalenessProbe = false
          attemptOneParked()
          await attemptOneGate
        }
      }
      return realModify(key, mutate)
    }
    const testOneGate = new Promise<void>(resolve => { releaseTestOne = resolve })
    const testTwoGate = new Promise<void>(resolve => { releaseTestTwo = resolve })
    let testOneEntered!: () => void
    let testTwoEntered!: () => void
    const enteredOne = new Promise<void>(resolve => { testOneEntered = resolve })
    const enteredTwo = new Promise<void>(resolve => { testTwoEntered = resolve })
    let testCalls = 0
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      if (options.maxTokens === 1) {
        testCalls += 1
        if (testCalls === 1) {
          testOneEntered()
          await testOneGate
        } else {
          testTwoEntered()
          await testTwoGate
        }
      }
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)
    ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 30
    ;(h.service as unknown as { testCleanupDeadlineMs: number }).testCleanupDeadlineMs = 500
    const projectedRows = (): string[] => h.service.getState().providers
      .find(entry => entry.provider === 'anthropic')!.keys
      .filter(key => key.projected === true)
      .map(key => key.id)

    testOne = h.service.testKey('anthropic', second.rowId)
    await enteredOne
    // The watchdog abandons the window; its cleanup parks in the staleness
    // probe and outlives its deadline.
    stallStalenessProbe = true
    await attemptOneReached
    releaseTestOne?.()
    await testOne
    // A later attempt completes the cleanup and hands the provider to a second
    // window on the OTHER account, held open deliberately.
    ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 2_000
    testTwo = h.service.testKey('anthropic', first.rowId)
    await enteredTwo
    assert.equal(liveProjectionRefresh(h), 'rt-first', 'the newer window borrowed the other account')
    assert.deepEqual(projectedRows(), [first.rowId], 'the newer window owns the route')

    // A writer outside the provider's grant chain removes the projection, and
    // the superseded attempt resumes into its awaited re-read: its reconcile
    // would follow that empty store over the owner the newer window holds.
    h.credentials.records.delete(GRANT_KEY)
    releaseAttemptOne?.()
    await new Promise(resolve => setTimeout(resolve, 80))
    assert.deepEqual(projectedRows(), [first.rowId],
      'a superseded cleanup reconciled the owner from its awaited re-read')

    releaseTestTwo?.()
    const outcome = await testTwo
    assert.equal(outcome.ok, true)
  } finally {
    stallStalenessProbe = false
    releaseAttemptOne?.()
    releaseTestOne?.()
    releaseTestTwo?.()
    h.credentials.raw.modifyRecord = realModify
    await testOne?.catch(() => undefined)
    await testTwo?.catch(() => undefined)
    await h.close()
  }
})

// PR #26 review round 3: the startup repair waited on the process-wide
// hydration promise, so one OAuth read that never settles starved the repair
// of every provider — including a pure key-pool route that can never own a
// projection. Readiness is decided per provider now.

test('one wedged OAuth read does not block a pure key-pool route\'s startup repair', async () => {
  const h = await harness()
  const realRead = h.credentials.raw.readRecord.bind(h.credentials.raw)
  try {
    // A mixed provider whose hydration read will never settle…
    await h.service.adoptProvider('anthropic')
    seedOAuthAccount(h, 'anthropic', { accountId: 'acc-9', email: 'dev@example.com' })
    h.credentials.records.set(GRANT_KEY, grantPayload())
    // …and a pure key-pool route whose binding was lost: its profile exists
    // (a first run never materializes one) but names no credential.
    await h.service.adoptProvider('zai-coding-cn')
    const record = h.store.provider('zai-coding-cn')!
    h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'] = {}
    h.credentials.raw.readRecord = async (key: string): Promise<FakeCredentialRecord | undefined> => {
      if (key === GRANT_KEY) return new Promise<FakeCredentialRecord | undefined>(() => {})
      return realRead(key)
    }
    const profile = (): Record<string, any> => h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn']

    const restarted = new KeysManagerService(h.ctx as unknown as HostContext, h.store)
    // The key-pool route is repaired although the OAuth read is wedged…
    await eventually(() => assert.equal(profile().apiKeyEnv, record.brokerRef,
      'the key-pool route was never repaired while an OAuth read was wedged'))
    // …and its ordinary request still resolves through the broker reference.
    await consume(restarted.streamListener(
      { provider: 'zai-coding-cn', model: 'glm-test-model', sessionId: 'session-peer-repair', messages: [] },
      async function* () {
        yield { type: 'finish', reason: { kind: 'stop' } }
      } as any,
    ))
    assert.ok(h.store.provider('zai-coding-cn')!.keys[0]!.lastUsedAt > 0, 'the pool key served the request')
  } finally {
    h.credentials.raw.readRecord = realRead
    await h.close()
  }
})

// PR #26 review round 3, P1: hydration leaves `activeAccounts` empty when no
// managed row matches the persisted grant. `keyPoolServes` then read that as
// "no projection" and the startup repair bound the broker reference over the
// foreign account's grant, which pi-ai prefers — silently taking the external
// account out of service. A present-but-unowned projection is not an absent one.

test('an orphan projection on a mixed provider keeps the route unbound after startup', async () => {
  const { h } = await harnessWithSeededAccount({ accountId: 'acc-managed', email: 'managed@example.com', refresh: 'rt-managed' })
  try {
    await h.service.addKey('anthropic', 'backup', 'sk-ant-backup')
    // The route's profile names no credential: exactly the shape the startup
    // repair (wrongly) bound over an unowned projection.
    h.settings.valueOf('llm-pi-ai').providers['anthropic'] = { models: [{ id: 'claude-test-model' }] }
    h.credentials.records.set(GRANT_KEY, grantPayload({
      refresh: 'rt-orphan',
      access: 'at-orphan',
      accountId: 'acc-orphan',
      email: 'orphan@example.com',
    }))

    const restarted = new KeysManagerService(h.ctx as unknown as HostContext, h.store)
    await new Promise(resolve => setTimeout(resolve, 40))

    assert.equal(h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv, undefined,
      'the startup repair bound the pool over an unowned projection')
    // The orphan projection still serves the route.
    assert.equal(h.credentials.records.has(GRANT_KEY), true)
    const view = restarted.getState().providers.find(entry => entry.provider === 'anthropic')!
    assert.equal(view.bindingHealthy, true)
    assert.equal(view.keys.filter(key => key.projected === true).length, 0)
  } finally {
    await h.close()
  }
})

// PR #26 review round 3, P1: the deletion branch of the record reconciler only
// rebound inside `active !== undefined`. A native writer that replaced the
// managed projection first (clearing the owner entry) and deleted the record
// later left the profile unbound although the surviving pool now serves.

test('a projection deletion after a foreign replacement rebinds the surviving pool', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    await h.service.addKey('anthropic', 'backup', 'sk-ant-backup')
    const record = h.store.provider('anthropic')!
    const poolValues = record.keys
      .filter(key => key.kind === 'api-key')
      .map(key => h.credentials.refs.get(key.ref))
    await h.service.activateAccount('anthropic', rowId)
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv, undefined)

    // A native writer replaces the managed projection: the echo drops the owner.
    h.credentials.records.set(GRANT_KEY, grantPayload({
      refresh: 'rt-foreign',
      access: 'at-foreign',
      accountId: 'acc-foreign',
      email: 'foreign@example.com',
    }))
    h.credentials.emitRecordUpdated(GRANT_KEY)
    await drainGrantChain(h, 'anthropic')
    assert.equal(h.service.getState().providers
      .find(entry => entry.provider === 'anthropic')!.keys
      .filter(key => key.projected === true).length, 0)
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv, undefined)

    // The same writer then deletes it: the surviving pool is the serving source.
    h.credentials.records.delete(GRANT_KEY)
    h.credentials.emitRecordUpdated(GRANT_KEY)
    await drainGrantChain(h, 'anthropic')
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv, record.brokerRef,
      'the surviving pool was not rebound after the projection deletion')

    // The next ordinary request resolves through the broker reference.
    const resolved: Array<string | undefined> = []
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      resolved.push((await h.credentials.raw.resolve(record.brokerRef))?.value)
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)
    await consume(h.llm.stream({ provider: 'anthropic', model: 'claude-test-model', messages: [], maxTokens: 64 }))
    assert.equal(resolved.length, 1)
    assert.ok(poolValues.includes(resolved[0]), `the request resolved ${String(resolved[0])}, not a pool key`)
  } finally {
    await h.close()
  }
})

// PR #26 review round 4, P1 #1: the foreign-projection marker only warned. A
// route that was still broker-bound kept resolving the managed pool, because
// pi-ai reads `apiKeyEnv` before its own stored grant — the native account the
// warning announced never served a request.

test('a foreign grant taking over a broker-bound route unbinds the profile', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-managed', email: 'managed@example.com' })
  try {
    await h.service.addKey('anthropic', 'backup', 'sk-ant-backup')
    const record = h.store.provider('anthropic')!
    const poolValues = record.keys
      .filter(key => key.kind === 'api-key')
      .map(key => h.credentials.refs.get(key.ref))
    // Demotion hands the route back to the surviving pool: the broker-bound
    // shape a native sign-in then lands on.
    await h.service.activateAccount('anthropic', rowId)
    await h.service.fallbackToKeys('anthropic')
    await drainGrantChain(h, 'anthropic')
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv, record.brokerRef)

    // A native sign-in writes an orphan grant no pool row owns.
    h.credentials.records.set(GRANT_KEY, grantPayload({
      refresh: 'rt-foreign-takeover',
      access: 'at-foreign-takeover',
      accountId: 'acc-foreign',
      email: 'foreign@example.com',
    }))
    h.credentials.emitRecordUpdated(GRANT_KEY)
    await drainGrantChain(h, 'anthropic')

    assert.equal(h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv, undefined,
      'the broker reference stayed on a route the foreign grant now serves')
    // What pi-ai resolves for one request: the profile's named credential
    // first, its own stored grant when the profile names none.
    const resolved: Array<string | undefined> = []
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      const apiKeyEnv = h.settings.valueOf('llm-pi-ai').providers.anthropic?.apiKeyEnv
      resolved.push(typeof apiKeyEnv === 'string'
        ? (await h.credentials.raw.resolve(apiKeyEnv))?.value
        : String((h.credentials.records.get(GRANT_KEY)!.payload as Record<string, unknown>).access))
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)
    await consume(h.llm.stream({ provider: 'anthropic', model: 'claude-test-model', messages: [], maxTokens: 64 }))
    assert.deepEqual(resolved, ['at-foreign-takeover'])
    assert.equal(poolValues.includes(resolved[0]), false, `the request resolved ${String(resolved[0])}, a pool key`)
  } finally {
    await h.close()
  }
})

// PR #26 review round 4, P1 #2: hydration only classified a valid OAuth grant.
// A persisted native api-key record (or any record this pool cannot interpret)
// left the route looking projection-free, so the startup repair bound the
// broker over it — and pi-ai prefers `apiKeyEnv` over the native record.

test('a persisted native api-key record keeps a mixed route unbound after startup', async () => {
  const { h } = await harnessWithSeededAccount({ accountId: 'acc-managed', email: 'managed@example.com' })
  try {
    await h.service.addKey('anthropic', 'backup', 'sk-ant-backup')
    // The profile names no credential: exactly the shape the startup repair
    // bound over the native record.
    h.settings.valueOf('llm-pi-ai').providers.anthropic = { models: [{ id: 'claude-test-model' }] }
    h.credentials.records.set(GRANT_KEY, { kind: 'api-key', key: 'sk-native-out-of-band' })

    const restarted = new KeysManagerService(h.ctx as unknown as HostContext, h.store)
    await new Promise(resolve => setTimeout(resolve, 40))

    assert.equal(h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv, undefined,
      'the startup repair bound the pool over a native api-key record')
    assert.ok(h.credentials.records.has(GRANT_KEY), 'the native record survives startup')
    assert.equal(restarted.getState().providers.find(entry => entry.provider === 'anthropic')!.bindingHealthy, true)
  } finally {
    await h.close()
  }
})

// PR #26 review round 5 (I-000168): pass 2 re-derived readiness instead of
// carrying pass 1's skipped set, so a provider whose hydration landed while
// pass 1 was syncing another provider was processed by neither pass and kept
// its stale binding for the whole session.

test('a provider hydrated during the first repair pass is repaired in the same call', async () => {
  const h = await harness()
  const realRead = h.credentials.raw.readRecord.bind(h.credentials.raw)
  try {
    // Provider A: a mixed route whose projection read will land late. Its
    // profile starts unbound, so the repair under test is what binds it.
    await h.service.adoptProvider('anthropic')
    seedOAuthAccount(h, 'anthropic', { accountId: 'acc-9', email: 'dev@example.com' })
    const record = h.store.provider('anthropic')!
    h.settings.valueOf('llm-pi-ai').providers.anthropic = { models: [{ id: 'claude-test-model' }] }
    // Provider B: a pure key-pool route pass 1 repairs while A's read is held.
    await h.service.adoptProvider('zai-coding-cn')
    h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'] = {}

    let releaseRead: (() => void) | undefined
    h.credentials.raw.readRecord = (key: string) => {
      if (key !== GRANT_KEY) return realRead(key)
      return new Promise(resolve => { releaseRead = () => resolve(undefined) })
    }
    // Park pass 1 inside B's write, then land A's read before releasing it: at
    // that moment A is known, which is exactly what the old pass 2 re-read.
    let releaseWrite: (() => void) | undefined
    const writeGate = new Promise<void>(resolve => { releaseWrite = resolve })
    const realMutate = h.settings.mutate.bind(h.settings)
    let firstWrite = true
    h.settings.mutate = async (ns: string, ops: any[], revision?: number) => {
      if (firstWrite) {
        firstWrite = false
        await writeGate
      }
      return realMutate(ns, ops, revision)
    }

    const restarted = new KeysManagerService(h.ctx as unknown as HostContext, h.store)
    releaseRead!()
    await eventually(() => assert.equal(
      (restarted as unknown as { hydratedProviders: Set<string> }).hydratedProviders.has('anthropic'),
      true,
    ))
    releaseWrite!()

    await eventually(() => assert.equal(h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv,
      record.brokerRef, 'the provider hydrated during pass 1 was not repaired by the same call'))
  } finally {
    h.credentials.raw.readRecord = realRead
    await h.close()
  }
})

// PR #26 review round 5 (I-000167): the foreign marker set at hydration was
// only ever retired by a claim or by the deletion echo's own cleanup. The
// reconcile that observes a confirmed absence kept it, and `keyPoolServes`
// then held the surviving pool unbound for good. The public deletion flow is
// already pinned above ('a projection deletion after a foreign replacement
// rebinds the surviving pool'); this pins the reconcile contract itself, which
// is the seam a restore reaches when it observes the record already gone.

test('a confirmed projection absence clears the foreign marker and rebinds the pool (I-000167)', async () => {
  const { h } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  try {
    await h.service.addKey('anthropic', 'backup', 'sk-ant-backup')
    const record = h.store.provider('anthropic')!
    const poolValues = record.keys
      .filter(key => key.kind === 'api-key')
      .map(key => h.credentials.refs.get(key.ref))
    h.settings.valueOf('llm-pi-ai').providers.anthropic = { models: [{ id: 'claude-test-model' }] }
    // A native api-key record takes the route over: the echo marks it foreign.
    h.credentials.records.set(GRANT_KEY, { kind: 'api-key', key: 'sk-native' })
    h.credentials.emitRecordUpdated(GRANT_KEY)
    await drainGrantChain(h, 'anthropic')
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv, undefined,
      'the foreign record is not a projection this pool owns')

    // The projection is gone (a sign-out the store did not broadcast) and the
    // owner map reconciles without a payload.
    h.credentials.records.delete(GRANT_KEY)
    const internals = h.service as unknown as {
      reconcileProjectionOwner: (provider: string, payload: undefined) => void
      foreignProjections: Set<string>
    }
    internals.reconcileProjectionOwner('anthropic', undefined)
    assert.equal(internals.foreignProjections.has('anthropic'), false, 'the foreign marker survived a confirmed absence')

    // The next repair pass binds the surviving pool.
    h.service.attachSettings(h.settings)
    await eventually(() => assert.equal(h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv,
      record.brokerRef, 'the surviving pool was never bound after the marker stayed set'))

    const resolved: Array<string | undefined> = []
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      resolved.push((await h.credentials.raw.resolve(record.brokerRef))?.value)
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)
    await consume(h.llm.stream({ provider: 'anthropic', model: 'claude-test-model', messages: [], maxTokens: 64 }))
    assert.ok(poolValues.includes(resolved[0]), `the request resolved ${String(resolved[0])}, not a pool key`)
  } finally {
    await h.close()
  }
})

// ── PR #26 review round 8 ───────────────────────────────────────────────────

// Review must-fix (I-000167 reopened): a record that is PRESENT and not a grant
// is not an absence. `reconcileProjectionOwner` used to receive only the grant
// payload, so a native api-key record that replaced the projection during an
// OAuth row test arrived as `undefined`: the restore cleared the foreign marker
// and the window-end sync bound the broker over the native credential.
test('a native record that replaced the projection keeps the route unbound after a row test', async () => {
  const h = await harness()
  const bindingWrites: string[] = []
  const realMutate = h.settings.mutate.bind(h.settings)
  try {
    h.settings.mutate = async (ns: string, ops: any[], revision?: number) => {
      for (const op of ops) bindingWrites.push(`${op.op} ${op.path.join('/')}`)
      return await realMutate(ns, ops, revision)
    }
    h.settings.valueOf('llm-pi-ai').providers['anthropic'] = { models: [{ id: 'claude-test-model' }] }
    await h.service.adoptProvider('anthropic')
    const account = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-nine', email: 'nine@example.com', refresh: 'rt-nine' })
    await h.service.activateAccount('anthropic', account.rowId)
    const profile = (): Record<string, any> => h.settings.valueOf('llm-pi-ai').providers['anthropic']
    assert.equal(profile().apiKeyEnv, undefined, 'the projected route still named the broker reference')

    let release: (() => void) | undefined
    let pinged!: () => void
    const enteredPing = new Promise<void>(resolve => { pinged = resolve })
    const gate = new Promise<void>(resolve => { release = resolve })
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      pinged()
      await gate
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)

    const test = h.service.testKey('anthropic', account.rowId)
    await enteredPing
    // Let the borrow write's record echo settle before the native write, so the
    // assertion below observes the restore's own decision.
    await new Promise(resolve => setTimeout(resolve, 30))
    // A native writer takes the projection over while the test borrows it…
    h.credentials.records.set(GRANT_KEY, { kind: 'api-key', key: 'sk-native-value' })
    // …and the ownership-verified demotion confirms it.
    await h.service.fallbackToKeys('anthropic', account.rowId)
    const beforeRelease = bindingWrites.length
    release!()
    assert.equal((await test).ok, true)
    // No binding write was made for the route after the replacement: a present
    // record keeps the route out of the key pool, so the broker is never bound
    // over the native credential (the check counts writes because the late
    // record echo would undo a wrong bind a tick later).
    assert.deepEqual(bindingWrites.slice(beforeRelease), [],
      `the cleanup wrote the provider binding over a present native record`)

    const live = h.credentials.records.get(GRANT_KEY)!
    assert.equal(live.kind, 'api-key', 'the restore replaced the native record')
    assert.equal(profile().apiKeyEnv, undefined,
      'the window-end sync bound the broker over a present native record')
  } finally {
    await h.close()
  }
})

// Review should-fix: f8f77c2 fenced the removal branch of the projection
// restore, but the check after the re-read ran before it, so no test could park
// an attempt where only that branch fence stops it. This one resumes a
// superseded attempt into the branch with the projection deleted during a newer
// window, and pins the owner the newer window holds.
test('a superseded cleanup cannot clear the owner of a projection removed during the window', async () => {
  const { h, first, second } = await harnessWithTwoProjectedAccounts()
  const realRead = h.credentials.raw.readRecord.bind(h.credentials.raw)
  let releaseAttemptOne: (() => void) | undefined
  let releaseTestOne: (() => void) | undefined
  let releaseTestTwo: (() => void) | undefined
  let testOne: Promise<KeyTestResult> | undefined
  let testTwo: Promise<KeyTestResult> | undefined
  let stallRestoreRead = false
  try {
    let attemptOneParked!: () => void
    const attemptOneReached = new Promise<void>(resolve => { attemptOneParked = resolve })
    const attemptOneGate = new Promise<void>(resolve => { releaseAttemptOne = resolve })
    h.credentials.raw.readRecord = async (key: string): Promise<FakeCredentialRecord | undefined> => {
      if (stallRestoreRead && key === GRANT_KEY) {
        // Park the FIRST cleanup's projection re-read only.
        stallRestoreRead = false
        attemptOneParked()
        await attemptOneGate
      }
      return realRead(key)
    }
    const testOneGate = new Promise<void>(resolve => { releaseTestOne = resolve })
    const testTwoGate = new Promise<void>(resolve => { releaseTestTwo = resolve })
    let testOneEntered!: () => void
    let testTwoEntered!: () => void
    const enteredOne = new Promise<void>(resolve => { testOneEntered = resolve })
    const enteredTwo = new Promise<void>(resolve => { testTwoEntered = resolve })
    let testCalls = 0
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      if (options.maxTokens === 1) {
        testCalls += 1
        if (testCalls === 1) {
          testOneEntered()
          await testOneGate
        } else {
          testTwoEntered()
          await testTwoGate
        }
      }
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)
    ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 30
    ;(h.service as unknown as { testCleanupDeadlineMs: number }).testCleanupDeadlineMs = 50
    const projectedRows = (): string[] => h.service.getState().providers
      .find(entry => entry.provider === 'anthropic')!.keys
      .filter(key => key.projected === true)
      .map(key => key.id)

    // The window borrows `first`'s grant over the live `second` projection, so
    // its restore reaches the removal branch with `previous !== undefined`.
    testOne = h.service.testKey('anthropic', first.rowId)
    await enteredOne
    stallRestoreRead = true
    await attemptOneReached
    // The parked cleanup outlives its own deadline.
    await new Promise(resolve => setTimeout(resolve, 150))
    releaseTestOne?.()
    await testOne
    await new Promise(resolve => setTimeout(resolve, 50))
    // The next attempt cleans the abandoned window up and opens a second window
    // on `second`, held open deliberately: it owns the route now.
    ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 2_000
    testTwo = h.service.testKey('anthropic', second.rowId)
    await enteredTwo
    assert.deepEqual(projectedRows(), [second.rowId], 'the newer window owns the route')
    // An external writer removes the projection while that window is open, so
    // the parked attempt's re-read observes the removal.
    h.credentials.records.delete(GRANT_KEY)

    releaseAttemptOne?.()
    await new Promise(resolve => setTimeout(resolve, 80))
    assert.deepEqual(projectedRows(), [second.rowId],
      'a superseded cleanup cleared the owner from a removal it no longer owns')

    releaseTestTwo?.()
    assert.equal((await testTwo).ok, true)
    // The removal is not undone by the newer window either.
    assert.equal(h.credentials.records.has(GRANT_KEY), false)
  } finally {
    stallRestoreRead = false
    releaseAttemptOne?.()
    releaseTestOne?.()
    releaseTestTwo?.()
    h.credentials.raw.readRecord = realRead
    await testOne?.catch(() => undefined)
    await testTwo?.catch(() => undefined)
    await h.close()
  }
})

test('the transport sign-in starts the flow method the caller named', async () => {
  // Devin offers two ways in, and the row renders one button per method. The
  // host must hand the chosen id to the seam instead of always taking the first,
  // and must refuse an id the flow does not declare.
  const h = await harness([...piAiFlows(), TRANSPORT_FLOW, DEVIN_FLOW])
  try {
    const imported = await h.service.beginTransportLogin('devin', 'devin-cli')
    assert.equal(imported.status, 'pending')
    assert.equal(h.authorization.beganRequests.at(-1)!.method, 'devin-cli')
    // The attempt is single-flight per route, so settle it before the refusal.
    h.authorization.pending!.resolve({ status: 'cancelled' })
    await new Promise(resolve => setTimeout(resolve, 0))

    await assert.rejects(() => h.service.beginTransportLogin('devin', 'nope'), /no sign-in method/)
    // No method at all keeps the flow's own first entry (the route's primary).
    await h.service.beginTransportLogin('devin')
    assert.equal(h.authorization.beganRequests.at(-1)!.method, 'oauth')
    h.authorization.pending!.resolve({ status: 'cancelled' })
    await new Promise(resolve => setTimeout(resolve, 0))
  } finally {
    await h.close()
  }
})

test('the transport sign-in begins on llm-omp-transports/gitlab-duo and harvests nothing', async () => {
  const h = await transportHarness()
  try {
    const attempt = await h.service.beginTransportLogin('gitlab-duo')
    assert.equal(attempt.status, 'pending')
    assert.equal(attempt.provider, 'gitlab-duo')
    const request = h.authorization.beganRequests.at(-1)!
    assert.equal(request.key, GITLAB_DUO_SCOPE)
    assert.equal(request.method, 'oauth')
    // A second begin while one is pending resumes the same attempt.
    assert.equal((await h.service.beginTransportLogin('gitlab-duo')).id, attempt.id)

    // The transports flow commits its own grant, then settles.
    h.credentials.records.set(GITLAB_DUO_SCOPE, { kind: 'grant', payload: transportGrant() })
    h.authorization.pending!.resolve({ status: 'authorized' })
    await new Promise(resolve => setTimeout(resolve, 0))

    assert.equal(h.service.accountAttempt(attempt.id)?.status, 'ready')
    assert.equal(h.service.buildState().transportAccounts?.[0]?.status, 'active')
    assertNoPiAiProjection(h)
  } finally {
    await h.close()
  }
})

// Review should-fix: the same dead fence on the foreign-payload branch. A
// superseded attempt that reads a native record must not clear the owner a newer
// window holds.
test('a superseded cleanup cannot clear the owner from a foreign record', async () => {
  const { h, first, second } = await harnessWithTwoProjectedAccounts()
  const realRead = h.credentials.raw.readRecord.bind(h.credentials.raw)
  let releaseAttemptOne: (() => void) | undefined
  let releaseTestOne: (() => void) | undefined
  let releaseTestTwo: (() => void) | undefined
  let testOne: Promise<KeyTestResult> | undefined
  let testTwo: Promise<KeyTestResult> | undefined
  let stallRestoreRead = false
  try {
    let attemptOneParked!: () => void
    const attemptOneReached = new Promise<void>(resolve => { attemptOneParked = resolve })
    const attemptOneGate = new Promise<void>(resolve => { releaseAttemptOne = resolve })
    h.credentials.raw.readRecord = async (key: string): Promise<FakeCredentialRecord | undefined> => {
      if (stallRestoreRead && key === GRANT_KEY) {
        stallRestoreRead = false
        attemptOneParked()
        await attemptOneGate
      }
      return realRead(key)
    }
    const testOneGate = new Promise<void>(resolve => { releaseTestOne = resolve })
    const testTwoGate = new Promise<void>(resolve => { releaseTestTwo = resolve })
    let testOneEntered!: () => void
    let testTwoEntered!: () => void
    const enteredOne = new Promise<void>(resolve => { testOneEntered = resolve })
    const enteredTwo = new Promise<void>(resolve => { testTwoEntered = resolve })
    let testCalls = 0
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      if (options.maxTokens === 1) {
        testCalls += 1
        if (testCalls === 1) {
          testOneEntered()
          await testOneGate
        } else {
          testTwoEntered()
          await testTwoGate
        }
      }
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)
    ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 30
    ;(h.service as unknown as { testCleanupDeadlineMs: number }).testCleanupDeadlineMs = 50
    const projectedRows = (): string[] => h.service.getState().providers
      .find(entry => entry.provider === 'anthropic')!.keys
      .filter(key => key.projected === true)
      .map(key => key.id)

    testOne = h.service.testKey('anthropic', second.rowId)
    await enteredOne
    stallRestoreRead = true
    await attemptOneReached
    await new Promise(resolve => setTimeout(resolve, 150))
    releaseTestOne?.()
    await testOne
    await new Promise(resolve => setTimeout(resolve, 50))
    ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 2_000
    testTwo = h.service.testKey('anthropic', first.rowId)
    await enteredTwo
    assert.deepEqual(projectedRows(), [first.rowId], 'the newer window owns the route')
    // A native api-key record replaces the borrowed projection; the parked
    // attempt's re-read now carries a payload it cannot attribute.
    h.credentials.records.set(GRANT_KEY, { kind: 'api-key', key: 'sk-native-value' })

    releaseAttemptOne?.()
    await new Promise(resolve => setTimeout(resolve, 80))
    assert.deepEqual(projectedRows(), [first.rowId],
      'a superseded cleanup cleared the owner from a foreign record')

    releaseTestTwo?.()
    assert.equal((await testTwo).ok, true)
    // The foreign record survives both cleanups.
    assert.equal(h.credentials.records.get(GRANT_KEY)?.kind, 'api-key')
  } finally {
    stallRestoreRead = false
    releaseAttemptOne?.()
    releaseTestOne?.()
    releaseTestTwo?.()
    h.credentials.raw.readRecord = realRead
    await testOne?.catch(() => undefined)
    await testTwo?.catch(() => undefined)
    await h.close()
  }
})

// Review P1: a failed ownership read is not "no projection". Hydration's catch
// skipped the provider and its finally still marked it hydrated, so the startup
// repair read an empty owner/foreign map as proof that the pool served and bound
// the broker over a projection it could not read.
test('a failed ownership read never lets the startup repair bind the broker', async () => {
  const h = await harness()
  const realRead = h.credentials.raw.readRecord.bind(h.credentials.raw)
  try {
    h.settings.valueOf('llm-pi-ai').providers['anthropic'] = { models: [{ id: 'claude-test-model' }] }
    await h.service.adoptProvider('anthropic')
    seedOAuthAccount(h, 'anthropic', { accountId: 'acc-nine', email: 'nine@example.com', refresh: 'rt-nine' })
    // A persisted projection this restarted process cannot read, on a route whose
    // profile the user left unbound.
    h.credentials.records.set(GRANT_KEY, grantPayload({ accountId: 'acc-nine', email: 'nine@example.com' }))
    const profile = (): Record<string, any> => h.settings.valueOf('llm-pi-ai').providers['anthropic']
    delete profile().apiKeyEnv
    const before = structuredClone(profile())
    h.credentials.raw.readRecord = async (key: string): Promise<FakeCredentialRecord | undefined> => {
      if (key === GRANT_KEY) throw new Error('credential store unavailable')
      return realRead(key)
    }
    const restarted = new KeysManagerService(h.ctx as unknown as HostContext, h.store)
    await new Promise(resolve => setTimeout(resolve, 100))
    restarted.attachSettings(h.settings)
    await new Promise(resolve => setTimeout(resolve, 100))

    // The profile keeps the shape it had: nothing proved the pool serves.
    assert.deepEqual(profile(), before)
    assert.equal(profile().apiKeyEnv, undefined,
      'the startup repair bound the broker over a projection it could not read')
  } finally {
    h.credentials.raw.readRecord = realRead
    await h.close()
  }
})

// Review: a finish chunk without a completion reason is not a pass. Only a real
// completion proves the credential served the request.
test('a finish chunk without a completion reason is not a pass', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].models = [{ id: 'zai-test-model' }]
    const target = h.store.provider('zai-coding-cn')!.keys[0]!
    const runWith = (chunk: unknown): Promise<KeyTestResult> => {
      h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
        await h.credentials.raw.resolve(h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].apiKeyEnv)
        yield chunk
      } as any)
      return h.service.testKey('zai-coding-cn', target.id)
    }

    const silent = await runWith({ type: 'finish' })
    assert.equal(silent.ok, false, 'a reasonless finish chunk was reported as a pass')
    assert.match(String(silent.error), /no completion reason/)
    const unknown = await runWith({ type: 'finish', reason: { kind: 'interrupted' } })
    assert.equal(unknown.ok, false)
    assert.match(String(unknown.error), /interrupted/)
    // The old literals are not in the installed union; they must stay failures.
    const legacy = await runWith({ type: 'finish', reason: { kind: 'length' } })
    assert.equal(legacy.ok, false)
    assert.match(String(legacy.error), /length/)
    for (const kind of TEST_SUCCESS_FINISH_KINDS) {
      const outcome = await runWith({ type: 'finish', reason: { kind } })
      assert.equal(outcome.ok, true, `the ${kind} completion was not reported as a pass`)
    }
  } finally {
    await h.close()
  }
})

test('a transport flow begins with its own method id, not the pi-ai oauth literal', async () => {
  // The scope prefix is the whole cross-package contract; the method id belongs
  // to the transports package's flow.
  const h = await harness([
    ...piAiFlows(),
    { key: GITLAB_DUO_SCOPE, label: 'GitLab Duo', methods: [{ id: 'gitlab-device', label: 'Sign in with GitLab Duo' }] },
  ])
  try {
    await h.service.beginTransportLogin('gitlab-duo')
    assert.equal(h.authorization.beganRequests.at(-1)!.method, 'gitlab-device')
  } finally {
    await h.close()
  }
})

// Review P2: the borrow marker was registered after the projection write was
// awaited, so a mutation landing while that write was in flight derived a
// binding from the pre-borrow world: on an unbound route it bound the broker
// over the projection the test was about to borrow.
test('an addKey during the borrow write cannot persist a broker binding', async () => {
  const h = await harness()
  const realModify = h.credentials.raw.modifyRecord.bind(h.credentials.raw)
  let releaseBorrow: (() => void) | undefined
  let borrowParked!: () => void
  let stallBorrow = false
  try {
    h.settings.valueOf('llm-pi-ai').providers['anthropic'] = { models: [{ id: 'claude-test-model' }] }
    await h.service.adoptProvider('anthropic')
    const record = h.store.provider('anthropic')!
    const account = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-nine', email: 'nine@example.com', refresh: 'rt-nine' })
    const profile = (): Record<string, any> => h.settings.valueOf('llm-pi-ai').providers['anthropic']
    // The route is unbound while the pool could serve it: the shape a release
    // leaves behind, and the one the borrow's window must not bind.
    delete profile().apiKeyEnv
    assert.equal(profile().apiKeyEnv, undefined)

    const borrowReached = new Promise<void>(resolve => { borrowParked = resolve })
    const borrowGate = new Promise<void>(resolve => { releaseBorrow = resolve })
    h.credentials.raw.modifyRecord = async (
      key: string,
      mutate: (current: FakeCredentialRecord | undefined) => Promise<FakeCredentialRecord | undefined>,
    ): Promise<FakeCredentialRecord | undefined> => {
      if (stallBorrow && key === GRANT_KEY) {
        stallBorrow = false
        borrowParked()
        await borrowGate
      }
      return realModify(key, mutate)
    }
    const seen: Array<{ apiKeyEnv: string | undefined; refresh: string | undefined }> = []
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      seen.push({
        apiKeyEnv: profile().apiKeyEnv as string | undefined,
        refresh: (h.credentials.records.get(GRANT_KEY)?.payload as Record<string, unknown> | undefined)?.refresh as string | undefined,
      })
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)

    stallBorrow = true
    const test = h.service.testKey('anthropic', account.rowId)
    await borrowReached
    // A user adds a key while the borrow write is still in flight.
    await h.service.addKey('anthropic', 'during-borrow', 'sk-during-borrow')
    assert.equal(profile().apiKeyEnv, undefined, 'a mutation bound the broker while the borrow write was pending')
    releaseBorrow!()
    assert.equal((await test).ok, true)
    // The request ran on the account grant, never on the pool…
    assert.deepEqual(seen, [{ apiKeyEnv: undefined, refresh: 'rt-nine' }])
    // …and the window ends on the state it restored: the pool serves, so bound.
    assert.equal(profile().apiKeyEnv, record.brokerRef,
      'the window never rebound the route its entry snapshot found unbound')
  } finally {
    stallBorrow = false
    releaseBorrow?.()
    h.credentials.raw.modifyRecord = realModify
    await h.close()
  }
})

test('a cancelled transport sign-in settles without an account', async () => {
  const h = await transportHarness()
  try {
    const attempt = await h.service.beginTransportLogin('gitlab-duo')
    h.authorization.pending!.resolve({ status: 'cancelled' })
    await new Promise(resolve => setTimeout(resolve, 0))

    assert.equal(h.service.accountAttempt(attempt.id)?.status, 'cancelled')
    assert.equal(h.service.buildState().transportAccounts?.[0]?.status, 'signed-out')
    assertNoPiAiProjection(h)
  } finally {
    await h.close()
  }
})

// ── PR #26 review round 9 ───────────────────────────────────────────────────

// Review R8-2 (Codex P2): `testKey` captures its row, its credential and the
// route's serving shape before the first await, so a removal landing inside
// that window deleted the credential the test was about to send. Removing an
// account during a *borrowed* test was worse than a stale read: the removal
// compared its decision against the test's temporary projection, deleted it
// and demoted every row — disabling an account nobody touched — while the
// test's restore wrote the removed account's grant back.
test('removing an account waits for its own connection test', async () => {
  const { h, first, second } = await harnessWithTwoProjectedAccounts()
  let releaseTest: (() => void) | undefined
  try {
    let enteredTest!: () => void
    const testEntered = new Promise<void>(resolve => { enteredTest = resolve })
    const testGate = new Promise<void>(resolve => { releaseTest = resolve })
    const projections: Array<string | undefined> = []
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      if (options.maxTokens === 1) {
        projections.push((h.credentials.records.get(GRANT_KEY)?.payload as Record<string, unknown>).refresh as string)
        enteredTest()
        await testGate
      }
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)

    const testRun = h.service.testKey('anthropic', first.rowId)
    await testEntered
    const removal = h.service.removeAccount('anthropic', first.rowId)
    await new Promise(resolve => setTimeout(resolve, 20))
    assert.equal(h.store.provider('anthropic')!.keys.some(row => row.id === first.rowId), true,
      'the account was removed while its own test borrowed the route')
    assert.deepEqual(projections, ['rt-first'], 'the test never reached its request')

    releaseTest!()
    assert.equal((await testRun).ok, true)
    await removal
    // The test borrowed, then restored the user's projection…
    assert.deepEqual(projections, ['rt-first'])
    // …and the removal ran on that restored state, so the account the user did
    // not touch keeps serving and stays selectable.
    const remaining = h.service.getState().providers.find(entry => entry.provider === 'anthropic')!.keys
    assert.equal(remaining.some(row => row.id === first.rowId), false)
    assert.equal(remaining.find(row => row.id === second.rowId)!.projected, true)
    assert.equal(h.store.provider('anthropic')!.keys.find(row => row.id === second.rowId)!.valueMissing, false)
    const live = h.credentials.records.get(GRANT_KEY)!
    assert.equal((live.payload as Record<string, unknown>).refresh, 'rt-second')
    assert.equal(h.credentials.records.has(first.grantRef), false)
  } finally {
    releaseTest?.()
    await h.close()
  }
})

test('removing a transport account withdraws the pending sign-in and stays removed', async () => {
  const h = await transportHarness()
  try {
    const attempt = await h.service.beginTransportLogin('gitlab-duo')
    // The browser flow had already reached its commit when the removal ran:
    // the grant lands after the abort, exactly as a commit already in flight
    // can. The account was deleted, so that write must not recreate it.
    const request = h.authorization.beganRequests.at(-1)!
    ;(request.signal as AbortSignal).addEventListener('abort', () => {
      h.credentials.records.set(GITLAB_DUO_SCOPE, { kind: 'grant', payload: transportGrant() })
    }, { once: true })

    const state = await h.service.removeTransportAccount('gitlab-duo')

    assert.equal(h.credentials.records.has(GITLAB_DUO_SCOPE), false)
    assert.equal(state.transportAccounts?.[0]?.status, 'signed-out')
    assert.equal(state.transportAccounts?.[0]?.active, false)
    assert.equal(h.service.accountAttempt(attempt.id)?.status, 'cancelled')
    assertNoPiAiProjection(h)
  } finally {
    await h.close()
  }
})

// The same window for `deleteKey`, parked before the test's first credential
// read: the row's credential must not be deleted while the test is about to
// send it.
test('deleting a row waits for its connection test', async () => {
  const { h, first, second } = await harnessWithTwoProjectedAccounts()
  const raw = h.credentials.raw
  const realRead = raw.readRecord.bind(raw)
  let releaseRead: (() => void) | undefined
  let stallRead = true
  try {
    let enteredRead!: () => void
    const readEntered = new Promise<void>(resolve => { enteredRead = resolve })
    const readGate = new Promise<void>(resolve => { releaseRead = resolve })
    raw.readRecord = async (key: string) => {
      if (stallRead && key === first.grantRef) {
        stallRead = false
        enteredRead()
        await readGate
      }
      return await realRead(key)
    }
    const sent: Array<boolean> = []
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      // The request carries the row's grant only while the store still holds it.
      sent.push(h.credentials.records.has(first.grantRef))
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)

    const testRun = h.service.testKey('anthropic', first.rowId)
    await readEntered
    const removal = h.service.deleteKey('anthropic', first.rowId)
    await new Promise(resolve => setTimeout(resolve, 20))
    assert.equal(h.store.provider('anthropic')!.keys.some(row => row.id === first.rowId), true,
      'the key was deleted while its own test was about to send it')
    assert.deepEqual(sent, [], 'the test sent its request before the removal settled')

    releaseRead!()
    assert.equal((await testRun).ok, true)
    await removal
    assert.deepEqual(sent, [true], 'the request carried a credential the store no longer held')
    assert.equal(h.store.provider('anthropic')!.keys.some(row => row.id === first.rowId), false)
    assert.equal(h.credentials.records.has(first.grantRef), false)
    const live = h.credentials.records.get(GRANT_KEY)!
    assert.equal((live.payload as Record<string, unknown>).refresh, 'rt-second')
    const remaining = h.service.getState().providers.find(entry => entry.provider === 'anthropic')!.keys
    assert.equal(remaining.find(row => row.id === second.rowId)!.projected, true)
  } finally {
    releaseRead?.()
    raw.readRecord = realRead
    await h.close()
  }
})

test('a removal withdraws a commit that outlived another settle path', async () => {
  const h = await transportHarness()
  try {
    await h.service.beginTransportLogin('gitlab-duo')
    // The seam is mid-commit, so it ignores the withdraw and `begin` stays
    // pending; the prune timeout settles the attempt record meanwhile.
    h.authorization.committing = true
    h.service.pruneTransient(Date.now() + 365 * 24 * 60 * 60 * 1000)

    const removal = h.service.removeTransportAccount('gitlab-duo')
    // The commit lands after the removal's abort, as a late authorization can.
    h.credentials.records.set(GITLAB_DUO_SCOPE, { kind: 'grant', payload: transportGrant() })
    h.authorization.pending!.resolve({ status: 'authorized' })
    const state = await removal

    assert.equal(h.credentials.records.has(GITLAB_DUO_SCOPE), false)
    assert.equal(state.transportAccounts?.[0]?.status, 'signed-out')
    assert.equal(state.transportAccounts?.[0]?.active, false)
    assertNoPiAiProjection(h)
  } finally {
    await h.close()
  }
})

// ── PR #26 review round 10 ──────────────────────────────────────────────────

// Review I-000179 (round 10): `removeAccount` and `deleteKey` coordinated with
// a running row test, but `releaseProvider → releaseLocked →
// deleteManagedCredentials` did not. A release landing on a parked probe
// deleted the api-key literal the test was about to send.
test('releasing a provider waits for a parked row test', async () => {
  const h = await harness()
  let releaseProbe: (() => void) | undefined
  let stall = true
  try {
    // A window long enough that the release cannot win the bound.
    ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 2_000
    await h.service.adoptProvider('zai-coding-cn')
    h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].models = [{ id: 'zai-test-model' }]
    const target = h.store.provider('zai-coding-cn')!.keys[0]!
    const realProbe = (h.service as unknown as { probeKey: (ref: string) => Promise<unknown> }).probeKey.bind(h.service)
    let enteredProbe!: () => void
    const probeEntered = new Promise<void>(resolve => { enteredProbe = resolve })
    const gate = new Promise<void>(resolve => { releaseProbe = resolve })
    ;(h.service as unknown as { probeKey: (ref: string) => Promise<unknown> }).probeKey = async (ref: string) => {
      if (stall && ref === target.ref) {
        stall = false
        enteredProbe()
        await gate
      }
      return await realProbe(ref)
    }
    const sent: Array<string | undefined> = []
    h.llm.stream = (options: Record<string, any>) => {
      sent.push(h.credentials.refs.get(target.ref))
      return h.service.streamListener(options as any, async function* () {
        await h.credentials.raw.resolve(h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].apiKeyEnv)
        yield { type: 'finish', reason: { kind: 'stop' } }
      } as any)
    }

    const testRun = h.service.testKey('zai-coding-cn', target.id)
    await probeEntered
    const release = h.service.releaseProvider('zai-coding-cn')
    await new Promise(resolve => setTimeout(resolve, 20))
    assert.notEqual(h.store.provider('zai-coding-cn'), undefined,
      'the provider was released while its own test was about to send')
    assert.equal(h.credentials.refs.has(target.ref), true, 'the release deleted the literal the test was about to send')
    assert.deepEqual(sent, [], 'the test sent its request before the release settled')

    releaseProbe!()
    assert.equal((await testRun).ok, true)
    await release
    assert.deepEqual(sent, ['sk-existing-zai'], 'the request carried a credential the store no longer held')
    assert.equal(h.store.provider('zai-coding-cn'), undefined)
    assert.equal(h.credentials.refs.has(target.ref), false)
  } finally {
    releaseProbe?.()
    await h.close()
  }
})

test('activating a transport account re-reads the grant and writes nothing', async () => {
  const h = await transportHarness()
  try {
    h.credentials.records.set(GITLAB_DUO_SCOPE, { kind: 'grant', payload: transportGrant() })
    const state = await h.service.activateTransportAccount('gitlab-duo')

    assert.equal(state.transportAccounts?.[0]?.status, 'active')
    assert.deepEqual([...h.credentials.records.keys()], [GITLAB_DUO_SCOPE])
    assertNoPiAiProjection(h)
  } finally {
    await h.close()
  }
})

// The same window past its bound: the removal must refuse instead of deleting
// the credential, and the abandoned probe must not send when it finally answers
// (I-000179).
test('a release is refused while a probe outlives the isolation deadline', async () => {
  const h = await harness()
  let releaseProbe: (() => void) | undefined
  let stall = true
  try {
    ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 30
    ;(h.service as unknown as { testCleanupDeadlineMs: number }).testCleanupDeadlineMs = 50
    await h.service.adoptProvider('zai-coding-cn')
    h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].models = [{ id: 'zai-test-model' }]
    const target = h.store.provider('zai-coding-cn')!.keys[0]!
    const realProbe = (h.service as unknown as { probeKey: (ref: string) => Promise<unknown> }).probeKey.bind(h.service)
    let enteredProbe!: () => void
    const probeEntered = new Promise<void>(resolve => { enteredProbe = resolve })
    const gate = new Promise<void>(resolve => { releaseProbe = resolve })
    ;(h.service as unknown as { probeKey: (ref: string) => Promise<unknown> }).probeKey = async (ref: string) => {
      if (stall && ref === target.ref) {
        stall = false
        enteredProbe()
        await gate
      }
      return await realProbe(ref)
    }
    let requests = 0
    h.llm.stream = (options: Record<string, any>) => {
      requests += 1
      return h.service.streamListener(options as any, async function* () {
        await h.credentials.raw.resolve(h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].apiKeyEnv)
        yield { type: 'finish', reason: { kind: 'stop' } }
      } as any)
    }

    // The api-key window borrows nothing, so the record, the profile fields
    // the plugin wrote and every managed credential must be what a refused
    // release leaves behind.
    const recordBefore = h.store.provider('zai-coding-cn')!
    const brokerRefBefore = recordBefore.brokerRef
    const keysBefore = structuredClone(recordBefore.keys)
    const profileBefore = structuredClone(h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'])
    const revisionBefore = h.settings.namespaces.find((entry: any) => entry.ns === 'llm-pi-ai').revision
    const credentialBefore = await h.credentials.raw.resolve(target.ref)

    const testRun = h.service.testKey('zai-coding-cn', target.id)
    await probeEntered
    await assert.rejects(
      () => h.service.releaseProvider('zai-coding-cn'),
      /did not settle within|still being cleaned up/,
    )
    // Refused, not partially applied: the record, its pool, the profile fields
    // the plugin wrote and every managed credential are untouched, and no
    // settings write happened on the way to the refusal.
    assert.equal(h.store.provider('zai-coding-cn'), recordBefore)
    assert.equal(h.store.provider('zai-coding-cn')!.brokerRef, brokerRefBefore)
    assert.deepEqual(h.store.provider('zai-coding-cn')!.keys, keysBefore)
    assert.deepEqual(h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'], profileBefore)
    assert.deepEqual(await h.credentials.raw.resolve(target.ref), credentialBefore)
    assert.equal(
      h.settings.namespaces.find((entry: any) => entry.ns === 'llm-pi-ai').revision,
      revisionBefore,
      'the refused release wrote settings',
    )

    releaseProbe!()
    const result = await testRun
    assert.equal(result.ok, false)
    assert.match(String(result.error), /abandoned/)
    assert.equal(requests, 0, 'a probe that outlived its window still sent a request')

    // A refusal is retryable: once the abandoned window's cleanup has ended,
    // the same call goes through and takes the credential with it.
    await h.service.releaseProvider('zai-coding-cn')
    assert.equal(h.store.provider('zai-coding-cn'), undefined)
    assert.equal(h.credentials.refs.has(target.ref), false)
    assert.equal(await h.credentials.raw.resolve(target.ref), undefined)
    // The profile keeps the reference the user had before adoption.
    assert.equal(h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].apiKeyEnv, 'ZAI_CODING_CN_API_KEY')
  } finally {
    releaseProbe?.()
    await h.close()
  }
})

test('removing a transport account deletes only its own record', async () => {
  const h = await transportHarness()
  try {
    h.credentials.records.set(GITLAB_DUO_SCOPE, { kind: 'grant', payload: transportGrant() })
    h.credentials.records.set('llm-pi-ai/anthropic', { kind: 'grant', payload: { type: 'oauth', refresh: 'r', access: 'a' } })

    const state = await h.service.removeTransportAccount('gitlab-duo')

    assert.equal(h.credentials.records.has(GITLAB_DUO_SCOPE), false)
    // Another package's record — and the pi-ai projection — stay untouched.
    assert.equal(h.credentials.records.has('llm-pi-ai/anthropic'), true)
    assert.equal(state.transportAccounts?.[0]?.status, 'signed-out')
    assert.equal(state.transportAccounts?.[0]?.active, false)
  } finally {
    await h.close()
  }
})

// ── PR #26 review round 12 ──────────────────────────────────────────────────

// Review must-fix: `settleTestBeforeRemoval` waits only for a test that already
// exists, so a test starting after that check read the account grant and the
// projection while a release was deleting them, then re-projected the removed
// account's grant and sent with it. The removal now refuses a test at entry.
test('a test starting during a release is refused instead of re-projecting the removed account', async () => {
  const { h, first } = await harnessWithTwoProjectedAccounts()
  // Park the release in its credential deletion: it has already passed its own
  // test wait, which is exactly the window a starting test used to enter.
  const held = holdDeleteRecord(h, first.grantRef)
  try {
    ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 2_000
    let requests = 0
    h.llm.stream = (options: Record<string, any>) => {
      requests += 1
      return h.service.streamListener(options as any, async function* () {
        await h.credentials.raw.resolve(h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].apiKeyEnv)
        yield { type: 'finish', reason: { kind: 'stop' } }
      } as any)
    }

    const release = h.service.releaseProvider('anthropic')
    await held.started
    const result = await h.service.testKey('anthropic', first.rowId)

    assert.equal(result.ok, false)
    assert.match(String(result.error), /being removed/)
    assert.equal(requests, 0, 'a test starting inside a release sent a request')
    held.release()
    await release
    assert.equal(h.store.provider('anthropic'), undefined)
    // The removed account is gone and nothing projected it again on the way
    // out: neither its grant record nor a projection carrying its refresh.
    assert.equal(h.credentials.records.has(first.grantRef), false)
    for (const record of h.credentials.records.values()) {
      assert.notEqual((record.payload as Record<string, unknown> | undefined)?.refresh, 'rt-first')
    }
  } finally {
    held.release()
    await h.close()
  }
})

test('a transport record echoed by the seam refreshes the list instead of a pi-ai reconciliation', async () => {
  const h = await transportHarness()
  try {
    // An out-of-band commit (another surface's sign-in) reaches the manager
    // only through the seam's post-commit fan-out.
    h.credentials.records.set(GITLAB_DUO_SCOPE, { kind: 'grant', payload: transportGrant() })
    h.credentials.emitRecordUpdated(GITLAB_DUO_SCOPE)
    await new Promise(resolve => setTimeout(resolve, 0))

    const state = h.service.buildState()
    assert.equal(state.transportAccounts?.[0]?.status, 'active')
    // Not "native management of the route": this manager owns the account row.
    assert.deepEqual(state.warnings, [])
    assertNoPiAiProjection(h)
  } finally {
    await h.close()
  }
})

// ── PR #26 review round 15 ──────────────────────────────────────────────────

// Review must-fix: `testKey` read the removal marker only at entry and then
// awaited the abandoned-window recovery — and that cleanup is exactly what
// lifts the fence a removal's own precheck reads. A removal starting inside
// the await passed its precheck (no fence, no registered test), parked in its
// grant deletion, and the resumed attempt registered, read the still-present
// grant, passed the ownership re-check and borrowed: the account being
// removed was projected again and the request carried it. The attempt now
// re-reads the markers after the recovery await, and the borrow-time assertion
// refuses a row whose retirement already started.
test('a removal started during the recovery await refuses the test instead of re-projecting the account', async () => {
  const { h, first } = await harnessWithTwoProjectedAccounts()
  let releaseTest: (() => void) | undefined
  let testRun: Promise<KeyTestResult> | undefined
  let removal: Promise<StateView> | undefined
  let removalStarted = false
  const realRead = h.credentials.raw.readRecord.bind(h.credentials.raw)
  const realModify = h.credentials.raw.modifyRecord.bind(h.credentials.raw)
  const held = holdDeleteRecord(h, first.grantRef)
  let slowReads = false
  const projectionWrites: string[] = []
  try {
    const testGate = new Promise<void>(resolve => { releaseTest = resolve })
    let testEntered!: () => void
    const entered = new Promise<void>(resolve => { testEntered = resolve })
    let requests = 0
    let testCalls = 0
    h.llm.stream = (options: Record<string, any>) => {
      requests += 1
      return h.service.streamListener(options as any, async function* () {
        if (options.maxTokens === 1) {
          testCalls += 1
          if (testCalls === 1) {
            testEntered()
            await testGate
          }
        }
        yield { type: 'finish', reason: { kind: 'stop' } }
      } as any)
    }
    ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 30
    ;(h.service as unknown as { testCleanupDeadlineMs: number }).testCleanupDeadlineMs = 50
    // The interleaving point: this warning is logged after the recovery
    // cleanup lifted the fence and before the attempt that awaited it
    // registers. A removal started here passes its own precheck and parks in
    // the account's grant deletion.
    ;(h.ctx.logger as { warn: (message: string) => void }).warn = message => {
      const text = String(message)
      if (removalStarted || !/was cleaned up on the next attempt/.test(text)) return
      removalStarted = true
      removal = h.service.removeAccount('anthropic', first.rowId)
    }
    h.credentials.raw.modifyRecord = async (
      key: string,
      mutate: (current: FakeCredentialRecord | undefined) => Promise<FakeCredentialRecord | undefined>,
    ) => realModify(key, async (current: FakeCredentialRecord | undefined) => {
      const replacement = await mutate(current)
      if (key === GRANT_KEY && replacement !== undefined) projectionWrites.push(JSON.stringify(replacement.payload))
      return replacement
    })

    testRun = h.service.testKey('anthropic', first.rowId)
    await entered
    // From here the abandoned window's cleanup cannot reach its deadline: the
    // projection read outlasts it, so the fence can only clear once the seam
    // answers in time again.
    slowReads = true
    h.credentials.raw.readRecord = async (key: string): Promise<FakeCredentialRecord | undefined> => {
      if (slowReads && key === GRANT_KEY) await new Promise(resolve => setTimeout(resolve, 120))
      return realRead(key)
    }
    await new Promise(resolve => setTimeout(resolve, 300))
    // The wedged test settles while the seam is still slow, so the retry its
    // settlement triggers fails too and only a new attempt can clear the fence.
    releaseTest?.()
    await testRun
    await new Promise(resolve => setTimeout(resolve, 400))
    // The seam answers in time again: the attempt entering now clears the
    // fence, and the removal interleaves inside that await.
    slowReads = false
    h.credentials.raw.readRecord = realRead
    // The fence this attempt clears is the only abandoned window left; the
    // attempt itself must not be abandoned by the deadline above.
    ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 2_000
    requests = 0
    projectionWrites.length = 0

    const result = await h.service.testKey('anthropic', first.rowId)
    assert.equal(removalStarted, true, 'the removal never interleaved with the recovery await')
    // Parked in the account's grant deletion: the removal won its precheck
    // before this attempt registered.
    await held.started

    assert.equal(result.ok, false)
    assert.equal(requests, 0, 'the test sent a request while the account was being removed')
    assert.match(String(result.error), /being removed/)
    assert.deepEqual(
      projectionWrites.filter(payload => payload.includes('rt-first')),
      [],
      'the test re-projected the account the removal is deleting',
    )

    held.release()
    await removal
    // The removal finished: the removed account stays removed and nothing
    // projected it on the way out.
    assert.equal(h.credentials.records.has(first.grantRef), false)
    assert.equal(h.store.provider('anthropic')!.keys.some(row => row.id === first.rowId), false)
    assert.equal((h.credentials.records.get(GRANT_KEY)!.payload as Record<string, unknown>).refresh, 'rt-second')
    for (const record of h.credentials.records.values()) {
      assert.notEqual((record.payload as Record<string, unknown> | undefined)?.refresh, 'rt-first')
    }
  } finally {
    slowReads = false
    h.credentials.raw.readRecord = realRead
    h.credentials.raw.modifyRecord = realModify
    releaseTest?.()
    held.release()
    await removal?.catch(() => undefined)
    await testRun?.catch(() => undefined)
    await h.close()
  }
})

// ── PR #26 review round 16 ──────────────────────────────────────────────────

// The regressions above cover a removal that goes through the coordinator
// (rounds 12/15) and an in-place mutation of the captured projection (round
// 14), but not an out-of-band store edit in the window between the pre-borrow
// captures and the borrow write. A native writer splices the tested row from
// the provider's keys; the borrow-time re-check must refuse instead of
// re-projecting the removed account's grant and sending with it.
test('a row deleted out of band between the captures and the borrow refuses the test', async () => {
  const { h, first } = await harnessWithTwoProjectedAccounts()
  const realRead = h.credentials.raw.readRecord.bind(h.credentials.raw)
  let armed = false
  let deleted = false
  let calls = 0
  try {
    await drainGrantChain(h, 'anthropic')
    await new Promise(resolve => setTimeout(resolve, 0))
    armed = true
    h.llm.stream = (options: Record<string, any>) => {
      calls += 1
      return h.service.streamListener(options as any, async function* () {
        await h.credentials.raw.resolve(h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].apiKeyEnv)
        yield { type: 'finish', reason: { kind: 'stop' } }
      } as any)
    }
    // Both pre-borrow reads have returned. The row is then removed directly in
    // the store — no removal coordinator, no retirement mark, no credential
    // delete — before the borrow write runs.
    h.credentials.raw.readRecord = async (key: string): Promise<FakeCredentialRecord | undefined> => {
      const record = await realRead(key)
      if (armed && !deleted && key === GRANT_KEY) {
        deleted = true
        const keys = h.store.provider('anthropic')!.keys
        keys.splice(keys.findIndex(row => row.id === first.rowId), 1)
        h.store.touch()
      }
      return record
    }

    const result = await h.service.testKey('anthropic', first.rowId)

    assert.equal(deleted, true, 'the row was removed inside the borrow window')
    // A structured refusal, not a pass for a credential the route no longer
    // carries.
    assert.equal(result.ok, false)
    assert.match(String(result.error), /was removed from anthropic before its test could borrow it/)
    // Nothing was sent for the removed row…
    assert.equal(calls, 0)
    // …the tested grant was never projected over the live one…
    assert.equal(liveProjectionRefresh(h), 'rt-second')
    // …and the borrow marker never went up.
    const borrows = (h.service as unknown as { testBindingBorrows: Set<string> }).testBindingBorrows
    assert.equal(borrows.has('anthropic'), false, 'the refused borrow left its marker behind')
  } finally {
    h.credentials.raw.readRecord = realRead
    await h.close()
  }
})

// ── PR #26 review round 17 ──────────────────────────────────────────────────

// Review must-fix: readiness was process-wide, so a provider that did not exist
// when hydration ran looked exactly like one whose read found no projection.
// Adoption then bound the pool over the route's native grant. The projection is
// read per provider now, and adoption reads it before the first binding sync.
test('a provider adopted after startup hydration does not bind over its native projection', async () => {
  const h = await harness()
  try {
    // The startup snapshot only covers providers that were already managed;
    // this route's native sign-in landed after that read.
    await eventually(() => assert.equal((h.service as unknown as { hydrationSettled: boolean }).hydrationSettled, true))
    h.credentials.records.set('llm-pi-ai/zai-coding-cn', {
      kind: 'grant',
      payload: { type: 'oauth', refresh: 'rt-native', access: 'at-native' },
    })
    const native = structuredClone(h.credentials.records.get('llm-pi-ai/zai-coding-cn'))

    await h.service.adoptProvider('zai-coding-cn')

    const record = h.store.provider('zai-coding-cn')!
    assert.equal(record.keys.length, 1, 'the pooled credential was not imported')
    const profile = h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn']
    assert.equal(profile.apiKeyEnv, 'ZAI_CODING_CN_API_KEY',
      'adoption bound the broker over a native projection it never read')
    assert.notEqual(profile.apiKeyEnv, record.brokerRef)
    assert.deepEqual(h.credentials.records.get('llm-pi-ai/zai-coding-cn'), native,
      'the native grant was replaced by the adoption')
  } finally {
    await h.close()
  }
})

// Review must-fix: a projection read that rejects is not an absent projection.
// Adoption keeps the route managed (there is nothing to roll back), but it must
// bind nothing over a projection this process could not see, and ownership must
// stay unknown until an authoritative read answers.
test('an adopted provider with a failed projection read does not bind', async () => {
  const h = await harness()
  try {
    await eventually(() => assert.equal((h.service as unknown as { hydrationSettled: boolean }).hydrationSettled, true))
    h.credentials.raw.failReadRecordRefs.add('llm-pi-ai/zai-coding-cn')

    const state = await h.service.adoptProvider('zai-coding-cn')

    const record = h.store.provider('zai-coding-cn')!
    assert.equal(record.keys.length, 1, 'the failed read rolled the adoption back')
    const profile = h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn']
    assert.equal(profile.apiKeyEnv, 'ZAI_CODING_CN_API_KEY', 'the broker was bound over an unreadable projection')
    assert.notEqual(profile.apiKeyEnv, record.brokerRef)
    assert.equal(
      (h.service as unknown as { projectionOwnershipKnown: (provider: string) => boolean }).projectionOwnershipKnown('zai-coding-cn'),
      false,
      'a failed projection read was reported as known ownership',
    )
    assert.match(state.warnings.join('\n'), /could not be read/)
  } finally {
    h.credentials.raw.failReadRecordRefs.delete('llm-pi-ai/zai-coding-cn')
    await h.close()
  }
})

// ── PR #26 review round 18 ──────────────────────────────────────────────────

// Advisor: the round-17 regression proves the adopted route's projection is read
// at all, but the P1 names every "present but foreign" presentation. Adoption
// holds no account row, so any live record is foreign — a native grant, a native
// api-key, an unrecognized payload — and each must keep the route off the pool.
// The round-17 case keeps its own assertions; this table pins all three
// presentations against the same facts: the pre-adoption reference survives, the
// record is untouched, ownership is known while the pool does not serve, and an
// ordinary request resolves the pre-adoption credential instead of a managed row.
const ADOPTED_FOREIGN_PROJECTIONS: Array<{ label: string; stored: FakeCredentialRecord }> = [
  {
    label: 'a native OAuth grant',
    stored: { kind: 'grant', payload: { type: 'oauth', refresh: 'rt-native', access: 'at-native' } },
  },
  { label: 'a native api-key record', stored: { kind: 'api-key', key: 'sk-native-route' } },
  {
    label: 'an unrecognized payload',
    stored: { kind: 'grant', payload: { type: 'unknown-native', token: 'opaque-native' } },
  },
]

for (const { label, stored: nativeRecord } of ADOPTED_FOREIGN_PROJECTIONS) {
  test(`an adopted provider does not bind over ${label}`, async () => {
    const h = await harness()
    const nativeKey = 'llm-pi-ai/zai-coding-cn'
    try {
      // Restart shape: the startup snapshot ran before this record existed, so
      // the adoption's own read is the only one that can see it.
      await eventually(() => assert.equal((h.service as unknown as { hydrationSettled: boolean }).hydrationSettled, true))
      h.credentials.records.set(nativeKey, structuredClone(nativeRecord))
      const before = structuredClone(h.credentials.records.get(nativeKey))

      await h.service.adoptProvider('zai-coding-cn')

      const record = h.store.provider('zai-coding-cn')!
      const profile = h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn']
      // 1. The profile keeps the reference it had before adoption: no bind.
      assert.equal(profile.apiKeyEnv, 'ZAI_CODING_CN_API_KEY', `adoption bound the broker over ${label}`)
      assert.notEqual(profile.apiKeyEnv, record.brokerRef)
      // 2. The record no pool row owns survives untouched.
      assert.deepEqual(h.credentials.records.get(nativeKey), before, `adoption rewrote ${label}`)
      // 3. The read happened (ownership is known) and it answered "not mine".
      const internals = h.service as unknown as {
        projectionOwnershipKnown: (provider: string) => boolean
        keyPoolServes: (record: ProviderRecord) => boolean
      }
      assert.equal(internals.projectionOwnershipKnown('zai-coding-cn'), true, `the projection behind ${label} was never read`)
      assert.equal(internals.keyPoolServes(record), false, `the pool still serves a route ${label} owns`)
      // 4. An ordinary request resolves the pre-adoption reference, never the
      //    broker reference, and touches no managed pool row.
      const resolvedRefs: string[] = []
      const realResolve = h.credentials.raw.resolve.bind(h.credentials.raw)
      h.credentials.raw.resolve = async (ref: string) => {
        resolvedRefs.push(ref)
        return realResolve(ref)
      }
      const values: Array<string | undefined> = []
      h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
        values.push((await h.credentials.raw.resolve(profile.apiKeyEnv))?.value)
        yield { type: 'finish', reason: { kind: 'stop' } }
      } as any)
      await consume(h.llm.stream({ provider: 'zai-coding-cn', model: 'glm-4.6', messages: [], maxTokens: 32 }))
      assert.deepEqual(values, ['sk-existing-zai'])
      assert.deepEqual(resolvedRefs, ['ZAI_CODING_CN_API_KEY'], 'the request asked the broker for a managed key')
      assert.ok(
        record.keys.every(row => row.totalUses === 0 && row.lastUsedAt === 0),
        'a managed row served a request for a route the pool does not serve',
      )
    } finally {
      await h.close()
    }
  })
}

// ── PR #26 review round 19 ──────────────────────────────────────────────────

// I-000182: the echo reconciliation recorded the authoritative read and then
// returned early for a provider that holds no OAuth row, before the api-key /
// unrecognized-payload classification that sets the foreign marker. The queued
// binding repair then read the pool as the serving source and kept the broker
// reference over the native credential this route actually resolves. A present
// record is classified before that early return now.
test('a key-only provider reconciled onto a native api-key record is foreign', async () => {
  const h = await harness()
  const key = 'llm-pi-ai/zai-coding-cn'
  try {
    await h.service.adoptProvider('zai-coding-cn')
    const record = h.store.provider('zai-coding-cn')!
    const bound = (): unknown => h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].apiKeyEnv
    assert.equal(bound(), record.brokerRef, 'the key pool was not bound at adoption')
    // A native writer takes the route over while this process cannot read any
    // projection: startup ownership stays unknown and nothing is repaired.
    h.credentials.records.set(key, { kind: 'api-key', key: 'sk-native-route' })
    const native = structuredClone(h.credentials.records.get(key))
    h.credentials.raw.failReadRecordRefs.add(key)
    const restarted = new KeysManagerService(h.ctx as unknown as HostContext, h.store)
    const internals = restarted as unknown as {
      foreignProjections: Set<string>
      projectionOwnershipKnown: (provider: string) => boolean
      keyPoolServes: (candidate: ProviderRecord) => boolean
    }
    await eventually(() => assert.equal(internals.projectionOwnershipKnown('zai-coding-cn'), false))

    // The seam answers again: the first authoritative read sees the native
    // api-key record, so the route is classified and the skipped repair runs.
    h.credentials.raw.failReadRecordRefs.delete(key)
    h.emitEvent('credentials/record-updated', key)

    await eventually(() => assert.equal(internals.foreignProjections.has('zai-coding-cn'), true))
    await eventually(() => assert.equal(bound(), undefined, 'the broker reference was kept over the native record'))
    assert.equal(internals.projectionOwnershipKnown('zai-coding-cn'), true)
    assert.equal(internals.keyPoolServes(record), false, 'the pool still counts as the serving source')
    assert.deepEqual(h.credentials.records.get(key), native, 'the reconcile rewrote the native record')
    assert.match(restarted.getState().warnings.join('\n'), /natively managed API-key credential/)
  } finally {
    h.credentials.raw.failReadRecordRefs.delete(key)
    await h.close()
  }
})

// ── PR #26 review round 22 ──────────────────────────────────────────────────

// Codex P1 (thread PRRT_kwDOVOL9Bc6usm_o): the adoption projection read ran
// outside the per-route grant chain, so a native write reconciled while the
// read was outstanding was overwritten by the stale absence — and adoption then
// bound the broker over the credential the route actually serves. The
// classification is chained now: a read an overtaking event superseded lands
// nothing, and the queued reconciliation owns both the marker and the binding.
test('a native projection written during the adoption read is not overwritten by the stale absence', async () => {
  const h = await harness()
  const raw = h.credentials.raw
  const realRead = raw.readRecord.bind(raw)
  try {
    // The adoption's read snapshots "no projection" and resolves late.
    let releaseRead: (() => void) | undefined
    const readReleased = new Promise<void>(resolve => { releaseRead = resolve })
    let parked = false
    raw.readRecord = async (key: string) => {
      if (key === GRANT_KEY && !parked) {
        parked = true
        const stale = structuredClone(h.credentials.records.get(key))
        await readReleased
        return stale
      }
      return realRead(key)
    }
    const adopting = h.service.adoptProvider('anthropic')
    await eventually(() => assert.equal(parked, true))
    // A native writer takes the route over while the read is parked; its echo
    // reconciles against the pre-fix tree right away, ahead of the stale read.
    h.credentials.records.set(GRANT_KEY, { kind: 'api-key', key: 'sk-native-route' })
    h.credentials.emitRecordUpdated(GRANT_KEY)
    await new Promise(resolve => setTimeout(resolve, 20))
    releaseRead!()
    await adopting
    const record = h.store.provider('anthropic')!
    const bound = (): unknown => h.settings.valueOf('llm-pi-ai').providers.anthropic?.apiKeyEnv
    assert.notEqual(bound(), record.brokerRef,
      'adoption bound the broker over a credential written after its stale read')
    // The queued reconciliation is authoritative: it re-reads the live record,
    // classifies it foreign (no pool row owns an adoption's projection) and
    // keeps the profile off the pool.
    await drainGrantChain(h, 'anthropic')
    assert.equal(bound(), undefined, 'the stale absence unbound a route that still projects')
    assert.equal(
      (h.service as unknown as { foreignProjections: Set<string> }).foreignProjections.has('anthropic'),
      true,
      'the native write was not classified as a foreign projection',
    )
  } finally {
    raw.readRecord = realRead
    await h.close()
  }
})

// The mirror case: the deletion's echo reconciled ahead of a stale presence, so
// the adoption added the foreign marker and unbound the profile it had just
// bound — and no later event repaired the pool. A superseded read now lands
// nothing and the queued deletion reconciliation binds the surviving pool.
test('a projection deleted during the adoption read does not leave the pool unbound', async () => {
  const h = await harness()
  const raw = h.credentials.raw
  const realRead = raw.readRecord.bind(raw)
  try {
    // The route already projects a native grant when adoption reads it.
    h.credentials.records.set(GRANT_KEY, grantPayload())
    let releaseRead: (() => void) | undefined
    const readReleased = new Promise<void>(resolve => { releaseRead = resolve })
    let parked = false
    raw.readRecord = async (key: string) => {
      if (key === GRANT_KEY && !parked) {
        parked = true
        const stale = structuredClone(h.credentials.records.get(key))
        await readReleased
        return stale
      }
      return realRead(key)
    }
    const adopting = h.service.adoptProvider('anthropic')
    await eventually(() => assert.equal(parked, true))
    // The projection is deleted (and its echo reconciled) while the read parks.
    h.credentials.records.delete(GRANT_KEY)
    h.credentials.emitRecordUpdated(GRANT_KEY)
    await new Promise(resolve => setTimeout(resolve, 20))
    releaseRead!()
    await adopting
    await drainGrantChain(h, 'anthropic')
    const record = h.store.provider('anthropic')!
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv, record.brokerRef,
      'the surviving key pool was left unbound after the projection was deleted')
    assert.equal(
      (h.service as unknown as { foreignProjections: Set<string> }).foreignProjections.has('anthropic'),
      false,
      'a deleted projection still marks the route foreign',
    )
  } finally {
    raw.readRecord = realRead
    await h.close()
  }
})

// I-000179 (late restore): an abandoned request keeps the provider isolated
// until it settles (PR review round 21), so the removal coordinator can no
// longer take the captured owner away in that window — but an out-of-band
// writer can still splice the row out. The late reconcile must not restore a
// deleted account's credential then: it compared against `previous`, whose row
// no longer matched anything, so nothing rejected the write and the route was
// handed a deleted account's credential. The restore now requires the previous
// owner to still be managed, leaves the live record alone and reports that the
// borrow could not be undone.
test('a late abandoned-window restore does not restore a deleted owner', async () => {
  const { h, first, second } = await harnessWithTwoProjectedAccounts()
  let releaseTest: (() => void) | undefined
  let testRun: Promise<KeyTestResult> | undefined
  try {
    const testGate = new Promise<void>(resolve => { releaseTest = resolve })
    let testEntered!: () => void
    const entered = new Promise<void>(resolve => { testEntered = resolve })
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      if (options.maxTokens === 1) {
        testEntered()
        await testGate
        // The adapter ignored the abort and rewrote the borrowed projection
        // after the cleanup had already handed the route back.
        await h.credentials.raw.modifyRecord(GRANT_KEY, () => Promise.resolve(grantPayload({
          refresh: 'rt-first-refreshed',
          access: 'at-refreshed',
          accountId: 'acc-first',
          email: 'first@example.com',
        })))
        yield { type: 'finish', reason: { kind: 'stop' } }
        return
      }
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)
    ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 30

    testRun = h.service.testKey('anthropic', first.rowId)
    await entered
    // The watchdog put the user's projection back, but the wedged request can
    // still rewrite it, so the provider stays isolated (PR review round 21) and
    // the coordinator cannot take the previous owner away yet.
    await eventually(() => assert.equal(liveProjectionRefresh(h), 'rt-second'))
    await assert.rejects(
      () => h.service.removeAccount('anthropic', second.rowId),
      /still being cleaned up|did not settle within/,
    )
    assert.equal(liveProjectionRefresh(h), 'rt-second', 'the refused removal changed the projection')
    // An out-of-band writer splices the previous owner's row out before the
    // wedged request settles — the case the late restore must not undo.
    const owners = h.store.provider('anthropic')!.keys
    owners.splice(owners.findIndex(candidate => candidate.id === second.rowId), 1)
    h.store.touch()

    releaseTest?.()
    const result = await testRun!

    // The late write is reconciled: the deleted owner's credential is NOT put
    // back…
    await eventually(() => assert.equal(liveProjectionRefresh(h), 'rt-first-refreshed'))
    // …the newer generation is still written back to the tested row…
    const row = h.store.provider('anthropic')!.keys.find(candidate => candidate.id === first.rowId)!
    const rotatedRef = accountRef('anthropic', createHash('sha256').update('rt-first-refreshed').digest('hex').slice(0, 12))
    assert.equal(row.oauth!.grantRef, rotatedRef)
    assert.ok(h.credentials.records.has(rotatedRef))
    // …and the route reports that its borrow could not be undone.
    assert.equal(result.ok, false)
    assert.match(String(result.error), /abandoned/)
    assert.match(h.service.getState().warnings.join('\n'), /is no longer managed/)
  } finally {
    releaseTest?.()
    await testRun?.catch(() => undefined)
    await h.close()
  }
})

// I-000179 negative control: the owner-row guard is scoped to the late window
// because only an abandoned window loses the removal coordination
// (settleTestBeforeRemoval). An in-window restore still puts the captured
// pre-test projection back, even when the previous owner's row is spliced out
// of the store while the test runs (an out-of-band writer the coordinator never
// sees). Applying the guard unconditionally would silently change normal borrow
// undoing: the route would keep the tested account's grant and report a refusal.
test('a normal in-window restore puts the previous projection back after an out-of-band owner removal', async () => {
  const { h, first, second } = await harnessWithTwoProjectedAccounts()
  let releaseTest: (() => void) | undefined
  let testRun: Promise<KeyTestResult> | undefined
  try {
    const testGate = new Promise<void>(resolve => { releaseTest = resolve })
    let testEntered!: () => void
    const entered = new Promise<void>(resolve => { testEntered = resolve })
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      if (options.maxTokens === 1) {
        testEntered()
        await testGate
      }
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)

    testRun = h.service.testKey('anthropic', first.rowId)
    await entered
    // The window is open and the tested account's grant is the live
    // projection; `second` serves the route and owns `previous`.
    assert.equal(liveProjectionRefresh(h), 'rt-first')
    // A removal coordinator would wait for this test, so the previous owner's
    // row is spliced out directly — an out-of-band store writer.
    const keys = h.store.provider('anthropic')!.keys
    keys.splice(keys.findIndex(row => row.id === second.rowId), 1)
    h.store.touch()

    releaseTest?.()
    const result = await testRun!

    // The window settles normally, not through the watchdog…
    assert.equal(result.ok, true)
    assert.equal(result.error, undefined)
    // …the captured `previous` projection is written back…
    assert.equal(liveProjectionRefresh(h), 'rt-second')
    assert.equal(h.credentials.records.has(second.grantRef), true)
    // …and the late-only owner guard never fires on this path.
    assert.doesNotMatch(h.service.getState().warnings.join('\n'), /is no longer managed/)
  } finally {
    releaseTest?.()
    await testRun?.catch(() => undefined)
    await h.close()
  }
})

// ── PR #26 review round 23 ──────────────────────────────────────────────────

// Codex P1 (thread PRRT_kwDOVOL9Bc6usy_c): the plugin can start before the
// dynamically injected credentials service mounts. Hydration then read no
// projection and its `finally` marked every provider hydrated, so the startup
// repair read the empty owner/foreign maps as "the key pool serves" and wrote
// the broker reference over a persisted OAuth projection. Ownership now stays
// unknown until a record was actually read, and the mount re-runs the hydration
// and the repair, so a late mount converges exactly like startup.
test('a startup repair before the credentials mount binds nothing and the mount converges the route', async () => {
  const { h, grantRef } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const bound = (provider: string): unknown => h.settings.valueOf('llm-pi-ai').providers[provider]?.apiKeyEnv
  try {
    // Projection-served route: the seeded account's grant is the persisted
    // projection and a backup API-key row keeps the pool a plausible source —
    // the exact shape an empty ownership map misreads as "the pool serves".
    await h.service.addKey('anthropic', 'backup', 'sk-ant-backup')
    h.credentials.records.set(GRANT_KEY, structuredClone(h.credentials.records.get(grantRef)!))
    h.settings.valueOf('llm-pi-ai').providers.anthropic = { models: [{ id: 'claude-test-model' }] }
    // Pool-served route: no projection, one imported key row, and a profile
    // without a binding yet — the startup repair's own write target.
    await h.service.adoptProvider('zai-coding-cn')
    delete h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].apiKeyEnv
    const anthropic = h.store.provider('anthropic')!
    const zai = h.store.provider('zai-coding-cn')!
    assert.equal(bound('anthropic'), undefined)
    assert.equal(bound('zai-coding-cn'), undefined)

    // Restart ordering: the credentials service is not mounted yet.
    let mounted = false
    const ctx = {
      ...h.ctx,
      get(name: string) {
        if (name === 'credentials') return mounted ? h.credentials.raw : undefined
        return (h.ctx.get as (key: string) => unknown)(name)
      },
    }
    const restarted = new KeysManagerService(ctx as unknown as HostContext, h.store)
    ;(restarted as unknown as { hydrationWaitMs: number }).hydrationWaitMs = 20
    try {
      await new Promise(resolve => setTimeout(resolve, 60))
      // Nothing is bound while the record half is unreachable: the projection
      // behind anthropic was never read, so it cannot be handed to the pool.
      assert.equal(bound('anthropic'), undefined, 'the startup repair bound a route before its projection could be read')
      assert.notEqual(bound('anthropic'), anthropic.brokerRef)
      assert.equal(bound('zai-coding-cn'), undefined, 'the startup repair bound before the credentials mount')

      // The mount lands: the same hydration + repair as startup runs now.
      mounted = true
      restarted.attachCredentials(h.credentials.raw)
      await eventually(() => assert.equal(bound('zai-coding-cn'), zai.brokerRef))
      // The projection-served route stays off the pool.
      assert.equal(bound('anthropic'), undefined, 'the mount bound the broker over a persisted projection')
      assert.equal(
        (restarted as unknown as { projectionOwnershipKnown: (provider: string) => boolean })
          .projectionOwnershipKnown('anthropic'),
        true,
        'the mounted seam did not converge the projection-served route',
      )
    } finally {
      restarted.detachCredentials(h.credentials.raw)
    }
  } finally {
    await h.close()
  }
})

// Codex P2 (thread PRRT_kwDOVOL9Bc6usy_k): a startup hydration read that
// rejects after a newer activation claimed the projection used to record
// `ownershipReadFailures` unconditionally — attribution and key selection
// stopped, and row tests refused with "ownership is still loading". The failure
// path now obeys the same ownership-generation guard as the hydrated write: a
// stale failure is ignored, the established owner stays attributed.
test('a superseded hydration read failure does not clobber a newer ownership claim', async () => {
  const { h, rowId, grantRef } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const raw = h.credentials.raw
  const realRead = raw.readRecord.bind(raw)
  try {
    h.settings.valueOf('llm-pi-ai').providers.anthropic.models = [{ id: 'claude-test-model' }]
    h.credentials.records.set(GRANT_KEY, structuredClone(h.credentials.records.get(grantRef)!))
    // The startup hydration read parks, then rejects after the newer claim.
    let releaseRead: (() => void) | undefined
    const readReleased = new Promise<void>(resolve => { releaseRead = resolve })
    let parked = false
    raw.readRecord = async (key: string): Promise<FakeCredentialRecord | undefined> => {
      if (key === GRANT_KEY && !parked) {
        parked = true
        await readReleased
        throw new Error('credential store unavailable')
      }
      return realRead(key)
    }
    const restarted = new KeysManagerService(h.ctx as unknown as HostContext, h.store)
    const internals = restarted as unknown as {
      projectionOwnershipKnown: (provider: string) => boolean
      ownershipReadFailures: Set<string>
    }
    await eventually(() => assert.equal(parked, true))
    // The user activates the account while that read is still in flight: the
    // claim bumps the provider's ownership generation, and the reconciliation
    // its projection write echoes reads the live record authoritatively.
    await restarted.activateAccount('anthropic', rowId)
    const chains = (restarted as unknown as { grantReconciliations: Map<string, Promise<void>> }).grantReconciliations
    await eventually(() => assert.equal(chains.get('anthropic'), undefined))
    // Only now does the parked startup read reject — after the newer claim
    // already established ownership.
    releaseRead!()
    // Let the stale rejection land after every authoritative read of this
    // claim, so the marker would survive if the guard did not ignore it.
    await new Promise(resolve => setTimeout(resolve, 60))
    // The stale failure is discarded: the established owner still answers.
    await eventually(() => assert.equal(internals.projectionOwnershipKnown('anthropic'), true))
    assert.equal(internals.ownershipReadFailures.has('anthropic'), false, 'a superseded read failure was recorded')
    assert.equal(
      restarted.getState().providers.find(entry => entry.provider === 'anthropic')!
        .keys.find(key => key.id === rowId)!.projected,
      true,
    )
    h.llm.stream = async function* () {
      yield { type: 'finish', reason: { kind: 'stop' } }
    }
    const result = await restarted.testKey('anthropic', rowId)
    assert.equal(result.ok, true, String(result.error))
    assert.doesNotMatch(String(result.error), /ownership is still loading/)
  } finally {
    raw.readRecord = realRead
    await h.close()
  }
})

// ── PR #26 review round 24 ──────────────────────────────────────────────────

// Codex P1 (thread PRRT_kwDOVOL9Bc6us5rU): `syncBrokerBinding` derived its
// direction from the owner/foreign maps, which are empty while a provider's
// projection read failed — so an `addKey` on an unbound profile bound the
// broker over a persisted projection this process could not read. Binding now
// requires known ownership; the unbind direction still runs.
test('an addKey with unknown projection ownership does not bind the broker', async () => {
  const h = await harness()
  const grantKey = 'llm-pi-ai/zai-coding-cn'
  try {
    await h.service.adoptProvider('zai-coding-cn')
    const record = h.store.provider('zai-coding-cn')!
    const bound = (): unknown => h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].apiKeyEnv
    assert.equal(bound(), record.brokerRef, 'the key pool was not bound at adoption')
    // Restart shape: the profile is unbound, a persisted OAuth projection owns
    // the route, and this process cannot read that projection.
    delete h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].apiKeyEnv
    h.credentials.records.set(grantKey, { kind: 'grant', payload: { type: 'oauth', refresh: 'rt-native', access: 'at-native' } })
    h.credentials.raw.failReadRecordRefs.add(grantKey)
    const restarted = new KeysManagerService(h.ctx as unknown as HostContext, h.store)
    const internals = restarted as unknown as {
      projectionOwnershipKnown: (provider: string) => boolean
      foreignProjections: Set<string>
    }
    await eventually(() => assert.equal(internals.projectionOwnershipKnown('zai-coding-cn'), false))

    await restarted.addKey('zai-coding-cn', 'backup', 'sk-zai-backup')

    assert.equal(bound(), undefined, 'addKey bound the broker while projection ownership was unknown')

    // An authoritative read answers: ownership is known, the unowned projection
    // stays the serving source, and the binding converges with no write.
    h.credentials.raw.failReadRecordRefs.delete(grantKey)
    h.emitEvent('credentials/record-updated', grantKey)
    await eventually(() => assert.equal(internals.projectionOwnershipKnown('zai-coding-cn'), true))
    await eventually(() => assert.equal(internals.foreignProjections.has('zai-coding-cn'), true))
    assert.equal(bound(), undefined, 'the converged route bound the broker over its projection')
  } finally {
    h.credentials.raw.failReadRecordRefs.delete(grantKey)
    await h.close()
  }
})

// ── PR #26 review round 27 ──────────────────────────────────────────────────

// Codex P1 (thread PRRT_kwDOVOL9Bc6utGia): a credentials remount ran another
// hydration pass without dropping the previous store's classification, so a
// route store A projected stayed attributed to that account and off its
// surviving key pool. A foreign record in the new store kept the stale owner
// too. Attaching a previous store now invalidates ownership and restarts the
// read before the repair acts on the new backend.
test('a credentials remount rehydrates ownership instead of reusing the old store classification', async () => {
  const { h, rowId } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const provider = 'anthropic'
  const record = h.store.provider(provider)!
  const bound = (): unknown => h.settings.valueOf('llm-pi-ai').providers[provider]?.apiKeyEnv
  const internals = h.service as unknown as {
    oauthOwnerFor: (candidate: string) => string | null
    foreignProjections: Set<string>
  }
  const realGet = h.ctx.get.bind(h.ctx)
  const mount = (next: ReturnType<typeof fakeCredentials>): void => {
    ;(h.ctx as unknown as { get: (name: string) => unknown }).get = (name: string) =>
      name === 'credentials' ? next.raw : realGet(name)
  }
  try {
    // Store A projects the managed account. A backup pool row keeps the route
    // pool-shaped, so only the owner keeps the broker off it.
    await h.service.activateAccount(provider, rowId)
    await h.service.addKey(provider, 'backup', 'sk-ant-backup')
    assert.equal(internals.oauthOwnerFor(provider), rowId)
    assert.equal(bound(), undefined)

    // Remount: store B still resolves the pool values but holds no projection.
    const storeB = fakeCredentials(Object.fromEntries(h.credentials.refs))
    mount(storeB)
    h.service.detachCredentials(h.credentials.raw)
    h.service.attachCredentials(storeB.raw)

    // The new store has no projection, so the route converges to its pool with
    // no attribution left over from store A.
    await eventually(() => assert.equal(bound(), record.brokerRef))
    assert.equal(internals.oauthOwnerFor(provider), null, 'the remount kept the old store owner')

    // A record the new store holds but this pool cannot own is foreign: the
    // route stays unbound, and store A's owner must not survive either.
    const storeC = fakeCredentials(Object.fromEntries(h.credentials.refs))
    storeC.records.set(GRANT_KEY, grantPayload({ refresh: 'rt-foreign', accountId: 'acc-other', email: 'other@example.com' }))
    mount(storeC)
    h.service.detachCredentials(storeB.raw)
    h.service.attachCredentials(storeC.raw)
    await eventually(() => assert.equal(internals.foreignProjections.has(provider), true))
    await eventually(() => assert.equal(bound(), undefined))
    assert.equal(internals.oauthOwnerFor(provider), null, 'the remount kept the old store owner')
  } finally {
    ;(h.ctx as unknown as { get: (name: string) => unknown }).get = realGet
    await h.close()
  }
})

// Advisor (round 27): clearing on attach is not enough — the replaced store's
// read can still be in flight when the new one mounts, and its answer describes
// records the new backend does not hold. The pass carries the store generation
// it started with, so a late success lands nowhere.
test('a store-A hydration landing after the remount to store B is discarded', async () => {
  const { h } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const provider = 'anthropic'
  const record = h.store.provider(provider)!
  const bound = (): unknown => h.settings.valueOf('llm-pi-ai').providers[provider]?.apiKeyEnv
  const internals = h.service as unknown as {
    oauthOwnerFor: (candidate: string) => string | null
    foreignProjections: Set<string>
  }
  const storeA = h.credentials
  const realGet = h.ctx.get.bind(h.ctx)
  const mount = (next: ReturnType<typeof fakeCredentials>): void => {
    ;(h.ctx as unknown as { get: (name: string) => unknown }).get = (name: string) =>
      name === 'credentials' ? next.raw : realGet(name)
  }
  // Store A projects the managed account, and its next ownership read is parked
  // so the remount can land while that pass is still in flight.
  storeA.records.set(GRANT_KEY, grantPayload())
  const realReadA = storeA.raw.readRecord.bind(storeA.raw)
  let releaseA: () => void = () => {}
  const releasedA = new Promise<void>(resolve => { releaseA = resolve })
  let parked = false
  storeA.raw.readRecord = async (key: string) => {
    if (key === GRANT_KEY && !parked) {
      parked = true
      await releasedA
      return structuredClone(storeA.records.get(GRANT_KEY))
    }
    return realReadA(key)
  }
  try {
    await h.service.addKey(provider, 'backup', 'sk-ant-backup')
    h.service.detachCredentials(storeA.raw)
    h.service.attachCredentials(storeA.raw)
    await eventually(() => assert.equal(parked, true))

    // Remount: store B resolves the pool values but holds no projection.
    const storeB = fakeCredentials(Object.fromEntries(storeA.refs))
    mount(storeB)
    h.service.detachCredentials(storeA.raw)
    h.service.attachCredentials(storeB.raw)
    await eventually(() => assert.equal(bound(), record.brokerRef))
    assert.equal(internals.oauthOwnerFor(provider), null)

    // Store A's read answers now, with the projection it saw in the replaced
    // store. It must not repopulate the owner the remount dropped.
    releaseA()
    await new Promise(resolve => setTimeout(resolve, 10))
    assert.equal(internals.oauthOwnerFor(provider), null, 'a late store-A read repopulated the owner')
    assert.equal(internals.foreignProjections.has(provider), false, 'a late store-A read projected a route the new store does not')
    assert.equal(bound(), record.brokerRef, 'a late store-A read moved a pool-served route')
  } finally {
    ;(h.ctx as unknown as { get: (name: string) => unknown }).get = realGet
    await h.close()
  }
})

// The same pass can fail instead of answering: a failed read means ownership is
// UNKNOWN (round 8), so a late store-A failure must not mark the new store's
// route unreadable.
test('a store-A hydration failure landing after the remount is discarded', async () => {
  const { h } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const provider = 'anthropic'
  const record = h.store.provider(provider)!
  const bound = (): unknown => h.settings.valueOf('llm-pi-ai').providers[provider]?.apiKeyEnv
  const internals = h.service as unknown as {
    oauthOwnerFor: (candidate: string) => string | null
    ownershipReadFailures: Set<string>
  }
  const storeA = h.credentials
  const realGet = h.ctx.get.bind(h.ctx)
  const mount = (next: ReturnType<typeof fakeCredentials>): void => {
    ;(h.ctx as unknown as { get: (name: string) => unknown }).get = (name: string) =>
      name === 'credentials' ? next.raw : realGet(name)
  }
  const realReadA = storeA.raw.readRecord.bind(storeA.raw)
  let releaseA: () => void = () => {}
  const releasedA = new Promise<void>(resolve => { releaseA = resolve })
  let parked = false
  storeA.raw.readRecord = async (key: string) => {
    if (key === GRANT_KEY && !parked) {
      parked = true
      await releasedA
      throw new Error('credential store unavailable')
    }
    return realReadA(key)
  }
  try {
    await h.service.addKey(provider, 'backup', 'sk-ant-backup')
    h.service.detachCredentials(storeA.raw)
    h.service.attachCredentials(storeA.raw)
    await eventually(() => assert.equal(parked, true))

    const storeB = fakeCredentials(Object.fromEntries(storeA.refs))
    mount(storeB)
    h.service.detachCredentials(storeA.raw)
    h.service.attachCredentials(storeB.raw)
    await eventually(() => assert.equal(bound(), record.brokerRef))
    assert.equal(internals.ownershipReadFailures.has(provider), false)

    // A's failure lands against the store it started on: the new store's
    // successful read stands, and ownership stays known.
    releaseA()
    await new Promise(resolve => setTimeout(resolve, 10))
    assert.equal(internals.ownershipReadFailures.has(provider), false, 'a late store-A failure marked the new store unread')
    await eventually(() => assert.equal(bound(), record.brokerRef))
  } finally {
    ;(h.ctx as unknown as { get: (name: string) => unknown }).get = realGet
    await h.close()
  }
})

// ── PR #26 review round 25 ──────────────────────────────────────────────────

// Advisor: the round-24 gate only saw the entry snapshot. `mutateSettings`
// re-reads the settings descriptor before its write, so an ownership failure
// recorded in that stretch (a concurrent path's failed projection read) still
// persisted the broker reference. The bind gate is closed again at the last
// point before `settings.mutate`; the unbind direction stays allowed.
test('a bind whose ownership turns unknown before the settings write is not written', async () => {
  const h = await harness()
  const provider = 'zai-coding-cn'
  try {
    await h.service.adoptProvider(provider)
    const record = h.store.provider(provider)!
    const bound = (): unknown => h.settings.valueOf('llm-pi-ai').providers[provider].apiKeyEnv
    // The startup-repair shape: the pooled route's profile is unbound, so this
    // call is the bind direction.
    delete h.settings.valueOf('llm-pi-ai').providers[provider].apiKeyEnv
    const internals = h.service as unknown as {
      syncBrokerBinding: (candidate: string, options?: Record<string, unknown>) => Promise<boolean>
      projectionOwnershipKnown: (candidate: string) => boolean
      ownershipReadFailures: Set<string>
    }
    assert.equal(internals.projectionOwnershipKnown(provider), true, 'the route was unattributed before the write')
    const revision = (): number =>
      h.settings.namespaces.find((entry: { ns: string }) => entry.ns === 'llm-pi-ai').revision

    // First describe: the entry snapshot, which still answers "known". Second:
    // the descriptor re-read inside mutateSettings — the race records a failed
    // projection read there, so only a check after that read can see it.
    const realDescribe = h.settings.describe.bind(h.settings)
    let describes = 0
    h.settings.describe = () => {
      describes += 1
      if (describes === 2) internals.ownershipReadFailures.add(provider)
      return realDescribe()
    }
    const before = revision()
    let written: boolean
    try {
      written = await internals.syncBrokerBinding(provider)
    } finally {
      h.settings.describe = realDescribe
    }

    assert.equal(written, false, 'the bind reported a shape it never wrote')
    assert.equal(bound(), undefined, 'the broker was bound after ownership turned unknown mid-write')
    assert.equal(internals.projectionOwnershipKnown(provider), false, 'the race recorded no ownership failure')
    assert.equal(revision(), before, 'the settings document was mutated')

    // The unbind direction stays allowed: a bound profile the pool no longer
    // serves is released even while ownership is unknown.
    h.settings.valueOf('llm-pi-ai').providers[provider].apiKeyEnv = record.brokerRef
    for (const key of record.keys) if (key.kind === 'api-key') key.valueMissing = true
    assert.equal(await internals.syncBrokerBinding(provider), true)
    assert.equal(bound(), undefined, 'the unbind direction was gated by unknown ownership')
    assert.equal(internals.projectionOwnershipKnown(provider), false, 'the ownership failure was cleared')
  } finally {
    await h.close()
  }
})

// ── PR #26 review round 29 ──────────────────────────────────────────────────

// Codex P1: `close()` drained every provider's grant chain, and one chain body
// carries the row test's own provider request. An adapter that ignores the
// abort keeps that request pending after the watchdog restored and fenced the
// borrowed credential, so the chain never settled and shutdown hung on it
// forever. The drain is now bounded: past the deadline the pending chain is
// abandoned, one warning is logged, and the store still closes.
test('close resolves under the drain bound while a test request never settles', { timeout: 10_000 }, async () => {
  const { h, first } = await harnessWithTwoProjectedAccounts()
  let releaseTest: (() => void) | undefined
  let testRun: Promise<KeyTestResult> | undefined
  try {
    const testGate = new Promise<void>(resolve => { releaseTest = resolve })
    let testEntered!: () => void
    const entered = new Promise<void>(resolve => { testEntered = resolve })
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      if (options.maxTokens === 1) {
        testEntered()
        // The adapter ignores the abort the test timeout raised: this request
        // never settles, so the chain it runs in never settles either.
        await testGate
      }
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)
    ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 30
    ;(h.service as unknown as { grantDrainDeadlineMs: number }).grantDrainDeadlineMs = 50
    const logged: string[] = []
    ;(h.ctx.logger as { warn: (message: string) => void }).warn = message => {
      logged.push(message)
    }

    testRun = h.service.testKey('anthropic', first.rowId)
    await entered
    let settled = false
    void testRun.then(() => { settled = true }, () => { settled = true })

    let expired: ReturnType<typeof setTimeout> | undefined
    const closed = await Promise.race([
      h.service.close().then(() => true),
      new Promise<boolean>(resolve => {
        expired = setTimeout(() => resolve(false), 1_000)
      }),
    ])
    clearTimeout(expired)

    assert.equal(closed, true, 'close() waited for a grant chain whose request never settles')
    // The chain really was pending: the regression proves nothing if the
    // request had settled on its own.
    assert.equal(settled, false, 'the parked request settled before the drain expired')
    assert.equal(
      logged.filter(message => /grant reconciliation/.test(message)).length,
      1,
      `expected exactly one drain warning, got: ${logged.join(' | ')}`,
    )
  } finally {
    releaseTest?.()
    await testRun?.catch(() => undefined)
    await h.close()
  }
})

// ── PR #26 review round 30 ──────────────────────────────────────────────────

// Round 29 stopped shutdown from waiting on an abandoned grant chain, but the
// chain still runs to completion afterwards: its row-test cleanup restores the
// borrowed projection and re-syncs the route binding, which used to write a
// credential record and the settings document into a manager that had already
// closed. Persistence is now refused as soon as shutdown started, so the
// resumed chain leaves every store untouched and rejects nothing.
test('a grant chain that resumes after close writes nothing', { timeout: 10_000 }, async () => {
  const { h, first } = await harnessWithTwoProjectedAccounts()
  let releaseTest: (() => void) | undefined
  let testRun: Promise<KeyTestResult> | undefined
  const rejections: unknown[] = []
  const onRejection = (reason: unknown): void => { rejections.push(reason) }
  process.on('unhandledRejection', onRejection)
  try {
    const testGate = new Promise<void>(resolve => { releaseTest = resolve })
    let testEntered!: () => void
    const entered = new Promise<void>(resolve => { testEntered = resolve })
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      if (options.maxTokens === 1) {
        testEntered()
        // The adapter ignores the abort the test timeout raised: this request
        // only settles once the test releases it, after close() returned.
        await testGate
      }
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)
    // No watchdog abandonment: the window is still unowned when the chain
    // resumes, so its own cleanup is the one that would write after close.
    ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 2_000
    ;(h.service as unknown as { grantDrainDeadlineMs: number }).grantDrainDeadlineMs = 50
    ;(h.ctx.logger as { warn: (message: string) => void }).warn = () => {}

    // Count only the persistence calls that happen after close().
    const raw = h.credentials.raw as {
      modifyRecord: (...args: any[]) => Promise<unknown>
      deleteRecord: (...args: any[]) => Promise<void>
    }
    const writes = { modify: 0, delete: 0 }
    let counting = false
    const modifyRecord = raw.modifyRecord.bind(raw)
    raw.modifyRecord = async (...args: any[]) => {
      if (counting) writes.modify += 1
      return await modifyRecord(...args)
    }
    const deleteRecord = raw.deleteRecord.bind(raw)
    raw.deleteRecord = async (...args: any[]) => {
      if (counting) writes.delete += 1
      return await deleteRecord(...args)
    }

    testRun = h.service.testKey('anthropic', first.rowId)
    await entered

    let expired: ReturnType<typeof setTimeout> | undefined
    const closed = await Promise.race([
      h.service.close().then(() => true),
      new Promise<boolean>(resolve => {
        expired = setTimeout(() => resolve(false), 1_000)
      }),
    ])
    clearTimeout(expired)
    assert.equal(closed, true, 'close() waited for a grant chain whose request never settles')

    // What close() left behind is the baseline the resumed chain may not move.
    const namespace = h.settings.namespaces.find((entry: any) => entry.ns === 'llm-pi-ai')
    const revision = namespace.revision
    const records = JSON.stringify([...h.credentials.records])
    const state = JSON.stringify(h.store.state)
    const file = await readFile(h.store.file, 'utf8')
    counting = true

    releaseTest?.()
    await testRun
    // The abandoned window's settlement retries run off the test promise.
    await new Promise<void>(resolve => { setTimeout(resolve, 50) })

    assert.deepEqual(rejections, [], 'the abandoned chain rejected after close()')
    assert.equal(writes.modify + writes.delete, 0, 'a credential record was written after close()')
    assert.equal(JSON.stringify([...h.credentials.records]), records, 'a credential record changed after close()')
    assert.equal(namespace.revision, revision, 'the settings document was mutated after close()')
    assert.equal(JSON.stringify(h.store.state), state, 'the provider state was mutated after close()')
    assert.equal(await readFile(h.store.file, 'utf8'), file, 'the state document was rewritten after close()')
  } finally {
    process.off('unhandledRejection', onRejection)
    releaseTest?.()
    await testRun?.catch(() => undefined)
    await h.close()
  }
})

// ── PR #26 review round 32 ──────────────────────────────────────────────────

// Round 32 (Codex P1, must-fix): `reconcileGrantRecord` awaited its projection
// read without the credential-store epoch, so an echo of the store a remount
// replaced could land against the new backend. Its "no projection" answer
// erased the foreign classification the new store's own read had established
// and rebound the profile to the key pool over that store's native grant.
test("an old store's echo cannot change the new store's ownership or binding", async () => {
  const { h } = await harnessWithSeededAccount({ accountId: 'acc-9', email: 'dev@example.com' })
  const provider = 'anthropic'
  const record = h.store.provider(provider)!
  const bound = (): unknown => h.settings.valueOf('llm-pi-ai').providers[provider]?.apiKeyEnv
  const internals = h.service as unknown as {
    oauthOwnerFor: (candidate: string) => string | null
    foreignProjections: Set<string>
  }
  const storeA = h.credentials
  const realGet = h.ctx.get.bind(h.ctx)
  const mount = (next: ReturnType<typeof fakeCredentials>): void => {
    ;(h.ctx as unknown as { get: (name: string) => unknown }).get = (name: string) =>
      name === 'credentials' ? next.raw : realGet(name)
  }
  const realReadA = storeA.raw.readRecord.bind(storeA.raw)
  let releaseA: () => void = () => {}
  const releasedA = new Promise<void>(resolve => { releaseA = resolve })
  let parked = false
  storeA.raw.readRecord = async (key: string) => {
    if (key === GRANT_KEY && !parked) {
      parked = true
      await releasedA
    }
    return realReadA(key)
  }
  try {
    await h.service.addKey(provider, 'backup', 'sk-ant-backup')
    await eventually(() => assert.equal(bound(), record.brokerRef))
    // The echo arrives on store A and parks in its record read. Store A holds
    // no projection, so its answer will be "removed".
    h.emitEvent('credentials/record-updated', GRANT_KEY)
    await eventually(() => assert.equal(parked, true))

    // Remount: store B holds a grant this pool does not own (another account),
    // so its route serves natively and must stay unbound.
    const storeB = fakeCredentials(Object.fromEntries(storeA.refs))
    storeB.records.set(GRANT_KEY, grantPayload({ refresh: 'rt-foreign', accountId: 'acc-other', email: 'other@example.com' }))
    mount(storeB)
    h.service.detachCredentials(storeA.raw)
    h.service.attachCredentials(storeB.raw)
    await eventually(() => assert.equal(internals.foreignProjections.has(provider), true))
    await eventually(() => assert.equal(internals.oauthOwnerFor(provider), null))
    await eventually(() => assert.equal(bound(), undefined))

    // Store A's answer lands now, against a store the manager no longer reads:
    // it decides nothing.
    releaseA()
    await new Promise(resolve => setTimeout(resolve, 20))
    assert.equal(internals.foreignProjections.has(provider), true, "an old store's echo erased the new store's foreign classification")
    assert.equal(internals.oauthOwnerFor(provider), null, "an old store's echo claimed ownership of the new store")
    assert.equal(bound(), undefined, "an old store's echo bound the broker over the new store's native grant")
  } finally {
    ;(h.ctx as unknown as { get: (name: string) => unknown }).get = realGet
    storeA.raw.readRecord = realReadA
    releaseA()
    await h.close()
  }
})

// Round 32 (Codex P1, must-fix): the late reconcile an abandoned window's
// cleanup starts ran under its own deadline and checked the attempt only after
// returning. A phase that overran its deadline, was superseded by the next
// attempt (which released the provider) and resumed after a NEW test borrowed
// the same account, wrote its old `previous` projection over that newer
// window's borrow. The attempt fence now covers the phase, its restore and the
// binding sync, checked at every write decision.
test('a superseded late reconcile writes nothing after a newer window borrows the account', { timeout: 15_000 }, async () => {
  const { h, first } = await harnessWithTwoProjectedAccounts()
  const provider = 'anthropic'
  const realModify = h.credentials.raw.modifyRecord.bind(h.credentials.raw)
  const realRead = h.credentials.raw.readRecord.bind(h.credentials.raw)
  const internals = h.service as unknown as {
    scheduleGrantReconciliation: <T>(candidate: string, body: () => Promise<T>) => Promise<T>
    cleaningTests: Set<string>
  }
  const realSchedule = internals.scheduleGrantReconciliation.bind(h.service)
  let inChain = false
  let releaseFirst!: () => void
  const firstGate = new Promise<void>(resolve => { releaseFirst = resolve })
  let releaseSecond!: () => void
  const secondGate = new Promise<void>(resolve => { releaseSecond = resolve })
  let firstEntered!: () => void
  const firstEnteredGate = new Promise<void>(resolve => { firstEntered = resolve })
  let secondEntered!: () => void
  const secondEnteredGate = new Promise<void>(resolve => { secondEntered = resolve })
  let releaseCleanup!: () => void
  const cleanupGate = new Promise<void>(resolve => { releaseCleanup = resolve })
  let cleanupParked!: () => void
  const cleanupParkedGate = new Promise<void>(resolve => { cleanupParked = resolve })
  let releaseLate!: () => void
  const lateGate = new Promise<void>(resolve => { releaseLate = resolve })
  let lateParked!: () => void
  const lateParkedGate = new Promise<void>(resolve => { lateParked = resolve })
  let parkLateRead = false
  let cleanupParkedOnce = false
  let testRequests = 0
  try {
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      if (options.maxTokens === 1) {
        testRequests += 1
        if (testRequests === 1) {
          firstEntered()
          await firstGate
        } else {
          secondEntered()
          await secondGate
        }
      }
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)
    internals.scheduleGrantReconciliation = <T>(candidate: string, body: () => Promise<T>): Promise<T> =>
      realSchedule(candidate, async () => {
        inChain = true
        try {
          return await body()
        } finally {
          inChain = false
        }
      })
    ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 30
    ;(h.service as unknown as { testCleanupDeadlineMs: number }).testCleanupDeadlineMs = 200
    ;(h.ctx.logger as { warn: (message: string) => void }).warn = () => {}

    // Attempt 1's restore write is parked briefly, so the settlement lands while
    // the cleanup is still running (the round-28 ordering): that is what makes
    // the cleanup own the late write. Its own late reconcile write is parked for
    // good once the cleanup resumes, so the phase overruns its deadline.
    // The late phase's own read is the one parked: a read made INSIDE the
    // provider's grant chain (a rotation echo) is passed through, or the newer
    // window's borrow would be queued behind it forever.
    h.credentials.raw.readRecord = async (key: string) => {
      if (key === GRANT_KEY && parkLateRead && !inChain) {
        parkLateRead = false
        lateParked()
        await lateGate
      }
      return realRead(key)
    }
    h.credentials.raw.modifyRecord = async (key: string, mutate: any) => {
      const result = await realModify(key, mutate)
      if (key === GRANT_KEY && internals.cleaningTests.has(provider) && !cleanupParkedOnce) {
        cleanupParkedOnce = true
        cleanupParked()
        await cleanupGate
      }
      return result
    }

    const firstRun = h.service.testKey(provider, first.rowId)
    await firstEnteredGate
    // The watchdog abandoned the window; its cleanup put the user's projection
    // (`rt-second`) back and now parks inside that restore.
    await cleanupParkedGate
    // The wedged request settles while the cleanup runs: the settlement asks the
    // cleanup to reconcile the late write, and the test returns.
    releaseFirst()
    const firstResult = await firstRun
    assert.equal(firstResult.ok, false)
    assert.match(String(firstResult.error), /abandoned/)
    // The cleanup continues, starts the late reconcile, and that phase's write is
    // parked here — past its deadline, so it is superseded and gives up.
    parkLateRead = true
    releaseCleanup()
    await lateParkedGate
    await new Promise(resolve => setTimeout(resolve, 300))
    assert.equal(liveProjectionRefresh(h), 'rt-second', 'attempt 1 did not restore the user projection')

    // A new test attempt recovers the fenced provider (attempt 2), releases it
    // and then borrows the same account again. Its own request is held for the
    // rest of this test, so it must not run under the short isolation bound.
    ;(h.service as unknown as { isolationWaitMs: number }).isolationWaitMs = 5_000
    const secondRun = h.service.testKey(provider, first.rowId)
    await secondEnteredGate
    await eventually(() => assert.equal(liveProjectionRefresh(h), 'rt-first'))

    // The superseded late phase resumes now: it must leave the newer window's
    // borrow alone.
    releaseLate()
    await new Promise(resolve => setTimeout(resolve, 50))
    assert.equal(
      liveProjectionRefresh(h),
      'rt-first',
      "a superseded late reconcile wrote its old previous projection over the newer test window's borrow",
    )

    releaseSecond()
    const secondResult = await secondRun
    assert.equal(secondResult.ok, true)
    await eventually(() => assert.equal(liveProjectionRefresh(h), 'rt-second'))
  } finally {
    internals.scheduleGrantReconciliation = realSchedule
    h.credentials.raw.modifyRecord = realModify
    h.credentials.raw.readRecord = realRead
    releaseFirst?.()
    releaseSecond?.()
    releaseCleanup?.()
    releaseLate?.()
    await h.close()
  }
})

// Round 32 (advisor on round 31 item 2): the corrective pass was a single
// retry, so a serving source that changed AGAIN while that write settled left
// the profile on the source it no longer justified. The correction is now a
// bounded retry chain: every settled write re-derives the serving source and
// writes only what the newest one justifies.
test('a serving-source flip during the corrective write is chased to the final source', async () => {
  const h = await harness()
  const provider = 'anthropic'
  try {
    await h.service.adoptProvider(provider)
    await h.service.addKey(provider, 'pool', 'sk-ant-pool')
    const record = h.store.provider(provider)!
    const bound = (): unknown => h.settings.valueOf('llm-pi-ai').providers[provider].apiKeyEnv
    const internals = h.service as unknown as {
      syncBrokerBinding: (candidate: string, options?: Record<string, unknown>) => Promise<boolean>
      foreignProjections: Set<string>
    }
    // Bound, but the serving source is a foreign projection: this call is the
    // unbind direction.
    h.settings.valueOf('llm-pi-ai').providers[provider].apiKeyEnv = record.brokerRef
    internals.foreignProjections.add(provider)

    // The serving source flips while each write settles: the unbind lands and
    // the pool starts serving; the corrective bind lands and a foreign
    // projection takes the route again. Only a bounded retry ends on the value
    // the FINAL source justifies.
    const realMutate = h.settings.mutate.bind(h.settings)
    let writes = 0
    h.settings.mutate = async (ns: string, ops: any[], revision?: number) => {
      await realMutate(ns, ops, revision)
      writes += 1
      if (writes === 1) internals.foreignProjections.delete(provider)
      if (writes === 2) internals.foreignProjections.add(provider)
    }
    try {
      assert.equal(await internals.syncBrokerBinding(provider), true)
    } finally {
      h.settings.mutate = realMutate
    }
    assert.equal(writes, 3, 'the corrective write was not re-derived after the serving source changed again')
    assert.equal(bound(), undefined, 'the profile kept a binding the final serving source does not justify')
    assert.equal(internals.foreignProjections.has(provider), true)
  } finally {
    await h.close()
  }
})

// ── PR #26 review round 33 ──────────────────────────────────────────────────

// Codex P1: `close()` set `closing` first, and that guard is exactly what makes
// `cleanupTestWindow` refuse — so the only identity-checked restoration never
// ran for a test whose request ignores the abort. The tested account stayed
// projected (and the binding the borrow released stayed released) after
// unload, and the next startup served it. Shutdown now puts every outstanding
// borrow back before it stops accepting writes.
test('close restores the projection and binding a borrowed test left behind', { timeout: 10_000 }, async () => {
  const h = await harness()
  let releaseTest: (() => void) | undefined
  let testRun: Promise<KeyTestResult> | undefined
  try {
    h.settings.valueOf('llm-pi-ai').providers['anthropic'] = { models: [{ id: 'claude-test-model' }] }
    await h.service.adoptProvider('anthropic')
    const record = h.store.provider('anthropic')!
    const account = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-only', email: 'only@example.com', refresh: 'rt-only' })
    // The pre-test state: the pool serves the route, nothing is projected.
    assert.equal(h.credentials.records.has(GRANT_KEY), false)
    assert.equal(h.settings.valueOf('llm-pi-ai').providers['anthropic'].apiKeyEnv, record.brokerRef)
    const gate = new Promise<void>(resolve => { releaseTest = resolve })
    let entered!: () => void
    const enteredGate = new Promise<void>(resolve => { entered = resolve })
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      if (options.maxTokens === 1) {
        entered()
        // The adapter ignores the abort the test timeout raised: this request
        // never settles on its own.
        await gate
      }
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)
    ;(h.service as unknown as { grantDrainDeadlineMs: number }).grantDrainDeadlineMs = 50
    ;(h.ctx.logger as { warn: (message: string) => void }).warn = () => {}

    testRun = h.service.testKey('anthropic', account.rowId)
    await enteredGate
    // The borrow landed: the tested account is projected and the binding the
    // route had (the pool) was released for the window.
    assert.equal(liveProjectionRefresh(h), 'rt-only')
    assert.equal(h.settings.valueOf('llm-pi-ai').providers['anthropic'].apiKeyEnv, undefined)

    await h.service.close()

    // Shutdown put the pre-test state back: no projection, and the binding
    // named the source that serves the route again.
    assert.equal(h.credentials.records.has(GRANT_KEY), false, 'the tested account stayed projected after close')
    assert.equal(
      h.settings.valueOf('llm-pi-ai').providers['anthropic'].apiKeyEnv,
      record.brokerRef,
      'the restored binding does not name the restored serving source',
    )
  } finally {
    releaseTest?.()
    await testRun?.catch(() => undefined)
    await h.close()
  }
})

// Codex P1 (round 34): round 33 restored the outstanding borrows before
// `closing` went up, but `closing` was still the only marker a test read — so a
// test arriving while that restoration ran was accepted, borrowed a second
// projection and escaped the pre-close restore. Shutdown now marks its entry
// before the restoration, and that marker refuses a test outright.
test('a test started while close restores the outstanding borrows is refused', { timeout: 10_000 }, async () => {
  const h = await harness()
  let releaseTest: (() => void) | undefined
  let testRun: Promise<KeyTestResult> | undefined
  let releaseRestore: (() => void) | undefined
  try {
    h.settings.valueOf('llm-pi-ai').providers['anthropic'] = { models: [{ id: 'claude-test-model' }] }
    await h.service.adoptProvider('anthropic')
    const anthropic = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-anthropic', email: 'a@example.com', refresh: 'rt-anthropic' })
    const anthropicBrokerRef = h.store.provider('anthropic')!.brokerRef
    // A second route that is still pool-served: its OAuth row test would borrow.
    await h.service.adoptProvider('zai-coding-cn')
    const zaiProfile = (): Record<string, unknown> => h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn']
    zaiProfile().models = [{ id: 'glm-test-model' }]
    const zai = seedOAuthAccount(h, 'zai-coding-cn', { accountId: 'acc-zai', email: 'z@example.com', refresh: 'rt-zai' })
    const zaiGrantKey = 'llm-pi-ai/zai-coding-cn'
    const zaiBrokerRef = h.store.provider('zai-coding-cn')!.brokerRef
    assert.equal(h.credentials.records.has(zaiGrantKey), false)
    assert.equal(zaiProfile().apiKeyEnv, zaiBrokerRef)

    const gate = new Promise<void>(resolve => { releaseTest = resolve })
    let entered!: () => void
    const enteredGate = new Promise<void>(resolve => { entered = resolve })
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      if (options.maxTokens === 1) {
        entered()
        // The adapter ignores the abort the test timeout raised: this request
        // never settles, so its borrow outlives it.
        await gate
      }
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)
    ;(h.service as unknown as { grantDrainDeadlineMs: number }).grantDrainDeadlineMs = 50
    ;(h.ctx.logger as { warn: (message: string) => void }).warn = () => {}

    testRun = h.service.testKey('anthropic', anthropic.rowId)
    await enteredGate
    // The borrow landed: the tested account is projected.
    assert.equal(liveProjectionRefresh(h), 'rt-anthropic')

    // Park the pre-close restoration, so the test below arrives exactly while
    // `close()` is putting the outstanding borrows back.
    const internals = h.service as unknown as { restoreBorrowedWindows: () => Promise<void> }
    const restore = internals.restoreBorrowedWindows.bind(h.service)
    let enteredRestore!: () => void
    const restoreGate = new Promise<void>(resolve => { enteredRestore = resolve })
    const parked = new Promise<void>(resolve => { releaseRestore = resolve })
    internals.restoreBorrowedWindows = async () => {
      enteredRestore()
      await parked
      return restore()
    }
    const closing = h.service.close()
    await restoreGate

    const refused = await Promise.race([
      h.service.testKey('zai-coding-cn', zai.rowId),
      new Promise<KeyTestResult>((_resolve, reject) => {
        const timer = setTimeout(() => reject(new Error('the test was not refused at shutdown entry')), 1500)
        timer.unref?.()
      }),
    ])
    assert.equal(refused.ok, false)
    assert.match(refused.error ?? '', /shutting down/i)
    // No borrow, no binding release: both writes would outlive the restoration.
    assert.equal(h.credentials.records.has(zaiGrantKey), false, 'the refused test projected its borrow anyway')
    assert.equal(zaiProfile().apiKeyEnv, zaiBrokerRef, 'the refused test released the binding anyway')

    releaseRestore!()
    await closing
    // The pre-close restoration still ran and put the first test's borrow back.
    assert.equal(h.credentials.records.has(GRANT_KEY), false, 'close skipped the pre-close restoration')
    assert.equal(
      h.settings.valueOf('llm-pi-ai').providers['anthropic'].apiKeyEnv,
      anthropicBrokerRef,
      'the pre-close restoration did not put the binding back',
    )
  } finally {
    releaseRestore?.()
    releaseTest?.()
    await testRun?.catch(() => undefined)
    await h.close()
  }
})

// ── PR #26 review round 35 ──────────────────────────────────────────────────

// Codex P1 (round 35): `reconcileGrantRecord` checked the shutdown state at its
// entry only. The drain abandons a chain that parked on a record read, and the
// continuation then wrote the rotated grant record back and committed it into a
// manager that had already closed. Every await re-checks the state now, and the
// writes that follow it are refused once shutdown started.
test('a grant reconcile parked across close writes nothing', { timeout: 10_000 }, async () => {
  const { h } = await harnessWithTwoProjectedAccounts()
  const rejections: unknown[] = []
  const onRejection = (reason: unknown): void => { rejections.push(reason) }
  process.on('unhandledRejection', onRejection)
  const raw = h.credentials.raw
  const realRead = raw.readRecord.bind(raw)
  const realModify = raw.modifyRecord.bind(raw)
  const realDelete = raw.deleteRecord.bind(raw)
  let releaseRead: (() => void) | undefined
  const readGate = new Promise<void>(resolve => { releaseRead = resolve })
  let parked = false
  let counting = false
  const writes = { modify: 0, delete: 0 }
  raw.modifyRecord = async (...args: any[]) => {
    if (counting) writes.modify += 1
    return await realModify(...args)
  }
  raw.deleteRecord = async (...args: any[]) => {
    if (counting) writes.delete += 1
    return await realDelete(...args)
  }
  raw.readRecord = async (key: string) => {
    if (key === GRANT_KEY && !parked) {
      parked = true
      await readGate
    }
    return realRead(key)
  }
  ;(h.service as unknown as { grantDrainDeadlineMs: number }).grantDrainDeadlineMs = 50
  ;(h.ctx.logger as { warn: (message: string) => void }).warn = () => {}
  try {
    // The echo for the live projection parks the reconciler in its read; the
    // record it will answer with names the tested row, so the continuation
    // would write the rotated generation back.
    h.emitEvent('credentials/record-updated', GRANT_KEY)
    await eventually(() => assert.equal(parked, true))

    await h.service.close()

    // What close() left behind is the baseline the resumed chain may not move.
    const namespace = h.settings.namespaces.find((entry: any) => entry.ns === 'llm-pi-ai')
    const revision = namespace.revision
    const records = JSON.stringify([...h.credentials.records])
    const state = JSON.stringify(h.store.state)
    const file = await readFile(h.store.file, 'utf8')
    counting = true

    releaseRead?.()
    await new Promise<void>(resolve => { setTimeout(resolve, 50) })

    assert.deepEqual(rejections, [], 'the abandoned reconcile rejected after close()')
    assert.equal(writes.modify + writes.delete, 0, 'a credential record was written after close()')
    assert.equal(JSON.stringify([...h.credentials.records]), records, 'a credential record changed after close()')
    assert.equal(namespace.revision, revision, 'the settings document was mutated after close()')
    assert.equal(JSON.stringify(h.store.state), state, 'the provider state was mutated after close()')
    assert.equal(await readFile(h.store.file, 'utf8'), file, 'the state document was rewritten after close()')
  } finally {
    process.off('unhandledRejection', onRejection)
    releaseRead?.()
    await h.close()
  }
})

// Codex P1 (round 35): `cleanupTestWindow` checked the shutdown state before its
// first await only. A cleanup that parked in the projection re-read resumed
// after `close()` and ran its compare-by-payload write, its removal and the
// binding sync against a closed manager. The wait and every write decision now
// re-check the state at the point of writing.
test('a test cleanup parked across close writes nothing', { timeout: 10_000 }, async () => {
  const h = await harness()
  let releaseTest: (() => void) | undefined
  let testRun: Promise<KeyTestResult> | undefined
  const rejections: unknown[] = []
  const onRejection = (reason: unknown): void => { rejections.push(reason) }
  process.on('unhandledRejection', onRejection)
  const raw = h.credentials.raw
  const realRead = raw.readRecord.bind(raw)
  const realModify = raw.modifyRecord.bind(raw)
  const realDelete = raw.deleteRecord.bind(raw)
  let releaseRead: (() => void) | undefined
  const readGate = new Promise<void>(resolve => { releaseRead = resolve })
  let armed = false
  let parked = false
  let counting = false
  const writes = { modify: 0, delete: 0 }
  raw.modifyRecord = async (...args: any[]) => {
    if (counting) writes.modify += 1
    return await realModify(...args)
  }
  raw.deleteRecord = async (...args: any[]) => {
    if (counting) writes.delete += 1
    return await realDelete(...args)
  }
  raw.readRecord = async (key: string) => {
    if (armed && key === GRANT_KEY && !parked) {
      parked = true
      await readGate
    }
    return realRead(key)
  }
  try {
    h.settings.valueOf('llm-pi-ai').providers['anthropic'] = { models: [{ id: 'claude-test-model' }] }
    await h.service.adoptProvider('anthropic')
    const account = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-only', email: 'only@example.com', refresh: 'rt-only' })
    const gate = new Promise<void>(resolve => { releaseTest = resolve })
    let entered!: () => void
    const enteredGate = new Promise<void>(resolve => { entered = resolve })
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      entered()
      // The request only ends once the test releases it, so the cleanup that
      // follows it is the phase this case parks.
      await gate
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)
    ;(h.service as unknown as { grantDrainDeadlineMs: number }).grantDrainDeadlineMs = 50
    ;(h.ctx.logger as { warn: (message: string) => void }).warn = () => {}

    testRun = h.service.testKey('anthropic', account.rowId)
    await enteredGate
    // The borrow landed: the tested account is projected (the pre-test state
    // had no projection at all).
    assert.equal(liveProjectionRefresh(h), 'rt-only')

    // Only the cleanup's own re-read parks from here on: everything before it
    // (the borrow, the request) has already read its records.
    armed = true
    releaseTest!()
    await eventually(() => assert.equal(parked, true))

    await h.service.close()

    // What close() left behind is the baseline the resumed cleanup may not move.
    const namespace = h.settings.namespaces.find((entry: any) => entry.ns === 'llm-pi-ai')
    const revision = namespace.revision
    const records = JSON.stringify([...h.credentials.records])
    const state = JSON.stringify(h.store.state)
    const file = await readFile(h.store.file, 'utf8')
    counting = true

    releaseRead!()
    await testRun
    // The abandoned window's settlement retries run off the test promise.
    await new Promise<void>(resolve => { setTimeout(resolve, 50) })

    assert.deepEqual(rejections, [], 'the abandoned cleanup rejected after close()')
    assert.equal(writes.modify + writes.delete, 0, 'a credential record was written after close()')
    assert.equal(JSON.stringify([...h.credentials.records]), records, 'a credential record changed after close()')
    assert.equal(namespace.revision, revision, 'the settings document was mutated after close()')
    assert.equal(JSON.stringify(h.store.state), state, 'the provider state was mutated after close()')
    assert.equal(await readFile(h.store.file, 'utf8'), file, 'the state document was rewritten after close()')
  } finally {
    process.off('unhandledRejection', onRejection)
    releaseRead?.()
    releaseTest?.()
    await testRun?.catch(() => undefined)
    await h.close()
  }
})

// ── PR #26 review round 36 ──────────────────────────────────────────────────

// Round 35 refused the cleanup's writes once `closing` was up, but
// `restoreProjection` still read only that flag. `close()` runs its pre-close
// restoration with `shutdownRequested` up and `closing` down, so a cleanup that
// parked in the restore's record re-read resumed inside that window and ran its
// compare-by-payload write and its removal. The restoration now carries a
// module-private capability, and every other writer — this parked continuation
// included — is refused from the moment shutdown starts.
test('a stale continuation cannot write during the pre-close restoration', { timeout: 10_000 }, async () => {
  const h = await harness()
  let releaseTest: (() => void) | undefined
  let testRun: Promise<KeyTestResult> | undefined
  let releaseRestore: (() => void) | undefined
  const rejections: unknown[] = []
  const onRejection = (reason: unknown): void => { rejections.push(reason) }
  process.on('unhandledRejection', onRejection)
  const raw = h.credentials.raw
  const realModify = raw.modifyRecord.bind(raw)
  const realDelete = raw.deleteRecord.bind(raw)
  let counting = false
  const writes = { modify: 0, delete: 0 }
  raw.modifyRecord = async (...args: any[]) => {
    if (counting) writes.modify += 1
    return await realModify(...args)
  }
  raw.deleteRecord = async (...args: any[]) => {
    if (counting) writes.delete += 1
    return await realDelete(...args)
  }
  type WindowInternals = {
    facts?: { records: any; key: string; previous: unknown; borrowed: unknown }
    row: unknown
  }
  const internals = h.service as unknown as {
    restoreBorrowedWindows: () => Promise<void>
    restoreProjection: (...args: any[]) => Promise<string | undefined>
    testWindows: Map<string, WindowInternals>
  }
  try {
    h.settings.valueOf('llm-pi-ai').providers['anthropic'] = { models: [{ id: 'claude-test-model' }] }
    await h.service.adoptProvider('anthropic')
    const record = h.store.provider('anthropic')!
    const account = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-only', email: 'only@example.com', refresh: 'rt-only' })
    // The pre-test state: the pool serves the route, nothing is projected.
    assert.equal(h.credentials.records.has(GRANT_KEY), false)
    const gate = new Promise<void>(resolve => { releaseTest = resolve })
    let entered!: () => void
    const enteredGate = new Promise<void>(resolve => { entered = resolve })
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      entered()
      // The adapter ignores the abort the test timeout raised: this request
      // never settles, so its window is still outstanding at shutdown.
      await gate
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)
    ;(h.service as unknown as { grantDrainDeadlineMs: number }).grantDrainDeadlineMs = 50
    ;(h.ctx.logger as { warn: (message: string) => void }).warn = () => {}

    testRun = h.service.testKey('anthropic', account.rowId)
    await enteredGate
    // The borrow landed: the tested account is projected (the pre-test state
    // had no projection at all).
    assert.equal(liveProjectionRefresh(h), 'rt-only')

    // Park the pre-close restoration and start shutdown: `shutdownRequested` is
    // up from `close()`'s entry, `closing` only after the restoration returns.
    const restore = internals.restoreBorrowedWindows.bind(h.service)
    let enteredRestore!: () => void
    const restoreGate = new Promise<void>(resolve => { enteredRestore = resolve })
    const restoreParked = new Promise<void>(resolve => { releaseRestore = resolve })
    internals.restoreBorrowedWindows = async () => {
      enteredRestore()
      await restoreParked
      return restore()
    }
    const closing = h.service.close()
    await enteredRestore

    // The window is still outstanding, so the borrow is what the store holds.
    const window = internals.testWindows.get('anthropic')!
    const facts = window.facts!
    const records = JSON.stringify([...h.credentials.records])
    counting = true
    const stale = await internals.restoreProjection(facts.records, 'anthropic', window.row, facts.key, facts.previous, facts.borrowed)
    counting = false

    assert.deepEqual(rejections, [], 'the parked continuation rejected inside the window')
    assert.equal(writes.modify + writes.delete, 0, 'a stale continuation wrote a credential record inside the pre-close window')
    assert.equal(JSON.stringify([...h.credentials.records]), records, 'a stale continuation changed a credential record inside the pre-close window')
    assert.match(String(stale), /shutting down/i)

    // The authorized restoration still finishes the job.
    releaseRestore!()
    await closing
    assert.equal(h.credentials.records.has(GRANT_KEY), false, 'the pre-close restoration did not put the borrow back')
    assert.equal(
      h.settings.valueOf('llm-pi-ai').providers['anthropic'].apiKeyEnv,
      record.brokerRef,
      'the pre-close restoration did not put the binding back',
    )
  } finally {
    process.off('unhandledRejection', onRejection)
    releaseRestore?.()
    releaseTest?.()
    await testRun?.catch(() => undefined)
    await h.close()
  }
})

// ── PR #26 review round 37 ──────────────────────────────────────────────────

// Round 36's capability was unconditional: it named the pre-close restoration
// but every holder was honoured for as long as shutdown lasted. A restoration
// that outlived its cleanup deadline then resumed after `close()` had returned
// and still wrote — the capability was the whole check. It is scoped to the
// restoration phase now: the flag goes up when the phase starts and down in its
// `finally` (the timeout included), and every write decision reads it again.
test('a pre-close restoration released after its phase timed out writes nothing', { timeout: 10_000 }, async () => {
  const h = await harness()
  let releaseTest: (() => void) | undefined
  let testRun: Promise<KeyTestResult> | undefined
  const rejections: unknown[] = []
  const onRejection = (reason: unknown): void => { rejections.push(reason) }
  process.on('unhandledRejection', onRejection)
  const raw = h.credentials.raw
  const realRead = raw.readRecord.bind(raw)
  const realModify = raw.modifyRecord.bind(raw)
  const realDelete = raw.deleteRecord.bind(raw)
  let releaseRead: (() => void) | undefined
  const readGate = new Promise<void>(resolve => { releaseRead = resolve })
  let entered!: () => void
  const enteredGate = new Promise<void>(resolve => { entered = resolve })
  let armed = false
  let parked = false
  let counting = false
  const writes = { modify: 0, delete: 0 }
  raw.modifyRecord = async (...args: any[]) => {
    if (counting) writes.modify += 1
    return await realModify(...args)
  }
  raw.deleteRecord = async (...args: any[]) => {
    if (counting) writes.delete += 1
    return await realDelete(...args)
  }
  raw.readRecord = async (key: string) => {
    if (armed && key === GRANT_KEY && !parked) {
      parked = true
      entered()
      await readGate
    }
    return realRead(key)
  }
  try {
    h.settings.valueOf('llm-pi-ai').providers['anthropic'] = { models: [{ id: 'claude-test-model' }] }
    await h.service.adoptProvider('anthropic')
    const account = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-only', email: 'only@example.com', refresh: 'rt-only' })
    // The pre-test state: the pool serves the route, nothing is projected.
    assert.equal(h.credentials.records.has(GRANT_KEY), false)
    const gate = new Promise<void>(resolve => { releaseTest = resolve })
    let requestEntered!: () => void
    const requestEnteredGate = new Promise<void>(resolve => { requestEntered = resolve })
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      requestEntered()
      // The adapter ignores the abort the test timeout raised: this request
      // never settles, so its window is still outstanding at shutdown.
      await gate
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)
    ;(h.service as unknown as { grantDrainDeadlineMs: number }).grantDrainDeadlineMs = 50
    ;(h.service as unknown as { testCleanupDeadlineMs: number }).testCleanupDeadlineMs = 50
    ;(h.ctx.logger as { warn: (message: string) => void }).warn = () => {}

    testRun = h.service.testKey('anthropic', account.rowId)
    await requestEnteredGate
    // The borrow landed: the tested account is projected.
    assert.equal(liveProjectionRefresh(h), 'rt-only')

    // From here only the pre-close restoration's own re-read parks, so the
    // restoration outlives the cleanup deadline that bounds it.
    armed = true
    const closing = h.service.close()
    await enteredGate
    await closing

    // What close() left behind is the baseline the released restoration may
    // not move.
    const namespace = h.settings.namespaces.find((entry: any) => entry.ns === 'llm-pi-ai')
    const revision = namespace.revision
    const records = JSON.stringify([...h.credentials.records])
    const state = JSON.stringify(h.store.state)
    const file = await readFile(h.store.file, 'utf8')
    counting = true

    // The continuation still holds the token it was handed inside the phase.
    releaseRead!()
    await new Promise<void>(resolve => { setTimeout(resolve, 50) })

    assert.deepEqual(rejections, [], 'the released restoration rejected after close()')
    assert.equal(writes.modify + writes.delete, 0, 'a restoration released after its phase wrote a credential record')
    assert.equal(JSON.stringify([...h.credentials.records]), records, 'a restoration released after its phase changed a credential record')
    assert.equal(namespace.revision, revision, 'the settings document was mutated after the restoration phase ended')
    assert.equal(JSON.stringify(h.store.state), state, 'the provider state was mutated after the restoration phase ended')
    assert.equal(await readFile(h.store.file, 'utf8'), file, 'the state document was rewritten after the restoration phase ended')
  } finally {
    process.off('unhandledRejection', onRejection)
    releaseRead?.()
    releaseTest?.()
    await testRun?.catch(() => undefined)
    await h.close()
  }
})

// Codex P1 (round 37): the phase flag is cleared after the restoration's last
// await, so a continuation that passed the entry check can reach its updater
// with the phase already over. Only a check inside the write decision — the
// same synchronous section as the write — refuses it there.
test('a pre-close restoration released between its entry check and the write refuses the write', { timeout: 10_000 }, async () => {
  const h = await harness()
  let releaseTest: (() => void) | undefined
  let testRun: Promise<KeyTestResult> | undefined
  const rejections: unknown[] = []
  const onRejection = (reason: unknown): void => { rejections.push(reason) }
  process.on('unhandledRejection', onRejection)
  const raw = h.credentials.raw
  const realModify = raw.modifyRecord.bind(raw)
  let releaseWrite: (() => void) | undefined
  const writeGate = new Promise<void>(resolve => { releaseWrite = resolve })
  let armed = false
  let parked = false
  let entered!: () => void
  const enteredGate = new Promise<void>(resolve => { entered = resolve })
  // Park the restore's record write before its updater runs: the entry check
  // has already passed by then.
  raw.modifyRecord = async (...args: any[]) => {
    if (armed && args[0] === GRANT_KEY && !parked) {
      parked = true
      entered()
      await writeGate
    }
    return await realModify(...args)
  }
  try {
    h.settings.valueOf('llm-pi-ai').providers['anthropic'] = { models: [{ id: 'claude-test-model' }] }
    await h.service.adoptProvider('anthropic')
    const account = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-only', email: 'only@example.com', refresh: 'rt-only' })
    // A projection the pool does not own is what the test borrows over, so the
    // restoration has a pre-test payload to put back — the writing branch.
    h.credentials.records.set(GRANT_KEY, grantPayload({ refresh: 'rt-pre-test', access: 'at-pre-test' }))
    const gate = new Promise<void>(resolve => { releaseTest = resolve })
    let requestEntered!: () => void
    const requestEnteredGate = new Promise<void>(resolve => { requestEntered = resolve })
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      requestEntered()
      await gate
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)
    ;(h.service as unknown as { grantDrainDeadlineMs: number }).grantDrainDeadlineMs = 50
    ;(h.service as unknown as { testCleanupDeadlineMs: number }).testCleanupDeadlineMs = 50
    ;(h.ctx.logger as { warn: (message: string) => void }).warn = () => {}

    testRun = h.service.testKey('anthropic', account.rowId)
    await requestEnteredGate
    // The borrow landed over the pre-test projection.
    assert.equal(liveProjectionRefresh(h), 'rt-only')

    armed = true
    const closing = h.service.close()
    await enteredGate
    await closing

    // close() abandoned the restoration at the deadline; the store still holds
    // the borrow, and that is the baseline the released continuation may not
    // replace with the pre-test payload.
    const records = JSON.stringify([...h.credentials.records])
    const namespace = h.settings.namespaces.find((entry: any) => entry.ns === 'llm-pi-ai')
    const revision = namespace.revision
    releaseWrite!()
    await new Promise<void>(resolve => { setTimeout(resolve, 50) })

    assert.deepEqual(rejections, [], 'the released restoration rejected after close()')
    assert.equal(JSON.stringify([...h.credentials.records]), records, 'the updater wrote the pre-test payload after the restoration phase ended')
    assert.equal(liveProjectionRefresh(h), 'rt-only', 'the released restoration replaced the borrow it could no longer put back')
    assert.equal(namespace.revision, revision, 'the settings document was mutated after the restoration phase ended')
  } finally {
    process.off('unhandledRejection', onRejection)
    releaseWrite?.()
    releaseTest?.()
    await testRun?.catch(() => undefined)
    await h.close()
  }
})

// PR review round 38: the rotation write-back and its commit are separated by
// awaits. A superseded attempt must neither repoint the row nor delete the
// generation a newer attempt already committed.

test('a superseded rotation commit leaves a newer generation untouched', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('anthropic')
    const { rowId } = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-a', email: 'a@example.com', refresh: 'rt-old' })
    const row = h.store.provider('anthropic')!.keys.find(candidate => candidate.id === rowId)!
    const newerRef = accountRef('anthropic', createHash('sha256').update('rt-new').digest('hex').slice(0, 12))
    row.oauth = { ...row.oauth!, grantRef: newerRef }
    h.credentials.records.set(newerRef, {
      kind: 'grant',
      payload: { type: 'oauth', refresh: 'rt-new', access: 'at-new', accountId: 'acc-a', email: 'a@example.com' },
    })
    const commit = h.service as unknown as {
      commitGrantGeneration: (
        provider: string,
        owner: KeyRecord,
        payload: Record<string, unknown>,
        rotatedRef: string,
        guard?: () => boolean,
      ) => Promise<void>
    }
    await commit.commitGrantGeneration('anthropic', row, { refresh: 'rt-old', access: 'at-old' }, 'stale-ref', () => false)
    assert.equal(row.oauth!.grantRef, newerRef, 'a superseded commit moved the row off the newer generation')
    assert.equal(h.credentials.records.has(newerRef), true, 'a superseded commit deleted the newer generation')
  } finally {
    await h.close()
  }
})

test('a commit that resumes after shutdown was requested writes nothing', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('anthropic')
    const { rowId, grantRef } = seedOAuthAccount(h, 'anthropic', { refresh: 'rt-shutdown' })
    const row = h.store.provider('anthropic')!.keys.find(candidate => candidate.id === rowId)!
    ;(h.service as unknown as { shutdownRequested: boolean }).shutdownRequested = true
    const commit = h.service as unknown as {
      commitGrantGeneration: (
        provider: string,
        owner: KeyRecord,
        payload: Record<string, unknown>,
        rotatedRef: string,
      ) => Promise<void>
    }
    await commit.commitGrantGeneration('anthropic', row, { refresh: 'rt-late' }, 'late-ref')
    assert.equal(row.oauth!.grantRef, grantRef, 'a commit wrote after shutdown started')
    assert.equal(h.credentials.records.has('late-ref'), false)
  } finally {
    ;(h.service as unknown as { shutdownRequested: boolean }).shutdownRequested = false
    await h.close()
  }
})


// PR review round 39: the seam can park `modifyRecord` before it invokes the
// updater, so the gates must be read inside the updater, not only before the
// call. A rotation write superseded while parked must persist nothing.

test('a rotation write parked before its updater persists nothing after supersession', async () => {
  const h = await harness()
  const realModify = h.credentials.raw.modifyRecord.bind(h.credentials.raw)
  try {
    await h.service.adoptProvider('anthropic')
    const { rowId, grantRef } = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-p', email: 'p@example.com', refresh: 'rt-p' })
    const row = h.store.provider('anthropic')!.keys.find(candidate => candidate.id === rowId)!
    let release!: () => void
    const gate = new Promise<void>(resolve => { release = resolve })
    let parked = false
    h.credentials.raw.modifyRecord = async (key: string, mutate: any) => {
      if (!parked) {
        parked = true
        await gate
      }
      return realModify(key, mutate)
    }
    let current = true
    const write = (h.service as unknown as {
      writeBackRotation: (
        provider: string,
        owner: KeyRecord,
        payload: Record<string, unknown>,
        capability?: unknown,
        stillCurrent?: () => boolean,
      ) => Promise<void>
    }).writeBackRotation('anthropic', row, { refresh: 'rt-rotated', access: 'at-rotated' }, undefined, () => current)
    await new Promise(resolve => setTimeout(resolve, 0))
    current = false
    release()
    await assert.rejects(write)
    assert.equal(row.oauth!.grantRef, grantRef, 'a superseded write moved the row')
    const rotatedRef = accountRef('anthropic', createHash('sha256').update('rt-rotated').digest('hex').slice(0, 12))
    assert.equal(h.credentials.records.has(rotatedRef), false, 'a superseded write persisted the rotated record')
  } finally {
    h.credentials.raw.modifyRecord = realModify
    await h.close()
  }
})

// PR review round 39: the same parked updater must also refuse a write when
// shutdown started while it waited, not only when the attempt was superseded.

test('a rotation write parked before its updater persists nothing after shutdown', async () => {
  const h = await harness()
  const realModify = h.credentials.raw.modifyRecord.bind(h.credentials.raw)
  try {
    await h.service.adoptProvider('anthropic')
    const { rowId, grantRef } = seedOAuthAccount(h, 'anthropic', { accountId: 'acc-s', email: 's@example.com', refresh: 'rt-s' })
    const row = h.store.provider('anthropic')!.keys.find(candidate => candidate.id === rowId)!
    let release!: () => void
    const gate = new Promise<void>(resolve => { release = resolve })
    let parked = false
    h.credentials.raw.modifyRecord = async (key: string, mutate: any) => {
      if (!parked) {
        parked = true
        await gate
      }
      return realModify(key, mutate)
    }
    const write = (h.service as unknown as {
      writeBackRotation: (
        provider: string,
        owner: KeyRecord,
        payload: Record<string, unknown>,
        capability?: unknown,
        stillCurrent?: () => boolean,
      ) => Promise<void>
    }).writeBackRotation('anthropic', row, { refresh: 'rt-shutdown-rotated', access: 'at-s' })
    await new Promise(resolve => setTimeout(resolve, 0))
    ;(h.service as unknown as { shutdownRequested: boolean }).shutdownRequested = true
    release()
    await assert.rejects(write)
    assert.equal(row.oauth!.grantRef, grantRef, 'a write resumed after shutdown moved the row')
    const rotatedRef = accountRef('anthropic', createHash('sha256').update('rt-shutdown-rotated').digest('hex').slice(0, 12))
    assert.equal(h.credentials.records.has(rotatedRef), false, 'a write resumed after shutdown persisted the rotated record')
  } finally {
    ;(h.service as unknown as { shutdownRequested: boolean }).shutdownRequested = false
    h.credentials.raw.modifyRecord = realModify
    await h.close()
  }
})

// PR review round 40: adoption keeps the pre-adoption reference while a foreign
// projection serves the route. When that projection disappears, the binding
// must take the reference over — a plain sync treats it as a hand edit.

test('a foreign projection that disappears lets the adopted pool take the reference over', async () => {
  const h = await harness()
  try {
    h.settings.valueOf('llm-pi-ai').providers['anthropic'] = { apiKeyEnv: 'ANTHROPIC_AUTH_TOKEN', models: [{ id: 'claude-test-model' }] }
    h.credentials.records.set(GRANT_KEY, grantPayload({ refresh: 'rt-native', accountId: 'acc-native', email: 'native@example.com' }))
    await h.service.adoptProvider('anthropic')
    const record = h.store.provider('anthropic')!
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv, 'ANTHROPIC_AUTH_TOKEN')
    assert.equal(h.service.getState().providers.find(entry => entry.provider === 'anthropic')!.bindingHealthy, false)
    // The native projection is removed; the imported pool is now the only source.
    h.credentials.records.delete(GRANT_KEY)
    // The seam's removal echo is what clears the foreign marker and re-derives
    // the binding; drive the same reconciler the seam calls.
    await (h.service as unknown as { reconcileGrantRecord: (provider: string, key: string) => Promise<void> })
      .reconcileGrantRecord('anthropic', GRANT_KEY)
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv, record.brokerRef)
  } finally {
    await h.close()
  }
})

// PR review round 40: a hand-edited reference is still never overwritten by the
// same takeover path.

test('a hand-edited reference survives the projection-change sync', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('anthropic')
    h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv = 'MY_OWN_REF'
    const record = h.store.provider('anthropic')!
    assert.notEqual(record.brokerRef, 'MY_OWN_REF')
    await (h.service as unknown as { syncBindingAfterProjectionChange: (provider: string) => Promise<void> })
      .syncBindingAfterProjectionChange('anthropic')
    assert.equal(h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv, 'MY_OWN_REF')
  } finally {
    await h.close()
  }
})

// PR review round 40: an api-key test is classified before its credential
// probe. A native OAuth sign-in during that await must not let it report a pass
// for a key the route no longer carries.

test('an api-key test refuses when the route is taken over during its probe', async () => {
  const h = await harness()
  try {
    h.settings.valueOf('llm-pi-ai').providers['anthropic'] = { models: [{ id: 'claude-test-model' }] }
    await h.service.adoptProvider('anthropic')
    const record = h.store.provider('anthropic')!
    const row = record.keys.find(candidate => candidate.kind === 'api-key')!
    // Park the credential probe, take the route over while it waits, then let it
    // resolve: the send must re-assert the serving source, not just the row.
    const service = h.service as unknown as {
      credentialOriginals: WeakMap<object, { resolve: (ref: string) => Promise<{ value?: string } | undefined> }>
      reconcileGrantRecord: (provider: string, key: string) => Promise<void>
    }
    const originals = service.credentialOriginals.get(h.credentials.raw)!
    const realResolve = originals.resolve
    let release!: () => void
    const gate = new Promise<void>(resolve => { release = resolve })
    let parked = false
    originals.resolve = async (ref: string) => {
      if (!parked && ref === row.ref) {
        parked = true
        await gate
      }
      return realResolve(ref)
    }
    const run = h.service.testKey('anthropic', row.id)
    await new Promise(resolve => setTimeout(resolve, 0))
    h.credentials.records.set(GRANT_KEY, { kind: 'api-key', payload: { type: 'api-key', value: 'sk-native' } })
    await service.reconcileGrantRecord('anthropic', GRANT_KEY)
    release()
    const result = await run
    assert.equal(result.ok, false)
    assert.match(String(result.error), /another credential source/)
  } finally {
    await h.close()
  }
})

// PR review round 40: a foreign projection observed by the reconciler must
// invalidate a hydration read that snapshotted the previous owner.


// PR review round 40: the adoption takeover debt survives a restart because it
// is stored on the provider record, not in process memory.

test('a pending adoption takeover survives a restart', async () => {
  const h = await harness()
  try {
    h.settings.valueOf('llm-pi-ai').providers['anthropic'] = { apiKeyEnv: 'ANTHROPIC_AUTH_TOKEN', models: [{ id: 'claude-test-model' }] }
    h.credentials.records.set(GRANT_KEY, grantPayload({ refresh: 'rt-native-r', accountId: 'acc-r', email: 'r@example.com' }))
    await h.service.adoptProvider('anthropic')
    const record = h.store.provider('anthropic')!
    assert.equal(record.takeoverPending, true)
    // A restart rebuilds every provider through the store's sanitizer; the debt
    // must survive that path, not merely JSON serialization.
    const reloaded = sanitizeState(JSON.parse(JSON.stringify({ providers: { anthropic: record } })))
    assert.equal(reloaded.providers.anthropic?.takeoverPending, true)
  } finally {
    await h.close()
  }
})

// PR review round 41: the debt must survive the real load path (the store
// rebuilds providers through its sanitizer), not just JSON serialization.

test('a pending adoption takeover survives a store reload', async () => {
  const h = await harness()
  try {
    h.settings.valueOf('llm-pi-ai').providers['anthropic'] = { apiKeyEnv: 'ANTHROPIC_AUTH_TOKEN', models: [{ id: 'claude-test-model' }] }
    h.credentials.records.set(GRANT_KEY, grantPayload({ refresh: 'rt-native-r2', accountId: 'acc-r2', email: 'r2@example.com' }))
    await h.service.adoptProvider('anthropic')
    assert.equal(h.store.provider('anthropic')!.takeoverPending, true)
    await h.store.flush()
    const reopened = new KeysManagerStore(join(h.dir, 'state.json'))
    assert.equal(reopened.provider('anthropic')?.takeoverPending, true, 'the load path dropped the takeover debt')
  } finally {
    await h.close()
  }
})

// PR review round 41: a hydration read parked before a foreign writer replaces
// the projection must not claim the owner afterwards.


// PR review round 42: a successful finish is not proof that the pinned key was
// the credential the route used.


// PR review round 42: a takeover debt left by adoption is settled by the
// startup repair when the foreign projection is already gone.

test('the startup repair settles a takeover debt left by adoption', async () => {
  const h = await harness()
  try {
    h.settings.valueOf('llm-pi-ai').providers['anthropic'] = { apiKeyEnv: 'ANTHROPIC_AUTH_TOKEN', models: [{ id: 'claude-test-model' }] }
    h.credentials.records.set(GRANT_KEY, grantPayload({ refresh: 'rt-native-t', accountId: 'acc-t', email: 't@example.com' }))
    await h.service.adoptProvider('anthropic')
    const record = h.store.provider('anthropic')!
    assert.equal(record.takeoverPending, true)
    // The foreign projection disappeared while the process was down: a fresh
    // process hydrates no projection and settles the debt in its startup repair.
    h.credentials.records.delete(GRANT_KEY)
    const restarted = new KeysManagerService(h.ctx, h.store)
    restarted.attachSettings(h.settings)
    await eventually(() => assert.equal(h.settings.valueOf('llm-pi-ai').providers.anthropic.apiKeyEnv, record.brokerRef))
    assert.equal(record.takeoverPending, false)
  } finally {
    await h.close()
  }
})

// PR review round 42: a successful finish is not proof that the pinned key was
// the credential the route used. This generator skips the broker resolve, which
// is exactly the takeover-during-stream case.
test('an api-key test fails when the route answered without the pinned key', async () => {
  const h = await harness()
  try {
    h.settings.valueOf('llm-pi-ai').providers['zai-coding-cn'].models = [{ id: 'zai-test-model' }]
    await h.service.adoptProvider('zai-coding-cn')
    const target = h.store.provider('zai-coding-cn')!.keys[0]!
    h.llm.stream = (options: Record<string, any>) => h.service.streamListener(options as any, async function* () {
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any)
    const result = await h.service.testKey('zai-coding-cn', target.id)
    assert.equal(result.ok, false)
    assert.match(String(result.error), /another credential source|not used/)
  } finally {
    await h.close()
  }
})

test('a transport route without a shipped catalog resolves to the all-models state', async () => {
  // A5 cross-track hand-off: the root must answer for `gitlab-duo` even while
  // the installed transport build predates that route's catalog export. The
  // probe tolerates both shapes, so the assertion holds before and after the
  // merge.
  const h = await harness([...piAiFlows(), TRANSPORT_FLOW])
  try {
    h.settings.namespaces.push({ ns: TRANSPORT_NS, value: { providers: { 'gitlab-duo': { models: [] } } }, revision: 1 })
    const transports = await import('dsh-llm-omp-transports') as Record<string, unknown>
    const view = await h.service.transportModels('gitlab-duo')
    if (typeof transports.gitlabDuoCatalogModels === 'function') {
      // The route shipped its catalog: the root must serve exactly that list.
      const shipped = (transports.gitlabDuoCatalogModels as () => TransportCatalogModel[])()
      assert.deepEqual(view.catalog.map(row => row.id), shipped.map(row => row.id))
      assert.ok(shipped.length > 0)
    } else {
      // An older transport build registers the route but ships no list to
      // narrow, so the picker offers the all-models state instead of failing.
      assert.deepEqual(view.catalog, [])
    }
    assert.deepEqual(view.models, [])
  } finally {
    await h.close()
  }
})

test('a registered transport route with no shipped catalog reports why the list is empty', async () => {
  // Finding 9: the absent-accessor fallback answered `[]`, which the picker
  // renders as the legitimate all-models state. A stale transport build now
  // carries a stable marker on every read, while its state warning surfaces
  // once.
  const ghost = { key: 'llm-omp-transports/ghost', label: 'Ghost', methods: [{ id: 'oauth', label: 'Sign in' }] }
  const h = await harness([...piAiFlows(), TRANSPORT_FLOW, ghost])
  try {
    h.settings.namespaces.push({ ns: TRANSPORT_NS, value: { providers: {} }, revision: 1 })
    // The read that finds the missing catalog reports it in its own response,
    // not only in the next state build.
    const first = await h.service.transportModels('ghost')
    assert.deepEqual(first.catalog, [])
    assert.equal(first.missingCatalog, true)
    // Every later read reports it too: a remount or a reload re-reads, and a
    // once-only field would leave the empty grid unexplained again. (A save
    // never gets that far — it throws on the empty catalog before its
    // post-save re-read.) Only the state warning stays one-shot.
    const second = await h.service.transportModels('ghost')
    assert.deepEqual(second.catalog, [])
    assert.equal(second.missingCatalog, true)
    const reported = h.service.getState().warnings.filter(message => /ships no catalog/.test(message))
    assert.equal(reported.length, 1)
    assert.match(reported[0]!, /"ghost"/)
    // A route with a real catalog is not reported, and carries no marker.
    const gitlab = await h.service.transportModels('gitlab-duo')
    assert.ok(gitlab.catalog.length > 0)
    assert.equal(gitlab.missingCatalog, undefined)
    assert.deepEqual(h.service.getState().warnings.filter(message => /ships no catalog/.test(message)), [])
  } finally {
    await h.close()
  }
})

// R1 hand-off: each route the sibling track adds projects its own catalog into
// the picker through the accessor the transport package exports for it, and a
// stale install that lacks that accessor explains the empty list on the read
// instead of answering a silent `[]`.
const SIBLING_CATALOG_ROUTES = [
  { route: 'antigravity-cli', exportName: 'antigravityCliCatalogModels' },
  { route: 'factory-droid', exportName: 'factoryDroidCatalogModels' },
  { route: 'gitlab-duo', exportName: 'gitlabDuoCatalogModels' },
  { route: 'gitlab-duo-agent', exportName: 'gitlabDuoAgentCatalogModels' },
] as const

test.each(SIBLING_CATALOG_ROUTES)(
  'the $route transport catalog is projected into the picker and reports when absent',
  async ({ route, exportName }) => {
    const flow = { key: `llm-omp-transports/${route}`, label: route, methods: [{ id: 'oauth', label: 'Sign in' }] }
    const h = await harness([...piAiFlows(), flow])
    const transports = await import('dsh-llm-omp-transports') as Record<string, unknown>
    const shipped = transports[exportName]
    try {
      h.settings.namespaces.push({ ns: TRANSPORT_NS, value: { providers: {} }, revision: 1 })
      const catalog: TransportCatalogModel[] = [{ id: 'sibling-test-model', name: 'Sibling Test Model' }]
      transports[exportName] = () => catalog
      const projected = await h.service.transportModels(route)
      assert.deepEqual(projected.catalog, catalog)
      assert.equal(projected.missingCatalog, undefined)
      // The merged transport build ships the accessor; a build predating it
      // registers the route but no catalog, which the read must report rather
      // than present as the legitimate all-models state.
      delete transports[exportName]
      const absent = await h.service.transportModels(route)
      assert.deepEqual(absent.catalog, [])
      assert.equal(absent.missingCatalog, true)
      // The human-readable state warning still names the one route it is about.
      const reported = h.service.getState().warnings.filter(message => /ships no catalog/.test(message))
      assert.equal(reported.length, 1)
      assert.ok(reported[0]!.includes(`"${route}"`))
    } finally {
      if (shipped === undefined) delete transports[exportName]
      else transports[exportName] = shipped
      await h.close()
    }
  },
)

test('reads and saves the gitlab-duo transport model allow-list through settings', async () => {
  const h = await transportHarness()
  try {
    h.settings.namespaces.push({ ns: TRANSPORT_NS, value: { providers: { 'gitlab-duo': { models: [] } } }, revision: 1 })

    const initial = await h.service.transportModels('gitlab-duo')
    assert.ok(initial.catalog.length > 0)
    const picked = initial.catalog[0]!
    // An empty allow-list is the all-models state; the view carries no flag.
    assert.deepEqual(initial.models, [])

    const saved = await h.service.saveTransportModels('gitlab-duo', [picked.id])
    assert.deepEqual(saved.models, [picked.id])
    // The write is path-addressed on the route's own settings node and carries
    // display names for pickers.
    const write = h.settings.mutateCalls.at(-1)!
    assert.equal(write.ns, TRANSPORT_NS)
    assert.deepEqual(write.ops, [{
      op: 'set',
      path: ['providers', 'gitlab-duo', 'models'],
      value: [picked],
    }])
    assert.deepEqual(h.settings.valueOf(TRANSPORT_NS), {
      providers: { 'gitlab-duo': { models: [picked] } },
    })

    // An empty selection restores the full catalog.
    assert.deepEqual((await h.service.saveTransportModels('gitlab-duo', [])).models, [])
  } finally {
    await h.close()
  }
})

// I-000238: an unreadable descriptor answered "no models configured", which the
// picker renders as the legitimate all-models state. One save then cleared a
// narrowed selection, so the read must fail closed instead.
test('refuses to report a transport model allow-list it could not read', async () => {
  const h = await transportHarness()
  try {
    // A registered route always owns its namespace: its absence is a broken
    // composition, not an empty allow-list.
    await assert.rejects(() => h.service.transportModels('gitlab-duo'), /namespace "llm-omp-transports" is not mounted/)

    const picked = (await (async () => {
      h.settings.namespaces.push({ ns: TRANSPORT_NS, value: { providers: { 'gitlab-duo': { models: [] } } }, revision: 1 })
      const row = (await h.service.transportModels('gitlab-duo')).catalog[0]!
      h.settings.namespaces.pop()
      return { id: row.id, name: row.name }
    })())
    h.settings.namespaces.push({ ns: TRANSPORT_NS, value: { providers: { 'gitlab-duo': { models: [picked] } } }, revision: 1 })
    h.settings.failDescribe = true
    await assert.rejects(() => h.service.transportModels('gitlab-duo'), /Cannot read settings/)
    await assert.rejects(() => h.service.saveTransportModels('gitlab-duo', [picked.id]), /Cannot read settings/)
    assert.equal(h.settings.mutateCalls.length, 0)
    // The saved selection survived the failed read.
    h.settings.failDescribe = false
    assert.deepEqual((await h.service.transportModels('gitlab-duo')).models, [picked.id])
  } finally {
    await h.close()
  }
})

// A stored id can outlive the catalog that shipped it: the picker renders the
// catalog, so an unknown id would count toward {n} of {total} while matching no
// checkbox, and every save of the visible selection would fail.
test('filters a retired catalog id out of the read allow-list', async () => {
  const h = await transportHarness()
  try {
    const live = (await (async () => {
      h.settings.namespaces.push({ ns: TRANSPORT_NS, value: { providers: { 'gitlab-duo': { models: [] } } }, revision: 1 })
      const row = (await h.service.transportModels('gitlab-duo')).catalog[0]!
      h.settings.namespaces.pop()
      return { id: row.id, name: row.name }
    })())
    h.settings.namespaces.push({
      ns: TRANSPORT_NS,
      value: { providers: { 'gitlab-duo': { models: [
        { id: 'retired-model', name: 'Retired' },
        live,
      ] } } },
      revision: 1,
    })

    assert.deepEqual((await h.service.transportModels('gitlab-duo')).models, [live.id])
    // The remaining selection still saves, and the write replaces the profile.
    assert.deepEqual((await h.service.saveTransportModels('gitlab-duo', [live.id])).models, [live.id])
    assert.equal(h.settings.mutateCalls.length, 1)
  } finally {
    await h.close()
  }
})

test('refuses a transport model id outside the catalog before writing settings', async () => {
  const h = await transportHarness()
  try {
    h.settings.namespaces.push({ ns: TRANSPORT_NS, value: { providers: { 'gitlab-duo': { models: [] } } }, revision: 1 })
    await assert.rejects(() => h.service.saveTransportModels('gitlab-duo', ['not-a-model']), /has no model "not-a-model"/)
    assert.equal(h.settings.mutateCalls.length, 0)
    // A route without a transports flow has no model surface at all.
    await assert.rejects(() => h.service.transportModels('nope'), /offers no transport account/)
  } finally {
    await h.close()
  }
})

/**
 * Quota visibility (issue #22, T3). Reads are pull-only and in-memory: a
 * refresh probes the provider's rows through the service's injected fetch
 * seam, and the normal `getState` path only ever reads what the cache holds.
 */
function quotaFetchStub(
  body: unknown,
  options: { status?: number; delayMs?: number; captured?: { calls: number; headers?: Record<string, string> } } = {},
): typeof fetch {
  const captured = options.captured ?? { calls: 0 }
  return (async (_url: unknown, init?: RequestInit) => {
    captured.calls += 1
    captured.headers = init?.headers as Record<string, string> | undefined
    if (options.delayMs !== undefined) await new Promise(resolve => setTimeout(resolve, options.delayMs))
    return new Response(JSON.stringify(body), {
      status: options.status ?? 200,
      headers: { 'content-type': 'application/json' },
    })
  }) as typeof fetch
}

function keyRows(state: StateView, provider: string): KeyView[] {
  return state.providers.find(candidate => candidate.provider === provider)?.keys ?? []
}

test('quotaRefresh projects a plan snapshot onto an API-key row', async () => {
  const h = await harnessWithManagedAnthropic()
  try {
    await h.service.addKey('anthropic', 'Primary', 'sk-ant-api')
    const captured: { calls: number; headers?: Record<string, string> } = { calls: 0 }
    h.service.quotaFetch = quotaFetchStub(
      {
        five_hour: { utilization: 40, resets_at: '2026-01-01T00:00:00.000Z' },
        seven_day: { utilization: 10, resets_at: '2026-01-05T00:00:00.000Z' },
      },
      { captured },
    )

    const state = await h.service.quotaRefresh('anthropic')
    const row = keyRows(state, 'anthropic').find(candidate => candidate.alias === 'Primary')!
    assert.equal(row.quota?.status, 'ok')
    assert.deepEqual(row.quota?.windows.map(window => window.id), ['session', 'week'])
    assert.ok(Math.abs((row.quota?.windows[0]?.usedFraction ?? 0) - 0.4) < 1e-9)
    assert.equal(row.quota?.windows[0]?.resetsAt, Date.parse('2026-01-01T00:00:00.000Z'))
    // The Claude subscription header, proved through the injected fetch.
    assert.equal(captured.headers?.Authorization, 'Bearer sk-ant-api')

    // Pull-only: the normal state path serves the cached snapshot untouched.
    const probed = captured.calls
    const cached = h.service.getState()
    assert.equal(keyRows(cached, 'anthropic').find(candidate => candidate.alias === 'Primary')?.quota?.status, 'ok')
    assert.equal(captured.calls, probed, 'getState must never probe')
  } finally {
    await h.close()
  }
})

test('quotaRefresh reads an OAuth row credential through its grantRef', async () => {
  const { h } = await harnessWithSeededAccount({ accountId: 'acc-quota' })
  try {
    const captured: { calls: number; headers?: Record<string, string> } = { calls: 0 }
    h.service.quotaFetch = quotaFetchStub(
      { five_hour: { utilization: 90, resets_at: '2026-01-01T00:00:00.000Z' } },
      { captured },
    )

    const state = await h.service.quotaRefresh('anthropic')
    const row = keyRows(state, 'anthropic').find(candidate => candidate.kind === 'oauth')!
    assert.equal(row.quota?.status, 'ok')
    assert.equal(row.quota?.windows[0]?.usedFraction, 0.9)
    assert.equal(captured.headers?.Authorization, 'Bearer at-seed-value')
  } finally {
    await h.close()
  }
})

test('an OAuth row without a readable grant reports unauthorized instead of throwing', async () => {
  const { h, grantRef } = await harnessWithSeededAccount()
  try {
    h.credentials.records.delete(grantRef)
    const captured: { calls: number; headers?: Record<string, string> } = { calls: 0 }
    h.service.quotaFetch = quotaFetchStub({ five_hour: { utilization: 1 } }, { captured })

    const state = await h.service.quotaRefresh('anthropic')
    const row = keyRows(state, 'anthropic').find(candidate => candidate.kind === 'oauth')!
    assert.equal(row.quota?.status, 'unauthorized')
    // Only the value-less grant row skipped the vendor: an unreadable grant is
    // an account state, never an HTTP round trip.
    assert.equal(captured.calls, keyRows(state, 'anthropic').filter(candidate => candidate.kind === 'api-key').length)
  } finally {
    await h.close()
  }
})

test('a failing quota probe leaves selection, cooldown and bindings untouched', async () => {
  const { h } = await harnessWithSeededAccount({ accountId: 'acc-fail' })
  try {
    const before = structuredClone(h.store.provider('anthropic'))
    const bindings = structuredClone(h.store.state.sessionBindings)
    h.service.quotaFetch = quotaFetchStub({ message: 'vendor is down' }, { status: 500 })

    const state = await h.service.quotaRefresh('anthropic')
    assert.deepEqual(h.store.provider('anthropic'), before)
    assert.deepEqual(h.store.state.sessionBindings, bindings)
    const row = keyRows(state, 'anthropic').find(candidate => candidate.kind === 'oauth')!
    assert.equal(row.quota?.status, 'error')
    assert.equal(row.cooldownUntil, before!.keys[0]!.cooldownUntil)
    assert.equal(row.failureLevel, before!.keys[0]!.failureLevel)
  } finally {
    await h.close()
  }
})

test('concurrent quota refreshes coalesce into one probe per row', async () => {
  const h = await harnessWithManagedAnthropic()
  try {
    await h.service.addKey('anthropic', 'Primary', 'sk-ant-api')
    const captured: { calls: number; headers?: Record<string, string> } = { calls: 0 }
    h.service.quotaFetch = quotaFetchStub(
      { five_hour: { utilization: 20, resets_at: '2026-01-01T00:00:00.000Z' } },
      { captured, delayMs: 20 },
    )

    const [first, second] = await Promise.all([
      h.service.quotaRefresh('anthropic'),
      h.service.quotaRefresh('anthropic'),
    ])
    // One probe per row across BOTH concurrent refreshes (single-flight).
    assert.equal(captured.calls, keyRows(first, 'anthropic').length)
    assert.ok(keyRows(first, 'anthropic').every(row => row.quota?.status === 'ok'))
    assert.ok(keyRows(second, 'anthropic').every(row => row.quota?.status === 'ok'))
  } finally {
    await h.close()
  }
})

test('a quota refresh never marks durable state dirty', async () => {
  const { h } = await harnessWithSeededAccount()
  try {
    h.service.quotaFetch = quotaFetchStub({ five_hour: { utilization: 5, resets_at: '2026-01-01T00:00:00.000Z' } })
    const touch = vi.spyOn(h.store, 'touch')
    await h.service.quotaRefresh('anthropic')
    assert.equal(touch.mock.calls.length, 0)
    touch.mockRestore()
  } finally {
    await h.close()
  }
})

test('quotaRefresh guards its input and never resolves a prototype key', async () => {
  const h = await harnessWithManagedAnthropic()
  try {
    await assert.rejects(() => h.service.quotaRefresh(''), TypeError)
    // gated on the guard, not on the probe table
    const prototypeKey = await h.service.quotaRefresh('constructor')
    assert.equal(prototypeKey.providers.some(provider => provider.provider === 'constructor'), false)
    // A prototype key must not reach a probe either.
    const snapshot = await resolveQuota('constructor', { token: 'tok' })
    assert.equal(snapshot.status, 'absent')
  } finally {
    await h.close()
  }
})

test('the projected quota carries no host-side reason', async () => {
  const { h } = await harnessWithSeededAccount()
  try {
    h.service.quotaFetch = quotaFetchStub({ message: 'vendor is down' }, { status: 500 })
    const state = await h.service.quotaRefresh('anthropic')
    const row = keyRows(state, 'anthropic').find(candidate => candidate.kind === 'oauth')!
    assert.equal(row.quota?.status, 'error')
    assert.equal(Object.hasOwn(row.quota!, 'reason'), false)
    assert.deepEqual(row.quota?.windows, [])
  } finally {
    await h.close()
  }
})

test('a missing probe and a probe-reported empty read project distinct absent causes', async () => {
  // deepinfra is a plugin extra route with no usage probe at all: the card must
  // read "no usage endpoint", not "the read failed" (#62).
  const h = await harness()
  try {
    await h.service.addExtraProvider('deepinfra', 'main', 'sk-deepinfra')
    const state = await h.service.quotaRefresh('deepinfra')
    const row = keyRows(state, 'deepinfra')[0]!
    assert.equal(row.quota?.status, 'absent')
    assert.equal(row.quota?.absentCause, 'no-probe')
  } finally {
    await h.close()
  }

  // The same status from a probe that ran and got a 404 keeps its own cause.
  const probed = await harnessWithManagedAnthropic()
  try {
    await probed.service.addKey('anthropic', 'Primary', 'sk-ant-api')
    probed.service.quotaFetch = quotaFetchStub({ message: 'not found' }, { status: 404 })
    const state = await probed.service.quotaRefresh('anthropic')
    const row = keyRows(state, 'anthropic').find(candidate => candidate.alias === 'Primary')!
    assert.equal(row.quota?.status, 'absent')
    assert.equal(row.quota?.absentCause, 'reported-nothing')
  } finally {
    await probed.close()
  }
})

test('a directory without devin still yields the devin transport view', async () => {
  // The transports plugin withdraws a route with no credential record from
  // the configurable-provider directory; `buildState` unions the package's
  // static list back in so the card and its sign-in button survive.
  const h = await harness(undefined, ['devin'])
  try {
    const view = h.service.buildState().providers.find(entry => entry.provider === 'devin')
    assert.ok(view, 'the devin view must exist')
    assert.equal(view.transport, true)
    assert.equal(view.origin, 'plugin')
    assert.equal(view.supported, false)
    assert.equal(view.accountSupported, false)
    assert.equal(view.managed, false)
    assert.equal(view.configured, false)
    assert.equal(view.active, false)
    assert.equal(view.status, 'unmanaged')
    assert.equal(view.keyCount, 0)
    assert.deepEqual(view.keys, [])
    assert.deepEqual(view.models, [])
    assert.equal(view.displayName, 'Devin')
    assert.equal(view.settingsNs, 'llm-omp-transports')
    assert.deepEqual(view.settingsPath, ['providers', 'devin'])
    assert.match(view.reason ?? '', /transport plugin/)
  } finally {
    await h.close()
  }
})

test('a directory with devin yields exactly one devin transport view', async () => {
  const h = await harness()
  try {
    const views = h.service.buildState().providers.filter(entry => entry.provider === 'devin' && entry.transport === true)
    assert.equal(views.length, 1)
  } finally {
    await h.close()
  }
})

/**
 * The foreign-projection shape used by the quota matrix tests: a managed
 * anthropic provider whose only row is an OAuth account. The row's own grant
 * reference is configurable (unreadable by default) and so is the provider's
 * live projection record, so every row of the behaviour matrix is expressible.
 */
interface ForeignQuotaFixture {
  h: Harness
  service: KeysManagerService
  /** The pool row's grant reference; unreadable unless `poolGrant` was given. */
  deadRef: string
  /** Every vendor read the quota probe attempted, in order. */
  fetched: Array<{ url: string; authorization?: string }>
}

async function foreignQuotaFixture(options: {
  poolGrant?: FakeCredentialRecord
  projection?: FakeCredentialRecord
  /** First N reads of the pool grant throw (a transient store failure). */
  poolReadFailures?: number
  /** First N reads of the projection record throw. */
  projectionReadFailures?: number
  /** Vendor answer for probes; 401 exercises a refused projection token. */
  fetchStatus?: number
  /** The OAuth row's stored token expiry (`oauth.expiresAt`). */
  rowExpiresAt?: number
} = {}): Promise<ForeignQuotaFixture> {
  const h = await harness()
  await h.service.adoptProvider('anthropic')
  const deadRef = 'keys-manager/anthropic-dead00000000'
  const managed = h.store.provider('anthropic')!
  // Replace whatever adoption imported with the single OAuth row under test.
  managed.keys = [
    accountRow({
      provider: 'anthropic',
      accountId: 'acc-pool',
      grantRef: deadRef,
      ...(options.rowExpiresAt === undefined ? {} : { expiresAt: options.rowExpiresAt }),
    }),
  ]
  if (options.poolGrant !== undefined) h.credentials.records.set(deadRef, options.poolGrant)
  // The route IS served: a projection grant exists under the pi-ai record key
  // and nothing in it matches the pool row (different refresh, no
  // accountId/email), so hydration classifies the provider as foreign.
  if (options.projection !== undefined) h.credentials.records.set(GRANT_KEY, options.projection)
  h.store.touch()

  // A restarted service hydrates ownership from the records written above.
  const service = new KeysManagerService(h.ctx as unknown as HostContext, h.store)
  service.settings = h.settings
  service.attachCredentials(h.credentials.raw)
  await (service as unknown as { projectionHydration: Promise<void> }).projectionHydration

  // Hydration above must see the real records, so transient read failures are
  // injected afterwards: only the quota path observes them.
  if ((options.poolReadFailures ?? 0) > 0 || (options.projectionReadFailures ?? 0) > 0) {
    const realRead = h.credentials.raw.readRecord.bind(h.credentials.raw)
    let poolLeft = options.poolReadFailures ?? 0
    let projectionLeft = options.projectionReadFailures ?? 0
    h.credentials.raw.readRecord = async (key: string): Promise<FakeCredentialRecord | undefined> => {
      if (key === deadRef && poolLeft > 0) {
        poolLeft -= 1
        throw new Error('credential store unavailable')
      }
      if (key === GRANT_KEY && projectionLeft > 0) {
        projectionLeft -= 1
        throw new Error('credential store unavailable')
      }
      return realRead(key)
    }
  }

  const fetched: Array<{ url: string; authorization?: string }> = []
  service.quotaFetch = (async (input: string | URL | Request, init?: RequestInit) => {
    const headers = (init?.headers ?? {}) as Record<string, string>
    fetched.push({
      url: String(input),
      ...(headers.Authorization === undefined ? {} : { authorization: headers.Authorization }),
    })
    return new Response(
      JSON.stringify({ five_hour: { utilization: 10, resets_at: '2026-01-01T00:00:00.000Z' } }),
      { status: options.fetchStatus ?? 200, headers: { 'content-type': 'application/json' } },
    )
  }) as typeof fetch
  return { h, service, deadRef, fetched }
}

function quotaRowOf(state: StateView): KeyView {
  return state.providers
    .find(provider => provider.provider === 'anthropic')!
    .keys.find(key => key.kind === 'oauth')!
}

function isForeign(service: KeysManagerService): boolean {
  return (service as unknown as { foreignProjections: Set<string> }).foreignProjections.has('anthropic')
}

test('quota matrix: a readable pool grant keeps using the pool token', async () => {
  const { h, service, fetched } = await foreignQuotaFixture({
    poolGrant: { kind: 'grant', payload: { type: 'oauth', refresh: 'rt-pool', access: 'at-pool' } },
    projection: { kind: 'grant', payload: { type: 'oauth', refresh: 'rt-native-foreign', access: 'at-native-foreign' } },
  })
  try {
    const row = quotaRowOf(await service.quotaRefresh('anthropic'))
    assert.equal(row.quota?.status, 'ok')
    assert.deepEqual(row.quota?.windows.map(window => window.id), ['session'])
    assert.equal(fetched.length, 1)
    assert.equal(fetched[0]!.authorization, 'Bearer at-pool')
  } finally {
    await h.close()
  }
})

test('quota matrix: an unreadable pool grant falls back to the serving projection', async () => {
  const { h, service, fetched, deadRef } = await foreignQuotaFixture({
    projection: { kind: 'grant', payload: { type: 'oauth', refresh: 'rt-native-foreign', access: 'at-native-foreign' } },
  })
  try {
    // Fixture proof: the projection exists and no pool row owns it.
    assert.equal(isForeign(service), true, 'the fixture must classify anthropic as a foreign projection')
    assert.equal(h.credentials.records.has(deadRef), false)

    const row = quotaRowOf(await service.quotaRefresh('anthropic'))
    // The probe reads the credential that actually serves the route.
    assert.equal(row.quota?.status, 'ok')
    assert.deepEqual(row.quota?.windows.map(window => window.id), ['session'])
    assert.equal(fetched.length, 1)
    assert.equal(fetched[0]!.url, 'https://api.anthropic.com/api/oauth/usage')
    assert.equal(fetched[0]!.authorization, 'Bearer at-native-foreign')
  } finally {
    await h.close()
  }
})

test('quota matrix: an unreadable projection reports natively-managed, not sign-in-again', async () => {
  const { h, service, fetched } = await foreignQuotaFixture({
    projection: { kind: 'grant', payload: { type: 'unknown-shape' } },
  })
  try {
    assert.equal(isForeign(service), true)
    const row = quotaRowOf(await service.quotaRefresh('anthropic'))
    assert.equal(row.quota?.status, 'natively-managed')
    assert.deepEqual(row.quota?.windows, [])
    assert.equal(fetched.length, 0)
  } finally {
    await h.close()
  }
})

test('quota matrix: a projection read that keeps throwing is transient, never sign-in-again', async () => {
  // The record must exist for the route to be classified foreign (hydration
  // reads it before the failure is injected). Both reads of this refresh throw,
  // so the retry cannot rescue it: a store failure is not an auth fact.
  const { h, service, fetched } = await foreignQuotaFixture({
    projection: { kind: 'grant', payload: { type: 'oauth', refresh: 'rt-native-foreign', access: 'at-native-foreign' } },
    projectionReadFailures: 2,
  })
  try {
    const touch = vi.spyOn(h.store, 'touch')
    const row = quotaRowOf(await service.quotaRefresh('anthropic'))
    assert.equal(row.quota?.status, 'error')
    assert.equal(fetched.length, 0)
    assert.equal(touch.mock.calls.length, 0)
    touch.mockRestore()
  } finally {
    await h.close()
  }
})

test('quota matrix: a refused projection token reports natively-managed', async () => {
  const { h, service, fetched } = await foreignQuotaFixture({
    // The pool row's own grant stays unreadable, so the projection serves it —
    // and the vendor refuses that token.
    projection: { kind: 'grant', payload: { type: 'oauth', refresh: 'rt-native-foreign', access: 'at-native-foreign' } },
    fetchStatus: 401,
  })
  try {
    const row = quotaRowOf(await service.quotaRefresh('anthropic'))
    // Re-signing-in the pool row cannot fix a projection token, so this must
    // not become "sign in again" (PR review finding 1).
    assert.equal(row.quota?.status, 'natively-managed')
    assert.deepEqual(row.quota?.windows, [])
    assert.equal(fetched.length, 1)
    assert.equal(fetched[0]!.authorization, 'Bearer at-native-foreign')
  } finally {
    await h.close()
  }
})

test('quota matrix: a pool read that keeps throwing on a non-foreign route reports a transient error', async () => {
  // The projection record exists but its `accountId` matches the pool row, so
  // hydration treats that row as the owner (not foreign). The fallback must not
  // run: the projection's credential would be misattributed to this row.
  const { h, service, fetched } = await foreignQuotaFixture({
    poolGrant: { kind: 'grant', payload: { type: 'oauth', refresh: 'rt-pool', access: 'at-pool' } },
    projection: {
      kind: 'grant',
      payload: { type: 'oauth', refresh: 'rt-native-foreign', access: 'at-native-foreign', accountId: 'acc-pool' },
    },
    poolReadFailures: 2,
  })
  try {
    assert.equal(isForeign(service), false)
    const row = quotaRowOf(await service.quotaRefresh('anthropic'))
    // A store that kept failing says nothing about the credential; the
    // projection is still never borrowed for a non-foreign route.
    assert.equal(row.quota?.status, 'error')
    assert.equal(fetched.length, 0)
  } finally {
    await h.close()
  }
})

test('quota matrix: a foreign route never borrows the projection when the pool read keeps throwing', async () => {
  const { h, service, fetched } = await foreignQuotaFixture({
    poolGrant: { kind: 'grant', payload: { type: 'oauth', refresh: 'rt-pool', access: 'at-pool' } },
    projection: { kind: 'grant', payload: { type: 'oauth', refresh: 'rt-native-foreign', access: 'at-native-foreign' } },
    poolReadFailures: 2,
  })
  try {
    assert.equal(isForeign(service), true)
    // A store failure is transient; substituting another account's credential
    // would misattribute its usage to this row.
    const first = quotaRowOf(await service.quotaRefresh('anthropic'))
    assert.equal(first.quota?.status, 'error')
    assert.equal(fetched.length, 0)
  } finally {
    await h.close()
  }
})

test('quota matrix: a foreign route recovers from a transient read failure to ok', async () => {
  const { h, service, fetched } = await foreignQuotaFixture({
    poolGrant: { kind: 'grant', payload: { type: 'oauth', refresh: 'rt-pool', access: 'at-pool' } },
    projection: { kind: 'grant', payload: { type: 'oauth', refresh: 'rt-native-foreign', access: 'at-native-foreign' } },
    poolReadFailures: 2,
  })
  try {
    const degraded = quotaRowOf(await service.quotaRefresh('anthropic'))
    assert.equal(degraded.quota?.status, 'error')
    // Past the cache's failure backoff (cleared here instead of sleeping).
    ;(service as unknown as { quotaCaches: Map<string, unknown> }).quotaCaches.delete('anthropic')
    const recovered = quotaRowOf(await service.quotaRefresh('anthropic'))
    assert.equal(recovered.quota?.status, 'ok')
    // The recovered read shows the same window identity as before, not just the
    // right bearer token.
    assert.deepEqual(recovered.quota?.windows.map(window => window.id), ['session'])
    assert.equal(fetched.at(-1)?.authorization, 'Bearer at-pool')
  } finally {
    await h.close()
  }
})

test('quota matrix: an expired pool credential reports natively-managed on 401', async () => {
  const { h, service, fetched } = await foreignQuotaFixture({
    poolGrant: { kind: 'grant', payload: { type: 'oauth', refresh: 'rt-pool', access: 'at-pool' } },
    rowExpiresAt: Date.now() - 60_000,
    fetchStatus: 401,
  })
  try {
    const touch = vi.spyOn(h.store, 'touch')
    const row = quotaRowOf(await service.quotaRefresh('anthropic'))
    // Only pi-ai refreshes this token (on model traffic), so telling the user
    // to sign in again would be a prompt they cannot satisfy here.
    assert.equal(row.quota?.status, 'natively-managed')
    assert.deepEqual(row.quota?.windows, [])
    assert.equal(fetched.length, 1)
    assert.equal(fetched[0]!.authorization, 'Bearer at-pool')
    assert.equal(touch.mock.calls.length, 0)
    touch.mockRestore()
  } finally {
    await h.close()
  }
})

test('quota matrix: a fresh payload expiry outranks a past row timestamp', async () => {
  const { h, service, fetched } = await foreignQuotaFixture({
    poolGrant: {
      kind: 'grant',
      payload: { type: 'oauth', refresh: 'rt-pool', access: 'at-pool', expires: Date.now() + 3_600_000 },
    },
    rowExpiresAt: Date.now() - 60_000,
    fetchStatus: 401,
  })
  try {
    const touch = vi.spyOn(h.store, 'touch')
    const row = quotaRowOf(await service.quotaRefresh('anthropic'))
    // The token the vendor actually saw is fresh, so the refusal is real and
    // actionable; the stale row timestamp must not mask it.
    assert.equal(row.quota?.status, 'unauthorized')
    assert.equal(fetched.length, 1)
    assert.equal(touch.mock.calls.length, 0)
    touch.mockRestore()
  } finally {
    await h.close()
  }
})

test('quota matrix: a past payload expiry outranks a future row timestamp', async () => {
  const { h, service } = await foreignQuotaFixture({
    poolGrant: {
      kind: 'grant',
      payload: { type: 'oauth', refresh: 'rt-pool', access: 'at-pool', expires: Date.now() - 60_000 },
    },
    rowExpiresAt: Date.now() + 3_600_000,
    fetchStatus: 401,
  })
  try {
    const row = quotaRowOf(await service.quotaRefresh('anthropic'))
    // The payload is the credential that was used: it expired, so the honest
    // label is "managed natively", never a sign-in prompt.
    assert.equal(row.quota?.status, 'natively-managed')
  } finally {
    await h.close()
  }
})

test('quota matrix: agreeing payload and row expiry keep the existing label', async () => {
  const { h, service } = await foreignQuotaFixture({
    poolGrant: {
      kind: 'grant',
      payload: { type: 'oauth', refresh: 'rt-pool', access: 'at-pool', expires: Date.now() - 120_000 },
    },
    rowExpiresAt: Date.now() - 60_000,
    fetchStatus: 401,
  })
  try {
    const row = quotaRowOf(await service.quotaRefresh('anthropic'))
    assert.equal(row.quota?.status, 'natively-managed')
  } finally {
    await h.close()
  }
})

test('quota matrix: an unexpired pool credential keeps the unauthorized state on 401', async () => {
  const { h, service, fetched } = await foreignQuotaFixture({
    poolGrant: { kind: 'grant', payload: { type: 'oauth', refresh: 'rt-pool', access: 'at-pool' } },
    rowExpiresAt: Date.now() + 3_600_000,
    fetchStatus: 401,
  })
  try {
    const row = quotaRowOf(await service.quotaRefresh('anthropic'))
    // A live token refused by the vendor is a real auth problem: actionable.
    assert.equal(row.quota?.status, 'unauthorized')
    assert.equal(fetched.length, 1)
  } finally {
    await h.close()
  }
})

test('quota matrix: a missing expiresAt keeps the conservative unauthorized state', async () => {
  const { h, service } = await foreignQuotaFixture({
    poolGrant: { kind: 'grant', payload: { type: 'oauth', refresh: 'rt-pool', access: 'at-pool' } },
    fetchStatus: 401,
  })
  try {
    const row = quotaRowOf(await service.quotaRefresh('anthropic'))
    // Older rows carry no expiry; never guess "expired" from a missing value.
    assert.equal(row.quota?.status, 'unauthorized')
  } finally {
    await h.close()
  }
})

test('quota matrix: no projection at all keeps the unauthorized state', async () => {
  const { h, service, fetched } = await foreignQuotaFixture()
  try {
    assert.equal(isForeign(service), false, 'no projection record means no foreign classification')
    const row = quotaRowOf(await service.quotaRefresh('anthropic'))
    assert.equal(row.quota?.status, 'unauthorized')
    assert.deepEqual(row.quota?.windows, [])
    assert.equal(fetched.length, 0)
  } finally {
    await h.close()
  }
})

/**
 * Quota-aware ranking (issue #22, ranking half). The tests seed the runtime
 * quota cache directly: no probe runs, and `selectKey` reads the same snapshot
 * the card would.
 */
async function seedQuotaSnapshots(
  h: Harness,
  provider: string,
  snapshots: Record<string, QuotaWindow[]>,
): Promise<void> {
  const cache = new QuotaCache({ now: () => Date.now() })
  for (const [keyId, windows] of Object.entries(snapshots)) {
    await cache.get(provider, keyId, async () => ({ status: 'ok', fetchedAt: Date.now(), windows }))
  }
  ;(h.service as unknown as { quotaCaches: Map<string, QuotaCache> }).quotaCaches.set(provider, cache)
}

const QUOTA_DAY = 24 * 60 * 60 * 1000

/**
 * Seed one stale last-good snapshot (what the cache serves for up to 24 h
 * after a failed probe) next to a fresh one, through the real cache API.
 */
async function seedStaleQuotaSnapshot(
  h: Harness,
  provider: string,
  staleKeyId: string,
  staleWindows: QuotaWindow[],
  freshKeyId: string,
  freshWindows: QuotaWindow[],
): Promise<void> {
  const clock = { value: 1_700_000_000_000 }
  const cache = new QuotaCache({ now: () => clock.value })
  await cache.get(provider, staleKeyId, async () => ({ status: 'ok', fetchedAt: 0, windows: staleWindows }))
  // Past the server's maximum freshness (375 s): the next load runs and fails,
  // so the cache answers the last-good snapshot flagged `stale`.
  clock.value += 400_000
  await cache.get(provider, staleKeyId, async () => ({ status: 'error', fetchedAt: 0, windows: [] }))
  await cache.get(provider, freshKeyId, async () => ({ status: 'ok', fetchedAt: 0, windows: freshWindows }))
  ;(h.service as unknown as { quotaCaches: Map<string, QuotaCache> }).quotaCaches.set(provider, cache)
}

test('quota ranking selects the key whose weekly quota resets soonest', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    const provider = h.store.provider('zai-coding-cn')!
    const [first, second] = provider.keys
    const now = Date.now()
    await seedQuotaSnapshots(h, 'zai-coding-cn', {
      [first.id]: [{ id: 'week', usedFraction: 0.4, resetsAt: now + 7 * QUOTA_DAY }],
      [second.id]: [{ id: 'week', usedFraction: 0.4, resetsAt: now + 2 * QUOTA_DAY }],
    })

    const selection = await h.service.selectKey('zai-coding-cn', 'session-quota-order')
    // Leftover quota that resets first is the first to waste.
    assert.equal(selection.key?.id, second.id)
  } finally {
    await h.close()
  }
})

test('quota ranking leaves a route without snapshots on plain cursor rotation', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    const provider = h.store.provider('zai-coding-cn')!
    const [first, second] = provider.keys

    const a = await h.service.selectKey('zai-coding-cn', 'session-plain-a')
    const b = await h.service.selectKey('zai-coding-cn', 'session-plain-b')
    // Exactly what the pristine round-robin fixture asserts.
    assert.equal(a.key?.id, first.id)
    assert.equal(b.key?.id, second.id)
  } finally {
    await h.close()
  }
})

test('quota ranking drops a sticky binding that falls outside tiers 0-1 and rebinds', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    const provider = h.store.provider('zai-coding-cn')!
    const [first, second] = provider.keys
    const now = Date.now()
    // Only the first key reports usable quota; the bound key ranks unknown.
    await seedQuotaSnapshots(h, 'zai-coding-cn', {
      [first.id]: [{ id: 'week', usedFraction: 0.2, resetsAt: now + QUOTA_DAY }],
    })
    h.store.bind('session-stale-binding', 'zai-coding-cn', second.id)

    const selection = await h.service.selectKey('zai-coding-cn', 'session-stale-binding')
    assert.equal(selection.key?.id, first.id)
    // The request rebound the session to the key it actually used.
    assert.equal(h.store.binding('session-stale-binding', 'zai-coding-cn')?.keyId, first.id)
  } finally {
    await h.close()
  }
})

test('quota ranking never selects a cooling key', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    const provider = h.store.provider('zai-coding-cn')!
    const [first, second] = provider.keys
    const now = Date.now()
    await seedQuotaSnapshots(h, 'zai-coding-cn', {
      [first.id]: [{ id: 'week', usedFraction: 0.1, resetsAt: now + QUOTA_DAY }],
      [second.id]: [{ id: 'week', usedFraction: 0.9, resetsAt: now + 2 * QUOTA_DAY }],
    })
    // The best-ranked key is resting: cooldown stays a hard exclusion.
    first.cooldownUntil = now + 5 * 60 * 1000
    h.store.touch()

    const selection = await h.service.selectKey('zai-coding-cn', 'session-cooling')
    assert.equal(selection.key?.id, second.id)
  } finally {
    await h.close()
  }
})

test('quota ranking failover skips the key it already tried', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    const provider = h.store.provider('zai-coding-cn')!
    const [first, second] = provider.keys
    const now = Date.now()
    await seedQuotaSnapshots(h, 'zai-coding-cn', {
      [first.id]: [{ id: 'week', usedFraction: 0.1, resetsAt: now + QUOTA_DAY }],
      [second.id]: [{ id: 'week', usedFraction: 0.2, resetsAt: now + 2 * QUOTA_DAY }],
    })

    const pick = (h.service as unknown as {
      pickRanked: (record: ProviderRecord, at: number, tried?: ReadonlySet<string>) => KeyRecord | undefined
    }).pickRanked.bind(h.service)
    // The first pick follows the ranking; the retry loop walks past it.
    assert.equal(pick(provider, now)?.id, first.id)
    assert.equal(pick(provider, now, new Set([first.id]))?.id, second.id)
    assert.equal(pick(provider, now, new Set([first.id, second.id])), undefined)
  } finally {
    await h.close()
  }
})

test('quota ranking ignores a stale last-good snapshot instead of trusting it', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    const provider = h.store.provider('zai-coding-cn')!
    const [first, second] = provider.keys
    const now = Date.now()
    await seedStaleQuotaSnapshot(
      h,
      'zai-coding-cn',
      first.id,
      // Would be tier 0 on its own: 10% used, soonest reset.
      [{ id: 'week', usedFraction: 0.1, resetsAt: now + QUOTA_DAY }],
      second.id,
      // A fresh, weaker signal: session below 90% is tier 1.
      [{ id: 'session', usedFraction: 0.2, resetsAt: now + 2 * QUOTA_DAY }],
    )

    const selection = await h.service.selectKey('zai-coding-cn', 'session-stale-snapshot')
    // The stale row ranks unknown; the live session row wins.
    assert.equal(selection.key?.id, second.id)
  } finally {
    await h.close()
  }
})

test('quota ranking lets an exhausted sticky binding yield to unknown siblings', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    const provider = h.store.provider('zai-coding-cn')!
    const [first, second] = provider.keys
    const now = Date.now()
    // The bound key is exhausted (tier 3); its only sibling has no snapshot.
    await seedQuotaSnapshots(h, 'zai-coding-cn', {
      [second.id]: [{ id: 'week', usedFraction: 1, resetsAt: now + QUOTA_DAY }],
    })
    h.store.bind('session-exhausted-binding', 'zai-coding-cn', second.id)

    const selection = await h.service.selectKey('zai-coding-cn', 'session-exhausted-binding')
    // The exhausted account must not own the session while the sibling is unknown.
    assert.equal(selection.key?.id, first.id)
    assert.equal(h.store.binding('session-exhausted-binding', 'zai-coding-cn')?.keyId, first.id)
  } finally {
    await h.close()
  }
})

test('quota ranking keeps a sticky binding when every candidate is unknown', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    const provider = h.store.provider('zai-coding-cn')!
    const [, second] = provider.keys
    h.store.bind('session-unknown-binding', 'zai-coding-cn', second.id)

    const selection = await h.service.selectKey('zai-coding-cn', 'session-unknown-binding')
    // No quota signal at all: the pre-ranking sticky behaviour is unchanged.
    assert.equal(selection.key?.id, second.id)
    assert.equal(h.store.binding('session-unknown-binding', 'zai-coding-cn')?.keyId, second.id)
  } finally {
    await h.close()
  }
})

test('quota ranking retries across tiers instead of falling back to cursor rotation', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'c', 'sk-c')
    await h.service.addKey('zai-coding-cn', 'b', 'sk-b')
    const provider = h.store.provider('zai-coding-cn')!
    // Array order [A, C, B]: after A is picked, plain cursor rotation would
    // resume at C. Ranked order is A (tier 0), B (tier 1), C (tier 2).
    // The starting cursor is deliberately non-zero, so the asserted value after
    // selecting B (0) cannot also be the untouched initial value.
    const [a, c, b] = provider.keys
    provider.keys = [a, c, b]
    provider.cursor = 1
    h.store.touch()

    const now = Date.now()
    await seedQuotaSnapshots(h, 'zai-coding-cn', {
      [a.id]: [{ id: 'week', usedFraction: 0.5, resetsAt: now + QUOTA_DAY }],
      [b.id]: [{ id: 'session', usedFraction: 0.2, resetsAt: now + 2 * QUOTA_DAY }],
      // C deliberately has no snapshot: tier 2, next in cursor order after A.
    })

    // A's credential is missing (the fixture's own failure seam), so the
    // exclusive loop has to continue past the tier-0 key for its retry.
    h.credentials.refs.delete(a.ref)

    const selection = await h.service.selectKey('zai-coding-cn', 'session-mixed-tier')

    // 1) The tier-0 key was probed first and marked missing — had B been tried
    // first it would have answered and A would never be touched.
    assert.equal(a.valueMissing, true)
    // 2) The retry landed on B (tier 1), not on C (tier 2) — the key plain
    // cursor rotation would have returned after A.
    assert.equal(selection.key?.id, b.id)
    // 3) The selected row's own credential value is what the caller gets.
    assert.equal(selection.value, 'sk-b')
    // 4) C was never selected: plain cursor rotation would have consumed it.
    assert.equal(c.lastUsedAt, 0)
    assert.equal(c.totalUses, 0)
    // 5) The cursor advanced past B, the same formula pickRoundRobin uses, and
    // differs from the initial 1 — an implementation that leaves the cursor
    // alone cannot pass.
    const index = provider.keys.findIndex(candidate => candidate.id === b.id)
    assert.equal(provider.cursor, (index + 1) % provider.keys.length)
    assert.notEqual(provider.cursor, 1)
  } finally {
    await h.close()
  }
})

test('quota refresh replaces a cached ok reading once the credential expires', async () => {
  const { h, rowId, grantRef } = await harnessWithSeededAccount()
  try {
    const provider = h.store.provider('anthropic')!
    const row = provider.keys.find(candidate => candidate.id === rowId)!
    // A cached `ok` reading for this row, produced by an earlier successful probe.
    const clock = { value: Date.now() }
    const cache = new QuotaCache({ now: () => clock.value })
    await cache.get('anthropic', row.id, async () => ({
      status: 'ok',
      fetchedAt: 0,
      windows: [{ id: 'week', usedFraction: 0.4, resetsAt: Date.now() + 86_400_000 }],
    }))
    ;(h.service as unknown as { quotaCaches: Map<string, QuotaCache> }).quotaCaches.set('anthropic', cache)

    // The grant payload that served the probe is now expired, and the vendor
    // refuses it. The row timestamp agrees, but the payload is authoritative.
    const stored = h.credentials.records.get(grantRef)!
    ;(stored.payload as Record<string, unknown>).expires = Date.now() - 60_000
    h.service.quotaFetch = (async () => new Response(
      JSON.stringify({ error: { type: 'invalid_authentication_error' } }),
      { status: 401, headers: { 'content-type': 'application/json' } },
    )) as typeof fetch
    // Past the cache's freshness window, so the read actually runs.
    clock.value += 400_000

    const state = await h.service.quotaRefresh('anthropic')
    const view = state.providers
      .find(candidate => candidate.provider === 'anthropic')!
      .keys.find(candidate => candidate.id === rowId)!
    // The deterministic credential fact replaces the cached numbers, so the
    // client's cadence can actually surface it.
    assert.equal(view.quota?.status, 'natively-managed')
    assert.deepEqual(view.quota?.windows, [])
  } finally {
    await h.close()
  }
})

test('quota matrix: a pool read that throws once retries and uses the pool token', async () => {
  const { h, service, fetched } = await foreignQuotaFixture({
    poolGrant: { kind: 'grant', payload: { type: 'oauth', refresh: 'rt-pool', access: 'at-pool' } },
    projection: { kind: 'grant', payload: { type: 'oauth', refresh: 'rt-native-foreign', access: 'at-native-foreign' } },
    poolReadFailures: 1,
  })
  try {
    const row = quotaRowOf(await service.quotaRefresh('anthropic'))
    // The transient throw was retried in place: the pool credential is used,
    // never the projection fallback.
    assert.equal(row.quota?.status, 'ok')
    assert.equal(fetched.length, 1)
    assert.equal(fetched[0]!.authorization, 'Bearer at-pool')
  } finally {
    await h.close()
  }
})

test('quota matrix: a store that keeps throwing reports a transient error and keeps last-good', async () => {
  const { h, rowId, grantRef } = await harnessWithSeededAccount()
  try {
    const row = h.store.provider('anthropic')!.keys.find(candidate => candidate.id === rowId)!
    // A cached ok reading exists for this row.
    const clock = { value: Date.now() }
    const cache = new QuotaCache({ now: () => clock.value })
    await cache.get('anthropic', row.id, async () => ({
      status: 'ok',
      fetchedAt: 0,
      windows: [{ id: 'week', usedFraction: 0.4, resetsAt: Date.now() + 86_400_000 }],
    }))
    ;(h.service as unknown as { quotaCaches: Map<string, QuotaCache> }).quotaCaches.set('anthropic', cache)

    // The credential store is unavailable for the rest of this refresh.
    const touch = vi.spyOn(h.store, 'touch')
    const raw = h.credentials.raw
    const realRead = raw.readRecord.bind(raw)
    raw.readRecord = async (key: string): Promise<FakeCredentialRecord | undefined> => {
      if (key === grantRef) throw new Error('credential store unavailable')
      return realRead(key)
    }
    clock.value += 400_000

    const state = await h.service.quotaRefresh('anthropic')
    const view = state.providers
      .find(candidate => candidate.provider === 'anthropic')!
      .keys.find(candidate => candidate.id === rowId)!
    // A transient read failure is not an auth fact: the numbers stay (stale),
    // and the card has no reason to prompt a sign-in.
    assert.equal(view.quota?.status, 'ok')
    assert.equal(view.quota?.stale, true)
    assert.ok((view.quota?.windows.length ?? 0) > 0)
    assert.equal(touch.mock.calls.length, 0)
    touch.mockRestore()
    assert.equal(cache.peek('anthropic', row.id)?.status, 'ok')
  } finally {
    await h.close()
  }
})

test('quota refresh evicts a removed key and a released provider', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    const provider = h.store.provider('zai-coding-cn')!
    const [first, second] = provider.keys
    const now = Date.now()
    await seedQuotaSnapshots(h, 'zai-coding-cn', {
      [first.id]: [{ id: 'week', usedFraction: 0.4, resetsAt: now + QUOTA_DAY }],
      [second.id]: [{ id: 'week', usedFraction: 0.4, resetsAt: now + 2 * QUOTA_DAY }],
    })
    const caches = (h.service as unknown as { quotaCaches: Map<string, import('../src/quota/cache').QuotaCache> }).quotaCaches
    assert.notEqual(caches.get('zai-coding-cn')?.peek('zai-coding-cn', second.id), undefined)

    // The row is deleted, the next refresh must not keep its snapshot.
    await h.service.deleteKey('zai-coding-cn', second.id)
    await h.service.quotaRefresh('zai-coding-cn')
    assert.equal(caches.get('zai-coding-cn')?.peek('zai-coding-cn', second.id), undefined)
    assert.notEqual(caches.get('zai-coding-cn')?.peek('zai-coding-cn', first.id), undefined)

    // Releasing the provider drops the whole cache.
    await h.service.releaseProvider('zai-coding-cn')
    await h.service.quotaRefresh('zai-coding-cn')
    assert.equal(caches.has('zai-coding-cn'), false)
  } finally {
    await h.close()
  }
})

test('quota refresh never exceeds the probe concurrency cap', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    for (let index = 0; index < 11; index += 1) {
      await h.service.addKey('zai-coding-cn', `extra-${index}`, `sk-extra-${index}`)
    }
    const provider = h.store.provider('zai-coding-cn')!
    assert.equal(provider.keys.length, 12)

    let active = 0
    let peak = 0
    h.service.quotaFetch = (async () => {
      active += 1
      peak = Math.max(peak, active)
      await new Promise(resolve => setTimeout(resolve, 5))
      active -= 1
      return new Response(
        JSON.stringify({ five_hour: { utilization: 10, resets_at: '2026-01-01T00:00:00.000Z' } }),
        { status: 200, headers: { 'content-type': 'application/json' } },
      )
    }) as typeof fetch

    await h.service.quotaRefresh('zai-coding-cn')
    // Four rows at a time, twelve rows: the cap holds for the whole refresh.
    assert.equal(peak, 4)
  } finally {
    await h.close()
  }
})

test('a fresh cache entry performs no credential read at all', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    h.service.quotaFetch = (async () => new Response(
      JSON.stringify({ five_hour: { utilization: 10, resets_at: '2026-01-01T00:00:00.000Z' } }),
      { status: 200, headers: { 'content-type': 'application/json' } },
    )) as typeof fetch
    await h.service.quotaRefresh('zai-coding-cn')

    // Second refresh inside the TTL: the loader never runs, so no credential is
    // looked up at all. The fake store reads through these maps, so spying on
    // them observes the real read path (the service captured its resolve
    // reference at attach time, so wrapping `raw.resolve` would not).
    const refLookups = vi.spyOn(h.credentials.refs, 'get')
    const recordLookups = vi.spyOn(h.credentials.records, 'get')
    await h.service.quotaRefresh('zai-coding-cn')
    assert.equal(refLookups.mock.calls.length, 0)
    assert.equal(recordLookups.mock.calls.length, 0)
    refLookups.mockRestore()
    recordLookups.mockRestore()
  } finally {
    await h.close()
  }
})

/**
 * Factory Droid usage through the transport seam (`I-000317`).
 *
 * The route's grant lives on `llm-omp-transports/factory-droid`; the quota path
 * reads it, probes once, and never writes. No pool record and no pi-ai
 * projection may appear.
 */
const FACTORY_SCOPE = 'llm-omp-transports/factory-droid'
const FACTORY_FLOW = {
  key: FACTORY_SCOPE,
  label: 'Factory Droid',
  methods: [{ id: 'oauth', label: 'Sign in with Factory Droid' }],
}

function factoryGrant(overrides: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    access: 'factory-access',
    refresh: 'factory-refresh',
    expires: Date.now() + 3_600_000,
    orgId: 'org-42',
    region: 'global',
    ...overrides,
  }
}

function factoryHarness(): Promise<Harness> {
  return harness([...piAiFlows(), FACTORY_FLOW])
}

/** A Factory billing response with a live five-hour and weekly window. */
function factoryLimits(): string {
  const now = Date.now()
  return JSON.stringify({
    usesTokenRateLimitsBilling: true,
    limits: {
      standard: {
        fiveHour: { usedPercent: 40, windowEnd: new Date(now + 3_600_000).toISOString() },
        weekly: { usedPercent: 90, windowEnd: new Date(now + 86_400_000).toISOString() },
      },
    },
  })
}

test('quota refresh reads a transport route grant and reports its windows', async () => {
  const h = await factoryHarness()
  try {
    h.credentials.records.set(FACTORY_SCOPE, { kind: 'grant', payload: factoryGrant() })
    let authorization = ''
    let org = ''
    h.service.quotaFetch = (async (_url: string, init: RequestInit) => {
      const headers = init.headers as Record<string, string>
      authorization = headers.Authorization ?? ''
      org = headers['X-Factory-Org-Id'] ?? ''
      return new Response(factoryLimits(), { status: 200, headers: { 'content-type': 'application/json' } })
    }) as typeof fetch

    const state = await h.service.quotaRefresh('factory-droid')
    const account = state.transportAccounts?.find(row => row.id === 'factory-droid')
    assert.equal(account?.scope, FACTORY_SCOPE)
    // The transport route is not a pi-ai pool row; nothing was harvested.
    assert.equal(h.credentials.records.has('llm-pi-ai/factory-droid'), false)
    const provider = state.providers.find(candidate => candidate.provider === 'factory-droid')!
    assert.equal(provider.transport, true)
    assert.equal(provider.keys.length, 0)
    assert.equal(authorization, 'Bearer factory-access')
    assert.equal(org, 'org-42')
    // The snapshot is cached under the transport scope, with the windows the
    // billing payload reported.
    const caches = (h.service as unknown as {
      quotaCaches: Map<string, import('../src/quota/cache').QuotaCache>
    }).quotaCaches
    const cached = caches.get(FACTORY_SCOPE)?.peek(FACTORY_SCOPE, FACTORY_SCOPE)
    assert.equal(cached?.status, 'ok')
    assert.deepEqual(cached?.windows.map(window => window.id), ['session', 'week'])
    assert.equal(cached?.windows[0]!.usedFraction, 0.4)
    assert.equal(cached?.windows[1]!.usedFraction, 0.9)
  } finally {
    await h.close()
  }
})

test('buildState attaches a transport row\'s cached quota and leaves it undefined otherwise', async () => {
  const h = await factoryHarness()
  try {
    h.credentials.records.set(FACTORY_SCOPE, { kind: 'grant', payload: factoryGrant() })
    h.service.quotaFetch = (async () => new Response(factoryLimits(), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    })) as typeof fetch

    // Before any quota read: the row exists with no snapshot.
    await h.service.refreshTransportAccounts()
    const before = h.service.buildState().transportAccounts?.find(row => row.id === 'factory-droid')
    assert.equal(before?.quota, undefined)

    await h.service.quotaRefresh('factory-droid')
    const after = h.service.buildState().transportAccounts?.find(row => row.id === 'factory-droid')
    assert.equal(after?.quota?.status, 'ok')
    assert.deepEqual(after?.quota?.windows.map(window => window.id), ['session', 'week'])
    assert.equal(after?.quota?.windows[0]!.usedFraction, 0.4)
  } finally {
    await h.close()
  }
})

test('a transport snapshot is dropped when the grant is removed or replaced', async () => {
  const h = await factoryHarness()
  try {
    h.credentials.records.set(FACTORY_SCOPE, { kind: 'grant', payload: factoryGrant() })
    h.service.quotaFetch = (async () => new Response(factoryLimits(), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    })) as typeof fetch
    const caches = (h.service as unknown as {
      quotaCaches: Map<string, import('../src/quota/cache').QuotaCache>
    }).quotaCaches

    await h.service.quotaRefresh('factory-droid')
    assert.equal(caches.get(FACTORY_SCOPE)?.peek(FACTORY_SCOPE, FACTORY_SCOPE)?.status, 'ok')

    // Removal: the snapshot described the account that just went away.
    await h.service.removeTransportAccount('factory-droid')
    assert.equal(caches.get(FACTORY_SCOPE), undefined)
    const removed = h.service.buildState().transportAccounts?.find(row => row.id === 'factory-droid')
    assert.equal(removed?.quota, undefined)

    // A committed sign-in is a new account too: drop what the old one cached.
    h.credentials.records.set(FACTORY_SCOPE, { kind: 'grant', payload: factoryGrant() })
    await h.service.quotaRefresh('factory-droid')
    assert.equal(caches.get(FACTORY_SCOPE)?.peek(FACTORY_SCOPE, FACTORY_SCOPE)?.status, 'ok')
    const flows = (h.ctx.authorization as unknown as { begin: (...args: unknown[]) => Promise<unknown> })
    const realBegin = flows.begin
    flows.begin = async () => ({ status: 'authorized' })
    try {
      await h.service.beginTransportLogin('factory-droid')
      await new Promise(resolve => setTimeout(resolve, 0))
    } finally {
      flows.begin = realBegin
    }
    assert.equal(caches.get(FACTORY_SCOPE), undefined)
  } finally {
    await h.close()
  }
})

test('a transport route with no row keeps the clearing early return', async () => {
  const h = await factoryHarness()
  try {
    let called = 0
    h.service.quotaFetch = (async () => {
      called += 1
      return new Response('{}', { status: 200, headers: { 'content-type': 'application/json' } })
    }) as typeof fetch
    const caches = (h.service as unknown as {
      quotaCaches: Map<string, import('../src/quota/cache').QuotaCache>
    }).quotaCaches

    // Seed a snapshot for a route id that has neither a pi-ai record nor a
    // transport row: the early return must delete it, not leave a ghost cache.
    const ghost = new (await import('../src/quota/cache')).QuotaCache({ now: () => 0 })
    await ghost.get('not-a-route', 'not-a-route', async () => ({
      status: 'ok',
      fetchedAt: 0,
      windows: [{ id: 'week', usedFraction: 0.5, resetsAt: 60_000 }],
    }))
    caches.set('not-a-route', ghost)

    const state = await h.service.quotaRefresh('not-a-route')
    assert.equal(called, 0)
    assert.equal(caches.has('not-a-route'), false)
    assert.equal(ghost.peek('not-a-route', 'not-a-route'), undefined)
    assert.equal(state.providers.some(provider => provider.provider === 'not-a-route'), false)
  } finally {
    await h.close()
  }
})

test('a transport usage read never writes: 401 degrades, missing grant is natively managed', async () => {
  const h = await factoryHarness()
  try {
    h.credentials.records.set(FACTORY_SCOPE, { kind: 'grant', payload: factoryGrant() })
    const before = JSON.stringify([...h.credentials.records.entries()])
    const writeCalls: string[] = []
    const realModify = h.credentials.raw.modifyRecord.bind(h.credentials.raw)
    type ModifyArgs = Parameters<typeof realModify>
    h.credentials.raw.modifyRecord = async (...args: ModifyArgs) => {
      writeCalls.push('modifyRecord')
      return realModify(...args)
    }
    const touch = vi.spyOn(h.store, 'touch')

    h.service.quotaFetch = (async () => new Response('{}', { status: 401, headers: { 'content-type': 'application/json' } })) as typeof fetch
    await h.service.quotaRefresh('factory-droid')
    assert.equal(touch.mock.calls.length, 0)
    assert.deepEqual(writeCalls, [])
    assert.equal(JSON.stringify([...h.credentials.records.entries()]), before)
    const caches = (h.service as unknown as {
      quotaCaches: Map<string, import('../src/quota/cache').QuotaCache>
    }).quotaCaches
    const refused = caches.get(FACTORY_SCOPE)?.peek(FACTORY_SCOPE, FACTORY_SCOPE)
    assert.equal(refused?.status, 'unauthorized')
    assert.deepEqual(refused?.windows, [])

    // A grant that cannot be parsed is natively managed, not a sign-in prompt.
    h.credentials.records.set(FACTORY_SCOPE, { kind: 'grant', payload: { refresh: 'no-access' } })
    caches.delete(FACTORY_SCOPE)
    await h.service.quotaRefresh('factory-droid')
    assert.deepEqual(writeCalls, [])
    assert.equal(touch.mock.calls.length, 0)
    assert.equal(
      caches.get(FACTORY_SCOPE)?.peek(FACTORY_SCOPE, FACTORY_SCOPE)?.status,
      'natively-managed',
    )

    // A missing record reads the same way.
    h.credentials.records.delete(FACTORY_SCOPE)
    caches.delete(FACTORY_SCOPE)
    await h.service.quotaRefresh('factory-droid')
    assert.equal(
      caches.get(FACTORY_SCOPE)?.peek(FACTORY_SCOPE, FACTORY_SCOPE)?.status,
      'natively-managed',
    )
    assert.deepEqual(writeCalls, [])
    touch.mockRestore()
  } finally {
    await h.close()
  }
})

test('an expired transport grant is natively managed on 401, with one read and no writes', async () => {
  const h = await factoryHarness()
  try {
    h.credentials.records.set(FACTORY_SCOPE, {
      kind: 'grant',
      payload: factoryGrant({ expires: Date.now() - 60_000 }),
    })
    let probes = 0
    h.service.quotaFetch = (async () => {
      probes += 1
      return new Response('{}', { status: 401, headers: { 'content-type': 'application/json' } })
    }) as typeof fetch

    let modifyCalls = 0
    const realModify = h.credentials.raw.modifyRecord.bind(h.credentials.raw)
    type ModifyArgs = Parameters<typeof realModify>
    h.credentials.raw.modifyRecord = async (...args: ModifyArgs) => {
      modifyCalls += 1
      return realModify(...args)
    }
    const touch = vi.spyOn(h.store, 'touch')

    await h.service.quotaRefresh('factory-droid')
    const caches = (h.service as unknown as {
      quotaCaches: Map<string, import('../src/quota/cache').QuotaCache>
    }).quotaCaches
    const row = caches.get(FACTORY_SCOPE)?.peek(FACTORY_SCOPE, FACTORY_SCOPE)
    // The stored credential is past its expiry, so a 401 means "a model
    // request will refresh it", not "sign in again".
    assert.equal(row?.status, 'natively-managed')
    assert.deepEqual(row?.windows, [])
    assert.equal(probes, 1)
    assert.equal(modifyCalls, 0)
    assert.equal(touch.mock.calls.length, 0)
    touch.mockRestore()
  } finally {
    await h.close()
  }
})

const HOST_PREFIX_A =
  '排查线上模型网关 429 告警：请先按服务、密钥别名和上游状态码聚合过去六小时的请求，' +
  '再对比同一时间窗内的成功率和延迟分位数，最后给出最可能的根因、验证步骤与回滚方案。' +
  '重点关注 DeepSeek 官方备份线路、Kimi 与 GLM 线路之间的差异，不要修改生产配置。'
const HOST_PREFIX_B =
  '请为下面的 TypeScript 函数补全单元测试：输入是带游标的轮询选择器，要求验证空池、冷却跳过、' +
  '排除已尝试候选以及并发调用时游标只前进一次。使用 node:assert/strict 与 vitest，' +
  '不要引入新的依赖，也不要访问网络或写入工作区之外的文件。'
const HOST_PREFIX_C =
  '请把下面的产品评审记录翻译成英文：用户希望设置页能保存最近使用的模型，切换提供商后保留备注，' +
  '并且在窄屏上不出现横向滚动条。翻译语气保持简洁、客观，不要添加原文没有的承诺。'

function hostPrompt(text: string): { role: 'user'; content: Array<{ type: 'text'; text: string }> } {
  return { role: 'user', content: [{ type: 'text', text }] }
}

async function runManagedStream(
  h: Harness,
  sessionId: string,
  messages: readonly unknown[],
  options: { model?: string; provider?: string } = {},
): Promise<void> {
  const provider = options.provider ?? 'zai-coding-cn'
  await consume(h.service.streamListener(
    { provider, model: options.model ?? 'model', sessionId, messages },
    async function* () {
      await h.credentials.raw.resolve(h.store.provider(provider)!.brokerRef)
      yield { type: 'text', text: 'ok' }
      yield { type: 'finish', reason: { kind: 'stop' } }
    } as any,
  ))
}

test('prefix affinity steers an unbound context with an identical leading byte prefix while sticky and round-robin still hold', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    const provider = h.store.provider('zai-coding-cn')!
    const [first, second] = provider.keys

    // s-a gets first from plain round-robin and teaches first prefix A.
    await runManagedStream(h, 's-a', [hostPrompt(HOST_PREFIX_A)])
    assert.equal(h.store.binding('s-a', 'zai-coding-cn')?.keyId, first.id)
    // s-b gets second and teaches second prefix B.
    await runManagedStream(h, 's-b', [hostPrompt(HOST_PREFIX_B)])
    assert.equal(h.store.binding('s-b', 'zai-coding-cn')?.keyId, second.id)

    // The cursor now points at first. A new context whose canonical prompt
    // shares s-b's exact leading bytes must still go to second through prefix
    // affinity.
    const similarToB = `${HOST_PREFIX_B} 另外请补充边界条件。`
    await runManagedStream(h, 's-c', [hostPrompt(similarToB)])
    assert.equal(h.store.binding('s-c', 'zai-coding-cn')?.keyId, second.id)

    // A bound context keeps its original key even when its new prompt matches
    // another key's history.
    await runManagedStream(h, 's-a', [hostPrompt(`${HOST_PREFIX_B} 换个问题`)])
    assert.equal(h.store.binding('s-a', 'zai-coding-cn')?.keyId, first.id)

    // An unrelated new context falls back to normal round-robin (first is next).
    await runManagedStream(h, 's-d', [hostPrompt(HOST_PREFIX_C)])
    assert.equal(h.store.binding('s-d', 'zai-coding-cn')?.keyId, first.id)

    // Only the compact sketch lives in memory, never the raw prompt text.
    const sketches = JSON.stringify([...(h.service as any).prefixHistory.entries()])
    assert.ok(!sketches.includes('429 告警'))
    assert.ok(!sketches.includes('TypeScript'))
  } finally {
    await h.close()
  }
})

test('prefix affinity is bounded by model and skipped for paused keys and non-sticky mode', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    const provider = h.store.provider('zai-coding-cn')!
    const [first, second] = provider.keys

    await runManagedStream(h, 'model-a-session', [hostPrompt(HOST_PREFIX_A)], { model: 'model-a' })
    assert.equal(provider.cursor, 1)
    // Same text but another model: no cross-model affinity, normal RR picks second.
    await runManagedStream(h, 'model-b-session', [hostPrompt(HOST_PREFIX_A)], { model: 'model-b' })
    assert.equal(h.store.binding('model-b-session', 'zai-coding-cn')?.keyId, second.id)

    // New context with model-a again matches first and overrides the cursor.
    await runManagedStream(h, 'model-a-second', [hostPrompt(`${HOST_PREFIX_A} 请补充监控指标。`)], { model: 'model-a' })
    assert.equal(h.store.binding('model-a-second', 'zai-coding-cn')?.keyId, first.id)

    // When the affinity key is paused, selection falls through to RR/healthy key.
    await h.service.updateKey('zai-coding-cn', first.id, { enabled: false })
    await runManagedStream(h, 'model-a-paused', [hostPrompt(`${HOST_PREFIX_A} 再试一次。`)], { model: 'model-a' })
    assert.equal(h.store.binding('model-a-paused', 'zai-coding-cn')?.keyId, second.id)

    // With sticky sessions off the affinity path is off as well.
    await h.service.updateKey('zai-coding-cn', first.id, { enabled: true })
    await h.service.setSettings({ stickySession: false, retryCount: 1 })
    const before = provider.cursor
    await runManagedStream(h, 'non-sticky-session', [hostPrompt(HOST_PREFIX_A)], { model: 'model-a' })
    assert.equal(provider.cursor, (before + 1) % provider.keys.length)
  } finally {
    await h.close()
  }
})

test('a forked subagent with its own session reuses the parent key by inherited exact bytes while a fresh spawn rotates', async () => {
  const h = await harness()
  try {
    await h.service.adoptProvider('zai-coding-cn')
    await h.service.addKey('zai-coding-cn', 'second', 'sk-second')
    const provider = h.store.provider('zai-coding-cn')!
    const [first, second] = provider.keys
    const hostSystem = {
      role: 'system',
      content: [{ type: 'text', text: 'You are a coding agent working in the same workspace and following the existing conversation.' }],
    }
    const parentMessages = [hostSystem, hostPrompt(HOST_PREFIX_A)]

    // Parent session succeeds on first; the cursor now points at second.
    await runManagedStream(h, 'parent-session', parentMessages)
    assert.equal(h.store.binding('parent-session', 'zai-coding-cn')?.keyId, first.id)
    assert.equal(provider.cursor, 1)

    // A forked child has a different session id but inherits the parent's
    // completed turns before its own task message. Its leading canonical
    // bytes match the parent's history, so affinity keeps it on first even
    // though the cursor points at second.
    const forkMessages = [
      ...parentMessages,
      { role: 'assistant', content: [{ type: 'text', text: '我会先检查最近的错误日志和配置。' }] },
      hostPrompt('继续分析，先给出三条验证步骤。'),
    ]
    await runManagedStream(h, 'fork-child-session', forkMessages)
    assert.notEqual('fork-child-session', 'parent-session')
    assert.equal(h.store.binding('fork-child-session', 'zai-coding-cn')?.keyId, first.id)

    // Once assigned, the child follows its own session-local sticky binding on
    // later turns even when its new tail no longer matches the parent prefix.
    await runManagedStream(h, 'fork-child-session', [
      ...forkMessages,
      { role: 'assistant', content: [{ type: 'text', text: '第一步检查网关。' }] },
      hostPrompt('继续第二步。'),
    ])
    assert.equal(h.store.binding('fork-child-session', 'zai-coding-cn')?.keyId, first.id)

    // A fresh spawn has its own system prompt and no inherited parent history;
    // with an unrelated prefix it falls through to normal round-robin (second).
    assert.equal(provider.cursor, 1)
    await runManagedStream(h, 'spawn-child-session', [
      { role: 'system', content: [{ type: 'text', text: 'You are a spawned worker starting a fresh task context.' }] },
      hostPrompt(HOST_PREFIX_C),
    ])
    assert.equal(h.store.binding('spawn-child-session', 'zai-coding-cn')?.keyId, second.id)

    // Same inherited bytes but a different model cannot share the parent's KV
    // cache; model-scoped matching leaves the next round-robin slot (second).
    provider.cursor = 1
    await runManagedStream(h, 'fork-child-other-model', [
      ...parentMessages,
      hostPrompt('同前缀但换了模型。'),
    ], { model: 'other-model' })
    assert.equal(h.store.binding('fork-child-other-model', 'zai-coding-cn')?.keyId, second.id)
  } finally {
    await h.close()
  }
})
