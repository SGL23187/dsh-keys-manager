![preview](https://raw.githubusercontent.com/btspoony/dsh-keys-manager/main/docs/preview.png)

# DSH Keys Manager

[![npm downloads](https://img.shields.io/npm/dm/dsh-keys-manager)](https://www.npmjs.com/package/dsh-keys-manager)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Node](https://img.shields.io/badge/node-%5E24.22.3%20%7C%7C%20%3E%3D26.13.1-339933)](https://www.npmjs.com/package/dsh-keys-manager)
[![DSH](https://img.shields.io/badge/DSH-%5E0.3.0--rc.3-0969DA)](https://www.npmjs.com/package/@deepseek-ai/dsh-llm)

**English** | [简体中文](README.zh-CN.md)

A DeepSeek Harness plugin that turns one provider API key into a managed pool.
It extends the Models page rather than replacing it: providers, models, and the
model picker stay where they are; only the API-key source moves behind the
manager.

## What it does

**Pool and routing**

- Several keys per provider, each with an alias and a health state.
- One key pinned to a session, round-robin for new sessions; a failing request
  is retried on its key, then moved to another key.
- Prefix affinity: a new context whose model-input prefix is **byte-for-byte
  identical** to a key's recent history is routed to that key (per model;
  in-memory SHA-256 prefix checkpoints only, never raw prompt text).
- Exponential cooldown recovery, capped at seven days.

**Accounts and sign-in**

- Seven pi-ai OAuth providers can join the pool as an account instead of a
  pasted key.
- Two more sign in through the plugin's own bundled clients: Kilo and Z.AI
  Coding Plan.
- Six companion transport routes for providers the vendored pi-ai cannot
  speak: Devin, Antigravity CLI, Factory Droid, and the two GitLab Duo routes.

**Interface**

- A search-driven Keys Manager page on the plugin's own detail page.
- A "managed by Keys Manager" badge inside the existing Models provider cards.
- Extra built-in providers installed as ordinary `llm-pi-ai` routes — 35 of
  them, listed under [Provider coverage](#provider-coverage).

## Quick start

### Install

In the Desktop or Web app, open **Plugins → Add plugin**, enter `dsh-keys-manager`,
click **Install**, then **Enable now**. This installs the same published package
as the CLI path, already carrying its built bundle.

```sh
dsh plugin --profile web add dsh-keys-manager
```

One install yields both bundles, `dsh-keys-manager` and `llm-omp-transports`;
enable both — the manager owns credentials and routing, the transport the seven
routes' wire protocols. Refresh the Web page afterwards for the browser half.

<details>
<summary>Install from a local checkout</summary>

```sh
git clone https://github.com/btspoony/dsh-keys-manager
cd dsh-keys-manager
pnpm i
dsh plugin --profile web link .
```

`add` installs the published tarball with its built `lib/` and client bundle;
`link .` builds them via `prepare` during `pnpm i`, as does `prepack` when packing.

</details>

## Use it

### Take over a provider and add keys

1. Search for a provider. Open **Plugins → Keys Manager → View** (`Plugins →
   密钥管理 → 查看` in the Chinese locale); the manager renders on the plugin's
   detail page. Existing DSH providers appear first; the plugin also ships the
   curated extra catalog described under [Provider coverage](#provider-coverage).
2. Adopt a provider. For an existing provider the manager imports the
   currently resolved credential, writes a broker reference into the provider
   profile, and leaves the original key in the credential store so release can
   restore it.
3. Add more keys with an alias. Every key is stored in the Harness credential
   store under its own reference; the manager state document never contains a
   key literal.
4. Manage a key from the three-dot menu: rename, pause/resume, delete. A key
   row shows status, last use, and the recovery time while cooling.
5. Tune retry count (1–3), base cooldown, and recovery grace in the settings
   card.

### Accounts and sign-in

Providers that ship a native OAuth sign-in offer two ways to join the pool:
**Add key** stores a static API key, while **Add account** runs the provider's
OAuth sign-in flow and stores the result as an account row in the same pool.
Nine routes join as an **account**: seven through pi-ai's own flows, `kilo` and
`zai` through the plugin's bundled clients (device code, pasted `zcode://`
redirect), which mint a **static** credential renewed only by **Sign in again**.

| Route group | How it joins | Refresh / renew |
|---|---|---|
| 9 OAuth accounts | **Add account** — seven pi-ai flows, two plugin clients | provider-managed for the seven; **Sign in again** for the two static credentials |
| 7 transport routes | **Transport accounts** — one grant per route | see [Transport routes](#transport-routes) |

**API keys form the selection ring** — sticky sessions, round-robin, retry
failover and cooldowns operate across the provider's keys — while **one
projected OAuth grant serves its provider**, and an account row's counters
reflect only that account's own successes and failures. Per-account ranking is
future work. When the projected grant fails, the account cools down and the
pool falls back to its keys, or stops serving on an OAuth-only route until a
manual re-login.

**`muse-code` needs no transport or account row of its own**: the vendored pi-ai
`meta` route (`openai-responses` on `https://api.meta.ai/v1`) serves it, the
agreement check was static, and the first live call is a manual smoke check per
[Known limits](docs/known-limits.md).

### Transport routes

Providers the vendored pi-ai cannot speak are served by the companion
`dsh-llm-omp-transports` component:

- One grant per route, at `llm-omp-transports/<route>` — no key pool and no
  per-account rotation. Sign-in happens in the **Transport accounts** section of
  the Keys Manager page.
- Models are generated from the pinned `@oh-my-pi/pi-catalog@18.18.8` table when
  the transport is built, and the clients are unofficial: read the
  [transports package docs](packages/llm-omp/README.md) and its
  [known limits](packages/llm-omp/docs/known-limits.md) before relying on them.

| Route | Sign-in | Refresh | Model rows |
|---|---|---|---|
| `devin` | paste the landed callback URL, or import the Devin CLI seat key | none — sign in again | 1 seed, then the account's roster |
| `factory-droid` | WorkOS device code (URL + user code) | one refresh in a 60 s window, keeps `orgId`/`region` | 77 |
| `gitlab-duo` | PKCE loopback `localhost:8080/callback`, no port fallback, paste fallback | one refresh in a 60 s window | 16 |
| `gitlab-duo-agent` | paste the `vscode://` URL | one refresh, echoes the `vscode` redirect | 1 |

<details>
<summary>Per-route notes</summary>

- **Devin** — no refresh. The browser sign-in derives an expiry from the token
  (JWT `exp` minus five minutes, else one year); the CLI import's seat key has
  none, so that row is a static bearer with a blank countdown column.
- **Antigravity CLI** — the `antigravity-cli` ACP route (login via `antigravity-login`).
  Upstream omp 19.3+ removed the Cloud Code Assist OAuth providers
  (`google-gemini-cli` / `google-antigravity`); those hub routes are gone here too.
  This is not a rename of `google-gemini-cli`: different login, different wire,
  different catalog. Gemini API key / Vertex are not reinvented in KeysManager.

- **Factory Droid** — four wires behind one proxy, chosen by model id inside the
  artifact; rows carry no base URL and the account's residency
  (`orgId`/`region`) survives refresh.
- **GitLab Duo pair** — `gitlab-duo`'s direct-access token cache is keyed on the
  GitLab token, so a rotated token misses it; `gitlab-duo-agent` re-seeds a
  workflow per request and replays the transcript rather than resuming a socket.

</details>

### Selection and failure policy

| Mechanism | Behaviour |
|---|---|
| Sticky session | The first request of a session selects a key and binds it for that session/provider pair. Later requests reuse it. |
| Prefix affinity | For an unbound session (or one whose binding is unavailable), the request's model input (`system`, `tools`, `toolHistory`, and every message) is deterministically serialized with raw string bytes preserved, then compared with each healthy key's recently served prefixes. There is no whitespace folding, lower-casing, or Unicode normalization. A match requires an exact SHA-256 prefix checkpoint from byte 0 (64, 128, 256, … up to 16,384 bytes); the key with the longest exact matching prefix wins and advances the cursor. Comparison is scoped to the same model, keeps the latest 16 chains per key for up to 7 days, and lives only in memory, so it re-learns after restart. |
| Round robin | A new session advances the provider cursor and takes the next healthy key. |
| Retry | A failing request is retried on the same key `retryCount` times. Request-shaped failures such as `CONTEXT_WINDOW_EXCEEDED` and cancellation never cool a key. |
| Switch | After the retry budget is spent, the failing key is marked cooling, and the session is rebound to another healthy key. When no alternate key exists, the manager delegates to the composition's normal retry/fallback policy. |
| Cooldown | The first failure cools a key for `baseCooldownMs`. A failure while cooling, or within `recoveryGraceMs` after recovery, doubles the next cooldown; a long healthy gap resets the escalation. The hard cap is seven days. |
| Recovery | The key is automatically selectable again when its cooldown expires; no manual reset is required. |

**Cross-session and subagents**: exact-prefix affinity does not require the same session. A `fork` subagent gets a new child session but inherits the parent's completed turns with the same leading bytes, so prefix matching routes its first request to the parent's key and binds that child session to it afterward. A `spawn` subagent starts in a fresh empty conversation; without inherited parent bytes it follows normal round-robin. Requests on a different model never match another model's prefix history.

## Configuration & data

Manager metadata lives at:

```text
$DSH_HOME/keys-manager/state.json
```

with owner-only permissions. It contains aliases, credential references,
health counters, session bindings, and provider adoption facts. API key
literals live only in the Harness credential store; an account row follows the
same rule behind its `grantRef`, with only non-sensitive metadata (email,
account id, expiry) in the state. The file is written atomically through a
temporary file and a rename.

Each managed provider profile points its `apiKeyEnv` at a broker reference
such as `KEYSMGR_ZAI_CODING_CN_3FA2C1`. The Host credential layer answers that
reference per request with the session's selected key. The Models page sees
the profile as configured; writing directly to the broker reference is
refused with a pointer to the manager.

<details>
<summary>OAuth2 extension point</summary>

The state shape already distinguishes `kind: "api-key"` from `kind: "oauth"`
and keeps a nullable `oauth` object beside the credential reference. A future
account flow can add records under `keys-manager/<provider>/<key>` without
rewriting existing rows. Providers whose only authentication is OAuth are
reported as unsupported in this version rather than being treated as API-key
providers.

</details>

## Provider coverage

Four groups, one pool:

- **DSH built-in** — routes from the shipped DSH pi-ai catalog. The set follows
  your installed DSH version, so the Models page is the authoritative list; four
  of them are outside single-key pooling (below).
- **Plugin extra built-in** — 35 routes this plugin adds as ordinary
  `llm-pi-ai` routes.
- **OAuth accounts** — 9 routes that join as an account instead of a pasted key:
  seven use pi-ai's own flows, `kilo` and `zai` are signed in by the plugin's
  bundled clients.
- **Transport routes** — 6 routes the vendored pi-ai cannot speak, served by
  `dsh-llm-omp-transports`.

<details>
<summary>Supported — every plugin extra, OAuth account and transport route</summary>

**Plugin extra built-in — 35** — from
[oh-my-pi](https://github.com/can1357/oh-my-pi)'s provider catalog (MIT):

| Provider | Route id | API key env |
|---|---|---|
| DeepInfra | `deepinfra` | `DEEPINFRA_API_KEY` |
| Novita | `novita` | `NOVITA_API_KEY` |
| StepFun | `stepfun` | `STEPFUN_API_KEY` |
| SambaNova | `sambanova` | `SAMBANOVA_API_KEY` |
| Qianfan | `qianfan` | `QIANFAN_API_KEY` |
| GMI Cloud | `gmi-cloud` | `GMI_API_KEY` |
| Synthetic | `synthetic` | `SYNTHETIC_API_KEY` |
| ZenMux | `zenmux` | `ZENMUX_API_KEY` |
| Kilo Gateway | `kilo` | `KILO_API_KEY` |
| NanoGPT | `nanogpt` | `NANO_GPT_API_KEY` |
| Venice AI | `venice` | `VENICE_API_KEY` |
| AIML API | `aimlapi` | `AIMLAPI_API_KEY` |
| AI& | `aiand` | `AIAND_API_KEY` |
| Helmcode | `helmcode` | `HELMCODE_API_KEY` |
| Alibaba Coding Plan | `alibaba-coding-plan` | `ALIBABA_CODING_PLAN_API_KEY` |
| MiniMax Coding (Global) | `minimax-code` | `MINIMAX_CODE_API_KEY` |
| MiniMax Coding (CN) | `minimax-code-cn` | `MINIMAX_CODE_CN_API_KEY` |
| Umans AI Coding Plan | `umans` | `UMANS_AI_CODING_PLAN_API_KEY` |
| Sakana AI | `sakana` | `SAKANA_API_KEY` |
| CoralBricks | `coralbricks` | `CORAL_API_KEY` |
| Wafer Serverless | `wafer-serverless` | `WAFER_SERVERLESS_API_KEY` |
| Alibaba Token Plan | `alibaba-token-plan` | `ALIBABA_TOKEN_PLAN_API_KEY` |
| Alibaba Token Plan (CN) | `alibaba-token-plan-cn` | `BAILIAN_TOKEN_PLAN_API_KEY` |
| Charm Hyper | `charm-hyper` | `CHARM_HYPER_API_KEY`, `HYPER_API_KEY` |
| LiteLLM Proxy | `litellm` | `LITELLM_API_KEY` |
| SiliconFlow | `siliconflow` | `SILICONFLOW_API_KEY` |
| SiliconFlow (CN) | `siliconflow-cn` | `SILICONFLOW_CN_API_KEY` |
| Zhipu Coding Plan | `zhipu-coding-plan` | `ZHIPU_API_KEY` |
| Abliteration | `abliteration` | `ABLITERATION_API_KEY`, `ABLIT_KEY` |
| ClinePass | `cline-pass` | `CLINE_API_KEY` |
| Command Code | `commandcode` | `COMMAND_CODE_API_KEY`, `COMMANDCODE_API_KEY` |
| CoreWeave Serverless Inference | `coreweave` | `COREWEAVE_API_KEY` |
| Fire Pass | `firepass` | `FIREPASS_API_KEY` |
| Ollama Cloud | `ollama-cloud` | `OLLAMA_CLOUD_API_KEY` |
| Yolo Auto | `yolo-auto` | `YOLO_AUTO_API_KEY` |

Where two variables are listed, either is accepted; the first is the primary.
CoreWeave Serverless Inference also needs `COREWEAVE_PROJECT=<team>/<project>` in
the DSH process environment before it is added.

**OAuth accounts — 9**

| Provider | Route | Sign-in client |
|---|---|---|
| Anthropic | `anthropic` | pi-ai |
| GitHub Copilot | `github-copilot` | pi-ai |
| Kimi Coding | `kimi-coding` | pi-ai |
| OpenAI Codex | `openai-codex` | pi-ai |
| OpenRouter | `openrouter` | pi-ai |
| Radius | `radius` | pi-ai |
| xAI | `xai` | pi-ai |
| Kilo | `kilo` | plugin bundled client — device code + poll |
| Z.AI Coding Plan | `zai` | plugin bundled client — pasted `zcode://` redirect |

The two plugin-signed credentials are static, tagged `signin:kilo` /
`signin:zai-coding-plan`, and nothing is written to `llm-pi-ai/<provider>`; the
seven pi-ai rows are the provider's own grants. `kilo` is listed twice on
purpose: the same route takes an API key as an extra built-in and an account
through its bundled client.

**Transport routes — 5** — `devin`, `antigravity-cli`,
`factory-droid`, `gitlab-duo`, `gitlab-duo-agent`; sign-in,
refresh and model detail live in [Transport routes](#transport-routes).

</details>

<details>
<summary>Not pooled — 4 DSH built-ins</summary>

| Provider | Why |
|---|---|
| `amazon-bedrock` | AWS credential chain (profile, IAM keys, ECS/IRSA/EC2), not one API key |
| `cloudflare-ai-gateway` | API key plus a Cloudflare account ID and gateway ID |
| `cloudflare-workers-ai` | API key plus a Cloudflare account ID |
| `openai-codex` | ChatGPT OAuth sign-in only; no API-key credential — usable as an [OAuth account](#accounts-and-sign-in) instead of a key |

</details>

Every other DSH catalog route exposes an API-key credential; a route you declare
yourself in the profile (`自定义` / Custom) is pooled like any built-in.

## Documentation

| Doc | Content |
|---|---|
| [Development](docs/development.md) | build and dev workflow, repository layout |
| [Release](docs/release.md) | CI checks and the npm release flow |
| [Known limits](docs/known-limits.md) | current design boundaries, including the six transport routes |
| [Transports package](packages/llm-omp/README.md) | Transport routes: support status, risks, build/test, release |

Chinese: [README.zh-CN.md](README.zh-CN.md) · [开发](docs/development.zh-CN.md) ·
[发布](docs/release.zh-CN.md) · [已知限制](docs/known-limits.zh-CN.md).

## License

Released under the [MIT License](LICENSE).
