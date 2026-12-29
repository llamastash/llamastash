# Architecture

This is the architecture as it ships through v2. Authoritative sources for design intent and tradeoffs: [v1 plan](plans/2026-05-13-001-feat-llamatui-v1-launcher-plan.md), [v2 plan](plans/2026-05-18-001-feat-init-wizard-doctor-pull-plan.md). This document is a stable, user-readable summary of what's actually in the binary.

## v2 additions in one breath

```
llamastash init   ─┬─► detection (gpu::probe + RAM + binary locate)
                  ├─► install (GH Releases | brew | custom_path)
                  ├─► recommender (snapshot models × hardware fit × score)
                  ├─► download (hf-hub → ~/.cache/huggingface/hub/...)
                  ├─► config writer (atomic + 0600 + recursive merge + redaction)
                  ├─► smoke (phase-1 dry-run + binary --version probe)
                  └─► init_snapshot.json (sibling of state.json)

llamastash doctor ─► detection + init_snapshot diff → typed findings
llamastash pull   ─► hf-hub → HF cache layout
```

Three submodule groupings under `src/init/`:

- **Fetch substrate** — `fetch.rs` + `fetch_policy.rs` enforce the v2 fetch contract (host allowlist, redirect cap, body cap, HTTPS-only) on snapshot fetch and GH Releases install. HF traffic is carved out: `download.rs` uses the `hf-hub` crate, which talks only to `huggingface.co`, its CDN (`*.cdn.hf.co`) and the Xet CAS server (`cas-server.xethub.hf.co`). The HF token goes to `huggingface.co` only, and the CAS server gets the short-lived Xet read token that the Hub issues. `FetchClient::is_offline()` is still consulted so `--offline` / `LLAMASTASH_OFFLINE` short-circuits the HF path too.
- **Snapshots** — `snapshot.rs` owns `init_snapshot.json` (per-machine wizard record); `benchmark.rs` owns the bundled+remote `BenchmarkSnapshot` (the curated model catalog + recommender weights).
- **Wizard surface** — `detection.rs` (shared by init + doctor), `recommender.rs` (pure ranking, plus `vram_fit_for_file` used by the TUI HF picker), `install/*` (three install routes), `download.rs` (HF pull via `hf-hub`), `config_writer.rs` (atomic write + diff + redaction), `smoke.rs` (phase-1 + version probe), `wizard.rs` (6-step orchestrator), `doctor.rs` (findings, plus the opt-in `--fix` repairs).
- **HF Hub API client** — `hf_api.rs` issues `/api/models` search + per-repo file listing through `FetchClient` (cap, allowlist, offline branch fall out for free); pagination reads off the `Link` header but re-validates the next URL against the HF allowlist and extracts only the opaque `cursor` token. Powers the in-TUI HF pull dialog (`d`). Downloads still flow through `download.rs`'s `hf-hub` carve-out.

The TUI grows two new modules to host the dialog and its async surface:

- `tui::hf_dialog` — three-state modal (Search → File picker → Confirm), debounced live search with `query_seq` cancellation, slug-shortcut parsing via `RepoSpec::parse`, shard-collapse logic over the HF sibling listing, hardware-fit indicator pulling from the host-metrics snapshot.
- `tui::download_strip` — pinned single-line strip rendered below the info row when active; FIFO queue of pending pulls, one active pull at a time, AlreadyCached short-circuit per R116. Percent, bytes and the EMA-smoothed rate come from `init::download`'s shared `PullTotals` / `RateMeter`, so the strip, the CLI `pull` line and the init wizard all report the same figures.

## One binary, three roles

```mermaid
flowchart LR
    subgraph user[User-facing entrypoints]
        TUI[llamastash<br/>TUI]
        CLI[llamastash list / start / stop / ...<br/>CLI subcommands]
        AGENT[OpenCode / Pi /<br/>OpenAI-SDK agent]
    end

    subgraph daemon[llamastash daemon]
        IPC[Control-plane HTTP server<br/>127.0.0.1:48134 by default — bearer token]
        PROXY[OpenAI-compat proxy<br/>127.0.0.1:11434 — loopback HTTP/1.1]
        SCAN[Discovery<br/>scan + watch + caches]
        GGUF[GGUF parser<br/>metadata + identity]
        SUP[Process supervisor<br/>spawn / health / stop]
        RES[Resource monitor<br/>RAM/VRAM/CPU]
        STATE[Persisted state<br/>favorites / last-params / running]
    end

    subgraph external[External]
        LS1[llama-server PID 1]
        LS2[llama-server PID 2]
        GEN[generic server PID<br/>ds4 / gufo / Halogen]
        FS[(filesystem)]
    end

    TUI -- HTTP+Bearer --> IPC
    CLI -- HTTP+Bearer --> IPC
    AGENT -- HTTP /v1/* --> PROXY
    PROXY --> SUP
    PROXY --> SCAN
    PROXY --> LS1
    PROXY --> LS2
    IPC --> SCAN
    IPC --> SUP
    IPC --> STATE
    SCAN --> GGUF
    SCAN --> FS
    SUP --> LS1
    SUP --> LS2
    SUP --> GEN
    SUP --> RES
```

- **Daemon-on-demand.** The TUI and CLI both try to attach via `runtime.json` (URL + bearer token written by the daemon at startup). If absent or stale, they fork/exec `llamastash daemon start` (which detaches by default) and retry once the new daemon publishes a fresh `runtime.json`.
- **Control plane.** HTTP/1.1 on `127.0.0.1`. The daemon tries ports `48134` through `48139` in order. If all six are in use or reserved by the OS, it binds port `0` on the same loopback address so the OS chooses a free port. Every route except `GET /health` requires a `Bearer` token validated in constant time. The token is 32 bytes from `SysRng`, rotated per daemon start, and persisted to `$XDG_STATE_HOME/llamastash/runtime.json` (mode `0600`) alongside the resolved URL. Wire protocol: JSON-RPC 2.0 envelopes carried in `POST /rpc` bodies.
- **Proxy.** An HTTP/1.1 listener enabled by default. In normal mode it prefers `127.0.0.1:11435`; in Ollama-compat mode it prefers `127.0.0.1:11434`. It routes `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/rerank`, and `GET /metrics` + `GET /metrics/backend`, the Anthropic `/v1/messages` + `/v1/messages/count_tokens` (llama-server speaks these natively), the media routes `/v1/images/generations` `edits` `variations` + `/v1/audio/speech` `transcriptions` `translations`, llama.cpp's decision-model `/v1/systemone`, and any path prefix a row declares for its own engine through `Backend::declared_path_prefix` (an engine's admin surface — `/props`, `/slots`, its own `/metrics` — reaches the proxy only that way, and such a request logs under the declared prefix, never the client's path; dot segments resolve (`%2e` counts as a dot, `\` is a separator, repeated slashes collapse, nothing else is decoded) before it matches, so a declared prefix cannot be walked sideways into the paths beside it), by resolving `body.model` through the same fuzzy resolver as `llamastash start <ref>` (a `proxy.aliases` name answers only when the string matches no model of its own) and forwarding byte-for-byte to the matching `llama-server` child (auto-starting it if not running; falling back to a Ready model on launch failure with `x-llamastash-served-by` + `x-llamastash-fallback-reason` headers). Anthropic-shape clients (Claude Code via `ANTHROPIC_BASE_URL`) authenticate with the `x-api-key` header; `Bearer` and browser `Basic` are also accepted. The forwarded body is the client's bytes with at most two surgical edits: `body.model` when the launch pins a request-model name (a JSON key, or the `model` part of a `multipart/form-data` upload, found by byte scan so file bytes survive untouched), and the serving backend's `Backend::rewrite_request_body` (default no-op — llama.cpp maps Anthropic `output_config.effort` onto `chat_template_kwargs.reasoning_effort`, a field llama.cpp's own `/v1/messages` translation drops, under `backend.llamacpp.map_anthropic_effort`). A media request that names no catalog row falls back once: when exactly one Ready-or-launchable row declares the route's mode (`Backend::declares_mode`) the proxy starts it and forwards the body unchanged, stamped `x-llamastash-fallback-reason: mode_match`. Every other entry is copied exactly as the client sent it; see [`plans/2026-09-30-002-feat-anthropic-effort-mapping-plan.md`](plans/2026-09-30-002-feat-anthropic-effort-mapping-plan.md). It is the **only** listener that can be exposed to the LAN — `proxy.host` / `--proxy-host` binds a routable address, gated behind a bearer key (`proxy.api_key`, auto-provisioned; the daemon refuses a non-loopback bind with no key unless `--insecure-no-auth`). The control plane and `llama-server` children always stay loopback. TLS is still deferred, so LAN mode is plaintext. A keyless loopback bind refuses a non-loopback `Host` (`403 forbidden_host`, against DNS rebinding) and every mode refuses an `Origin` that is not the proxy's own or an extension/app scheme (`403 forbidden_origin`, against cross-site requests), before routing and the request log (`host_is_loopback` / `origin_is_allowed` in `src/proxy/auth.rs`). Every request body is buffered under `proxy.max_body_size` (default 16 MiB; `0` disables the check); anything larger is refused with HTTP 413 `payload_too_large` naming the configured limit. Implementation: `src/proxy/` (auth: `src/proxy/auth.rs`); user docs: [`usage.md §Proxy (OpenAI-compatible listener)`](usage.md#proxy-openai-compatible-listener); design: [`plans/2026-05-21-001-feat-proxy-router-plan.md`](plans/2026-05-21-001-feat-proxy-router-plan.md), [`plans/2026-06-09-001-feat-lan-exposed-proxy-auth-plan.md`](plans/2026-06-09-001-feat-lan-exposed-proxy-auth-plan.md).
- **Alias table.** `proxy.aliases` is built once per daemon (`src/proxy/alias.rs`) and hung on `MethodContext`, so the router that answers requests, the `proxy_aliases` handler that audits the table against the catalog, and the startup report that walks it once the catalog has a row all read one table with one warn set: an operator hears about a broken name once, not once per surface that looks. The audit is what `llamastash list --json` prints under `aliases`, and an entry reads not `ok` exactly when the two listings leave that name out.
- **Request log.** The proxy keeps the last 1000 requests on the forwarded `/v1/*` routes in memory (`src/proxy/request_log.rs`): time, client address, route, model, launch, status, time to first byte, total time, token counts, tok/s, and the auto-start, make-room unload, fallback or proxy error behind the request. A generation call made from a `/ui` web page is a row too, opened in `proxy::ui::forward_to_launch` under its canonical `/v1/...` route (the `/ui` prefix is stripped before matching, so nothing user-typed lands in the row) and flagged `ui`; the page's assets, `/props` and stream-status lookup pass no row to `forward_to_upstream` and so are not logged. `MethodContext::requests` holds the log, so the proxy writes it and the `requests_tail` and `status` IPC handlers read it. `router::forward_request` opens a row (`RequestLog::begin`) and every exit either finishes it (`router::answered`, for an answer the proxy builds itself; the error responses carry their own code and message as a `ProxyError` extension) or hands it to the forward path, where `forward::GuardedBody` watches the response frames and finishes the row when hyper drops the body. A row dropped without either is a client that disconnected. Totals per model, per launch and per route are kept beside the ring, so a summary outlives the rows, and `GET /metrics` renders straight from them through `RequestLog::snapshot()` (owned data under one lock, so the mutex is never held while a body is built). Client counts are the exception: `hosts` / `connections` and their live counterparts are distinct `client` values counted over the rows the scope still keeps, derived in the same pass rather than totalled, so they describe the retained window instead of growing since daemon start (`RowFigures` folds the all-scope and in-flight counts together in one walk of the ring). Aggregate throughput is the other exception: `tokens_per_second_aggregate` and `busy_ms` are computed over the rows the scope keeps, not accumulated in `Totals` — each contributing row's generation window goes into `Throughput`, placed on the row's `started_mono_ms` (milliseconds on a monotonic clock since the log's first request, set in `RequestLog::begin` and never serialized; `started_at_ms` stays wall clock for display) so a wall-clock step or a resume from suspend cannot pull two rows apart, which sorts and merges them so a second with four streams running counts once, and divides the rows' token sum by that merged wall (including a row the client cut short or the upstream broke off, since the engine counted those generations too) (`tail` and `snapshot` share the accumulator, and `LogSnapshot::tail` lets a `/metrics?format=json` scrape answer every part of its body from the one snapshot). A summary that a daemon predating these fields produced leaves them `None`; a current daemon always answers, so an empty scope reads `Some(0)`. A launch's totals retire into the last 16 retired launches when it leaves the supervisor registry (`RequestLog::forget_launch`, called from `launch_service::drop_running_snapshots`), since launch ids are never reused; past those 16 they go. Everything here is memory only and counted since the daemon started: a restart zeroes every counter, `/metrics` included, and `requests.jsonl` stays the durable record. Token counts come from `src/proxy/usage_tap.rs`: it keeps the first 4 KiB and last 8 KiB of the response, and at the end reads the `usage`, `timings` and `metrics` objects by key, matching on field names and never on the backend. When a response carries the generated token count and no speed, `Usage::estimate_speed` works one out from the proxy's clock and the row is flagged `tokens_per_second_estimated`. The same tap reads prompt processing: `timings.prompt_n` / `prompt_ms` become `prefill_tokens` and `prefill_tokens_per_second`, and the cached count comes from `timings.cache_n` or whichever `usage` field the route uses (`prompt_tokens_details.cached_tokens`, `input_tokens_details.cached_tokens`, `cache_read_input_tokens`). `finish` divides that pair once into the row's own `cache_hit_ratio` (clamped to the prompt, `None` when only one half arrived), so the TUI cell, the CLI column and the row JSON all read the stored figure instead of deriving it three ways. Where no prefill timing arrives, `forward::LoggedResponse` measures the window (first token minus send for a stream, found by `usage_tap::carries_token` because a stream can open with a status event sent before the prompt is computed; the whole wait minus the engine-reported generation for a whole response) and `Usage::estimate_prefill` flags the row `prefill_estimated`; it needs the cached count to know what was computed at all. One ceiling covers every speed, reported or estimated (`usage_tap::SPEED_CEILING`), and `prompt_ms` is accepted only up to a day, so a broken body cannot print past its column or run a totals sum past finite. No prompt or response text is kept. The ring and the totals are the only source for the metrics surface. Beside them, `GET /metrics/backend` fans out to every Ready launch's own `/metrics` (`src/proxy/metrics_backend.rs`: 2 s timeout and a 4 MiB cap per target, `state.http_client`), labels each engine sample with its `launch` and `model`, and reports per-target status so one refusing engine cannot fail the scrape. With `proxy.request_log_file: true` each finished row is also queued (`try_send`, so a full queue drops the line instead of holding up the request) to a writer task that appends it as a JSON line to `<log dir>/requests.jsonl` through the same rotating `LogWriter` the launch logs use. A failure to open or write the file is logged once and stops the writing; rows that do not reach the file are counted and reported as `status.proxy.request_log_file.dropped`. User docs: [`usage.md` § `llamastash requests`](usage.md#llamastash-requests-model-ref); design: [`plans/2026-10-05-001-feat-r14-batches-plan.md`](plans/2026-10-05-001-feat-r14-batches-plan.md#batch-3-proxy-request-log-and-speed-stats).
- **State separation.** XDG-aware. `$XDG_STATE_HOME/llamastash/state.json` for favorites / last-params / running snapshot (persisted). `runtime.json` alongside it for the per-instance URL + bearer token (removed on shutdown). `$XDG_CONFIG_HOME/llamastash/config.yaml` for user-authored config, including the writable `presets:` store. `$XDG_CACHE_HOME/llamastash/logs/<id>-<ts>.log` for per-launch logs.

## Backends

llama.cpp is the direct, zero-overhead default; other engines plug in behind the `Backend` trait (`src/backend/`). Four ship today:

- **llama.cpp** (`src/backend/llama_cpp/`) — direct, process-per-model. Spawns one `llama-server` child per launch. The default for every GGUF. Upstream ships the same server twice: as standalone `llama-server`, and inside the unified `llama` app that llama.cpp's own installer puts on `$PATH` (the only binary that installer leaves you with; release tarballs and distro packages carry both). Both are declared in `process_markers`, so both are searched in that order on `$PATH` and swept as external processes under either name, and `serve_prefix` adds the `serve` subcommand the unified app needs ahead of the flags, for the launch argv and the `--list-devices` probe alike. Because that one binary also runs `cli`, `download`, and the rest, `argv_is_server` re-checks a swept process's argv for the subcommand, so only `llama serve` is reported as an unmanaged server. The flags themselves are identical between the two, so nothing else in the tree branches on which one resolved.
- **vLLM** (`src/backend/vllm/`) — **experimental**, direct, process-per-model, safetensors-only. Spawns one `vllm serve` child per launch for a HuggingFace repo the GGUF scanner does not claim. Default-on when a `vllm` launcher resolves (`backend.vllm` / `--vllm` / `LLAMASTASH_VLLM`); zero footprint when absent. Three things differ from the GGUF backends and shape the code: the model argument is a **directory** (a resolved snapshot, not a weight file), so the launch claims its path through `synthetic_identity` before anything tries to read a GGUF header; detection is a **filesystem check only**, because vLLM constructs its argument parser through a device probe and fails with `Failed to infer device type` on a GPU-less host, so an exec-based probe would report "not installed" exactly where a user is configuring it by hand; and readiness needs `/v1/models` to advertise the served name, since engine init (profiling + KV-cache build) runs 10-27 s on a 0.5B and longer on real models. `--served-model-name` is always emitted so the catalog name — the repo id — is what reaches `/v1/models` instead of a cache path. See [vLLM setup](vllm-setup.md).

- **SGLang** (`src/backend/sglang/`) — **experimental**, direct, process-per-model, safetensors-only; the same rows as vLLM, through `sglang serve`. Default-on when a `sglang` launcher resolves (`backend.sglang` / `--sglang` / `LLAMASTASH_SGLANG`); zero footprint when absent. Launch priority 4, below vLLM's 5, so with both installed a repo lists both and `auto` picks vLLM. What differs from vLLM is memory: SGLang has no byte-level KV cap, so its unified-memory guard (`src/backend/sglang/guard.rs`) divides the shared byte budget (`launch::admission::unified_kv_cache_budget`) by the model's KV bytes per token read from `config.json` and passes `--max-total-tokens`; unreadable geometry refuses the launch. `resolved_ctx` comes from `/get_server_info`. Two projectors for one snapshot merge into one catalog row (`daemon::discovery_task::merge_by_path`).

- **Generic** (`src/backend/generic/`) — process-per-model, config-declared. Runs any OpenAI-compatible server from a `backend.generic.servers[]` entry: binary, args and env with placeholders, string and on/off (`switch`) knobs, readiness path, stop-grace floor, and an optional `body.model` rewrite. ds4 (DeepSeek-V4) runs this way since its dedicated backend was removed after 0.4.0. An entry with `model` (a glob / path / model id) is a server option (`generic-<name>`) on the catalog GGUF rows it matches: `configured_servers` lists it, `serves_path` makes discovery append `generic` to those rows' `supported_backends` after the default, and `server_serves` scopes the TUI Server row. An entry without `model` is its own row at `generic://<name>` (`config_catalog_rows`, `synthetic_identity`). Knobs are declared per entry, so they live in runtime knob tables (see the knob registry) rather than `Backend::knobs()`, which is empty. Everything engine-specific is the user's (wrapper scripts, loopback binding, cleanup); the documented rules are in `docs/usage.md` § Generic backend. See plan `2026-09-26-001`.

**Selection seam.** A plain (auto) launch picks a backend by model identity: a GGUF binds llama.cpp (R13) and a safetensors repo binds vLLM or SGLang. A generic entry with `model` is offered next to llama.cpp but never becomes the default; a preset's `server:` or `--server` picks it. `--backend <id>` overrides. The `auto_routes` / `launch_priority` hooks that let a backend claim a GGUF ahead of llama.cpp remain in the contract with no implementer since ds4 was removed.

### The knob registry

Every tunable is declared once, in the backend that owns it, and every surface
is generated from those declarations. A knob exists in exactly one place — a
`KnobDef` in `src/backend/<id>/knobs.rs` — from which the CLI derives a flag,
the TUI derives an editor row, and the preset / persistence layer derives a
YAML key. No surface hand-wires a knob, so none can be missing one.

This replaced a two-channel model: a llama.cpp-keyed `TypedKnobs` IR plus a
stringly-typed `native_knobs` map for everything else. The IR gave three of the
four backends one usable slot out of nineteen while their real tunables sat in
the parallel channel with no layering, no arch defaults and no CLI surface. An
audit found the split was exact: every setting on the generated path
reached all three surfaces, and every setting off it was missing from at least
one.

| Piece | What it carries |
|---|---|
| `KnobDef` | id, the backend's own `flag`, `kind`, `aliases`, `group`, label/help, `Emit`, cycle `Ring`, `fallback` layer, `volatile` |
| `KnobId` | a knob's identity — its persistence key, wire key, and (by default) its flag minus the dashes |
| `Concept` | a small closed set naming the ~9 ideas backends genuinely share, so a value survives a backend switch and gets one neutral CLI alias |
| `KnobKind` | `U32{max} \| F32{min,max} \| Bool \| Enum{choices} \| OpenEnum{choices,shape} \| Ratio \| Str` — drives parsing, validation, and the editing affordance |
| `AutoKind` | what a knob's `auto` *means*: `Delegate` (the engine's fitter decides) or `Capability` (resolved from a runtime property of the model) |
| `Emit` | `FlagValue \| BareFlagWhenTrue \| FlagOnOff \| Custom` — how a set value becomes launch input |
| `Ring` | what `←`/`→` cycles in the editor, including the three rings that resolve against runtime state |
| `KnobSet` | what a launch carries: `KnobId → KnobValue`, one channel on `LaunchParams` |

Values are keyed by the backend's own flag spelling, so one string serves the
YAML key, the CLI flag, and the engine's own `--help`. `Concept` is what lets a
value follow the user across a backend switch: a name is resolved in the serving
backend's vocabulary first (`resolve_id_for`), and `by_concept` will read a
sibling backend's spelling of the same idea, because config and CLI keys are
resolved before the serving backend is known.

**Runtime knob tables.** A backend whose knobs come from `config.yaml` (generic)
installs them at config load (`Backend::install_config`, pass 1 of
`config::loader::parse_config`, before presets parse) as leaked `&'static KnobDef`
slices in a table keyed by a *knob scope* (`generic:<entry>`), separate from the
compiled-in `OnceLock` registry. `registry::for_backend(scope)` and every lookup
built on it accept a scope wherever they accept a backend id; `resolve_id` /
`def_for` fall back to the tables after the compiled-in set, so `KnobSet`
deserialization finds them. Call sites that know the model pass
`knob_scope_for(backend, path, server)` instead of the bare id (launch
resolution, the TUI editor and running view, preset materialisation). The CLI
`--` tail parser resolves compiled-in knobs only, so a config knob's spelling
stays a plain engine flag on every other model. Entry `default:` values resolve
as a `ServerDefault`-labelled layer below every real one (`config_default_knobs`)
and are never persisted.

Config→backend projections (`jinja`, `strict_fit`, `fit_ctx_floor`, `cors`) are
deliberately **not** knobs: they are daemon config, not user launch intent, and
ride a separate `launch_config` map seeded by `seed_launch_knobs`.

Four tests in `tests/knob_parity_test.rs` keep this from rotting — one per way
parity can break. They assert the generation still happens rather than listing
the knobs, since a list would be a fourth place to forget one.

### Backend neutrality contract

A new backend is **one new module plus the minimum central wiring**; removing one is deleting the module plus that wiring. All backend-specific behavior lives behind the `Backend` trait (`src/backend/mod.rs`), and the generic tree needs no edit for a new backend:

| Generic surface | Hook it reaches backends through |
|---|---|
| Discovery routing / `list` badge | `auto_routes` + `routed_backend_for` record the claiming ids on `DiscoveredModel.supported_backends` |
| Launch selection + binary pick | `resolve_backend_for_launch` walks the registry (`auto_routes` + `available` + `serves_mode`, else the identity rule); executable/port pick is `resolve_launch_binary` |
| Launch / stop execution | `compose_and_spawn` does the neutral prep (validate → identity/arch → port reserve → layered knobs → native-knob auto-resolve) into a `LaunchExec`, then calls `Backend::start`; `stop_model` resolves the owner via `backend_for_launch` and calls `Backend::stop`. The defaults are the supervised child spawn / SIGTERM (`spawn_supervised` / `stop_supervised`). |
| Path → model identity | `resolve_identity_for_path` is the single resolver every surface uses (launch, proxy auto-start, favorites, preset-key lookup). It asks the registry via `synthetic_identity` first, so a directory- or registry-shaped model never reaches the GGUF header reader, and falls back to one header read that also yields arch / native ctx / `supported_backends`. A new model shape is one predicate, not one edit per surface. |
| Pre-spawn refusal | `refusal_for_auto_launch` asks every backend via `refuses` |
| KV memory model | `gguf::memory::kv_bytes` consults `Backend::kv_bytes` (header-keyed, so it applies even on a fallback) |
| `status.backends` + badge availability | `Backends::all()` over the status hooks — `available`, `installed`, `status_enabled`, `binary_path`, `status_accelerators`, `deviceless_accelerator` + `status_server_labels` (server labels) |
| Orphan sweep | `external_process_markers` / `adopted_process_name` come from `process_markers`, matched by `basename_matches_marker`; a basename match is re-checked against the argv through `external_argv_is_server`, so a backend whose server is one mode of a multi-command binary can disown the other modes. A re-adopted row prints the process's real argv, falling back to `adopted_process_name` only once the OS no longer has it |
| Proxy | embed/rerank refusal keys on `serves_mode`; a media route (`image`/`tts`/`stt`) reaches a row only when it answers `declares_mode` (default: no media mode at all, so a route is answered only by a row that declares it), and the row's own API paths only when it answers `declared_path_prefix` (default: none); the `/ui` source on `serves_web_ui` (default off) **plus the launch's mode**: the engine's own UI, the llama.cpp UI embedded in the binary, or none. Decided per launch from the supervisor that owns it, so two launches of one model on two servers each get their own. The proxy answers `/props` and the routes only that page's origin engine serves (`/slots`, server tools, stream resume), and forwards its other `/v1` traffic, putting the launch's served name into a request that names no model (the page names none in single-model mode). Neither decision names a backend. A forwarded request body is rewritten only through `rewrite_request_body` (default no-op), which the llama.cpp module uses to remap an Anthropic field its engine drops. The embedded archive lives in `data/llama-ui/` (build + sha256 in `VERSION`, refreshed by `scripts/llama-ui/update.sh`) and is unpacked on first use |
| File-less catalog rows | `config_catalog_rows`, called for every backend on each rescan: generic lists its model-less entries. `discovery_task` names no backend |
| Integration effort levels | `config_effort` hands `integrations` the `reasoning_effort` levels and default config declares for a file-less row, which has no chat template to parse; `init::external` names no backend |
| Config-matched rows | `serves_path` appends a backend to a catalog row's `supported_backends` after the default; `server_serves` scopes that backend's servers per row in the TUI |
| Runtime knobs | `install_config` (config load), `knob_scope` + `config_default_knobs` (per model and server); see the knob registry above |
| Stop grace | `ProcessLaunchSpec.min_stop_grace` is kept on the supervised model; `ManagedModel::stop` raises every caller's grace to it, so IPC stop, `stop_all`, idle eviction and shutdown all honour it. `status` rows carry `stop_grace_secs` and `shutdown` returns the longest one, so the CLI waits long enough |
| `init` adopt-path hint | `binary_serves` decides whether a hand-picked path looks like a server, so `init` names no binary of its own |
| TUI display | generic id chip; the editor and the running knob view are both generated from `Backend::knobs()`; `DEFAULT_BACKEND_ID` / `default_backend` / `BackendChoice::from_id` cover the "default backend" and id→choice sites |
| Non-replayable knobs | `KnobDef.volatile` marks a knob a backend treats as a here-and-now judgement rather than a preference; `knobs_for_persist` drops them (alongside the daemon's own `auto_set`) so a one-off `--preset` cannot silently become permanent |
| Config-derived launch knobs | `seed_launch_knobs` projects a backend's own config into the generic `launch_config` map, read back only by that backend's `compose` / `admission_ctx_floor` / `readiness_fit_gate` — so no backend knob name rides the neutral launch IR |

`BackendChoice` (`src/launch/params.rs`) is `Auto | Explicit(String)`, so a backend id is just data: `--backend <id>` validates against the registry (`cli_args::parse_backend_id`) and the wire form is the bare id string. Neutrality guards: `routed_backend_for` with a synthetic id, and `backends_forward_defaulted_methods_to_variants`.

### Servers (per-backend builds)

A **server** is one build/binary of a backend — llama.cpp's ROCm build, its Vulkan build, `vllm`. A backend has 1..N of them, configured as a per-backend `servers: [{binary, name?}]` array (first entry is the default, and the `--llama-server` / `LLAMASTASH_LLAMA_SERVER` target). Every configured binary is its own selectable server — no dedup across builds, though the device *catalog* still dedups selectors within and across builds, and host GPU detection keeps its own PCI dedup.

Neutral `Device` / `Server` / `ServerConfig` / `ServerSpec` types live in `crate::backend` (`server.rs`). The boot builds the catalog generically over `Backends::all()` via three trait hooks: `configured_servers` (enumerate), `probe_devices` (one binary's `--list-devices`, llama.cpp-only), and `launch_priority` (llamacpp `10` > vllm `5` > sglang `4` > generic `0` — orders the server knob, `supported_backends`, and the no-selection default).

Server ids auto-derive with a hyphen separator: `<backend>-<gpu_backend>` when unique (`llamacpp-rocm`) → `<backend>-<binary-dir>` on a colliding gpu tag → `-N`, overridable per-server with `name:`. A **device-less** server (vLLM, SGLang, a declared entry, a CPU-only build — nothing to probe, so no detectable compute type) gets the bare backend id (`vllm`, `generic`), `-N` on collision; label its real compute type with an explicit `name:` (e.g. `vllm-rocm`).

Launch is two-level, server → device. `LaunchParams.server: Option<ServerId>` and `start --server <id>` pick the binary and — when `--backend` is unset — the backend; the selector→binary lookup keys on the owning server, and the pick persists in `last_params`. `status` carries a `servers` array (`{id, backend_id, binary, name, devices}`) that every launch-device surface reads. In the TUI the picker shows a `server` row under `preset` when a model has more than one compatible server; cycling it re-scopes the Device row and multi-GPU gating to that server's devices, and on a cross-backend switch it swaps the knob set. The Device row is a checkbox list scoped to the selected server — `←/→` walk a cursor, `Space` toggles the cursor GPU; the value serializes catalog-ordered (`ROCm0,ROCm1`), and selecting all N or clearing the last one normalizes to unset (llama.cpp's default is all GPUs). `LLAMASTASH_DEBUG_FAKE_GPUS=N` (debug builds) fans out the launch device catalog as well as host metrics, so this is exercisable on a single-GPU host.

A device is a launch option, not a card: a build compiled with two compute APIs reports the same GPU once per API (`ROCm0` + `Vulkan0`). Both selectors are real choices and both stay in the catalog, so "how many GPUs?" goes through `Server::physical_device_count`, never `devices.len()`. Identity is the adapter name with parentheticals stripped, matched only *across* compute families — one card cannot appear twice under one API, so `Vulkan0` + `Vulkan1` with identical names is always two cards, while `CUDA0,CUDA1,Vulkan0,Vulkan1` on two cards pairs into two. A name that doesn't match counts as another card, so the failure direction keeps a real GPU visible. That count gates the multi-GPU placement knobs, the TUI/CLI `Device` column and `doctor`'s per-server summary; the raw selector count gates only the `device` row. Both are answered per *server* — the selected one in the picker, the launch's own (`ManagedRow.server`, else the selector's owner, else the backend's default) in the running-launch settings view — because a launch can only use the devices its own binary sees.

`doctor` carries a config-only server advisory through the `Backend::config_servers` hook (`config_server_catalog` / `missing_configured_servers`): `server_binary_missing` (Warning) and `servers_configured` (Info summary).

Symbol anchors for the TUI side: `render_header_badge` (the backend chip in the header gap slot), `LaunchPickerState::ctx_presets` (per-model ctx ladder, capped at the model's native window and extending to `MAX_CTX_TOKENS` = 1 Mi), `walk_device_cursor` / `LaunchPickerState::toggle_focused_device` (the Device checkbox row), and `server::debug_fake_multi_gpu` (the `LLAMASTASH_DEBUG_FAKE_GPUS` fan-out).

Not covered: cross-server physical-GPU dedupe — `--list-devices` surfaces no PCI id. See [`plans/2026-07-16-001-feat-server-abstraction-plan.md`](plans/2026-07-16-001-feat-server-abstraction-plan.md).

### MTP (multi-token prediction) speculative decoding

Auto-detected and on by default, on llama.cpp. Two capability signals resolve at discovery scan: an *embedded* head (`ModelMetadata.mtp`, from `{arch}.nextn_predict_layers > 0` — Qwen3.5/3.6, GLM-4.x, DeepSeek) and a *separate* head (`DiscoveredModel.mtp_head` via `scanner::find_mtp_head`, an `mtp-*.gguf` sibling — the Gemma-4 shape). `mtp-*.gguf` heads are excluded from the launchable catalog like mmproj (`is_mtp_companion`).

Enable is a **launch-only tri-state**, `MtpEnable { Auto, On, Off }` (`--mtp auto|on|off`) — there is no `config.yaml` entry; it persists in `last_params` / presets like any other launch choice. Intent and truth are separate channels: the user's choice is the declared `mtp` knob (`Bool` + `AutoKind::Capability`, so an unset or `Auto` knob means "capability decides"), read through `LaunchParams::mtp_intent`, written through `MtpEnable::store` — the one home for that mapping; `compose_and_spawn` resolves it against real capability into a transient `LaunchParams.mtp_directive` (`resolve_mtp_directive`), which is never written back onto the knob. llama.cpp's `compose` emits `--spec-type draft-mtp` (plus `--model-draft <head>` for a separate head) **before `--fit-ctx`**, so `--fit` is MTP-aware. The per-step draft count is the neutral `mtp-draft-n` knob (`--mtp-draft-n`): llama.cpp maps it to `--spec-draft-n-max`, so no backend-specific scalar rides the neutral IR.

The flag is emitted only when genuinely capable — passing it to a non-MTP model is a hard server launch failure, so a force-on against a non-capable model warns and skips, and a non-chat launch (embedding / rerank) never speculates. A user already hand-driving speculation through `extras` defers the whole path, via the `Backend::speculation_set_in_extras` predicate (llama.cpp matches `--spec-type` through the neutral `extras_have_flag`), asked before `resolve_mtp_directive` so the generic path names no flag. A generic server entry gets no MTP automation; ds4's `--mtp` head is an ordinary `mtp-model` knob set in a preset.

Surfaces: a `↯` capability glyph in the TUI (`discovery::MTP_LEGEND`), the generated `mtp` knob row shown only for MTP-capable models (its quad ring is `cycle_bool`'s inherited → auto → on → off), and per-model `status` `params.mtp` `{enable, active, acceptance, draft_accepted, draft_generated}`. `enable` reports intent off the knob; `active` reports truth. `active` (`Backend::mtp_active`) and `acceptance` (`Backend::draft_acceptance`) come from the owning backend, not the generic directive: llama.cpp reports active off the emitted `--spec-type` and parses its own `draft acceptance = …` log line,.

The MTP path names no backend: llama.cpp's flags and log parse live in `backend/llama_cpp/` (`compose.rs` + `telemetry`), and detection is generic and header-keyed. `pull`'s `download_repo` grabs mmproj and MTP-head siblings alongside the model (one per kind by default; `--no-companions` / `--all-companions`, same-repo name-pattern only). See [`plans/2026-07-14-001-feat-mtp-speculative-decoding-plan.md`](plans/2026-07-14-001-feat-mtp-speculative-decoding-plan.md).

### One weight figure per launch

`launch_service::launch_resident_bytes` measures a launch's weights once, and every consumer takes that one number: the probe-timeout scaler, the backend's own cache-cap arithmetic in `Backend::resolve_knobs`, and the admission projection. The figure is what the launch **holds resident** — the model's on-disk total minus the tensors llama.cpp marks `TENSOR_READ_LAZY` and reads row-by-row from the mapping (today the per-layer embedding table `qwen4exp` and `gemma4` carry; 26.8 GiB of `unsloth/Qwen3.8-Flash-Next-UD-Q4_K_XL`'s 103.7 GiB).

The streamed sizes ride on `ModelMetadata::lazy_tensor_bytes`, per tensor rather than pre-summed, because `--lazy-mode auto` applies a 4 GiB size threshold per tensor and the mode is a launch-time argument (`on` drops the threshold, `off` disables streaming and the subtraction with it). For a split GGUF the scanner concatenates every shard's list: the tensor usually lives in a later shard while only shard 1 is parsed, so a shard-1-only list reports none. mmap is irrelevant to any of this — see `gguf::memory::streamed_bytes`.

On a UMA host the gate budgets `min(ram_free, gtt_free)` (`admission::effective_free_bytes`). Inside an LXC container on an AMD APU (`util::process::linux_lxc_container`: `/run/systemd/container`, `container=` in `/proc/1/environ`, or an LXC cgroup path) `MemTotal` is the container limit, and amdgpu GTT allocations are not charged to that limit. So a launch the backend reports as fully GPU-resident (`Backend::gpu_resident`; llama.cpp: every layer offloaded, no `n-cpu-moe`, `device` not `none`) budgets GTT free alone, and `engine_pool_total_bytes` uses the GTT total so both sides of the gate use one pool. Any launch with CPU-side weights keeps the `min` rule, because the container limit applies to them. Admission can therefore admit more in an LXC container than on the same box's bare metal only for a fully offloaded launch. The TUI VRAM gauge also skips its RAM clamp in that container case.

`--force` on `start` turns an admission refusal into a warning and launches anyway, and reserves the projected demand on the ledger regardless (`Ledger::reserve`) so a second launch is not admitted against memory the forced one is already taking. The warning reaches the human output and the `--json` `warnings` array alike. It rides `StartParams::force` and is CLI-only by construction: the proxy's auto-start path builds `StartParams::default()`, so a request from the network can never set it.

**An admitted launch keeps its projection.** The demand the gate priced a launch at is stamped on its `state.running` row (`RunningSnapshot::projected_demand_bytes`, unset for a disk-streaming or adopted row). That is the figure `proxy::eviction::make_room` credits it for when something bigger needs the memory: credit and refusal come from one projection, so the make-room arithmetic has one unit instead of two estimates that can disagree.

**Make-room, then refuse.** When admission refuses a **proxy auto-start**, the proxy does not answer 503 yet: `eviction::make_room` takes the refusal's own numbers back out of the error `data` and unloads idle launches, least-recently-used first (MRU stamps, a launch never touched sorts oldest), stopping at the first set whose credit covers the shortfall. Then it waits for the sampled free memory to catch up (up to 20 s, or two sampler ticks when `daemon.metrics_interval_secs` is above 10 s, since the retry is priced on the same sample) and retries the launch once; admission runs again and stays the authority. It is all-or-nothing: if every eligible launch together cannot cover the shortfall, nothing is stopped, because unloading models for a launch that still will not fit is a pure loss. Never a candidate: a launch with a request in flight, a non-auto-start launch (manual or preloaded), a launch whose preset pins `idle_ttl_secs: 0`, and one nothing can size. A launch is stopped only after a fresh check that it is still `Ready` with nothing in flight, since selection happens up to the stop grace before the stop. Credit uses `launch_resident_bytes`, the same figure admission measures a launch with, so a launch and a split GGUF are both sized across every shard. `start --force` and the CLI/TUI paths never make room; the refusal stands and `--force` is the operator's own override. A proxy auto-start the gate **admitted** that then dies before `Ready` is the same evidence from the other side: the demand was priced and the free-memory reading was not, since `MemAvailable` counts a resident mmap-backed engine's weights as reclaimable page cache. `eviction::make_room_after_launch_death` runs with the dead launch's own priced demand as the ask — never a shortfall, because a shortfall is what just lied — and retries the launch once. It fires only on a death that could have been memory (the child exiting, or the strict-fit clamp refusing the launch), never on a readiness probe timeout, a stop, or a launch that died inside 5 s; and the allowance is one eviction per request, so a request that already made room on a refusal makes none here. Because the ask is the whole demand rather than a shortfall, covering it can take several idle launches. A retry that reaches `Ready` removes the dead launch's row, and a retry that fails leaves both `Error` rows for diagnosis.

**Live UMA admission reserve.** `daemon.unified_memory_reserve_percent` is
`auto` (default) or an integer 0–99. `launch::headroom::MemoryReserve` validates
and serializes this scalar for config and IPC. Auto keeps 25% on Apple Silicon
and adds no percentage on other UMA hosts; explicit overrides affect only UMA.
`admission::available_pool_bytes` chooses the existing RAM/GTT-constrained pool
(or the launch-specific LXC exception), then the shared headroom calculation
applies once. Engine cache/OS reserves, compute overhead, and the in-flight
ledger remain independent.

`daemon::memory_policy::MemoryPolicy` serializes updates, writes the config leaf
through the comment-preserving writer, which reparses the complete edited YAML
before replacing the file, then publishes the new setting. A failed
write leaves admission unchanged; a disconnected caller cannot interrupt the
persist/publish sequence. Reserve and preset writers share the config mutation
lock. Admission, proxy make-room waits, and backend shared-memory budgeting read
the same live setting. Running launches are unaffected. Status and the editor
share the host-wide pre-reservation budget; an LXC GPU-only launch can have a
different budget as described above.

### DeepSeek-V4 KV estimate

deepseek4 KV is modeled from the header in `gguf::memory` (per-layer `attention.compress_ratios` + `attention.key_length`: a raw recent window plus `ctx / ratio` compressed rows of F32 latents), whichever server runs the file. The generic GQA figure over-counts ~8x at long context. ds4 itself runs as a `backend.generic` entry (`docs/usage.md` § Running ds4 as a generic server).

## Proxy comparison — Ollama, LM Studio, llamastash

All three engines expose an OpenAI-shape local server, so any agent that speaks the OpenAI REST contract attaches to any of them by swapping the base URL. The interesting differences are behavioral: what happens when the requested model isn't loaded yet, whether the server can keep several models resident, and what it does when a launch fails. These shape the agent experience more than the wire surface does.

- **Ollama** runs one HTTP server backed by a central `Scheduler`. Requests for an unloaded model flow through `scheduleRunner`, which asks the scheduler for a runner; if none exists, the scheduler launches one (each model is its own `llama.cpp` subprocess). Multiple runners can be resident concurrently, bounded by VRAM and the `OLLAMA_MAX_LOADED_MODELS` env. Eviction is refcount-gated with a keep-alive TTL (default 5 min). If a launch fails the request fails — Ollama treats `body.model` as exact intent and has no cross-model fallback. The `:cloud` suffix is a separate passthrough that signs and forwards requests to `ollama.com`.
- **LM Studio** uses Just-In-Time (JIT) loading: the first request to an unloaded model loads it inline. By default `Auto-Evict` is on, which means JIT keeps **one model resident at a time** — loading a new one unloads the previously JIT-loaded model (manually-loaded models are exempt). Idle TTL defaults to 60 min, resets on every request, configurable per-request via `"ttl"`. No documented fallback for load failures.
- **llamastash** auto-starts a dormant model via `route::handle_not_running` → `launch::auto_start`, with concurrent requests for the same `ModelId` coalesced through `proxy::coalesce::Coalesce`. Coalescing only covers proxy-driven launches, so before spawning, the leader also looks for a supervisor already serving the file (`Launching` / `Loading` / `Ready`) and attaches to it instead — a CLI/TUI launch still loading never picks up a duplicate. The launch mode resolves as endpoint (`/v1/embeddings`, `/v1/rerank`, the image and audio routes) > recorded `last_params` > GGUF hint, and a chat-hinted model is never launched in a non-chat mode; the media modes are declared-only and routing-only: a media route reaches a row only because that row declares the mode, and the mode changes no launch argv. Multiple models can stay resident at once (whatever the host fits). When a launch fails and another supervisor is already `Ready`, the proxy picks a family-MRU fallback (`pick_fallback` in `proxy/mru.rs`) and stamps `x-llamastash-served-by` + `x-llamastash-fallback-reason` (`launch_failed` for in-family substitution, `family_mismatch` for cross-arch picks or a missing arch on either side). Only Ready launches that serve the request's mode are candidates (`launch_serves_mode` in `src/proxy/route.rs`), and embedding and rerank requests never fall back at all. Idle-TTL eviction (`proxy.idle_ttl_secs`, default `1800` = 30 min; `0` disables) sweeps proxy-auto-started supervisors when both refcount and last-touch are quiet — `LaunchOrigin::Manual` rows from TUI/CLI `start` are exempt, mirroring LM Studio's rule. A preset overrides that deadline per launch with its own `idle_ttl_secs` (`0` = never unload), and a launch the gate cannot admit is not refused until the daemon has tried to make room by unloading the least recently used idle auto-starts (`eviction::make_room`). The proxy serves **two API surfaces in parallel**: the OpenAI compat endpoints (`/v1/...`) are the primary inference surface, and the Ollama discovery endpoints (`/api/tags`, `/api/version`, `/api/ps`, `/api/show`) ship so Ollama-shape discovery libraries (`ollama-python` default path, `OLLAMA_HOST` env detection) recognise llamastash without code changes — see `src/proxy/ollama_compat.rs`. The Ollama *inference* endpoints (`/api/chat`, `/api/generate`, `/api/embed`) are deferred to a future plan (TODO §Low priority). See `src/proxy/` and [`plans/2026-05-21-001-feat-proxy-router-plan.md`](plans/2026-05-21-001-feat-proxy-router-plan.md).

| Behavior | Ollama | LM Studio | llamastash |
|---|---|---|---|
| Auto-start unloaded model | Yes (scheduler) | Yes (JIT) | Yes (`auto_start` + coalesce) |
| Multiple loaded at once | Yes, VRAM-bounded | No by default (Auto-Evict on) | Yes (whatever fits) |
| Idle TTL eviction | 5 min, refcount-gated | 60 min, request-resets | 30 min default, refcount-gated, auto-start only (`proxy.idle_ttl_secs`, overridable per preset with `idle_ttl_secs`; `0` never unloads) |
| Single-flight coalesce on concurrent first-requests | Implicit via scheduler channel | Not documented | Explicit `Coalesce` map keyed on `(ModelId, launch name)` |
| Fallback when load fails | None — request fails | None documented | Family-MRU pick, headers stamped (`x-llamastash-served-by` + `fallback-reason`) |
| Body pass-through (no `model` rewrite) | Re-routes by name, may rewrite | OpenAI-shape pass-through | Byte-pure forward via `StreamBody` |
| Loopback-only by default | No (configurable bind) | Yes (`127.0.0.1`) | Yes; opt-in LAN bind (`proxy.host`) behind a required bearer key |
| OpenAI-compat `/v1/...` surface | Yes (added later) | Yes (primary surface) | Yes (primary surface) |
| Ollama discovery `/api/tags` etc. | Yes (native) | No | Yes — `/api/tags`, `/api/version`, `/api/ps`, `/api/show` (Tier 1) |
| Ollama inference `/api/chat`, `/api/generate` | Yes (native) | No | **Deferred** (Tier 2 — TODO §Low priority) |

**Roadmap note.** The family-MRU fallback is the one behavior neither Ollama nor LM Studio surfaces — both fail the request when a launch fails. For agents that don't read response headers the substitution is invisible, which is worth re-considering before v1 ships (do we want this to be opt-in via `proxy.fallback: false`?). Idle-TTL eviction landed in `37d389a` and follows the Ollama shape — refcount-gated, auto-start only, with manually-launched models exempt (LM Studio's rule).

### Named launches (`model@name`)

One model can run several times at once, each carrying a user-chosen name, so a
request can say *which* copy it wants. The rules, all in one place:

- **The split** is `launch::resolve::parse_named_reference`: the whole reference
  is resolved against the catalog first, so a GGUF whose own file name contains
  an `@` still wins, and only a miss is re-read as `<model>@<name>`, split at the
  **last** `@`. The name half has to *be* a launch name (below), so a reference
  the writer would never have produced is not a name reference at all. The
  proxy, the CLI resolver and `show` all call it, so no surface can drift on
  where the name starts.
- **The comparison** is `launch::resolve::name_matches`, ASCII-case-insensitive
  like every other reference in the product. `RunningSnapshot::carries_name` is
  the one join from a launch to its name, keyed on `launch_id` (a port is reused
  the moment its launch stops) and used by the proxy's supervisor walk, the
  auto-start attach and the daemon's duplicate gate alike.
- **The namespace** is per model and per live launch. `compose_and_spawn`
  refuses a second live launch of one model under one name and claims the name
  for the duration of the spawn (a `Drop` guard over a registry set, mirroring
  `reserved_ports`), because the check and the row insert are not otherwise in
  one critical section. An `error` launch does not hold its name.
- **The charset** is one predicate, `launch::resolve::is_launch_name`: non-empty,
  ASCII letters / digits / `-` / `_` only. The writer
  (`validate_launch_name`, at `--name`'s value parser, the TUI dialog and the
  daemon's gate for raw JSON-RPC callers) trims and then applies it; the reader
  (`parse_named_reference`) applies it to the name half. Sharing it is what
  keeps a malformed address cheap: `qwen3@co der` resolves as a plain reference
  and misses, instead of auto-starting a launch the daemon then refuses and
  spending one of that model's three auto-start failures per minute. The
  accepted name is echoed as
  `launch_name` on the `start_model` response (omitted when unnamed), and the
  `status` wire omits `name` on unnamed rows rather than emitting `null` —
  the same omit-when-unset convention `state.json` uses.
- **Resolving a name to a launch** prefers the rows that are still addressable.
  Because an `error` launch does not hold its name but does keep its
  `state.json` row, a relaunch under the same name coexists with the row it
  replaced. The CLI resolver skips `error` / `stopping` / `stopped` rows — the
  same set the proxy's `attach_target` skips — and falls back to them only when
  no live launch answers, so the address reaches the running copy while
  `stop <name>` can still clean up one that failed to load.
- **The preset an auto-start uses** is the one the address names. A proxy
  auto-start of `<model>@<name>` looks for a preset called `<name>` (compared
  with `name_matches`, so it follows the address's case rule) and takes it as
  the launch's `PresetDefault` layer, falling back to the model's `default:`
  when none answers. That one resolved preset also feeds
  `inherited_launch_identity`, so a preset's `backend:` / `server:` apply
  alongside its knobs rather than being resolved a second time from the
  model's `default:`. A preset chosen this way also outranks `default: auto` —
  it is an explicit choice, not a default. Scoped to `LaunchOrigin::AutoStart`:
  a request body carries only `model`, so the address is a client's only
  channel, while `start --name` and the TUI already have `--preset`.
- **The name a preset launch takes** is the reverse rule. A manual launch with a
  preset and no name (`start --preset coder`, a launch file, a TUI preset stop)
  is named after the preset in `compose_and_spawn`, before the duplicate gate,
  so it gets the same `<model>@coder` address and a second copy is refused like
  a duplicate `--name`. A preset name that is not a launch name leaves the launch unnamed.
- **A named reference with no launch of that name** goes to the model's only
  launch when that launch is unnamed and the name is not one of the model's
  presets (`route::decide`), instead of loading a second copy with the same
  settings. A Ready launch is forwarded to; a loading one is reached by dropping
  the name, so the unnamed auto-start attaches to it and waits. A name that is a
  preset still auto-starts under it.
- **A server that accepts one `model` value** (a generic entry with
  `rewrite_model: true`) sets `backend::REQUEST_MODEL_KEY` in its
  `launch_config`; `forward_to_upstream` then writes that value into
  `body.model`, so a plain or cross-named request still reaches it.
- **A plain reference to a model that runs more than once** goes to a Ready
  unnamed launch before a named one (a named launch has its own address), then
  to the newest by `L#` counter (`route::pick_ready_launch`). The counter is
  compared as a number, so `L10` is newer than `L9`.
- **The published ids** come from two different places by design. Catalog rows
  are published through `published_id_index` (`util::paths`); named rows come
  from the live launch registry, and take their model half out of that same
  index so a named id can never be the ambiguous bare stem. A named id exists
  only while its launch runs; a request for one that has stopped auto-starts a
  fresh launch under that name, which is why the unbounded namespace is safe.
- **The single-flight key** is `(ModelId, Option<name>)`, so two concurrent cold
  requests for two names of one model produce two launches rather than sharing
  one silently.
- **Persistence** is `RunningSnapshot.name`, `skip_serializing_if` so an unnamed
  row is byte-identical to a pre-feature one. The name rides the snapshot rather
  than the supervisor for exactly one reason: the orphan sweep re-adopts from
  `state.json` across a daemon restart, and the address has to survive it.

Design and tradeoffs: [`plans/2026-09-03-002-feat-named-launches-plan.md`](plans/2026-09-03-002-feat-named-launches-plan.md).

## Model lifecycle

```mermaid
stateDiagram-v2
    [*] --> Launching: start_model
    Launching --> Loading: process spawned, PID known
    Launching --> Error: spawn failed
    Loading --> Ready: /health returns 200
    Loading --> Error: probe timeout / process exit
    Ready --> Stopping: stop_model
    Ready --> Error: process exit unexpectedly
    Stopping --> Stopped: SIGTERM grace OK
    Stopping --> Stopped: SIGKILL after 5s
    Error --> [*]: dismiss
    Stopped --> [*]
```

A Ready process that exits without a stop request (a crash, the kernel OOM killer) goes to `Error`, with its exit code or signal and its last log lines as the cause. The row stays in `status` and the TUI until the user stops it; the proxy skips it, and a new request auto-starts a replacement.

Each launch is owned by a `ManagedModel`. The supervisor health-probes `/health` every 500 ms during `Loading`; transitions to `Ready` on first 200 OK. After Ready, a longer 30 s liveness re-check runs in the background.

Per-launch logs are tee'd to a 10 MB × 5-file rotating log on disk and a 4K-line in-memory ring buffer so the TUI's Logs tab and the `logs_tail` IPC method don't need to re-open files.

`llama-server` children are started in their own session (`setsid` on Linux) so they survive a daemon *crash*. Every deliberate exit — `daemon stop`, SIGINT, SIGTERM, the IPC `shutdown` — stops them first (`stop_all_managed`, 5 s grace), so an orphan only ever exists after a crash. On the next start, the orphan sweep re-adopts each entry in `state.running` only after three-factor confirmation:

1. PID is alive (`kill(pid, 0)` via sysinfo).
2. Recorded port answers on `127.0.0.1`.
3. The port's `/v1/models` advertises the recorded model. `data[].id` is
   matched against the recorded full path (older llama-server echoed the `-m`
   value) **or** the file basename (llama.cpp `b9245+` reports only the
   basename as `id`). A *differing* full-path id is still rejected, preserving
   the PID-reuse guard.

A failed factor drops the entry from the running snapshot. Unmanaged `llama-server` processes the daemon doesn't own surface read-only in `status.external` — kernel threads are de-duplicated, so a multi-threaded child counts once, not once per thread.

**External rows are re-swept, not frozen at boot.** The boot sweep runs once; `orphans::spawn_resweep` re-runs the scan every 30 s (`RESWEEP_INTERVAL`) with nothing recorded, so a tick is one process-table scan with no probing, and merges the result into the same slot `status` reads. A row survives on liveness, not on being re-found: the scan matches a process-table basename plus argv, so it can miss a live server (a renamed or wrapped binary, a port on a flag it doesn't know), and that server still holds a port and GPU memory. Such a row is kept while its own process lives — a pid whose recorded start time no longer matches was recycled, so that row drops instead of describing a stranger — and a row carrying a launch **name** wins over a scan row for the same pid only when the two rows agree on which process that pid is, because a scan can never reproduce the name that makes the `<model>@<name>` address work. The scan and the merge run on a blocking thread, off the async runtime and off the write lock every `status` read waits behind, and the write step drops any row a `stop --external` removed while the scan was in flight rather than resurrecting it. Merged rows are sorted by pid: the scan walks a hash map, and unsorted rows would reshuffle the `status` table and the TUI list every tick. A process whose parent is the daemon is never listed — that is a supervised child, including one mid-spawn that no supervisor has registered yet.

**A confirmed entry is demoted, not restored.** `state.running` is cleared on every boot and each adopted snapshot is projected into an `external` row (`ExternalProcess::from_adopted`), because rebuilding a `ManagedModel` would mean re-attaching to a dead daemon's pipes — there is no way to resume log capture or the health monitor for a child this process never spawned. The consequences are deliberate: the row accepts `stop_external` and nothing else, it is **not** re-published on `/v1/models`, and `route::decide` cannot pick it, so the next proxy request for that model starts a new launch beside it. What does survive is the launch **name**, carried onto the row so `status` still renders `<model>@<name>` and `stop <name>` still reaches it — the one piece of the address a crash would otherwise take with it.

**Nothing is re-launched at boot either — except what you ask for.** `daemon.preload:` (or a preset pinning `preload: true`) names the models that should be warm the moment the daemon is up, and `daemon::preload` starts them: each entry (a `list` reference, a `<model>@<preset>` address, or a launch file) goes through the normal `compose_and_spawn` with `LaunchOrigin::Manual`, so the admission gate prices it like any other launch and the idle sweep cannot unload it. Launches run sequentially in list order — two concurrent launches read the same free-memory sample and can both be admitted against memory only one fits in, which is what the gate exists to prevent — so the list doubles as a priority order. An entry that names nothing, or that does not fit, logs one line and is skipped: preload never blocks or fails the boot. A preset that pins `preload: true` has to be keyed to exactly one model, because a preloaded launch is manual intent and no sweep or make-room pass may ever take it back: an arch or wide-glob key would pin every model it matches and the boot would start them one after another until admission refused, so such a key is skipped with the count it scoped. Launch-file entries take `~` paths, expanded before the file is read. The daemon waits for the first discovery scan to populate the catalog before resolving references, since entries resolve the way CLI references do.

## Daemon idle shutdown

Off by default. With `daemon.idle_timeout_secs` above `0`, a poller
(`src/daemon/idle.rs`) shuts the daemon down once nothing has needed it
for that long — the walk-away case where a laptop stays awake because
nobody ran `daemon stop`.

"Needed it" is a last-activity clock, not a snapshot: the control-plane
and proxy accept loops both stamp it at connection open and close, so a
one-shot CLI call or an agent request that lands between two polls still
counts. A launch keeps the daemon up only while it is live — a crashed or
stopped child is a terminal registry row, not work.

Children survive daemon exit as always, and the next client attach
respawns the daemon. The exception worth knowing: the OpenAI-compat proxy
dies with it and nothing external respawns it, so an agent pointed at the
proxy URL sees a dead port until something re-attaches. Proxy traffic
counts as activity precisely so that doesn't happen mid-session.

## Daemon stop and restart

Every client-side path that has to know the daemon is gone waits on one
function, `daemon::restart::shutdown_and_wait`: call the `shutdown` RPC, then
poll the lockfile until the old process is gone. Four callers — `daemon stop`,
`daemon restart`, the TUI's `Ctrl+R`, and the `--llama-server` reconcile in
`cli::client::connect_or_spawn`, which re-spawns the running daemon on a
different `llama-server`. Waiting on the lockfile is the whole point. The RPC
only *requests* teardown — the daemon still has to drain connections, stop
every managed launch, and drop its `flock` — so a caller that returns on the
answer races the replacement launch into "already running". The reconcile's
deleted helper polled `Client::connect` instead, and that only reads
`runtime.json` — it never probes the port — so it returned as soon as the
handshake file disappeared, which is before the lock is dropped
(`run_foreground` stops the managed launches, removes the handshake, then lets
the lock guard go), and otherwise just slept its fixed 3 s. The window here is
the longest child stop grace the daemon reported plus 5 s, floored at 10 s. It
reports `Stopped`, `NoChannel` (nothing reachable over IPC — the caller then
decides between "genuinely down" and a stale PID that needs signalling), or
`StillExiting { pid }`. `daemon restart` refuses to spawn on that last one;
plain `stop` calls it success, and the reconcile logs and re-spawns anyway — a
failed background reconcile should not fail the command that triggered it. A
handshake that points at a process no longer holding the lock is cleared on the
way out, so a crash does not wedge the next start.

The TUI's `Ctrl+K` is the one client-side shutdown outside that function: it
fires a bare `shutdown` RPC and returns immediately, because nothing is re-spawned
behind it and the TUI must not block on the teardown.

`daemon restart` resolves the new daemon's options (`prepare_start`) before it
stops anything, so a flag or a `config.yaml` that cannot produce a daemon
fails while the old one is still up. It then waits on the state dir those
options resolved to rather than the ambient one, so a restart driven with
`--state-dir` acts on that daemon. `shutdown_and_wait` also drops its IPC
client before it polls: the control plane drains down to zero active
connections, and a client left attached makes that drain run its full 2 s.

The restart's start half is the CLI's `daemon start` path unchanged — same
flag set (`DaemonStartArgs`), same config migration, LAN proxy-key
provisioning, and backend precheck. The TUI's restart skips that half: it
re-spawns the `DaemonOptions` its own dispatch resolved when the TUI opened,
passed through as the child's argv. The daemon that comes up re-reads
`config.yaml` either way.

## Model identity

`(canonical absolute path, BLAKE3 of GGUF header bytes)`. The header is small (up to ~1 MB); hashing it gives an identity that survives renames but doesn't fingerprint the whole weight file.

The discovery scanner emits one entry per canonical path *within its cache repo* — symlinks dedupe to their target, so a real file and a link to it appear once — while two `models--…` repos whose snapshot symlinks land on one shared-store payload each keep a row. Keying on the target alone would collapse byte-identical files across repos into a single entry, leaving the other repo unlistable, unlaunchable by name and undeletable, with which one survived left to readdir order. Split GGUFs (`model-00001-of-00003.gguf`) collapse into a single entry whose launch target is shard 1.

**Rescans.** The daemon rescans on a debounced filesystem event (500 ms) and every 5 minutes (`discovery::watcher`). Open and read-only close events are dropped, because the scan's own directory walk and header reads produce them; passing them on made each rescan trigger the next. A rescan re-reads a header only on a `metadata_cache` miss (changed mtime or size, or a changed split sibling list), and the header parser steps over the tokenizer tables (`tokenizer.ggml.tokens` keeps only its reasoning markers).

**User-visible names** are derived, never stored, and all live in `util::paths`:

| Rule | What it yields | Where it shows |
|---|---|---|
| `model_file_label` | basename with a split set's `-NNNNN-of-NNNNN` collapsed | `CatalogRow::name`, `list` NAME, preset keys |
| `model_display_name` | that minus the extension | TUI titles, favorites |
| `model_public_id` | `display_label` where the source has one, else `model_display_name` | the plain `/v1/models` id |
| `model_group_label` | `owner/repo` for a recognized cache layout, else the parent directory's name | `list` REPO, the `repo` wire field |
| `model_qualified_id` | `<group>/<public id>` | the repo-disambiguated `/v1/models` id |
| `model_source_qualified_id` | `<source label>/<group>/<public id>` | the source-disambiguated `/v1/models` id |

`published_id_index` decides **per catalog**, not per row: each model takes the shortest rung of its id ladder — plain, repo-qualified, source-qualified — that no other model claims, and falls back to the canonical path when every rung collides. All rungs share one namespace, so a longer form can never shadow another row's shorter one. The source rung exists because the ordinary duplicate is one repo cached by two tools, which derives the *same* `owner/repo` from both roots: without it that pair fell all the way through to absolute paths, which then went into tool configs. Two same-named GGUFs used to publish one id twice, so every request for it 400'd `ambiguous_model` and neither model was reachable. The proxy's listing surfaces, the `ambiguous_model` `matches` array, and `init`'s tool-config patcher (for the download step as well as for favorites) all read ids out of this one index.

`resolve_model_with_candidates` is the inverse and has to accept everything the index can publish, or the proxy 400s on an id it just handed out. Its tiers: exact path → exact file name → exact plain id → either qualified rung (each in both the published stem and the `.gguf` spelling) → a split model's pre-rename shard-1 name → case-insensitive substring of name, parent or qualified id. A qualified rung two rows share stops there with `Many` rather than falling through: the substring tier below it cannot see the `.gguf` spelling at all (no published id carries the extension), so a string naming two real models came back as a 404 with nothing to retry from. The plain-id tier is load-bearing: `name()` keeps the extension, so without it a published stem fell through to the substring tier and fanned out against any longer name containing it (`demo-model` against `demo-model-Q4_K_M`). `tests/proxy_models.rs` and `launch::resolve`'s `every_published_id_resolves_back_to_its_own_row` pin the round trip.

## Backend-neutral substrate seams

Two extension seams exist so a safetensors/HF-format engine plugs in as a small predicate + projection + knob table, not a rewrite. The discovery seam has two consumers, vLLM and SGLang, which share its eligibility predicate (`serves_safetensors_only`), row projection (`project_safetensors_row`), snapshot detection and repo-id recovery — a leaf owns only its backend id; MLX is a follow-up plan. The per-backend native-knobs seam has consumers in vLLM and SGLang.

- **Two-layer discovery.** `discovery::hf_repos` is a backend-neutral enumerator that walks the **same** HF hub cache roots GGUF discovery scans and yields neutral `HfRepoCandidate` rows for non-GGUF repos (safetensors present, GGUF absent). A shared `config_to_metadata()` maps `config.json` + `tokenizer_config.json` into the generic `ModelMetadata` fields (arch, native ctx, chat template, tokenizer, mode hint, config-dim param estimate). A future engine supplies only an `eligible(&HfRepoCandidate) -> bool` predicate + a `project(candidate) -> DiscoveredModel` that stamps its `ModelSource` and overlays engine-specific quant. `ModelMetadata` carries an optional `quant_label: Option<String>` for non-GGML affine quant strings; GGUF leaves it `None`, so GGUF output is unchanged. The enumerator shares the cache **roots** with GGUF discovery, not its freshness machinery: it is a one-shot synchronous walk with no `notify` watcher or rescan-on-change wiring. The consuming leaf (MLX, plan 002) is what wires it into the rescan loop so safetensors rows refresh on pull/delete the way GGUF rows do — until then "same scan" means "same roots," not "same auto-refresh."
- **Per-backend knob declarations.** `Backend::knobs()` returns the `KnobDef`s a backend owns, declared in `src/backend/<id>/knobs.rs` and nowhere else. Every surface is generated from them — the CLI derives a flag, the TUI a row, persistence a key — so a new engine plugs in as a predicate plus a knob table rather than three parallel edits. Values live in one `KnobSet` on `LaunchParams`, and `emit_argv` turns them into launch input from each knob's declared `flag` + `Emit`, applying the same loopback/credential strip `compose` enforces on extras. See § The knob registry.

## GPU detection

The daemon runs a vendor probe chain at startup and again on a slow timer (`gpu.reprobe_interval_secs`, default 60 s; `0` disables it) for hotplug and late driver loads. Every probe runs, in order, and the daemon keeps the devices from all of them: one backend with devices gives that backend's snapshot, and two or more give a `Multi` snapshot. The result is stamped onto `status.gpu` and drives the host-pane render plus the recommender's VRAM-fit math. Step 5 is skipped entirely when `gpu.enable_vulkan_probe` is `false`.

| Order | Backend | Source | Platforms | What you get |
|---|---|---|---|---|
| 1 | NVIDIA | `nvidia-smi --query-gpu=…` (CSV) | Linux + Windows | name, total/used VRAM, **live util%**, **live temp** |
| 2 | AMD (ROCm) | `rocm-smi --showmeminfo vram gtt --json` | Linux | name, total/used VRAM, GTT (UMA), util%, temp |
| 3 | **DXGI** | `IDXGIFactory1::EnumAdapters1` + `GetDesc1` | **Windows only** | name, dedicated VRAM, shared system memory (UMA). **No live metrics.** |
| 4 | Apple Metal | `system_profiler SPDisplaysDataType -json` | macOS | unified-memory total |
| 5 | Vulkan | `vulkaninfo --summary` | Linux/Windows if Vulkan SDK present | adapter name only; surfaces under `Unknown` |
| 6 | — | (none) | all | `CpuOnly` — supervisor still runs |

### Per-tick refresh

A dedicated host metrics thread samples the OS and GPU and publishes completed readings through a bounded channel. Slow system calls leave the last snapshot available (initially `unsampled`). The daemon logs a warning when a reading runs more than five seconds late. IPC, proxy handling and shutdown can proceed without waiting for that thread. On Windows, sysinfo exposes only a generic ACPI thermal zone labelled `Computer`. It cannot identify a CPU package, so the sampler skips that WMI query and leaves `cpu_temp_c` unset.

A separate cheap path (`refresh_active`) runs on every host-metrics sampler tick (`daemon.metrics_interval_secs`, default 1 Hz). It only re-probes backends that have **live** fields to update (NVIDIA on every platform; AMD ROCm on Linux). DXGI-sourced AMD on Windows, Apple Metal, Unknown, and CpuOnly all return `None` so the sampler preserves the last snapshot and skips per-tick subprocess spawns entirely.

### DXGI shortcomings (Windows AMD / Intel)

The DXGI backend fills the slot that `rocm-smi` doesn't reach on Windows. It surfaces the adapter name, dedicated VRAM, and shared system memory (so UMA APUs like Strix Halo / Phoenix don't double-count weights against RAM). Vendor classification: `0x1002` AMD, `0x10DE` NVIDIA, `0x8086` Intel — Intel-only machines land under `Unknown` rather than mis-labelling.

What DXGI **cannot** give you (these are API limitations, not bugs):

- **Live VRAM usage.** `DXGI_ADAPTER_DESC1` is a static description. The host pane renders the dedicated total but VRAM-used stays `0`. Closing that gap requires `IDXGIAdapter3::QueryVideoMemoryInfo` (current-process budget only, not the supervised child) or vendor SDKs.
- **GPU utilization % and temperature.** Not exposed by DXGI at all. The host pane renders `—` for those columns, same convention as Apple Metal today.
- **Per-PID VRAM attribution.** DXGI is adapter-level. The right-pane block title shows `0 MiB VRAM` per managed launch on Windows AMD; the host-level total still surfaces correctly.

Closing the live-metric gap is tracked under R2: **ADLX** (AMD's official C SDK) gives util/temp/per-PID VRAM but is AMD-only and ships a redistributable runtime DLL; **NVML** (`nvml-wrapper`) gives the same for NVIDIA across Linux + Windows and would also obsolete the `nvidia-smi` subprocess shell-out; **Intel's IGCL** is the equivalent for Arc. None of these ship in 0.0.2.

Filtered out before classification: software adapters (`DXGI_ADAPTER_FLAG_SOFTWARE`) and Microsoft Basic Render Driver (`VendorId == 0x1414`), so VM hosts without GPU pass-through correctly fall through to Vulkan / CpuOnly instead of reporting a phantom adapter.

## Right pane tabs

| Model focus state | Mode | Tabs shown |
|---|---|---|
| Not launched / external | (n/a) | Settings |
| Launching / Loading / Error / Stopped | any | Requests, Logs, Settings |
| Ready | chat | Requests, Logs, Settings, Chat |
| Ready | embedding | Requests, Logs, Settings, Embed |
| Ready | rerank | Requests, Logs, Settings, Rerank |
| Ready | unknown | Requests, Logs, Settings |

The source of truth is `App::available_right_tabs` (`src/tui/app.rs`) and `tabs_for_mode` / `tabs_without_mode` (`src/tui/tabs/mod.rs`).

The Requests tab reads `requests_tail` for the focused launch's id through its own poller (`spawn_requests_poller` in `src/tui/events.rs`), and only while the tab is open. Its table columns carry a rank and drop out as the pane narrows; the picker is `tui::columns::fit`, shared with the Models list.

The Chat / Embed / Rerank tabs hit the same OpenAI-compatible endpoints any external client would use (`/v1/chat/completions`, `/v1/embeddings`, `/v1/rerank`). This is deliberate: it proves the model is consumable by anything, not just LlamaStash's own smoke test.

## IPC surface

The daemon dispatches on `req.method`. Wire format: `{"jsonrpc": "2.0", "id": <int|null>, "method": "...", "params": {...}}`. Errors come back as JSON-RPC error objects; transport problems close the connection.

| Method | Purpose |
|---|---|
| `ping`, `version`, `shutdown` | Liveness, build metadata, graceful exit |
| `list_models` | Catalog snapshot |
| `status` | Managed launches + external + GPU info + daemon health block |
| `catalog_ready` | `{wait_ms?}`: `{first_scan}` — whether the discovery task's first scan has landed, waiting up to `wait_ms` for it. Read-only; what `llamastash start` blocks on so a model on disk is not reported as unknown seconds after `daemon start` |
| `proxy_aliases` | The `proxy.aliases` table audited against the current catalog: `{aliases: [{name, target, state}]}` in config order, `state` one of `ok` / `shadowed` / `dead` / `ambiguous` / `chain`. Read-only; what `list --json` prints under `aliases` |
| `start_model` | Spawn supervisor for a model |
| `stop_model`, `stop_all` | Stop a managed launch / all managed launches |
| `stop_external` | Kill an unmanaged llama-server (PID must already be in the external snapshot) |
| `logs_tail` | Tail snapshot from a launch's ring buffer |
| `requests_tail` | The proxy's request log: `{ summary, requests }` for one scope, newest first, `limit` rows (default 100). Scope is `launch_id` (one launch) when present, else `model_path` (one model), else everything |
| `presets_list / save / delete / show` | Per-model named preset CRUD, backed by the config `presets:` store |
| `presets_all` | Raw config `presets:` map (the TUI resolves each model's effective set client-side) |
| `favorite_list / add / remove` | Favorites CRUD |
| `delete_model` | `{path, plan_only?, expect?: {files, repo_dir?}}`: delete one catalog row. Refuses a path with no row, a row whose source has no local file (config- or backend-declared), a path a launch still holds in any state but `Stopped`, an external process on that path, and — when `expect` is given — a fresh plan that removes more than `expect` named. `plan_only: true` answers the plan and removes nothing, which is how a client builds its prompt and its `expect`. The removal runs on a blocking thread, then drops the rows whose files went and asks for a rescan, on both outcomes: `remove_dir_all` can fail partway. Returns `{path, files, repo_dir, description, message}` (`message` only on a real delete) |
| `last_params_list` | Persisted last-successful-launch params per model |

JSON-RPC error codes follow the spec (`-32601 Method not found`, `-32602 Invalid params`, etc.) plus `InternalError` for daemon-side faults. The `capabilities` method enumerates supported methods so clients can feature-detect.

`proxy_aliases` audits the `proxy.aliases` table against the catalog: the table is built once per daemon (`src/proxy/alias.rs`) and shared with the proxy through `MethodContext`, so its once-per-name warn set is one object process-wide. The same states the audit reports, the two proxy listings act on and the startup report acts on — the report runs once the catalog has its first row, because before it does every target would read `dead`.

Catalog readiness is a flag on `ModelCatalog` (`first_scan_completed` / `wait_first_scan`), set by the discovery task as soon as its initial scan has replaced the catalog. Nothing polls it: a client that must resolve a reference asks `catalog_ready` and blocks on the same signal, so the wait costs nothing on a daemon that has already scanned and ends the moment the scan does. `list` and `status` never wait, so a daemon mid-scan still answers immediately with what it has.

`memory_reserve_set` takes `{unified_memory_reserve_percent: "auto" | 0..99}` and returns
the updated `daemon.memory` snapshot after persistence succeeds. Unknown fields and invalid values are refused. A save
requires a writable config path. The TUI's m-key editor uses this method and
only reports success after the daemon has persisted the change.

### `status` response shape

Beyond the `models` / `external` / `gpu` shapes, the `status` response carries these top-level objects. All of them mirror into the CLI's `status --json` (`src/cli/output.rs::status_json`), so agents on the CLI surface see the same view as raw IPC clients.

- **`host`** — always an object, never `null`. Populated by the daemon's host-metrics sampler (`daemon.metrics_interval_secs`, factory 1 Hz).
  - `cpu_pct` (f32, 0..=100, mean across cores), `ram_used_bytes` / `ram_total_bytes` (u64).
  - `gpu_util_pct` / `gpu_mem_used_bytes` / `gpu_mem_total_bytes` / `gpu_temp_c` — each `Option`, omitted on backends that don't surface them.
  - `gpu_backend` (string), `gpu_device_count` (u32).
  - `unified` (bool) — GPU shares one physical pool with the CPU: Apple Silicon, an AMD/Intel UMA APU, or an NVIDIA coherent-UMA part such as GB10.
  - `uma_shared_total_bytes` / `uma_shared_used_bytes` (`Option`) — the system-RAM-backed portion of a UMA pool (AMD GTT).
  - `uma_class_source` (`Option`) — how the unified-vs-discrete verdict was reached: `"explicit_dxgi_uma"`, `"nvml_no_framebuffer"`, `"carve_signature"`, or `"discrete"`; `null` on Apple Metal and non-classifying backends.
  - `gpu_backend` values: `"cpu_only"`, `"nvidia"`, `"amd"`, `"apple_metal"`, `"unknown"` (Vulkan-only fallback), `"multi"` (two or more backends each found a device), or the sentinel `"unsampled"` returned between daemon start and the sampler's first tick. Clients gating UI on backend kind must treat `"unsampled"` as "not yet known", not as a real reading.
  - `gpu_devices` (`Option<[…]>`) — present only on multi-GPU / multi-backend hosts, one row per device: `{selector, backend, name, total_memory_bytes, used_memory_bytes?, utilization_pct?, temperature_c?}` (`?` = omitted when the vendor tool doesn't surface it). `selector` is a backend-prefixed *display* label (`Nvidia0`, `Amd0`), **not** a `--device` value — launch selection draws from the `servers` catalog instead.
- **`servers`** — `{id, backend_id, binary, name, devices, label?}` per configured server. Every launch-device surface reads this (it replaced the old flat `device_catalog`). `label` is the display name: the configured `name:`, else the probed compute backends (`rocm+vulkan`), else the build folder on a collision or a failed probe (`probe_devices` returns `None`), else the backend's `deviceless_accelerator` when its probe answered with no devices (llama.cpp: `cpu`); repeats get `-2`; omitted when none applies.
- **`backends`** — one row per registered backend: `{id, installed, accelerators, server_labels, enabled?, binary?}`. `server_labels` is one label per `servers` entry of that backend, in catalog order, then the backend's `status_server_labels` (generic: entries without `model:`, which never reach the catalog); a server without a `label` reads as the backend's `accelerators` joined with `|`, else its binary's file name.
- **`daemon.memory`** — `{unified_memory_reserve_percent, default_reserve_percent, available_bytes, admissible_bytes}`. The setting is `"auto"` or an integer 0–99. The optional default is 25 on Apple Silicon, 0 on other detected UMA hosts, and null when UMA policy is unavailable (a non-UMA host, or no sample yet). Available bytes are the host-wide constrained pool before additional headroom; admissible bytes apply the configured headroom before in-flight reservations. Byte figures are null without a usable UMA memory sample. `MemoryBudget::preview` uses the same pure percentage calculation as admission. Host memory gauges continue to show raw totals.
- **`daemon.build`** — semver from `CARGO_PKG_VERSION`; matches `--version`. The TUI compares it with its own version and, when they differ, opens a notice popup once per session. Nothing restarts the daemon on its own.
- **`daemon.server_path`** — absolute path to the `llama-server` binary resolved at startup, `null` when unset.
- **`daemon.preload`** — `{entries, presets}`: the `daemon.preload:` list as configured and the number of preset entries pinning `preload: true`. Always present, empty when nothing is configured, so "preload not asked for" is distinguishable from "not read". Whether a given entry actually came up is visible in `models[]`, because a preloaded launch is an ordinary running row (`origin: manual`) that a refusal skips with one log line.
- **`proxy`** — `{enabled: bool, listen: Option<String>, status: "disabled" | "listening" | "port_in_use" | "unbound", bind_error: Option<String>, ui_url: Option<String>}`. `listen` is the attempted address (`"127.0.0.1:<port>"`) in every state except `disabled`, where it is `null`. `bind_error` is non-null only on `unbound` (an unexpected bind failure beyond port-in-use). `ui_url` is the port-stable web-UI origin (`"http://<listen>/ui/"`), non-null **only** when `status: "listening"` — the one state that serves `/ui`. The CLI renders it as a `web ui` row.
- **Per-model rows in `models[]`** additionally carry:
  - `request_stats`: totals of the proxy requests the launch served, plus the hosts and connections those requests came from (see Request log above). Scoping is strict: a launch's totals come from its own id.
  - `latest_rss_bytes: Option<u64>` and `latest_cpu_pct: Option<f32>` from the per-launch resource sampler; both are `None` until roughly one tick (~1 s) after launch.
  - `preset_count: u32` (how many presets the model resolves, per-model ∪ arch) and `default: Option<String>` (the config-only default preset name). The full set lives in `presets_list`.
  - `preset: Option<String>` — the preset this launch actually resolved: the name a client flattened (`start --preset`, a launch file, the TUI's named cycle stop, sent as the `preset` start param), the one a `<model>@<name>` auto-start address selected, or the model's config `default:` on a no-selection launch. Omitted entirely when no preset was in play (`--preset auto` included), the same only-when-set convention `name` uses. Distinct from `default` above, which is the config hint regardless of what launched. Rendered as a read-only `preset` row in the TUI running view and in `show`'s running block.
  - `backend: String` — the backend the launch actually resolved to, stamped on the running snapshot at spawn, so it stays honest when `--backend` overrides the routing prediction.
  - `mode_hint: Option<String>` — `image`, `tts` or `stt` when the model's catalog row declares that media mode, omitted otherwise. Such a launch keeps `mode: "chat"`, because the media mode is picked per request by the endpoint and changes no argv; this is the field that names what the launch answers, and `status` prints it in its MODE column.
  - `stop_grace_secs: u64` — the backend's floor under every stop grace (a generic entry's `stop_grace_secs`), omitted when there is none. The `shutdown` response carries the longest one as `stop_grace_secs`, and `daemon stop` waits that long plus a margin.
  - `params.knobs` — the knobs the launch dispatched with, keyed by declared id; `params.server` — the server id the launch picked (`null` when it took the backend's default), rendered as a read-only `server` row in the TUI running view.

`status.gpu` is **live**: with the host-metrics sampler attached it reflects the freshest GPU probe, so late driver loads and hotplug changes propagate within one `gpu.reprobe_interval_secs` period (default 60 s) instead of staying pinned to the boot snapshot. Setting that key to `0` opts out and pins `status.gpu` to the boot reading.

## Persistence shape

`state.json` is read at daemon start, written via temp-file + rename after every mutation. Top-level keys:

- `favorites: ModelId[]`
- `last_params: { <ModelId>: LaunchParams }`
- `running: RunningSnapshot[]` (PID + port + started_at + params, plus `launch_id`, `name`, and `preset` when set)

Corruption → quarantine. A `state.json` that fails to parse is renamed to `state.json.broken-<unix-secs>` and the daemon starts with defaults rather than refusing to boot.

### Named presets (config.yaml)

Named launch presets live in `config.yaml` under a `presets:` key — the single writable source. The daemon loads them into an in-memory store at start and holds them there; a `presets save` / `delete` (CLI or TUI `Ctrl+P`) mutates memory **and** patches the one touched node in `config.yaml`. App-driven changes are live without a restart; hand-edits to `config.yaml` need a daemon restart. Each top-level key is classified per-resolution against the live catalog: a key naming a discovered model (basename, path fallback) is per-model, otherwise it is read as an arch id. A key carrying `*` / `?` is a glob (`util::glob`) over the model's file name, its stem, its path, and both prefixed with its group label, so `unsloth/*` names a repo and `*-Q4_K_M` names a quant; it is always per-model, never an arch id. `preset_key_matches` is the one predicate both classification and effective-set resolution call, and within the per-model layer an exact key outranks a wildcard one for entries and `default:` alike. A model's effective set is its per-model entries ∪ its arch entries (per-model wins on a name collision); `default` resolves the same way and is config-only. The `default` is the model's standing launch config: on a **no-selection** launch (a plain `start`, or proxy auto-start) the daemon resolves it server-side and applies it as a `PresetDefault` precedence layer (`User > PresetDefault > LastUsed > ArchDefault > fit`). `default: auto` launches pure fit (skips `PresetDefault` + `LastUsed`); an explicit `--preset` / TUI selection flattens client-side into `User` and skips the default **and** `LastUsed` layers (a named preset is self-contained, so a stale `last_params` must not leak in); `--preset auto` is the per-launch pure-fit override. A `selection` field on `start_model` (`default` | `explicit` | `auto`) carries the intent; it is absent-means-`default`, which is what the proxy's `StartParams::default()` sends. Because an explicit selection is flattened client-side, the client also sends the chosen preset's name on the `preset` start param — display only, since the params already arrived resolved — and the daemon falls back to whatever it resolved itself (address or `default:`) when that is absent. Extras follow the same whole-list selection rule with no per-flag merge: explicit inline extras verbatim, else a no-selection launch inherits the default preset's (or `last_params`') extras, else none. Alongside its `knobs:` map an entry may pin `backend:` and `server:`, which are launch *identity* rather than tuning, so a preset reproduces a whole run and not just how it was tuned; `mode` is a knob now and rides **inside** `knobs:` (`mode:` written beside the map is not a field an entry has). Alongside the params an entry pins **residency**: `idle_ttl_secs` overrides `proxy.idle_ttl_secs` for the launches that preset started (`0` = never unload) and `preload: true` starts the preset at daemon boot through `daemon::preload`. The eviction sweep reads both from the store on every pass rather than freezing them at launch, so an app-driven preset change moves a running launch's deadline without a relaunch (a hand edit to `config.yaml` waits for a daemon restart, as everywhere); both ride the `presets_list` / `presets_show` row as `idle_ttl_secs` / `preload`, and `presets save --idle-ttl` / `--preload` write them. A save that sends neither inherits what that name already resolves to — which may be an arch or glob entry the save is about to shadow, not only an entry under the model's own key — because a params capture knows nothing about residency and must not delete a pin it never saw; an explicit `--no-idle-ttl` / `--no-preload` (on the wire: `idle_ttl_secs: null`, `preload: false`) is the only thing that clears one. `preload` is inherited only when the entry it comes from passes the same test boot applies, naming exactly one model: a family key's preload pin is skipped at boot, so carrying it onto a per-model key would silently boot-load a model the operator never asked to preload, and a preloaded launch is outside eviction for good. A global `proxy.idle_ttl_secs: 0` does not switch the sweep off, it leaves the presets in charge: a launch that pins no TTL is simply never swept. Like `default:`, they are config-authored — the TUI's `Ctrl+P` captures a running launch's params, and residency is not part of a launch's params. Both identity pins ride the `presets_show` row and are applied by `start`, where an explicit `--mode` / `--backend` / `--server` still wins over the pin; `mode` additionally gets a rung in the daemon's own no-selection resolution (`launch_service`), which is what carries a `default:` preset's mode onto the surfaces that send no mode of their own (proxy auto-start, TUI). That rung reads the default preset only, never `last_params`: the proxy deliberately refuses to let a one-off embedding launch lock a chat model out of chat for the rest of the supervisor's life, and a daemon-side `last_params` rung would reintroduce exactly that.

The in-memory store is `daemon::preset_store`; the write-through lives behind `config::presets_writer`. `presets_list` / `show` / `save` / `delete` are config-backed, and `presets_all` returns the raw map so the TUI can resolve effective sets client-side. `status` model rows carry `preset_count` + `default`, plus `preset` (the one this launch resolved) when a preset was in play. Presets carry no `port`. The TUI only *saves* (`Ctrl+P`, from the Settings pane but only on a running row in the Models list) and *selects* (the settings cycle row, which marks the default stop with `(default)` and opens on it) — there is no TUI list or delete. CLI and TUI write per-model keys only; arch presets are hand-authored. See [`plans/2026-06-30-001-feat-default-preset-resolver-layer-plan.md`](plans/2026-06-30-001-feat-default-preset-resolver-layer-plan.md).

A `llamastash run <file>.yml` **launch file** is a second, read-only preset source in this same shape, narrowed to exactly one model key: `cli::launch_file` reads it, and nothing writes it, so it never touches `config.yaml` or `state.json`. It is not a new preset type — the selected entry goes through the same `materialize_preset` → `LaunchParams::to_wire` → `partial_params_from_preset` projection as `--preset <name>` and reports `selection = "explicit"`. Two ways it differs from the config: arch keys are not resolved there (catalog-only, so a copied arch block exits `66`), and validation is stricter, rejecting undeclared knob ids, unparseable knob values and unknown block/entry fields as `64` where the config loader drops each with a log line. See [`usage.md`](usage.md) § Launch files.

### config.yaml reads and writes

Config is read/deserialized with [`yaml_serde`](https://crates.io/crates/yaml_serde) (the maintained serde_yaml fork, also pulled in by `yamlpatch`; the archived `serde_yaml` is not a dependency). Every `config.yaml` **write** in the binary goes through one comment-preserving primitive, `config::yaml_edit`: it locates the touched node's byte span via `yamlpath` and splices the rendered value in place (`yamlpatch`'s `Op::Remove` handles deletes), then writes atomically via the shared `write_secure`. All three writers funnel through it — the presets writer (`presets save` / `delete`), the init / cli merge writer (`config::writer::merge_and_write`, which the wizard and `daemon`'s proxy-key / server-path persistence use), and the one-time knob-shape migration (`config::knob_migration`). Each resolves a symlinked `config.yaml` through `config::writer::preflight` before writing, so a config stowed into a dotfiles repo keeps its link. So a hand-written comment survives a save no matter which surface wrote it; there is no whole-file re-serialise. Preset entries are written in block style (multi-line, unquoted keys) to match a hand-authored file. A typed knob delegated to `--fit` serialises as the bare token `auto` (e.g. `n_gpu_layers: auto`); since `auto` is reserved, the literal string value `auto` is set via the `{ value: auto }` escape. This `auto` encoding is shared by `config.yaml`, the `--json` / IPC wire, and `state.json`.

A **symlinked `config.yaml`** (e.g. into a dotfiles repo) is followed to its canonical target and written there, so the link survives the save — `config::writer::preflight` resolves the link chain and runs the swap-surface parent check on the resolved target's parent (world-write refuses; group-write refuses unless the directory is yours *and* its group is a user-private group, per Debian's `USERGROUPS_ENAB` test — `user:user` passes, macOS `staff` and a shared `users` don't; lookup failure refuses). This is config-only; `state.json` (machine-managed runtime state nobody symlinks) keeps its non-following atomic write.

## Theming

Five themes ship in v1: Catppuccin Macchiato (default), Catppuccin Latte, Gruvbox Dark, Solarized Dark, Monochrome. Themes are static palettes hard-coded into the binary; no dynamic loading. Switch at runtime with `t`, or pin in `config.yaml`.

Status icons are dual-encoded (colour + glyph) so the TUI stays usable in monochrome terminals and for users who can't rely on colour alone:

| State | Glyph |
|---|---|
| Launching | `◌` |
| Loading | `◐` |
| Ready | `●` |
| Error | `▲` |
| Stopped | `○` |
| External (read-only) | `⇪` |

## Testing strategy

Inline `#[cfg(test)] mod tests` per source file plus an integration suite under `tests/`. The integration suite uses a `fake_llama_server` binary (built only with the `test-fixtures` cargo feature) that fakes `/health`, `/v1/models`, `/v1/chat/completions` streaming, `/v1/embeddings`, `/v1/rerank`, the Anthropic `/v1/messages` + `/v1/messages/count_tokens`, and the media routes (each echoes the model it received and the body's own bytes, so a model rewrite on a multipart upload is observable), and the paths a generic entry declares as its own — so CI never needs a real llama.cpp build.

Coverage is tiered (≈100% on pure-logic modules, 90%+ on daemon orchestration, best-effort on render/IO/`cfg` paths) and enforced honestly — render functions, interactive prompts, and installer subprocess code are exercised by golden snapshots / the pty harness / the hardware UAT rather than synthetic unit tests. The policy and the full exclusion list live in [`docs/testing/coverage.md`](testing/coverage.md).

## What's not here

- MCP and the rest of the original v1 R34 deferral. Anthropic `/v1/messages` now ships (proxied to llama-server's native endpoint — see Proxy above). LAN binding + bearer auth for the proxy shipped; **TLS** for the LAN-exposed proxy is the remaining piece and stays deferred.
- Multi-user / remote daemon. The control plane and `llama-server` children are loopback-only; only the proxy data plane can be exposed to the LAN, and only behind a key.
- Daily-driver chat history; markdown rendering. The right-pane Chat tab is a single-shot smoke test.
