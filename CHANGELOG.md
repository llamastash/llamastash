## [Unreleased]

## [0.12.2] — 2026-12-29

A patch release with two daemon fixes, both found on Windows, and one security update. The daemon now starts when all six default control ports are in use or reserved: it asks the OS for a free loopback port instead of exiting with code 71. A system metrics query that hangs no longer stalls the daemon and the proxy, and the Windows temperature query that could hang is gone. The `serde_json` crate moves to 1.0.157 to clear three RustSec advisories, one of which lets a crafted JSON body overflow the stack. Homebrew installs now come from homebrew-core with `brew install llamastash`.

### Changed

- Homebrew installs now use the homebrew-core formula: `brew install llamastash`. The `llamastash/llamastash` tap stays as a backup.

### Fixed

- The daemon can start even when all six default control ports are in use or reserved by Windows, as Hyper-V, WSL and Docker Desktop can do. ([#140](https://github.com/llamastash/llamastash/pull/140))
- Slow system metrics queries no longer stall the daemon and proxy, including blocked Windows temperature queries. ([#142](https://github.com/llamastash/llamastash/pull/142))

### Security

- serde_json 1.0.154 → 1.0.157, clearing [RUSTSEC-2026-0650](https://rustsec.org/advisories/RUSTSEC-2026-0650): a crafted JSON body can overflow the stack. The same update clears [RUSTSEC-2026-0649](https://rustsec.org/advisories/RUSTSEC-2026-0649) (a `RawValue` read from a map skips JSON validation) and [RUSTSEC-2026-0659](https://rustsec.org/advisories/RUSTSEC-2026-0659) (undefined behaviour on a `bool` map key).

### Contributors

Thanks to everyone who shipped code in this release:

- [@Zeno2019](https://github.com/Zeno2019): the control port fallback ([#140](https://github.com/llamastash/llamastash/pull/140)) and the metrics sampler that cannot stall the daemon ([#142](https://github.com/llamastash/llamastash/pull/142))
- [@deepu105](https://github.com/deepu105): everything else

## [0.12.1] — 2026-11-23

A patch release with one proxy fix and one security update. If a proxy auto-start passes the memory check and then dies while it loads, LlamaStash now tries to unload idle auto-started models and retry the launch once before it falls back to a different model. A readiness timeout, a stop, or a launch that dies within 5 seconds unloads nothing. The `url` crate moves to 2.5.9 to clear RUSTSEC-2026-0592.

### Fixed

- A proxy auto-start the memory gate admitted and that then died while loading unloads idle auto-started models and retries once, instead of a different resident model quietly answering the request. If the retry also fails and no model is ready to fall back to, the request gets a 503 `launch_failed`. ([#134](https://github.com/llamastash/llamastash/pull/134))

### Security

- url 2.5.8 → 2.5.9, clearing [RUSTSEC-2026-0592](https://rustsec.org/advisories/RUSTSEC-2026-0592): `Url::origin()` can overflow the stack on nested `blob:` URLs. Transitive via reqwest and hf-hub.

### Contributors

Thanks to everyone who shipped code in this release:

- [@Silvani-In-The-Net](https://github.com/Silvani-In-The-Net): the proxy makes room and retries when an admitted auto-start dies while loading ([#134](https://github.com/llamastash/llamastash/pull/134))
- [@deepu105](https://github.com/deepu105): everything else

## [0.12.0] — 2026-11-20

This release closes a proxy exposure and clears five RustSec advisories. A web page can no longer drive the loopback proxy on `127.0.0.1:11435`: a foreign `Host` gets `403 forbidden_host` on a keyless loopback bind, and a foreign `Origin` gets `403 forbidden_origin` in every mode. A fallback now answers only from a running model that serves the request's mode, and embeddings and rerank requests never fall back. Six fixes cover engine log capture after invalid UTF-8, `delete` on a second Hugging Face hub root, a version-mismatch popup between the TUI and the daemon, and the Vulkan engine build on Linux AMD. Dependencies move to their latest releases, and building from source now needs Rust 1.97.

### Changed

- Building from source (`cargo install`) now needs Rust 1.97 or newer, up from 1.95, for yamlpath / yamlpatch 1.32.
- Dependencies moved to their latest releases, including reqwest 0.13, sysinfo 0.40, rand 0.10, base64 0.23, sha2 0.11, windows 0.62 and yamlpath / yamlpatch 1.32.
- `pull` and the TUI pull dialog run on hf-hub 1.0, which downloads Hugging Face's Xet-backed files (every GGUF repo checked) through Xet. The progress bar now moves in steps of up to a few hundred MB instead of smoothly, and the download can buffer up to 1/16 of RAM.

### Fixed

- The family-MRU fallback only answers from a running model that serves the request's mode, and embeddings and rerank requests never fall back to another model at all. ([#133](https://github.com/llamastash/llamastash/pull/133))
- A running `stt` / `image` / `tts` launch lists on `/v1/models` under its declared mode instead of `chat`, matching the `status` MODE column. ([#133](https://github.com/llamastash/llamastash/pull/133))
- An engine's log capture survives invalid UTF-8 in its output, and a log line longer than 8 KiB is split into 8 KiB lines, so a bad byte or a runaway line no longer silences the Logs tab for the rest of the launch. ([#137](https://github.com/llamastash/llamastash/pull/137))
- `llamastash delete` and the TUI's `Ctrl+D` free the disk for a model stored in a second Hugging Face hub root (`HF_HUB_CACHE` and friends), not only the first one. ([#137](https://github.com/llamastash/llamastash/pull/137))
- The TUI shows a popup when the daemon runs a different build than the TUI, for example an old daemon left running after an upgrade. ([#137](https://github.com/llamastash/llamastash/pull/137))
- `init server --install gh-releases:vulkan` installs the Vulkan build on Linux AMD instead of the ROCm build.

### Security

- A web page can no longer drive or read the proxy through its port: a foreign `Host` gets `403 forbidden_host` (the DNS-rebinding guard on a keyless loopback bind) and a foreign `Origin` gets `403 forbidden_origin` in every mode; extension and app scheme origins still pass. ([#133](https://github.com/llamastash/llamastash/pull/133))
- zip 9.0.4 → 9.7.0, clearing [RUSTSEC-2026-0548](https://rustsec.org/advisories/RUSTSEC-2026-0548): `ZipStreamReader` can extract an entry under a name that differs from the central directory. Windows-only here, and engine archives open through `ZipArchive`, not `ZipStreamReader`. ([#136](https://github.com/llamastash/llamastash/pull/136))
- rustix 1.1.4 → 1.1.6, clearing [RUSTSEC-2026-0486](https://rustsec.org/advisories/RUSTSEC-2026-0486): xattr calls with a zero-length buffer mark unwritten bytes as initialized. Transitive via crossterm, tempfile and xattr. ([#136](https://github.com/llamastash/llamastash/pull/136))
- quinn-udp 0.5.14 → 0.5.16, clearing [RUSTSEC-2026-0538](https://rustsec.org/advisories/RUSTSEC-2026-0538): a receive loop can spin after a truncated datagram. It is in `Cargo.lock` only, and no build target compiles it. ([#136](https://github.com/llamastash/llamastash/pull/136))
- quick-xml 0.39.4 → 0.41.0, through `wayland-scanner` 0.31.10 → 0.31.11, clearing [RUSTSEC-2026-0194](https://rustsec.org/advisories/RUSTSEC-2026-0194) and [RUSTSEC-2026-0195](https://rustsec.org/advisories/RUSTSEC-2026-0195): checking a start tag for duplicate attributes takes quadratic time, and `NsReader` allocates without a bound on a hostile namespace declaration. Build-time codegen through arboard → wl-clipboard-rs → wayland-client, which never parses untrusted XML. `cargo audit --deny warnings` is clean with these four. ([#136](https://github.com/llamastash/llamastash/pull/136))

### Contributors

- [@deepu105](https://github.com/deepu105): everything

## [0.11.0] — 2026-11-03

This release adds two CLI verbs so an agent can manage models without the TUI. `llamastash delete` removes a model's files through the daemon with the same plan the TUI's `Ctrl+D` shows, and refuses without `--yes` outside a TTY. `llamastash bench` starts a model once per preset and reports load time, prompt and generation speed and time to first token, in a table or `--json`. Unified-memory hosts get a configurable admission reserve (`daemon.unified_memory_reserve_percent`), the HuggingFace pull dialog opens on the models ranked for your hardware, and media launches now show `stt` / `image` instead of `chat` in `status`.

### Added

- `llamastash delete <model-ref>` removes a model's files through the daemon, with the same plan the TUI's `Ctrl+D` shows: prompts on a TTY, refuses without `--yes` anywhere else, `--json`, and exit `75` when the delete does not happen. Plan: [`docs/plans/2026-11-01-001-feat-cli-delete-plan.md`](docs/plans/2026-11-01-001-feat-cli-delete-plan.md). ([#131](https://github.com/llamastash/llamastash/pull/131))
- `llamastash bench <model-ref> [--preset a,b]` gives load time, context, token counts, prompt-processing speed, generation speed and time to first token per preset, read from the same numbers `llamastash requests` reports, so a knob change can be compared without the maintainer scripts in `scripts/bench/`. Plan: [`docs/plans/2026-10-31-001-feat-cli-bench-plan.md`](docs/plans/2026-10-31-001-feat-cli-bench-plan.md). ([#127](https://github.com/llamastash/llamastash/pull/127))
- `daemon.unified_memory_reserve_percent` sets how much extra memory admission holds back on unified-memory hosts: `auto` keeps 25% on Apple Silicon and 0% elsewhere, or set an integer from 0 to 99. `m` in the TUI edits it with a live preview of the admission budget, and a save applies without a daemon restart. ([#126](https://github.com/llamastash/llamastash/pull/126))
- The HuggingFace pull dialog opens on the models the recommender ranks for this hardware instead of an empty search box: the same list `init` and `llamastash recommend` offer, in the search table's columns with the recommended quant and a fit mark, under a note saying what they are, with Enter opening the entry's GGUF repo at the recommended quant. The dialog also fetches the daily benchmark snapshot `init` ranks against (once per session, skipped offline) and re-ranks when it lands, so the two lists stop disagreeing because the bundled snapshot lags. Plan: [`docs/plans/2026-10-30-001-feat-tui-pull-recommended-models-plan.md`](docs/plans/2026-10-30-001-feat-tui-pull-recommended-models-plan.md).

### Changed

- TUI global chords reach further: `Ctrl+K` works from the right pane like `Ctrl+R`, `Alt+⏎` names a launch from the Models list as well as Settings, and `Ctrl+C` / `Ctrl+R` / `Ctrl+K` / `Ctrl+S` / `Ctrl+X` / `Ctrl+P` / `Alt+L` also fire while typing in the Chat, Embed and Rerank inputs.
- TUI popups share one frame and one button row: key chips on a lighter background with lowercase labels, Submit / Cancel follow `keybindings:` rebinds in every popup, and yes/no prompts (confirm, preset overwrite, HF pull confirm) also take `y` / `n`.
- `llamastash start <model>` waits for a freshly started daemon's first catalog scan instead of failing with `no model matches ... (0 known)` on a model that is on disk. ([#128](https://github.com/llamastash/llamastash/pull/128))
- A launch of a declared `stt` / `image` / `tts` entry prints that mode in the `status` launch table (`mode_hint` in `status --json`) instead of `chat`, the routing-only mode that changes nothing about the launch. ([#128](https://github.com/llamastash/llamastash/pull/128))
- The media docs say a second engine declaring one mode costs the bare OpenAI names, and that `proxy.aliases` settles it. ([#128](https://github.com/llamastash/llamastash/pull/128))
- Deleting a model runs in the daemon: the TUI's `Ctrl+D` and `llamastash delete` both call the new `delete_model` IPC method, which re-plans and refuses anything past what the client was shown, and `forget_models` is gone. ([#131](https://github.com/llamastash/llamastash/pull/131))
- `init` and `recommend --json` report each recommendation's numbers as a `facts` object (`params`, `quant`, `peak_bytes`, `host_total`, `bench`, `spill_percent`) instead of a pre-rendered `justification` string; the one-line prose is rendered from it, as are the TUI's columns.
- On a host whose sampler found several GPU backends (`multi`), the pull dialog reads the hardware from its NVIDIA or AMD card instead of treating the host as having no usable GPU, so hybrid laptops get per-file fit marks and recommendations too.

### Fixed

- `Alt+⏎` in the Settings pane opens the launch-name dialog straight away. It did nothing until an arrow key or a value change had staged the launch picker.
- `llamastash session` with no model picks the running chat model even when a media launch was started after it. The newest launch won, and the newest was an `stt` or `image` launch, so the command refused with `... is a speech-to-text model` while a real chat model was up. ([#128](https://github.com/llamastash/llamastash/pull/128))
- The `requests` aggregates (`Agg tok/s`, `Agg PP tok/s` and their busy time) no longer read a wall-clock step or a resume from suspend as idle time. ([#129](https://github.com/llamastash/llamastash/pull/129))
- A knob you set that the resolved backend cannot honour is named in the launch's warnings instead of vanishing from the command line silently. ([#129](https://github.com/llamastash/llamastash/pull/129))
- A recommended row in the pull dialog marks its size and its fit verdict with `~`, so an estimated size no longer reads like the file list's real one. ([#129](https://github.com/llamastash/llamastash/pull/129))

### Contributors

Thanks to everyone who shipped code in this release:

- [@howmuchcomputer](https://github.com/howmuchcomputer): configurable unified-memory reserve with a live budget preview in the TUI ([#126](https://github.com/llamastash/llamastash/pull/126))
- [@deepu105](https://github.com/deepu105): everything else

## [0.10.1] — 2026-10-30

This release rebuilds the recommender's model catalog. `data/frontier-models.yaml` is a curated list of current open models read straight from HuggingFace, with sizes from the real GGUF files and scores from the Artificial Analysis Intelligence Index instead of whichllm, whose reworked index reads outdated bounds. Quants down to Q2 now ship for models of 20B and up, and the recommender can pick a MoE model that does not fit VRAM on a discrete GPU with its experts in system RAM, ranked lower by how much of it spills. `/metrics` reports which preset a running launch resolved from, and [`RECIPES.md`](RECIPES.md) has an MLX recipe for mlx-lm and oMLX.


### Added

- The recommender's catalog adds a curated list of current open models (`data/frontier-models.yaml`: Qwen3.8 Flash-Next and 27B, Gemma 4, gpt-oss, GLM-4.7-Flash, Flint, LFM, Ministral 3, MiniMax M2.x, DeepSeek V4-Flash and more), read straight from HuggingFace with sizes from the real GGUF files, and ships quants down to Q2 for models of 20B and up. Curated models are scored by the Artificial Analysis Intelligence Index (`data/aa-index.json` plus the live leaderboard) instead of whichllm, which reads AA's reworked index with outdated bounds (Qwen3.8-27B scored 59 against Qwen3.6-27B's 83.5).
- `/metrics` says which preset a running launch came from: `llamastash:launch_info` gained a `preset` label (empty when the launch started from none) and the JSON `launches` rows a `preset` field.
- RECIPES.md has an MLX recipe: mlx-lm and oMLX as generic entries on Apple Silicon, each minting a row per MLX repo in the HF cache.

### Changed

- The recommender can pick a MoE model that does not fit VRAM on a discrete GPU, with its experts in system RAM, ranked lower by how much of it spills. A model with no benchmark score of its own takes whichllm's fallback score from a sibling or the same model line.
- Snapshot regen tracks whichllm 0.5.23 (was 0.5.7).

### Contributors

- [@deepu105](https://github.com/deepu105): everything

## [0.10.0] — 2026-10-26

This release puts more than chat behind the proxy port. A `backend.generic` entry that declares `modes: [stt]`, `[tts]` or `[image]` answers OpenAI's audio and image routes on the proxy, so a client sending `whisper-1`, `tts-1` or `dall-e-3` reaches a local whisper.cpp, Kokoro or sd.cpp with nothing changed on the client side, and the reply names the entry that served it. A `routes:` list on an entry forwards the engine's own path prefixes (whisper.cpp's `/inference`, sd.cpp's `/sdapi/v1`) through that same port, and `/v1/systemone` now rides the proxy for decision models. `llamastash list --json` reports every `proxy.aliases` entry with the reason a dead one cannot route, `backend.vllm.rewrite_model` stops vLLM's `404` for an aliased model, each request row carries its own KV-cache hit, and [`RECIPES.md`](RECIPES.md) is grouped by what the model does, with 11 new recipes tested against real engines.


### Added

- The proxy forwards the image and audio routes (`/v1/images/generations` `edits` `variations`, `/v1/audio/speech`, `/v1/audio/transcriptions` `translations`) to a generic server that declares `image`, `tts` or `stt` in its `modes`, so an ASR or TTS engine answers through the proxy port instead of only its own. A request naming `whisper-1` or `tts-1` goes to the one server that declares the mode and says which one served it ([#120](https://github.com/llamastash/llamastash/pull/120)). Plan: [`docs/plans/2026-10-23-001-feat-proxy-media-routes-plan.md`](docs/plans/2026-10-23-001-feat-proxy-media-routes-plan.md).
- A `backend.generic` entry can declare `routes:` — path prefixes of its own API to forward through the proxy, matched on a slash boundary after dot segments resolve in any spelling and logged under the prefix, body forwarded as it arrived — so an engine whose API is not the OpenAI shape (whisper.cpp's `/inference`) answers through the proxy port too. A prefix that overlaps a route the proxy answers itself, or carries a wildcard, is refused at config load ([#120](https://github.com/llamastash/llamastash/pull/120)).
- Each request row now reports its own KV-cache hit: a `Cache` column between `In` and `Out` in the TUI and the `llamastash requests` table, and `cache_hit_ratio` on the row JSON. It drops before both token counts when the pane narrows.
- `backend.vllm.rewrite_model` answers a vLLM launch with the name it was served, so a `proxy.aliases` name for a vLLM model reaches the model instead of vLLM's `404` ([#121](https://github.com/llamastash/llamastash/pull/121)).
- The proxy forwards `/v1/systemone` by `model`, so decision models (Kev, Laya) answer through the proxy port. A generic entry can no longer claim it in `routes`.
- `llamastash list --json` carries the `proxy.aliases` table under `aliases`, every entry read `ok` or the reason it cannot route, so a dead alias shows up without a client having to send it ([#121](https://github.com/llamastash/llamastash/pull/121)).
- [`RECIPES.md`](RECIPES.md) is grouped by what the engine does (Chat, Image generation, Speech to text, Text to speech, Classifiers and decision models) behind an index, and gains tested entries for Strata, Fish Speech S2-Pro, Chatterbox TTS API, Speaches, LocalAI, Piper, Kokoro-FastAPI, ComfyUI, whisper.cpp on CUDA, Krea 2 and MOSS-Image on the sd.cpp HIP build, FastFlowLM's ASR model, decision models (Kev, Laya) and LANCET ([#120](https://github.com/llamastash/llamastash/pull/120), [#122](https://github.com/llamastash/llamastash/pull/122)).

### Changed

- `/v1/models` reports the media mode a generic entry declares, so an entry with `modes: [stt]` lists as `stt` instead of `chat` and a client can pick the endpoint from the listing.
- The TUI Requests strip folds each aggregate speed into the average it belongs to — `Avg tok/s 48.4 (Agg 56.1 over 12.0s)` — instead of spending a cell of its own, and keeps the wall it averages over in the label colour. `llamastash requests` now prints every aggregate the data supports, including one that matches its own average.

### Fixed

- `llamastash init` installs the ROCm llama.cpp build again. The extraction size caps now follow the asset the GitHub API declared (16× its compressed bytes, floored at 2 GiB) instead of a flat 1 GiB per entry, which refused `libggml-hip.so` once it grew to 1.09 GiB; the free-space precheck budgets a ROCm download by what it actually unpacks to instead of 3x its size ([#119](https://github.com/llamastash/llamastash/issues/119)).
- A request naming a media endpoint that no entry declares says so, and one that several entries declare but none has started says how many there are. Before, both read as a name to add to `proxy.aliases`.
- `llamastash start` on a generic entry that declares a media mode failed with `unrecognised mode hint`, and `chat` opened a Chat tab for one. `start` launches it and `chat` refuses image, tts and stt rows the way it refuses embedding and rerank ([#120](https://github.com/llamastash/llamastash/pull/120)).
- A request routed by media mode rewrote `body.model` to the entry's name, which broke a multi-model engine behind one entry (Speaches, LocalAI) and Kokoro-FastAPI under any entry name but `kokoro`. The client's name now survives; an engine that only answers to its own name already has `rewrite_model` ([#120](https://github.com/llamastash/llamastash/pull/120)).
- Deleting a model in the TUI frees its bytes when huggingface_hub keeps them in its shared blob store (`<cache>/blobs/<xx>/`); before, only the links went. The row leaves the list right away instead of coming back until the next 5-minute rescan, and the delete runs off the draw thread so a multi-GB removal no longer freezes the UI.
- A delete no longer removes a whole cache repo that a download is still writing, and the cursor stays on a model row after a delete instead of landing on a header.
- Two HuggingFace repos holding byte-identical GGUFs now both appear in the list. Huggingface_hub keeps one shared copy of the content, and rows were deduped by the file they resolve to alone, so the second repo was unlistable, unlaunchable by name and undeletable, and which one survived was readdir order.

### Security

- rustls-webpki 0.103.15 → 0.103.16, clearing [RUSTSEC-2026-0382](https://rustsec.org/advisories/RUSTSEC-2026-0382): a certificate chain through a distrusted intermediate could be accepted. Transitive via rustls and reqwest.
- webpki-roots 1.0.7 → 1.0.11, clearing [RUSTSEC-2026-0381](https://rustsec.org/advisories/RUSTSEC-2026-0381): the bundled root set trusted the emSign intermediates. Transitive via reqwest.
- tokio 1.52.3 → 1.54.1, clearing [RUSTSEC-2026-0386](https://rustsec.org/advisories/RUSTSEC-2026-0386): `AsyncFd::new` violates I/O safety, patched in 1.53.3.
- clipboard-win 5.4.1 → 5.4.3, because 5.4.1 is yanked. Windows-only, reached through `arboard` for the TUI's clipboard copy. ([#121](https://github.com/llamastash/llamastash/pull/121))

### Contributors

- [@deepu105](https://github.com/deepu105): everything

## [0.9.1] — 2026-10-19

A patch release with two TUI fixes. The right pane now follows the row you move to, opening on that row's first tab, and the request summary stops printing an aggregate that only repeats its own average.

### Fixed

- Moving the list cursor re-opens the right pane on the focused row's first tab: `Requests` for a launch in any state, `Settings` for a model with no launch. It kept the tab the previous row was on, so a running launch selected from Settings stayed on its read-only launch parameters. Stepping between two named launches of one model counts as a row change.
- The `llamastash requests` summary and the TUI Requests strip drop `Agg tok/s` and `Agg PP tok/s` when the figure lands within 5% of the average beside it, or prints the same number as it. One stream makes the two the same number, so printing both wasted the cells.

### Contributors

- [@deepu105](https://github.com/deepu105): everything


## [0.9.0] — 2026-10-19

This release is about putting a coding tool on a local model in one command, and writing down how the engines actually run. `llamastash session claude qwen3.8` starts Claude Code with the proxy's URL, key and model for that run alone: nothing is written to the tool's own config, and a model that is not running is started first. [`RECIPES.md`](RECIPES.md) collects the tested configs, llama.cpp builds, vLLM, SGLang and the generic engines (gufo, Halogen, CIRU, ds4, Lemonade, FastFlowLM on an AMD NPU, whisper.cpp), with presets for Qwen3.8 Flash-Next, DeepSeek V4, GLM and Gemma 4. A `backend.generic` entry can mint one catalog row per model its engine lists, so `qwen3:0.6b` starts and routes with no `proxy.aliases` lines. Two removals: the dedicated Lemonade backend runs as a generic entry instead, and `status --json` drops `lifecycle` now that every backend is one process per model. The TUI's right pane leads with Requests, and `Agg PP tok/s` places a streamed prompt where it actually ran.

### Added

- `llamastash session [tool] [model]` launches Claude Code, Codex, OpenCode, pi or Aider pointed at one model the proxy serves, for that run only. On a terminal, leaving the tool or the model out picks one from a menu. Its per-run settings arrive as env vars, flags or a file only that run loads, so no tool config is written; a model that is not running is started first, and `--dry-run` prints the launch with no side effects ([#117](https://github.com/llamastash/llamastash/pull/117)).
- `rows_from` on a `backend.generic` entry mints one row per model an engine's own listing reports, with that model's arch, params, quant, context and size, so `llamastash start qwen3:0.6b` and a proxy request naming it work with no `proxy.aliases` lines ([#115](https://github.com/llamastash/llamastash/pull/115)).
- [`RECIPES.md`](RECIPES.md): tested configs for llama.cpp builds, vLLM/SGLang, gufo, Halogen, CIRU, ds4, Lemonade, FastFlowLM on an AMD NPU and whisper.cpp, with presets for Qwen3.8 Flash-Next, DeepSeek V4, GLM and Gemma 4. The engine examples moved there from `docs/usage.md`.

### Changed

- The TUI's right pane leads with Requests: every launch shows `Requests`, `Logs`, `Settings`, and a running model adds its Chat / Embed / Rerank tab after them. `Enter` on a launch now opens its requests instead of its settings.

### Removed

- **Breaking: the `lifecycle` field of `status --json` backend rows, and the umbrella columns that came with it.** Every backend runs one process per model, so there is nothing left to distinguish ([#116](https://github.com/llamastash/llamastash/pull/116)).
- **Breaking: the dedicated Lemonade backend.** Run `lemond` as a `backend.generic` server: one declared entry plus one `proxy.aliases` line per model, and the same models answer on the proxy at the same speeds. A config with a `backend.lemonade:` block is rejected with a pointer to the steps, and `--lemonade` / `LLAMASTASH_LEMONADE` are gone. See [Running Lemonade as a generic server](RECIPES.md#lemonade).

### Fixed

- A GGUF whose header carries no mode is judged by its name: an `*-embed*` file with an `unknown` mode hint is an embedding model to `session` and to `integrations`, not a chat model.
- A `backend.generic` `env` value that starts with `~/` resolves against the home directory like `binary` does, so an engine that needs `LD_LIBRARY_PATH` beside its binary no longer dies with `exit code 127` and a loader error that does not name the path ([#115](https://github.com/llamastash/llamastash/pull/115)).
- Request rows carry the speed an engine reports under `usage` as `decoding_speed_tps` and `prefill_speed_tps`, so FastFlowLM rows show its measured rate instead of one estimated from the proxy's clock ([#115](https://github.com/llamastash/llamastash/pull/115)).
- `Agg PP tok/s` places a streamed prompt where it actually ran, ending its window at the first token rather than the first response byte. An engine that opens a stream with a status event before computing the prompt read an aggregate 2 to 2.5 times its own average with a single client.
- The Settings label column is sized from the keys the view renders, so a long `backend.generic` knob name like `halogen-cache-entries` no longer renders its value flush against the label.

### Contributors

- [@deepu105](https://github.com/deepu105): everything


## [0.8.0] — 2026-10-17

This release is about reading the box under load. `PP/S` on every request row and `Avg PP tok/s` and `Cached` in the summary cover the wait before the first token, and `Agg tok/s` and `Agg PP tok/s` beside the two averages count a second shared by four streams once, so concurrent requests read as what the machine put out rather than one slot each. `/ui` opens a chat page on engines that ship no web UI of their own, and a chat sent from it lands in the log marked `ui`. An external `llama-server` now appears within 30 s instead of only at daemon start. Setup got repairs: `integrations claude-code` exports the context size the proxy actually serves, and `doctor --fix` repoints a tool config at the port the proxy listens on.

### Added

- `/ui` opens a chat page for engines that ship no web UI of their own (vLLM, SGLang, generic entries) ([#113](https://github.com/llamastash/llamastash/pull/113)).
- Request summaries report aggregate throughput beside the average: `Agg tok/s` and `Agg PP tok/s` over the wall time the tokens were produced, so concurrent streams read as what the box put out. Either prints only when it differs from the average beside it ([#112](https://github.com/llamastash/llamastash/pull/112)).
- The request log shows prompt processing: `PP/S` per row, `Avg PP tok/s` and `Cached` in the summary, so the wait before the first token reads without starting the engine with `--metrics`. Where an engine reports no prefill timing the proxy estimates one and marks it `~` ([#112](https://github.com/llamastash/llamastash/pull/112)).
- A request that a `proxy.aliases` name routed is marked `alias` ([#112](https://github.com/llamastash/llamastash/pull/112)).

### Changed

- A chat sent from a `/ui` page shows up in `llamastash requests` and the TUI under its own `/v1/...` route, marked `ui` ([#113](https://github.com/llamastash/llamastash/pull/113)).
- The requests table moves `Note` to the end and `PP/S` beside `TOK/S`, which shifts the tab-separated fields that follow it, and gives a model name the same 24 cells in the CLI and the TUI ([#112](https://github.com/llamastash/llamastash/pull/112)).
- The request summary splits into two rows, counts then speeds, and `Prefill tok/s` is now `Avg PP tok/s` ([#112](https://github.com/llamastash/llamastash/pull/112)).

### Fixed

- External `llama-server` rows refresh every 30 s instead of only at daemon start, so a server started after boot appears and one that exits disappears ([#111](https://github.com/llamastash/llamastash/pull/111)).
- `integrations claude-code` exports `CLAUDE_CODE_MAX_CONTEXT_TOKENS`, so Claude Code sizes the session to the context the proxy actually serves instead of the 200,000 it assumes for a model name it does not know ([#114](https://github.com/llamastash/llamastash/pull/114)).
- `doctor --fix` repoints a tool config at the port the proxy actually listens on, so a proxy that moved off the port `init` wrote no longer leaves every configured tool failing with a connection error ([#114](https://github.com/llamastash/llamastash/pull/114)).
- `doctor --fix` reads every proxy address on a line rather than just the first, keeps a same-host port that is not the proxy's own window alone, and ledges a rewrite it could not make instead of staying silent ([#114](https://github.com/llamastash/llamastash/pull/114)).

### Security

- zip 5.1.1 → 9.0.4, clearing [RUSTSEC-2026-0367](https://rustsec.org/advisories/RUSTSEC-2026-0367), [RUSTSEC-2026-0368](https://rustsec.org/advisories/RUSTSEC-2026-0368) and [RUSTSEC-2026-0369](https://rustsec.org/advisories/RUSTSEC-2026-0369): `extract()` follows symlinks when it applies Unix modes, writes symlink targets outside the destination, and keeps SUID/SGID bits. Windows-only here, and it unpacks engine archives without ever calling `extract()`: entries are walked one by one, with traversal, symlink and size refusals of our own.
- rustls 0.23.45 → 0.23.46, clearing [RUSTSEC-2026-0346](https://rustsec.org/advisories/RUSTSEC-2026-0346), [RUSTSEC-2026-0347](https://rustsec.org/advisories/RUSTSEC-2026-0347), [RUSTSEC-2026-0348](https://rustsec.org/advisories/RUSTSEC-2026-0348) and [RUSTSEC-2026-0349](https://rustsec.org/advisories/RUSTSEC-2026-0349): TLS secrets in `Debug` output, buffered data sent after an ECH rejection, a 1 GiB allocation while decompressing a certificate, and a key-exchange downgrade. Transitive via reqwest.

### Contributors

- [@deepu105](https://github.com/deepu105): everything


## [0.7.0] — 2026-10-13

This release is about seeing what the proxy is doing. `llamastash requests` and the TUI's Requests tab list the proxied requests with their timings, token counts, tok/s and the reason behind each one, `GET /metrics` publishes the same numbers for Prometheus, and `GET /metrics/backend` folds each engine's own counters into one scrape. `proxy.aliases` answers a model name a tool is hard-wired to with a local model, so that tool needs no config change. The memory gate no longer refuses hybrid Qwen models at context windows they fit, and setup got shell completions, `doctor --fix` and a terminal bell when a pull or a load ends.

### Added

- **Proxy request log.** `llamastash requests` and the TUI Requests tab (`Shift+Q`) list the last 1000 proxy requests with timings, token counts, tok/s and the reason behind each one, for a model or for a single launch. ([#97](https://github.com/llamastash/llamastash/pull/97), [#109](https://github.com/llamastash/llamastash/pull/109))
- **Prometheus metrics on the proxy.** `GET /metrics` serves the request log as counters and gauges (or JSON), and `GET /metrics/backend` merges each Ready launch's own counters into one scrape. ([#109](https://github.com/llamastash/llamastash/pull/109))
- **`proxy.aliases`.** Point a model name a tool is hard-wired to at a local model, so that tool needs no config edit. Every alias that can route is listed by `/v1/models` and `/api/tags`, so a client that picks from a listing can find it. ([#99](https://github.com/llamastash/llamastash/pull/99))
- The terminal bell rings when a pull or a launch ends, ready or failed; `bell: false` turns it off. ([#104](https://github.com/llamastash/llamastash/pull/104))
- **Shell completions.** `llamastash completions <shell>` prints a completion script, with no daemon and nothing written.
- **`doctor --fix`.** Repairs a config whose mode drifted and a `runtime.json` / `daemon.pid` pair no daemon holds; `--dry-run` lists the same without changing anything.
- **Engine counter knobs.** `metrics` (llama.cpp) and `enable-metrics` (SGLang) let a launch serve the engine's own counters on its port; unset by default. ([#109](https://github.com/llamastash/llamastash/pull/109))
- The `/ui` model chooser colours each row by whether that model opens a web UI. ([#99](https://github.com/llamastash/llamastash/pull/99))
- Docs for running the daemon as a login service: a systemd user unit and a launchd agent. ([#104](https://github.com/llamastash/llamastash/pull/104))

### Changed

- `status` and the TUI Daemon panel name each backend's servers (`llamacpp (rocm|vulkan) · generic (gufo|halogen)`) instead of host accelerators or binary paths. ([#107](https://github.com/llamastash/llamastash/pull/107))
- A preset lookup no longer reads a model header on the daemon's async worker thread. ([#99](https://github.com/llamastash/llamastash/pull/99))
- `/api/show` reads `<model>@<launch>` the way the chat surfaces do; it used to answer `404` for anything with an `@`. ([#99](https://github.com/llamastash/llamastash/pull/99))
- The proxy routes from one shared catalog snapshot instead of copying every model row per request. ([#99](https://github.com/llamastash/llamastash/pull/99))

### Fixed

- A projector folder holding two precisions (`mmproj-BF16.gguf` beside `mmproj-F16.gguf`) paired with nothing, so the model read as non-vision and launched without one; pairing now follows the precision order `pull` uses.
- Deleting a model left orphan projector precisions on disk.
- Hybrid Qwen models (Qwen3-Next, Qwen3.5, Qwen3.8-27B) were refused at context windows they fit: every layer was priced as carrying a KV cache, MTP layers were priced with MTP off, and the recurrent state was counted once instead of per `--parallel` sequence. ([#106](https://github.com/llamastash/llamastash/pull/106), [#108](https://github.com/llamastash/llamastash/pull/108))

### Security

- quinn-proto 0.11.15 → 0.11.19, clearing five advisories. It arrives transitively through reqwest's optional HTTP/3 support and is never compiled here; lockfile-only.


### Contributors

Thanks to everyone who shipped code in this release:

- [@howmuchcomputer](https://github.com/howmuchcomputer): pricing a hybrid Qwen model's KV cache by its attention layers ([#106](https://github.com/llamastash/llamastash/pull/106))
- [@deepu105](https://github.com/deepu105): everything else

## [0.6.1] — 2026-10-02

A patch release for `integrations`. It keeps the key order of the tool configs it edits instead of sorting them, and a generic entry like Halogen can now declare the image input and reasoning effort levels it accepts, so pi, OpenCode, Zed and Codex get them like they do for a GGUF model.

### Added

- A generic entry without `model` can declare `vision: true`, `reasoning_effort: [...]` and `reasoning_effort_default`, so `integrations` gives it image input and effort levels in pi, OpenCode, Zed and Codex like a GGUF model.

### Fixed

- `integrations` keeps the key order of the tool configs it edits instead of sorting every key alphabetically, and writes pi's thinking levels and OpenCode's effort variants lowest first. OpenCode's model list is replaced on a re-run, like pi's, so unfavorited models and renamed presets no longer stay in it forever.

### Contributors

- [@deepu105](https://github.com/deepu105): everything

## [0.6.0] — 2026-10-01

This release is about which models stay loaded. A preset can pin its own idle TTL, so a model that takes 80 s to read off disk no longer expires on the same clock as one that takes 4 s. A request that does not fit in memory now unloads the least recently used idle models instead of failing with `503`. And `daemon.preload` starts the models you want warm as soon as the daemon is up. Claude Code's `/effort` also reaches llama.cpp models now, and `init` installs llama.cpp's CUDA build on Linux with an NVIDIA card.

### Added

- **Per-preset idle TTL.** A preset can pin `idle_ttl_secs`, overriding `proxy.idle_ttl_secs` for the launches it starts; `0` never unloads them. A model that takes 80 s to read off disk no longer expires on the same clock as one that takes 4 s. `presets save --idle-ttl` pins it and `--no-idle-ttl` drops the pin, and `presets list` gains `TTL` / `PRELOAD` columns. ([#94](https://github.com/llamastash/llamastash/pull/94))
- **Unload-to-make-room.** When a request for a dormant model does not fit the memory gate, the daemon now unloads the least recently used idle auto-started models to fit it instead of answering `503`. Manual, in-flight and never-unload launches are never picked, and nothing is unloaded if the idle set cannot cover the shortfall. ([#94](https://github.com/llamastash/llamastash/pull/94))
- **Boot preload.** `daemon.preload:` in `config.yaml` (or a preset pinning `preload: true`, cleared by `presets save --no-preload`) starts the models you want warm as soon as the daemon is up, in list order, through the same admission gate as any other launch. A preloaded launch stays up until you stop it. ([#94](https://github.com/llamastash/llamastash/pull/94))
- Claude Code's `/effort` now reaches a llama.cpp model: the proxy maps the Anthropic `output_config.effort` field onto `chat_template_kwargs.reasoning_effort` when forwarding `/v1/messages`, so switching effort changes thinking length instead of doing nothing. `backend.llamacpp.map_anthropic_effort: false` leaves the effort the launch was given in charge. ([#95](https://github.com/llamastash/llamastash/pull/95), [#96](https://github.com/llamastash/llamastash/pull/96))
- `init` installs llama.cpp's CUDA build with its CUDA runtime on Linux + NVIDIA, and falls back to Vulkan when CUDA does not load ([#93](https://github.com/llamastash/llamastash/pull/93)).
- `init` integrations set reasoning effort to the levels the model's chat template accepts in pi, OpenCode, Zed and Codex ([#93](https://github.com/llamastash/llamastash/pull/93)).
- `init` integrations: Codex CLI profile, used with `codex --profile llamastash` ([#93](https://github.com/llamastash/llamastash/pull/93)).

### Changed

- Faster daemon boot and `stop`: looking up one process no longer scans every process on the host, and the boot sweep no longer reads every thread.

### Fixed

- `init` integrations and `api-key --json` use the port the daemon's proxy actually listens on ([#93](https://github.com/llamastash/llamastash/pull/93)).
- pi integration's output cap no longer cuts long thinking short ([#93](https://github.com/llamastash/llamastash/pull/93)).
- `init` integrations declare image input for vision models and, in Zed, send earlier thinking back to the model ([#93](https://github.com/llamastash/llamastash/pull/93)).
- OpenCode integration declares each model's context and output limits, so it compacts again ([#93](https://github.com/llamastash/llamastash/pull/93)).
- `init`'s GitHub Releases install streams downloads to disk and reuses a build it already installed ([#93](https://github.com/llamastash/llamastash/pull/93)).
- `init`, config writes and `doctor` accept a group-writable directory you own when its group is your own user-private group (`user:user`), and refuse a directory owned by another non-root user. Thanks [@gzsombor](https://github.com/gzsombor) ([#86](https://github.com/llamastash/llamastash/pull/86)).

### Contributors

Thanks to everyone who shipped code in this release:

- [@gzsombor](https://github.com/gzsombor): user-private group check for group-writable directories ([#86](https://github.com/llamastash/llamastash/pull/86))
- [@deepu105](https://github.com/deepu105): everything else

## [0.5.0] — 2026-09-30

This release adds the **generic backend**: any OpenAI-compatible server you declare in `config.yaml` becomes a LlamaStash-managed model. LlamaStash reserves the port, waits on the readiness path, routes the proxy and stops the process. Everything engine-specific, its flags, its env and its weights, lives in the entry or in a wrapper script you write. That reaches engines a dedicated backend would never cover: in a 2026-09-26 Qwen3.8 Flash-Next benchmark on a 128 GB Strix Halo, Halogen and gufo ran a 3-turn pass at 1k tokens out in 114 s and 124 s against 224 s for llama.cpp, and prefilled a 32k prompt at about 1,040 t/s against 314 t/s. Neither could be launched before this. ds4 for DeepSeek-V4 now runs the same way, having lost its dedicated backend.

### Added

- **Generic backend.** A `backend.generic.servers` entry launches as its own catalog row, or as a server option on the GGUFs its `model:` glob matches. Per-entry string and on/off (`switch`) knobs, env with placeholders, its own readiness path and stop-grace floor, an optional `rewrite_model` that sends the launch's own name as `body.model` for engines that check it, and its own `arch` / `params` / `quant` / `ctx` for the list columns when there is no GGUF to read them from. Config-only on purpose, since `binary` runs as you. ([#87](https://github.com/llamastash/llamastash/pull/87))

  ```yaml
  # config.yaml: Halogen 0.14.0 in Docker, its own row, knobs fed to the container as env
  backend:
    generic:
      servers:
        - name: flash-next-halogen
          binary: ~/bin/halogen-serve.sh
          args: ["{port}"]
          knobs:
            - {flag: --ctx-window, id: halogen-ctx, ctx: true, default: "131072"}
            - {flag: --halogen-reasoning-effort, id: halogen-effort, default: xhigh}
          env:
            HALOGEN_CTX: "{halogen-ctx}"
            HALOGEN_KV_POOL_POSITIONS: "{halogen-ctx}"
            HALOGEN_REASONING_EFFORT: "{halogen-effort}"
          ready: /v1/models
          stop_grace_secs: 90
  ```

  ```bash
  llamastash start flash-next-halogen --ctx 65536
  llamastash start flash-next-halogen --preset halogen-medium   # shorter thinking, faster turns
  ```

- `llamastash daemon restart` stops the running daemon, waits for it to release its lockfile, then starts a new one with the same flags. Takes the `daemon start` flag set. Use it after a hand-edited `config.yaml`. ([#89](https://github.com/llamastash/llamastash/pull/89))
- `/v1/models` rows carry a `mode` (`chat`, `embedding`, `rerank`), and a generic entry can declare `modes: [chat]` so the proxy refuses embedding and rerank requests for it before starting it.

### Changed

- A launch started from a named preset without `--name` takes the preset's name, so `start --preset coder` answers at `<model>@coder` like a proxy auto-start of that preset.
- A `<model>@<name>` request with no launch of that name goes to the model's only launch when it is unnamed and `<name>` is not a preset, instead of loading a second copy, also while that launch is still loading.
- `integrations` registers each preset of a favorite as `<model>@<preset>`, default first, at the context that preset actually launches with instead of the trained context.

### Removed

- **Breaking: the ds4 backend.** Run `ds4-server` as a `backend.generic` entry instead; it gives the same argv, readiness and speed. A config with a `backend.ds4:` block is rejected with a pointer to the migration steps, and `--ds4` / `LLAMASTASH_DS4` are gone. See [Running ds4 as a generic server](RECIPES.md#deepseek-v4).

### Fixed

- An idle daemon no longer rescans the model folders about three times a second, and caps its own glibc malloc arenas at 2. Idle CPU drops from about a third of a core to 0%, and idle memory from about 1 GiB to 64-133 MiB on 17 models. Model servers it starts keep glibc's default, and a `MALLOC_ARENA_MAX` you set is left alone.
- **Launches inside an LXC container on an AMD APU are checked against the GTT pool instead of the container RAM limit** when every layer is offloaded, and the TUI VRAM gauge shows the full GTT pool there. CPU-side launches keep the RAM check, since the container limit applies to them. Thanks [@Ramon-Balaguer](https://github.com/Ramon-Balaguer) ([#83](https://github.com/llamastash/llamastash/pull/83)).
- A model whose process dies on its own (a crash, the OOM killer) shows as `error` with its exit code or signal and last log lines, and stays listed until you stop it, instead of a silent `stopped` row with a dead pid.
- The TUI launch picker applies a preset's `server:` and `backend:` pins instead of the last-used server and the row's default backend, and `--backend <id>` beats a remembered or preset server from another backend.
- A launch right after `daemon start` waits for the server list, so a preset's `server:` pin or a typed `--server` is no longer dropped for the default binary.
- An idle-evicted launch releases its name, so the next `<model>@<name>` request starts a replacement instead of being refused with `name ... is already running`.
- A launch whose server binds only after loading no longer fails with `bind() failed`; the readiness probe sometimes connected to its own port.
- A host without `llama-server` can start the daemon and launch Lemonade, vLLM, SGLang and generic models; before, every launch failed with "daemon launch environment not configured".
- A plain `start` of a model whose remembered generic server was removed from `config.yaml` runs on the model's default backend instead of failing with `pick one with --server`.
- A config-declared generic row shows in the TUI's Recent section and seeds the launch picker from its last run.
- `daemon stop` and `daemon restart` get past a `runtime.json` left behind by a crash. It used to fail every stop with a shutdown error until the file was deleted by hand.
- `start --device none` runs the model on CPU only; the selector used to be dropped as stale and the model offloaded to the GPU.
- vLLM's data-parallel short aliases (`-dpm`, `-dpa` and the rest) are refused in the extras tail like their long forms.
- A failing command run with `--json` prints `{"error": {"code", "message"}}` on stdout instead of the human error line.
- A request for a model running more than once goes to an unnamed launch before a named one, then to the newest. It used to pick by launch-id string order, so `L10` lost to `L9`.
- A crashed Lemonade umbrella is respawned on the next start instead of failing every Lemonade launch until the daemon restarts.
- The TUI launch editor shows a generic entry's `default:` on an unset knob row instead of `inherited`.

### Contributors

Thanks to everyone who shipped code in this release:

- [@Ramon-Balaguer](https://github.com/Ramon-Balaguer): AMD LXC memory budgeting ([#83](https://github.com/llamastash/llamastash/pull/83))
- [@deepu105](https://github.com/deepu105): everything else

## [0.4.0] — 2026-09-16

This release adds **SGLang** as a second engine for the safetensors HuggingFace repos in your cache, next to vLLM. A repo both engines can serve is one catalog row listing both, `auto` picks vLLM, and `--backend sglang` picks SGLang. On unified-memory hosts SGLang's KV pool is capped in tokens, since it has no byte-level cap.

The admission gate got two fixes for those same hosts. A pool fraction you set yourself (`gpu_memory_utilization`, `mem_fraction_static`) is now priced against the whole pool instead of free memory, which had let through launches that could freeze the machine. And the vLLM guard can now launch beside another process holding memory, with a reserve that covers vLLM's own 5-7 GiB of overhead.

### Added

- **SGLang backend (experimental).** Safetensors HuggingFace repos launch through `sglang serve`, alongside vLLM for the same rows; default-on when a `sglang` launcher resolves, `--sglang` / `LLAMASTASH_SGLANG=1` force it. On unified-memory hosts the KV pool is capped in tokens (`--max-total-tokens`) from the model's attention geometry, since SGLang has no byte-level cap; a repo whose geometry cannot be read is refused with the override named. A repo two safetensors engines can serve is one catalog row listing both. Second half of [#36](https://github.com/llamastash/llamastash/issues/36). Thanks [@BernardoGV](https://github.com/BernardoGV) ([#79](https://github.com/llamastash/llamastash/pull/79)).

### Fixed

- **A pool fraction you set yourself was priced against free memory, not the pool.** `gpu_memory_utilization` / `mem_fraction_static` are shares of the whole pool and cover the weights as well as the cache, but the admission gate projected `free × fraction` and then added the weights again. On a unified-memory host free is always the smaller number, so the projection understated what the engine takes: `0.9` on a 121 GiB host with 52 GiB free was priced at 47 GiB and admitted, when the launch would take ~109 GiB. Both engines now price the pool and net off the weights the gate already counts ([#84](https://github.com/llamastash/llamastash/pull/84)).
- **The vLLM unified-memory guard could not launch beside a tenant, and its reserve was spent on engine overhead.** vLLM 0.28 checks `total × gpu_memory_utilization` against its own free reading before honouring the byte cap, so the capped launch only started on a ~92%-free host; the launcher now passes a utilization sized to the launch. The flat 8 GiB reserve left ~1.3 GiB at ready once the engine's own 5.4–6.7 GiB footprint came out of it (measured on a DGX Spark); the reserve now covers the OS, the engine overhead and the gate's compute band, or 15% of the pool if that is more. Fixes [#80](https://github.com/llamastash/llamastash/issues/80). Thanks [@BernardoGV](https://github.com/BernardoGV) ([#81](https://github.com/llamastash/llamastash/pull/81)).

### Security

- rustls 0.23.40 → 0.23.45, clearing [RUSTSEC-2026-0285](https://rustsec.org/advisories/RUSTSEC-2026-0285): TLS 1.3 handshake messages were accepted across encryption level boundaries. Transitive via reqwest.

## [0.3.0] — 2026-09-10

This release lets one model run more than once. **Named launches** give every copy its own address: `start qwen3 --name coder` and that launch answers to `qwen3@coder` on the proxy, the CLI and the TUI, so a long-context copy and a fast copy can sit side by side. A request for a name that has stopped starts it again under the preset of that name, so an OpenAI-shaped client can pick a configuration without a CLI round trip. **Run preset files** are the other half: `llamastash run model.yml` starts one model with its own preset from a file you can commit next to a project, and nothing is written back to `config.yaml`.

Underneath, knob keys now use the engine's own flag spelling (`ctx-size`, `n-gpu-layers`), and existing configs are migrated in place on first start with a `.pre-knobs.bak` beside them. llama.cpp deleted `--no-mmap` and `--mlock` on 2026-09-09, so presets carrying them stopped launching; one `load-mode` knob now covers both and LlamaStash emits whichever spelling your binary takes. The proxy's body cap moves from 2 MiB to 16 MiB, which is what vision payloads needed.

### Added

- **Named launches.** `start <model> --name coder` runs a model under a name, so the same model can run several times at once and each copy is addressable: `qwen3@coder` in a request's `model` field, and `stop qwen3@coder` / `logs coder` / `show qwen3@coder` on the CLI. Named ids are published on `/v1/models` and `/api/tags` while the launch is live, and a request for one that has stopped starts it again — under the preset of that name when the model has one, so `qwen3@long-ctx` from any OpenAI-shaped client launches the `long-ctx` preset without a CLI round trip. In the TUI, `Alt+⏎` on the launch picker asks for the name ([#76](https://github.com/llamastash/llamastash/pull/76)).
- **Run preset files**. `llamastash run` — alias for `start`, and a launch file: `run model.yml` starts the file's one model with its own preset, without saving anything to `config.yaml`. A hand-authored file is checked strictly: an undeclared knob, an unparseable knob value or a misspelled field exits 64 rather than launching without it ([#75](https://github.com/llamastash/llamastash/pull/75)).
- `llamastash integrations [tools...]` — patch your AI dev tools' configs without running the whole `init` wizard. Registers every **favorited** model, not just one, and names each the way `/v1/models` publishes it, so GGUF files and safetensors repos both resolve ([#69](https://github.com/llamastash/llamastash/pull/69)).
- Wildcards in `presets:` keys — `*` and `?`, so `unsloth/*` sets presets for a whole repo and `Qwen3.8-27B-*` for every quant of one model. An exact key still beats a wildcard one.
- `proxy.max_body_size` — cap, in bytes, on every request body the proxy buffers before forwarding. Larger bodies are refused with HTTP 413 `payload_too_large` naming the limit; `0` disables the check (no cap). Closes [#65](https://github.com/llamastash/llamastash/issues/65)([#71](https://github.com/llamastash/llamastash/pull/71)).
- Progress for `llamastash pull`: one line on stderr carrying the file, percent, bytes and transfer rate, the same figures the TUI's download strip shows. It prints only to a terminal, so `--json` and piped output are unchanged.
- `llamastash start --force` — launch through a memory admission refusal. The projection prints as a warning instead of refusing; nothing catches you if it was right.
- The preset a running launch used is now visible: a `preset` row in the TUI's Settings tab for a running model (between `launch` and `server`), a `preset` row in `llamastash show`'s running block, and a `preset` field on `status --json` model rows. It names whichever preset actually launched that copy, whether that came from an explicit `--preset`, a launch file, a TUI preset stop, a `<model>@<preset>` address, or the model's config `default:`. Absent when no preset was in play.
- `llamastash api-key` — print the proxy's bearer key on stdout, for client configs that resolve a credential by shelling out and for `$(...)` in scripts ([#69](https://github.com/llamastash/llamastash/pull/69)).
- A `REPO` column in `llamastash list` (and a `repo` field in `list --json`) showing where a model lives in short form — `unsloth/Qwen3.8-27B-GGUF` for a cache entry, the parent directory's name otherwise.
- `layer_sources` on the `start_model` IPC response and `start --json` — the layer each resolved knob value came from (`user`, `preset_default`, `last_used`, `arch_default`, …), so a caller can tell where a value originated. Omitted when empty (a pure-fit launch where every knob fell to the backend default) ([#74](https://github.com/llamastash/llamastash/pull/74)).

### Changed

- **Config, preset and `--json` knob keys are now the engine's own flag spelling** (`ctx-size`, `n-gpu-layers`, `flash-attn`), and preset entries hold them under a `knobs:` map alongside optional `backend` / `server`. Existing `config.yaml` files are migrated in place on first start, with a `.pre-knobs.bak` beside them.
- **Proxy body cap default raised from 2 MiB to 16 MiB.** Vision payloads (base64 images, ~33% larger than the source file) stopped 413ing out of the box; the cap is now configurable via `proxy.max_body_size`.

### Fixed

- **A preset setting `no-mmap` or `mlock` could no longer launch.** llama.cpp deleted `--mmap` / `--no-mmap` / `--mlock` / `-dio` on 2026-09-09 in favour of one `--load-mode` flag, so those presets died with `invalid argument: --no-mmap` before the model loaded. The two knobs are now one `load-mode` knob (`auto` / `none` / `mmap` / `mlock` / `mmap+mlock` / `dio`), and LlamaStash probes each configured server once at startup and emits whichever spelling that binary takes — so one preset works across a current build and an older fork side by side. Existing configs are rewritten on the next `daemon start`, with a `.pre-knobs.bak` beside them.
- **`init` aborted on llama.cpp 0.4.0's Homebrew build.** The `--version` smoke probe budgeted 5 seconds, but 0.4.0 builds shared with ggml split into its own package, and a cold first exec on macOS ran past that, so `init` exited 74 on a binary that was only slow. The budget is 30 seconds now, matching what the brew install path already used, and a probe that times out reports an unknown version instead of failing the run. A non-zero exit still fails, because that means the binary cannot run on this host.
- **A slow launch was reported as a failure.** `llamastash start` and the TUI's launch path both issued `start_model` on the client's flat 5 second budget, so on a cold or loaded box the CLI gave up while the daemon was still spawning the engine, cancelling the handler with the process it started still running. `start_model`, `stop_model` and `stop_all` now get a budget sized for engine startup rather than daemon round-trip.
- `daemon stop`'s help said running models keep running. They do not: every managed launch is stopped with the daemon, and only a crash leaves one behind.
- **A launch's MTP choice could be ignored, or forgotten by the next launch.** The setting rode two channels: the knob map every other tunable uses, and a typed field beside it. Only the typed one drove speculation, so `-- --mtp off` in the extras tail did nothing. The TUI always sent an explicit `auto`, which shadowed a `default:` preset's `mtp:` pin. And the daemon wrote the resolved answer back over your choice, so the next launch inherited the resolution instead of the intent. There is one channel now: `status`'s `enable` reports what you asked for, `active` what the backend actually did.
- **The TUI hid the Logs tab for a launch that had stopped.** A `stopped` row only appears when the process died without going through `stop` — an external kill, an OOM, a post-Ready crash — and such an exit is recorded with no cause, so the log tail is the only account of what happened. It was reachable through `llamastash logs` but not in the TUI. Stopped rows now expose `Logs` beside `Settings`, the way errored rows already did.
- **A duplicate cached in both the HuggingFace and LM Studio caches published two absolute paths as its ids.** Both roots derive the same `owner/repo`, so the repo-qualified form collided too and the ids fell back to raw filesystem paths — machine-specific, broken by moving the file, and written into tool configs. The published id now escalates through the discovery source first.
- **The proxy could refuse a model id it had just published.** A plain id that is a substring of a longer model's name (`demo-model` beside `demo-model-Q4_K_M`) fell through to the resolver's substring tier and returned `400 ambiguous_model` — listing the failing id in `matches`, so a client retrying from that list looped. The resolver now matches a published plain id exactly.
- **`init` wrote an un-disambiguated id for the model it had just downloaded.** Favorites took their ids from the catalog-wide rule; the download step still used the bare file stem, so a pull whose name another cached model carried registered a `body.model` that always failed.
- **`start --force`'s warning was invisible to `--json`.** The line saying a launch went through the admission gate reached only human output, so an agent driving `start --force --json` had no way to know. `--json` now carries a `warnings` array. A forced launch also reserves its projected demand, so a second launch is not admitted against memory the first is already taking.
- **The probe budget and the backends' cache caps priced weights the engine never holds.** Only the admission gate subtracted the tensors llama.cpp streams from the mapping, so for `Qwen3.8-Flash-Next` two consumers worked from 103.7 GiB against the 76.9 GiB it actually holds. One figure is now measured per launch and every consumer takes it. The streamed sizes ride on the catalog row, summed across every shard, instead of re-reading headers at launch.
- **Two models sharing a file name were both unreachable on the proxy.** The same GGUF cached under two roots published one `/v1/models` id twice, so every request for it returned `400 ambiguous_model` listing that one name twice, and `integrations` wrote an id into tool configs that could never resolve. Each now publishes under the shortest form nothing else claims — repo-qualified (`lmstudio-community/gemma-4-E2B-it-GGUF/gemma-4-E2B-it-Q4_K_M`), then source-qualified (`huggingface/…` vs `lm-studio/…`) for one repo cached by two tools, then the full path; ids that were already unique are unchanged.
- **A launch was refused for memory it never uses.** llama.cpp streams a per-layer embedding table from the mapping instead of holding it resident, but the admission gate priced the whole file: Qwen3.8-Flash-Next (103.7 GiB on disk, 26.8 GiB of it that table) projected 133.5 GiB and was refused on a 121 GiB host that runs it in about 79 GiB. The gate now subtracts what the engine streams, and counts it in full only when `--lazy-mode off` turns streaming off. Disabling mmap does not: llama.cpp maps the file for lazy reads regardless of the load mode.
- **A split model was catalogued as an embedding model.** Only the first shard is parsed and the output projection can live in any shard, so its absence there was read as "this is an encoder". A chat model then showed `mode: embedding` in `list` and would serve in the wrong mode without an explicit `--mode`.
- **A split model was named after its first shard.** `list`, the TUI, preset keys and the `/v1/models` id all read `…-00001-of-00004` while every single-file model beside it read cleanly, so tool configs carried the shard suffix. Split sets now read by their base name everywhere, and the old shard-suffixed name still resolves so existing configs and preset keys keep working.
- **MTP draft heads and mmproj projectors did not pair for split models or repo-subdir layouts.** Pairing compared against the first shard's filename, counted shards as separate models, and only ever looked in the model's own directory, so a HuggingFace repo that puts weights under a per-quant directory and companions in another never paired either one. Speculation and vision were silently unavailable on exactly the large models where they matter. The search now spans the snapshot, and refuses to guess when the repo holds more than one model.
- **`pull` used a fraction of the available bandwidth.** Downloads ran one HTTP chunk at a time, measured at 6.4 MiB/s against 18.7 for a parallel downloader on the same link, turning a 100 GiB pull into several hours.
- **The multi-GPU UI appeared on single-GPU hosts.** A build compiled with two compute APIs reports the same card once per API (`ROCm0` and `Vulkan0` for one Radeon), and every gate counted selectors instead of cards — so the `Device` column and the placement knobs showed up with one GPU installed. Cards are now identified across compute backends, and the placement knobs, the `Device` column and `doctor`'s summary count physical GPUs. The `device` row itself stays whenever a server offers a choice, since picking the compute path is a real decision. The running-launch Settings view also gates on the build serving that model instead of the whole catalog, and its `server` row names that same build rather than guessing the first one in the catalog.
- **A named preset leaked a stale `last_params` into the launch.** `start --preset <name>` and a TUI form launch flattened the preset into the `User` layer but still let the `LastUsed` layer fill in knobs the preset left unset, so a value from an earlier manual launch could override the preset's intent. An explicit selection now resolves as pure-fit and skips the `LastUsed` layer, matching `--preset auto`. The inline-flag-only `start` path (no preset) is unaffected and keeps its `PresetDefault → LastUsed` fallback ([#74](https://github.com/llamastash/llamastash/pull/74)).
- **A preset saved from the TUI (`Ctrl+P`) dropped the engine and build it ran on.** The save payload carried only knobs and extras, so a TUI-saved preset read back with `server: null` and silently fell to `servers[0]` instead of the build the model was actually running on — for a fork-quantized GGUF that meant the stock binary rather than the fork build it was captured against. The CLI's `presets save` already sent the identity; the TUI path now does too, and a `--device` launch stamps the device-derived server so status (and the capture) report the real build ([#73](https://github.com/llamastash/llamastash/pull/73)).
- **llama.cpp's new unified `llama` binary is now found and launched.** Upstream's own installer (`llama.app`, the `irm` / `curl` one-liner) ships one `llama` / `llama.exe` that serves behind a `serve` subcommand instead of a standalone `llama-server`, so a fresh install left LlamaStash with nothing to launch. `$PATH` lookup falls back to it, `--llama-server` / `LLAMASTASH_LLAMA_SERVER` / `backend.llamacpp.servers` take it, and the subcommand is added automatically. Closes [#67](https://github.com/llamastash/llamastash/issues/67)([#68](https://github.com/llamastash/llamastash/pull/68)).
- **Presets, CLI flags and the Settings editor could disagree about a backend's knobs.** Every tunable is now declared once by the backend that owns it, and the CLI flag, editor row and preset key are generated from that one declaration — so a knob reaches all three surfaces or none. Adds `llamastash knobs` to list them ([#72](https://github.com/llamastash/llamastash/pull/72)).
- **A backend declaring the same knob id twice passed validation.** Every id lookup resolves to the first match, so the second declaration was silently unreachable and its ring, concept and emit never applied. Neither existing check caught it: the kind check keys ids across all backends, since sharing an id between backends is deliberate, and the flag check misses two knobs that share an id while emitting different flags. The registry now rejects a per-backend duplicate at load. Thanks [@BernardoGV](https://github.com/BernardoGV) ([#78](https://github.com/llamastash/llamastash/pull/78)).
- **A preset could silently lose its context window.** On a backend whose context flag is not the one a backend-blind lookup matches first, `ctx:` was stored under a sibling's key and then not found, so the preset launched at the engine default ([#72](https://github.com/llamastash/llamastash/pull/72)).
- **A one-off memory setting could become permanent.** The list naming knobs that must not be replayed from the last launch kept pre-rename spellings, so it matched nothing; a single `--preset` run then disabled the automatic KV-cache cap for every launch after it.
- **`presets save` ate comments in `config.yaml`.** Rewriting an entry took the following sibling's leading comments with it; 18 of 24 comments were lost on a hand-annotated config.
- **A preset could not pin the engine or the build it runs on.** `backend:` and `server:` were saved and shown but dropped on launch, so `start --preset` ran on whatever `auto` picked while still reporting the preset's name. An explicit `--backend` / `--server` still wins over the pin ([#72](https://github.com/llamastash/llamastash/pull/72)).
- **A preset's `mode:` was dead config.** It was saved and shown, and every path from a preset to a launch dropped it, so a preset pinning `mode: embedding` launched in chat mode and `--embeddings` never reached the engine. `start --preset`, a `default:` preset on plain `start` and proxy auto-start, and the TUI preset cycle all apply it now. An explicit `--mode` still wins, and a pinned mode also answers a model whose GGUF hint is unknown ([#72](https://github.com/llamastash/llamastash/pull/72)).
- **The knob-shape migration replaced a symlinked `config.yaml` with a regular file.** `presets save` and a knob-override `start` already resolved a symlink before writing; the first daemon start's migration did not, so a `config.yaml` stowed into a dotfiles repo lost its link on upgrade and the repo's copy went stale.
- **A tool could be patched and then silently fail to authenticate.** OpenCode and Zed read the key from `LLAMASTASH_API_KEY`, and with proxy auth on an unexported variable meant they started unauthenticated with nothing said at patch time. `init` / `integrations` now name the affected tools in the summary with the line to add to your shell rc (`integrations.env_requirement` in `--json`).
- **pi.dev needed an env var nobody had exported.** The provider carried `apiKey: "$LLAMASTASH_API_KEY"`, so a terminal that had not sourced `env.sh` got "No API key found for llamastash" and no models in scope. It shells out to `llamastash api-key` now, which needs nothing set up.
- **pi.dev models were configured but unreachable.** pi bounds its model switcher by `enabledModels` in `settings.json`; the provider block alone left every llamastash model out of scope. `init` / `integrations` now append `llamastash/**` there, and only when the user already has a scope set.
- **pi.dev got an embedding model it cannot use.** The patcher wrote `api: openai-embeddings` for an embedder, which is not an API pi implements — the model would only fail at request time. Embedders are left out of pi and Zed, which both drive chat only.
- **A symlinked tool config was replaced by a regular file.** Atomic writes rename over the target, so patching a config that a dotfiles repo symlinks in detached it from the repo. Every patcher resolves the link and writes through it now.

### Contributors

Thanks to everyone who shipped code in this release:

- [@BernardoGV](https://github.com/BernardoGV): catch a backend declaring one knob id twice ([#78](https://github.com/llamastash/llamastash/pull/78))
- [@deepu105](https://github.com/deepu105): everything else

### Security

- h2 0.4.14 → 0.4.18, clearing [RUSTSEC-2026-0258](https://rustsec.org/advisories/RUSTSEC-2026-0258): empty HTTP/2 DATA frames were queued without limit, so an undrained stream could grow memory without bound or panic on overflow. Transitive via hyper and reqwest.

## [0.2.0] — 2026-08-16

This release opens LlamaStash to the non-GGUF half of your model cache. A **vLLM backend** discovers safetensors HuggingFace repos and launches them through `vllm serve`, so a repo that was invisible before now shows up in `list`, starts from the TUI, and answers on the proxy. GGUF routing is untouched: llama.cpp stays the default and vLLM only claims safetensors. On unified-memory hosts the KV cache is capped automatically, because vLLM sizes it against the whole pool and will happily eat your system RAM. ds4 also gains **DSpark speculative decoding**, and the HuggingFace pull browser can finally find safetensors repos. No breaking changes.

### Added

- **vLLM backend (experimental).** Safetensors HuggingFace repos are discovered and launched through `vllm serve`, alongside llama.cpp for GGUF. On unified-memory hosts the KV cache is capped automatically, because vLLM sizes it against the whole memory pool. Partially closes [#36](https://github.com/llamastash/llamastash/issues/36). See [vLLM setup](docs/vllm-setup.md).
- **DSpark speculative decoding on ds4.** Three new ds4 native knobs (14 → 17) — `dspark`, `dspark_confidence`, `dspark_strict` — drive DeepSeek's DSpark support model through ds4-server's `--mtp` slot. The support GGUF auto-pairs from a sibling by header (it declares its own `deepseek4-dspark` arch), and turning DSpark on with no support file resolvable drops the knobs with a notice instead of letting ds4-server refuse the launch after a full weight load. See `docs/usage.md#dspark-speculative-decoding`.
- **Safetensors repos are findable in the HuggingFace pull browser.** The search pinned a GGUF-only filter, so a safetensors repo could not be found and therefore could not be pulled. Results now carry a `fmt` column (`GGUF` / `SFTN`), and a safetensors repo is pulled as one whole-repo row (weights plus config and tokenizer) rather than a menu of files.

### Fixed

- **A preset's `backend_knobs` were dropped at launch.** `--preset <name>` applied the entry's `ctx` and `extras` but discarded its native knobs, so a preset pinning ds4's `mtp` / `ssd_streaming` launched without them and the auto-resolver then overrode the value the preset had set. A model's `default:` preset now contributes them ahead of `last_params` too.
- **Presets could not carry the MTP setting.** `mtp` / `mtp_draft_n` were missing from the preset body, the save payload and the launch-params wire row, so `mtp: on` / `mtp: off` under a preset entry was parsed, stored and then silently ignored at launch. Pinning MTP **off** now works, which matters on models where speculation costs more than it saves.
- **`daemon start` gave up after 3 seconds** and killed a healthy daemon that was still walking a large model cache. It waits up to 20 seconds now, and still returns the moment the daemon binds.
- **`-- --port N` silently moved a server off the port llamastash reserved**, leaving the launch stuck loading while a fully loaded model sat on an untracked port. It is refused now; the first-class `--port` flag reserves what it asks for.
- **A nested GGUF could be destroyed by deleting a different model.** A repo shipping safetensors plus a GGUF in a quant subdirectory yielded two catalog rows; deleting one removed the whole cache repo, behind a prompt saying it was the last model in it.
- **A DSpark support GGUF scanned as a launchable model.** Draft-head detection gated its header read on an `mtp` token in the filename, which DeepSeek's DSpark support file does not carry, so a tokenizer-less support file appeared in `list` as a startable model.
- **The TUI chat tab sent a name the backend could reject.** It posted a name derived from the model's path rather than the identity the backend advertises on `/v1/models`, so a name-validating server answered 404, and a registry model with a dot in its name was truncated at the dot.
- **The proxy could not auto-start a safetensors model.** Naming one in a request returned 503 (`Is a directory`), because auto-start identified the model by reading a GGUF header. Every surface that turns a path into a model id now shares one resolver, so a new model shape works on all of them at once.
- **`status` reported the wrong backend and context after a vLLM launch.** A stopped launch left its record behind, and the next launch on the reused port inherited that record's backend name and resolved context, whichever backend actually ran. The record is now dropped when the launch stops, and `status` matches on the launch id instead of the port.
- **A preset's `gpu_memory_utilization` switched off the automatic KV-cache cap permanently.** The value was replayed on every later launch as if you had set it there, so one experiment opted the model out of the guard with no signal. Memory knobs now apply to the launch that asks for them and are not remembered.
- **`last-params <model>` could not find a non-GGUF model's entry**, reporting nothing recorded while the IPC method returned it.
- **A directory-shaped model reported its inode size**, so a 942 MB safetensors repo rendered as `4K` in both `list` and the TUI. The summed weight bytes win now.
- **A non-GGUF server could outlive the daemon untracked.** The orphan sweep only re-adopted a child whose record carried a GGUF identity, so after a daemon restart a running safetensors server appeared in neither `running` nor `external`, kept its port and its GPU allocation, and no `stop` could reach it. Such a launch also skipped the pre-spawn memory admission check that refuses a launch the host cannot hold.
- Smaller fixes: `show` no longer reports a missing shard for a whole-directory model, deleting one says the directory goes rather than "one file", a launch no longer claims it dropped a knob you never set, an unavailable backend exits `70` rather than `64`, `daemon stop` works while the config file has a typo in it, `start` accepts an absolute directory path, and `pull --help` no longer says GGUF only.

### Security

- ratatui 0.30.0 → 0.30.2, which moves the transitive `lru` dependency to 0.18.2 and clears [RUSTSEC-2026-0253](https://rustsec.org/advisories/RUSTSEC-2026-0253) (unsound `LruCache::pop`).

## [0.1.0] — 2026-08-09

This release regroups every backend and daemon config key under typed `backend:` / `daemon:` maps, turns each backend's binary into a list of selectable **servers** (one install can offer CUDA / ROCm / Vulkan launches side by side), and unifies the `list` / `show` JSON on one catalog-row shape. It also ships **MTP speculative decoding**, roughly a 2x decode speedup on capable models, on by default. Seven breaking changes, all config-, JSON- or table-shape only; there is no migration step (pre-1.0), so re-nest `config.yaml` against `config.example.yaml` and re-point any `list --json` / `awk -F\t` consumers.

### Added

- `llamastash config` opens the active config file in `$EDITOR`.
- `llamastash config bindings` prints every effective keybinding as YAML for copying between configs.
- The launch picker's Device row uses the same `◀ ▶` single-stop style as other knobs — one GPU shown as `[x] ROCm0  ·  2 of 3`, `←/→` walk the cursor, `Space` toggles it (a high-priority `Space:choose` hint shows while the row is active), scoped to the selected server (unset = all GPUs); the read-only running view gains a `server` row showing which build served the model; the right-pane header badges every backend a model supports as separate chips (e.g. `ds4` `llamacpp`); the TUI model list's Backend column now renders after Mode and gains a Device column that reads `all` for a running all-GPU launch; and `doctor` gains a configured-servers advisory (warns on a missing `servers[].binary`, summarizes the rest).
- **MTP (multi-token prediction) speculative decoding** ([#51](https://github.com/llamastash/llamastash/issues/51)). llamastash auto-detects MTP-capable GGUFs (embedded nextn head, or a separate `mtp-*.gguf` drafter sibling) and enables it by default. llama.cpp launches with `--spec-type draft-mtp` (+ `--model-draft` for a separate head), fit-aware. Roughly a 2x decode speedup at high draft acceptance, and output-equivalent to non-speculative decoding. Control it per launch with `--mtp auto|on|off` (no config-file entry) and `--mtp-draft-n N`, or the TUI launch picker's `mtp` cycle row (shown only for capable models); forcing it on a non-capable model warns and skips rather than failing the launch. A `↯` glyph marks MTP-capable models in the TUI, and `status` reports each launch's MTP state + live draft-acceptance rate. ds4 gains the same via its `--mtp`/`--mtp-draft`/`--mtp-margin` native knobs, auto-pairing a sidecar found next to the model. See `docs/usage.md#mtp-speculative-decoding`.
- **`pull` fetches companion files.** A `pull` now also downloads the model's mmproj projector and MTP draft-head siblings from the same repo (one per kind by default, `--all-companions` for every variant, `--no-companions` to skip) — so a multimodal or speculative-decoding model arrives ready to launch instead of missing its companion.
- ds4 gains five typed native knobs (9 → 14): the SSD-streaming tuning family `ssd_streaming_cache_experts` / `ssd_streaming_preload_experts` / `ssd_streaming_cold` (cap the resident expert set on below-floor launches instead of reaching for the extras tail) plus the `warm_weights` and `quality` bools.
- GPU probe tuning: `gpu.enable_vulkan_probe` (default `true`) skips the `vulkaninfo` fallback when a native probe already covers your cards, and `gpu.reprobe_interval_secs` (default `60`, `0` to disable) sets how often the full vendor chain re-runs for hotplug / late driver loads. ([#55](https://github.com/llamastash/llamastash/pull/55), thanks [@qo0u0op](https://github.com/qo0u0op))
- Daemon lifecycle tuning: `daemon.idle_timeout_secs` (default `0` = never) shuts the daemon down after N seconds with no running models and no client attached, and `daemon.metrics_interval_secs` (default `1`) sets the host-metrics sampler cadence. ([#55](https://github.com/llamastash/llamastash/pull/55), thanks [@qo0u0op](https://github.com/qo0u0op))

### Changed

- **BREAKING: per-backend `servers: []` arrays replace `binary` / `additional_binaries`.** Each backend's binary config is now a list of build/binary variants — `backend.llamacpp.servers: [{binary, name?}]` (first = default; each is a selectable "server"), and single-entry lists for `backend.ds4.servers` / `backend.lemonade.servers`. Every configured build is listed (no dedup across builds), so one install can offer CUDA / ROCm / Vulkan launches, each with a stable id (`llamacpp-rocm`, `llamacpp-vulkan`, or a `name:`-overridden `ds4-rocm`; a device-less engine like ds4/lemonade is the bare backend id). New `start --server <id>` picks a build (and its backend); the TUI launch picker gains a `server` row (under `preset`, shown when a model has >1 compatible build) that re-scopes the device list + multi-GPU gating to the picked build and reopens on the last-used one. `status` gains a `servers` array (id, backend, binary, devices) that **replaces** the old flat `device_catalog`, and the model list surfaces `supported_backends` (all backends that can serve a model, e.g. `ds4|llamacpp`). No migration (pre-1.0) — update `config.yaml` (see `config.example.yaml`); `--llama-server` / `LLAMASTASH_LLAMA_SERVER` now set the first server. See `docs/plans/2026-07-16-001-feat-server-abstraction-plan.md`.
- **BREAKING: all backend config is grouped under a `backend:` map.** The top-level `llama_server_path` / `llama_server_paths` / `jinja` / `strict_fit` / `fit_ctx_floor` keys and the separate `lemonade:` / `ds4:` blocks now live under `backend.{llamacpp,lemonade,ds4}`. No migration (pre-1.0) — update `config.yaml` to the new shape (see `config.example.yaml`). CLI flags and `LLAMASTASH_*` env overrides are unchanged. Internally the llama.cpp-specific launch knobs no longer leak into the generic launch structs: `status` running rows now surface `jinja` / `strict_fit` / `fit_ctx_floor` under `params.backend_knobs` rather than a top-level `jinja` field.
- **BREAKING: daemon config is grouped under a `daemon:` map.** The top-level `port_range` and `probe_timeout_secs` keys move to `daemon.port_range` / `daemon.probe_timeout_secs`, joining the new `idle_timeout_secs` / `metrics_interval_secs`. No migration (pre-1.0) — re-nest them in `config.yaml` (see `config.example.yaml`).
- **BREAKING: `state.json` no longer carries or imports presets.** Add any named presets you still need under `config.yaml`'s `presets:` key; it is now the only preset source.
- **BREAKING: `list --json` uses one catalog-row shape, identical to IPC `list_models`.** The CLI and daemon shared no serializer before, so `list --json` silently lagged the richer IPC shape. They now go through a single `CatalogRow` (serialize on the daemon, deserialize on the CLI/TUI). GGUF-derived fields moved under a nested `metadata` block (the flat top-level `arch` / `native_ctx` / `quant` / `mode_hint` / `parameter_label` / `weights_bytes` are gone), and `list --json` additively gained the `mtp` and `multimodal` capability blocks it used to drop. The deprecated `metadata.reasoning_hint` alias is dropped (use `has_reasoning_hint`). Update any `list --json` consumers: `.arch` → `.metadata.arch`, `.native_ctx` → `.metadata.native_ctx`, etc.
- **BREAKING: `show --json` rides the same catalog-row shape.** Its envelope is now the shared `CatalogRow` serialization plus the show-only `size` / `arch_defaults` / `last_params` / `running` sections, so it gains `multimodal`, `mtp`, `split_siblings`, `supported_backends`, and `metadata.weights_bytes`; `model_id` is omitted (not `null`) when unset, and `backend` comes from the daemon's tag (it can be `null`). The human `show` output gains `multimodal` / `mtp` / `weights_bytes` rows under `metadata`, and its `backend` row now renders every supported backend (`ds4|llamacpp`), matching the `list` table.
- **BREAKING: `llamastash list` gains MODE and (multi-GPU only) DEVICE columns**, matching the TUI Models list (`NAME ARCH PARAMS QUANT CTX SIZE MODE [BACKEND] STATUS [DEVICE]`). MODE shows the catalog mode hint; DEVICE reads `all` for a running all-GPU launch or the explicit `--device` selector. The piped TSV form gains the same columns, so update `awk -F\t` pipelines that pin field positions. `list --json` row shapes are unchanged; its per-row `status` object additively gains `device` (the raw selector, `null` when the launch took the backend default).

### Fixed

- `Ctrl+D` deletes the whole model, not just one file. Split shards, the mmproj projector, the MTP draft head and the HuggingFace cache blob behind a snapshot symlink now go with it, and the confirm popup names them. A companion another model in the folder still pairs with is left alone. Deleting one quant out of a shared HF repo no longer takes the other quants with it — the whole `models--*` directory is only removed once it holds the last model.
- An unusable `daemon.port_range` (inverted, or `start: 0`) is refused at `daemon start` naming the key, instead of booting fine and failing on the first launch with `port allocation failed`.
- A config left on the old top-level `port_range` / `probe_timeout_secs` is now named on stderr at startup instead of being silently dropped, and the `gpu:` / `daemon:` blocks reject unknown keys so a typo in one of the new names is an error rather than an undetectable no-op.
- A client whose daemon shuts down mid-request now exits `65` (`DAEMON_UNREACHABLE`) instead of `71` (`UNKNOWN`), because the closed connection reads as a plain request error that the old check missed.
- NVIDIA coherent-UMA GPUs (GB10 / DGX Spark, Jetson) are no longer dropped from detection ([#59](https://github.com/llamastash/llamastash/issues/59), thanks [@BernardoGV](https://github.com/BernardoGV)) — `nvidia-smi` reports no framebuffer on these shared-pool parts and the probe used to discard the whole device, so `doctor` printed `GPU  CPU only` on a machine with a GB10 in it.
- MTP draft heads are recognised by what is in the file, not by its name. A head named like a quant (DeepSeek-V4's `…-MTP-Q4K-Q8_0-F32.gguf`) used to be listed as a launchable model and never paired with the model it drafts for, so ds4 speculative decoding never engaged for the published head. Models that merely carry `-MTP-` in the name (`Qwen3.6-27B-MTP` and friends) stay launchable, and a head now pairs across every quant of its model rather than only a name-matched one.
- A ds4 launch no longer sets SSD streaming and an MTP draft head at the same time — ds4-server rejects that pair _after_ loading the full model, so a doomed launch used to cost a multi-minute wait. llamastash now drops whichever of the two it picked itself, and refuses up front when both were set explicitly.
- The proxy no longer starts a second `llama-server` for a model that is already loading ([#56](https://github.com/llamastash/llamastash/issues/56)). A request landing inside the load window now waits for the in-flight launch, whether it came from the proxy, the CLI, the TUI, or a boot restore, instead of spawning a duplicate that held VRAM until the idle sweep.
- Proxy auto-start picks the launch mode from the endpoint that triggered it ([#56](https://github.com/llamastash/llamastash/issues/56)). A `/v1/rerank` call starts the model in rerank mode instead of inheriting the GGUF's `embedding` hint, which used to produce a server that answered 501 to the very request that started it. Recorded `last_params` mode is the next fallback, then the hint. A chat model is never forced into embedding or rerank mode.
- `start --server <id>` now rejects an unknown server id (exit 64, listing the valid ids) instead of silently falling back to the default binary and recording the bogus value in `params.server`.
- The launch picker's `main_gpu` row no longer offers a hardcoded `0-3` ring on hosts with fewer GPUs — it sizes to the actual device count. `split_mode` gains `tensor`.
- Lemonade models no longer appear in the `/ui` chooser as web-UI-capable — they serve no browser UI, so the chooser lists them non-selectable. (`22fc76f`)
- Stopping a busy Lemonade umbrella no longer times out mid-teardown and leaves a ghost running row; the stop client now waits out the grace window. (`22fc76f`)

### Security

- The proxy's fail-closed LAN backstop now treats a blank/whitespace `proxy.api_key` as no key (matching `ProxyAuth`), so a whitespace-only key can never leave the LAN listener keyless. Defense-in-depth — production paths already normalize the key before this point.

### Contributors

Thanks to everyone who shipped code in this release:

- [@qo0u0op](https://github.com/qo0u0op): GPU probe tuning, daemon idle shutdown, configurable sampler cadence ([#55](https://github.com/llamastash/llamastash/pull/55))
- [@BernardoGV](https://github.com/BernardoGV): keep coherent-UMA NVIDIA GPUs (GB10 / DGX Spark, Jetson) in detection ([#60](https://github.com/llamastash/llamastash/pull/60))
- [@deepu105](https://github.com/deepu105): everything else

## [0.0.6] — 2026-07-13

### Added

- **ds4 (DwarfStar) backend — experimental** (new, validated on a single Strix Halo / ROCm host; behaviour and config may change — llama.cpp stays the stable default). For DeepSeek-V4 GGUFs — runs antirez's `ds4-server` for the Flash/PRO models, auto-routing a compatible GGUF to it when the binary resolves and falling back to llama.cpp otherwise (never a refusal — on a DeepSeek-V4-capable llama.cpp, b9840+). Default-on when found; enable/force via `[ds4]` config, `--ds4`, or `LLAMASTASH_DS4=1`. Six ds4-native launch knobs, a `ds4_unavailable` doctor advisory, and a `status.backends` ds4 row. When a ds4 model won't fit RAM the launcher now **auto-enables SSD streaming** so it loads from disk instead of OOM-killing mid-load. The TUI marks ds4-routed models with a `ds4` badge in the right pane and lists the ds4 native knobs (not the llama.cpp set) in the running view. `pull`'s per-file size cap is raised to 512 GiB to accommodate the multi-hundred-GB single-file DeepSeek-V4 GGUFs. See `docs/usage.md#ds4-backend`.
- Proxy forwards the OpenAI **Responses API** (`/v1/responses` + `/v1/responses/input_tokens`) — both the llama.cpp and ds4 backends speak it, so agents on the Responses surface attach through the one stable proxy URL.
- Context-length quick-picks extend to 1 Mi and are gated per model to its trained window — the ctx cycle never offers a context larger than the model supports (type a custom value for anything off the ladder).
- A model's `default:` preset is now its standing launch config and **auto-applies** — on a plain `start <model>` (no `--preset`) and on proxy auto-start, not just as a TUI cycle hint. Resolved server-side as a new precedence layer (`your flags > default preset > last-used > arch defaults > fit`). `default: auto` launches pure fit; `start --preset auto` is the clean per-launch "ignore last-used + default" gesture. The TUI cycle drops the separate `[default]` stop, marks whichever stop is the default with `(default)` and opens on it, and the preset row shows the available count (`preset (N)`). See `docs/plans/2026-06-30-001-feat-default-preset-resolver-layer-plan.md`.
- **`Alt+L` cycles the TUI left/right pane split.** Steps the Models-list width through the configurable `left_pane_ratios` slots (default `[65, 100, 50, 35, 0]`) in wide mode — `100` gives the list the whole width (all columns show), `0` hands it all to the right pane. Session-only; the pick resets to the first slot on restart.
- A **Params** column in the model list (TUI + `llamastash list`) showing the parameter count (`7B`, `235B`, `1.2T`), derived from the GGUF header. The label is now compact and accurate across the full range instead of bucketed.
- A **Backend** column in the model list (TUI + `llamastash list`) showing where a model routes — `llamacpp` / `lemonade` / `ds4` (the daemon's prediction for idle rows, the resolved backend for running ones). Shown only on multi-backend hosts, so a pure-llama.cpp user never sees a redundant all-`llamacpp` column.
- `status` surfaces the **web-UI URL** — a `web ui` row in the human output and a `ui_url` field in the proxy block (`--json` / IPC), so you don't have to reconstruct the port-stable `http://<proxy>/ui/` origin by hand. Present only while the proxy is listening.

### Changed

- **Lemonade is now default-on when the `lemond` binary resolves** (matching ds4), instead of opt-in/off-by-default. If `lemond` is on `PATH` (or `lemonade.binary` points at it) the daemon runs Lemonade discovery + umbrella unless `lemonade.enabled: false`; `--lemonade` / `LLAMASTASH_LEMONADE=1` still force it on. Zero footprint when the binary is absent. `lemonade.enabled` is now tri-state (unset = auto / `true` = force on / `false` = force off).
- The running-model header shows the resolved context window for every backend (`… · 16k ctx · …`), omitted when unknown.
- Lemonade running rows are tidier: a `lemonade` backend badge, the shared umbrella hidden from the running list (its RAM/CPU/port surface on the model rows behind a `*` shared-marker — the help Legend explains it), the synthetic `lemonade://` path row dropped, and deleting a registry model refused with guidance (it is managed by Lemonade, not a local file). Lemonade models now use the same `L#` launch id as every other backend (was `lemonade:<name>`), so `stop` / `logs` take one id scheme across llama.cpp / ds4 / Lemonade. Delegated model rows show `-` for PID (`null` in `--json`) since they have no process of their own; only the shared umbrella row carries a pid.

### Fixed

- `init`-generated dev-tool configs now authenticate against an auth-enforced proxy: they carry the resolved `proxy.api_key` (honoring the `LLAMASTASH_PROXY_API_KEY` override) instead of the `llamastash` stub, and OpenCode's `apiKey` moves inside `options` — where the `@ai-sdk/openai-compatible` SDK actually reads it, so a top-level one no longer gets silently ignored. `env.sh` / `claude-code.sh` tighten to `0o600` since they can now hold the real bearer token. The env override + blank-normalization now resolve through one shared `ProxyConfig::effective_api_key`, shared by the daemon and the init writers.
- Lemonade models can now be favorited (`f`) and show up in the TUI's `↺ Recent` section. Favoriting a `lemonade://` registry model no longer errors (there's no GGUF file to hash — it uses a synthetic id keyed on the catalog path), and a successful Lemonade launch records `last_params` like every other backend.
- Split-GGUF parameter counts now sum tensor elements across every shard, so a 2-shard 80B model reports ~80B instead of the shard-1-only ~56B in the `Params` column of `list` / `show` (an explicit `general.parameter_count` still wins). Small models (embedding-scale) now label in millions (`22.7M`) instead of showing a placeholder.
- `status.backends` accelerators are now accurate per backend: ds4 picks up the host GPU (e.g. `rocm`) from the live device catalog instead of reporting cpu-only, and lemonade reports what `lemond` actually has installed via a live `system-info` probe (e.g. `rocm, vulkan, npu`) instead of a static `cpu, npu` guess.
- deepseek4 KV cache is now modeled from the header (its two-tier compressed cache) instead of the naive per-head estimate, which over-counted ~8x at long context (~86 GiB vs the real ~11 GiB at 1M for Flash) and could spuriously refuse a launch. The "KV demand not modeled" advisory is dropped.
- TUI Settings knob rows no longer wrap when a `(model/server default)` source label doesn't fit the pane — they truncate on one line with `…`, so cycling presets or live updates don't make the form jump. The running view and the editable form now render through one shared path, so both show/hide/truncate these labels identically.
- Free-form `llama-server` flags (e.g. `--chat-template-file`, `--mmproj`) survive a proxy auto-start reload and a plain restart: a launch that doesn't pick params inherits its model's effective default (the default preset, else last-used). Use `--preset auto` to launch with nothing inherited. (#49, supersedes the earlier origin-gated behavior)
- Model-list columns render one consistent placeholder for empty/unknown values — `—` in the TUI, `?` in the CLI — instead of a mix of blank / `Unknown` / `unknown` (e.g. registry-served Lemonade models with no GGUF header).
- The TUI `c` (copy curl) targets the port-stable proxy when it is auth-free (falling back to the backend port when the proxy requires a key), so a pasted command survives relaunches and works for every backend; `u` still copies the raw backend URL.
- A Lemonade model whose `lemond` umbrella dies out-of-band (crash / external kill) no longer lingers as a green `ready` ghost in `status` and the TUI `▶ Running` group; the row now reflects the umbrella's real state (`stopped` / `error`), so it reads as dead and can be stopped.
- A Lemonade model with a dotted registry name (e.g. `qwen3.5-4b-FLM`) keeps its full name in every TUI state; it used to truncate to `qwen3` while loading / errored / stopping, when the name fell back to a `file_stem` that mistook `.5-4b-FLM` for a file extension. Name derivation now runs through one shared resolver (catalog label, else a scheme-aware path fallback) across the list, header, info, and `favorites list --json` surfaces.

### Security

- Bumped `anyhow` to 1.0.103 to patch RUSTSEC-2026-0190 (an `Error::downcast_mut()` unsoundness). Lockfile-only.

## [0.0.5] — 2026-06-25

### Added

- Named launch presets now live in `config.yaml` (a `presets:` key) — the single writable source. `presets save` / `delete` (CLI) and the new TUI `Ctrl+P` save dialog (the Settings form, or a running model's live knobs) write there comment-safely. A `presets:` key is per-model when it names a discovered model (basename, path fallback), otherwise an arch id applying to every model of that arch; a model's effective set is per-model ∪ arch (model wins), plus an optional config-only `default:` (one stop in the cycle; the CLI never auto-applies it). The TUI Settings form gains an always-shown top-of-form preset cycle (`last used → auto → [default] → named presets`) that rewrites the knobs live; it opens on `last used` (your pre-filled last params). Entries are written in readable block YAML — a knob set to `auto` delegates it to `--fit` (e.g. `n_gpu_layers: auto`; `{ value: auto }` escapes a literal `auto`). Existing `state.json` presets migrate into `config.yaml` once on upgrade. `status` model rows gain `preset_count` + `default`. See `config.example.yaml`.
- HuggingFace pull dialog search rows now show `params` (model size, e.g. `35B`) and `size` (approximate download size, e.g. `5.3G`) columns, fetched in the same search request. Sort (`o`) now also cycles through File size, Params, and Repo name (reordering the current page).
- `init` / `recommend` model picker gains a "Search HuggingFace by name…" option: prompts for a query, lists live results (params · size · downloads), and downloads the chosen repo.
- Opt-in ASCII glyph fallback for the TUI: `LLAMASTASH_ASCII=1` (or `ascii_glyphs: true` in `config.yaml`; env wins) renders status dots, severity markers, gauge bars, the logo banner, and box borders in 7-bit ASCII for terminals / fonts that show the Unicode set as tofu. Severity stays double-encoded (`!` warning vs `*` critical). Default rendering is unchanged.

### Changed

- `pull owner/repo` of a repo shipping both `*.safetensors` and PyTorch `*.bin`/`*.pth` weights now downloads only the safetensors (configs/tokenizers kept), instead of fetching the same weights twice. GGUF and PyTorch-only pulls, and pinned `pull owner/repo:file.gguf`, are unchanged.
- TUI Host pane now shows a single `GPU*` row on multi-GPU machines (combined usage + hottest temp) instead of one row per card; the help legend explains the marker, and `status --json .host.gpu_devices` keeps the per-card breakdown.
- `--help` is now colorized on a TTY (styled section headers / flags), following the same color policy as the rest of the CLI — plain bytes when piped, `NO_COLOR` is set, or `--no-colors` is passed.
- `show`'s human output now matches the `status` / `presets` tables: shared section headers and aligned labels, with on-disk sizes routed through the canonical byte formatter.
- TUI: pressing `s` (Logs auto-scroll) or `r` (Chat reasoning collapse) now toasts the new state instead of toggling silently; the narrow title bar drops trailing brand segments (theme, then daemon, then version) instead of clipping mid-word; and the confirm popup tones its border by severity — red only for stop / kill / delete / cancel, the warning hue for neutral prompts.
- TUI: the HuggingFace pull dialog uses a shorter `HuggingFace — Search` title and moves its per-stage key hints into the title bar (no separate bottom strip), matching the help overlay; the help overlay itself drops the `j/k:scroll` title chip and tightens its padding.
- TUI: the `?` help overlay renders its keybindings across three columns with the glyph/marker legend full-width below them (no longer truncated inside a column), scrolls as one page, and gains an `↑↓:scroll` hint in the title.
- TUI: key hints render non-bold across the top bar, the confirm popup, and the help overlay; the top bar gains an always-on `↑↓:scroll` chip (order: `pull · help · panes · scroll · theme · quit`) and now drops chips by priority as the terminal narrows (keeping `pull` / `help` longest, `scroll` first to go) instead of hiding the whole strip — and since the top bar always carries scroll, the redundant per-pane `↑↓:scroll` bottom-strip copies are gone; and the right pane's tab strip dims to muted + first-letter-underlined (non-bold) when the pane is unfocused, matching the Models pane title.

### Fixed

- `init`'s "point at an existing binary" path now adopts a system-package-manager llama.cpp. It used to refuse any symlink whose target was owned by another UID — including the root-owned binaries every distro ships in `/usr/bin` — so a `/usr/bin/llama-server` symlink dead-ended. It now resolves the symlink and accepts a target owned by you or root (foreign-UID targets and group/world-writable dirs are still refused), and warns when the chosen file isn't a server binary (e.g. `llama-cli`). (#45)
- Config writes no longer strip your comments. The init wizard and `daemon` config persistence (proxy key, server path) used to re-serialise the whole `config.yaml`, discarding hand-written comments; every `config.yaml` write now goes through one comment-preserving path (the same one presets already used). Internally drops the archived `serde_yaml` for the maintained `yaml_serde` fork.
- A `config.yaml` symlinked into a dotfiles repo no longer errors on write. Config writes now follow the link to its target and update that (the link survives), instead of refusing. `state.json` keeps its non-following behavior.
- Proxy `/api/show` now preserves a model's embedding/rerank mode hint (it previously dropped it on the resolver path, so an auto-started embedding model could be composed as chat), and `/api/ps` no longer lists the internal Lemonade umbrella process as a model. Both surfaces now share one catalog projection / index with the rest of the proxy.
- `doctor`'s `snapshot_stale` no longer cries wolf. It now probes the latest remote snapshot (the one the recommender already prefers) before judging staleness, so it only fires when no fresher snapshot is actually reachable (`LLAMASTASH_OFFLINE` skips the probe). `init`/`recommend` also persist the _effective_ snapshot date — the fresh remote, not the binary's bundled date — and the finding's message/fix-hint are corrected (the old "daily CI refresh will heal automatically" never moved the bundled date).
- Windows `init` no longer aborts with "no GH Releases asset matches this hardware" on single-GPU machines. A lone AMD/NVIDIA card that both the DXGI and Vulkan probes detect was double-counted and reported as `gpu_backend: multi`, which had no install route. The probe now collapses the cross-probe duplicate before classifying, so a single card reports its vendor (e.g. `amd`); the GH Releases router also handles genuine multi-GPU hosts (CUDA when any NVIDIA card is present, else the universal Vulkan build).
- TUI host pane VRAM gauge no longer understates a Windows UMA APU's pool. The reachable ceiling is now `min(pool_total, ram_total − non-GPU RAM use)` for both Linux `amdgpu` (GTT) and Windows DXGI UMA: it shows the full pool when RAM is free (matching `doctor` / `llama-server --list-devices`, e.g. `0.0/64G` instead of the old drifting `0.0/42G`) and only clamps toward free-RAM headroom under memory pressure. On Linux (pool ≈ total RAM) this is identical to the previous behavior.
- `init`'s interactive install picker no longer offers Homebrew on Windows, and on macOS/Linux offers it only when `brew` is actually on `PATH`. Previously the menu listed Homebrew unconditionally, dead-ending Windows users (and anyone without Homebrew) on a method their host can't run.

## [0.0.4] — 2026-06-16

### Added

- Anthropic Messages API through the proxy — `/v1/messages` + `/v1/messages/count_tokens` forward to llama-server's native endpoints, so Claude Code and other Anthropic-shape clients attach via `ANTHROPIC_BASE_URL` (key sent as `x-api-key`). New `jinja` config key (default `true`) emits `--jinja` on every launch for tool calling; the reasoning toggle still forces it on.
- Browser web UI through the proxy at `/ui` — opens the running model's stock llama.cpp UI on one port-stable origin, with a chooser when several run (and `/ui/switch` to re-pick) plus HTTP Basic auth (the proxy key as the password) for LAN access.
- KV cache type validation now accepts llama-server's full standard set (`f32`, `f16`, `bf16`, `q8_0`, `q4_0`, `q4_1`, `iq4_nl`, `q5_0`, `q5_1`) and passes through custom identifiers from modified builds (e.g. `fp4`, `turbo_quant`) instead of rejecting them, so `--cache-type-k` / `--cache-type-v` and the TUI cache-type row no longer block non-standard quant types. (#29)

### Changed

- **Breaking: Auto launch mode is the new default.** Instead of pinning `n_gpu_layers=99` and a computed context size, LlamaStash delegates GPU/CPU placement and context sizing to llama-server's `--fit`, and keeps memory-budget authority itself with pre-spawn admission control: it refuses a launch that would not fit the sampled free memory rather than letting concurrent models OOM the machine. A fit-capable `llama-server` is now required.
- Every launch knob accepts the literal `auto` (`--n-gpu-layers auto`, `start --ctx auto`, and an Auto stop in the TUI knob cycle); a value you pin still wins.
- New config options with `LLAMASTASH_*` env overrides: `default_launch_mode` (`auto`|`inherited`), `fit_ctx_floor` (default 16384), `strict_fit`.
- TUI host pane, init banner, and help legend rename `RAM`/`RAM*` to `MEM`/`MEM*` so unified-memory machines stop reading as roughly twice their physical memory.
- `doctor` gained a hardware section (CPU, memory, GPU pool composition, classification source), a memory-drift finding, and a GTT-cap hint.
- Fit-resolved context surfaces on every running-model view: a `CTX` column on `status` (a trailing `*` flags a memory clamp to the fit floor), a running block on `show`, a new `start --wait` that blocks until the launch settles and prints `ready → ctx=N`, and `resolved_ctx` / `ctx_clamped` on `status --json`.
- Hardware reporting now uses one consistent vocabulary across `status`, `doctor`, `init`, and the TUI: the GPU is named by vendor (`AMD`/`NVIDIA`/`Apple`), memory always prints `GiB`, a unified APU pool reads `unified`/`MEM*` rather than `VRAM`, and `doctor` is the superset (it adds CPU instruction sets and an OS line). `doctor` and `status` now print the same one-line GPU summary, e.g. `AMD · 124.5 GiB (carve signature)`.

### Fixed

- Lemonade preload now waits for the `lemond` umbrella to be ready before loading a model, so an explicit launch on a cold daemon no longer flips to `error` on a transient connection failure.
- `--flash-attn auto` no longer leaves a dangling positional token in the argv tail.
- TUI Chat and Embed output now scrolls with `↑`/`↓` from the composer (the keys were unbound there — mouse-scroll only); a low-priority `↑↓:scroll` hint shows on every scrollable pane. (#34)
- `status` no longer reports `GPU: CPU only` during the daemon's first second (before the metrics sampler ticks); it reads the live host snapshot like the TUI, and the pre-sample window reads `detecting`.

## [0.0.3] — 2026-06-11

### Added

- Multimodal (vision/audio) models — LlamaStash auto-detects an mmproj projector sitting beside a model, loads it with `--mmproj`, and flags vision/audio after the model title in the TUI. (#15, #27)
- Lemonade backend (experimental, opt-in) — drive a user-installed `lemond` as a second backend for NPU / multi-engine inference; off by default (`lemonade.enabled` / `--lemonade` / `LLAMASTASH_LEMONADE`), setup in [docs/lemonade-setup.md](docs/lemonade-setup.md). (#28)
- Opt-in LAN access for the OpenAI-compat proxy behind a required bearer key (`--proxy-host` / `proxy.host`); the key auto-provisions on first bind, the control plane and `llama-server` children stay loopback, and LAN mode is plaintext (no TLS yet). (#25)
- Every typed launch knob is now a first-class `start` flag (`--threads`, `--device`, `--tensor-split`, `--flash-attn`, …), generated from the same spec table as the Settings editor so the CLI and TUI can't drift.
- Multi-GPU and offload launch knobs — `--device` (`-d`) pins a card (#14); `--tensor-split` (`-ts`), `--main-gpu` (`-mg`), `--split-mode` (`-sm`) placement; and `--n-cpu-moe` (`-ncmoe`) (#20). Placement and device controls are hidden on single-GPU / CPU-only hosts.

### Changed

- Repositioned as a backend-pluggable local-LLM launcher (llama.cpp stays the direct, zero-overhead default); `status --json` now carries a `backends` array. (#28)
- Settings tab groups the typed knobs into labelled clusters (Context, GPU/CPU offload, Multi-GPU placement, Attention & KV cache, Throughput, Memory loading, Advanced) ordered by how often they change.
- Daemon start fails fast when a configured backend can't come up (missing `llama-server`, wedged `lemond` port) instead of booting half-alive — surfaced on the CLI and in the TUI Daemon panel.

### Fixed

- Windows `init` no longer selects the CUDA `cudart-*` runtime-DLL zip over the real `llama-*` binary package. (#23)

## [0.0.2] — 2026-06-02

### Added

- Windows 11 x64 as a first-class platform — same binary, TUI, and CLI. Install via `install.ps1` or the release `.zip`; supervision uses Job Objects, the lockfile uses `LockFileEx`, and `runtime.json` / `state.json` get owner-only DACLs. (Windows AMD GPU detection and `aarch64` deferred.)
- Windows GPU detection via DXGI — covers AMD / Intel, plus NVIDIA on installs without `nvidia-smi.exe`; reports adapter name and VRAM (no live util/temp). See [`docs/architecture.md §GPU detection`](docs/architecture.md#gpu-detection).
- `init` routes GitHub Releases to Windows llama.cpp assets, and `safe_extract` gained a hardened `.zip` branch matching the `.tar.gz` defenses.
- Windows CI lane — `clippy` / `test` on `windows-latest`, release ships a `.zip` artifact.
- `init` patches AI dev-tool configs (OpenCode, Aider, Continue.dev, Zed, pi.dev) plus a sourceable `env.sh`; non-interactive via `init --integrations …`. Merges preserve user-authored keys, and API keys are written as env-var references, never literals. Detects existing JSONC variants, gives embed models embed-shaped config, derives the model id from the GGUF stem, and the summary lists each patched tool + path.
- `show <model>` projects everything LlamaStash knows about one model — GGUF metadata, per-shard sizes, and the resolved launch params; `--json` emits a stable envelope.
- Interactive picker for `start` / `stop` when no argument is given (refuses non-TTY / `--json` so CI gets an actionable error).
- `list` shows a live `STATUS` per model (e.g. `● ready :41100`); `list --json` gains a per-row `status` object.
- Idle-TTL eviction for proxy-auto-started supervisors (`proxy.idle_ttl_secs`, default 1800, `0` disables). Refcount-gated so generations are never killed mid-stream; manually launched models stay resident.
- `daemon start --no-proxy-fallback` (+ config / env) makes a failed auto-start return 503 instead of being served by a different Ready model.
- `daemon stop --force` as an escape hatch for a stale daemon holding the flock with no `runtime.json`.
- `init` model picker gains a "Skip — don't download a model" entry.
- `?` help overlay gains a `Legend` explaining the `RAM*` glyph.

### Changed (breaking)

- IPC transport rewritten on HTTP loopback + bearer token — the Unix socket and `SO_PEERCRED` auth are gone. `LLAMASTASH_SOCKET` / `--socket-path` are removed; clients use the URL + token in `runtime.json` (0600 / owner-only DACL) or `LLAMASTASH_IPC_URL` + `LLAMASTASH_IPC_TOKEN`. The proxy listener is unchanged.
- Default control-plane port is `48134` (random `41100..41300` on collision), discovered via `runtime.json`.

### Changed

- `status` text output replaces the `PATH` column with `NAME` (basename); `status --json` keeps the full `model_path`.
- Apple Metal GPU row now reads `GPU  unified` instead of `GPU  unified memory`.

### Fixed

- `presets save --json` now returns the overwritten preset (`replaced: <old-params>`) instead of a bare `true`.
- Quant label reads from `general.file_type`, fixing big-vocab models the tensor scan mislabelled (e.g. a `Q4_K_M` gemma showing as `Q6_K`) in `list` / `show` / `/api/tags`.
- `logs` and `stop` accept a model-name reference, matching `start` / `show` / `presets` (ambiguous → exit `66`).
- A malformed config is rejected loudly (`config error: …`, exit `64`) instead of silently booting on defaults; `init` / `doctor` stay exempt so a broken file can be repaired.
- `LLAMASTASH_OFFLINE` accepts `1` / `0` / empty / unset, not just `true` / `false`.
- Usage errors exit `64` consistently — clap rejections and a bad `--render-size` no longer exit `2` / `71`.
- Orphan re-adoption matches llama.cpp's basename id (`b9245+`), and external-process discovery dedupes kernel threads into one `status.external` row.
- Launch health-probe timeout scales with weight size, so a large GGUF on slow disk doesn't trip the 120 s default before weights finish loading.
- `status` surfaces the daemon's error cause (e.g. health-probe timeout + last stderr) so users don't have to grep the launch log.
- `show --json` emits a `{error: {code, message}}` envelope on every failure path.
- Split-GGUF SIZE is the summed on-disk total across all shards (in `list`, `show`, TUI, and the VRAM-fit check), computed directly from shard paths so it self-corrects across upgrades.
- HF pull file-picker now scrolls to keep the cursor in view.

### Infrastructure

- `make snapshot` warns when `HF_TOKEN` is unset and records a `regen_environment` manifest — surfacing the usual cause of local-vs-CI snapshot drift (anonymous-tier HF rate limits).
- Benchmark snapshot releases publish with `--prerelease` so they don't headline the Releases page; asset URLs unchanged.

## [0.0.1] — 2026-05-28

First publicly-installable release. A single `llamastash` binary acts as TUI, CLI, and on-demand daemon for running local LLMs via [llama.cpp](https://github.com/ggml-org/llama.cpp). Distributed via Cargo, a Homebrew tap, and a GitHub-hosted install script, with a marketing site at [llamastash.dev](https://llamastash.dev).

### Zero-to-chat in one command

- `llamastash init` — interactive first-run wizard that detects hardware (NVIDIA / AMD-ROCm / Apple Metal / Vulkan / CPU), installs the right `llama-server` variant, picks a starter GGUF tuned to your VRAM, downloads it, writes a tuned `config.yaml`, and smoke-launches. `--recommended` / `--only` / `--skip` / `--json` / `--offline` flags make it agent-friendly.
- `llamastash doctor` — read-only health check with typed, agent-branchable findings and stable `fix_hint` pointers. Always exits `0`.
- Hardware-aware model recommender with a VRAM-fit filter plus composite ranking (benchmark × tok/s × params × recency), over a daily-CI-refreshed snapshot.

### Discovers what you already have

- Auto-scans HuggingFace, Ollama, and LM Studio caches plus user-configured paths; live filesystem watching surfaces new GGUFs without a restart.
- Rich GGUF intelligence — header parser surfacing architecture, parameter count, quantization, native context, chat template, and reasoning hints. KV-cache-aware memory estimates that account for chosen context length.
- Smart deduplication — symlinks collapse to their target, split GGUFs unify, Ollama content-addressed blobs surface under their human-readable name.

### Launches anything, supervises everything

- Daemon-on-demand over a `0600` Unix socket with peercred auth. First client auto-spawns; running models survive TUI close via three-factor orphan re-adoption (PID alive + port listening + `/v1/models` path match).
- Multi-model concurrency — each launch gets its own port (auto-allocated from a configurable range) and a `Launching → Loading → Ready → Stopping → Stopped` state machine with `/health` probing.
- Auto-fit context when `ctx` is unset — computes the largest window that fits current free VRAM or RAM from GGUF metadata and live host metrics instead of collapsing to a tiny fallback.
- GPU-aware built-in arch-defaults table covering `llama*`, `qwen2*`, `qwen3*`, `mistral`, `mixtral`, `gemma*`, `phi*`, `deepseek*`, `granite`, `falcon`, `stablelm`, `command-r`, plus a `*` fallback. Fresh install gets sensible `n_gpu_layers` / `flash_attn` on every supported backend with zero YAML.
- Typed launch-knob editor with `(user)` / `(last used)` / `(arch default)` / `(model default)` / `(server default)` source chips. Layered resolver: `preset > last-params > yaml arch_defaults > built-in table > llama-server`.
- Named presets, favorites, and last-params recall persisted in `state.json`.
- Low idle overhead on always-on setups — the daemon avoids wasteful full-vendor GPU probing when nothing is running.

### A TUI that doesn't get in your way

- Keyboard-driven everywhere — vim-style `hjkl`, `/` filter, `f` favorite, `u`/`c`/`p` yank URL/curl/path, `t` cycle theme, `?` contextual help.
- Optional mouse focus + scroll (`mouse_focus: true` or `--mouse-focus`) for pane focus, tab switching, and wheel navigation, while keeping native text selection by default.
- Right pane is your smoke test — Logs / Chat / Embed / Rerank tabs hit the same OpenAI-compatible endpoints any external client would use.
- In-TUI HuggingFace browser (`d`) — three-stage Search → File picker → Confirm modal over `/api/models`. Search, sort, paginate, per-file fit `✓` / `⚠` / `✗`, sharded-set collapse, pinned download strip with `Ctrl+X` cancel and `Ctrl+D` delete-from-disk.
- Five built-in themes (Catppuccin Macchiato default + Latte, Gruvbox Dark, Solarized Dark, Monochrome) plus a `custom_theme` config block for user palettes.
- Every TUI action rebindable via a `keybindings:` config block with a kdash-style key-spec dialect. Destructive actions sit behind `Ctrl`; cross-pane navigation behind `Shift`. Unicode keycap glyphs in the help bar (`↹` / `⇥` / `⏎` / `⇧` / `⌃ ⌥ ⌘`).
- Accessible by default — status indicators dual-encoded with colour + glyph; a "terminal too small" placeholder below 40×10.
- Adaptive layout down to `60×20` — on narrow terminals the right pane becomes drill-in-only so the models list stays usable.
- Safer model browsing — `Enter` on a running row opens its live view instead of silently staging a duplicate launch.

### Fits your existing clients

- OpenAI-compatible loopback proxy enabled by default on `127.0.0.1:11435`, with `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, and `/v1/rerank` routed by model name.
- Auto-start plus launch coalescing behind one stable URL, so external tools can target LlamaStash without pre-warming each model by hand.
- Optional Ollama-compat mode answers the Ollama root handshake, exposes discovery endpoints (`/api/tags`, `/api/version`, `/api/ps`, `/api/show`), and prefers port `11434` for `OLLAMA_HOST`-aware clients.

### First-class CLI for agents and scripts

- Subcommands cover every TUI capability: `list`, `start`, `stop`, `status`, `logs`, `presets`, `favorites`, `last-params`, `daemon`, `init`, `doctor`, `pull`, `recommend`. Every read+mutation command supports `--json` as the agent contract.
- `llamastash daemon start` detaches by default and returns once the socket is ready; pass `--foreground` when a supervisor should own stdout/stderr.
- Documented exit codes per failure class (`66` ambiguous ref, `67` launch failure, `69` pull failure, `70` missing `llama-server`, `72`/`73`/`74` init phases). Pin numbers, not message text.
- Colored TTY output, byte-stable TSV when piped, `NO_COLOR` / `--no-colors` honored, `--json` byte-stable regardless.
- `llamastash pull <owner/repo[:filename]>` standalone HF fetch via `hf-hub` — honours `HF_TOKEN`, refuses world-readable token cache files, performs disk-space precheck before any bytes hit disk.
- `llamastash recommend` exposes the wizard's recommender on its own. Reproducible pulls via `--revision <SHA>`.

### Built to be safe to run

- Unix-socket peercred auth (`0600`) protects the daemon control plane; the only HTTP surface is a loopback-only local proxy. No auth tokens, no LAN binding.
- Hardened fetch substrate — HTTPS-only with host allowlist, redirect cap, body-size cap, IP-literal refusal. `--offline` / `LLAMASTASH_OFFLINE` short-circuits before any DNS.
- Archive-bomb defenses on installers — entry-count / total-size / compression-ratio caps; refuses hardlink, symlink, absolute-path, or `..` entries. SHA-256 verified before extract from the GitHub Releases asset's `digest` field.
- Atomic, mode-checked config + state writes — `0600` final mode, refuses symlinks and world-writable parents. Corrupt `state.json` quarantined to `state.json.broken-<ts>` rather than blocking daemon boot.
- Side-by-side daemons via `LLAMASTASH_STATE_DIR` / `LLAMASTASH_CONFIG_DIR` / `LLAMASTASH_CACHE_DIR` / `LLAMASTASH_SOCKET` overrides.

## How to read this file

Tagged releases land under their version heading; in-flight work accumulates under **Unreleased** until the next tag promotes it. LlamaStash is pre-1.0; the entire pre-release history is bundled under the first publishable tag, [0.0.1], rather than backfilled into a series of synthetic tags. The ledger starts there.
