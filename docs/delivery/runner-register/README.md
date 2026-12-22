# Desktop Runner in the Register design language

December 2026. Frontend only: `apps/desktop-runner/src/styles.css`, bundled fonts, one class name and the dev favicon. No Tauri, Rust, sidecar or Python change. Develop only.

Register is the direction chosen in the December design review and is shared with Hub. It was designed for one Hub screen, so the Runner's treatment here is derived from its tokens, not ported from a mock-up.

## What changed

- **Colour.** Cream ground, ink text, ultramarine for actions, progress and the current page. Token names are unchanged; values are new. Amber stays the warning colour. Errors are a crimson red, moved away from the old orange-red so it cannot be confused with the orange Hub uses for "yours". `--own` and `--focus` are added.
- **Type.** Bricolage Grotesque for the page heading and brand, Inter Tight for the interface, JetBrains Mono for logs. Six WOFF2 files (Latin and Latin Extended) are bundled by Vite from `src/fonts/`, with a `sources.json` of upstream URLs and SHA-256 digests. Their OFL licence texts are in `public/font-licenses/` and are copied into the packaged app. Nothing loads from the network.
- **Shell.** A 3px ink rule divides the sidebar from the page. Controls are 4px, panels 6px. The focus ring is 3px. `color-scheme` is declared in both themes, so native selects and scrollbars follow dark mode.

## Defects fixed in passing

| Defect | Fix |
|---|---|
| The Settings row for the machine name used the sidebar card's class and drew a box inside a box | The row has its own class, `machine-name-setting` |
| "Needs attention" drew an amber icon on the accent tint | The mark takes the amber ground |
| A blocked stage and a run waiting for the listener had no style | Blocked is amber; a waiting run's bar is neutral |
| The sidebar status dot was accent-coloured before the machine was connected | It is neutral for "Connect this machine" |
| The native storage meter was the browser's default green | It takes the accent. The markup sets no thresholds, so it is one colour at any fill |
| Two late `--faint` overrides patched contrast for the old palette | Removed; the new value passes on every ground |

## Second pass: small things on each screen

Styles only. No markup, copy or behaviour changed.

| Before | After |
| --- | --- |
| Tertiary actions ("Check a model offline", "View logs", "Update llama.cpp", "View model library", "Clear unkept downloads") were grey text, like a caption | They take the accent and underline on hover |
| A tertiary action that starts a row ("View model library", "Clear unkept downloads", "Update llama.cpp") sat one button-padding in from the text above it | Its label starts on the same edge as that text. One that follows a bordered button keeps a gap instead |
| In Settings, rows labelled with `<strong>` (Theme, Local endpoint, Logs & support, Updates, and the account row) were 14px bold beside 13px medium rows labelled with a heading | Every row label is 13px medium, with or without a description under it |
| The elapsed time shifted sideways as its digits changed, and figures did not line up | Equal-width digits for the run's progress line, result figures on Home and Activity, and the storage figures |
| The stylesheet carried rules for classes no markup uses: `.spin`, `.mark.amber`, `.mark.red`, `.pill.amber`, `.button-primary`, `.button-row`, `.desktop-sub`, `.cache-ownership`, `.discovered-model` | Removed. The `spin` animation stays; the hero mark uses it |

Checked the same way as the first pass, on the same nine Home states and four pages in both themes: 131 tests and the build, the capability test, the acceptance script, 0 axe violations, no console errors, no horizontal overflow. The screens and `browser-receipts.json` in this folder are from this pass.

## Third pass: a stopped run says where it stopped

Behaviour, not style, found while reviewing the screens above. The worker sends progress 100 with every failure and interruption, and the app read any progress of 90 or more as the Upload stage. A failed download showed Download to Benchmark as done and Upload blocked; an interrupted run showed Upload under a "Running" heading; a benchmark at 93% showed Upload before any upload began.

A run is now placed by, in order, what its phase states, the worker's own structured stage (`preflight.stage`), then the wording of the phase and check. Progress is never read as a stage. A stopped run ("Needs attention" or "Interrupted") is placed only by what its failure names, with an empty bar, and no stage is claimed when nothing names one. Stages before the current one are marked done only when the run's order proves it: a runtime check can fail in the readiness pass before anything is downloaded, so a run blocked at Check leaves Download unconfirmed, and the readiness pass itself names no stage. The two "needs attention" screens in this folder are from this pass: the fixture's failure carries only the text "The model could not load", so no stage is marked.

Checked with the fixture's event bridge in Chromium at 1000×700, replaying fourteen events as the worker serializes them plus two more failures; 134 tests, the build, the capability test and the acceptance script pass; axe reports no violations on the nine Home states and four pages in both themes.

## Fourth pass: every screen measured

Every state and page was measured at 1000×700, 1280×800 and 1600×1000 in both themes, with short and with long names, and with everything that starts folded opened. No sideways scroll, no cut-off text. Four small faults, now fixed:

| Before | After |
| --- | --- |
| The live log could be scrolled only with a mouse or trackpad | It takes keyboard focus and has a name |
| The model library called a file 2.6 GB where Storage called it 2.6 GiB, and small files 0.0 GB | One size function; the unit matches the arithmetic (1024s, like the download cap), and small files read in MiB |
| Activity's buttons started 6px to the right of the text above them | They start on the same edge |
| Switches were 22px high to click | 24px, drawn the same |

## First launch

| Before | Now |
| --- | --- |
| Home had an empty Recent results card before connecting | "How benchmarks work", three steps. Recent results returns once connected, and a machine that needs to reconnect never sees the steps |
| Pausing before connecting replaced Connect with "Resume new benchmarks" | Connect stays the main button, and the sentence says new jobs stay paused |
| Nothing said why Pause matters before connecting | One line under the switch. Runner can take a job as soon as it is connected |
| Downloads and other local files were in two Home cards | One "Models on this machine" list, with where each file is from |
| An empty library said so three times and offered Clear | It says so once. Clear shows only when a successful read lists a managed download that is not kept |
| A failed read looked like an empty library on Home | Home says some files could not be read |
| A saved connection that could not be read looked like a machine that was never connected | Home says it could not be read and offers Try again |
| A late answer about the connection or the downloads could replace a newer one | Only the last read counts, and none can undo a confirmed Keep, Delete or Clear |
| Two changes to the downloads at once could leave the page showing a file as kept when it was not | One change at a time, with Keep, Delete and Clear off meanwhile, and a fresh list after each |
| Files from other apps said "Last used unavailable" | Only downloads show when they were last used |

## What it keeps

Everything in the [redesign record](../runner-redesign/README.md): four pages, pause in the sidebar, every capability within two clicks of Home, recovery buttons only in the matching state, the copy rules, and the theme choices (system, light, dark).

## Evidence

Run at 1000×700 against the Vite dev server with the redesign's own fixture (`../runner-redesign/capture-after.cjs`). [`capture-register.cjs`](capture-register.cjs) wraps it, swapping its output folder, port, axe path and theme in memory so the earlier evidence is not overwritten. Its output is [`browser-receipts.json`](browser-receipts.json).

- `npm run check`: 131 tests pass and the production build emits the six font files.
- `test_desktop_runner_capabilities.py`: 7 pass. `scripts/run_product_acceptance.py --skip-commands`: pass.
- axe-core 4.14.1, WCAG 2 A and AA and 2.1 AA: **0 violations** in each of the nine Home states (first launch, ready, running, finished, failed, offline, low disk, needs Hugging Face token, paired idle) and on all four pages, in light and in dark. No console errors. No horizontal overflow.
- Token contrast by script: every text colour on every ground it sits on is at least 4.5:1 in both themes.
- The storage meter draws a full-height fill in Chromium and in WebKit (Playwright builds), measured from screenshots. Chromium drew it at half height until the meter's inner element became a flex box.
- The production build copies the three font licence texts to `dist/font-licenses/`.

Screens: [light, first launch](light-first-launch.png), [ready](light-ready.png), [running](light-running.png), [needs attention](light-failed.png), [Models](light-page-models.png), [Settings](light-page-settings.png); and the same six in dark ([first launch](dark-first-launch.png), [ready](dark-ready.png), [running](dark-running.png), [needs attention](dark-failed.png), [Models](dark-page-models.png), [Settings](dark-page-settings.png)).

## Not checked

- The packaged Tauri app on macOS, Windows or Linux. The checks above ran in Chromium against the dev server; only the meter was also checked in WebKit. WebKitGTK (Linux) was not checked.
- VoiceOver or any other screen reader.
- App icons in `src-tauri/icons`. They are unchanged and still use the earlier mark.

## Decisions

- **Token names stay.** Tests and scripts read the stylesheet; only values moved.
- **Cards stay boxed.** Register's own panels are ruled, not boxed. The Hub's Register pages kept boxed cards with the same radius, so the Runner matches them and no later pass converts these.
- **Orange is never a warning.** In Register, orange marks a comparison or the user's own setup. The Runner has neither yet, so `--own` is defined for parity with Hub and not used. The focus ring has the same colour through its own token, `--focus`.
