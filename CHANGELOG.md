# Changelog

Condensed release history for InferGrade Runner. Each entry lists the
user-visible changes; full evidence boundaries and validation details live in
the release PRs and tags. Versions without an entry shipped internal or
incremental changes only — see the git history.

## Unreleased

- **`capability-index run --one-queue`: two replies whose times are a hundredth of a millisecond apart no longer cost a benchmark its score.** Experimental. Each benchmark's part of the shared
  server's log is found by the length and the time of its replies. Where two replies of one length took 0.01 ms more and less than the time in one line of the log, that line could be taken for the
  wrong one of them and the other was left without its own. The benchmark then ended `incomplete` with `server_log_does_not_account_for_every_reply`, although the server had logged every reply, and
  ended so again when it was continued. Now every reply keeps a line wherever the lines can be shared out so. An ordinary run and a Hub job never took this path.

## 0.4.6 (contract 0.3.44)

- **Before updating**, let active runs finish and stop listening. Keep the original run folders for any work you need to resume.
  Existing v0.2 results keep their definition. New job options require a compatible Hub and a worker that explicitly offers them.
- **Privacy on upload.** Runner removes local folder names from model paths and job messages. The original files stay on your machine.
- **Signed download links.** When Runner falls back to curl, the address of the model file is no longer among curl's process arguments,
  where other users of the same machine could read a key in it.
- **Speed reports** identify the quantization type declared in the file header. The filename can differ.
- **Linux desktop.** Updated the two zbus dependencies used for notifications and single-instance handling.

- **A capability index job can change one setting.** Experimental. Its `settings` hold exactly one change: `{"thinking": "off"}`, or `{"reply_limit": TOKENS}`, one number for every benchmark that the job asks, in a tier whose benchmarks all have the same limit. Such a job must
  say how many questions are asked at once. A claim says in `options.settings` which reply limits each tier takes and which model files can be asked without thinking, so a Hub gives such a job only to a Runner
  that takes it. The report names the change, and the maker's other sampler where thinking off brings one. A report that does not show the change for every benchmark is not sent, and a job does not continue a run with
  another setting. A job without `settings` runs as before. By hand, `--reply-limit` now refuses a benchmark that is named twice, where the last one used to win.

- **A capability index job can say how its model file is asked to think**, for a file that Runner does not list. Experimental. The job's `reasoning` has `asked` (`on`, or the highest level), `levels`, all that the maker
  declares, and `source`, the page at a fixed commit that says so. It is how the reference run asks that file and no changed setting. Runner runs it as `--thinking-levels` and `--thinking-source` do by hand, goes on only in
  a folder of a run with the same instruction, and sends no report that shows another. For a listed file its own entry decides, and a job that says anything else is refused. A claim says `job_reasoning`, and in
  `job_reasoning_asks` the words that it takes. A Runner from before this refuses such a job. A job without `reasoning` runs as before.

- **capability-index-v0.2.1, for model files where InferGrade could not establish the maker's sampler settings.** Experimental. It is v0.2 with one rule more: such a file is asked with the settings that its own header names
  (`general.sampling.*`), and what the header does not name is switched off. Only a Hub job asks under it, and only a worker that fetches the models that jobs name offers it. Runner refuses a file that it lists, and one whose
  header does not name exactly the settings that the job quotes. The report says in `setup.settings_rule` where each setting is from, with the mark `file_settings`. Such a run is never a reference run, is not pooled with a run of
  v0.2 and is not compared with one. A file whose header names no usable settings is asked with the defaults of the pinned server, from a
  reviewed record (`runtime/llama_cpp_sampler_defaults.json`). Its job has `sampler.defaults`, the step, the build and the digest of the record, in the place of `sampler.source`, and a claim says in `default_settings` which it
  takes. So far only a Mac offers that: the record was held to no other server. Such a run has the mark `default_settings`. v0.2, its jobs and its runs
  are as before. A run under v0.2.1 is the first that uses the settings rule's module, to read the header.

- **Second files of three listed models for the capability index.** Nanbeige4.3 3B at Q8_0, Nemotron-Labs-Cascade-3 30B-A3B at Q8_0 and NemoChonk Nano 95B-A7B at UD-IQ2_XXS. Each comes from the repository and
  revision of the file that is listed already, and is asked with the same sampler and reasoning. Nothing changes for the 25 files listed before. Check fit before starting. Nanbeige's Q4_K_M was trained further for
  its quantization, so its two files differ in more than that.

- **An uploaded result no longer holds private values of `--backend-flags`.** A key, a folder, a file or an address in an option is replaced by `[redacted]`, and so is every option that Runner does not know.
  The result on disk keeps them as typed. A digest of the options is still sent, so that runs with other values are told apart. Results that were uploaded before are not changed.

- **`publish-run-config` refuses private values in `--backend-flags`.** A key, a folder, a file, an address or a name in an option was sent to the Hub with the config. Now nothing is sent, and the message names the options without their values.
  It also refuses `--artifact-cache-dir` and the `--llama-cpp-*-path` options, which name folders of this machine. Give those to `infergrade run`.
  A request passed to `publish_run_config` in Python is refused if it names an output folder.
  A model, a model file or a file name that holds a folder of this machine is refused too. Repositories, public addresses and plain file names are published as before.

- **`infergrade unpair --print-path` only prints where the pairing is saved.** Before, it also removed the pairing.

- **An index run weighs the time of one reply when it chooses how many questions to ask at once.** On a Mac it passes over numbers at which a reply of the full limit would probably not end within a request's
  time. That is an estimate from a short speed measurement, and a long reply can still run out of time. A measurement that fails is made once more, then the completed rounds decide, or it is one at a time: never the most that memory holds. `plan` warns about a `--slots` number that
  does not fit in memory, or that by the kept speeds may be too high for the time of one reply. On NVIDIA cards the number is chosen as before, and the report says that time was not checked.

- **An index report says when requests were cancelled near the request time limit.** The benchmark's remarks have their number, from the model server's own log. Where that log also shows that the same
  prompt was asked again, the remarks say so, and the score is not verified (`request_timeout_retry`). The score, its interval and every count stay as they are. Requests that seem to
  end because a run is stopped are left out, by a rule of thumb: the server ended within seconds of them. It cannot tell every stop.

- **An index run keeps how long its replies took** in `reply-speeds.json` in its folder: the longest, the most tokens and the slowest long reply, beside the measured speed for one. It is in no report and is not sent.

- **The contract bundle carries a settings rule and its test vectors** (contract 0.3.44). Experimental, and no run uses it. `settings_rule` v1 reads the sampler and the level of reasoning for a model file
  from what its maker publishes: `generation_config.json`, the file's own header and the chat templates, each as a document at a pinned commit. It contacts no host and renders no template. A source that says
  something wrong is invalid and ends the rule, and levels count only where the maker's template holds the effort selector to one set of words and the file's own header template says the same.
  `schemas/settings_rule/v1/` holds more than 400 cases with their documents. The bundle carries them, and one copy of the module itself, each with its SHA-256 in the contract manifest: the digest names the
  reviewed bytes and gives nobody leave to run them. No definition, no listed model and no stored result changes.

- **A capability index job can name a model that is split into several files.** Experimental. Such a job has a split manifest, `infergrade.split_manifest.v1`: each part by its link at one fixed revision, its SHA-256 and its
  size, in order, up to 32 of them, with one split manifest digest over all. Runner fetches each part as it fetches a single file, goes on where a download stopped, and starts no server until every part lies under its own
  name in the set's own folder and was checked there. A file with other data at a part's name is refused and left as it is. The report has the manifest without the links, in the place of a file's SHA-256. A claim says
  `split_models`, so a Hub gives such a job only to a Runner that takes it. A split file given by its path is still refused.

## 0.4.5

- **Before updating**, let active runs finish and stop listening. Keep the original folders for any runs you need to resume.
  The capability index stays at v0.2 and the Hub contract stays at 0.3.43.
- **Index jobs on paired machines.** The desktop app and `infergrade start` can now take index jobs when your Hub account has access.
  Use `--no-capability-index` with `infergrade start` for ordinary jobs only. A local `infergrade capability-index run` sends nothing to the Hub.
- **Report privacy.** Runner filters diagnostic text from failed automatic speed measurements and limits a Python override to its version
  or “not known” before sending an index report. This includes reports sent from older folders. Standard setting names and benchmark identifiers
  survive even when they match a local username. Updating leaves saved files and previous uploads unchanged.
- **Eight more files for the capability index.** Agent-Venus 35B-A3B, NemoChonk Nano 95B-A7B, OpenFrogNano 4B, MedGemma 2 26B-A4B and E4B,
  Apriel Agent 26B-A4B, S5-nano and a smaller quantization of Muse Glimmer 1.5 30B. Each entry includes a file digest and sampling settings.
  See `infergrade capability-index run --help`. Check fit before starting, particularly for NemoChonk.

- **Listening and model storage.** The listener alternates between queues, running one job at a time. It explains how results are shared,
  where models are kept and how code is run. The desktop app shows progress, disk space and any missing drive in Settings.
  The default model folder is `~/.cache/infergrade/capability-index`. Runner creates it when needed. A folder you choose with `--files` must
  already exist. The listener checks that the chosen folder is still available before fetching a model.
  `--once`, `--autopilot` and `--simulate` keep their previous behavior. The separate `infergrade experimental-worker` remains available.
- **Stopping safely.** If a program may still be running after cleanup, the listener pauses both queues. Check the processes before
  clearing the named hold with `--clear-hold <name>`. Stopping the listener from a terminal prints one line and exits with status 130.
  On macOS the app menu refuses Quit while Runner is listening or working. Stop listening first. On forced shutdown the app asks workers
  to stop and waits up to 20 seconds. A job may still need recovery if cleanup takes longer.

- **LiveCodeBench on Linux.** On Landlock ABI 1, including the original Ubuntu 22.04 kernel, moving the grader’s settings between
  folders can fail before grading. Runner now copies just that settings file when the kernel refuses the move. Sandbox restrictions remain
  in place. This path was tested with ABI 1 restrictions on a newer kernel. Native 5.15 validation is still pending.
  A trial saves the settings before the first LiveCodeBench question. If it fails, Runner explains why and keeps earlier benchmarks.
  The report records the Landlock ABI and any use of the compatibility mode. See [the sandbox guide](docs/sandbox.md).

- **Index versions.** The worker offers the released v0.2 definition by default. Use `--offer-draft` to add a named draft.
  For a manual run, `--index` still accepts the last candidate. The version history in `runtime/capability_index/index_history.json`
  distinguishes the original 0.1 benchmarks from v0.2 and lists candidates and drafts separately.
- **Linux server installation.** Run `install.sh` again to use the Python 3.12 bundled with Runner for the benchmark tools.
  The installer preserves the previous virtual environment. On Ubuntu 22.04 you can keep the system Python at 3.10.

## 0.4.4

- **Before updating**, finish any benchmark you need to continue with the same Runner and server. Keep the original folder
  for your records. Use a new folder for a new v0.2 run.
- **Model links and diagnostics.** Ordinary model downloads now strip credentials, queries and fragments from saved
  addresses and protect download errors that could repeat them. Use public links. Keep older reports made with private
  links out of uploads and sharing. Updating does not rewrite those files or remove earlier uploads.
- **Linux desktop.** Updated the D-Bus libraries used by notifications and single-instance handling.

- **Capability index v0.2 is the default of `capability-index` and of the experimental worker.** Its tiers are Standard (160 questions) and Complete (416), typed after
  `--tier-name`. A model is asked at the highest reasoning effort that its maker documents, and `--thinking off` is a way of asking of its own. Runs at different levels are never pooled, and replies that the
  limit cut off are counted beside every score. Every single-reply question is asked once with a reply limit of 32,768 tokens, on every machine, so runs of one model are one setup whatever the memory held that day and
  with or without `--one-queue`. A line that says `--tier standard` and names no index is refused with what to type. `--index capability-index-v1.0-candidate.16` asks the last
  candidate as before, and jobs that name it run as before. A worker offers both.
- **The capability index's llama.cpp build, b13714, has servers for Linux on x86_64,** with an NVIDIA card and without, beside the one for Apple Silicon. So a worker there offers the index. A machine for which the build has no server
  still offers none and says why.
- **An index report shows how its run was asked.** Its setup has the context of each benchmark, the types of the KV cache, the server build beside the one that Runner pins, where and how it sampled,
  the versions of the benchmark tools, and `overrides`, a list of everything that was set otherwise than the index says. It also says how long one question took: the time that half and that nine in ten stayed within.
  Whether a run was asked in one queue, by a given number at once, with one limit or as a batch is written for every new run, also where it was not.
  The report's format is `infergrade.capability_index_run.candidate_8`, so a Hub has to know that name before it takes such a report. Older run folders are read as before.
- **A level of reasoning counts as confirmed only by evidence.** The server has to render another prompt for another level that the model's maker documents. A failed or refused rendering, or a level
  that nobody documents, no longer counts. For a model with a switch, thinking on and off have to render two prompts, and every plain question is checked to have reached the model the selected way. The report names the kind of proof.
- **`plan` and the first lines of `run` name every setting that was given by hand,** with what the index would do, and say that the run then counts as other settings. How the model is asked to think, and what showed it, is said before the first
  question, for thinking off as for a level.
- **`plan` takes its time from a finished run of the same setup, and says whose it is.** A run in one queue counts with its whole time and tokens. For a batch it says whether the questions are others than the earlier batches', which runs count as
  batches of this setup and what keeps the others out, and the line that selects it again has the batch.
- **A model of which nobody declared the levels is confirmed to think** where its template renders another prompt with thinking off. It is asked at its template's default as before, and the report says which named level that default is rendered like, where the template shows it.
- **`--model-source` says where a local model file is from,** as the person's statement (`model.source.known_from`: `stated` or `fetched`). A setup has the measured size of the model file (`size_bytes`), and the notice before a report is sent says that InferGrade may ask Hugging Face about it.
- **The address of a model file no longer reaches a report through the file's name.** For a model file in JSON with a `url` and no `file`, the name was taken from the whole address, so a query with a key in it (a signed or token link) stood in the run folder, in the
  report and in what `deliver` sends. Now the name is the path's alone, an address with a user name or password is refused, and `report` leaves out what an earlier version wrote. `deliver` sends a run that an earlier version began without its model's
  file name and label (`withheld`), because such a name can look like any other. Runs of a listed file keep theirs.
- **`pool` no longer mixes setups where the runs asked different benchmarks.** It checked the setup only within each benchmark, so a run of one benchmark with thinking on and a run of the others with thinking off, or on another server, came out as
  one index "of one setup". Now all runs have to agree on the whole setup first, the definition that they were asked under included, and a score whose sampling is not known is in no pool. The largest set that does is pooled, whatever the order of the names, and two sets of one size are refused.
- **`pool` refuses to call one run a pool.** Where no two of the named runs are of one setup it says so with the reasons, prints no index and ends with exit code 2. Where some are left out, that comes first. A setting that differs is named with
  both of its values, also inside the request settings.
- **An index report says which questions passed,** as `passed_by_question`: one character for each question of a benchmark, in the order of its panel. Two reports can then be paired question by question without their run folders, and `compare` takes
  such report files too. It holds no question, reply or id, is not shown, and the notice before a report is sent says that it goes along.
- **Thinking off names the sampler that comes with it.** Where a model's maker gives other settings for answering without thinking, they were used and not mentioned. `plan`, `run` and the report now print both samplers. The report's JSON has the
  second one under the override that it follows from (`follows`). `compare` names every sampler setting in which two runs differ, and for two runs of one file also their context, KV cache, server build and seed.
- **No run is called "thinking off" that a model's template asks at a level.** Off has to render another prompt than thinking on and than every documented level. Otherwise the run is refused with what the template does.
- **The worker starts no index run that the memory estimate has no room for,** not even with one question at a time. The job fails with `memory estimate exceeded available budget, run not attempted`, and
  has no score. A run by hand still starts, with a warning, and its report says so. The memory is looked at before every later start too: a job that has no room for its next benchmark stops there, goes back
  to the queue with what it has, and continues. A number at once that a job names is never lowered. One that the run chose by itself is held against the free memory again when its server is about to start,
  also after the measurement that chose it: a run that has not asked yet begins with as many as fit then, and its report says so. Once it has asked, it keeps that number. Where a Mac's free memory or the model's own figure cannot be read, the worker starts nothing and says that.
- **Thirteen more files are listed for the capability index,** ten recent models of which three have a smaller file for a machine with less memory. Each has its digest, its maker's sampler and its levels of reasoning.
  Minico M2.1, LLM-jp 4.2, Muse Glimmer 1.5 and both files of Flint 1.1 cannot be asked without thinking, and `--thinking off` is refused for them before anything is prepared, whatever name or path the file is given by.
- **An index report no longer says `publishable`.** It was false in every report and read as if a delivered run stayed private, which the notice before sending says it does not.
- **An index report counts as never answered only replies that hold no answer.** One that the limit cut off in the middle of its answer was among them, though it is graded as it stands. No score, interval or
  comparison used that count. The report also says whether the number at once was measured by this run or kept from before it, and when.
- **`capability-index plan` says what holds on this machine.** Its hours are at a speed and it says whose, this model's own on this machine where a run beside it measured it, and they are no longer called the most.
  It names the number at once that `run` would take from a kept measurement, and only the downloads that are still missing (`--files` as for `run`).
- **Check visibility before sending a result.** When the Hub's public index is enabled, eligible new v0.2 jobs and
  deliveries are public by default. Earlier private jobs stay private unless the owner publishes them.
  `capability-index deliver` asks for confirmation (`--yes` for scripts). An experimental worker sends completed
  index results automatically. Running a local benchmark by hand does not deliver it.
- **Capability index on Apple Silicon.** A run now asks as many questions at once as the Mac's free memory holds, at most
  16, where it asked one at a time. It counts only memory that no program needs, keeps an eighth of the Mac's memory
  (at least 2 GiB) for everything else, and says in the report what decided the number. `--slots` still sets it by hand.
  Below that the Runner chooses by a short measurement of its own on this machine, model file and server build, because one more
  question at once can make a server slower. It takes a minute or two, is kept, and is made again when one of those changes or with
  `--measure-again`. `capability-index measure-at-once` makes it by hand. To continue a Mac run that an earlier version began
  without `--slots`, add `--slots 1`.
- **`capability-index run --one-queue`, experimental and off by default.** The benchmarks that take several questions at once
  share one model server and are asked in one queue, each question once with the tier's last reply limit. The server then
  stays busy until the last question of the run, where it used to run dry at the end of every benchmark. Such a run has a speed
  for all of its benchmarks together and none for each, and is not pooled or paired with an ordinary one.
  See [questions at once](docs/capability-index.md#questions-at-once-and-memory).

## 0.4.3 (contract 0.3.43)

- **Update the desktop app before reconnecting.** The fix ships with the app. Updating your system Python leaves the bundled copy unchanged.
- **Check for unfinished capability index runs before updating.** An interrupted benchmark cannot resume across this update.
  Keep the original results folder and restart any unfinished benchmark in a new folder after updating.
- **The desktop worker’s default trust list now excludes three withdrawn certificate authorities.** The previous bundle included
  `emSign ECC Root CA - G3`. Compromised intermediate keys could have let an attacker on the network path impersonate a service
  and read tokens sent to it ([security advisory](https://github.com/certifi/python-certifi/security/advisories/GHSA-6q48-6c7w-9gw2)).
  The app bundles Python 3.12.16 and the October 2026 trust list. If you set `SSL_CERT_FILE`, review your custom list separately.
  The build checks for withdrawn roots and the release check fails when the pinned Python is older than 60 days.

## 0.4.2 (contract 0.3.43)

- **Reconnect once after updating the desktop app.** Choose Reconnect and pair with your Hub again. Older desktop credentials do not identify their Hub and runner, so the app leaves them unused until you pair again.

- **Capability index jobs from a Hub.** A job can ask one batch of the quick tier, say how many questions are asked at once,
  and name its model itself: a built-in one, or a GGUF file on Hugging Face at a fixed revision with its SHA-256.
  `infergrade experimental-worker --capability-index --files DIR` runs such jobs without a setup file and tells the Hub
  which options, built-in models, memory and free disk the machine has. Jobs without the new fields run as before.
  See [the experimental worker](docs/hub-jobs.md#experimental-jobs).
- **Send a finished capability index run to the Hub.** `infergrade capability-index deliver --output <run folder>` sends the
  report of a run made by hand to the paired Hub, without local folders or your user name. Delivering it twice keeps it once.
  The Hub must support it. See [the guide](docs/capability-index.md#send-a-run-to-the-hub).
- Experimental worker: **a job that may have left a program of the model's running fails and puts the machine on hold.** It went back to the queue before,
  and the next worker continued it. No worker takes a job until a person ends the hold with `experimental-worker --clear-hold`. See `docs/hub-jobs.md#experimental-jobs`.
- Experimental worker: **it says what it does.** It names its Hub and what it offers when it starts, each job when it is taken and when it ends, and
  that it waits, at most every five minutes. For a capability index job it also tells the Hub how many questions of which benchmark are answered.
- **Downloads of the capability index stay within their size and write over nothing.** A fetched model or server never takes more bytes than its pin or the job says, a continued download
  takes only the part it asked for, and a file with the same name and other content is left alone, also one that appears at the last moment and on disks without hard links such as exFAT. A download of a built-in model that an earlier version left unfinished begins again.
- **A reason that names something of your machine is not sent.** In the report of a capability index job and in one sent by `deliver`, a sentence of another program that holds a path, your user
  name or the machine's name is replaced whole by fixed words. Before, a path with a space in it could be sent in part, and a user name such as `quick` changed the report's tier.
- **A job for a built-in model names its file.** It holds the model's SHA-256 beside the name, and a Runner whose built-in model of that name is another file refuses it before anything
  is fetched. The worker tells the Hub so with `builtin_identity`. A job with the name alone is still taken.
- A capability index report says **when a benchmark broke off because the model's server ran out of graphics memory**, where the server's own log shows it. It said only `harness_failed` before.
- Experimental worker: **the claim says how much memory a model can be loaded into** (`model_memory_bytes`), so that a Hub can warn before a model is queued that cannot fit,
  and **which chip, cards and system the machine has** (`machine`), as a report names them, so that a Hub can estimate times from machines of the same kind.
- A capability index report's `setup.machine` has the machine's main memory (`memory_bytes`). Reports without it are read as before.
- Experimental worker: **a job says what it does before its first question**: that it prepares, or how much of the model or the server is fetched.
- Experimental worker: **progress says which asking it is** when a benchmark asks again what was cut off, with the reply limit of this asking and the one before.
- The capability index report's **REPLY LIMIT note names the limit that its count is about.** Where a benchmark was asked with several reply limits, the note gave the replies cut off at the
  last limit with the first limit's number. Scores and counts are as they were.
- **The pairing's token stays with its Hub.** Runner sends it only to the scheme, host and port that it was paired with. With another `--api-url`, `start`, `worker`,
  `experimental-worker`, `capability-index deliver` and the other commands that ask a Hub stop with one sentence before they send anything. A different token given in
  `INFERGRADE_HUB_TOKEN` goes where you point it. No token follows a redirect, and pairing with a Hub sends it no token of an earlier pairing.
- **Desktop app: the pairing's token stays with its Hub.** The app sends it only to the scheme, host and port that it was paired with.
  The connection check, the check of an assigned run and its retry took the address from the window and did not compare it. With another
  address they now stop with one sentence before anything is sent. No request with a token follows a redirect, also in the Rust command line.
  The app now keeps its token, its Hub and its runner together in the system's credential store.
- **The desktop app and the command line can be paired side by side.** `infergrade pair` no longer changes which runner the app is, and pairing or disconnecting the app no longer
  removes the command line's pairing. `INFERGRADE_HUB_TOKEN` goes before a saved pairing in `start` and `worker` too, as in every other command.
- When the Hub refuses a token as revoked or expired, `start`, `worker` and `run-job` remove the saved pairing only if it holds that same token at that moment. A pairing saved
  meanwhile, or beside a token given with `--api-token` or in the environment, stays.
## 0.4.1 (contract 0.3.43)

- **Mac Capability Index.** Fixes the “different Team IDs” error that prevented benchmark tools from loading
  compiled packages in the signed 0.4.0 app. Runner now signs only the Python executables in a private copy
  of its runtime with an ad hoc signature. The installed app keeps its Developer ID signature.
  Leave your existing cache in place. Runner rebuilds affected environments on first use and may need to download data again.
- **Incomplete runs.** When a benchmark stops before its first reply, the HTML report explains why there is
  no score. If the page cannot be drawn, Runner keeps the text and JSON reports and continues the run.

## 0.4.0 (contract 0.3.43)

- Use the [capability index](docs/capability-index.md#run-it)
  from the Runner command line to plan a run, resume it, inspect a report, or
  compare runs. Start with `infergrade capability-index describe`. This release
  uses candidate.16. Earlier candidate entries below describe its development.
- Reconnect from Home, follow a running benchmark across a reload, and see
  what to do after a failure.
- Agent tasks that need Unix sockets require Linux or macOS. Other Runner
  commands can start on Windows without Unix sockets.

### Detailed changes

- On macOS, Runner checks for processes left by LiveCodeBench programs and tries to stop
  them using their process identity. A detected leftover costs that problem its grade.
  If cleanup is uncertain, Runner stops the run or batch with exit code 3 and saves a
  partial report. Check that the affected processes have ended before resuming. See
  [cleanup and its limits](docs/sandbox.md#what-a-program-leaves-running-on-macos).
- Experimental, capability index: **SIGTERM and Ctrl-C end a run, however the benchmark in progress ended.** A signal that also
  ended the harness, or that came while a benchmark was made ready, was lost before and the run went on. The same command continues.
- Experimental, benchmark lane: **code that a model wrote runs only in a sandbox.** LiveCodeBench's
  `"model_code": "runs_on_this_machine"` and `rescore --model-code-on-this-machine` are gone. A request that names the
  value is refused before anything starts, and a folder made that way is neither continued nor regraded. It stays as it is.
  - A stopped SciCode run is continued only if its saved log names Runner's own closed container. Inspect takes the
    container from that log.
  - `prepare` tries a download five times over about a minute where the server is busy (429, 500, 502, 503, 504) or the connection
    broke, and waits up to 60 seconds where it says `Retry-After`. A run says before it asks anything which benchmarks it goes without.
- Experimental, capability index: a run that asked again what ran out, and whose record does not say with which reply limits (no list, or one that does not begin at its first limit, rise and end at its ceiling), keeps its own score and is matched with no other run in `pool` or `compare`, also when named first. Its row's `reply_limits_asked` is null. A server given by `--server-binary` is pooled only where both its digests are SHA-256 strings.
- Experimental, capability index: **`capability-index-v1.0-candidate.16`: runs are matched by every reply limit they were asked
  with, in order.** One asked once with 32,768 tokens and one asked with 8,192 and then 32,768 are no longer pooled, and `compare`
  names no winner between them on that benchmark. It still shows every run and compares what matches. It asks and counts what `candidate.15` does.
  - `pool` tells servers given by `--server-binary` apart by the digests of the file and the libraries beside it. Two different
    ones were pooled before. A run whose records lack the digests, or name two servers, is left out with the reason.
- Experimental, capability index: **`capability-index-v1.0-candidate.15`: tau2 retail is asked with the harness's own default
  for earlier reasoning,** which sends all of it back, for every model. Runner passes no `--reasoning-history` and no longer reads
  the chat template for it. Our `none` had caused a fault on one model: 60 of 635 replies of one or two tokens, and 0 of 526 without
  it (33.3% and 47.2%). A tau2 retail run begun by an earlier version cannot be continued.
- Experimental, capability index: **`capability-index-v1.0-candidate.14`: tau2 retail sends a model its own earlier reasoning
  back where the model's chat template keeps it,** as the server says. Without it, one such model gave 187 of 303 garbled replies in
  mid-conversation. Three failing requests, sent again five times each with it, gave no garbled or empty reply. Reports have `reasoning_history`. Two runs of one model
  file, with and without, are not pooled. SciCode still sends none, because its context would not hold it.
  - An index run fetches only the data of the benchmarks that it asks. It fetched every benchmark's before, so a busy server
    for BFCL's files ended runs that ask no BFCL. A benchmark whose data cannot be had is left out and named, the others are
    asked, and a run with nothing left to ask ends before it fetches a server and a model.
  - `public-benchmark prepare` still fetches everything. The tools and files that it got stay when one file cannot be had, and
    the next call fetches what is missing. The installation of the tools and Git's copy of the task files are tried again too.
- Experimental, capability index: **`compare` always shows every run's index, and gives a difference for each pair that
  matches.** One model that was asked otherwise no longer empties the table. With three or more runs each cause is one line.
  - `capability-index-v1.0-candidate.13`: a run asked once with 32,768 tokens and one asked with 8,192 and then 32,768 are
    pooled and compared, because every reply could run to the same last limit. That this makes little difference is a
    judgement, not measured yet. A row has `reply_limits_count_as` beside `reply_limits_asked`.
  - `compare` ends with 0 whenever it printed the table. It was 2 where nothing was shared.
- Experimental, capability index: **`capability-index-v1.0-candidate.12`: the standard and full tiers ask as many at once
  as the cards hold,** at most 16, and sample on the card for a plain sampler, as the quick tier does.
  - The first standard run took 51 minutes for 100 GPQA Diamond questions at the first limit, with the card 26% busy.
  - Questions, reply limits and scoring are the same. Runs of `candidate.11` are pooled and compared with it.
- Experimental, capability index: **`plan` gives the time as a range from whole runs that were measured,** such as 45 to
  120 minutes for a 4B model on one RTX 4090, where the run took 81. Where no such run was measured it says so.
  - The table of the most a tier can write now says that it is a ceiling, and the explanations are a line each.
- Experimental, capability index: **`capability-index-v1.0-candidate.11`: runs are pooled and compared only where their
  sampling counts as the same,** and with the same scoring version and kind of sandbox. What is asked and counted is the same.
  - The card counts as the processor for a plain sampler. With a top-k or a penalty it is a kind of its own.
  - Another place of sampling and another number at once are named and leave nothing out.
  - `pool` refuses folders of two model files, and keeps a batch out whose regrade gave other grades.
  - A regrade that once gave other grades keeps a score from being verified, also when a later one matches.
  - A report says which definition its run was asked under. A comparison names each side's report by its digest.
  - A benchmark's folder is removed and begun again only where its records prove that nothing was asked.
- Experimental, capability index: **`capability-index-v1.0-candidate.10`: a quick run samples on the graphics card only
  for a model with a plain sampler:** top-k off and no penalty, mirostat or XTC. Others sample on the processor again.
  - LFM3 1.7B, with a top-k and a repeat penalty, had a quick index of 59.2, 60.9 and 57.4 on the processor and 65.6,
    67.2 and 64.4 on the card. Why is not tested.
  - The setup and each row say so: `the_models_sampler_has_top_k_or_a_penalty`.
- Experimental, capability index: **`capability-index-v1.0-candidate.9`: a quick run samples on the graphics card,**
  on NVIDIA, where `llama-server` can (`--backend-sampling`). The sampler settings are the same.
  - On one RTX 4090 with a 4B model and short replies: 916 tokens a second at 16 at once, where it was 532. The quick
    tier is estimated at about 78 minutes, where `candidate.8` took 105. No whole run has measured it.
  - Each row says where it ran and why (`sampling`). It is no part of a setup: such runs are pooled and compared.
  - A server that cannot do it samples on the processor, and the run keeps its score.
  - The benchmark lane takes `server.sampling_on_card`.
- Experimental, capability index: a run's report records every sampler setting that was sent
  (`setup.model.sampler_sent`), beside what the model card says. What is sent does not change.
- Experimental, capability index: **`capability-index-v1.0-candidate.8`: a quick run in about 70 minutes,** worked out for
  a 4B model on one RTX 4090 and not measured.
  - **As many at once as the cards hold.** The quick tier reads what the model takes from its server's log and what is
    free from `nvidia-smi`, and asks up to 16 at once, where it asked 4. Each row says how many and why
    (`at_once_chosen`). `--slots` still sets the number, now up to 16.
  - **LiveCodeBench is asked several at once,** and once with 32,768 tokens where the cards hold it, like the others; where not,
    its re-asks are several at once too. Its programs are tested as before: after the last reply, one at a time,
    each in its own sandbox. `concurrency` on the open machine is still refused.
  - **The quick tier no longer asks tau2 retail,** which it only showed. The quick index is the same number.
  - `compare` says "not asked" for a benchmark that a run did not ask, where it said "no score".
  - A quick LiveCodeBench run is not pooled or compared with one of `candidate.7` where it was asked once with 32,768
    tokens. Start a new folder.
- Experimental, capability index: **`capability-index-v1.0-candidate.7`: each tier lists its reply limits, and the
  quick tier is hours shorter.** It counts and asks what `candidate.6` did. The first real run of `candidate.6`
  spent about three hours on the quick tier's 50 GPQA Diamond questions with one 4B model on one RTX 4090.
  - **Fewer limits.** Quick asks with 8,192 tokens and then 32,768, and stops. Standard asks 8,192, 32,768 and
    65,536. Full keeps every doubling. The lists are data, `reply_limits.by_tier` in the definition. A reply that
    never ends is written at 40,960 tokens in the quick tier, where it was 122,880.
  - **A re-ask is asked several at once,** as many as the cards hold with its larger context: from what the first
    server logged about its memory and what `nvidia-smi` has free, and one fewer each time the server cannot load.
    Each limit's row says how many (`escalation.rungs[].at_once`). `--slots 1` asks one at a time on every limit and
    continues the reply, as before.
  - **Once with the last limit, where the cards hold it.** A quick run on NVIDIA cards that asks several at once
    first tries every question once with 32,768 tokens. If the server loads, nothing is asked again. If not, it asks
    with both limits. A row says which (`reply_limits_asked`).
  - **Runs asked with other limits are kept apart:** `compare` leaves that benchmark out of their differences,
    `pool` does not pool them, `--batch next` does not count one as a batch of the other's setup, and a folder is
    not continued with other limits. So a quick and a standard run of `candidate.7` are no longer one setup, and
    neither is one with a run of `candidate.6`.
  - **`plan` prints the most each tier can write,** every reply running to its limit on every limit, in tokens and
    hours, and what the earlier runs of the model beside the run's folder wrote. `plan` takes `--output`.
  - The lane's request can list its limits: `"escalation": {"ceiling_tokens": 32768, "limits": [8192, 32768]}`.
  - Folders of `candidate.3` to `candidate.6` are still read. A worker offers `candidate.7`.
- Experimental, capability index: **`capability-index-v1.0-candidate.6`, whose tiers are numbers of batches.**
  The index run follows it, and its report's format is `infergrade.capability_index_run.candidate_7`.
  - **What is counted.** Reasoning and knowledge: GPQA Diamond and, again, MMLU-Pro. Context and instructions:
    IFBench alone; OpenAI's MRCR is shown in the standard and full tiers and no longer counted, because no recent
    release cites it as an evaluation. Coding: LiveCodeBench v6. Tool use: tau2 retail from 36 conversations on, so
    the quick tier asks 12 and shows them. AutomationBench and both BFCL panels run on request.
  - **Only a quick index is an estimate,** for want of tool use. The report names what is missing.
  - **The extension.** Terminal-Bench 2.1 and 4.1 are no part of the index. `--extension BENCHMARK:TASKS` asks for
    one (`--terminal-bench` still asks for 2.1), on Linux with Docker, and each is reported as its tasks passed with
    an interval, in a block of its own. `compare` sets two runs' extensions side by side task by task.
  - **Batches.** `run --batch next` asks the next stretch of each benchmark for a setup and, after the last one,
    begins again with the next seed. `pool` reports the runs of one setup together, each question counted once, by
    each benchmark's scoring version where the lane records one. Every benchmark with batches has its panels:
    GPQA Diamond, MMLU-Pro (drawn within its subjects), IFBench, LiveCodeBench v6, tau2 retail and OpenAI MRCR.
  - **Reply limits escalate** for the benchmarks of one reply and for LiveCodeBench: 8,192 tokens first, and a
    reply that ran out is asked again, from its first token, with twice as many, up to 65,536. With several at once
    on the first limit a reply to a re-ask is another draw, with `--slots 1` it continues the reply that ran out, and
    each row says which. `--reply-limit` asks with one fixed limit. `scripts/reply_budget.py` takes the lane's own
    limits as its default ladder for such a benchmark.
  - **The report says first what matters most.** Its first line says that this is measured on this model file on
    this machine. The index stands with its interval, the number of its questions and at most two caveats, and the
    rest is under "Read before using a score". Each row begins with the share of replies that reached an answer.
  - **The count of model cards** in the definition is the one `scripts/benchmark_citations.py` made of 112
    releases, with one correction that the definition names.
  - Folders of `candidate.3` to `candidate.5` are still read by `report`, `compare` and `pool`, by today's
    definition. A worker offers `candidate.6` and the report format `candidate_7`.
- Experimental, `public-benchmark` lane: **a score is held back only where the number itself is wrong.** What
  used to cost a run or a comparison its result is now a caveat beside it, as a named field and in words.
  - **A few items without a grade no longer cost a run its score.** Each counts as not right, as a reply cut off
    before its answer does. At most one item in twenty, one on a panel of fewer than twenty, and never more than
    half the width of the score's own 95% interval. `summary.without_a_grade` says how many, of which kind, and
    what the scores would be if all had been right, and the report's `caveats` says it in a sentence. More than
    that leaves no score, by name (`too_many_items_without_a_grade`, with `no_score` in words): a grader that
    graded nothing is no 0%. An item recorded twice still leaves none. SciCode still needs every problem graded.
  - **LiveCodeBench in a sandbox follows the same rule.** A problem that its own sandbox could not grade, for one
    because its program left a process running, counts as not right and is named with the reason. If no program at
    all could be tested, there is no score. A regrade that cannot grade a problem this time says so
    (`could_not_run`) and does not call it another grade.
  - **The capability index says beside every LiveCodeBench score what its grades are not protected against,** once,
    in the text report, the page and the JSON (`grade_integrity` and the caveat `grades_not_protected`, in
    `candidate_6`). It changes neither whether the score is counted nor whether it is verified.
  - **`rescore` says which kind of failure it was.** It raises `RescoreError` with `kind`
    `report_contradicts_its_saved_files`, where the number is in doubt, or `could_not_run`, where nothing is known
    against it: no prepared harness, out of time, a run of another Runner version. It leaves both in the run's
    folder as `rescore-failed.json` for commands that ask no harness.
  - **`compare` and `scripts/setup_effects.py`** take a run whose regrade is missing or could not run, and name
    it in `caveats`. Over 10% of replies cut off withhold a result only if counting them as lost or as won
    changes it, and then the report says what each way gives. Many empty replies, thinking that was switched off
    and is there, and thinking that was switched on and is not, are caveats. Still refused: a regrade that gave
    other grades, a server that Runner did not start, runs that differ in more than the setup. Code that calls
    `public_harness_compare.compare` without `with_caveats` keeps the earlier rules.
  - **AutomationBench:** a task that the context ended keeps the benchmark's own grade, with a caveat. Tasks
    without a usable grade fall under the rule above. A server that kept failing still leaves no score, and the
    same command now continues from that task. A run stops asking once it cannot have a score.
  - **AutomationBench, fixed:** the server's log could give a generation to the wrong task and still pass its
    own check, so it is now read by the lengths of the requests too, and says nothing where two readings fit.
    `request_timeout_seconds` reaches the benchmark's client, which gave up after 600 seconds whatever the
    request said. A reply of the model's that held words such as "context length" could pass for a server's
    refusal. One saved state that cannot be loaded again no longer makes a whole run impossible to regrade.
    A run that was stopped inside a task and continued is no longer refused by the reader of index components.
  - **This changes `lane_sha256`,** the digest of the lane's code in every run's identity. Runs made before
    cannot be continued or compared with runs made after. Finish and compare earlier runs with the Runner
    version that made them.
  See `runtime/public_harness/README.md`, `docs/comparing-setups.md#a-ladder-of-quantizations` and `runtime/public_harness/automation_bench/README.md`.
- tau2-bench retail holds a score back only when the number would be wrong. A conversation that grew longer
  than the model's context, or the customer model's, now counts as not passed and the run keeps its score,
  where it used to end the run without one. So does a conversation that came to nothing that can be trusted,
  while such conversations are at most one in twenty, or one on a smaller panel. The report counts them beside the score, by side and by
  name, and gives the score if all of them had passed (`summary.conversations.counted_as_not_passed`). A run
  that ended because a server kept failing on one reply can now be continued with `--resume`: Inspect runs
  that conversation again. The lane's code changed, and a run's identity covers it, so finish and compare
  earlier `public-benchmark` runs with the Runner version that made them. See `runtime/public_harness/tau2_retail/README.md`.
- Experimental: LiveCodeBench in the `public-benchmark` lane, as three nested panels of 30, 90 and 168 of the
  175 contest problems that release 6 added, asked and graded by the pinned EvalScope with its port of the
  benchmark's own test runner. That runner executes the programs a model writes, so a request has to say
  where: `"model_code": "runs_in_a_sandbox"` tests each problem's program in a sandbox of its own, without
  network and with one folder to write in: macOS's own sandbox, Linux's own where the machine allows it
  (Ubuntu 22.04 as shipped does), and otherwise a container that `prepare --livecodebench` builds with Docker.
  A program then finds nothing of another problem. It can still pass its own problem without solving it,
  because the benchmark's runner executes it beside the expected outputs, so every report says in
  `grade_integrity` what its grades are not protected against, and that they are no trusted public score.
  `"model_code": "runs_on_this_machine"` tests them as your user, behind the benchmark's own guard only, which
  is no sandbox, and a regrade of such a run needs `rescore --model-code-on-this-machine`. Without the field
  the panels are refused. See `runtime/public_harness/livecodebench.md`. A LiveCodeBench run made before each problem had a sandbox
  of its own cannot be continued or regraded. Finish and compare
  earlier runs of any panel with the Runner version that made them, because a run's identity covers the
  lane's code.
- Experimental: `scripts/capability_index.py run --model … --tier quick|standard|full`
  asks one model file IFBench, MMLU-Pro, BBEH mini, MRCR, SciCode and BFCL single-turn with the pinned public
  harnesses and writes one report with an index number, each score's interval, cut-off replies and time. Panels of
  single questions can be asked several at once. BFCL single-turn is shown beside the index and not counted, as
  it does not tell small and large models apart. An index that lacks a category is marked `*` as an estimate, with
  what was not measured and why, and the report page draws the benchmarks as a spider chart. See
  `docs/capability-index.md`.
- Experimental: the capability index run is part of the installed Runner as `infergrade capability-index
  plan|run|report|compare|describe`, with the script's options. A Runner installed on Linux with
  `scripts/install.sh` has the files the run reads, and the desktop app's bundle list now names them; no desktop
  release with them has been built yet. A copy without the files says so and runs nothing. A report from an
  installed Runner names its version, such as `v0.3.75`, where a checkout names its commit. The experimental
  worker can therefore run a `capability-index` job without a checkout, and each time it asks the Hub for work it
  says which index and tiers it runs, which setups allow the index, with the sampler a setup names, and the format
  of the report it would send, so that a Hub can keep a job that would fail on that machine. See `docs/capability-index.md` and
  `docs/hub-jobs.md#experimental-jobs`.
- Experimental: the capability index run's definition `candidate.4` counts tool use, with tau2-bench retail
  conversations in which a fixed small model on the processor plays the customer. Its quick tier asks 23 BBEH
  questions in place of 46, MMLU-Pro's floor is named for each panel, and reports carry the format name
  `infergrade.capability_index_run.candidate_2`.
- Experimental: the public benchmark lane can ask GPQA Diamond, with the pinned inspect-evals task: all 198
  questions, or the first 50 or 100 of one fixed order (`gpqa-diamond-198-v1`, `-100-v1`, `-50-v1`). The questions
  are fetched from their authors' own password-protected archive with `prepare --panel gpqa-diamond-198-v1`, without
  an account, and the repository holds ids and digests only. See `runtime/public_harness/README.md`.
- Experimental: the capability index run's definition `candidate.5` counts benchmarks that current model cards
  cite, by a count that the definition records with its date. GPQA Diamond is counted for reasoning and knowledge
  and LiveCodeBench v6 for coding, whose programs are only ever tested in a sandbox; a machine without one does
  not measure coding and says what its owner can do. MMLU-Pro, BBEH mini and SciCode are shown in the full tier
  and no longer counted, and BFCL single-turn runs with `--bfcl-single-turn`. The quick tier asks one counted
  benchmark for each category and leaves out MRCR, so its index is an estimate and says so. The agent of tau2
  retail gets a context of 49,152 tokens. Reports carry the format name
  `infergrade.capability_index_run.candidate_3`, because an index is now also an estimate when its tier does not
  ask a counted benchmark. AutomationBench runs on request with `--automation-bench 12|30|102` and is shown with
  its pass rate and its partial credit, not counted. A counted score with more than a quarter of its replies cut
  off is named directly under the index. No model has run `candidate.5` yet.
- Experimental: a capability index report says for each score whether it is verified, which is more than
  measured: an offline regrade of exactly that report's answers gave the same grades, and no answer holds
  thinking text. A score that is not verified is shown, counted and compared like any other, with the reason in
  one line; only a regrade that gave other grades takes a score out of the index, and it says on how many
  questions. `report` and `compare` now take a saved regrade only when it names the report, as `run` did.
  Thinking text inside answers no longer takes a score out of the index at any share: the row gives the count
  and the share. Reports carry the format name `infergrade.capability_index_run.candidate_4`.
- Experimental: `capability_index.py compare` compares what two runs share and says what it could not, where it
  used to refuse. A quick and a standard run are compared on the questions that both asked; a benchmark with
  another reply limit, customer model or number of turns is left out of the differences and the rest is
  compared; runs whose LiveCodeBench programs ran in other kinds of sandbox are compared with each side's
  sandbox named. Only another mode is still refused. Each row of a report says what share of its replies reached
  an answer and what share ran out of tokens, and the batch's line for each model says whether its index is
  verified. Reports and comparisons carry the format name `infergrade.capability_index_run.candidate_5`.
- Experimental: the capability index run follows the lane's caveats. A few questions without a grade, and tau2
  conversations that outgrew a context or came to nothing, count as not right and the score stays in the index.
  Each row says so in `caveats` and in words, with the score it would have if all of them had been right
  (`score_if_all_right`), which is not folded into the interval. A regrade that found a report to contradict its
  own saved files takes the score out of the index (`regrade` is `contradicted`); one that could not be done does
  not. After a server that kept failing on one reply the same command now continues tau2 retail,
  AutomationBench and BFCL. Reports and comparisons carry the format name
  `infergrade.capability_index_run.candidate_6`, which also covers a change made under the earlier name: a regrade
  of a model's programs that differs takes no score out of the index.
- Experimental, from a source checkout only: `scripts/benchmark_citations.py` counts which benchmarks the model
  cards of new open-weight text models cite, so that the capability index can follow what makers report.
  `collect` reads the public cards of a window from Hugging Face without a token; `tally` counts each benchmark
  as an evaluation and, apart, as training data, overall and for small, medium and large models, and holds the
  count against an index definition's admission and retirement rules. It decides nothing and changes no
  definition. The makers and the benchmark spellings are data files, and a count of 14 October to 24 December
  2026 is kept in `runtime/capability_index/citations/`. See `scripts/benchmark_citations.py`.
- The desktop app says what it is doing while it connects, waits for your approval, starts,
  listens, loses contact with the Hub and stops, and offers the step that helps. Reconnect
  works from Home. The app asks before it removes or replaces a saved connection. If only a
  token that the Hub rejected is left and nothing is listening, pasting a valid code replaces
  it without asking.
- A running benchmark stays on screen when the desktop app's page loads again. Home looks
  for your accepted results again once the saved connection can be read.
- Keeps the reason for a failed run on the desktop app's Home, with its repair button, until
  another run starts or you dismiss it. Both vanished about a second after the failure. A full
  disk now leads to model storage, and a Hugging Face token is asked for only when Hugging
  Face refused the download.
- Adds the experimental `endpoint-tune` command. It plans `endpoint-performance` runs that
  find a setup for a stated document length, number of users and time limit, within a budget
  of GPU-hours. It starts no engine, and so far it has only been tested on simulated servers.
- Adds the experimental `experimental-setup` command. It writes the setup file that
  `experimental-worker` reads, with the SHA-256 of the model and the server, so nobody
  has to type it by hand. With `--check` it says what is ready, and `experimental-worker
  --only-ready` offers the Hub nothing else. A file holds up to 64 setups, as many as
  the Hub takes from one machine.
- Adds two public instruction benchmarks, scored by their authors' unmodified code:
  IFBench (Ai2) and IFStruct (Liquid AI, which also makes the LFM models). Both are
  diagnostic, need the `model_chat_template_v1` preset and native llama.cpp, and have
  no weight in any score. Replies cut off by the token cap are counted beside the
  score. Existing scores and default selections are unchanged.
- Adds the experimental `public-benchmark` command. It runs a pinned, unmodified
  public harness (EvalScope or Inspect, with small IFBench, MMLU-Pro, BBEH and
  SciCode panels; SciCode needs Docker) against a local model server,
  can be interrupted and resumed, and regrades saved replies offline with both the
  harness and the benchmark authors' scorer. Results stay local and feed no score.
  Its comparison shows gained and lost answers, time and length per question, whether
  cut-off replies could change the result, and the noise of a repeat. `reference_v1`
  requests can name a seed, and runs with several seeds are compared together.
  `default_v1` uses the makers' sampler and sends no thinking switch, so the engine decides;
  the report records how the prompt looked without the switch. On the pinned llama-server
  that is the same prompt as with thinking switched on.
  Two LongBench v2 panels ask about whole documents, up to eight at once, to check that
  a setup still answers well at the load it was chosen for. `check-load` judges the change
  on questions that took no part in choosing the settings.
- SciCode in `public-benchmark` no longer sends a model its earlier thinking again with every step
  (the harness's own `--reasoning-history none`). Problems of many steps then fit the context with
  thinking on. SciCode runs made before this cannot be continued by this version.
- Adds BFCL single-turn to `public-benchmark` as a benchmark of its own: three nested panels of 40, 120 and
  359 single requests with tools from ten categories, asked and graded by the same unmodified harness as
  BFCL multi-turn. Items for which the harness marks the benchmark's own answer wrong are left out. Run
  `public-benchmark prepare --harness inspect` again, as the Inspect folder holds new pinned files. A run's
  identity covers the lane's code, and for `bfcl-multi-turn-40-v1` also the adapter that both BFCL benchmarks
  now share. Both changed, so finish and compare earlier `public-benchmark` runs with the Runner version that
  made them: this one refuses to resume them and to compare them with new runs.
  See `runtime/public_harness/bfcl/README.md`.
- Adds tau2-bench retail to `public-benchmark`: three nested panels of 12, 36 and all 114 customer service
  conversations with tools, run and graded by the unmodified inspect-evals task. A second model plays the
  customer. The request names it in a new `customer` block, and Runner starts it on processors with the same
  llama-server. Scores depend on the customer, so they compare only between runs with the same one, and not
  with published tau2 numbers. A request that either server refuses ends the run without a score instead of
  becoming a failed conversation. The lane's code changed, and a run's identity covers it, so finish and
  compare earlier `public-benchmark` runs with the Runner version that made them. See `runtime/public_harness/tau2_retail/README.md`.
- Adds BFCL multi-turn to `public-benchmark` as a diagnostic with weight 0: 40 whole
  tool conversations, graded by the unmodified harness, with a tool for auditing how often its
  checker is wrong. Run `public-benchmark prepare` again, as the Inspect environment changed.
  Finish, regrade and compare earlier `public-benchmark` runs with the Runner version that made
  them: this one refuses to resume any of them, to compare them with new runs, and to
  regrade earlier Inspect runs.
- Adds the experimental `endpoint-performance` command. It times a local model
  server with unmodified NVIDIA AIPerf, separates the first answer from the first
  token, and counts every request that failed or never answered. Besides short prompts it
  can send public conversations about documents (`document-chat-30-v1`), with follow-ups
  that may reuse what the server has read, and reports show how long finished replies took. Run `public-benchmark prepare` again to get them.
- Lets `endpoint-performance` start and stop a pinned vLLM container on Linux with NVIDIA cards,
  and adds `--compare` for two finished runs. It has not run on a real card yet.
- Adds the experimental `engine-qualification` command. It compares a new llama.cpp build
  with the one in use on pinned current models: loading, device, memory, chat template, tool
  calls, thinking, answers and speed. The result is qualified, rejected or not proven, for
  exactly those files. It changes no pin and offers nothing.
- Adds pinned OpenAI MRCR panels for 2, 4 and 8 needles in every length bin up to 128K
  tokens. `public-benchmark prepare --panel` fetches the one file that a panel needs. A setup
  that cannot hold a conversation, or whose chat template refuses it, is named before the first
  question and never scored 0. `public-benchmark component` plans and reads one bin at a time and
  says what an unfinished or refused run is. Which bins count is not decided.
- Adds the experimental `index-components` command and a draft of the rules that decide
  whether a public benchmark is fit to be shown as a component of a capability index. It
  finds every benchmark run in a folder, holds each component against three gates and usually
  answers "insufficient evidence". The rules are not frozen. There is no combined number and
  no automatic winner, and nothing feeds an existing score.
- Adds memory, use, power and temperature of each NVIDIA card to `endpoint-performance` reports,
  read with `nvidia-smi` about once per second, and says whose memory it is.
- Adds four long document workloads to `endpoint-performance`, one each for 4K, 8K, 16K and 32K
  context, made of whole public contracts, and lets document workloads run for
  longer on one server start, with figures for every 90 requests. `contract-chat-30-4k-v2` replaces the 4K workload's first version, which held one contract
  twice. Run `public-benchmark prepare --harness aiperf --data cuad`
  to get them.
- Adds the opt-in generation preset `model_chat_template_v1`. It asks any model in
  the chat format stored in its own file, so new model families no longer need to be
  added to a list. It refuses files without a chat template instead of sending raw
  text, gives free-form instruction tasks up to 2,048 tokens, and records which
  template was used and any thinking the model showed. It also switches off sampling
  settings stored in the model file, which `llama-server` otherwise applies even at
  temperature 0. Existing presets, scores and
  protocol identities are unchanged.
- Counts a llama.cpp response toward natural completion time only when the
  server reports a recognized answer ending. Previously saved timings stay unchanged.
- Experimental `public-benchmark` reports no longer call a reply cut off when the server says
  it ended by itself at exactly the reply limit. The server's finish reason decides; the
  length decides only when no usable reason was recorded. `rescore` and `compare` refuse a
  stored run whose marks follow the old rule for such a reply.

## 0.3.75 (contract 0.3.43)

- Support reports omit raw local paths and use log counts instead of log
  contents. Review a report before sharing it.
- Resuming an interrupted benchmark keeps malformed answers already scored
  as wrong. Runner can still retry cases interrupted by an engine error.

## 0.3.74 (contract 0.3.43)

- Runner now waits for confirmation before deleting downloads, clearing the
  cache, stopping an active listener or disconnecting while listening. If a
  dialog cannot open, Runner leaves the operation cancelled. Lowering the
  download limit also requires confirmation before removing files.

## 0.3.73 (contract 0.3.43)

- Fixes Stop for a private benchmark in the desktop app on macOS and Linux. It ended only a
  small program in front of the benchmark, so the benchmark and its model server went on
  in the background while the app said that it had ended.
- Offers managed llama.cpp v1.2.0 (b13368) on Apple silicon, Windows and
  Linux, and v1.1.1 (b12977) on Intel Macs. Existing users can choose
  “Update llama.cpp” on Desktop Home. The previous build stays available
  for rollback. The CLI reports availability in `runtime_update`.
- Queues runtime installs one at a time and waits for pending installs
  before checking readiness.
- Shows verified downloads even when their filenames look temporary.
  Desktop refreshes the list after each change and disables Clear until
  it can confirm which downloads you chose to keep.
- Preserves host access to atomically written result bundles. Warns about
  expired catalog metadata without blocking verified local speed benchmarks.
- Adds daily monitoring for the hosted runtime catalog and checks for
  newer upstream llama.cpp releases.

## 0.3.72 (contract 0.3.43)

- Checks that Hub confirmed the same run and bundle before announcing success.
  If the reply is lost, Runner checks the recorded status once. Upload and
  completion errors now point to Runs in Hub.
- Checks saved results and scoring records before resuming. A resumed run keeps
  the answer budget established by the first successful retry.
- Preserves question text and records which answer format Runner requested.
  Private reports explain withheld scores and token limits.
- Flags saved GPU choices that no longer match the device inventory. Improves
  Apple Silicon detection when the desktop app has a restricted search path.
- Keeps the new exact-answer evaluation experimental and outside published scores.

## 0.3.71 (contract 0.3.43)

- Rebuilds Desktop around status-first Home, Models, Activity, and grouped
  autosaving Settings, preserving existing execution and recovery controls.
- Preserves focused controls, drafts, and open disclosures during polling;
  retains download-library errors and Retry until recovery succeeds.
- Clarifies connection and machine-name states, model titles, and exact
  artifact filenames; raises the minimum desktop window to 1000×700.
- Keeps execution, schemas, and contract 0.3.43 unchanged. Hosted platform
  packaging and browser fixtures do not establish physical GPU execution,
  clean-account contribution success, or complete native screen-reader coverage.

## 0.3.70 (contract 0.3.43)

- Finds local Hugging Face/vLLM Safetensors checkpoints alongside GGUF files,
  including standard cache paths and explicitly selected folders on Ubuntu.
- Distinguishes incomplete checkpoints and unverified compatibility from
  architecture support confirmed by an explicitly selected llama.cpp converter.
- Adds explicit offline conversion into a new GGUF output with source-manifest
  checks and a local conversion receipt; existing files are never replaced.
- Keeps AWQ/GPTQ conversion unverified. Converter source and requirements must
  be supplied separately; actual Ubuntu conversion/loading and hosted inventory
  reuse remain outside the validated scope of this release.

## 0.3.69 (contract 0.3.43)

- Publishes the fresh Linux CUDA setup fix and reviewed runtime/Desktop changes
  prepared for 0.3.68 below.
- Restores the native evaluator resource-directory scaffold required by a clean
  macOS release preflight. Packaging still creates, signs and verifies the full
  pinned offline evaluator bundle.

## 0.3.68 (contract 0.3.43; source/image candidate only)

- Installer publication stopped at a missing macOS resource directory during
  dependency preflight. Its tag and container images remain intact; 0.3.69
  supersedes this unpublished installer candidate.

- Fixes fresh Linux CUDA setup on hosts without NCCL by selecting the verified
  portable CUDA build, which disables that optional dependency. CUDA package
  checks now reject missing or host-supplied runtime libraries.
- Reports missing CUDA backend libraries separately from an unavailable NVIDIA
  driver and retains verbose device-discovery diagnostics.
- Selects Linux runtimes compatible with the host's glibc and C++ runtime;
  records Vulkan availability only where a native run can execute on it.
- Includes the reviewed Desktop machine, GPU, startup, cache, result navigation,
  completion notification and private benchmark controls already on main, plus
  additive CUDA job-choice and selected-device contracts.
- Ubuntu package and CPU-only loader checks remain separate from physical GPU
  inference, model placement and a complete paired benchmark/upload loop.

## 0.3.67 (contract 0.3.41)

- Adds a per-user Linux server installer that supplies dependencies, the native
  Runner and managed llama.cpp; `pair --start` pairs and listens in one command.
- Prepares native llama.cpp before listening, verifies every required executable,
  and reports loader failures while preserving the previous runtime selection.
- Reports GPU count, per-card VRAM and total installed VRAM separately from the
  largest-card capacity used by existing model-fit checks.

- Pins the verified Ubuntu 22 CUDA build and bundles its runtime libraries; the
  host NVIDIA driver remains under OS ownership. Physical CUDA execution is
  still hardware-test dependent.
- Includes the reviewed four-page Desktop shell, browser device approval, local
  model discovery and authenticated machine Activity from current main.
- Preserves automatic memory fitting and adds bounded placement provenance
  binding for uploaded item timings.

## 0.3.66 (contract 0.3.39)

- Packages the reviewed automatic memory fitting change and the current main
  integration with additive device-authorization contracts.
- Preserves existing Desktop pairing and explicit code-based CLI pairing;
  bare CLI pairing uses device authorization when the Hub supports it and
  offers hidden legacy input when those endpoints are unavailable.
- Requires a Hub that accepts contract 0.3.39 before hosted Runner jobs are
  considered ready. Windows/NVIDIA speed gains remain hardware-test dependent.

## 0.3.65 (contract 0.3.38; source/image candidate only)

- Uses llama.cpp automatic memory fitting by default for native binaries that
  advertise support and for the supported pinned container runtime, instead of
  forcing a GPU-layer count that prevents automatic allocation.
- Preserves explicit backend flags, CPU-only selection and benchmark context
  sizes; requested CUDA still requires proof of positive GPU layer offload.
- Keeps legacy defaults for older native binaries and unknown custom container
  images. Fitting improves memory placement; Windows/NVIDIA speed gains require
  measurement on the user's hardware.

## 0.3.64 (contract 0.3.38)

- Fixes native NVIDIA model preflight rejecting GPU-layer arguments by passing
  llama.cpp options and values separately, including saved or queued plans.
- Applies the correction to completion, server and perplexity commands while
  preserving requested GPU layers, explicit CPU selection and CUDA verification.
- Adds the Python worker model-load preflight to real Windows/Linux native smoke
  coverage alongside managed installation and Rust first-run generation.

## 0.3.63 (contract 0.3.38)

- Fixes Windows Desktop listeners stopping immediately with a token-bound
  runner identity error by using Desktop's saved pairing directory and ID.
- Preserves paired identity and native execution mode when starting the
  listener; normal updates do not require pairing again to locate the profile.
- Normalizes Windows checksum line endings before release reconciliation,
  keeping signed Windows installers in the published asset set.

## 0.3.62 (contract 0.3.38)

- Publishes signed and timestamped Windows x64 EXE/MSI installers alongside
  notarized macOS and verified Linux packages on the official release channel.
- Enables signed app updates for Windows EXE/MSI and Linux AppImage installs,
  with progress, busy-state protection, and version confirmation after restart.
- Defaults llama.cpp jobs to managed native runtimes across platforms, pins
  runtime downloads and companion libraries, and preserves explicit containers.
- Adds a guided local first-run check using a public starter model and clearer
  runtime, pairing, and recovery states.
- Windows remains a technical beta. Hosted install/launch checks do not prove
  NVIDIA/CUDA inference, a full paired Hub loop, or SmartScreen reputation.

## 0.3.61 (contract 0.3.38)

- Updates desktop npm and Rust dependencies together, including Tauri alignment
  and the rustls security advisory fix.
- Moves the desktop build to Vite 8 while preserving the existing webview
  browser targets, and refreshes pinned CI/release action versions.
- Keeps execution schemas, benchmark protocols, and hardware support unchanged.

## 0.3.60 (contract 0.3.38)

- Makes qualification-only reasoning diagnostics readable in the local bundle
  report without adding them to canonical capability scores or promotion.
- Separates selected, completed, and strictly correct case counts, including
  partial executions; missing or contradictory metadata stays unavailable.
- Shows format failures, token-budget exhaustion, diagnostic failure classes,
  frozen policy identity, and requested-versus-enforced policy truth alongside
  fixed links to the retained diagnostic artifacts.
- Preserves strict scores and original evidence. Verified report rendering on
  a real local canary is not a claim of benchmark headroom, release readiness,
  broader model capability, or new hardware support.

## 0.3.59 (contract 0.3.38)

- Keeps observed localhost inference off environment and system HTTP/HTTPS
  proxies, including requests carrying local server credentials.
- Rejects truncated answers, ambiguous choice payloads, and invalid stream
  endings before they can count as completed observed benchmark cases.
- Gives Desktop users specific recovery guidance for unloaded or ambiguous
  models, unavailable servers, timeouts, and incomplete chat responses without
  exposing raw server output or private model paths.
- Reports correct answers separately from completed cases. A zero-correct
  diagnostic prompts review without implying broad model inability.
- Validated with real local Qwen observations and a private controlled return;
  these changes do not qualify broader model capability or new hardware support.

## 0.3.58 (contract 0.3.38)

- Evaluates an already-running localhost OpenAI-compatible model through a
  privacy-safe observed quick suite, preserving incomplete model identity as
  reported or unknown instead of silently upgrading it to verified evidence.
- Adds a Desktop-first observed endpoint flow with explicit capability,
  pairing, connection, progress, and failure states, while keeping endpoint
  values and raw generations out of Hub-bound receipts.
- Adds qualification-only Reasoning v2 material and separates semantic
  outcomes from format/protocol failures; deterministic generation constraints
  now make exact-answer checks scoreable and auditable.
- Strengthens benchmark trust gates for selection provenance, representative
  sample breadth, task-scoped challenger evidence, saturation/headroom,
  independent replication, and component-level failure quarantine.
- Adds repository-edit, tool-use, stateful agent-loop, LongBench, LiveCodeBench,
  and harder reasoning diagnostics without promoting unqualified results into
  headline capability claims.
- Hardens Desktop runtime recovery, worker connection truth, release CI, and
  cross-platform dependency retries so failed or rejected states remain
  actionable rather than appearing ready.

## 0.3.57 (contract 0.3.29)

- Keeps a completed Hub assignment visible in Desktop Runner with its observed
  duration, uploaded bundle, and direct evidence action instead of immediately
  collapsing back to an idle state.
- Carries the published result identity through the Runner worker event while
  remaining compatible with older Hub responses that expose only the run.
- Defines `/Applications/InferGrade Runner.app` as the canonical macOS install
  location so a stale duplicate cannot share pairing state with the current app.
- Removes the final pre-rebrand Python compatibility namespace and replaces the
  maintainer's personal security-reporting address with the InferGrade contact.

## 0.3.56 (contract 0.3.29)

- Makes desktop llama.cpp selection usable across the managed fallback,
  signed runtime catalog, and explicit custom-binary lanes.
- Adds cached-model paging, a pairing-intent handoff, and clearer benchmark
  phase progress without exposing pairing secrets in custom URLs.
- Refreshes reviewed Runner dependencies, including the Ed25519 runtime
  catalog verifier, while preserving the existing signed-catalog trust model.

## 0.3.55 (contract 0.3.29)

- Adds an app-first benchmark preflight that checks pairing, Hub reachability,
  runtime readiness, and saved assignment state before listening.
- Recovers stale runtime selections without deleting immutable runtime files,
  and blocks duplicate listener starts for paused or already-running work.
- Keeps exact artifact, immutable-runtime, and model-load readiness claims
  bound to real non-simulated native execution in Runner Core.

## 0.3.54 (contract 0.3.29)

- Separates the Developer ID certificate name required by Tauri from the exact
  fingerprint used by direct embedded-runtime `codesign` calls, deriving both
  from the single verified release certificate.

## 0.3.53 (contract 0.3.29)

- Keeps the ephemeral Developer ID keychain visible and unlocked across the
  protected GitHub Actions signing-step boundary while masking and discarding
  its random job-scoped password.

## 0.3.52 (contract 0.3.29)

- Derives the protected macOS release signing fingerprint from the imported
  Developer ID Application certificate, eliminating drift between the
  certificate and a separately configured identity string.
- Requires exactly one valid Developer ID Application identity in the
  ephemeral signing keychain before packaging starts.

## 0.3.51 (contract 0.3.29)

- Developer ID signs every embedded Mach-O file in the bundled macOS Python
  runtime before packaging, allowing the signed app to satisfy Apple's hardened
  runtime and notarization requirements.
- Preserves the signed embedded runtime through the Tauri build and verifies
  its post-signing receipt before publication.
- Generates Windows preview checksums from resolved installer paths so the
  already-verified MSI and NSIS packages can reach the release publication
  gate.

## 0.3.50 (contract 0.3.29)

- Bundles an exact, checksum-verified CPython 3.12.13 runtime with macOS arm64,
  Windows x64, and Linux x64 Desktop packages so the packaged Runner core no
  longer depends on a separately installed Python interpreter.
- Makes the Desktop sidecar prefer the bundled interpreter, report its runtime
  provenance, and fail closed when a packaged runtime receipt or verified file
  is invalid.
- Builds, installs, launches, and retains short-lived checksummed Windows MSI,
  Windows NSIS, Linux `.deb`, and Linux AppImage candidates in hosted CI while
  keeping GPU execution outside that proof boundary.
- Reseals Linux AppImage executable integrity after the explicit
  `linuxdeploy_appimage_v1` packaging transform while retaining the original
  source executable digest.
- Adds GitHub build-provenance attestations for final release assets; unsigned
  Windows packages remain technical-preview artifacts unless publication is
  explicitly enabled.
- Adds a checksum-reviewed Windows CUDA runtime candidate for a future physical
  NVIDIA proof without promoting it to supported execution.
- Moves official workflow actions onto Node 24-compatible releases and expands
  the normal Rust matrix to Windows.

## 0.3.49 (contract 0.3.29)

- Records fixture preparation, model generation, scorer execution, and total
  wall time per capability benchmark so Hub can calibrate duration without
  changing canonical serial generation.
- Records bounded seven-phase whole-run timing, retry history, and failed-phase
  state so Hub can show truthful progress, compare plans with observed runs,
  and route recovery to the phase that failed.
- Keeps long capability runs responsive with work-unit progress while
  preserving canonical serial generation and score comparability.
- Rejects standalone upload requests that cannot be completed with the granted
  run authority instead of accepting a run that can never publish.
- Applies the same failed direct-answer recovery stop to GPQA as MMLU-Pro,
  avoiding wasted follow-on cases after a model cannot emit a valid answer.
- Quarantines large multiple-choice runs when valid answers collapse onto one
  label despite a diverse reference distribution, preventing protocol failures
  from becoming misleadingly low reasoning scores.
- Routes Qwen3 deterministic direct-answer benchmarks through the native
  llama.cpp chat template, preventing raw-completion control tokens from
  corrupting capability answers.
- Makes the Runner-owned coding default include every score-weighted coding
  check, preventing a completed default run from silently covering only part of
  the local coding score profile.
- Scores malformed static-repair completions as wrong instead of silently
  preserving fractional credit from an invalid output shape.
- Adds a packaged clean-profile first-success acceptance path and keeps repeated
  idle-listener outage messaging concise for Desktop users.
- Makes the full release gate ignore ambient developer capability-image
  overrides so protocol identity tests always exercise version-matched release
  defaults.

## 0.3.47 (contract 0.3.27)

- Routes Ministral 3 deterministic direct-answer benchmarks through native
  llama.cpp server chat with the recorded GPQA A-D grammar, eliminating the
  malformed raw-CLI answer path.
- Binds observed generation presets and prompt transforms into benchmark
  protocol identity so semantically different execution paths cannot collapse
  as exact repeats.
- Adds an isolated clean-profile acceptance harness for validating the signed
  macOS installer without disturbing the user's installed app, pairing, or
  runtime state.

## 0.3.46 (contract 0.3.26)

- Adds diagnostic-only GPQA Diamond and deterministic 4K, 8K, and 16K
  context-retrieval references without changing Capability protocol v3.1
  headline weights or default suites.
- Makes Runner own the strict multiple-choice direct-answer protocol, including
  GPQA A-D grammar and honest completion-shape quarantine.
- Publishes native amd64 and arm64 capability-scorer images and preflights
  exact artifact identity, availability, and disk requirements before a run.

## 0.3.45 (contract 0.3.25)

- Updates the Desktop build's transitive PostCSS dependency to 8.5.23,
  clearing GHSA-r28c-9q8g-f849 before producing signed installers.

## 0.3.44 (contract 0.3.25)

- Records the declared capability surface, evidence lane, and depth-derived
  confidence label in every successfully scored component report so Hub corpus
  coverage can distinguish smoke, decision, reference, and gold evidence
  without inferring confidence from historical names or scores.

## 0.3.43 (contract 0.3.25)

- Activates production runtime catalog generation 8 with separate exact target
  assertions for upstream llama.cpp b10069 and the Prism Bonsai runtime; this
  metadata update uses the unchanged production root and does not broaden either
  target beyond its recorded model, benchmark, and hardware qualifications.
- Turns exact specialized-runtime failures into an in-app install-and-retry path
  while directing unsupported specialized artifacts back to a reviewed Hub
  alternative instead of guessing runtime equivalence.
- Classifies model download failures with retry and gated-artifact access
  guidance instead of exposing raw HTTP or curl errors as the only recovery.

## 0.3.42 (contract 0.3.25)

- Validates a direct-answer protocol on the first MMLU-Pro case, retries
  affected Gemma 4 and Qwen 3.5/3.6 models with a recorded 512-token answer
  budget, and stops early when the recovered protocol still cannot emit a
  scoreable answer shape.
- Constrains MMLU-Pro chat generation to one A-J option letter on compatible
  llama.cpp servers, preventing reasoning text from consuming the answer
  budget while retaining the recorded recovery path for compatibility.
- Accepts the prompt-requested `Final answer letter: X` terminal shape under
  scoring policy `exact_multiple_choice_letter_accuracy_v4` while preserving
  strict malformed-output quarantine on unconstrained compatibility paths.
- Requalifies the exact Gemma 4 12B Q4_K_M artifact at standard depth with
  zero malformed MMLU-Pro outputs; the earlier 295/300-format-miss result stays
  quarantined rather than being reused as capability evidence.
- Resolves an installed signed-catalog runtime by exact artifact assertion for
  each run without mutating the user's global runtime preference.
- Offers a one-click Desktop install when an assigned model needs an absent
  exact signed-catalog runtime, then binds that runtime on retry.
- Stages the official Prism Bonsai macOS runtime as an exact-artifact candidate
  after a receipt-bound standard-depth Q1_0 run passed all 100 output-shape
  checks; the staged source remains inactive until a complete signed catalog
  generation is reviewed and atomically promoted.
- Honors `--resume` and `--output` when `infergrade run` reads a request file,
  so checkpointed long runs can continue instead of restarting.
- Detects expired or revoked Hub pairing while listening, stops the stale
  listener, and offers an in-app re-pair action instead of leaving the Desktop
  Runner in a misleading connected state.
- Publishes contract 0.3.25 for the revised MMLU-Pro scoring identity.

## 0.3.41 (contract 0.3.24)

- Publishes Desktop artifacts through draft-first, immutable `vX.Y.Z` GitHub
  releases instead of replacing assets on a mutable release tag.
- Moves new Desktop installs to GitHub's latest-version redirect while keeping
  updater archives, signatures, manifests, checksums, and installers bound to
  one immutable versioned release.
- Fails the protected release workflow on non-`main` dispatches, source/version
  or tag drift, already-published releases, or missing GitHub immutability.

## 0.3.40 (contract 0.3.24)

- Reconciles stale Hub handoffs, suppresses repeated idle-listener messages,
  recovers missing selected runtimes, and isolates managed-runtime cache state
  so a deleted test executable cannot remain selected.
- Quarantines capability protocol failures that affect enough cases to make a
  score misleading, while preserving case-level diagnostics for review.
- Requires specialized model architectures to match exact runtime compatibility
  evidence before execution instead of inheriting broad family support.
- Uses the native macOS trust store for Runner network access, validates public
  release image availability before desktop signing, and reports authenticated
  Hub access separately from basic network reachability in Desktop readiness.

## 0.3.39 (contract 0.3.24)

- Counts EvalPlus completion-normalization failures as wrong model answers when
  the evaluator keeps them in its denominator, while preserving their raw
  output and failure disclosure. Runtime or adapter generation failures still
  make capability evidence partial, degraded, or failed.
- Adds a rollback-protected, role-separated signed runtime catalog with exact
  build consent, bounded downloads, atomic last-known-good activation,
  revocation, and deterministic rollback to an installed immutable build.
- Qualifies the llama.cpp b10069 macOS arm64 candidate against exact Gemma 4
  E4B Q4_0 and MiniCPM5-1B Q4_K_M artifacts at standard benchmark depth,
  without extending those assertions to generic runtime-equivalence cohorts.
- Publishes contract 0.3.24 runtime trust metadata while keeping build identity,
  compatibility evidence, origin, maturity, support tier, and provenance
  strength as separate facts.
- Activates a production-signed catalog generation under a recoverable 2-of-3
  offline root, with targets/snapshot authority isolated from unattended
  timestamp refresh and no root private key stored in GitHub.

## 0.3.38 (contract 0.3.23)

- Stores managed llama.cpp packages as immutable content-addressed builds, so
  installing different bytes never replaces a build already used by evidence.
- Resolves one exact native runtime lock per run attempt, preserves it across
  resume, verifies it before and after execution, and emits a path-free runtime
  receipt. Runtime preference changes and binary mutation cannot silently alter
  an in-progress run.
- Keeps content identity separate from executable-role and support assertions,
  bounds compact per-result receipts, and limits locally fingerprinted binary
  sets to community verification unless managed-package provenance is present.
- Identifies unlabeled local llama.cpp selections by the selected CLI's full
  SHA-256 digest instead of assigning the legacy Homebrew runtime identity.
- Retries Linux's transient `Text file busy` process-start error within a
  short fixed bound while keeping every other native runtime error fail-fast.

## 0.3.37

- Publishes the audited Runner source and canonical container images for public use under Apache-2.0, with refreshed architecture, contribution, and release documentation.
- Hardens supply-chain maintenance with SHA-pinned Actions, read-only workflow permissions, Dependabot coverage, Ruff enforcement, CODEOWNERS, and one authoritative Rust lockfile.
- Updates vulnerable transitive dependencies and preserves explicit accepted-risk documentation for platform-scoped upstream advisories.
- Makes public releases fail closed on tag/version drift, missing signing inputs, invalid notarization credentials, or anonymously unreachable updater artifacts.
- Removes the pre-rebrand environment aliases and unused Python entrypoint; use
  the corresponding `INFERGRADE_*` variables and the `infergrade` command.

## 0.3.36

- Desktop assignments received while listening is paused now show one adjacent recovery action, readable model labels, and a clock that starts only when work is claimed.
- Update status begins unknown and reports `Current release` only after a successful signed-update check.
- Cold Tauri builds prepare the sidecar automatically, and bundled Python execution preserves the signed app seal after launch.
- Desktop publication fails closed until its manifest and archive are anonymously reachable from a public signed and notarized artifact origin.

## 0.3.35

- `infergrade start` fails fast when no pairing profile exists and points to the Hub pairing flow.
- `doctor`, `cache`, `install-runtime`, `pair`, `unpair`, and `start` print concise human summaries by default; complete payloads remain available via `--json`.
- Zero-config `doctor` checks the canonical native runtime on Apple Silicon or the container runtime elsewhere.
- `pair` defaults its label to the machine hostname.

## 0.3.34

- Interrupted paired runs are reported to the Hub as retryable failures instead of stranding in a running state.
- Completed capability cases are checkpointed append-only with fingerprints; exact `--resume` reuses completed cases and fails closed on protocol or integrity mismatches.

## 0.3.33 (contract 0.3.22)

- Qwen3.5 4B Q4_K_M and Ministral 3 8B Q4_K_M become reviewed-runnable Apple Silicon calibration targets after artifact, fit, runtime, and output-protocol canaries.

## 0.3.32 (contract 0.3.21)

- `execution.benchmark_job_runtime_seconds` now records the real start-to-completion interval; invalid timestamp pairs fail closed to zero.

## 0.3.31 (contract 0.3.21)

- Adds `infergrade start --autopilot` for paired `agent_dogfood` runners executing Hub-bounded benchmark grants; the grant's model, artifact, task, machine, expiry, job, and download bounds are immutable on the Runner side.
- Adds independent distribution-readiness policies for the Coding and Reasoning lanes.

## 0.3.30 (contract 0.3.20)

- Carries the MMLU-Pro malformed-output diagnostic into the compact capability component report consumed by the Hub.

## 0.3.29 (contract 0.3.20)

- Completed generations that violate the declared answer-letter format now score as incorrect under `exact_multiple_choice_letter_accuracy_v3`; generation and runtime failures stay unscored.
- Malformed-output counts are published as diagnostics with a strict completed-generation denominator.

## 0.3.28 (contract 0.3.20)

- Adds reviewed Qwen3.5-9B Apple Silicon coding (HumanEval+, MBPP+) and reasoning (exact-answer, sampled MMLU-Pro) campaign anchors; Qwen2.5 lanes become explicit historical controls.

## 0.3.27 (contract 0.3.20)

- Sampled EvalPlus runs now score the exact pinned subset they generated; missing, duplicate, or unexpected prediction IDs are rejected before scoring.
- Native `llama.cpp` fails fast when the selected model cannot load.

## 0.3.26 (contract 0.3.20)

- Calibration campaign becomes recent-model-first with anti-repeat-farming composition gates: minimum exact setups, replicated setups, recency share, and a per-setup concentration cap.

## 0.3.25 (contract 0.3.19)

- Records a SHA-256 protocol identity for every scored capability check, plus an aggregate identity and a fail-closed release gate that recomputes fingerprints.
- Reuses one managed `llama-server` process across native capability cases, removing repeated model-load overhead.

## 0.3.24 (contract 0.3.18)

- Adds reviewed calibration priorities for the under-3B band (Qwen3 0.6B Q8) and non-Qwen families (Ministral 3B, Gemma 4) with exact artifact pinning.

## 0.3.23 (contract 0.3.17)

- Names the saturation-resistant assistant methodology **Capability protocol v3.1** and emits `protocol_version` / `protocol_label` in score metadata.

## 0.3.22 (contract 0.3.16)

- Introduces the saturation-resistant assistant scoring contract (now Capability protocol v3.1): 24 pinned strict-JSON compositional tasks, corpus-level calibration audit with diversity and ceiling gates.
- Explicitly requested benchmark tiers are preserved; `tier: standard` no longer silently shrinks to canary depth for single-check requests.

## 0.3.21 (contract 0.3.15)

- Assistant score v3 becomes a benchmark-attainment index; the saturated multi-turn memory microcheck drops to zero-weight diagnostic status, replaced by a compositional instruction-following fixture.
- Suite maximums are labeled `Suite ceiling reached`, never model perfection.

## 0.3.20 (contract 0.3.14)

- Adds a proof-gated `llama.cpp` candidate intake lane: daily upstream release discovery, immutable digest pinning, and an explicit `reviewed_candidate` channel that never silently promotes.
- Supports Gemma 4 direct-answer tasks via llama-server structured chat with thinking disabled.

## 0.3.19 (contract 0.3.14)

- Qwen3.5 direct-answer capability checks use llama-server's structured chat protocol with `enable_thinking=false`, fixing budget exhaustion inside unfinished thinking blocks.

## 0.3.18 (contract 0.3.14)

- Adds a reviewed Qwen3.5-9B Q4_K_M assistant priority after exact artifact verification and an Apple Silicon compatibility canary.

## 0.3.17 (contract 0.3.13)

- Declares `deterministic_direct_answer_v1` on the Qwen3-8B assistant priority and validates coverage-priority generation presets against Runner-supported policies.

## 0.3.16 (contract 0.3.12)

- Adds a Qwen3-8B Q4_K_M assistant coverage priority and fixes GGUF quant-identity parsing for filenames that start with model-family names (e.g. `Qwen` vs `Q4_K_M`).

## 0.3.14 (contract 0.3.10)

- Enforces Hub-declared exact artifact download sizes across local files, cache hits, and streamed downloads.
- Deployment results record output-token percentiles, natural-stop rate, and token-budget-exhaustion rate with an explicit non-semantic-completion boundary.
- Adds a deployment-only evidence lane and bounded warmup/measured iteration counts.

## 0.3.5 (contract 0.3.5)

- Capability catalog gains `coverage_expansion_priorities`, a machine-readable map of the highest-leverage model, quant, hardware, and benchmark gaps.

## 0.3.4

- Adds Windows/NVIDIA CUDA beta preflight: driver/VRAM/compute-capability checks, `nvidia-smi` parsing, binary smoke, and explicit fallback refusal. CUDA evidence stays blocked until a full loop is proven on real hardware.

## 0.3.2 (contract 0.3.2)

- Capability confidence labels adopt `repeated_local_sample` and `sampled_reference`; older labels remain accepted as aliases.
- Capability summaries gain per-artifact repeatability metadata: repetition count, latency percentiles, TTFT/throughput/pass-rate variance, and instability reasons.

## 0.3.0 (contract 0.3.0)

- Runtime-selector contract cutover: `runtime_selector.schema.json` joins the contract bundle with Apple Silicon managed Metal and Windows CUDA preview fixtures.

## 0.2.21

- Pair codes can be supplied via environment variable or stdin so they stay out of shell history.
- Support exports recursively redact prompts, model outputs, pair codes, tokens, signed URLs, and secret-shaped fields.
