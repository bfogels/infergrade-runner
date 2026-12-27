import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  renderHome,
  renderModels,
  renderActivity,
  renderSettings,
  homePresentation,
  escapeHtml,
  renderLibrary,
  homeModels,
  canClearDownloads,
  modelDisplayName,
} from "./desktopViews.js";
import { renderStartup, renderGpu, renderAdmission, renderMachine, renderStorage } from "./settingViews.js";
import { renderActivityList } from "./activityView.js";
import { renderHomeResults } from "./homeResults.js";
import { renderDiscovery } from "./modelDiscovery.js";
const ready = {
  paired: true,
  runtimeAvailable: true,
  verified: true,
  listening: true,
};
test("Models keeps download read failure and retry in page state", () => {
  const failed = renderModels({cacheError:true,cacheStatus:"Could not read downloads. Try again."});
  assert.match(failed, /Could not read downloads\. Try again\./);
  assert.doesNotMatch(failed, /data-refresh-model-cache[^>]*hidden/);
  const loaded = renderModels({cacheError:false,cacheStatus:"No downloaded models."});
  assert.match(loaded, /data-refresh-model-cache[^>]*hidden/);
  assert.match(loaded, /No downloaded models\./);
  assert.doesNotMatch(loaded, /Checking downloads/);
});
test("Home represents every execution source and prioritizes connection recovery over pause", () => {
  assert.equal(homePresentation(ready).title, "Ready");
  assert.equal(
    homePresentation({ ...ready, admissionError: true }).target,
    "pause-retry",
  );
  for (const patch of [{ running: true }, { privateRunning: true }])
    assert.equal(homePresentation({ ...ready, ...patch }).title, "Running");
  // A stop that did not happen comes before the benchmark that goes on because of it.
  assert.match(homePresentation({ ...ready, running: true, hasRun: true, stopFailed: true }).sentence, /^Listening did not stop yet/);
  // Another saved connection waits for the benchmark under way, and comes before a next one or a pause.
  assert.equal(homePresentation({ ...ready, running: true, replaced: true }).title, "Running");
  for (const state of [{}, { paused: true }]) assert.match(homePresentation({ ...ready, ...state, replaced: true }).sentence, /^Runner still listens with an earlier connection/);
  // Both lead to the line and the button that they are about.
  for (const state of [{ replaced: true }, { stopFailed: true }]) assert.equal(homePresentation({ ...ready, ...state }).target, "connection");
  assert.equal(homePresentation({ ...ready, paused: true }).target, "resume");
  assert.equal(
    homePresentation({ ...ready, paused: true, authFailure: true }).target,
    "connect",
  );
  assert.equal(
    homePresentation({ ...ready, failed: true, hasRun: false }).target,
    "settings",
  );
  assert.equal(
    homePresentation({ ...ready, failed: true, hasRun: true }).target,
    "run",
  );
  assert.equal(
    homePresentation({ ...ready, privateFailed: true }).title,
    "Needs attention",
  );
  assert.equal(
    homePresentation({ ...ready, privateFailed: true }).target,
    "run",
  );
  assert.match(renderHome(ready), /Choose a benchmark in Hub/);
  assert.doesNotMatch(
    renderHome(ready),
    /admission|placement|residency|sidecar/i,
  );
});
test("Models renders a combined paged library and preserves ownership actions", () => {
  const html = renderModels({
    library: {
      found: [
        {
          name: "External <model>",
          path: "/a.gguf",
          size_bytes: 1024,
          source: "LM Studio",
        },
      ],
      downloads: [
        {
          name: "Downloaded",
          managed: true,
          artifact_id: "artifact_1",
          size_bytes: 2048,
          keep: true,
        },
      ],
    },
  });
  assert.match(html, /External &lt;model&gt;/);
  assert.match(html, /LM Studio/);
  assert.match(html, /data-library-keep="artifact_1"/);
  assert.match(html, /data-library-delete="artifact_1" disabled/);
  assert.match(html, /Last used unavailable/);
  assert.match(html, /Check a model offline/);
  assert.match(html, />Assistant</);
  assert.doesNotMatch(html, /Chat (?:&|&amp;) reasoning/);
  assert.match(html, /data-observed-runtime-start/);
  assert.match(
    renderLibrary({
      found: Array.from({ length: 6 }, (_, i) => ({
        name: "file" + i,
        path: "/a" + i + ".gguf",
      })),
    }),
    /Page 1 of 2/,
  );
});
test("Settings composes confirmed controller state and keeps advanced commands within one disclosure", () => {
  const html = renderSettings({
    components: {
      startup: {
        state: { state: { enabled: true, available: true } },
        render: renderStartup,
      },
    },
  });
  assert.match(html, /Open Runner at login" checked/);
  assert.match(html, /data-settings-endpoint/);
  assert.match(html, /data-runtime-select-existing/);
  assert.match(html, /data-runner-self-test/);
  assert.match(html, /data-copy-support-summary/);
  assert.match(html, /data-install-update/);
  assert.match(html, /data-theme-choice="system"/);
  assert.doesNotMatch(html, /Refresh/);
  assert.match(
    renderStartup({ state: { enabled: true, available: true }, pending: true }),
    /checked disabled/,
  );
  assert.match(
    renderAdmission({ paused: null, error: "Read failed" }),
    /data-retry/,
  );
  const gpu = renderGpu({
    saved: {
      available: true,
      devices: [
        { index: 0, uuid: "GPU-a", selected: false },
        { index: 1, uuid: "GPU-b", selected: true },
      ],
    },
  });
  assert.match(gpu, /GPU 0/);
  assert.match(gpu, /GPU 1/);
  assert.match(gpu, /Both/);
});
test("Activity renders queue, history, use case, time, scoped results and per-run log handoff", () => {
  const activity = {
    key: "machine",
    payload: {
      runs: [
        {
          run_id: "run_1",
          status: "completed",
          model: "Qwen",
          use_case: "general_assistant",
          created_at: "2026-10-10T12:00:00Z",
        },
      ],
    },
    results: {
      run_1: {
        results: [
          {
            result_id: "r1",
            title: "Measured",
            deployment_profile: "Local",
            kind: "compare_context",
            score: 0.5,
            seconds_per_task: 2,
            qualified_count: 2,
            attempted_count: 4,
          },
        ],
      },
    },
  };
  const html = renderActivity({
    components: { activity: { state: activity, render: renderActivityList } },
  });
  assert.match(html, /Assistant/);
  assert.doesNotMatch(html, /Chat (?:&|&amp;) reasoning/);
  assert.match(html, /Run details & logs/);
  assert.match(html, /50.0 \/ 100 · 2.00 s\/task/);
  assert.match(html, /Context only/);
  assert.doesNotMatch(renderActivityList({ ...activity, key: "" }), /Qwen/);
});
test("Home results preserve report/context boundaries and escape external strings", () => {
  assert.equal(escapeHtml('<script>"&'), "&lt;script&gt;&quot;&amp;");
  const html = renderHomeResults({
    runId: "run",
    connected: true,
    data: {
      results: [
        {
          result_id: "r",
          title: "<img>",
          deployment_profile: "Local",
          kind: "report",
        },
      ],
    },
  });
  assert.match(html, /&lt;img&gt;/);
  assert.match(html, /Compare qualification unavailable/);
  assert.doesNotMatch(html, /s\/task/);
});

test("Private reports keep partial coverage and execution failures visible", async () => {
  const { renderPrivateHistory, renderPrivateEditor, renderPrivateRunning } =
    await import("./privateBenchmark.js");
  const html = renderPrivateHistory({
    rows: [
      {
        id: "report-a",
        model_filename: "<local>",
        status: "completed",
        capability_status: "partial",
        tier: "canary",
        created_at: "2026-10-10",
        component_scores: { ifeval: 0.8 },
        report_available: true,
      },
    ],
  });
  assert.match(html, /Finished · partial checks/);
  assert.match(html, /Headline score unavailable/);
  assert.match(html, /&lt;local&gt;/);
  assert.match(html, /data-open-private-report="report-a"/);
  assert.match(
    renderPrivateEditor({
      path: "/model.gguf",
      current: { status: "running" },
    }),
    /data-private-start disabled/,
  );
  assert.match(
    renderPrivateRunning({
      current: { status: "failed", phase: "Model failed to load" },
    }),
    /Model failed to load/,
  );
});
test("Token state renders failure retry and never serializes credentials", async () => {
  const { renderHf } = await import("./hfCredentials.js");
  assert.match(renderHf({ state: { saved: true } }), /Remove token/);
  assert.match(renderHf({ error: "Read failed" }), /data-hf-retry /);
  assert.doesNotMatch(
    renderHf({ state: { saved: true, token: "sensitive-value" } }),
    /sensitive-value/,
  );
});

test("Library renders native Unix-second timestamps and rejects malformed dates", () => {
  const used = 1791637200;
  const render = value => renderLibrary({downloads: [{name: "Managed", last_used_at: value}]});
  assert.ok(render(used).includes("Last used " + new Date(used * 1000).toLocaleDateString()));
  assert.match(render("invalid"), /Last used unavailable/);
  assert.match(render(null), /Last used unavailable/);
});

test("Unconnected Home keeps connection action when pause read fails", () => {
  assert.equal(homePresentation({ paired: false, admissionError: true }).target, "connect");
  assert.equal(homePresentation({ ...ready, admissionError: true }).target, "pause-retry");
  assert.equal(homePresentation({ paired: false, admissionError: true, privateRunning: true }).target, "run");
  assert.equal(homePresentation({ paired: false, admissionError: true, privateFailed: true }).target, "run");
});
test("GGUF display formatting preserves exact names and unverified quantization", () => {
  assert.equal(modelDisplayName("Llama-3.2-3B-Q4_K_M.gguf"), "Llama 3.2 3B · Q4_K_M");
  assert.equal(modelDisplayName("Qwen3.5-4B-Q4_K_M.gguf"), "Qwen3.5 4B · Q4_K_M");
  assert.equal(modelDisplayName("model.safetensors"), "model.safetensors");
  const html = renderLibrary({ found: [{ name: "Llama-3.2-3B-Q4_K_M.gguf", path: "/local/a.gguf" }] });
  assert.match(html, /Llama 3.2 3B · Q4_K_M/);
  assert.match(html, /<p>Llama-3.2-3B-Q4_K_M\.gguf<\/p>/);
  assert.match(html, /Quant unverified/);
});
test("Unconnected machine field explains why naming is unavailable", () => {
  assert.match(renderMachine({}), /Connect this machine to name it/);
  assert.match(renderMachine({}), /<h2>Machine name<\/h2>/);
  assert.match(renderMachine({}), /<input[^>]*disabled/);
  assert.match(renderMachine({ key: "runner|hub", name: "My Mac" }), /value="My Mac" >/);
  // A name would go to the other connection's machine.
  assert.match(renderMachine({ key: "runner|hub", name: "My Mac", held: true }), /value="My Mac" disabled>/);
});
test("Settings has one Hugging Face heading after token hydration", async () => {
  const { renderHf } = await import("./hfCredentials.js");
  const html = renderSettings({ components: { hf: { state: {}, render: renderHf } } });
  assert.equal((html.match(/<h2[^>]*>Hugging Face<\/h2>/g) || []).length, 1);
});
test("Home offers a llama.cpp update beside the main action, not instead of it", () => {
  assert.match(renderHome(ready), /data-home-runtime-update hidden/);
  const html = renderHome({ ...ready, runtimeUpdate: "A newer llama.cpp is ready: <v1.2.0>" });
  assert.doesNotMatch(html, /data-home-runtime-update hidden/);
  assert.match(html, /Choose a benchmark in Hub/);
  assert.match(html, /&lt;v1\.2\.0&gt;/);
  assert.match(html, /data-install-runtime-update[^>]*>Update llama\.cpp</);
  // Switching builds under a running benchmark would invalidate it.
  for (const busy of [{ running: true }, { privateRunning: true }, { runtimeInstalling: true }])
    assert.match(renderHome({ ...ready, ...busy, runtimeUpdate: "x" }), /data-install-runtime-update[^>]*disabled/);
});

test("the ready hero speaks of a run on screen only as far as Hub has confirmed it", () => {
  const ready = { paired: true, verified: true, runtimeAvailable: true, listening: true };
  // Nothing on screen: the next step is in Hub.
  assert.equal(homePresentation(ready).action, "Choose a benchmark in Hub");
  assert.equal(homePresentation({ ...ready, savedRun: "" }).action, "Choose a benchmark in Hub");
  // Hub confirmed the run as queued: point at that run, not at Hub.
  const queued = homePresentation({ ...ready, savedRun: "queued" });
  assert.deepEqual([queued.title, queued.action, queued.target], ["Ready", "View queued run", "run"]);
  assert.match(queued.sentence, /is queued for this machine/);
  // Not confirmed, or held in Hub: still point at the run, and never call it queued.
  for (const savedRun of ["unconfirmed", "hub"]) {
    const other = homePresentation({ ...ready, savedRun });
    assert.deepEqual([other.title, other.action, other.target], ["Ready", "View current run", "run"], savedRun);
    assert.doesNotMatch(other.sentence, /is queued for this machine|Choose a benchmark/, savedRun);
  }
  // Not listening: a run cannot start until it is. A run Hub holds needs Hub first.
  const idle = { ...ready, listening: false };
  assert.equal(homePresentation({ ...idle, savedRun: "queued" }).action, "Start listening");
  assert.equal(homePresentation({ ...idle, savedRun: "unconfirmed" }).action, "Start listening");
  assert.equal(homePresentation({ ...idle, savedRun: "hub" }).action, "View current run");
  // States that need attention first still come first.
  assert.equal(homePresentation({ ...ready, savedRun: "queued", running: true }).title, "Running");
  assert.notEqual(homePresentation({ ...ready, savedRun: "queued", authFailure: true }).title, "Ready");
});

test("The library and Storage give one file the same size in the same unit", () => {
  const size = 2_800_000_000;
  const row = renderLibrary({ downloads: [{ name: "a.gguf", artifact_id: "a", managed: true, size_bytes: size }] });
  const storage = renderStorage({ saved: { managed_bytes: size, limit_bytes: 50 * 1024 ** 3, limit_gb: 50, kept_bytes: 0, reserved_bytes: 0, disk_free_bytes: size } });
  assert.match(row, / · 2\.6 GiB · /);
  assert.match(storage, />2[.,]6 GiB in InferGrade downloads</);
  assert.doesNotMatch(row + storage, /\d (GB|MB|KB)\b/);
  assert.match(renderLibrary({ found: [{ name: "b.gguf", size_bytes: 40_000_000 }] }), / · 38 MiB · /);
});

test("The live log can be reached and scrolled from the keyboard", () => {
  assert.match(renderActivity({}), /<pre data-log-output tabindex="0" role="region" aria-label="Live Runner logs">/);
});

test("Unconnected Home explains benchmarks, and connected Home shows results", () => {
  const shown = (html, part) => !new RegExp(`<div data-home-${part} hidden>`).test(html);
  const before = renderHome({ paired: false, pairingRead: "known" });
  assert.ok(shown(before, "steps") && !shown(before, "results"));
  assert.match(before, /How benchmarks work<\/h2><ol class="steps"><li>Approve this machine in your browser\.<\/li><li>Choose a model and a task in Hub\.<\/li><li>Runner downloads the model if needed, runs it here and sends the result to Hub\./);
  assert.match(before, /Check a model offline/);
  // Before the saved connection is read, if it cannot be read, once connected, and on a machine
  // that only has to reconnect, the steps stay out of the way.
  const unpaired = { paired: false, pairingRead: "known" };
  for (const state of [{}, { paired: false }, { paired: false, pairingRead: "pending" }, { paired: false, pairingRead: "failed" }, ready, { ...ready, authFailure: true }, { ...unpaired, authFailure: true }, { ...unpaired, connectedBefore: true }])
    assert.ok(!shown(renderHome(state), "steps") && shown(renderHome(state), "results"));
});
test("A saved connection that cannot be read is not called unconnected", () => {
  const failed = { paired: false, pairingRead: "failed" };
  assert.deepEqual([homePresentation(failed).title, homePresentation(failed).action, homePresentation(failed).target], ["Needs attention", "Try again", "pairing-retry"]);
  assert.match(homePresentation(failed).sentence, /Could not read this machine’s saved connection\. Allow access/);
  assert.match(homePresentation({ ...failed, pairingRetrying: true }).sentence, /^Checking/);
  assert.equal(homePresentation({ ...failed, paused: true }).target, "pairing-retry");
  assert.equal(homePresentation({ ...failed, privateRunning: true }).target, "run");
  assert.equal(homePresentation({ ...ready, pairingRead: "known" }).title, "Ready");
});
test("Home says that connecting is under way, and a failed run does not hide it", () => {
  const unpaired = { paired: false, pairingRead: "known" };
  const approval = homePresentation({ ...unpaired, connecting: "approval" }), busy = homePresentation({ ...unpaired, connecting: "busy" });
  assert.deepEqual([approval.title, approval.action, approval.target], ["Connecting", "Show the code", "connecting"]);
  assert.match(approval.sentence, /in your browser/);
  assert.deepEqual([busy.title, busy.target], ["Connecting", "wait"]);
  // Work that is running is said first.
  assert.equal(homePresentation({ ...unpaired, connecting: "approval", privateRunning: true }).target, "run");
  // Without a connection the stopped run is not the next step.
  for (const stopped of [{ runStopped: true }, { failed: true, hasRun: true }]) {
    assert.equal(homePresentation({ ...unpaired, ...stopped }).target, "connect");
    assert.equal(homePresentation({ ...ready, ...stopped }).target, "run");
  }
});
test("Pausing before connecting keeps Connect as the next step", () => {
  const early = homePresentation({ paired: false, paused: true });
  assert.equal(early.target, "connect");
  assert.match(early.sentence, /New jobs stay paused until you resume them\./);
  assert.equal(homePresentation({ ...ready, paused: true }).target, "resume");
  assert.doesNotMatch(homePresentation({ paired: false }).sentence, /paused/);
  assert.match(renderAdmission({ paused: false }), /<input aria-describedby="pause-help"[^>]*aria-label="Pause new benchmarks"/);
});
test("Home lists models once, says where each is from, and never calls an unread folder empty", () => {
  const model = (name, source) => ({ name, source });
  const both = homeModels({ downloadedModels: [model("a.gguf", "InferGrade")], localModels: [model("<b>.gguf", "LM Studio"), model("c.gguf", "Local folder"), model("d.gguf", "Local folder")] });
  assert.match(both, /a\.gguf<\/span> <span class="meta">InferGrade/);
  assert.match(both, /&lt;b&gt;\.gguf<\/span> <span class="meta">LM Studio/);
  assert.doesNotMatch(both, /d\.gguf/);
  assert.match(both, /and 1 more/);
  assert.match(homeModels({ downloadedModels: [], localModels: [] }), /No model files found\./);
  assert.match(homeModels({ downloadedModels: [] }), /Checking for model files/);
  assert.match(homeModels({ downloadedModels: [], localUnread: true }), /could not be read/);
  assert.doesNotMatch(homeModels({ downloadedModels: [], localModels: [], downloadsUnread: true }), /No model files/);
  assert.doesNotMatch(renderHome({ downloadedModels: [model("a.gguf", "InferGrade")] }), /Already on this machine/);
});
test("Clear is offered only for a known download that is not kept", () => {
  const file = { managed: true, keep: false, artifact_id: "a" };
  const clear = (downloads, more) => canClearDownloads({ library: { downloads }, ...more });
  assert.equal(clear([file]), true);
  assert.equal(clear([{ ...file, keep: true }, file]), true);
  for (const other of [{ ...file, keep: true }, { ...file, managed: false }, { ...file, artifact_id: "" }, { managed: true, artifact_id: "a" }])
    assert.equal(clear([other]), false);
  assert.equal(clear([]), false);
  assert.equal(canClearDownloads({}), false);
  // After a failed read the list may be old.
  assert.equal(clear([file], { cacheError: true }), false);
  assert.match(renderModels({ library: { downloads: [] } }), /data-clear-model-cache[^>]*hidden/);
  assert.doesNotMatch(renderModels({ library: { downloads: [file] } }), /data-clear-model-cache[^>]*hidden/);
});
test("An empty library is said once, after both lists have been read", () => {
  const empty = /No models found\. A benchmark downloads the model it needs\. You can also add a folder you already use\./;
  assert.match(renderLibrary({ found: [], downloads: [] }), empty);
  for (const unread of [{}, { found: [] }, { downloads: [] }]) assert.doesNotMatch(renderLibrary(unread), /No models/);
  const status = payload => renderDiscovery({ payload }).match(/data-discovery-status role="status">([^<]*)</)[1];
  assert.equal(status({ files: [], folders: [], scan_complete: true }), "");
  // A folder the reader added, or one that could not be read, still gets an answer.
  assert.equal(status({ files: [], folders: ["/models"], scan_complete: true }), "No local models found.");
  assert.equal(status({ files: [], folders: [], scan_complete: false }), "No local models found; some folders could not be fully scanned.");
  assert.match(renderModels({ cacheStatus: "" }), /data-model-cache-status role="status"><\/p>/);
  // Nothing tracks when another app last used its own file.
  assert.doesNotMatch(renderLibrary({ found: [{ name: "a.gguf" }] }), /Last used/);
});

test("after a failed run Home says that it did not finish and leads to the reason", () => {
  const listening = { paired: true, listening: true, runtimeAvailable: true, verified: true, hasRun: true, failed: true, runStopped: true };
  const shown = homePresentation(listening);
  assert.equal(shown.title, "Needs attention");
  assert.equal(shown.sentence, "The last benchmark did not finish. The reason is below.");
  assert.equal(shown.action, "See why");
  assert.equal(shown.target, "run");
  // Something else that failed is not blamed on the run on screen.
  assert.doesNotMatch(homePresentation({ ...listening, runStopped: false }).sentence, /benchmark did not finish/);
  // A cause with its own next step comes first. Neither sentence claims more than is known.
  assert.equal(homePresentation({ ...listening, lowDisk: true }).target, "models");
  assert.match(homePresentation({ ...listening, lowDisk: true }).sentence, /could not write to this disk/);
  assert.equal(homePresentation({ ...listening, needsHf: true }).target, "token");
  assert.match(homePresentation({ ...listening, needsHf: true }).sentence, /Hugging Face refused/);
});

test("a stopped run can be dismissed, and the button is there only then", () => {
  assert.match(renderHome({}), /data-assignment-dismiss[^>]*hidden/);
});

test("Home says what this machine knows after it is opened again, and one press starts it", () => {
  const opened = { paired: true, verified: false, listening: false };
  // Nothing has been looked at yet, so nothing is called missing.
  for (const state of [{ ...opened, runtimeAvailable: false, runtimeRead: false }, { ...opened, runtimeAvailable: true, runtimeRead: true }]) {
    const home = homePresentation(state);
    assert.deepEqual([home.title, home.action, home.target], ["Not listening", "Start listening", "listen"]);
  }
  assert.equal(homePresentation({ ...opened, runtimeAvailable: false, runtimeRead: true }).action, "Make ready");
});

test("setting up the engine is work in progress, and its failure can be tried again on Home", () => {
  const state = { paired: true, runtimeAvailable: false, runtimeRead: true };
  assert.equal(homePresentation({ ...state, runtimeInstalling: true, checking: true }).title, "Setting up");
  assert.equal(homePresentation({ ...state, checking: true, engineFailure: "old" }).title, "Checking");
  for (const busy of [{ runtimeInstalling: true }, { checking: true }]) assert.match(renderHome({ ...state, ...busy }), /data-action="wait" aria-disabled="true"/);
  const failed = homePresentation({ ...state, engineFailure: "a <b> reason", failed: true });
  assert.deepEqual([failed.sentence, failed.action, failed.target], ["a &lt;b&gt; reason", "Try again", "ready"]);
  // An update of an engine that works does not take this machine's state away.
  assert.equal(homePresentation({ ...ready, runtimeInstalling: true }).title, "Ready");
  assert.doesNotMatch(renderHome(ready), /aria-disabled/);
});

test("without contact Home does not say which side is down, or that a connection is needed first", () => {
  assert.match(homePresentation({ ...ready, offline: true }).sentence, /^Cannot reach InferGrade\. Runner keeps trying/);
  assert.match(homePresentation({ ...ready, listening: false, offline: true }).sentence, /Check your internet connection/);
  assert.equal(homePresentation({ ...ready, offline: true, running: true }).title, "Running");
  assert.equal(homePresentation({ paired: false, offline: true }).title, "Connect this machine");
});

test("a failed connection leaves connecting as the next step", () => {
  assert.equal(homePresentation({ paired: false, failed: true }).action, "Connect in browser");
  assert.equal(homePresentation({ paired: false, failed: true, hasRun: true }).action, "Review current run");
  assert.equal(homePresentation({ paired: true, failed: true }).action, "Review settings");
  assert.equal(homePresentation({ paired: false, failed: true, authFailure: true }).action, "Reconnect in browser");
});

test("a token saved while listening says when it counts", async () => {
  const { renderHf } = await import("./hfCredentials.js");
  assert.match(renderHf({ state: { saved: true }, notYet: true }), /Saved\. To use it, stop listening and start again\./);
  assert.doesNotMatch(renderHf({ state: { saved: true } }), /stop listening/);
  // A token from the environment is used instead, and starting again does not change that.
  assert.doesNotMatch(renderHf({ state: { saved: true, environment_override: true }, notYet: true }), /stop listening/);
  assert.match(renderHf({ state: { saved: true }, notYet: true, error: "Read failed" }), /Read failed/);
});

test("Home says what is under way before what was wrong when it began", () => {
  const paired = { paired: true, pairingRead: "known", runtimeAvailable: true, runtimeRead: true, verified: true };
  const trouble = { lowDisk: true, needsHf: true, offline: "unreachable", engineFailure: "x", listenerEnded: "later", runStopped: true };
  assert.equal(homePresentation({ ...paired, ...trouble, starting: true }).title, "Starting");
  assert.equal(homePresentation({ ...paired, ...trouble, checking: true }).title, "Checking");
  assert.equal(homePresentation({ ...paired, ...trouble, starting: true }).target, "wait");
  assert.equal(homePresentation({ ...paired, ...trouble, starting: true, runtimeAvailable: false, runtimeInstalling: true }).title, "Setting up");
  // A machine that is not connected cannot be starting, and a refused connection is news at any time.
  assert.equal(homePresentation({ starting: true, pairingRead: "known" }).title, "Connect this machine");
  assert.equal(homePresentation({ ...paired, starting: true, authFailure: true }).target, "connect");
});

test("Home tells apart listening that ended, listening that could not start, and a pause", () => {
  const state = { paired: true, pairingRead: "known", runtimeAvailable: true, runtimeRead: true, verified: true };
  const later = homePresentation({ ...state, listenerEnded: "later" }), start = homePresentation({ ...state, listenerEnded: "start" });
  assert.match(later.sentence, /^Listening stopped by itself\./);
  assert.match(start.sentence, /^Listening could not start\./);
  for (const home of [later, start]) {
    assert.equal(home.target, "listen");
    assert.match(home.sentence, /Activity, under Live Runner logs\.$/);
  }
  assert.doesNotMatch(homePresentation(state).sentence, /by itself|could not/);
  // Why a benchmark stopped comes first: it says more than that listening ended.
  assert.equal(homePresentation({ ...state, listenerEnded: "later", runStopped: true }).target, homePresentation({ ...state, runStopped: true }).target);
});

test("Home blames neither the machine nor its network for an answer that says Hub is in trouble", () => {
  const state = { paired: true, pairingRead: "known", runtimeAvailable: true, runtimeRead: true };
  assert.match(homePresentation({ ...state, offline: "unanswered" }).sentence, /nothing is wrong on this machine/);
  assert.match(homePresentation({ ...state, offline: "unreachable" }).sentence, /Check your internet connection/);
  assert.match(homePresentation({ ...state, offline: "unanswered", listening: true }).sentence, /Runner keeps trying/);
});

test("Home does not say that a benchmark failed when its result may have arrived", () => {
  const state = { paired: true, pairingRead: "known", runtimeAvailable: true, runtimeRead: true, verified: true };
  assert.match(homePresentation({ ...state, runStopped: true }).sentence, /did not finish/);
  assert.doesNotMatch(homePresentation({ ...state, runStopped: "unconfirmed" }).sentence, /did not finish|failed/);
});

test("half of a saved connection asks to reconnect, and a new machine to connect", () => {
  const half = homePresentation({ paired: false, connectedBefore: true, pairingRead: "known" });
  assert.equal(half.title, "Needs attention");
  assert.equal(half.target, "connect");
  assert.equal(homePresentation({ paired: false, connectedBefore: false, pairingRead: "known" }).title, "Connect this machine");
});

test("Home says what somebody has just asked for, for as long as it takes", () => {
  for (const state of [{ running: true }, { offline: "unreachable" }, { paused: true }, { starting: true }]) {
    const stopping = homePresentation({ paired: true, listening: true, ...state, stopping: true });
    assert.deepEqual([stopping.title, stopping.target], ["Stopping", "wait"]);
  }
  const updating = homePresentation({ paired: true, updating: true });
  assert.deepEqual([updating.title, updating.target], ["Updating", "wait"]);
});
test("every next step that Home can offer is one that its button knows", () => {
  const read = (file) => readFileSync(new URL(file, import.meta.url), "utf8"), main = read("./main.js");
  const button = main.slice(main.indexOf("document.querySelector('[data-home-primary]').onclick"), main.indexOf("const privateBenchmark="));
  const targets = new Set([...read("./desktopViews.js").matchAll(/^\s+target: (.*),$/gm)].flatMap(([, value]) => [...value.replace(/^.*\?/, "").matchAll(/"([a-z-]+)"/g)].map(([, name]) => name)));
  assert.ok(targets.size > 10 && targets.has("settings"));
  // What is left over is the run on Home.
  targets.delete("run");
  for (const target of targets) assert.ok(button.includes(`action==='${target}'`), target);
});
