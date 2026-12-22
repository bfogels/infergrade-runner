import test from "node:test";
import assert from "node:assert/strict";
import {
  renderHome,
  renderModels,
  renderActivity,
  renderSettings,
  homePresentation,
  escapeHtml,
  renderLibrary,
  modelDisplayName,
} from "./desktopViews.js";
import { renderStartup, renderGpu, renderAdmission, renderMachine, renderStorage } from "./settingViews.js";
import { renderActivityList } from "./activityView.js";
import { renderHomeResults } from "./homeResults.js";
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
  assert.match(renderMachine({ key: "runner|hub", name: "My Mac" }), /value="My Mac"/);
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
