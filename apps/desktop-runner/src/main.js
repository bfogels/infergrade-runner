import {initPrivateBenchmark} from './privateBenchmark.js';
import {initFinishNotifications} from './finishNotifications.js';
import {initStartupSettings} from './startupSettings.js';
import {initAdmissionSettings} from './admissionSettings.js';
import { initIndexJobs } from './indexJobs.js';
import {initGpuSettings} from './gpuSettings.js';
import {initStorageControls} from './storageControls.js';
import { askFirst } from './askFirst.js';
import { inTurn } from './ownChecks.js';
import {initMachineSettings} from './machineSettings.js';
import {initBackgroundSettings,listenerEventMatches} from './backgroundSettings.js';
import { initModelDiscovery, selectableLocalModel } from './modelDiscovery.js';
import {initHfCredentials} from './hfCredentials.js';
import { initDesktopActivity, activityRunUrl } from './desktopActivity.js';
import { activityResultUrl } from './activityResults.js';
import { initHomeResults, listenerConnectionMatches } from './homeResults.js';
import { createHubRun } from "./hubRun.js";
import "./styles.css";
import {pageState,setPageState} from "./desktopState.js";
import {devicePairingController} from "./devicePairing.js";
import {initDesktopNavigation,showDesktopPage,updateHome,openModelCheck,showLog,keepLogInView} from "./desktopNavigation.js";
import { canClearDownloads, modelDisplayName, modelSource } from './desktopViews.js';
import { createLatestRead } from './latestRead.js';
initDesktopNavigation();
import packageInfo from "../package.json";
import {
  assignmentClockTransition,
  assignmentEventRecovery,
  assignmentFailureRecovery,
  assignmentPreflightPresentation,
  assignmentStageStates,

  assignmentStopped,


  assignmentWaiting,
  assignmentUnconfirmed,
  huggingFaceRefused,
  stoppedForSpace,
  stoppedRunStays,
  savedRunPanel,
  savedRunStanding,
  assignmentTitleFromRunId,
  catalogRuntimeRepairRequirement,
  connectionEndedLine,
  desktopReadinessPresentation,
  displayCacheArtifactName,
  endedWithListener,
  engineFailureMessage,
  firstRunHandoffFromDeepLink,
  firstRunHandoffFromParams,
  handoffListenerStartDisposition,
  hubAuthenticationFailure,
  hubContactFromLine,
  assignmentUnderWay,
  connectionFailure,
  hubLacksRun,
  hubTrouble,
  resultUnconfirmed,
  isPairingIntentDeepLink,
  normalizeDesktopApiUrl,
  observedRuntimeHandoffFromDeepLink,
  observedRuntimeUploadPresentation,
  pairingFailureMessage,
  requiredDesktopReadinessFailure,
  shouldPreserveObservedRuntimeStatus,
  shouldPreserveActiveAssignment,
  shouldClearCompletedHandoff,
  shouldAppendAssignmentEventLog,
  userSafeStartFailure,
  connectingFailure,
  connectionLines,
  stopTakes,
  userSafeUpdateFailure,
  runtimeUpdateNotice,
  serialTasks,
  formatBytes,
} from "./desktopHelpers.js";

const SIDECAR_NAME = "binaries/infergrade-sidecar";
const API_URL_STORAGE_KEY = "infergrade.runner.apiUrl";
// The name that Hub gave last, and the connection it was for.
const MACHINE_NAME_STORAGE_KEY = "infergrade.runner.machineName";
const FIRST_RUN_HANDOFF_RUN_ID_STORAGE_KEY = "infergrade.runner.firstRun.runId";
const FIRST_RUN_HANDOFF_WORKER_ID_STORAGE_KEY = "infergrade.runner.firstRun.workerId";
const THEME_STORAGE_KEY = "infergrade.runner.theme";
const APP_VERSION_FALLBACK = packageInfo.version;
const UPDATE_EXPECTED_VERSION_KEY = "infergrade.runner.update.expectedVersion";
let updateDownloadBytes = 0;
let updateDownloadLength = 0;
let appUpdateBusy = false;
let appUpdateInstalled = false;
let updateClosesApp = false;
// From the press on Install until the app closes, where the installation closes it. Nothing starts meanwhile.
let closingForUpdate = false;
// Why nothing can begin on this machine now, or nothing.
const heldBack = () => closingForUpdate ? "Not started, because an update was being installed. Try again if Runner is still open." : "";
let nativeFirstRunBusy = false;

const UPDATE_STATUS = "Open the signed desktop app to check for verified updates.";

const form = document.querySelector("[data-runner-form]");
const startButtons = [...document.querySelectorAll("[data-start-runner]")];
const stopButtons = [...document.querySelectorAll("[data-stop-runner]")];
const pairButton = document.querySelector("[data-pair-runner]");
const resetPairingButtons = [...document.querySelectorAll("[data-reset-pairing]")];
const clearLogsButton = document.querySelector("[data-clear-logs]");
const themeChoiceButtons = [...document.querySelectorAll("[data-theme-choice]")];
const runtimePlanButton = document.querySelector("[data-runtime-plan]");
const setupRuntimeButton = document.querySelector("[data-setup-runtime]");
const setupRuntimeStatus = document.querySelector("[data-setup-runtime-status]");
const runtimeInstallManagedButton = document.querySelector("[data-runtime-install-managed]");
const runtimeReinstallManagedButton = document.querySelector("[data-runtime-reinstall-managed]");
const runtimeRemoveSelectedButton = document.querySelector("[data-runtime-remove-selected]");
const runtimeSelectExistingButton = document.querySelector("[data-runtime-select-existing]");
const runtimeBrowseExistingButton = document.querySelector("[data-runtime-browse-existing]");
const runtimeCatalogRefreshButton = document.querySelector("[data-runtime-catalog-refresh]");
const runtimeCatalogInstallButton = document.querySelector("[data-runtime-catalog-install]");
const runtimeCatalogSelect = document.querySelector('[name="runtimeCatalogTarget"]');
const runtimeCatalogStatus = document.querySelector("[data-runtime-catalog-status]");
const runtimeTools = document.querySelector("[data-runtime-tools]");
const refreshModelCacheButton = document.querySelector("[data-refresh-model-cache]");
const clearModelCacheButton = document.querySelector("[data-clear-model-cache]");
const downloadStarterGgufButton = document.querySelector("[data-download-starter-gguf]");
const runtimeIdInput = document.querySelector('[name="runtimeId"]');
const firstRunModelPathInput = document.querySelector('[name="firstRunModelPath"]');
const firstRunRuntimePathInput = document.querySelector('[name="firstRunRuntimePath"]');
const firstRunUploadRunIdInput = document.querySelector('[name="firstRunUploadRunId"]');
const firstRunUploadWorkerIdInput = document.querySelector('[name="firstRunUploadWorkerId"]');
const firstRunStartButton = document.querySelector("[data-first-run-start]");
const firstRunAgainButton = document.querySelector("[data-first-run-again]");
const firstRunAnotherModelButton = document.querySelector("[data-first-run-another-model]");
const retryFirstRunUploadButton = document.querySelector("[data-retry-first-run-upload]");
const copyArtifactPathButton = document.querySelector("[data-copy-artifact-path]");
const copySupportSummaryButton = document.querySelector("[data-copy-support-summary]");
const firstRunStatus = document.querySelector("[data-first-run-status]");
const firstRunHandoffStatus = document.querySelector("[data-first-run-handoff-status]");
const runnerSelfTestButton = document.querySelector("[data-runner-self-test]");
const checkUpdateButton = document.querySelector("[data-check-update]");
const installUpdateButton = document.querySelector("[data-install-update]");
const relaunchUpdateButton = document.querySelector("[data-relaunch-update]");
const readinessCheckButton = document.querySelector("[data-readiness-check]");
const repairPairingButton = document.querySelector("[data-repair-pairing]");
const openHubButtons = [...document.querySelectorAll("[data-open-hub]")];
const viewLogsButton = document.querySelector("[data-view-logs]");
const appVersion = document.querySelector("[data-app-version]");
const updateChannel = document.querySelector("[data-update-channel]");
const updateStatus = document.querySelector("[data-update-status]");
const updateActions = document.querySelector("[data-update-actions]");
const updateAvailable = document.querySelector("[data-update-available]");
const updateDetail = document.querySelector("[data-update-detail]");
const runnerCliVersion = document.querySelector("[data-runner-cli-version]");
const runtimeRunnerVersion = document.querySelector("[data-runtime-runner-version]");
const nativeSuiteStatus = document.querySelector("[data-native-suite-status]");
const hubConnectionStatus = document.querySelector("[data-hub-connection-status]");
const pairingReadinessStatus = document.querySelector("[data-pairing-readiness-status]");
const runtimeLlamaStatus = document.querySelector("[data-runtime-llama-status]");
const containerRuntimeStatus = document.querySelector("[data-container-runtime-status]");
const modelCacheStatus = document.querySelector("[data-model-cache-status]");
const modelCacheList = document.querySelector("[data-model-cache-list]");
const modelCachePagination = document.querySelector("[data-model-cache-pagination]");
const modelCachePreviousButton = document.querySelector("[data-model-cache-previous]");
const modelCacheNextButton = document.querySelector("[data-model-cache-next]");
const modelCachePageLabel = document.querySelector("[data-model-cache-page]");
const modelPathStatus = document.querySelector("[data-model-path-status]");
const modelPreflightStatus = document.querySelector("[data-model-preflight-status]");
const firstRunStepNodes = new Map(
  [...document.querySelectorAll("[data-first-run-step]")].map((node) => [node.dataset.firstRunStep, node])
);
const statusText = document.querySelector("[data-runner-status]");
const statusDot = document.querySelector("[data-status-dot]");
const pairState = document.querySelector("[data-pair-state]");
const tokenState = document.querySelector("[data-token-state]");
const logOutput = document.querySelector("[data-log-output]");
const primaryStateTitle = document.querySelector("[data-primary-state-title]");
const primaryStateMessage = document.querySelector("[data-primary-state-message]");
const readyMark = document.querySelector("[data-ready-mark]");
const hubUrlDisplay = document.querySelector("[data-hub-url-display]");
const readinessFacts = new Map(
  [...document.querySelectorAll("[data-readiness-fact]")].map((node) => [node.dataset.readinessFact, node])
);
const backendRuntimeStatus = document.querySelector("[data-backend-runtime-status]");
const backendTokenStatus = document.querySelector("[data-backend-token-status]");
const backendTokenRow = document.querySelector('[data-backend-row="token"]');
const backendReconnectStatus = document.querySelector("[data-backend-reconnect-status]");
const backendReconnectRow = document.querySelector('[data-backend-row="reconnect"]');
const backendContainerStatus = document.querySelector("[data-backend-container-status]");
const backendTitle = document.querySelector("[data-backend-title]");
const backendPlatformStatus = document.querySelector("[data-backend-platform-status]");
const supportDetails = document.querySelector("[data-support-details]");
const logDisclosure = document.querySelector(".log-disclosure");
const lastCheckLabel = document.querySelector("[data-last-check-label]");
const listenerTitle = document.querySelector("[data-listener-title]");
const listenerMessage = document.querySelector("[data-listener-message]");
const listenerStatusMark = document.querySelector("[data-listener-status-mark]");
const assignmentPanel = document.querySelector("[data-assignment-panel]");
const assignmentKicker = document.querySelector("[data-assignment-kicker]");
const assignmentTitle = document.querySelector("[data-assignment-title]");
const assignmentDescription = document.querySelector("[data-assignment-description]");
const assignmentProgressWrap = document.querySelector("[data-assignment-progress-wrap]");
const assignmentPhase = document.querySelector("[data-assignment-phase]");
const assignmentTime = document.querySelector("[data-assignment-time]");
const assignmentProgressBar = document.querySelector("[data-assignment-progress-bar]");
const assignmentStages = [...document.querySelectorAll("[data-assignment-stage]")];
const assignmentCheck = document.querySelector("[data-assignment-check]");
const assignmentStartListeningButton = document.querySelector("[data-assignment-start-listening]");
const assignmentInstallRuntimeButton = document.querySelector("[data-assignment-install-runtime]");
const assignmentDismissButton = document.querySelector("[data-assignment-dismiss]");
const assignmentOpenHubButton = document.querySelector("[data-assignment-panel] [data-open-hub]");
const observedRuntimeEndpointInput = document.querySelector('[name="observedRuntimeEndpoint"]');
const observedRuntimeStartButton = document.querySelector("[data-observed-runtime-start]");
const observedRuntimeOpenHubButton = document.querySelector("[data-observed-runtime-open-hub]");
const observedRuntimeStatus = document.querySelector("[data-observed-runtime-status]");

let childProcess = null;
let logLines = [];
let tauriInvoke = null;
let tauriListen = null;
let runnerListenerEventsReady = false;
let firstRunEventsReady = false;
let runnerStartupLines = [];
let runnerStartupWaiters = [];
let lastAssignmentEventType = "";
let pendingUpdate = null;
let lastNormalizedApiUrl = "https://api.infergrade.com/";
let llamaRuntimeReadiness = "Inspect the plan before running local llama.cpp jobs.";
let llamaRuntimeUpdate = "";
let llamaRuntimeUpdateId = null;
let llamaRuntimeInstalling = false;
// Every runtime install goes through this queue, whichever button started it.
const queueRuntimeInstall = serialTasks((busy) => {
  llamaRuntimeInstalling = busy;
  setRuntimeActionDisabled(busy);
  renderLocalReadinessChecklist();
});
// Decisions about what to install must see the result of installs already under way.
const runtimeInstallsSettled = () => queueRuntimeInstall(() => null);
let nativeSuiteReadiness = "Run a readiness check to verify local execution for Hub-assigned work.";
let containerRuntimeReadiness = "Docker and Podman only unlock advanced sandboxed benchmarks.";
let modelPathReadiness = "Download the public starter model above, or paste a local GGUF path.";
const PREFLIGHT_PENDING_CLAIM =
  "Pending claim: Runner Core will verify exact artifact bytes, bind an immutable runtime, and load the model before scoring.";
const PREFLIGHT_NOTHING_TO_CLAIM = "Waiting for a claimable Hub assignment. No model compatibility evidence exists yet.";
let modelPreflightReadiness = "Waiting for a Hub assignment. Exact artifact and model-load checks run before scoring.";
let llamaRuntimeAvailable = false;
// False until this machine has been looked at. Before that, nothing is known to be missing.
let llamaRuntimeRead = false;
let readinessChecking = false;
let runtimeCatalogPayload = null;
let modelCachePayload = null;
let modelCachePage = 0;
let savedTokenAvailable = false;
let runnerProfileAvailable = false;
// "pending" until the saved connection has been read, then "known" or "failed". Only a
// known answer can say that this machine is not connected.
let pairingRead = "pending";
let pairingRetrying = false;
const pairingReads = createLatestRead();
const modelCacheReads = createLatestRead();
let desktopActivity = null;
let homeResults = null;
let finishNotifications = null;
let desktopConnectionKey = "", savedConnectionKey = "";
// Another program can save a different connection while this machine listens.
const connectionReplaced = () => Boolean(childProcess?.connectionKey && savedConnectionKey && savedConnectionKey !== childProcess.connectionKey);
function setDesktopConnectionKey(next) {
  savedConnectionKey = next;
  // What listens goes on with the connection it began with, and so does what is on screen about it.
  if (connectionReplaced()) {
    desktopMachineSettings?.settle();
    return;
  }
  // Listening began before the saved connection could be read. It is this one, and so is what it has done since.
  const listensWithIt = Boolean(next && childProcess && !childProcess.connectionKey);
  if (listensWithIt) childProcess.connectionKey = next;
  if (desktopConnectionKey !== next && listensWithIt) desktopConnectionKey = next;
  else if (desktopConnectionKey !== next) {
    desktopConnectionKey = next;
    recentCompletion = null;
    // Why a run stopped can be that the connection ended. It stays until somebody has read it.
    if (stoppedRunOnScreen()) renderPrimaryReadiness();
    else renderAssignmentIdle();
  }
  homeResults?.setConnectionKey(next);
  finishNotifications?.setConnectionKey(next);
  desktopActivity?.setConnectionKey(next);
  desktopMachineSettings?.setConnectionKey(next);
}
let desktopMachineSettings = null;
let hfCredentials = null;
let hubConnectionVerified = false;
// Whether listening ends because somebody asked for it.
let listenerStopAsked = false;
// What the native side last said of capability index jobs.
let indexState = null;
// Why llama.cpp could not be set up, until the next try.
let engineFailure = "";
// The stop that is under way, and the listener it is for.
let listenerStop = { of: null, done: null, failed: null };
// From the press on Start listening until the listener says that Hub has it, or ends.
let listenerStarting = false;
// How listening ended when nobody asked for it: "start" before Hub had it, "later" after that.
let listenerEnded = "", listenerEndings = 0;
// Why it could not start, for Settings.
let listenerTrouble = "";
function listeningEnded(how) {
  listenerEnded = how;
  listenerEndings += 1;
}
// A pasted code is being redeemed, or listening is starting with it.
let codePairing = false;
let browserPairing = null, devicePairingCompleting = false, devicePairingStatus = "";
// The saved connection is being removed.
let removingConnection = false;
const connecting = () => codePairing || devicePairingCompleting || removingConnection || Boolean(browserPairing?.isActive());
// A saved connection is being replaced or removed, or a listener is being started with it. One waits for the other.
let connectionChange = null, listenerSpawn = null;
// What connecting said last, and what was known then. The words stay while connecting goes on, and after
// that until something about the connection or the listener is different.
let pairingWords = "", pairingWordsFor = "", connectionLabel = "";
// The name as Hub has it. The saved connection keeps the one from the day it was made.
let machineName = "";
const nameFromHub = () => {
  const [key, name] = (window.localStorage.getItem(MACHINE_NAME_STORAGE_KEY) || "").split("\n");
  return key && key === desktopConnectionKey ? name : "";
};
// Whether the saved run's panel was drawn for a machine that can start it.
let panelConnected = true;
const HUB_AWAY = "Cannot reach InferGrade";
// Only an answer from Hub, or none, changes this. Work on this machine says nothing about it.
function setHubReached(reached, trouble = "unreachable") {
  const offline = reached ? "" : trouble;
  if ((pageState("home").offline || "") === offline) return;
  setPageState("home", { offline });
  renderConnection();
}
let lastFirstRunPayload = null;
let localFirstRunAttempted = false;
let lastReadinessCheckAt = null;
let assignmentStartedAt = null;
let assignmentClockTimer = null;
let currentAssignmentRemaining = "";
let currentAssignmentRunId = "";
// What Hub last said about the run saved here.
const hubRun = createHubRun({
  currentRunId: () => currentFirstRunUploadRunId(),
  ask: async (runId) => {
    const invoke = await loadTauriInvoke();
    return invoke ? await invoke("reconcile_hub_run_handoff", { apiUrl: normalizeDesktopApiUrl(form.elements.apiUrl.value), runId }) : undefined;
  },
  onTerminal: (runId, status, { preserveTerminalNotice = false } = {}) => {
    clearFirstRunHandoff({ renderAssignment: !preserveTerminalNotice });
    if (firstRunHandoffStatus) {
      firstRunHandoffStatus.textContent = `The previous Hub run is ${status}. Start a new run from Hub to continue.`;
    }
    appendLog(`Cleared terminal Hub handoff ${runId} (${status}).`);
  },
  // Shows the answer in the panel and the hero, unless this machine is already at work on the run.
  onChange: () => renderAssignmentFromHandoff({ answered: true }),
});
let currentAssignmentResultId = "";
let currentAssignmentPhase = "idle";
let recentCompletion = null;
let pendingRequiredRuntime = null;
let pendingManagedRuntimeRepair = false;
let currentHandoffRunId = "";
let currentHandoffWorkerId = "";
let currentObservedRunId = "";
let currentObservedApiUrl = "";
let observedRuntimeCheckRunning = false;
let previewStateApplied = false;
let pairingAuthFailure = null;
let currentStatusTone = "idle";
// The stopped run on screen may have sent its result.
let currentAssignmentUnconfirmedResult = false;

function systemTheme() {
  if (typeof window.matchMedia === "function" && window.matchMedia("(prefers-color-scheme: dark)").matches) {
    return "dark";
  }
  return "light";
}

function preferredThemeMode() {
  const savedTheme = window.localStorage.getItem(THEME_STORAGE_KEY);
  if (savedTheme === "dark" || savedTheme === "light" || savedTheme === "system") {
    return savedTheme;
  }
  return "system";
}

function applyThemeMode(mode) {
  const themeMode = mode === "dark" || mode === "light" || mode === "system" ? mode : "system";
  const effectiveTheme = themeMode === "system" ? systemTheme() : themeMode;
  document.documentElement.dataset.theme = effectiveTheme;
  document.documentElement.dataset.themeMode = themeMode;
  themeChoiceButtons.forEach((button) => {
    button.setAttribute("aria-pressed", button.dataset.themeChoice === themeMode ? "true" : "false");
  });
}

function initTheme() {
  applyThemeMode(preferredThemeMode());
  if (typeof window.matchMedia !== "function") {
    return;
  }
  const media = window.matchMedia("(prefers-color-scheme: dark)");
  const refreshSystemTheme = () => {
    if (preferredThemeMode() === "system") {
      applyThemeMode("system");
    }
  };
  if (typeof media.addEventListener === "function") {
    media.addEventListener("change", refreshSystemTheme);
  } else if (typeof media.addListener === "function") {
    media.addListener(refreshSystemTheme);
  }
}

function displayHubUrl() {
  try {
    const url = new URL(lastNormalizedApiUrl);
    if (url.hostname === "api.infergrade.com") {
      return "infergrade.com";
    }
    return url.host || lastNormalizedApiUrl;
  } catch (_error) {
    return lastNormalizedApiUrl.replace(/^https?:\/\//, "").replace(/\/$/, "");
  }
}

function hubWebUrl(target = "home") {
  try {
    const url = new URL(lastNormalizedApiUrl);
    const base = url.hostname === "api.infergrade.com" ? "https://infergrade.com/" : `${url.origin}/`;
    const hubUrl = new URL(base);
    if (target === "setup") {
      hubUrl.searchParams.set("tab", "setup");
    } else if (target === "build") {
      hubUrl.searchParams.set("tab", "build");
    } else if (target === "assignment") {
      if (currentAssignmentResultId) {
        hubUrl.searchParams.set("result", currentAssignmentResultId);
      } else {
        hubUrl.searchParams.set("tab", "runs");
      }
      if (currentAssignmentRunId && !currentAssignmentResultId) {
        hubUrl.searchParams.set("run_id", currentAssignmentRunId);
      }
    }
    return hubUrl.toString();
  } catch (_error) {
    if (target === "setup") {
      return "https://infergrade.com/?tab=setup";
    }
    if (target === "build") {
      return "https://infergrade.com/?tab=build";
    }
    if (target === "assignment") {
      return currentAssignmentResultId
        ? `https://infergrade.com/?result=${encodeURIComponent(currentAssignmentResultId)}`
        : currentAssignmentRunId
        ? `https://infergrade.com/?tab=runs&run_id=${encodeURIComponent(currentAssignmentRunId)}`
        : "https://infergrade.com/?tab=runs";
    }
    return "https://infergrade.com/";
  }
}

function setReadinessFact(name, label, state = "ready") {
  const node = readinessFacts.get(name);
  if (!node) {
    return;
  }
  node.textContent = label;
  node.dataset.state = state;
}

function setRunnerButtonsDisabled(kind, disabled) {
  const buttons = kind === "start" ? startButtons : stopButtons;
  buttons.forEach((button) => {
    button.disabled = disabled;
  });
}

function pairedForUi() {
  return savedTokenAvailable && runnerProfileAvailable;
}

const assignmentOnScreen = () => Boolean(assignmentPanel && !assignmentPanel.hidden);
const unsettledRunOnScreen = () => assignmentOnScreen() && ["none", "failed"].includes(hubRun.state(currentAssignmentRunId)) && assignmentUnconfirmed(currentAssignmentPhase);
const listenerStopping = () => Boolean(childProcess && listenerStop.of === childProcess);
// It was asked to stop, and is still there.
const listenerNotStopped = () => Boolean(childProcess && listenerStop.failed === childProcess);
const stoppedRunOnScreen = () => assignmentOnScreen() && Boolean(currentAssignmentRunId) && assignmentStopped(currentAssignmentPhase);

// Without a connection there is nothing to listen with. Until it has been read, that is not known.
const canListen = () => !pairingAuthFailure?.invalid && !(isTauriRuntime() && pairingRead === "known" && !pairedForUi());

// Start listening asks Hub about the saved run each time. So it stays on while Hub holds that run,
// and one press is enough once Hub lets go of it.
function renderRunnerButtons() {
  // With nothing saved there is nothing to disconnect, and only one way to cancel.
  const none = isTauriRuntime() && nothingSaved() && !childProcess && !removingConnection;
  resetPairingButtons.forEach((button) => { button.hidden = none; });
  setRunnerButtonsDisabled("start", Boolean(childProcess) || listenerStarting || connecting() || closingForUpdate || !canListen());
  setRunnerButtonsDisabled("stop", !childProcess || listenerStopping());
  const stopped = stoppedRunOnScreen();
  if (assignmentStartListeningButton) {
    const offered = !childProcess && !closingForUpdate && assignmentOnScreen() && (stopped || assignmentPanel.dataset.state === "waiting-for-listener") && canListen();
    if (!offered && document.activeElement === assignmentStartListeningButton) document.querySelector("[data-home-primary]")?.focus({ preventScroll: true });
    assignmentStartListeningButton.hidden = !offered;
  }
  // A run that came through a Hub link keeps its place until Hub settles it. One that Hub says nothing useful about can go.
  if (assignmentDismissButton) assignmentDismissButton.hidden = !(stopped && currentFirstRunUploadRunId() !== currentAssignmentRunId || unsettledRunOnScreen());
}

function renderHubDisplay() {
  if (hubUrlDisplay) {
    hubUrlDisplay.textContent = displayHubUrl();
  }
}

function renderLastCheckLabel() {
  if (!lastCheckLabel) {
    return;
  }
  if (!lastReadinessCheckAt) {
    lastCheckLabel.textContent = "Last check pending";
    return;
  }
  const seconds = Math.max(0, Math.round((Date.now() - lastReadinessCheckAt.getTime()) / 1000));
  lastCheckLabel.textContent = seconds < 90 ? `Last check ${seconds}s ago` : `Last check ${lastReadinessCheckAt.toLocaleTimeString()}`;
}

function savedRunOnScreen() {
  return savedRunStanding({ visible: assignmentOnScreen(), runId: currentAssignmentRunId, phase: currentAssignmentPhase, hubState: hubRun.state(currentAssignmentRunId) });
}

function renderPrimaryReadiness() {
  const paired = pairedForUi();
  const listening = Boolean(childProcess);
  document.documentElement.dataset.paired = paired ? "true" : "false";
  document.documentElement.dataset.listening = listening ? "true" : "false";
  renderHubDisplay();
  renderRunnerButtons();
  renderConnection();
  updateHome({stopping:listenerStopping(),stopFailed:listenerNotStopped(),replaced:connectionReplaced(),updating:closingForUpdate&&!childProcess,connecting:paired?"":browserPairing?.isActive()&&!devicePairingCompleting&&!document.querySelector("[data-device-pairing]").hidden?"approval":connecting()&&!removingConnection?"busy":"",paired,pairingRead,pairingRetrying,connectedBefore:savedTokenAvailable||runnerProfileAvailable,listening,runtimeAvailable:llamaRuntimeAvailable,runtimeRead:llamaRuntimeRead||llamaRuntimeAvailable,checking:readinessChecking,starting:listenerStarting,listenerEnded:listening?"":listenerEnded,runtimeUpdate:llamaRuntimeUpdate,runtimeInstalling:llamaRuntimeInstalling,engineFailure,verified:hubConnectionVerified,
    paused:document.documentElement.dataset.admissionPaused==='true',authFailure:pairingAuthFailure?.invalid,
    hasRun:assignmentPanel&&!assignmentPanel.hidden,runStopped:assignmentOnScreen()&&assignmentStopped(currentAssignmentPhase)&&(currentAssignmentUnconfirmedResult?"unconfirmed":true),
    savedRun:savedRunOnScreen(),failed:currentStatusTone==='error'||assignmentStopped(currentAssignmentPhase),
    running:nativeFirstRunBusy||observedRuntimeCheckRunning||assignmentPanel?.dataset.state==='active'&&currentAssignmentPhase!=='Complete'&&!assignmentWaiting(currentAssignmentPhase)&&!assignmentStopped(currentAssignmentPhase)});
  renderLastCheckLabel();
  // The saved run waits for something else once this machine is connected, or no longer is.
  if (panelConnected === canListen()) return;
  panelConnected = canListen();
  if (savedRunOnScreen()) renderAssignmentFromHandoff();
}

// Settings says what is known now, except while connecting has something to say.
function renderConnection() {
  // The plain browser view has no saved connection to speak of.
  if (!isTauriRuntime()) { if (pairingWords) setWords(pairState, pairingWords); return; }
  const offline = pageState("home").offline || "", paired = pairedForUi(), listening = Boolean(childProcess), refused = Boolean(pairingAuthFailure?.invalid);
  const paused = document.documentElement.dataset.admissionPaused === "true", replaced = connectionReplaced();
  const [line, detail] = connectionLines({
    pairingRead, paired, connectedBefore: savedTokenAvailable || runnerProfileAvailable, refused, listening, starting: listenerStarting,
    installing: llamaRuntimeInstalling && !llamaRuntimeAvailable, engineFailure: llamaRuntimeAvailable ? "" : engineFailure, offline,
    listenerEnded, trouble: listenerTrouble, held: savedRunOnScreen() === "hub", label: machineName || nameFromHub() || connectionLabel,
    stopping: listenerStopping(), stopFailed: listenerNotStopped(), paused, replaced, indexTaken: indexState?.taken,
  });
  const known = [pairingRead, savedTokenAvailable, runnerProfileAvailable, refused, listening, listenerStarting, listenerStopping(), listenerNotStopped(), listenerEnded, offline, paused, replaced].join();
  // The first look at the saved connection is no news about what was said before it, such as after a link from Hub.
  if (!pairingWordsFor && pairingRead !== "pending") pairingWordsFor = known;
  if (!connecting() && pairingWordsFor && pairingWordsFor !== known) pairingWords = "";
  setWords(pairState, pairingWords || line);
  // Below what connecting said about a code or a failure, the line about the browser would be about something else.
  setWords(tokenState, !paired && (connecting() || pairingWords) ? "" : detail);
  const next = document.querySelector("[data-connected-next]"), held = next.contains(document.activeElement);
  next.hidden = !(paired && listening && !refused && !listenerStarting && !offline && !listenerStopping() && !listenerNotStopped() && !replaced && !paused);
  if (held && next.hidden) focusPairState();
}

// A status that is written again is read out again, also when it says the same.
function setWords(node, words) {
  if (node && node.textContent !== words) node.textContent = words;
}

function formatElapsed(startedAt = assignmentStartedAt) {
  if (!startedAt) {
    return "Elapsed 0:00";
  }
  const elapsedSeconds = Math.max(0, Math.round((Date.now() - startedAt.getTime()) / 1000));
  const minutes = Math.floor(elapsedSeconds / 60);
  const seconds = String(elapsedSeconds % 60).padStart(2, "0");
  return `Elapsed ${minutes}:${seconds}`;
}

function renderAssignmentTime() {
  if (!assignmentTime) {
    return;
  }
  if (!assignmentStartedAt) {
    // "Not started" is a claim about the run. Make it only where that is known.
    assignmentTime.textContent = assignmentUnconfirmed(currentAssignmentPhase) ? "" : "Not started";
    return;
  }
  assignmentTime.textContent = currentAssignmentRemaining
    ? `${formatElapsed()} · ${currentAssignmentRemaining}`
    : formatElapsed();
}

function stopAssignmentClock() {
  if (assignmentClockTimer) {
    window.clearInterval(assignmentClockTimer);
    assignmentClockTimer = null;
  }
}

function startAssignmentClock() {
  if (assignmentClockTimer || !assignmentStartedAt || !assignmentTime) {
    return;
  }
  assignmentClockTimer = window.setInterval(() => {
    if (assignmentPanel?.dataset.state !== "active" || currentAssignmentPhase === "Complete") {
      stopAssignmentClock();
      return;
    }
    renderAssignmentTime();
  }, 1000);
}

function renderAssignmentStages({ phase = "", checkName = "", waitingForListener = false, preflightStage = "" } = {}) {
  if (!assignmentStages.length) return;
  const states = assignmentStageStates({ phase, checkName, waitingForListener, preflightStage });
  assignmentStages.forEach((item) => {
    const stateName = states[item.dataset.assignmentStage || ""] || "pending";
    item.dataset.state = stateName;
    item.setAttribute("aria-current", stateName === "current" || stateName === "blocked" ? "step" : "false");
  });
}

function renderAssignmentIdle() {
  pendingRequiredRuntime = null;
  pendingManagedRuntimeRepair = false;
  if (!assignmentPanel) {
    return;
  }
  if (recentCompletion) {
    renderRecentCompletion();
    return;
  }
  setPageState('home',{assignment:null});
  assignmentPanel.hidden = true;
  assignmentPanel.dataset.state = "idle";
  assignmentStartedAt = null;
  currentAssignmentRemaining = "";
  currentAssignmentRunId = "";
  hubRun.clear();
  currentAssignmentResultId = "";
  currentAssignmentPhase = "idle";
  stopAssignmentClock();
  if (assignmentKicker) {
    assignmentKicker.textContent = "Assigned by Hub";
  }
  if (assignmentTitle) {
    assignmentTitle.textContent = "No Hub assignment";
  }
  if (assignmentDescription) {
    assignmentDescription.textContent = "Hub will send work here when a run is queued for this machine.";
  }
  if (assignmentProgressWrap) {
    assignmentProgressWrap.hidden = true;
  }
  renderAssignmentStages();
  if (assignmentInstallRuntimeButton) {
    assignmentInstallRuntimeButton.hidden = true;
  }
  if (assignmentOpenHubButton) {
    assignmentOpenHubButton.textContent = "Open in Hub";
  }
  // The panel is gone, so the hero must not go on pointing at it.
  renderPrimaryReadiness();
}

function completionDurationLabel(completion = {}) {
  const seconds = Number(completion?.lifecycleTiming?.worker_wall_seconds);
  if (!Number.isFinite(seconds) || seconds < 0) {
    return "Completed";
  }
  if (seconds < 60) {
    return `Completed in ${Math.max(1, Math.round(seconds))}s`;
  }
  return `Completed in ${(seconds / 60).toFixed(seconds < 600 ? 1 : 0)}m`;
}

function renderRecentCompletion() {
  if (!assignmentPanel || !recentCompletion) {
    return;
  }
  const completion = recentCompletion;
  homeResults?.setRun(completion.runId);
  pendingRequiredRuntime = null;
  pendingManagedRuntimeRepair = false;
  assignmentPanel.hidden = false;
  assignmentPanel.dataset.state = "completed";
  currentAssignmentRunId = completion.runId;
  currentAssignmentResultId = completion.resultId;
  currentAssignmentPhase = "Complete";
  currentAssignmentRemaining = "";
  stopAssignmentClock();
  if (assignmentKicker) assignmentKicker.textContent = "Completed and uploaded";
  if (assignmentTitle) assignmentTitle.textContent = completion.title;
  if (assignmentDescription) {
    assignmentDescription.textContent = completion.resultId
      ? "The upload completed. Verify the accepted result below to open your data point or report."
      : "The run is complete in Hub. Open it to inspect publication and evidence status.";
  }
  if (assignmentProgressWrap) assignmentProgressWrap.hidden = false;
  setWords(assignmentPhase, "Complete");
  if (assignmentTime) assignmentTime.textContent = completionDurationLabel(completion);
  if (assignmentProgressBar) assignmentProgressBar.style.width = "100%";
  renderAssignmentStages({ phase: "Complete", progress: 100 });
  if (assignmentCheck) {
    assignmentCheck.hidden = !completion.bundleId;
    assignmentCheck.textContent = completion.bundleId ? `Uploaded bundle: ${completion.bundleId}` : "";
  }
  if (assignmentInstallRuntimeButton) assignmentInstallRuntimeButton.hidden = true;
  if (assignmentOpenHubButton) assignmentOpenHubButton.textContent = completion.resultId ? "Open evidence" : "Open run";
  homeResults?.refresh({ quiet: true });
  setPageState('home',{assignment:{state:'completed',title:completion.title,phase:'Complete',description:completion.resultId?'Upload complete; accepted results appear below.':'Open the job in Hub to check its results.',progress:100,time:completionDurationLabel(completion)}});
  renderPrimaryReadiness();
}

function renderAssignmentActive({
  title = "Hub-assigned run",
  phase = "Preparing",
  description = "Assigned by Hub. Runner is preparing local execution.",
  progress = 12,
  checkName = "",
  startedAt = null,
  remaining = "",
  runId = "",
  waitingForListener = false,
  preflightStage = "",
} = {}) {
  if (!assignmentPanel) {
    return;
  }
  const nextRunId = runId || currentAssignmentRunId;
  if (phase !== "Complete" && nextRunId && recentCompletion) {
    recentCompletion = null;
    homeResults?.setRun('');
    currentAssignmentResultId = "";
  }
  const clock = assignmentClockTransition({
    previousStartedAt: assignmentStartedAt,
    previousRunId: currentAssignmentRunId,
    previousPhase: currentAssignmentPhase,
    runId: nextRunId,
    phase,
    waitingForListener,
    startedAt,
  });
  assignmentPanel.hidden = false;
  assignmentPanel.dataset.state = waitingForListener ? "waiting-for-listener" : "active";
  assignmentStartedAt = clock.startedAt;
  currentAssignmentRemaining = remaining;
  currentAssignmentRunId = nextRunId;
  currentAssignmentPhase = phase;
  currentAssignmentUnconfirmedResult = resultUnconfirmed({ phase, checkName });
  if (assignmentKicker) {
    assignmentKicker.textContent = waitingForListener ? "Action needed" : assignmentStopped(phase) ? "Last run" : "Current run";
  }
  if (assignmentTitle) {
    assignmentTitle.textContent = title;
  }
  if (assignmentDescription) {
    assignmentDescription.textContent = description;
  }
  if (assignmentProgressWrap) {
    assignmentProgressWrap.hidden = false;
    // Six grey steps under a run nobody has confirmed would still suggest one is under way here.
    for (const part of assignmentProgressWrap.querySelectorAll(".progress-bar, .assignment-stages")) part.hidden = assignmentUnconfirmed(phase);
  }
  setWords(assignmentPhase, phase);
  renderAssignmentTime();
  if (!clock.shouldRun) {
    stopAssignmentClock();
  } else {
    startAssignmentClock();
  }
  if (assignmentProgressBar) {
    // A stopped run reports 100 wherever it stopped, and a waiting one has done nothing yet. An empty bar claims nothing.
    const boundedProgress = assignmentStopped(phase) || assignmentWaiting(phase) ? 0 : Math.max(0, Math.min(100, Number(progress) || 0));
    assignmentProgressBar.style.width = `${boundedProgress}%`;
  }
  renderAssignmentStages({ phase, checkName, waitingForListener, preflightStage });
  setPageState('home',{assignment:{state:waitingForListener?'waiting-for-listener':'active',title,phase,description,progress,checkName,waitingForListener,time:assignmentTime?.textContent||''}});
  renderPrimaryReadiness();
  if (assignmentInstallRuntimeButton) {
    assignmentInstallRuntimeButton.hidden = !pendingRequiredRuntime && !pendingManagedRuntimeRepair;
    assignmentInstallRuntimeButton.textContent = pendingRequiredRuntime
      ? "Install runtime and retry"
      : pendingManagedRuntimeRepair
      ? "Repair runtime and retry"
      : "Install required runtime";
  }
  if (assignmentOpenHubButton && phase !== "Complete") {
    assignmentOpenHubButton.textContent = phase === "Ready to retry" ? "Retry in Hub" : "Open in Hub";
  }
  if (assignmentCheck) {
    assignmentCheck.hidden = !checkName;
    assignmentCheck.textContent = checkName ? `${assignmentStopped(phase) ? "Stopped: " : assignmentWaiting(phase) ? "" : "Current check: "}${checkName}` : "";
  }
}

function renderAssignmentFromHandoff({ force = false, answered = false, idle = false } = {}) {
  const runId = currentFirstRunUploadRunId();
  // A run from a link waits behind the one that is at work here.
  if (!idle && runId !== currentAssignmentRunId && shouldPreserveActiveAssignment({ listening: Boolean(childProcess), runId: currentAssignmentRunId, phase: currentAssignmentPhase })) return;
  // Hub's word about it is no reason to take away the news that another one stopped.
  if (answered && runId !== currentAssignmentRunId && stoppedRunOnScreen()) return;
  if (!runId) {
    renderAssignmentIdle();
    return;
  }
  const handoffPhases = new Set(["idle", "Handoff received", "Listening paused", "Ready to claim"]);
  // Hub has just said that this run waits again, after it stopped here.
  const again = answered && assignmentStopped(currentAssignmentPhase) && hubRun.state(runId) === "queued";
  if (!force && !again && currentAssignmentRunId === runId && !handoffPhases.has(currentAssignmentPhase) && !assignmentUnconfirmed(currentAssignmentPhase)) {
    return;
  }
  renderAssignmentActive({
    title: assignmentTitleFromRunId(runId),
    ...savedRunPanel({ listening: Boolean(childProcess), state: hubRun.state(runId), connected: canListen() }),
    progress: 6,
    runId,
    waitingForListener: !childProcess,
  });
}

// A run that this machine had begun does not go back to waiting when listening ends.
function showRunAfterListening(asked) {
  // A look that failed while this machine listened was left for later, and so was a connection saved meanwhile.
  if (pairingRead === "failed" || savedConnectionKey !== desktopConnectionKey) updateTokenState();
  const visible = Boolean(assignmentPanel && !assignmentPanel.hidden);
  const ended = visible ? endedWithListener({ phase: currentAssignmentPhase, runId: currentAssignmentRunId, asked }) : null;
  if (ended) {
    renderAssignmentActive({ ...ended, title: assignmentTitle?.textContent || undefined, progress: 100, runId: currentAssignmentRunId });
    return;
  }
  // The run that was at work here is the news, also when another one is saved from a Hub link.
  if (visible && currentAssignmentRunId && (assignmentStopped(currentAssignmentPhase) || currentAssignmentPhase === "Complete")) return;
  if (currentFirstRunUploadRunId()) renderAssignmentFromHandoff({ force: true });
}

function renderAssignmentPreflightOutcome(result = null, { staleRuntimeCleared = false, asked = false } = {}) {
  if (
    !staleRuntimeCleared &&
    shouldPreserveActiveAssignment({
      listening: Boolean(childProcess),
      runId: currentAssignmentRunId,
      phase: currentAssignmentPhase,
    })
  ) {
    return { kind: "active_assignment_preserved", active: true };
  }
  const runId = String(result?.run_id || currentFirstRunUploadRunId() || "").trim();
  const presentation = assignmentPreflightPresentation({
    runId,
    status: result?.status || "",
    terminal: result?.terminal === true,
    listening: Boolean(childProcess),
    setupReady: pairedForUi() && llamaRuntimeAvailable && hubConnectionVerified,
    staleRuntimeCleared,
    observedIdle: lastAssignmentEventType === "assignment_idle",
    hubState: hubRun.state(runId),
  });
  if (!presentation) {
    // The panel may still show what an earlier check found: ready to start, paused, or running elsewhere.
    const standing = savedRunStanding({ visible: true, runId: currentAssignmentRunId, phase: currentAssignmentPhase });
    if (standing) {
      if (hubRun.state(currentAssignmentRunId) !== "queued") modelPreflightReadiness = PREFLIGHT_NOTHING_TO_CLAIM;
      renderAssignmentFromHandoff({ force: true });
    }
    return null;
  }
  if (presentation.kind === "runtime_repaired") {
    modelPreflightReadiness = "Blocked until a runnable llama.cpp runtime is selected. No artifact or model-load claim was made.";
  } else if (presentation.kind === "terminal_handoff_cleared") {
    modelPreflightReadiness = "Previous assignment is terminal. Queue a new Hub run before exact model checks can begin.";
  } else if (presentation.kind === "assignment_ready_to_start" || presentation.kind === "assignment_ready_to_claim") {
    modelPreflightReadiness = PREFLIGHT_PENDING_CLAIM;
  } else if (presentation.kind === "assignment_already_running" || presentation.kind === "assignment_paused") {
    modelPreflightReadiness = "Not re-run here. Inspect the existing Hub assignment before attempting any model work.";
  } else {
    modelPreflightReadiness = PREFLIGHT_NOTHING_TO_CLAIM;
  }
  // A check does not end the news about a run that stopped. Only somebody who asked about the other run sees that one.
  if (stoppedRunOnScreen() && presentation.kind !== "runtime_repaired" && (presentation.kind === "terminal_handoff_cleared" || !(asked && presentation.blocking) && currentAssignmentRunId !== runId)) {
    renderPrimaryReadiness();
  } else if (runId) {
    renderAssignmentActive({
      title: assignmentTitleFromRunId(runId),
      phase: presentation.phase,
      description: presentation.description,
      progress: presentation.progress,
      checkName: presentation.checkName,
      runId,
      waitingForListener: presentation.waitingForListener,
    });
  } else if (!lastFirstRunPayload && !localFirstRunAttempted) {
    // Empty setup belongs in the hero; retain an attempted local check and its recovery.
    renderAssignmentIdle();
  }
  const startDisposition = handoffListenerStartDisposition({
    runId,
    status: result?.status || "",
    terminal: result?.terminal === true,
  });
  const blocked = presentation.blocking === true;
  setStatus(blocked ? presentation.phase : childProcess ? "Ready" : "Ready to listen", blocked ? "warning" : "good");
  renderLocalReadinessChecklist();
  return { ...presentation, listenerStartAllowed: startDisposition.allowed };
}

function renderModelPreflightFromAssignment(payload = {}) {
  const preflight = payload.preflight || {};
  const stage = String(preflight.stage || "").trim();
  const state = String(preflight.status || "checking").trim();
  const messages = {
    non_executing: "Run config, local dependencies, reviewed artifact reference, and Hub reachability checked. Exact bytes and model load remain pending.",
    artifact:
      state === "passed"
        ? "Exact model artifact resolved; configured size and digest constraints passed."
        : "Resolving the exact model artifact and enforcing configured size and digest constraints.",
    runtime_lock: state === "passed" ? "Immutable runtime bound to this run." : "Binding this run to an immutable runtime build.",
    model_load: state === "passed" ? "Exact model loaded with the locked runtime before scoring." : "Loading the exact model with the locked runtime before scoring.",
    complete: "Exact artifact, immutable runtime, and model-load preflight passed. Benchmark work may now produce evidence.",
  };
  if (messages[stage]) {
    modelPreflightReadiness = messages[stage];
    renderLocalReadinessChecklist();
  }
}

function applyPreviewStateFromUrl() {
  if (isTauriRuntime() || previewStateApplied) {
    return;
  }
  const params = new URLSearchParams(window.location.search || "");
  const mockState = params.get("mock_state");
  const mockAssignment = params.get("mock_assignment");
  const openDetails = params.get("open_details") === "1";
  if (openDetails && supportDetails) {
    showDesktopPage("settings", {focus:false});
    supportDetails.open = true;
  }
  if (!mockState && !mockAssignment) {
    return;
  }
  previewStateApplied = true;
  if (mockState === "ready" || ["active", "runtime-repair"].includes(mockAssignment)) {
    savedTokenAvailable = true;
    runnerProfileAvailable = true;
    childProcess = { preview: true };
    llamaRuntimeAvailable = true;
    hubConnectionVerified = true;
    llamaRuntimeReadiness = "Managed llama.cpp runtime verified.";
    nativeSuiteReadiness = "Backend readiness check passed for local native execution.";
    containerRuntimeReadiness = "Docker not found. Native runtime checks can continue; optional sandboxed support is disabled.";
    setStatus("Listening", "good");
  } else if (mockState === "unpaired") {
    savedTokenAvailable = false;
    runnerProfileAvailable = false;
    setDesktopConnectionKey('');
    childProcess = null;
    setStatus("Pairing needed", "warning");
  } else if (mockState === "pairing-expired") {
    savedTokenAvailable = true;
    runnerProfileAvailable = true;
    childProcess = null;
    llamaRuntimeAvailable = true;
    applyHubAuthenticationFailure("runner_token_expired");
    setStatus(pairingAuthFailure?.title || "Pairing expired", "error");
  } else if (mockAssignment === "paused") {
    savedTokenAvailable = true;
    runnerProfileAvailable = true;
    childProcess = null;
    setStatus("Paused", "warning");
  }
  if (mockAssignment === "active") {
    if (firstRunUploadRunIdInput && !firstRunUploadRunIdInput.value.trim()) {
      firstRunUploadRunIdInput.value = "run_preview_assignment";
    }
    renderAssignmentActive({
      title: "Hub run run_preview_assignment",
      phase: "Running",
      description: "Runner is processing Hub-assigned work.",
      progress: 48,
      checkName: "llama.cpp readiness check",
      remaining: "about 6 min remaining",
      runId: "run_preview_assignment",
    });
  } else if (mockAssignment === "runtime-repair") {
    pendingManagedRuntimeRepair = true;
    renderAssignmentActive({
      title: "Qwen3.5-4B · benchmark evidence run",
      phase: "Needs attention",
      description: "The saved llama.cpp executable is unavailable. Repair the runtime here, then Runner will retry this benchmark.",
      progress: 100,
      checkName: "Saved runtime needs repair",
      runId: "run_preview_runtime_repair",
    });
  } else if (mockAssignment === "paused") {
    currentHandoffRunId = "run_qwen3_5_9b_complete_the_missing_benchmark_evidence_preview";
    renderAssignmentFromHandoff();
  } else {
    renderAssignmentFromHandoff();
  }
  renderLocalReadinessChecklist();
}

async function resolveAppVersion() {
  if (!isTauriRuntime()) {
    return APP_VERSION_FALLBACK;
  }
  try {
    const app = await import("@tauri-apps/api/app");
    return await app.getVersion();
  } catch (error) {
    appendLog(`Could not read app version from Tauri: ${error.message || error}`);
    return APP_VERSION_FALLBACK;
  }
}

async function renderReleaseStatus() {
  const version = await resolveAppVersion();
  if (appVersion) {
    appVersion.textContent = `v${version}`;
  }
  if (updateChannel) {
    updateChannel.textContent = "Update status unknown";
  }
  if (updateStatus) {
    const expectedVersion = localStorage.getItem(UPDATE_EXPECTED_VERSION_KEY);
    if (expectedVersion === version) {
      updateStatus.textContent = `Update complete. Running v${version}.`;
      localStorage.removeItem(UPDATE_EXPECTED_VERSION_KEY);
    } else if (expectedVersion) {
      updateStatus.textContent = `Running v${version}; expected v${expectedVersion}. Restart Runner, then check again.`;
    } else {
      updateStatus.textContent = isTauriRuntime() ? "Ready to check for verified updates." : UPDATE_STATUS;
    }
  }
}

function renderUpdateActions(visible, title = "Update available", detail = "Ready to download.") {
  if (updateActions) {
    updateActions.hidden = !visible;
  }
  if (updateAvailable) {
    updateAvailable.textContent = title;
  }
  if (updateDetail) {
    updateDetail.textContent = detail;
  }
}

function setUpdateStatus(message) {
  if (updateStatus) {
    updateStatus.textContent = message;
  }
}

function updateDownloadProgress(event) {
  if (event.event === "Started") {
    updateDownloadBytes = 0;
    updateDownloadLength = event.data?.contentLength || 0;
    const size = event.data?.contentLength ? `${Math.round(event.data.contentLength / 1024 / 1024)} MB` : "unknown size";
    setUpdateStatus(`Downloading update (${size})...`);
    return;
  }
  if (event.event === "Progress") {
    updateDownloadBytes += event.data?.chunkLength || 0;
    const downloaded = (updateDownloadBytes / 1024 / 1024).toFixed(1);
    const percent = updateDownloadLength ? ` (${Math.min(100, Math.round(updateDownloadBytes / updateDownloadLength * 100))}%)` : "";
    setUpdateStatus(`Downloading update: ${downloaded} MB${percent}...`);
    return;
  }
  if (event.event === "Finished") {
    setUpdateStatus("Installing update...");
  }
}

async function checkForAppUpdate() {
  if (appUpdateBusy || appUpdateInstalled) return;
  if (!isTauriRuntime()) {
    setUpdateStatus("Open the desktop app to check signed updates.");
    appendLog("Open the desktop app to check signed updates.");
    return;
  }
  appUpdateBusy = true;
  checkUpdateButton.disabled = true;
  setUpdateStatus("Checking for signed updates...");
  renderUpdateActions(false);
  try {
    if (pendingUpdate) await pendingUpdate.close();
    pendingUpdate = null;
    const invoke = await loadTauriInvoke();
    const installation = await invoke("desktop_update_installation");
    updateClosesApp = installation.platform === "windows";
    if (installation.platform === "linux" && !installation.appimage) {
      setUpdateStatus("This Linux installation uses system packages. Download the latest .deb from Hub and install it with your package manager, then reopen Runner. In-app installation is available for AppImage.");
      return;
    }
    const { check } = await import("@tauri-apps/plugin-updater");
    const update = await check();
    pendingUpdate = update;
    if (!update) {
      setUpdateStatus("InferGrade Runner is up to date.");
      if (updateChannel) {
        updateChannel.textContent = "Current release";
      }
      appendLog("No desktop Runner update is available.");
      return;
    }
    const detail = update.body || `Current ${update.currentVersion}; available ${update.version}.`;
    setUpdateStatus(`Update ${update.version} is available.`);
    if (updateChannel) {
      updateChannel.textContent = `Update ${update.version} available`;
    }
    renderUpdateActions(true, `Update ${update.version}`, detail);
    if (installUpdateButton) {
      installUpdateButton.disabled = false;
    }
    installUpdateButton.hidden = false;
    if (relaunchUpdateButton) {
      relaunchUpdateButton.hidden = true;
    }
    appendLog(`Desktop Runner update ${update.version} is available.`);
  } catch (error) {
    if (updateChannel) {
      updateChannel.textContent = "Update status unknown";
    }
    setUpdateStatus(userSafeUpdateFailure(error.message || error));
    appendLog(`Update check failed: ${error.message || error}`);
  } finally {
    appUpdateBusy = false;
    checkUpdateButton.disabled = false;
  }
}

async function installPendingUpdate() {
  if (appUpdateBusy || appUpdateInstalled) return;
  if (!pendingUpdate) {
    await checkForAppUpdate();
  }
  if (!pendingUpdate) {
    return;
  }
  // One at a time, from the press to the end. The buttons stay on while the question is open: one that is
  // off would lose the keyboard.
  const update = pendingUpdate;
  appUpdateBusy = true;
  try {
    // On Windows the installation itself closes the app. From the yes on, nothing starts any more.
    if (updateClosesApp) {
      let goes = false;
      try {
        goes = await endsWorkForUpdate("Install", () => {
          closingForUpdate = true;
          renderPrimaryReadiness();
        });
      } catch (error) {
        appendLog(`Could not stop listening before the update: ${error.message || error}`);
        setUpdateStatus(error.unasked ? error.message : "Listening did not stop, so the update was not installed. Choose Stop listening, then Install update.");
      }
      if (!goes) return;
    }
    checkUpdateButton.disabled = true;
    installUpdateButton.disabled = true;
    // Windows exits during installation; persist the expected version before invoking it.
    localStorage.setItem(UPDATE_EXPECTED_VERSION_KEY, update.version);
    setUpdateStatus(`Installing update ${update.version}...`);
    await update.downloadAndInstall(updateDownloadProgress);
    appUpdateInstalled = true;
    setUpdateStatus("Update installed. Relaunch to finish.");
    appendLog(`Installed desktop Runner update ${update.version}.`);
    if (relaunchUpdateButton) {
      relaunchUpdateButton.hidden = false;
      if (document.activeElement === installUpdateButton || document.activeElement === document.body) relaunchUpdateButton.focus();
    }
    installUpdateButton.hidden = true;
  } catch (error) {
    installUpdateButton.disabled = false;
    localStorage.removeItem(UPDATE_EXPECTED_VERSION_KEY);
    setUpdateStatus(userSafeUpdateFailure(error.message || error));
    appendLog(`Update install failed: ${error.message || error}`);
  } finally {
    appUpdateBusy = false;
    closingForUpdate = false;
    checkUpdateButton.disabled = appUpdateInstalled;
    renderPrimaryReadiness();
  }
}

// The last step of an update closes the app, and nothing on the native side asks before that.
async function endsWorkForUpdate(yes, onYes = () => {}) {
  const working = () => Boolean(childProcess || listenerStarting || pageState("home").running || pageState("home").privateRunning);
  if (!working()) {
    onYes();
    return true;
  }
  const agreed = await askKnowingListener({ title: "Close Runner for the update?", yes }, (listening) => listening
    ? "Listening stops, and a benchmark that is running will be interrupted. Afterwards, choose Start listening again."
    : "What is running on this machine now will be interrupted.");
  if (!agreed) return false;
  onYes();
  // A listener that was just being started is there after this.
  await listenerSpawn;
  if (childProcess) {
    const before = updateStatus?.textContent || "";
    setUpdateStatus(`Stopping listening first. ${stopTakes(indexState?.taken)}`);
    await stopListening();
    setUpdateStatus(before);
  }
  return true;
}

async function relaunchAfterUpdate() {
  try {
    if (!await endsWorkForUpdate("Relaunch")) return;
  } catch (error) {
    appendLog(`Could not stop listening before the relaunch: ${error.message || error}`);
    setUpdateStatus(error.unasked ? error.message : "Listening did not stop, so Runner stays open. Choose Stop listening, then Relaunch.");
    return;
  }
  try {
    const { relaunch } = await import("@tauri-apps/plugin-process");
    await relaunch();
  } catch (error) {
    appendLog(`Could not relaunch automatically: ${error.message || error}`);
    setUpdateStatus("Relaunch failed. Quit and reopen the app.");
  }
}

function renderRunnerCliVersion(label) {
  if (runnerCliVersion) {
    runnerCliVersion.textContent = `Runner CLI: ${label}`;
  }
  if (runtimeRunnerVersion) {
    runtimeRunnerVersion.textContent = label;
  }
}

function renderLocalReadinessChecklist() {
  if (setupRuntimeStatus) setupRuntimeStatus.textContent = llamaRuntimeReadiness;
  if (nativeSuiteStatus) {
    nativeSuiteStatus.textContent = nativeSuiteReadiness;
  }
  if (hubConnectionStatus) {
    hubConnectionStatus.textContent = pairingAuthFailure?.invalid
      ? `${pairingAuthFailure.title}: ${lastNormalizedApiUrl}`
      : hubConnectionVerified
        ? `Verified: ${lastNormalizedApiUrl}`
        : `Not yet verified: ${lastNormalizedApiUrl}`;
  }
  if (pairingReadinessStatus) {
    if (pairingAuthFailure?.invalid) {
      pairingReadinessStatus.textContent = `${pairingAuthFailure.title}. Pair this machine again to restore Hub access.`;
    } else if (childProcess) {
      pairingReadinessStatus.textContent = "Paired and listening for Hub runs.";
    } else if (savedTokenAvailable && runnerProfileAvailable) {
      pairingReadinessStatus.textContent = savedTokenAvailable && runnerProfileAvailable
        ? "Pairing token and profile are saved. Start listening when ready."
        : "Pairing token is available. Start listening when ready.";
    } else if (runnerProfileAvailable) {
      pairingReadinessStatus.textContent = "Runner profile is saved, but the token is unavailable. Pair again or reset pairing.";
    } else if (savedTokenAvailable) {
      pairingReadinessStatus.textContent = "Runner token is saved, but the profile is unavailable. Pair again or reset pairing.";
    } else {
      pairingReadinessStatus.textContent = "Paste a Hub pairing code to save this machine.";
    }
  }
  if (runtimeLlamaStatus) {
    setWords(runtimeLlamaStatus, llamaRuntimeAvailable ? "Local runtime ready." : "Choose a managed build or a custom binary.");
    runtimeLlamaStatus.title = llamaRuntimeReadiness;
  }
  if (containerRuntimeStatus) {
    containerRuntimeStatus.textContent = containerRuntimeReadiness;
  }
  if (modelPathStatus) {
    modelPathStatus.textContent = modelPathReadiness;
  }
  if (modelPreflightStatus) {
    // A claim is pending only while Hub has the saved run waiting, and Hub can change that at any time.
    const over = modelPreflightReadiness === PREFLIGHT_PENDING_CLAIM && hubRun.state(currentFirstRunUploadRunId()) !== "queued";
    modelPreflightStatus.textContent = over ? PREFLIGHT_NOTHING_TO_CLAIM : modelPreflightReadiness;
  }
  renderFirstRunChecklist();
  renderPrimaryReadiness();
}

function renderModelCache(payload = null) {
  modelCachePayload = payload;
  if(refreshModelCacheButton)refreshModelCacheButton.hidden=true;
  const artifacts = Array.isArray(payload?.artifacts) ? payload.artifacts : [];
  const count = Number(payload?.artifact_count ?? artifacts.length) || 0;
  const bytes = Number(payload?.artifact_bytes) || 0;
  if (modelCacheStatus) {
    modelCacheStatus.textContent = count
      ? `${count} cached model${count === 1 ? "" : "s"} using ${formatBytes(bytes)}.`
      : "No cached model artifacts.";
  }
  setPageState('models',{library:{...pageState('models').library,downloads:artifacts},cacheError:false,cacheStatus:count ? `${count} downloaded model${count === 1 ? "" : "s"} using ${formatBytes(bytes)}.` : ""});
  setPageState('home',{downloadsUnread:false,downloadedModels:artifacts.map(model=>({name:displayCacheArtifactName(model.name),source:modelSource({...model,origin:'download'})}))});

}

// One change to the downloads at a time. Two answers in the wrong order would describe files
// that have since been kept, released or removed, beside a button that deletes them.
async function changeModelCache(control, change, { failed, applied }) {
  const library = () => pageState('models').library || {};
  if (library().changing) return null;
  setPageState('models',{library:{...library(),changing:true}});
  let result;
  try {
    const invoke = await loadTauriInvoke();
    if (!invoke) {
      setPageState('models',{cacheStatus:"Open the desktop app to change downloads."});
      return null;
    }
    result = await change(invoke);
    modelCacheReads.changed();
    renderModelCache(result.status || result);
  } catch (error) {
    appendLog(`Could not change downloads: ${error.message || error}`);
    // It may have happened before it failed. Only a fresh list can say, and until then nothing is offered for clearing.
    setPageState('models',{cacheError:true});
    const known = await refreshModelCache().then(() => true, () => false);
    if (!known || !applied(library().downloads || [])) setPageState('models',{cacheStatus:failed(error)});
    return null;
  } finally {
    // Draws the list again, so a switch that was not saved goes back to what is true.
    setPageState('models',{library:{...library(),changing:false}});
    keepFocus(control);
  }
  // A trim or a finished download can also have changed the list, so a fresh one has the last word.
  await refreshModelCache().catch(() => {});
  return result;
}

function refreshModelCache() {
  return modelCacheReads.start(readModelCache);
}

async function readModelCache(current) {
  // A failed read stays failed until one succeeds, so Clear never comes back on an old list.
  setPageState('models',{cacheStatus:"Checking downloads…"});
  if (modelCacheStatus) {
    modelCacheStatus.textContent = "Checking local model cache...";
  }
  const invoke = await loadTauriInvoke();
  if (!current()) return modelCacheReads.latest();
  if (!invoke) {
    renderModelCache({ artifact_count: 0, artifact_bytes: 0, artifacts: [] });
    if (modelCacheStatus) {
      modelCacheStatus.textContent = "Open the desktop app to inspect cached models.";
    }
    return null;
  }
  let payload;
  try {payload = await invoke("desktop_model_cache_status");}
  catch(error){if(!current())return modelCacheReads.latest();setPageState('models',{cacheError:true,cacheStatus:"Could not read downloads. Try again."});setPageState('home',{downloadsUnread:true});throw error;}
  if (!current()) return modelCacheReads.latest();
  renderModelCache(payload);
  return payload;
}

// A control loses focus while it is off, and may be gone when its work is done.
function keepFocus(control) {
  const active = document.activeElement;
  if (active && active !== document.body && active !== control) return;
  if (control.isConnected && !control.hidden && !control.disabled) control.focus({ preventScroll: true });
  else document.querySelector('[data-desktop-view="models"] h1')?.focus({ preventScroll: true });
}

async function clearModelCache() {
  const yes = await askFirst({
    title: "Clear unkept downloads?",
    message: "This deletes the model files that Runner downloaded and that are not marked Keep. Your other files stay. You can download the models again.",
    yes: "Clear downloads",
  });
  if (!yes) return null;
  const payload = await changeModelCache(clearModelCacheButton, (invoke) => invoke("clear_desktop_model_cache"), {
    failed: (error) => `Could not clear downloads: ${error.message || error}`,
    applied: (downloads) => !canClearDownloads({ library: { downloads } }),
  });
  if (!payload) return null;
  const removed = payload.removed_count || 0;
  setPageState('models',{cacheStatus:removed ? `Cleared ${removed} download${removed === 1 ? "" : "s"}, ${formatBytes(payload.removed_bytes)}.` : "Nothing was cleared."});
  if (removed) setPageState('home',{lowDisk:false});
  appendLog(`Cleared ${removed} cached model artifact(s), ${formatBytes(payload.removed_bytes)}.`);
  return payload;
}

function setFirstRunStep(name, state, message) {
  const node = firstRunStepNodes.get(name);
  if (!node) {
    return;
  }
  node.dataset.state = state;
  const detail = node.querySelector("span");
  if (detail) {
    detail.textContent = message;
  }
}

function currentFirstRunModelPath() {
  return firstRunModelPathInput?.value.trim() || "";
}

function currentFirstRunUploadRunId() {
  return firstRunUploadRunIdInput?.value.trim() || currentHandoffRunId || "";
}

let discoveredModelPath = null;
function hasSelectedModelPath() {
  return selectableLocalModel(currentFirstRunModelPath(), discoveredModelPath);
}

function renderFirstRunChecklist() {
  const paired = savedTokenAvailable && runnerProfileAvailable;
  const modelSelected = hasSelectedModelPath();
  const localRunComplete = Boolean(lastFirstRunPayload?.artifact?.path && lastFirstRunPayload?.bundle_artifact?.path);
  const uploadSucceeded = lastFirstRunPayload?.upload?.uploaded === true;
  const uploadFailed = Boolean(lastFirstRunPayload?.upload?.error);
  const uploadReady = localRunComplete && Boolean(currentFirstRunUploadRunId()) && !uploadSucceeded;
  const firstRunReady = llamaRuntimeAvailable && modelSelected && (!currentFirstRunUploadRunId() || paired);

  if (firstRunStartButton) firstRunStartButton.disabled = nativeFirstRunBusy || !firstRunReady;

  setFirstRunStep(
    "paired",
    paired ? "done" : "current",
    paired ? "Paired through the OS credential store. Tokens stay out of this browser UI." : "Paste a Hub pairing code to save this machine."
  );
  setFirstRunStep(
    "runtime",
    llamaRuntimeAvailable ? "done" : paired ? "current" : "blocked",
    llamaRuntimeAvailable ? "A local llama.cpp runtime is selected." : "Install the recommended runtime or select an existing llama.cpp binary."
  );
  setFirstRunStep(
    "model",
    modelSelected ? "done" : llamaRuntimeAvailable ? "current" : "blocked",
    modelSelected ? `Selected model: ${currentFirstRunModelPath()}` : "Select a local GGUF model before running."
  );
  setFirstRunStep(
    "ready",
    firstRunReady ? "done" : "blocked",
    firstRunReady ? "Ready to run a local smoke benchmark." : "Pairing, runtime, and a GGUF model are required before running."
  );
  setFirstRunStep(
    "result",
    uploadSucceeded ? "done" : uploadReady || uploadFailed || localRunComplete ? "current" : "blocked",
    uploadSucceeded
      ? `Uploaded bundle ${lastFirstRunPayload.upload.bundle_id} to Hub run ${lastFirstRunPayload.upload.run_id}.`
      : uploadReady
        ? `Local evidence is ready to upload to Hub run ${currentFirstRunUploadRunId()}.`
        : uploadFailed
          ? "Local evidence is saved; retry upload after fixing pairing or run access."
          : localRunComplete
            ? "Local evidence is saved. Hub upload can happen from a handoff or support flow."
            : "Run the assigned local smoke to create evidence."
  );
}

function renderDesktopReadiness(payload = {}) {
  const hardware=document.querySelector('[data-machine-hardware]');
  if(payload.hardware_class)hardware.textContent=({apple_silicon:'Apple Silicon',nvidia_gpu:'NVIDIA GPU',amd_gpu:'AMD GPU',cpu_only:'CPU'})[payload.hardware_class]||payload.accelerator_api||'This machine';
  else hardware.textContent='Hardware is available in the desktop app.';
  setPageState('home',{hardware:hardware.textContent});
  if (!payload.status) {
    llamaRuntimeAvailable = false;
    nativeSuiteReadiness = "Open the desktop app to verify local execution readiness.";
    containerRuntimeReadiness = "Open the desktop app to check Docker/Podman. Docker is optional advanced support.";
    renderLocalReadinessChecklist();
    return;
  }
  if (backendTitle) {
    backendTitle.textContent = "Local backend";
  }
  if (backendPlatformStatus) {
    const platformLabels = {
      apple_silicon: "Apple Silicon",
      nvidia_gpu: "NVIDIA GPU",
      amd_gpu: "AMD GPU",
      cpu_only: "CPU",
    };
    backendPlatformStatus.textContent = platformLabels[payload.hardware_class] || payload.accelerator_api || "detected";
    backendPlatformStatus.removeAttribute("aria-busy");
  }
  nativeSuiteReadiness =
    payload.native_benchmark_message ||
    "Local execution readiness is available for Hub-assigned work.";
  const runtime = payload.llama_cpp_runtime || "";
  const runtimeMessage = payload.llama_cpp_message || "";
  // This look finds only what is installed for the whole computer. The plan also knows the llama.cpp that Runner
  // set up or that somebody selected, so once it has been read, only the plan can say that none is there.
  if (runtime === "available") {
    llamaRuntimeAvailable = true;
    llamaRuntimeReadiness = runtimeMessage || "Native llama.cpp runtime is available.";
  } else if (runtime === "missing" && !llamaRuntimeRead) {
    llamaRuntimeAvailable = false;
    llamaRuntimeReadiness = runtimeMessage || "Select or install a native llama.cpp runtime before assigned local work.";
  }
  const docker = payload.docker || {};
  const podman = payload.podman || {};
  if (docker.status === "found") {
    containerRuntimeReadiness = "Docker detected. Advanced sandboxed benchmarks are available.";
  } else if (podman.status === "found") {
    containerRuntimeReadiness = "Podman detected. Advanced sandboxed benchmark support may be available.";
  } else {
    containerRuntimeReadiness =
      llamaRuntimeAvailable
        ? "Docker not found. Native runtime checks can continue; advanced sandboxed benchmarks are disabled."
        : "Docker not found. Select a native runtime before assigned local work; advanced sandboxed benchmarks are disabled.";
  }
  renderLocalReadinessChecklist();
}

function parseDesktopReadinessOutput(stdout) {
  const trimmed = (stdout || "").trim();
  if (!trimmed) {
    return {};
  }
  if (!trimmed.startsWith("{")) {
    return {
      status: "fallback",
      runner_core_message: trimmed,
      native_benchmark_message: nativeSuiteReadiness,
      llama_cpp_message: llamaRuntimeReadiness,
      container_message: containerRuntimeReadiness,
    };
  }
  return JSON.parse(trimmed);
}

async function refreshRunnerCliVersion() {
  const output = await runDesktopSidecarDiagnostic(["--version"]);
  if (!output) {
    renderRunnerCliVersion("available inside the desktop app");
    return;
  }

  try {
    if (output.code !== 0) {
      throw new Error(output.stderr || output.stdout || `version command exited with code ${output.code}`);
    }
    renderRunnerCliVersion((output.stdout || output.stderr || "version unavailable").trim());
  } catch (error) {
    renderRunnerCliVersion("version unavailable");
    appendLog(`Could not read Runner CLI version: ${error.message || error}`);
  }
}

async function checkRunnerStartupSelfTest({ required = false } = {}) {
  if (runtimeRunnerVersion) {
    runtimeRunnerVersion.textContent = "Checking Runner startup self-test...";
  }
  const output = await runDesktopSidecarDiagnostic(["desktop-self-test"]);
  if (!output) {
    if (runtimeRunnerVersion) {
      runtimeRunnerVersion.textContent = "Startup self-test runs inside the desktop app.";
    }
    if (required) {
      throw new Error("Runner startup self-test is only available inside the desktop app.");
    }
    return false;
  }
  try {
    if (output.code !== 0) {
      throw new Error(output.stderr || output.stdout || `self-test exited with code ${output.code}`);
    }
    const detail = output.stdout?.trim() || "Runner core is available.";
    if (runtimeRunnerVersion) {
      runtimeRunnerVersion.textContent = "Runner core available.";
    }
    appendLog(`Startup self-test passed: ${detail}`);
    return true;
  } catch (error) {
    if (runtimeRunnerVersion) {
      runtimeRunnerVersion.textContent = "Runner core unavailable. Run startup self-test for details.";
    }
    appendLog(`Startup self-test failed: ${error.message || error}`);
    if (required) {
      throw error;
    }
    return false;
  }
}

async function checkDesktopReadiness({ required = false } = {}) {
  const output = await runDesktopSidecarDiagnostic(["desktop-readiness"]);
  if (!output) {
    renderDesktopReadiness({});
    setStatus("Development view", "warning");
    const failure = requiredDesktopReadinessFailure({ sidecarAvailable: false });
    if (required && failure) {
      throw new Error(failure);
    }
    return null;
  }
  try {
    if (output.code !== 0) {
      throw new Error(output.stderr || output.stdout || `readiness command exited with code ${output.code}`);
    }
    const payload = parseDesktopReadinessOutput(output.stdout);
    const failure = requiredDesktopReadinessFailure({
      sidecarAvailable: true,
      status: payload.status,
    });
    if (required && failure) {
      throw new Error(failure);
    }
    renderDesktopReadiness(payload);
    if (payload.status === "fallback") {
      appendLog(`Desktop readiness fallback: ${payload.runner_core_message}`);
    } else {
      appendLog(`Desktop readiness: ${output.stdout.trim()}`);
    }
    return payload;
  } catch (error) {
    containerRuntimeReadiness = "Could not check optional Docker/Podman support. Native benchmark setup can continue.";
    appendLog(`Desktop readiness check failed: ${error.message || error}`);
    renderLocalReadinessChecklist();
    if (required) {
      throw error;
    }
    return null;
  }
}

// Hub may no longer have the saved run for this machine. That does not keep the machine from working,
// and the run's own panel says that it could not be checked.
async function checkSavedRun() {
  try {
    return await hubRun.check({ preserveTerminalNotice: true });
  } catch (error) {
    if (!hubLacksRun(error.message || error)) throw error;
    appendLog(`Hub does not have the saved run for this machine: ${error.message || error}`);
    return null;
  }
}

async function runReadinessCheck() {
  if (
    shouldPreserveActiveAssignment({
      listening: Boolean(childProcess),
      runId: currentAssignmentRunId,
      phase: currentAssignmentPhase,
    })
  ) {
    appendLog("Readiness check skipped while the active assignment is running; its current status was preserved.");
    return;
  }
  if (readinessCheckButton) {
    readinessCheckButton.disabled = true;
  }
  readinessChecking = true;
  engineFailure = "";
  const endings = listenerEndings;
  setStatus("Checking readiness", "warning");
  try {
    readApiUrl();
    await updateTokenState();
    if (!pairedForUi()) {
      throw new Error("Pair with Hub before running the readiness check.");
    }
    await checkRunnerStartupSelfTest({ required: true });
    await checkDesktopReadiness({ required: true });
    await runtimeInstallsSettled();
    let runtimePlan = await inspectRuntimePlan({ reconcileStale: true });
    if (runtimePlan?.native_runtime_status !== "available") {
      appendLog("Make ready is installing the Runner-pinned managed runtime after the readiness check found no usable selection.");
      await installManagedRuntime();
      runtimePlan = await inspectRuntimePlan({ reconcileStale: true });
    }
    await verifyHubConnection();
    pairingAuthFailure = null;
    const handoff = await checkSavedRun();
    const staleRuntimeCleared = runtimePlan?.runtime_reconciliation?.stale_selection_cleared === true;
    const preflightOutcome = renderAssignmentPreflightOutcome(handoff, { staleRuntimeCleared });
    lastReadinessCheckAt = new Date();
    // Listening can have ended while this check went on. That is news.
    if (listenerEndings === endings) listenerEnded = "";
    if (preflightOutcome?.active) {
      appendLog("App preflight preserved the active assignment status.");
      return;
    } else if (preflightOutcome?.blocking) {
      appendLog(`App preflight stopped before listener start: ${preflightOutcome.checkName}.`);
      return;
    } else if (llamaRuntimeAvailable) {
      setStatus(childProcess ? "Ready" : "Ready to listen", "good");
      appendLog(
        "App preflight passed. Exact artifact constraints, immutable runtime binding, and model load remain claim-bound checks before scoring."
      );
    } else {
      setStatus("Runtime needed", "warning");
      appendLog("App preflight reached Hub, but a usable llama.cpp runtime is still required before claiming work.");
    }
  } catch (error) {
    const authFailure = applyHubAuthenticationFailure(error);
    const trouble = authFailure ? "" : hubTrouble(error.message || error);
    if (trouble) {
      setHubReached(false, trouble);
      setStatus(HUB_AWAY, "warning");
    } else {
      setStatus(authFailure ? pairingAuthFailure?.title || "Pairing expired" : "Needs attention", "error");
    }
    appendLog(`Readiness check failed: ${error.message || error}`);
    if (!authFailure) {
      throw error;
    }
  } finally {
    readinessChecking = false;
    renderPrimaryReadiness();
    if (readinessCheckButton) {
      readinessCheckButton.disabled = false;
    }
    setRuntimeActionDisabled(false);
    renderLocalReadinessChecklist();
  }
}

async function verifyHubConnection() {
  if (shouldPreserveActiveAssignment({ listening: Boolean(childProcess), runId: currentAssignmentRunId, phase: currentAssignmentPhase })) {
    hubConnectionVerified = true;
    appendLog("Hub connection verified by the active assignment; readiness did not replace its busy heartbeat.");
    renderLocalReadinessChecklist();
    return { status: "observed_active_assignment", runner_id: currentAssignmentRunId };
  }
  hubConnectionVerified = false;
  renderLocalReadinessChecklist();
  const invoke = await loadTauriInvoke();
  if (!invoke) {
    throw new Error("Open the desktop app to verify Hub access.");
  }
  const result = await invoke("worker_protocol_ping", {
    apiUrl: readApiUrl(),
  });
  if (result?.status !== "sent") {
    throw new Error("Hub did not confirm Runner registration and heartbeat.");
  }
  hubConnectionVerified = true;
  setHubReached(true);
  pairingAuthFailure = null;
  if (pairingReadinessStatus) {
    pairingReadinessStatus.textContent = "Pairing and authenticated Hub access verified.";
  }
  appendLog(`Hub connection verified for ${result.runner_id || "this Runner"}.`);
  renderLocalReadinessChecklist();
  return result;
}

async function openExternalUrl(url) {
  if (isTauriRuntime()) {
    const shell = await import("@tauri-apps/plugin-shell");
    await shell.open(url);
    return;
  }
  window.open(url, "_blank", "noopener,noreferrer");
}

async function openHub(target = "home") {
  const url = hubWebUrl(target);
  appendLog(`Opening Hub: ${url}`);
  await openExternalUrl(url);
}

function chooseThemeMode(mode) {
  const themeMode = mode === "dark" || mode === "light" || mode === "system" ? mode : "system";
  window.localStorage.setItem(THEME_STORAGE_KEY, themeMode);
  applyThemeMode(themeMode);
}

function isTauriRuntime() {
  return "__TAURI_INTERNALS__" in window;
}

async function restoreFormState() {
  const savedApiUrl = window.localStorage.getItem(API_URL_STORAGE_KEY);

  if (savedApiUrl) {
    form.elements.apiUrl.value = normalizeDesktopApiUrl(savedApiUrl);
    lastNormalizedApiUrl = form.elements.apiUrl.value;
  }

  await updateTokenState();
  renderLocalReadinessChecklist();
  setStatus(childProcess ? "Listening" : pairedForUi() ? "Paused" : "Pairing needed", childProcess ? "good" : "warning");
}

async function loadTauriInvoke() {
  if (!isTauriRuntime()) {
    return null;
  }
  if (!tauriInvoke) {
    const core = await import("@tauri-apps/api/core");
    tauriInvoke = inTurn(core.invoke);
  }
  return tauriInvoke;
}

async function loadTauriListen() {
  if (!isTauriRuntime()) {
    return null;
  }
  if (!tauriListen) {
    const event = await import("@tauri-apps/api/event");
    tauriListen = event.listen;
  }
  return tauriListen;
}

// The listener's own output. Its lines are read as they come, and can quote anything.
const listenerFailure = (detail) => Object.assign(new Error(String(detail)), { fromListener: true });

function resolveRunnerStartupWaiters(error = null) {
  const waiters = runnerStartupWaiters;
  runnerStartupWaiters = [];
  waiters.forEach((resolve) => resolve(error));
}

function waitForEarlyRunnerFailure(timeoutMs = 900) {
  return new Promise((resolve) => {
    runnerStartupWaiters.push(resolve);
    window.setTimeout(() => {
      runnerStartupWaiters = runnerStartupWaiters.filter((waiter) => waiter !== resolve);
      resolve(null);
    }, timeoutMs);
  });
}

async function ensureRunnerListenerEvents() {
  if (runnerListenerEventsReady) {
    return;
  }
  const listen = await loadTauriListen();
  if (!listen) {
    return;
  }
  runnerListenerEventsReady = true;
  await listen("runner-listener-event", (event) => {
    onListenerEvent(event?.payload || {});
  });
}

// The listener belongs to the native side, and goes on when the window loads its page again. This page takes it
// over with what it said last about Hub and about its work. When it has said neither, it is still starting.
let endedListener = null;
function takeOverListener({ pid = null, stopping = false, connection = null, last_words: said = [] } = {}) {
  if (!pid || pid === endedListener || childProcess) return false;
  listenerStopAsked = stopping;
  listenerEnded = "";
  listenerStarting = !said.length;
  // The saved connection can be another one by now.
  if (connection?.runner_id) desktopConnectionKey = `${connection.runner_id}|${connection.api_url}`;
  childProcess = { rustManaged: true, pid, connectionKey: desktopConnectionKey };
  // The machine name is one of the saved connection.
  if (connectionReplaced()) desktopMachineSettings?.settle();
  // Where the saved connection is not known yet, the listener's own is the one to go by.
  else if (!savedConnectionKey) for (const part of [homeResults, finishNotifications, desktopActivity, desktopMachineSettings]) part?.setConnectionKey(desktopConnectionKey);
  setStatus("Listening", "good");
  for (const words of said) onListenerEvent({ ...words, replayed: true });
  renderLocalReadinessChecklist();
  return true;
}
async function findListener() {
  const invoke = await loadTauriInvoke();
  if (!invoke) return;
  await ensureRunnerListenerEvents();
  const status = await invoke("runner_listener_status");
  if (!listenerStarting && takeOverListener(status || {})) appendLog("Runner is listening already.");
}

function onListenerEvent(payload) {
    if (!listenerEventMatches(payload,childProcess)) return;
    // The log gives each line the present time.
    const said = payload.replayed ? "Said earlier: " : "";
    if (["assignment_update", "assignment_idle", "stdout", "stderr"].includes(payload.type) && childProcess?.connectionKey && !listenerConnectionMatches(childProcess,desktopConnectionKey)) return;
    if (payload.type === "assignment_update" || payload.type === "assignment_idle") {
      hubConnectionVerified = true;
      listenerStarting = false;
      // A benchmark goes on without Hub. Only taking work, finishing it and finding none need an answer.
      // Of what was said before this page loaded, the order tells: a lost contact that still counts comes after this.
      if (payload.replayed || payload.type === "assignment_idle" || ["Preparing", "Complete"].includes(payload.phase)) setHubReached(true);
      renderAssignmentFromListenerEvent(payload);
      renderLocalReadinessChecklist();
      if (shouldAppendAssignmentEventLog(lastAssignmentEventType, payload.type)) {
        appendLog(
          payload.type === "assignment_idle"
            ? `${said}No Hub assignment is currently queued for this Runner.`
            : `${said}Hub assignment ${payload.phase || "update"}: ${payload.description || payload.run_id || "work updated"}.`
        );
      }
      lastAssignmentEventType = payload.type;
      return;
    }
    if (payload.type === "stdout" || payload.type === "stderr") {
      const line = String(payload.line || "");
      if (line.trim()) {
        const contact = hubContactFromLine(line.trim());
        if (contact) {
          listenerStarting = false;
          hubConnectionVerified = true;
        }
        if (contact !== undefined) setHubReached(contact);
        // Before the listener has Hub, this is why it ends. After that it goes on, and only the two
        // lines above come in pairs: a lost heartbeat has no line that takes it back.
        else if (listenerStarting && hubTrouble(line)) setHubReached(false, hubTrouble(line));
        if (contact) renderLocalReadinessChecklist();
        renderAssignmentFromListenerLine(line);
        runnerStartupLines.push(line.trim());
        if (runnerStartupLines.length > 8) {
          runnerStartupLines.shift();
        }
        appendLog(said + line);
      }
      return;
    }
    if (payload.type === "error") {
      const detail = payload.detail || "Runner process error.";
      appendLog(`Runner process error: ${detail}`);
      if (currentFirstRunUploadRunId()) {
        renderAssignmentFromHandoff({ force: true });
      }
      listenerStarting = false;
      setStatus("Failed", "error");
      renderLocalReadinessChecklist();
      resolveRunnerStartupWaiters(listenerFailure(detail));
      return;
    }
    if (payload.type === "terminated") {
      const code = payload.code ?? "unknown";
      appendLog(`Runner exited with code ${code}.`);
      endedListener = payload.listener_pid ?? null;
      childProcess = null;
      const asked = listenerStopAsked, began = !listenerStarting;
      listenerStopAsked = false;
      // Once a listener has had Hub it goes on without it, so that is not why this one ended.
      if (began && !asked) setHubReached(true);
      // The two other reasons have their own words on Home.
      listeningEnded(asked || pairingAuthFailure?.invalid || pageState("home").offline ? "" : began ? "later" : "start");
      listenerStarting = false;
      showRunAfterListening(asked);
      setStatus("Stopped", asked ? "idle" : "warning");
      hfCredentials?.refresh();
      renderLocalReadinessChecklist();
      const detail = runnerStartupLines.filter(Boolean).join("\n");
      resolveRunnerStartupWaiters(listenerFailure(detail || `Runner exited with code ${code} before listening.`));
    }
}

async function ensureFirstRunEvents() {
  if (firstRunEventsReady) {
    return;
  }
  const listen = await loadTauriListen();
  if (!listen) {
    return;
  }
  firstRunEventsReady = true;
  await listen("runner-first-run-event", (event) => {
    const payload = event?.payload || {};
    const message = firstRunMessageFromEvent(payload);
    if (!message) {
      return;
    }
    renderAssignmentFromFirstRunEvent(payload);
    if (firstRunStatus) {
      firstRunStatus.textContent = message;
    }
    appendLog(`First-run ${payload.type || "event"}: ${message}`);
  });
}

async function clearStoredToken() {
  const invoke = await loadTauriInvoke();
  if (invoke) {
    await invoke("clear_runner_token");
  }
}

function updateTokenState() {
  return pairingReads.start(readTokenState);
}

async function readTokenState(current) {
  let hasToken = false;
  if (pairingRead === "failed") {
    pairingRetrying = true;
    renderPrimaryReadiness();
  }
  // A listener at work has a connection. A look that fails, or that somebody refuses, does not end that,
  // and does not take its benchmark off the screen. When it ends, there is another look.
  const lookedInVain = () => {
    if (!childProcess || !(pairedForUi() || childProcess.connectionKey)) return false;
    pairingRead = "failed";
    pairingRetrying = false;
    renderLocalReadinessChecklist();
    return true;
  };
  try {
    const invoke = await loadTauriInvoke();
    if (invoke) {
      const status = await invoke("runner_pairing_status");
      if (!current()) return pairingReads.latest();
      hasToken = status?.token?.status === "present";
      const hasProfile = status?.profile?.status === "present";
      if (!(hasToken && hasProfile) && lookedInVain()) return;
      pairingRead = "known";
      pairingRetrying = false;
      savedTokenAvailable = hasToken;
      runnerProfileAvailable = hasProfile;
      if (!savedTokenAvailable || !runnerProfileAvailable) {
        hubConnectionVerified = false;
      }
      const profile = status?.profile?.profile || {};
      connectionLabel = profile.label || "";
      setDesktopConnectionKey(savedTokenAvailable && runnerProfileAvailable ? `${profile.runner_id}|${profile.api_url}` : '');
      renderLocalReadinessChecklist();
      return;
    }
    hasToken = false;
  } catch (error) {
    if (!current()) return pairingReads.latest();
    appendLog(`Could not read saved token: ${error.message || error}`);
    if (lookedInVain()) return;
    pairingRead = "failed";
    pairingRetrying = false;
    savedTokenAvailable = false;
    runnerProfileAvailable = false;
    setDesktopConnectionKey('');
    hubConnectionVerified = false;
    renderLocalReadinessChecklist();
    return;
  }
  if (!current()) return pairingReads.latest();
  pairingRead = "known";
  pairingRetrying = false;
  savedTokenAvailable = hasToken;
  runnerProfileAvailable = false;
  setDesktopConnectionKey('');
  if (isTauriRuntime()) {
    if (tokenState) {
      tokenState.textContent = hasToken
        ? "Runner token saved in the OS credential store."
        : "No token saved. Pair with a Hub one-time code before listening for Hub runs.";
    }
    if (hasToken && pairingReadinessStatus) {
      pairingReadinessStatus.textContent = "Pairing token is saved. Start listening when ready.";
    }
    return;
  }

  if (tokenState) {
    tokenState.textContent = hasToken
      ? "Runner token is available."
      : "Development view does not persist tokens; the app uses the OS credential store.";
  }
}

// Only a look that worked and found nothing says that nothing is saved. Before it, and when it failed,
// there can be a connection that works, and nothing removes or replaces that without asking.
const nothingSaved = () => pairingRead === "known" && !savedTokenAvailable && !runnerProfileAvailable;
const savedConnectionWords = () => pairingRead === "known" ? "This machine has a saved connection." : "Runner could not read whether this machine has a saved connection.";

function setStatus(status, tone = "idle") {
  if (shouldPreserveObservedRuntimeStatus(currentObservedRunId, status)) {
    return;
  }
  currentStatusTone = tone;
  if (statusText) {
    statusText.textContent = status;
  }
  if (statusDot) {
    statusDot.dataset.tone = tone;
  }
  renderPrimaryReadiness();
}

function applyHubAuthenticationFailure(error) {
  const failure = hubAuthenticationFailure(error?.message || error);
  if (!failure.invalid) {
    return false;
  }
  pairingAuthFailure = failure;
  hubConnectionVerified = false;
  if (pairingReadinessStatus) {
    pairingReadinessStatus.textContent = `${failure.title}. Pair this machine again to restore Hub access.`;
  }
  renderLocalReadinessChecklist();
  return true;
}

function redactSecrets(message) {
  return String(message || "")
    .replace(/\bigrp_[^\s"']+/gi, "igrp_[redacted]")
    .replace(/\bigrt_[^\s"']+/gi, "igrt_[redacted]")
    .replace(/\bqbhr_[^\s"']+/gi, "qbhr_[redacted]")
    .replace(/\bIGRP-[A-Za-z0-9-]+/g, "IGRP-[redacted]")
    .replace(/\bBearer\s+[^\s"']+/gi, "Bearer [redacted]")
    .replace(/([?&](?:token|signature|signed|x-amz-signature|x-goog-signature)=)[^&\s"']+/gi, "$1[redacted]")
    .replace(/("access_token"\s*:\s*")[^"]+(")/g, "$1[redacted]$2")
    .replace(/("runner_token"\s*:\s*")[^"]+(")/g, "$1[redacted]$2");
}

function appendLog(message) {
  const normalized = redactSecrets(message).trimEnd();
  if (!normalized) {
    return;
  }

  const line = `[${new Date().toLocaleTimeString()}] ${normalized}`;
  const dropped = logLines.length === 400 ? logLines[0] : null;
  logLines = [...logLines, line].slice(-400);
  if (!logOutput) return;
  if (logLines.length === 1) {
    logOutput.textContent = line;
    return;
  }
  // Somebody who reads or selects further up keeps their place. At its end the log follows.
  const follows = logOutput.scrollHeight - logOutput.scrollTop - logOutput.clientHeight < 8;
  const text = logOutput.firstChild;
  if (dropped !== null) {
    const height = logOutput.scrollHeight, top = logOutput.scrollTop;
    text.deleteData(0, dropped.length + 1);
    logOutput.scrollTop = top - (height - logOutput.scrollHeight);
  }
  text.appendData(`\n${line}`);
  if (follows) logOutput.scrollTop = logOutput.scrollHeight;
}

function firstRunMessageFromEvent(payload = {}) {
  if (payload.type === "benchmark_started") {
    return "Native first-run started.";
  }
  if (payload.type === "benchmark_progress") {
    const percent = Number.isFinite(payload.progress_percent) ? ` (${Math.round(payload.progress_percent)}%)` : "";
    return `${payload.message || "Native first-run progress."}${percent}`;
  }
  if (payload.type === "benchmark_completed") {
    return "Native first-run completed.";
  }
  if (payload.type === "error") {
    return payload.message || "Native first-run failed.";
  }
  return "";
}

function renderAssignmentFromFirstRunEvent(payload = {}) {
  if (payload.type === "benchmark_started") {
    renderAssignmentActive({
      title: currentFirstRunUploadRunId() ? assignmentTitleFromRunId(currentFirstRunUploadRunId()) : "Local readiness smoke",
      phase: "Running",
      description: "Runner is executing local work assigned through Hub handoff.",
      progress: 18,
      checkName: "Starting native runtime",
    });
    return;
  }
  if (payload.type === "benchmark_progress") {
    const progress = Number.isFinite(payload.progress_percent) ? payload.progress_percent : 45;
    renderAssignmentActive({
      title: currentFirstRunUploadRunId() ? assignmentTitleFromRunId(currentFirstRunUploadRunId()) : "Local readiness smoke",
      phase: "Running",
      description: "Runner is executing local work assigned through Hub handoff.",
      progress,
      checkName: payload.message || "Native runtime check",
    });
    return;
  }
  if (payload.type === "benchmark_completed") {
    renderAssignmentActive({
      title: currentFirstRunUploadRunId() ? assignmentTitleFromRunId(currentFirstRunUploadRunId()) : "Local readiness smoke",
      phase: "Uploading",
      description: "Local execution is complete. Runner is preparing Hub upload or support artifacts.",
      progress: 86,
      checkName: "Bundle artifact",
    });
    return;
  }
  if (payload.type === "error") {
    renderAssignmentActive({
      title: currentFirstRunUploadRunId() ? assignmentTitleFromRunId(currentFirstRunUploadRunId()) : "Local readiness smoke",
      phase: "Needs attention",
      description: payload.message || "Runner needs attention before this assignment can continue.",
      progress: 100,
      checkName: "See logs for recovery detail",
    });
  }
}

function assignmentTimingSummary(timing = {}) {
  if (timing?.timing_version !== "run_lifecycle_timing_v1") {
    return "";
  }
  const phaseLabels = {
    preflight: "Checking this machine",
    artifact: "Preparing model",
    runtime_model: "Loading runtime and model",
    capability: "Running capability tasks",
    deployment: "Measuring local speed",
    finalization: "Building result bundle",
    upload: "Publishing result",
  };
  const phaseId = String(timing.current_phase || "");
  const elapsed = Number(timing?.phases?.[phaseId]?.elapsed_seconds);
  const elapsedCopy = Number.isFinite(elapsed) && elapsed >= 1
    ? ` · ${elapsed < 60 ? `${Math.round(elapsed)}s` : `${Math.round(elapsed / 60)}m`} in this phase`
    : "";
  return `${phaseLabels[phaseId] || "Benchmark in progress"}${elapsedCopy}`;
}

// Hub has just told this machine there is nothing for it to claim.
function renderNothingToClaim() {
  hubRun.nothingToClaim();
  if (stoppedRunStays({ phase: currentAssignmentPhase, runId: currentAssignmentRunId })) return;
  setPageState('home',{lowDisk:false,needsHf:false});
  // What has just finished here is the news. The run from a link stays saved behind it.
  currentFirstRunUploadRunId() && !recentCompletion ? renderAssignmentFromHandoff({ idle: true }) : renderAssignmentIdle();
  // Listening, and Hub answers: whatever was wrong before is over.
  if (currentStatusTone === "error") setStatus("Ready", "good");
}

function dismissRun() {
  setPageState('home',{lowDisk:false,needsHf:false});
  if (unsettledRunOnScreen()) clearFirstRunHandoff({ renderAssignment: false });
  currentFirstRunUploadRunId() ? renderAssignmentFromHandoff({ force: true }) : renderAssignmentIdle();
  setStatus(childProcess ? "Ready" : "Ready to listen", "good");
}

function renderAssignmentFromListenerEvent(payload = {}) {
  if (payload.type === "assignment_idle") {
    renderNothingToClaim();
    return;
  }
  if (payload.type !== "assignment_update") {
    return;
  }
  const phase = payload.phase || "Running";
  const runId = payload.run_id || payload.runId || "";
  renderModelPreflightFromAssignment(payload);
  const sending = payload.while_sending === true || currentAssignmentPhase === "Uploading" && currentAssignmentRunId === runId;
  const reported = String(payload.check_name || payload.checkName || payload.stage || "");
  const recovery = phase === "Needs attention" ? connectionFailure(payload.description, { sending }) || assignmentEventRecovery(payload)
    // The benchmark was done. Only its result is unconfirmed.
    : sending && reported === "runner_interrupted" ? endedWithListener({ phase: "Uploading", runId, asked: listenerStopAsked }) : null;
  setPageState('home',{lowDisk:recovery ? stoppedForSpace(payload) : false,needsHf:false});
  if (recovery) {
    pendingRequiredRuntime = recovery.requiredRuntime || null;
    pendingManagedRuntimeRepair = ["repair_saved_runtime", "install_managed_runtime"].includes(recovery.kind);
  }
  // A stopped run's check name is the worker's error code. The description already says it in words.
  renderAssignmentActive({
    title: redactSecrets(payload.title || assignmentTitleFromRunId(runId)),
    phase,
    description: redactSecrets(recovery?.description || payload.description || "Runner is processing Hub-assigned work."),
    progress: Number.isFinite(payload.progress) ? payload.progress : phase === "Complete" ? 100 : 32,
    checkName: redactSecrets(recovery?.checkName || (phase === "Interrupted" ? "Interrupted · check this run in Hub before retrying" : "")
      || (assignmentStopped(phase) && /^[a-z0-9]+(_[a-z0-9]+)+$/.test(reported) ? "" : reported)),
    preflightStage: String(payload.preflight?.stage || ""),
    remaining: redactSecrets(payload.remaining || assignmentTimingSummary(payload.lifecycle_timing)),
    runId,
    startedAt: payload.replayed && payload.first_seen_ms ? new Date(payload.first_seen_ms) : null,
  });
  if (assignmentStopped(phase)) {
    setStatus("Needs attention", "error");
  } else if (phase === "Complete") {
    const publishedResultIds = Array.isArray(payload.published_result_ids) ? payload.published_result_ids : [];
    recentCompletion = {
      runId,
      resultId: String(payload.result_id || publishedResultIds[0] || "").trim(),
      bundleId: String(payload.bundle_id || payload.check_name || "").trim(),
      title: redactSecrets(payload.title || assignmentTitleFromRunId(runId)),
      lifecycleTiming: payload.lifecycle_timing || {},
    };
    homeResults?.setRun(runId);
    // The page before this one has told the computer already.
    if (!payload.replayed) void finishNotifications?.completed(runId);
    currentAssignmentResultId = recentCompletion.resultId;
    if (assignmentOpenHubButton) assignmentOpenHubButton.textContent = recentCompletion.resultId ? "Open evidence" : "Open run";
    if (shouldClearCompletedHandoff({ phase, runId, handoffRunId: currentFirstRunUploadRunId() })) {
      clearFirstRunHandoff({ renderAssignment: false });
    }
    setStatus("Complete", "good");
  } else {
    setStatus("Running assignment", "warning");
  }
}

function renderAssignmentFromListenerLine(line = "") {
  const trimmed = String(line || "").trim();
  if (!trimmed) {
    return false;
  }
  if (connectionEndedLine(trimmed) && applyHubAuthenticationFailure(trimmed)) {
    setStatus(pairingAuthFailure?.title || "Pairing expired", "error");
    return true;
  }
  if (currentAssignmentPhase === "Needs attention" && huggingFaceRefused([...runnerStartupLines, trimmed])) {
    setPageState('home',{needsHf:true});
    renderPrimaryReadiness();
  }
  const claimed = trimmed.match(/^Claimed run ([^\.\s]+)\.?/);
  if (claimed) {
    pendingRequiredRuntime = null;
    pendingManagedRuntimeRepair = false;
    const runId = claimed[1];
    renderAssignmentActive({
      title: assignmentTitleFromRunId(runId),
      phase: "Preparing",
      description: "Runner claimed Hub-assigned work and is preparing local execution.",
      progress: 12,
      checkName: "Claim accepted",
      runId,
    });
    setStatus("Running assignment", "warning");
    return true;
  }
  const failed = trimmed.match(/^Run ([^\.\s]+) failed: (.+)$/);
  if (failed) {
    const runId = failed[1];
    if (currentAssignmentRunId === runId && currentAssignmentPhase === "Needs attention") {
      return true;
    }
    const recovery = connectionFailure(failed[2], { sending: currentAssignmentPhase === "Uploading" && currentAssignmentRunId === runId }) || assignmentFailureRecovery(failed[2]);
    pendingRequiredRuntime = recovery.requiredRuntime;
    pendingManagedRuntimeRepair = false;
    renderAssignmentActive({
      title: assignmentTitleFromRunId(runId),
      phase: "Needs attention",
      description: recovery.description,
      progress: 100,
      checkName: recovery.checkName,
      runId,
    });
    setStatus("Needs attention", "error");
    return true;
  }
  if (trimmed.startsWith("Resolving model artifact")) {
    renderAssignmentActive({
      title: assignmentTitleFromRunId(currentAssignmentRunId),
      phase: "Downloading",
      description: "Runner is resolving the Hub-assigned model artifact.",
      progress: 24,
      checkName: "Model artifact",
      runId: currentAssignmentRunId,
    });
    setStatus("Running assignment", "warning");
    return true;
  }
  if (trimmed.startsWith("Running capability suite")) {
    renderAssignmentActive({
      title: assignmentTitleFromRunId(currentAssignmentRunId),
      phase: "Running",
      description: "Runner is executing Hub-assigned checks.",
      progress: 48,
      checkName: "Capability suite",
      runId: currentAssignmentRunId,
    });
    setStatus("Running assignment", "warning");
    return true;
  }
  const capabilityProgress = trimmed.match(/^Capability benchmark (.+?) (?:(started) \((\d+) cases\)|(\d+)\/(\d+) cases|completed(?: with degraded generation quality)?|failed(?: before evaluation produced a trustworthy score)?)\.$/);
  if (capabilityProgress) {
    const benchmarkName = capabilityProgress[1];
    const progressDetail = capabilityProgress[2]
      ? `0/${capabilityProgress[3]}`
      : capabilityProgress[4] && capabilityProgress[5]
        ? `${capabilityProgress[4]}/${capabilityProgress[5]}`
        : capabilityProgress[0].includes("failed")
          ? "failed"
          : "complete";
    renderAssignmentActive({
      title: assignmentTitleFromRunId(currentAssignmentRunId),
      phase: "Running",
      description: "Runner is executing Hub-assigned benchmark checks.",
      progress: assignmentProgressBar ? Number.parseFloat(assignmentProgressBar.style.width) || 52 : 52,
      checkName: `${benchmarkName} ${progressDetail}`,
      runId: currentAssignmentRunId,
    });
    setStatus("Running assignment", "warning");
    return true;
  }
  const deploymentProfile = trimmed.match(/^Running deployment profile (.+)\.\.\.$/);
  if (deploymentProfile) {
    renderAssignmentActive({
      title: assignmentTitleFromRunId(currentAssignmentRunId),
      phase: "Running",
      description: "Runner is executing Hub-assigned deployment checks.",
      progress: 62,
      checkName: deploymentProfile[1],
      runId: currentAssignmentRunId,
    });
    setStatus("Running assignment", "warning");
    return true;
  }
  const completed = trimmed.match(/^Completed bundle (.+)$/);
  if (completed) {
    renderAssignmentActive({
      title: assignmentTitleFromRunId(currentAssignmentRunId),
      phase: "Uploading",
      description: "Execution completed locally. Uploading results to Hub.",
      progress: 94,
      checkName: completed[1],
      runId: currentAssignmentRunId,
    });
    setStatus("Uploading", "warning");
    return true;
  }
  if (trimmed === "No matching run jobs are awaiting execution.") {
    renderNothingToClaim();
    return true;
  }
  return false;
}

function pairingSummary(stdout) {
  try {
    const payload = JSON.parse(stdout || "{}");
    const label = payload.runner_profile?.label || payload.runner_profile?.runner_id || "local runner";
    const profilePath = payload.profile_path ? ` Profile saved at ${payload.profile_path}.` : "";
    return `Paired ${label}.${profilePath}`;
  } catch (_error) {
    return "Pairing completed and the runner profile was saved.";
  }
}

async function loadTauriShell() {
  if (!isTauriRuntime()) {
    return null;
  }

  const shell = await import("@tauri-apps/plugin-shell");
  return shell.Command;
}

async function runDesktopSidecarDiagnostic(args) {
  const invoke = await loadTauriInvoke();
  if (!invoke) {
    return null;
  }
  return invoke("desktop_sidecar_diagnostic", { args });
}

async function executeSidecar(args) {
  const output = await runDesktopSidecarDiagnostic(args);
  if (!output) {
    appendLog(`Development view cannot run: infergrade ${args.join(" ")}`);
    setStatus("Development view", "warning");
    return null;
  }
  appendLog(`Running: infergrade ${args.join(" ")}`);
  if (output.stdout) {
    appendLog(output.stdout);
  }
  if (output.stderr) {
    appendLog(output.stderr);
  }
  if (output.code !== 0) {
    throw new Error(`infergrade ${args[0]} exited with code ${output.code}.`);
  }
  return output;
}

function credentialSourceLabel(source = "") {
  if (source === "typed_input") {
    return "typed credentials";
  }
  if (source === "saved_pairing") {
    return "the saved Runner profile and OS credential store";
  }
  return "missing pairing credentials";
}

async function listenerStartPlan(apiUrl) {
  const invoke = await loadTauriInvoke();
  if (!invoke) {
    return null;
  }
  return invoke("listener_start_plan", {
    apiUrl,
    typedTokenPresent: false,
  });
}

function readApiUrl() {
  const normalized = normalizeDesktopApiUrl(form.elements.apiUrl.value);
  if (normalized !== lastNormalizedApiUrl) {
    hubConnectionVerified = false;
  }
  form.elements.apiUrl.value = normalized;
  lastNormalizedApiUrl = normalized;
  renderHubDisplay();
  renderLocalReadinessChecklist();
  return normalized;
}

// Looked at before anything is asked or removed. The field is in a closed part of Settings.
const UNUSABLE_URL = "This Hub URL cannot be used. Check it, then try again.";
// It is about the address that was there, and goes with it, also when nothing else comes of the press.
// "Connect with code" ends the same reason with other words, because its code is still good.
const urlCorrected = () => { if (pairingWords.startsWith("This Hub URL cannot be used.")) sayPairing(""); };
form.elements.apiUrl.addEventListener("change", () => {
  try {
    normalizeDesktopApiUrl(form.elements.apiUrl.value);
    urlCorrected();
  } catch { /* It still cannot be used. */ }
});
function usableApiUrl() {
  try {
    const url = readApiUrl();
    urlCorrected();
    return url;
  } catch (error) {
    appendLog(`The Hub URL cannot be used: ${error.message || error}`);
    throw Object.assign(new Error(UNUSABLE_URL), { unasked: true, field: "apiUrl" });
  }
}

function runtimeCommandArgs(extraArgs = []) {
  const runtimeId = runtimeIdInput?.value.trim();
  const args = ["install-runtime", "--runtime", "llama.cpp"];
  if (runtimeId) {
    args.push("--runtime-id", runtimeId);
  }
  return [...args, ...extraArgs];
}

function runtimePlanSummary(plan = {}) {
  const updateNotice = runtimeUpdateNotice(plan);
  const recommended = plan.recommended_runtime || {};
  const selected = plan.selected_runtime || {};
  const selectedChannel = plan.selected_channel || {};
  const updatePolicy = plan.update_policy || {};
  const selectedText = selected.status === "stale"
    ? "The selected executable is missing. Replace it with the managed runtime or select an installed llama.cpp binary."
    : selected.status === "invalid"
      ? "The selected runtime record is invalid. Replace it before benchmarking."
      : selected.status === "selected"
        ? "Selected runtime is recorded."
        : "No managed runtime is selected yet.";
  const runtimeText = plan.message || "No install command was run. Review the runtime plan before selecting a runtime.";
  const lane = recommended.platform?.human || recommended.platform_label || recommended.platform || recommended.accelerator || "this machine";
  const channel = selectedChannel.label
    ? `Runtime channel: ${selectedChannel.label}.`
    : "";
  const update = updatePolicy.automatic_updates === false
    ? "Updates are manual."
    : "";
  return [updateNotice, runtimeText, `Recommended lane: ${lane}.`, selectedText, channel, update]
    .filter(Boolean)
    .join(" ");
}

function populateManagedRuntimeOptions(plan = {}) {
  if (!runtimeIdInput) return;
  const current = runtimeIdInput.value;
  const runtimes = plan?.managed_runtime_manifest?.runtimes || [];
  runtimeIdInput.replaceChildren(new Option("Runner-pinned default", ""));
  const host = plan.recommended_runtime?.platform;
  runtimes.filter((runtime) => !host?.system || (runtime.platform?.system === host.system && runtime.platform?.arch === host.arch)).forEach((runtime) => {
    const channel = runtime.channel === "infergrade_stable" ? "Stable fallback" : runtime.channel === "upstream_release" ? "Pinned upstream" : runtime.channel === "previous_release" ? "Previous version" : "Reviewed candidate";
    runtimeIdInput.add(new Option(`${channel} · ${runtime.version_label || runtime.runtime_id}`, runtime.runtime_id));
  });
  if ([...runtimeIdInput.options].some((option) => option.value === current)) runtimeIdInput.value = current;
}

function populateRuntimeCatalog(payload = {}) {
  runtimeCatalogPayload = payload;
  if (!runtimeCatalogSelect || !runtimeCatalogStatus) return;
  const catalog = payload.catalog || {};
  const platform = payload.platform || {};
  const targets = Object.entries(catalog.targets || {}).filter(([, target]) => {
    const custom = target?.custom || {};
    return custom.system === platform.system && custom.arch === platform.arch && custom.maturity !== "revoked";
  });
  runtimeCatalogSelect.replaceChildren();
  if (!targets.length) {
    runtimeCatalogSelect.add(new Option("No compatible reviewed build", ""));
    runtimeCatalogSelect.disabled = true;
    if (runtimeCatalogInstallButton) runtimeCatalogInstallButton.disabled = true;
  } else {
    targets.forEach(([name, target]) => {
      const custom = target.custom || {};
      const origin = custom.runtime_family === "llama.cpp" ? "upstream" : "specialized fork";
      const option = new Option(
        `${custom.version_label || custom.runtime_id || name} · ${origin} · ${custom.support_tier || custom.maturity || "reviewed"}`,
        name,
      );
      option.dataset.runtimeBuildId = custom.runtime_build_id || "";
      runtimeCatalogSelect.add(option);
    });
    runtimeCatalogSelect.disabled = false;
    if (runtimeCatalogInstallButton) runtimeCatalogInstallButton.disabled = false;
  }
  runtimeCatalogStatus.textContent = `Signed catalog v${catalog.versions?.targets || "?"} · ${targets.length} compatible reviewed build${targets.length === 1 ? "" : "s"}.`;
}

async function refreshRuntimeCatalog() {
  if (runtimeCatalogStatus) runtimeCatalogStatus.textContent = "Checking the signed runtime catalog...";
  const invoke = await loadTauriInvoke();
  if (!invoke) {
    if (runtimeCatalogStatus) runtimeCatalogStatus.textContent = "Signed runtime catalog is available inside the desktop app.";
    return null;
  }
  const payload = await invoke("refresh_desktop_runtime_catalog");
  populateRuntimeCatalog(payload || {});
  appendLog(`Signed runtime catalog ready: targets v${payload?.catalog?.versions?.targets || "unknown"}.`);
  return payload;
}

async function installSelectedCatalogRuntime() {
  const targetName = runtimeCatalogSelect?.value || "";
  const selected = runtimeCatalogSelect?.selectedOptions?.[0];
  const runtimeBuildId = selected?.dataset.runtimeBuildId || "";
  if (!targetName || !runtimeBuildId) throw new Error("Choose a reviewed runtime build first.");
  if (runtimeCatalogInstallButton) runtimeCatalogInstallButton.disabled = true;
  llamaRuntimeReadiness = `Installing ${selected.textContent.trim()}...`;
  renderLocalReadinessChecklist();
  const invoke = await loadTauriInvoke();
  if (!invoke) throw new Error("Open the desktop app to install a reviewed runtime.");
  const result = await queueRuntimeInstall(() => invoke("install_required_runtime_catalog_target", {
    targetName,
    consentRuntimeBuildId: runtimeBuildId,
  }));
  llamaRuntimeReadiness = managedRuntimeInstallSummary(result);
  await refreshRuntimeUpdate();
  llamaRuntimeAvailable = true;
  renderLocalReadinessChecklist();
  appendLog(`Installed signed-catalog runtime: ${JSON.stringify(result)}`);
  return result;
}

async function browseExistingRuntime() {
  if (!isTauriRuntime()) throw new Error("Open the desktop app to choose a llama.cpp binary.");
  const { open } = await import("@tauri-apps/plugin-dialog");
  const selected = await open({ multiple: false, directory: false, title: "Choose llama-cli" });
  if (typeof selected === "string" && firstRunRuntimePathInput) {
    firstRunRuntimePathInput.value = selected;
    llamaRuntimeReadiness = "Custom llama-cli selected. Click Use this binary to validate and activate it.";
    renderLocalReadinessChecklist();
  }
  return selected;
}

function managedRuntimeInstallSummary(result = {}) {
  const selection = result.selection || {};
  const archive = selection.archive || {};
  const runtimeId = selection.runtime_id || "managed llama.cpp runtime";
  const signature = archive.independent_signature_verified
    ? "independent signature verified"
    : "no independent signature";
  return `Managed runtime selected: ${runtimeId}. SHA-256 verified; ${signature}.`;
}

function runtimeRemovalSummary(result = {}) {
  if (result.removed_selection || result.removed_managed_files) {
    return result.message || "Selected llama.cpp runtime removed. Install or select a runtime before native first-run.";
  }
  return result.message || "No selected llama.cpp runtime was recorded. Install or select a runtime before native first-run.";
}

function setRuntimeActionDisabled(disabled) {
  // One caller finishing must not re-enable the buttons while another install runs.
  disabled = disabled || llamaRuntimeInstalling;
  if (setupRuntimeButton) setupRuntimeButton.disabled = disabled;
  if (runtimeInstallManagedButton) {
    runtimeInstallManagedButton.disabled = disabled;
  }
  if (runtimeReinstallManagedButton) {
    runtimeReinstallManagedButton.disabled = disabled;
  }
  if (runtimeRemoveSelectedButton) {
    runtimeRemoveSelectedButton.disabled = disabled;
  }
  if (runtimeSelectExistingButton) {
    runtimeSelectExistingButton.disabled = disabled;
  }
}

async function inspectRuntimePlan({ reconcileStale = false } = {}) {
  llamaRuntimeReadiness = "Checking the llama.cpp runtime plan...";
  renderLocalReadinessChecklist();
  const invoke = await loadTauriInvoke();
  if (!invoke) {
    appendLog("Open the desktop app to inspect the native llama.cpp runtime plan.");
    llamaRuntimeReadiness = "Runtime plan is available inside the desktop app.";
    renderLocalReadinessChecklist();
    return null;
  }
  let plan = await invoke("llama_cpp_runtime_plan");
  if (reconcileStale && plan?.selected_runtime?.status === "stale") {
    const removed = await invoke("remove_selected_llama_cpp_runtime", {
      removeManagedFiles: false,
    });
    plan = await invoke("llama_cpp_runtime_plan");
    plan.runtime_reconciliation = {
      stale_selection_cleared: removed?.removed_selection === true,
      immutable_runtime_files_retained: removed?.removed_managed_files !== true,
    };
    appendLog(
      "Cleared a stale selected runtime path during the explicit readiness check. Immutable runtime files were retained."
    );
  }
  llamaRuntimeReadiness = plan?.runtime_reconciliation?.stale_selection_cleared
    ? `Stale selected executable cleared; immutable runtime files were retained. ${runtimePlanSummary(plan)}`
    : runtimePlanSummary(plan);
  llamaRuntimeAvailable = plan?.native_runtime_status === "available";
  llamaRuntimeRead = true;
  recordRuntimeUpdate(plan);
  populateManagedRuntimeOptions(plan);
  renderLocalReadinessChecklist();
  appendLog(`llama.cpp runtime plan: ${JSON.stringify(plan)}`);
  return plan;
}

function recordRuntimeUpdate(plan) {
  llamaRuntimeUpdate = runtimeUpdateNotice(plan);
  llamaRuntimeUpdateId = llamaRuntimeUpdate ? plan.runtime_update.recommended_runtime_id : null;
}

// After any install, selection or removal the old notice no longer applies.
async function refreshRuntimeUpdate() {
  try {
    const invoke = await loadTauriInvoke();
    recordRuntimeUpdate(invoke ? await invoke("llama_cpp_runtime_plan") : null);
  } catch (error) {
    recordRuntimeUpdate(null);
    appendLog(`Could not check for a llama.cpp update: ${error.message || error}`);
  }
  renderLocalReadinessChecklist();
}

async function installRuntimeUpdate() {
  if (!llamaRuntimeUpdateId || llamaRuntimeInstalling) return;
  llamaRuntimeUpdate = "Installing the new llama.cpp. This can take several minutes.";
  renderLocalReadinessChecklist();
  try {
    await installManagedRuntime({ runtimeId: llamaRuntimeUpdateId });
    if (currentStatusTone === "error") {
      setStatus(childProcess ? "Listening" : "Idle", childProcess ? "good" : "idle");
    }
  } catch (error) {
    llamaRuntimeUpdate = "The update did not finish, so your current llama.cpp is still selected. Try again.";
    llamaRuntimeReadiness = llamaRuntimeUpdate;
    setStatus("Runtime install failed", "error");
    appendLog(`Could not install the llama.cpp update: ${error.message || error}`);
  } finally {
    setRuntimeActionDisabled(false);
    renderLocalReadinessChecklist();
  }
}

async function installManagedRuntime(options = {}) {
  try {
    return await queueRuntimeInstall(() => runManagedRuntimeInstall(options));
  } catch (error) {
    engineFailure = engineFailureMessage(error.message || error);
    renderPrimaryReadiness();
    throw error;
  }
}

async function runManagedRuntimeInstall({ reinstall = false, runtimeId = runtimeIdInput?.value.trim() || null } = {}) {
  engineFailure = "";
  llamaRuntimeReadiness = reinstall
    ? "Replacing the selected llama.cpp runtime with the managed runtime. Local binaries are not deleted."
    : "Installing the recommended llama.cpp runtime. This can take a minute...";
  renderLocalReadinessChecklist();
  setRuntimeActionDisabled(true);
  const invoke = await loadTauriInvoke();
  if (!invoke) {
    appendLog("Open the desktop app to install the managed llama.cpp runtime.");
    llamaRuntimeReadiness = "Managed runtime install is available inside the desktop app.";
    renderLocalReadinessChecklist();
    return null;
  }
  if (reinstall) {
    const removed = await invoke("remove_selected_llama_cpp_runtime", {
      removeManagedFiles: true,
    });
    appendLog(`Cleared selected llama.cpp runtime before reinstall: ${JSON.stringify(removed)}`);
  }
  const result = await invoke("install_managed_llama_cpp_runtime", {
    runtimeId,
  });
  llamaRuntimeReadiness = managedRuntimeInstallSummary(result);
  await refreshRuntimeUpdate();
  llamaRuntimeAvailable = true;
  renderLocalReadinessChecklist();
  appendLog(`Installed managed llama.cpp runtime: ${JSON.stringify(result)}`);
  return result;
}

async function installRequiredCatalogRuntime() {
  if (!pendingRequiredRuntime) {
    return null;
  }
  const required = { ...pendingRequiredRuntime };
  assignmentInstallRuntimeButton.disabled = true;
  llamaRuntimeReadiness = `Installing reviewed specialized runtime ${required.runtimeBuildId.slice(0, 12)}…`;
  renderLocalReadinessChecklist();
  const invoke = await loadTauriInvoke();
  if (!invoke) {
    throw new Error("Open the desktop app to install the required runtime.");
  }
  const result = await queueRuntimeInstall(() => invoke("install_required_runtime_catalog_target", {
    targetName: required.targetName,
    consentRuntimeBuildId: required.runtimeBuildId,
  }));
  pendingRequiredRuntime = null;
  llamaRuntimeReadiness = managedRuntimeInstallSummary(result);
  await refreshRuntimeUpdate();
  llamaRuntimeAvailable = true;
  renderLocalReadinessChecklist();
  const runId = currentAssignmentRunId || currentFirstRunUploadRunId();
  let resumed = null;
  let resumeError = "";
  if (runId) {
    try {
      resumed = await invoke("resume_hub_run", {
        apiUrl: readApiUrl(),
        runId,
      });
    } catch (error) {
      resumeError = redactSecrets(String(error?.message || error || "Hub retry failed"));
    }
  }
  if (resumed?.resume_requested) {
    // Hub accepted the request to queue this run again.
    hubRun.queued(runId);
    renderAssignmentActive({
      title: assignmentTitleFromRunId(runId),
      phase: childProcess ? "Ready to claim" : "Ready to start",
      description: childProcess
        ? "The reviewed runtime is installed and this run is requeued. Runner will claim it and repeat exact model preflight."
        : "The reviewed runtime is installed and this run is requeued. Start listening to continue.",
      progress: 10,
      checkName: "Runtime installed · Hub run requeued",
      runId,
      waitingForListener: !childProcess,
    });
    setStatus("Runtime ready · run requeued", "good");
    appendLog(`Installed required signed-catalog runtime and requeued Hub run ${runId}.`);
    return { runtime: result, resume: resumed };
  }
  renderAssignmentActive({
    title: assignmentTitleFromRunId(runId),
    phase: "Ready to retry",
    description: resumeError
      ? "The required runtime is installed, but Hub could not requeue the run. Retry it from Hub; Runner will bind this runtime automatically."
      : "The required runtime is installed. Retry this benchmark from Hub; Runner will bind it automatically for this model.",
    progress: 100,
    checkName: "Specialized runtime ready",
    runId,
  });
  if (resumeError) {
    setStatus("Runtime ready · retry in Hub", "warning");
    appendLog(`Installed required signed-catalog runtime, but Hub retry failed: ${resumeError}`);
  } else {
    appendLog(`Installed required signed-catalog runtime: ${JSON.stringify(result)}`);
  }
  return { runtime: result, resume: null, resumeError };
}

async function resumeRunAfterRuntimeRepair(runtimeResult, checkName) {
  const invoke = await loadTauriInvoke();
  if (!invoke) throw new Error("Open the desktop app to retry this benchmark.");
  const runId = currentAssignmentRunId || currentFirstRunUploadRunId();
  if (!runId) {
    renderAssignmentActive({
      title: "Runtime ready",
      phase: "Ready to retry",
      description: "The runtime is ready. Return to Hub and queue the benchmark again.",
      progress: 100,
      checkName,
    });
    return { runtime: runtimeResult, resume: null };
  }
  let resumed = null;
  let resumeError = "";
  try {
    resumed = await invoke("resume_hub_run", { apiUrl: readApiUrl(), runId });
  } catch (error) {
    resumeError = redactSecrets(String(error?.message || error || "Hub retry failed"));
  }
  if (!resumed?.resume_requested) {
    renderAssignmentActive({
      title: assignmentTitleFromRunId(runId),
      phase: "Ready to retry",
      description: "The runtime is repaired, but Hub could not requeue this run. Retry it from Hub; Runner will repeat all claim-bound checks.",
      progress: 100,
      checkName: "Runtime repaired",
      runId,
    });
    setStatus("Runtime ready · retry in Hub", "warning");
    if (resumeError) appendLog(`Runtime repaired, but Hub retry failed: ${resumeError}`);
    return { runtime: runtimeResult, resume: null, resumeError };
  }
  // Hub accepted the request to queue this run again.
  hubRun.queued(runId);
  renderAssignmentActive({
    title: assignmentTitleFromRunId(runId),
    phase: childProcess ? "Ready to claim" : "Ready to start",
    description: childProcess
      ? "The runtime is repaired and this run is requeued. Runner will repeat exact artifact, runtime, and model checks."
      : "The runtime is repaired and this run is requeued. Start listening to continue.",
    progress: 10,
    checkName,
    runId,
    waitingForListener: !childProcess,
  });
  setStatus("Runtime ready · run requeued", "good");
  return { runtime: runtimeResult, resume: resumed };
}

async function repairManagedRuntimeAndRetry() {
  if (!pendingManagedRuntimeRepair) return null;
  const invoke = await loadTauriInvoke();
  if (!invoke) throw new Error("Open the desktop app to repair the runtime.");
  await runtimeInstallsSettled();
  const plan = await invoke("llama_cpp_runtime_plan");
  const required = catalogRuntimeRepairRequirement(plan);
  let result;
  if (required) {
    llamaRuntimeReadiness = `Repairing reviewed runtime ${required.runtimeBuildId.slice(0, 12)}…`;
    renderLocalReadinessChecklist();
    result = await queueRuntimeInstall(() => invoke("install_required_runtime_catalog_target", {
      targetName: required.targetName,
      consentRuntimeBuildId: required.runtimeBuildId,
    }));
  } else {
    result = await installManagedRuntime({ reinstall: plan?.selected_runtime?.status !== "not_selected" });
  }
  pendingManagedRuntimeRepair = false;
  llamaRuntimeReadiness = managedRuntimeInstallSummary(result);
  await refreshRuntimeUpdate();
  llamaRuntimeAvailable = true;
  renderLocalReadinessChecklist();
  appendLog("Runtime repair completed; the failed run will be requeued for all claim-bound checks.");
  return resumeRunAfterRuntimeRepair(result, "Runtime repaired · Hub run requeued");
}

async function removeSelectedRuntime() {
  llamaRuntimeReadiness = "Removing the selected llama.cpp runtime record...";
  renderLocalReadinessChecklist();
  setRuntimeActionDisabled(true);
  const invoke = await loadTauriInvoke();
  if (!invoke) {
    appendLog("Open the desktop app to remove the selected llama.cpp runtime.");
    llamaRuntimeReadiness = "Runtime removal is available inside the desktop app.";
    renderLocalReadinessChecklist();
    return null;
  }
  const result = await invoke("remove_selected_llama_cpp_runtime", {
    removeManagedFiles: true,
  });
  llamaRuntimeReadiness = runtimeRemovalSummary(result);
  llamaRuntimeAvailable = false;
  await refreshRuntimeUpdate();
  renderLocalReadinessChecklist();
  appendLog(`Removed selected llama.cpp runtime: ${JSON.stringify(result)}`);
  return result;
}

function readFirstRunModelPath() {
  const modelPath = currentFirstRunModelPath();
  if (!modelPath) {
    throw new Error("Select a local GGUF model file before running assigned local work.");
  }
  if (!selectableLocalModel(modelPath, discoveredModelPath)) {
    throw new Error("Use a local GGUF model file for assigned local work.");
  }
  modelPathReadiness = `First-run model selected: ${modelPath}`;
  renderLocalReadinessChecklist();
  return modelPath;
}

function readFirstRunRuntimePath() {
  return firstRunRuntimePathInput?.value.trim() || null;
}

async function downloadStarterGguf() {
  const invoke = await loadTauriInvoke();
  if (!invoke) {
    throw new Error("Open the desktop app to download the starter model.");
  }
  if (downloadStarterGgufButton) {
    downloadStarterGgufButton.disabled = true;
    downloadStarterGgufButton.textContent = "Downloading...";
  }
  modelPathReadiness = "Downloading the starter GGUF into InferGrade's local cache...";
  renderLocalReadinessChecklist();
  const result = await invoke("download_starter_gguf");
  const modelPath = String(result?.path || "").trim();
  if (!modelPath) {
    throw new Error("Starter model download did not return a local path.");
  }
  if (firstRunModelPathInput) {
    firstRunModelPathInput.value = modelPath;
  }
  modelPathReadiness = `Starter model ready: ${modelPath}`;
  renderLocalReadinessChecklist();
  appendLog(`Starter GGUF ready: ${JSON.stringify(result)}`);
  return result;
}

function firstRunHandoffFromUrl() {
  return firstRunHandoffFromParams(new URLSearchParams(window.location.search || ""), (reason) => {
    appendLog(`Ignored first-run handoff with ${reason}.`);
  });
}

function firstRunHandoffFromDeepLinks(urls) {
  const values = Array.isArray(urls) ? urls : [];
  for (const value of values) {
    const handoff = firstRunHandoffFromDeepLink(value, (reason) => {
      appendLog(`Ignored first-run handoff with ${reason}.`);
    });
    if (handoff.runId) {
      return handoff;
    }
  }
  return { runId: "", workerId: "", apiUrl: "", expectedRunnerVersion: "", expectedContractVersion: "" };
}

function emptyObservedRuntimeHandoff() {
  return { observedRunId: "", apiUrl: "" };
}

function showObservedRuntimeStartAction() {
  if (observedRuntimeStartButton) {
    observedRuntimeStartButton.textContent = "Run local check";
    observedRuntimeStartButton.hidden = false;
    observedRuntimeStartButton.disabled = false;
  }
  if (observedRuntimeOpenHubButton) {
    observedRuntimeOpenHubButton.hidden = true;
  }
}

function showObservedRuntimeHubAction(label, target = "build") {
  currentObservedRunId = "";
  currentObservedApiUrl = "";
  if (observedRuntimeStartButton) {
    observedRuntimeStartButton.disabled = true;
    observedRuntimeStartButton.hidden = true;
  }
  if (observedRuntimeOpenHubButton) {
    observedRuntimeOpenHubButton.textContent = label;
    observedRuntimeOpenHubButton.dataset.hubTarget = target;
    observedRuntimeOpenHubButton.hidden = false;
  }
}

function showObservedRuntimeUncertainFailureActions() {
  if (observedRuntimeStartButton) {
    observedRuntimeStartButton.textContent = "Retry local check";
    observedRuntimeStartButton.hidden = false;
  }
  if (observedRuntimeOpenHubButton) {
    observedRuntimeOpenHubButton.textContent = "Check status in Hub";
    observedRuntimeOpenHubButton.dataset.hubTarget = "build";
    observedRuntimeOpenHubButton.hidden = false;
  }
}

function observedRuntimeHandoffFromUrl() {
  const href = window.location.href || "";
  if (!href.startsWith("infergrade-runner:")) {
    return emptyObservedRuntimeHandoff();
  }
  return observedRuntimeHandoffFromDeepLink(href, (reason) => {
    appendLog(`Ignored observed-runtime handoff with ${reason}.`);
  });
}

function observedRuntimeHandoffFromDeepLinks(urls) {
  for (const value of Array.isArray(urls) ? urls : []) {
    const handoff = observedRuntimeHandoffFromDeepLink(value, (reason) => {
      appendLog(`Ignored observed-runtime handoff with ${reason}.`);
    });
    if (handoff.observedRunId) {
      return handoff;
    }
  }
  return emptyObservedRuntimeHandoff();
}

function applyObservedRuntimeHandoff(incomingHandoff = null) {
  const handoff = incomingHandoff || observedRuntimeHandoffFromUrl();
  if (!handoff.observedRunId) {
    if (observedRuntimeStatus && !currentObservedRunId) {
      observedRuntimeStatus.textContent = "Start this check from Hub, then paste the URL your model server already exposes.";
    }
    return;
  }
  if (observedRuntimeCheckRunning) {
    appendLog("Ignored a new observed check while the current local check is running.");
    return;
  }
  currentObservedRunId = handoff.observedRunId;
  currentObservedApiUrl = handoff.apiUrl || currentObservedApiUrl || "";
  showObservedRuntimeStartAction();
  if (observedRuntimeStatus) {
    observedRuntimeStatus.textContent = "Paste the endpoint URL below. Runner will choose and run five short checks.";
  }
  setStatus("Local check ready", "good");
  if (observedRuntimeEndpointInput) {
    openModelCheck();
    document.querySelector("[data-check-panel]").open=true;
    observedRuntimeEndpointInput.focus();
  }
}

function observedRuntimeFailureMessage(message = "") {
  const text = String(message || "");
  if (/model_not_available|multiple models/i.test(text)) {
    return "Runner could not select exactly one model from this endpoint. Make sure it exposes one model, then start a fresh check from Hub.";
  }
  if (/observed-run link expired|expired.*observation/i.test(text)) {
    return "This observation expired. Start a fresh observed check from Hub.";
  }
  if (/already has a different result|terminal conflict/i.test(text)) {
    return "This observation already contains a different result. Start a fresh observed check from Hub.";
  }
  if (/10-minute safety limit|exceeded.*safety limit/i.test(text)) {
    return "The local check reached its 10-minute safety limit. Confirm the model server is responsive, then start a fresh observed check from Hub.";
  }
  if (/Hub API URL|valid Hub API/i.test(text)) {
    return "Enter the Hub API URL this Runner is paired with, then try the observed check again.";
  }
  if (/pair this machine|pairing|token/i.test(text)) {
    return "Pair this machine with Hub before uploading a local check.";
  }
  if (/localhost|loopback|endpoint/i.test(text)) {
    return "Use one reachable localhost OpenAI-compatible endpoint, such as http://127.0.0.1:8000/v1.";
  }
  return "The local check could not be completed. Check the model server and try again.";
}

async function runObservedRuntimeCheck() {
  const endpoint = observedRuntimeEndpointInput?.value.trim() || "";
  if (heldBack()) {
    if (observedRuntimeStatus) observedRuntimeStatus.textContent = heldBack();
    throw new Error(heldBack());
  }
  if (!endpoint) {
    const message = "Enter the localhost OpenAI-compatible endpoint that is already running.";
    if (observedRuntimeStatus) observedRuntimeStatus.textContent = message;
    setStatus("Local check needs attention", "error");
    throw new Error(message);
  }
  if (!currentObservedRunId) {
    const message = "Start this check from Hub before entering the local endpoint.";
    if (observedRuntimeStatus) observedRuntimeStatus.textContent = message;
    setStatus("Local check needs attention", "error");
    throw new Error(message);
  }
  const invoke = await loadTauriInvoke();
  if (!invoke) {
    const message = "Open the desktop app to run this local check.";
    if (observedRuntimeStatus) observedRuntimeStatus.textContent = message;
    setStatus("Local check needs attention", "error");
    throw new Error(message);
  }
  if (observedRuntimeStartButton) {
    observedRuntimeStartButton.disabled = true;
  }
  observedRuntimeCheckRunning = true;
  if (observedRuntimeStatus) {
    observedRuntimeStatus.textContent = "Running five short checks. This may take several minutes on a cold or slow model; keep the model server open…";
  }
  setStatus("Local check running", "warning");
  try {
    const apiUrl = currentObservedApiUrl || normalizeDesktopApiUrl(form.elements.apiUrl.value);
    const payload = await invoke("run_observed_runtime", {
      endpoint,
      observedRunId: currentObservedRunId,
      observedApiUrl: apiUrl,
    });
    const presentation = observedRuntimeUploadPresentation(payload?.summary);
    if (observedRuntimeStatus) {
      observedRuntimeStatus.textContent = presentation.message;
    }
    setStatus(presentation.status, presentation.tone);
    showObservedRuntimeHubAction(presentation.hubLabel);
    return payload;
  } catch (error) {
    const rawMessage = String(error?.message || error || "");
    const message = observedRuntimeFailureMessage(rawMessage);
    if (observedRuntimeStatus) {
      observedRuntimeStatus.textContent = `${message} Check Hub before retrying; it may already have recorded the failure.`;
    }
    setStatus("Local check needs attention", "error");
    showObservedRuntimeUncertainFailureActions();
    throw new Error(message);
  } finally {
    observedRuntimeCheckRunning = false;
    renderLocalReadinessChecklist();
    if (observedRuntimeStartButton) {
      observedRuntimeStartButton.disabled = false;
    }
  }
}

function applyPairingIntentFromDeepLinks(urls) {
  if (!(Array.isArray(urls) ? urls : []).some(isPairingIntentDeepLink)) return false;
  showDesktopPage("settings");
  // The code field is off until then.
  if (connecting()) {
    if (!codePairing && !devicePairingCompleting) sayPairing("Runner is waiting for your approval in the browser. To use a code instead, choose Stop waiting first.");
    pairState.scrollIntoView({ block: "start" });
    return true;
  }
  document.querySelector(".pair-code").open = true;
  form.elements.pairCode?.focus({ preventScroll: true });
  sayPairing("Pairing code copied in Hub. Paste it below, then choose Connect with code.");
  pairState.scrollIntoView({ block: "start" });
  form.elements.pairCode?.scrollIntoView({ block: "nearest" });
  setStatus("Finish pairing", "warning");
  return true;
}

function applyFirstRunHandoff(incomingHandoff = null) {
  const urlHandoff = incomingHandoff || firstRunHandoffFromUrl();
  const storedRunId = window.localStorage.getItem(FIRST_RUN_HANDOFF_RUN_ID_STORAGE_KEY) || "";
  const storedWorkerId = window.localStorage.getItem(FIRST_RUN_HANDOFF_WORKER_ID_STORAGE_KEY) || "";
  const runId = urlHandoff.runId || storedRunId;
  const workerId = urlHandoff.runId ? urlHandoff.workerId : storedWorkerId;
  const expectedRunnerVersion = urlHandoff.expectedRunnerVersion || "";
  const expectedContractVersion = urlHandoff.expectedContractVersion || "";
  currentHandoffRunId = runId;
  currentHandoffWorkerId = workerId;
  if (urlHandoff.runId && urlHandoff.apiUrl) {
    form.elements.apiUrl.value = urlHandoff.apiUrl;
    lastNormalizedApiUrl = urlHandoff.apiUrl;
    window.localStorage.setItem(API_URL_STORAGE_KEY, urlHandoff.apiUrl);
  }
  if (runId && firstRunUploadRunIdInput && !firstRunUploadRunIdInput.value.trim()) {
    firstRunUploadRunIdInput.value = runId;
  }
  if (workerId && firstRunUploadWorkerIdInput && !firstRunUploadWorkerIdInput.value.trim()) {
    firstRunUploadWorkerIdInput.value = workerId;
  }
  if (urlHandoff.runId) {
    window.localStorage.setItem(FIRST_RUN_HANDOFF_RUN_ID_STORAGE_KEY, urlHandoff.runId);
    if (urlHandoff.workerId) {
      window.localStorage.setItem(FIRST_RUN_HANDOFF_WORKER_ID_STORAGE_KEY, urlHandoff.workerId);
    } else {
      window.localStorage.removeItem(FIRST_RUN_HANDOFF_WORKER_ID_STORAGE_KEY);
      if (firstRunUploadWorkerIdInput) {
        firstRunUploadWorkerIdInput.value = "";
      }
    }
  }
  if (firstRunHandoffStatus) {
    const versionCopy = expectedRunnerVersion
      ? ` Hub expects Runner ${expectedRunnerVersion}${expectedContractVersion ? ` with contract ${expectedContractVersion}` : ""}.`
      : "";
    firstRunHandoffStatus.textContent = runId
      ? `Ready to upload this first-run result to Hub run ${runId}.${versionCopy}`
      : "If Hub opened Desktop with a run handoff, this fills automatically.";
  }
  renderAssignmentFromHandoff();
  renderLocalReadinessChecklist();
}

async function initFirstRunDeepLinkHandoff() {
  applyFirstRunHandoff();
  applyObservedRuntimeHandoff();
  if (!isTauriRuntime()) {
    return;
  }
  await confirmHandoff().catch((error) => {
    appendLog(`Could not confirm saved Hub handoff status: ${error.message || error}`);
  });
  try {
    const { getCurrent, onOpenUrl } = await import("@tauri-apps/plugin-deep-link");
    const currentUrls = await getCurrent();
    applyPairingIntentFromDeepLinks(currentUrls);
    const currentObservedHandoff = observedRuntimeHandoffFromDeepLinks(currentUrls);
    if (currentObservedHandoff.observedRunId) {
      applyObservedRuntimeHandoff(currentObservedHandoff);
    }
    const startHandoff = firstRunHandoffFromDeepLinks(currentUrls);
    if (startHandoff.runId) {
      applyFirstRunHandoff(startHandoff);
      await confirmHandoff().catch((error) => {
        appendLog(`Could not confirm Hub handoff status: ${error.message || error}`);
      });
      appendLog(`Received Hub first-run handoff for run ${startHandoff.runId}.`);
    }
    await onOpenUrl((urls) => {
      applyPairingIntentFromDeepLinks(urls);
      const observedHandoff = observedRuntimeHandoffFromDeepLinks(urls);
      if (observedHandoff.observedRunId) {
        applyObservedRuntimeHandoff(observedHandoff);
      }
      const handoff = firstRunHandoffFromDeepLinks(urls);
      if (!handoff.runId) {
        return;
      }
      applyFirstRunHandoff(handoff);
      setStatus("Hub run handoff received", "good");
      appendLog(`Received Hub first-run handoff for run ${handoff.runId}.`);
      confirmHandoff().catch((error) => {
        appendLog(`Could not confirm Hub handoff status: ${error.message || error}`);
      });
    });
  } catch (error) {
    appendLog(`Could not initialize Hub first-run handoff links: ${error.message || error}`);
  }
}

// A run arrived by link. Ask Hub about it, and show what Hub says where that
// stops this machine from starting it: paused, or already running elsewhere.
async function confirmHandoff() {
  const result = await hubRun.check();
  if (!result || result.stale_handoff_cleared) return;
  const presentation = assignmentPreflightPresentation({
    runId: result.run_id, status: result.status, terminal: result.terminal === true, listening: Boolean(childProcess),
  });
  if (presentation?.blocking) renderAssignmentPreflightOutcome(result, { asked: true });
}

function readFirstRunUploadRunId() {
  const runId = currentFirstRunUploadRunId();
  if (runId) {
    window.localStorage.setItem(FIRST_RUN_HANDOFF_RUN_ID_STORAGE_KEY, runId);
  }
  return runId || null;
}

function readFirstRunUploadWorkerId() {
  const workerId = firstRunUploadWorkerIdInput?.value.trim() || currentHandoffWorkerId || "";
  if (workerId) {
    window.localStorage.setItem(FIRST_RUN_HANDOFF_WORKER_ID_STORAGE_KEY, workerId);
  }
  return workerId || null;
}

function clearFirstRunHandoff({ renderAssignment = true } = {}) {
  window.localStorage.removeItem(FIRST_RUN_HANDOFF_RUN_ID_STORAGE_KEY);
  window.localStorage.removeItem(FIRST_RUN_HANDOFF_WORKER_ID_STORAGE_KEY);
  currentHandoffRunId = "";
  currentHandoffWorkerId = "";
  if (firstRunUploadRunIdInput) {
    firstRunUploadRunIdInput.value = "";
  }
  if (firstRunUploadWorkerIdInput) {
    firstRunUploadWorkerIdInput.value = "";
  }
  if (firstRunHandoffStatus) {
    firstRunHandoffStatus.textContent = "Hub upload complete. Start another run from Hub when you want to add more evidence.";
  }
  if (renderAssignment) {
    renderAssignmentIdle();
  }
}

function firstRunArtifactText(payload = lastFirstRunPayload) {
  const paths = [
    payload?.artifact?.path,
    payload?.bundle_artifact?.path,
  ].filter(Boolean);
  return paths.join("\n");
}

function updateFirstRunSupportActions() {
  const hasArtifact = Boolean(firstRunArtifactText());
  if (firstRunAgainButton) {
    firstRunAgainButton.disabled = !lastFirstRunPayload;
    firstRunAgainButton.hidden = !lastFirstRunPayload;
  }
  if (firstRunAnotherModelButton) {
    firstRunAnotherModelButton.disabled = !lastFirstRunPayload && !currentFirstRunModelPath();
    firstRunAnotherModelButton.hidden = !lastFirstRunPayload;
  }
  if (copyArtifactPathButton) {
    copyArtifactPathButton.disabled = !hasArtifact;
    copyArtifactPathButton.hidden = !hasArtifact;
  }
  if (retryFirstRunUploadButton) {
    const uploaded = lastFirstRunPayload?.upload?.uploaded === true;
    retryFirstRunUploadButton.disabled = !lastFirstRunPayload || uploaded || !currentFirstRunUploadRunId();
    retryFirstRunUploadButton.hidden = !lastFirstRunPayload?.upload?.error;
  }
}

function clearFirstRunLocalState({ clearModel = false } = {}) {
  lastFirstRunPayload = null;
  localFirstRunAttempted = false;
  if (clearModel && firstRunModelPathInput) {
    firstRunModelPathInput.value = "";
  }
  modelPathReadiness = currentFirstRunModelPath()
    ? `First-run model selected: ${currentFirstRunModelPath()}`
    : "Download the public starter model above, or paste a local GGUF path.";
  nativeSuiteReadiness = "Run a readiness check to verify local execution for Hub-assigned work.";
  if (firstRunStatus) {
    firstRunStatus.textContent = clearModel
      ? "Choose another local GGUF model before running."
      : "Ready to run this assigned local smoke again.";
  }
  updateFirstRunSupportActions();
  renderLocalReadinessChecklist();
}

async function copyTextToClipboard(text, label) {
  if (!text) {
    throw new Error(`${label} is not available yet.`);
  }
  if (!navigator.clipboard?.writeText) {
    throw new Error("Clipboard is unavailable in this view.");
  }
  await navigator.clipboard.writeText(text);
  appendLog(`${label} copied.`);
}

async function copyArtifactPath() {
  await copyTextToClipboard(firstRunArtifactText(), "Copy artifact path");
}

async function copySupportSummary() {
  const invoke = await loadTauriInvoke();
  if (!invoke) {
    appendLog("Open the desktop app to copy a support summary.");
    return;
  }
  const payload = await invoke("desktop_support_summary", {
    firstRunArtifact: lastFirstRunPayload,
    recentErrors: logLines.slice(-8),
  });
  await copyTextToClipboard(JSON.stringify(payload, null, 2), "Copy support summary");
}

async function retryFirstRunUpload() {
  if (!lastFirstRunPayload) {
    throw new Error("Retry upload requires completed local assigned work.");
  }
  const uploadRunId = readFirstRunUploadRunId() || lastFirstRunPayload?.upload?.run_id;
  if (!uploadRunId) {
    throw new Error("Enter a Hub run ID before retrying upload.");
  }
  const artifactPath = lastFirstRunPayload?.artifact?.path || "";
  const bundleArtifactPath = lastFirstRunPayload?.bundle_artifact?.path || "";
  if (!artifactPath || !bundleArtifactPath) {
    throw new Error("Retry upload requires saved local result and bundle artifacts.");
  }
  const uploadWorkerId = readFirstRunUploadWorkerId();
  const invoke = await loadTauriInvoke();
  if (!invoke) {
    appendLog("Open the desktop app to retry upload.");
    return;
  }
  retryFirstRunUploadButton.disabled = true;
  firstRunStatus.textContent = "Retrying Hub upload from the local first-run artifact...";
  const payload = await invoke("retry_desktop_native_first_run_upload", {
    artifactPath,
    bundleArtifactPath,
    uploadRunId,
    uploadWorkerId,
  });
  lastFirstRunPayload = payload;
  updateFirstRunSupportActions();
  if (payload?.upload?.uploaded) {
    firstRunStatus.textContent = `Uploaded bundle ${payload.upload.bundle_id} to Hub run ${payload.upload.run_id}.`;
    clearFirstRunHandoff();
    setStatus("First benchmark uploaded", "good");
  } else {
    firstRunStatus.textContent = `Upload failed: ${payload?.upload?.error || "unknown Hub upload error"}`;
    setStatus("Upload failed", "error");
  }
  appendLog(`Retried native first-run upload: ${JSON.stringify(payload)}`);
}

async function startRunner(options = {}) {
  if (childProcess) {
    appendLog("Runner is already listening.");
    return;
  }
  if (listenerStarting || removingConnection || closingForUpdate) return;
  listenerStarting = true;
  listenerEnded = "";
  listenerTrouble = "";
  // What the last try ran into says nothing about this one.
  setHubReached(true);
  setStatus("Starting", "warning");
  try {
    return await beginListening(options);
  } catch (error) {
    // The listener's own end is handled where it says so.
    if (!error.fromListener) {
      const text = error.message || error;
      const authFailure = applyHubAuthenticationFailure(error);
      const trouble = authFailure ? "" : hubTrouble(text);
      if (trouble) setHubReached(false, trouble);
      // Missing llama.cpp has its own words, for as long as it is missing.
      else if (!authFailure && (llamaRuntimeAvailable || !engineFailure)) {
        listenerTrouble = userSafeStartFailure(text);
        listeningEnded("start");
      }
      setStatus(authFailure ? pairingAuthFailure?.title || "Pairing expired" : trouble ? HUB_AWAY : "Not listening", authFailure ? "error" : "warning");
    }
    throw error;
  } finally {
    if (!childProcess) listenerStarting = false;
    renderPrimaryReadiness();
  }
}

const startListening = () => startRunner().catch((error) => appendLog(`Could not start Runner: ${error.message || error}`));

// The Mac app's browser leaves the focus on a control that has just been hidden, and drops it a moment later.
const focusLost = () => document.activeElement === document.body || document.activeElement?.matches(":disabled, [hidden], [hidden] *");
// A pressed button that is off has lost the focus. In Settings it goes to the line that says what is going
// on, at once: a download can take minutes. After that the place is the reader's.
const keepPlace = (button, work) => {
  let moved = false;
  const back = () => {
    if (moved || !focusLost()) return;
    moved = button.disabled || button.hidden;
    if (!moved) button.focus({ preventScroll: true });
    else if (button.closest("[data-runner-form]")) focusPairState();
  };
  // Somebody who has pressed something else since has a place of their own.
  const left = () => { moved = true; };
  document.addEventListener("pointerdown", left, true);
  setTimeout(back);
  return work.finally(back).finally(() => document.removeEventListener("pointerdown", left, true));
};

async function beginListening({ confirmStarted = false }) {
  const apiUrl = readApiUrl();
  window.localStorage.setItem(API_URL_STORAGE_KEY, apiUrl);
  lastAssignmentEventType = "";

  const invoke = await loadTauriInvoke();
  if (!invoke) {
    setStatus("Development view", "warning");
    appendLog("Open the desktop app to start the local Runner.");
    return;
  }

  let handoff = null;
  try {
    handoff = await checkSavedRun();
  } catch (error) {
    appendLog(`Could not confirm saved Hub handoff before listening: ${error.message || error}`);
    throw error;
  }
  const startDisposition = handoffListenerStartDisposition({
    runId: handoff?.run_id || "",
    status: handoff?.status || "",
    terminal: handoff?.terminal === true,
  });
  if (!startDisposition.allowed) {
    renderAssignmentPreflightOutcome(handoff, { asked: true });
    appendLog(`Runner listener start blocked: ${startDisposition.presentation.checkName}.`);
    return { started: false, disposition: startDisposition };
  }

  await runtimeInstallsSettled();
  const runtimePlan = await inspectRuntimePlan();
  if (runtimePlan?.native_runtime_status !== "available") {
    if (runtimePlan?.selected_runtime?.status !== "not_selected") {
      throw new Error("The selected runtime needs repair before listening. Open Runtime options to repair it.");
    }
    setStatus("Preparing runtime", "warning");
    try {
      await installManagedRuntime();
    } finally {
      setRuntimeActionDisabled(false);
    }
  }
  await ensureRunnerListenerEvents();
  while (connectionChange) await connectionChange;
  if (pairingRead !== "known") await updateTokenState();
  if (nothingSaved()) throw new Error("This machine was disconnected before listening began.");
  if (closingForUpdate) throw new Error("An update is being installed. Listening can start once Runner is open again.");
  runnerStartupLines = [];
  endedListener = null;
  const listenerConnectionKey = desktopConnectionKey;
  const spawn = invoke("start_runner_listener", {
    apiUrl,
    typedToken: null,
  });
  listenerSpawn = spawn.then(() => {}, () => {});
  const output = await spawn;
  if (output?.status === "already_running") {
    takeOverListener(output);
    appendLog("Runner is listening already.");
    return { started: true };
  }
  // It can end before this page hears that it began.
  if (output?.pid && output.pid === endedListener) throw listenerFailure(runnerStartupLines.join("\n") || "Runner exited before listening.");
  const plan = output?.plan || {};
  if(output?.credential_warning)appendLog(output.credential_warning);
  const runner = plan.runner_id ? ` for ${plan.runner_id}` : "";
  appendLog(
    `Runner start plan: ${plan.execution_mode || "default mode"} using ${credentialSourceLabel(plan.credential_source)}${runner}.`
  );
  listenerStopAsked = false;
  // The native side reads the saved connection itself. Another program can have saved a different one meanwhile.
  const began = output?.connection?.runner_id ? `${output.connection.runner_id}|${output.connection.api_url}` : listenerConnectionKey;
  if (began !== listenerConnectionKey) setDesktopConnectionKey(began);
  childProcess = { rustManaged: true, pid: output?.pid || null, connectionKey: began };
  setStatus("Listening", "good");
  renderLocalReadinessChecklist();
  const saved = currentFirstRunUploadRunId();
  // A failed run keeps its reason until it is dismissed or another run begins.
  if (saved && !(saved !== currentAssignmentRunId && stoppedRunStays({ phase: currentAssignmentPhase, runId: currentAssignmentRunId }))) {
    renderAssignmentFromHandoff({ force: true });
  }
  appendLog(`Started infergrade listener for ${apiUrl}.`);
  if (confirmStarted) {
    const earlyFailure = await waitForEarlyRunnerFailure();
    if (earlyFailure) {
      throw earlyFailure;
    }
  }
  return { started: true };
}

function sayPairing(message) {
  pairingWords = message;
  pairingWordsFor = "";
  renderConnection();
}
function focusPairState() {
  pairState.tabIndex = -1;
  pairState.focus({ preventScroll: true });
  pairState.scrollIntoView({ block: "nearest" });
}
// One connection is made at a time. Once Hub has accepted it, it can no longer be called off.
function renderPairingControls() {
  const busy = connecting(), settling = codePairing || devicePairingCompleting;
  document.querySelector("[data-browser-pair-runner]").disabled = busy;
  pairButton.disabled = busy;
  for (const name of ["apiUrl", "pairCode", "runnerLabel"]) form.elements[name].disabled = busy;
  for (const button of [...resetPairingButtons, repairPairingButton]) if (button) button.disabled = settling;
  renderPrimaryReadiness();
}
// The part of Settings about the connection, for a press on Home. The line and the buttons are in view.
function showConnection() {
  showDesktopPage("settings", { focus: false });
  focusPairState();
  pairState.closest(".setting-row").scrollIntoView({ block: "center" });
}
// The code to approve. The button that was pressed is off now, and the code can be below the window.
function showDeviceCode() {
  const panel = document.querySelector("[data-device-pairing]"), code = panel.querySelector("[data-device-user-code]");
  code.tabIndex = -1;
  if (focusLost() || document.activeElement === pairState || document.activeElement?.matches("h1")) code.focus({ preventScroll: true });
  panel.scrollIntoView({ block: "center" });
}
function hideDevicePairing() {
  const panel = document.querySelector("[data-device-pairing]");
  const held = panel.contains(document.activeElement);
  panel.hidden = true;
  return held;
}
// A token without the rest, or one that Hub refused. A new connection cannot start while it is saved.
const savedConnectionIsDead = () => !nothingSaved() && Boolean(pairingAuthFailure?.invalid || pairingRead === "known" && savedTokenAvailable && !runnerProfileAvailable);

async function connectRunnerInBrowser({ fromHome = false } = {}) {
  const invoke = await loadTauriInvoke();
  const apiUrl = invoke ? usableApiUrl() : "";
  if (invoke && !connecting()) {
    // What was found earlier can have changed, and a look that was refused can work now.
    await updateTokenState();
    const dead = savedConnectionIsDead();
    // The native side refuses this too, but only when it can see the token at that moment.
    if (pairedForUi() && !dead) throw Object.assign(new Error("This machine is already connected. Disconnect it before connecting another account."), { unasked: true });
    // One that cannot work goes before the new one is there. Another one goes when the new one comes. This
    // machine asks first, and asks where the button was pressed.
    if (dead || !nothingSaved() && !pairedForUi()) {
      const why = dead && pairingAuthFailure?.invalid ? "Hub no longer accepts the saved connection." : "Runner cannot use what is saved of the old connection.";
      const agreed = await askKnowingListener(dead ? { title: "Reconnect this machine?", yes: "Reconnect" } : { title: "Replace this machine’s connection?", yes: "Connect" }, (listening) => dead
        ? `${why} ${listening ? "Listening stops, a benchmark that is running will be interrupted, and Runner" : "Runner"} removes it now, then you approve this machine again in your browser. Until you do, this machine is not connected.`
        : `${savedConnectionWords()} Once you approve this machine in your browser, ${listening ? "listening stops, a benchmark that is running is interrupted, and " : ""}the new connection replaces what is saved.`);
      if (!agreed || connecting()) return;
      if (dead && savedConnectionIsDead()) await removeConnection(invoke);
    }
  }
  if (fromHome) showConnection();
  if (!invoke) { sayPairing("Open the desktop app to connect this machine in your browser."); return; }
  if (codePairing || removingConnection) return;
  browserPairing ??= devicePairingController({
    invoke, openExternal: openExternalUrl,
    // Each answer from Hub repeats the same words. Only new ones replace what the line says.
    onStatus: (message, { waiting = false } = {}) => {
      if (message === devicePairingStatus) return;
      devicePairingStatus = message;
      if (waiting) appendLog(`While waiting for the approval: ${message}`);
      sayPairing(connectingFailure(message, { waiting }));
    },
    onIssued: (issued) => {
      document.querySelector("[data-device-user-code]").textContent = issued.user_code;
      document.querySelector("[data-device-expiry]").textContent = `Expires in ${Math.ceil(issued.expires_in / 60)} minutes. Approve only if this is your machine.`;
      document.querySelector("[data-device-pairing]").hidden = false;
      showDeviceCode();
      renderPrimaryReadiness();
    },
    onActive: (active) => {
      renderPairingControls();
      // Trying again is the next step once waiting is over.
      if (!active && hideDevicePairing()) document.querySelector("[data-browser-pair-runner]").focus({ preventScroll: true });
    },
    onCompleting: (completing) => {
      devicePairingCompleting = completing;
      if (completing && hideDevicePairing()) focusPairState();
      renderPairingControls();
    },
    onStopped: async () => { sayPairing("Stopped waiting. You can start a new connection."); await updateTokenState(); },
    onPaired: async (output) => {
      hubConnectionVerified = false;
      pairingAuthFailure = null;
      setHubReached(true);
      appendLog(pairingSummary(JSON.stringify(output || {})));
      if (!await oldListenerStopped()) return;
      setStatus("Paired", "good");
      await listenAfterConnecting();
    },
  });
  devicePairingStatus = "";
  await browserPairing.start(apiUrl, form.elements.runnerLabel.value.trim());
}

// A new connection is saved. What still listens with the old one stops first.
async function oldListenerStopped() {
  try {
    if (childProcess) {
      sayPairing(`Connected. Stopping the old listener first. ${stopTakes(indexState?.taken)}`);
      await stopListening();
    }
  } catch (error) {
    appendLog(`Could not stop the old listener: ${error.message || error}`);
  }
  await updateTokenState();
  if (childProcess) sayPairing("Connected, but Runner still listens with the old connection. Choose Stop listening, then Start listening.");
  return !childProcess;
}

// The last step of connecting, in the browser or with a code. The connection is saved, whatever happens here.
async function listenAfterConnecting() {
  // From here on Settings says how far listening is.
  pairingWords = "";
  try {
    await startRunner({ confirmStarted: true });
  } catch (error) {
    appendLog(`Could not start Runner after pairing: ${error.message || error}`);
    await checkRunnerStartupSelfTest();
  }
}
form.addEventListener('keydown',event=>{
  if(event.key!=='Enter'||event.isComposing||event.target.name!=='pairCode'&&event.target.name!=='runnerLabel')return;
  event.preventDefault();pairButton.click();
});
function showField(name) {
  const field = form.elements[name];
  field.closest("details").open = true;
  field.focus({ preventScroll: true });
  field.scrollIntoView({ block: "center" });
  // Why is said above it, and is no use out of view.
  pairState.scrollIntoView({ block: "nearest" });
}
const connectInBrowser=options=>connectRunnerInBrowser(options).catch(error=>{
  appendLog(`Could not connect in the browser: ${error.message||error}`);
  // Said where it can be seen, also when the button was on Home.
  if(options?.fromHome)showConnection();
  sayPairing(error.unasked?error.message:"Runner could not remove the saved connection. Try again. The reason is in Activity, under Live Runner logs.");
  if(error.field)showField(error.field);
});
document.querySelector('[data-browser-pair-runner]').onclick=()=>connectInBrowser();
document.querySelector('[data-device-open-browser]').onclick=()=>browserPairing?.open().catch(()=>sayPairing('Could not open your browser. Check your default browser and try again.'));
document.querySelector('[data-device-cancel]').onclick=()=>browserPairing?.cancel().catch(error=>sayPairing(connectingFailure(error.message||error)));

async function pairRunner() {
  if (connecting()) return;
  const apiUrl = readApiUrl();
  const pairCode = form.elements.pairCode.value.trim();
  const runnerLabel = form.elements.runnerLabel.value.trim();
  if (!pairCode) {
    throw Object.assign(new Error("Paste the pairing code from Hub first."), { unasked: true });
  }
  window.localStorage.setItem(API_URL_STORAGE_KEY, apiUrl);

  const invoke = await loadTauriInvoke();
  if (!invoke) {
    setStatus("Development view", "warning");
    sayPairing("Open the desktop app to redeem pairing codes and pair this machine.");
    appendLog("Open the desktop app to pair this machine.");
    return;
  }
  // A code that works takes the place of the saved connection. One that does not changes nothing.
  await updateTokenState();
  // After Hub refused a connection only its token is left. A whole one can have come since then.
  const refused = pairingAuthFailure?.invalid && pairingRead === "known" && !runnerProfileAvailable;
  if (childProcess || !nothingSaved() && !refused) {
    const agreed = await askKnowingListener({ title: "Replace this machine’s connection?", yes: "Replace" }, (listening) => listening
      ? "This machine is connected and listening. If the code works, listening stops, a benchmark that is running is interrupted, and the new connection replaces the saved one."
      : `${savedConnectionWords()} If the code works, the new connection replaces what is saved.`);
    if (!agreed) return;
  }
  // Another attempt can have begun while this one looked and asked.
  if (connecting()) return;

  codePairing = true;
  renderPairingControls();
  sayPairing("Checking the code…");
  if (focusLost()) focusPairState();
  try {
    const stopped = await changeConnection(async () => {
      const output = await invoke("redeem_runner_pairing", {
        apiUrl,
        pairCode,
        label: runnerLabel || null,
      });
      hubConnectionVerified = false;
      pairingAuthFailure = null;
      setHubReached(true);
      appendLog(pairingSummary(JSON.stringify(output || {})));
      form.elements.pairCode.value = "";
      return oldListenerStopped();
    });
    if (!stopped) return;
    setStatus("Paired", "good");
    await listenAfterConnecting();
  } finally {
    codePairing = false;
    renderPairingControls();
  }
}

// Removes the saved connection, after asking. Returns false when it is still there.
async function resetPairing(question = {
  title: "Disconnect this machine?",
  yes: "Disconnect",
  after: "To use this machine with Hub again, you connect it again.",
}) {
  const finishing = () => Object.assign(new Error("Finishing this connection. Try disconnecting again in a moment."), { unasked: true });
  if (codePairing || devicePairingCompleting) throw finishing();
  if (browserPairing?.isActive()) await browserPairing.cancel();
  if (!childProcess) await updateTokenState();
  if (childProcess || !nothingSaved()) {
    const agreed = await askKnowingListener(question, (listening) => listening
      ? `It stops listening, and a benchmark that is running will be interrupted. ${question.after}`
      : `${savedConnectionWords()} Runner removes what is saved. ${question.after}`);
    if (!agreed) return false;
  }
  if (connecting()) throw finishing();
  form.elements.pairCode.value = "";
  await removeConnection(await loadTauriInvoke());
  // Its runs cannot be looked up or retried any more.
  if (assignmentStopped(currentAssignmentPhase)) dismissRun();
  setHubReached(true);
  setStatus("Idle", "idle");
  sayPairing("Disconnected. You can connect this machine again here.");
  return true;
}

// Asks in words that are true when the answer comes: listening can begin while the question is open.
async function askKnowingListener({ title, yes }, message) {
  for (;;) {
    const listening = Boolean(childProcess);
    if (!await askFirst({ title, yes, message: message(listening) })) return false;
    if (listening || !childProcess) return true;
  }
}

// One change at a time. A listener that is about to start waits for this, and one that is just starting is
// there when the work begins.
async function changeConnection(work) {
  while (connectionChange) await connectionChange;
  let done;
  connectionChange = new Promise((resolve) => { done = resolve; });
  try {
    await listenerSpawn;
    return await work();
  } finally {
    connectionChange = null;
    done();
  }
}

// What listens stops first, and nothing starts to listen meanwhile.
async function removeConnection(invoke) {
  removingConnection = true;
  // What was said before was about the connection as it was, or about a field that has been corrected since.
  pairingWords = "";
  renderPairingControls();
  try {
    await changeConnection(async () => {
      if (childProcess) await stopListening();
      try {
        if (invoke) appendLog(`Reset pairing state: ${JSON.stringify(await invoke("reset_runner_pairing") || {})}`);
        else await clearStoredToken();
        hubConnectionVerified = false;
        pairingAuthFailure = null;
        listenerEnded = "";
        // A run that waits for this machine waits for the connection that is gone. The next one is another machine to Hub.
        if (currentFirstRunUploadRunId()) {
          clearFirstRunHandoff({ renderAssignment: false });
          if (!stoppedRunOnScreen()) renderAssignmentIdle();
        }
      } finally {
        // Removing can fail halfway.
        await updateTokenState();
      }
    });
  } finally {
    removingConnection = false;
    renderPairingControls();
  }
}

async function runDesktopSelfTest() {
  const output = await executeSidecar(["desktop-self-test"]);
  if (!output) {
    return;
  }
  setStatus("Runner self-test passed", "good");
}

async function runNativeFirstRun() {
  if (nativeFirstRunBusy) return;
  if (heldBack()) {
    firstRunStatus.textContent = heldBack();
    return;
  }
  const modelPath = readFirstRunModelPath();
  const runtimePath = readFirstRunRuntimePath();
  const uploadRunId = readFirstRunUploadRunId();
  const uploadWorkerId = readFirstRunUploadWorkerId();
  const invoke = await loadTauriInvoke();
  if (!invoke) {
    firstRunStatus.textContent = "Open the desktop app to run assigned local work.";
    appendLog("Development view cannot run assigned local work.");
    return;
  }

  await ensureFirstRunEvents();
  nativeFirstRunBusy = true;
  localFirstRunAttempted = true;
  firstRunStartButton.disabled = true;
  setStatus("First benchmark running", "warning");
  firstRunStatus.textContent = "Starting assigned local work...";
  try {
    const payload = await invoke("run_desktop_native_first_run", {
      modelPath,
      runtimePath,
      uploadRunId,
      uploadWorkerId,
    });
    lastFirstRunPayload = payload;
    updateFirstRunSupportActions();
    const result = payload?.result || {};
    const metrics = result.metrics || {};
    const speed = Number.isFinite(metrics.decode_tokens_per_second)
      ? `${metrics.decode_tokens_per_second.toFixed(2)} tokens/sec`
      : "speed unavailable";
    const ttft = Number.isFinite(metrics.time_to_first_token_ms)
      ? `${metrics.time_to_first_token_ms} ms TTFT`
      : "TTFT unavailable";
    const artifactPath = payload?.artifact?.path ? ` Artifact: ${payload.artifact.path}.` : "";
    const bundlePath = payload?.bundle_artifact?.path ? ` Bundle payload: ${payload.bundle_artifact.path}.` : "";
    const uploadStatus = payload?.upload?.uploaded
      ? ` Uploaded bundle ${payload.upload.bundle_id} to Hub run ${payload.upload.run_id}.`
      : payload?.upload?.error
        ? ` Upload failed: ${payload.upload.error}`
        : " Not uploaded; enter a Hub run ID to attach this evidence to a run.";
    firstRunStatus.textContent = `Completed native first-run (${speed}, ${ttft}).${artifactPath}${bundlePath}${uploadStatus}`;
    modelPathReadiness = payload?.upload?.uploaded
      ? "Native first-run completed and uploaded to Hub with native_first_run evidence."
      : payload?.upload?.error
        ? "Native first-run completed locally, but Hub upload failed. Keep the local artifacts and retry upload after fixing pairing or run access."
        : "Native first-run completed locally with result and bundle artifacts.";
    nativeSuiteReadiness = payload?.upload?.uploaded
      ? "Native first-run completed and uploaded through the paired desktop runner."
      : payload?.upload?.error
        ? "Native first-run evidence exists locally; Hub upload still needs a valid paired runner and run ID."
        : "Native first-run completed locally with native_first_run evidence and a Hub-compatible bundle preview.";
    if (payload?.upload?.uploaded) {
      clearFirstRunHandoff();
      renderAssignmentActive({
        title: assignmentTitleFromRunId(payload.upload.run_id),
        phase: "Complete",
        description: `Uploaded bundle ${payload.upload.bundle_id} to Hub.`,
        progress: 100,
        checkName: "Upload complete",
      });
    } else {
      applyFirstRunHandoff();
      renderAssignmentActive({
        title: currentFirstRunUploadRunId() ? assignmentTitleFromRunId(currentFirstRunUploadRunId()) : "Local readiness smoke",
        phase: payload?.upload?.error ? "Needs attention" : "Complete",
        description: payload?.upload?.error
          ? "Local execution completed, but Hub upload needs recovery."
          : "Local execution completed. Open Hub or support details for next steps.",
        progress: 100,
        checkName: payload?.upload?.error ? "Upload recovery" : "Local artifact ready",
      });
    }
    setStatus("First benchmark complete", "good");
    renderLocalReadinessChecklist();
    appendLog(`Native first-run result: ${JSON.stringify(payload)}`);
  } catch (error) {
    const message = error.message || error;
    firstRunStatus.textContent = `Native first-run failed: ${message}`;
    setStatus("First benchmark failed", "error");
    renderAssignmentActive({
      title: currentFirstRunUploadRunId() ? assignmentTitleFromRunId(currentFirstRunUploadRunId()) : "Local readiness smoke",
      phase: "Needs attention",
      description: "Local execution failed. Logs are available in Details and support.",
      progress: 100,
      checkName: "Failure recovery",
    });
    appendLog(`Native first-run failed: ${message}`);
  } finally {
    nativeFirstRunBusy = false;
    renderLocalReadinessChecklist();
    renderFirstRunChecklist();
    updateFirstRunSupportActions();
  }
}

async function stopRunner(question = {
  title: "Stop listening?",
  message: indexState?.state === "running"
    ? "The capability index run that is running goes back to the queue. It continues where it stopped when you listen again."
    : "A benchmark that is running will be interrupted. Partial results may be resumable.",
  yes: "Stop listening",
}) {
  if (!childProcess) {
    return;
  }

  if (childProcess.preview) {
    childProcess = null;
    setStatus("Paused", "warning");
    renderLocalReadinessChecklist();
    appendLog("Preview listener stopped.");
    return;
  }

  if (!await askFirst(question)) return;
  // While the question was open, listening can have ended by itself.
  if (childProcess) await stopListening();
}

// One stop at a time. A second press, or Disconnect meanwhile, waits for the same one.
function stopListening() {
  if (listenerStop.of !== childProcess) {
    const of = childProcess, inSettings = document.activeElement?.closest("[data-runner-form]");
    listenerStop = { of, failed: null, done: endListening().then(() => null, (error) => {
      if (listenerStop.of === of) listenerStop.failed = of;
      throw error;
    }).finally(() => {
      if (listenerStop.of === of) listenerStop = { of: null, done: null, failed: listenerStop.failed };
      renderPrimaryReadiness();
    }) };
    renderPrimaryReadiness();
    // The pressed button is off now. The line says what is going on.
    if (inSettings && focusLost()) focusPairState();
  }
  return listenerStop.done;
}

async function endListening() {
  const stopping = childProcess;
  const invoke = await loadTauriInvoke();
  if (invoke && childProcess.rustManaged) {
    listenerStopAsked = true;
    try {
      await invoke("stop_runner_listener");
    } catch (error) {
      // It was asked to stop and is only slow. When it ends, that is no surprise.
      if (!/has not confirmed that listening stopped|stop request is already in progress/.test(String(error.message || error))) listenerStopAsked = false;
      throw error;
    }
  } else if (typeof childProcess.kill === "function") {
    await childProcess.kill();
  }
  appendLog("Stop requested.");
  // It has ended by now. Its last event may still be on its way, and finds nothing left to do.
  if (childProcess !== stopping) return;
  childProcess = null;
  listenerStarting = false;
  showRunAfterListening(true);
  renderPrimaryReadiness();
}

pairButton.addEventListener("click", () => {
  pairRunner().catch(async (error) => {
    appendLog(`Could not pair Runner: ${error.message || error}`);
    // Saving can fail halfway, so what is saved is read again. A machine that is connected stays so.
    if (!error.unasked) await updateTokenState();
    if (!pairedForUi()) setStatus("Not connected", "warning");
    sayPairing(error.unasked ? error.message : pairingFailureMessage(error.message || error));
    if (focusLost() || document.activeElement === pairButton || document.activeElement === pairState) form.elements.pairCode.focus({ preventScroll: true });
    pairState.scrollIntoView({ block: "nearest" });
  });
});

resetPairingButtons.forEach((button) => button.addEventListener("click", () => {
  keepPlace(button, resetPairing().catch((error) => {
    sayPairing(error.unasked ? error.message : "Disconnecting did not finish. Try Disconnect again. The reason is in Activity, under Live Runner logs.");
    appendLog(`Could not reset pairing: ${error.message || error}`);
  }));
}));

startButtons.forEach((button) => button.addEventListener("click", () => keepPlace(button, startListening())));

repairPairingButton?.addEventListener("click", () => {
  // An address that cannot be used is found out before anything is removed.
  Promise.resolve().then(usableApiUrl)
    .then(() => resetPairing({ title: "Reconnect this machine?", yes: "Reconnect", after: "Then you approve this machine again in your browser. Until you do, it is not connected." }))
    .then((removed) => { if (removed) return connectInBrowser({ fromHome: true }); })
    .catch((error) => {
      sayPairing(error.unasked ? error.message : "Disconnecting did not finish. Try Disconnect again. The reason is in Activity, under Live Runner logs.");
      if (error.field) showField(error.field);
      appendLog(`Could not prepare pairing recovery: ${error.message || error}`);
    });
});

assignmentStartListeningButton?.addEventListener("click", startListening);

stopButtons.forEach((button) => button.addEventListener("click", () => {
  keepPlace(button, stopRunner().catch((error) => {
    sayPairing(error.unasked ? error.message : "Listening did not stop yet. Try again in a moment. The reason is in Activity, under Live Runner logs.");
    appendLog(`Could not stop Runner: ${error.message || error}`);
  }));
}));

// While the log is closed or on another page it has no height, and cannot be moved to its last lines.
if (logOutput) {
  let shown = false;
  new ResizeObserver(() => {
    const now = logOutput.clientHeight > 0;
    if (now && !shown) logOutput.scrollTop = logOutput.scrollHeight;
    shown = now;
  }).observe(logOutput);
}
// In a low window the last lines, with the reason, would be below the edge. Only the press that opens the log
// moves the page: on a later visit it may stand open below what the reader came for.
logDisclosure?.querySelector("summary")?.addEventListener("click", () => {
  if (!logDisclosure.open) logDisclosure.addEventListener("toggle", keepLogInView, { once: true });
});

clearLogsButton.addEventListener("click", () => {
  logLines = [];
  logOutput.textContent = "Waiting for Runner output...";
});

themeChoiceButtons.forEach((button) => {
  button.addEventListener("click", () => chooseThemeMode(button.dataset.themeChoice));
});

runtimePlanButton?.addEventListener("click", () => {
  inspectRuntimePlan().catch((error) => {
    llamaRuntimeReadiness = "Runtime plan unavailable. See logs for the technical detail.";
    renderLocalReadinessChecklist();
    setStatus("Runtime check failed", "error");
    appendLog(`Could not inspect llama.cpp runtime plan: ${error.message || error}`);
  });
});

supportDetails?.addEventListener("toggle", () => {
  if (supportDetails.open && !runtimeCatalogPayload) {
    refreshRuntimeCatalog().catch((error) => {
      if (runtimeCatalogStatus) runtimeCatalogStatus.textContent = "Could not load the runtime catalog; retry or choose a managed or custom build.";
      if(runtimeCatalogRefreshButton)runtimeCatalogRefreshButton.hidden=false;
      appendLog(`Could not refresh signed runtime catalog: ${error.message || error}`);
    });
  }
});

runtimeCatalogRefreshButton?.addEventListener("click", () => {
  refreshRuntimeCatalog().catch((error) => {
    if (runtimeCatalogStatus) runtimeCatalogStatus.textContent = "Could not load the runtime catalog; check your connection and retry.";
    if(runtimeCatalogRefreshButton)runtimeCatalogRefreshButton.hidden=false;
    appendLog(`Could not refresh signed runtime catalog: ${error.message || error}`);
  });
});

runtimeCatalogInstallButton?.addEventListener("click", () => {
  installSelectedCatalogRuntime()
    .then(() => setStatus("Reviewed runtime ready", "good"))
    .catch((error) => {
      setStatus("Runtime install failed", "error");
      appendLog(`Could not install reviewed runtime: ${error.message || error}`);
    })
    .finally(() => {
      if (runtimeCatalogInstallButton) runtimeCatalogInstallButton.disabled = false;
    });
});

runtimeBrowseExistingButton?.addEventListener("click", () => {
  browseExistingRuntime().catch((error) => {
    setStatus("Runtime selection failed", "error");
    appendLog(`Could not choose a custom llama.cpp binary: ${error.message || error}`);
  });
});

runtimeInstallManagedButton?.addEventListener("click", () => {
  installManagedRuntime()
    .catch((error) => {
      llamaRuntimeReadiness = "Managed runtime install failed. Retry install, remove the selected runtime, or select an existing llama.cpp binary.";
      renderLocalReadinessChecklist();
      setStatus("Runtime install failed", "error");
      appendLog(`Could not install managed llama.cpp runtime: ${error.message || error}`);
    })
    .finally(() => {
      setRuntimeActionDisabled(false);
    });
});

assignmentDismissButton?.addEventListener("click", () => {
  dismissRun();
  // The button is gone with the panel.
  document.querySelector('[data-primary-state-title]')?.focus({ preventScroll: true });
});

assignmentInstallRuntimeButton?.addEventListener("click", () => {
  const repairingManagedRuntime = !pendingRequiredRuntime && pendingManagedRuntimeRepair;
  if (!pendingRequiredRuntime && !pendingManagedRuntimeRepair) return;
  assignmentInstallRuntimeButton.disabled = true;
  const action = pendingRequiredRuntime ? installRequiredCatalogRuntime() : repairManagedRuntimeAndRetry();
  Promise.resolve(action)
    .catch((error) => {
      setStatus(repairingManagedRuntime ? "Runtime repair failed" : "Required runtime install failed", "error");
      appendLog(
        repairingManagedRuntime
          ? `Could not repair the saved runtime: ${error.message || error}`
          : `Could not install required signed-catalog runtime: ${error.message || error}`
      );
    })
    .finally(() => {
      assignmentInstallRuntimeButton.disabled = false;
    });
});

runtimeReinstallManagedButton?.addEventListener("click", () => {
  installManagedRuntime({ reinstall: true })
    .catch((error) => {
      llamaRuntimeReadiness = "Managed runtime reinstall failed. Remove the selected runtime or select an existing llama.cpp binary.";
      renderLocalReadinessChecklist();
      setStatus("Runtime reinstall failed", "error");
      appendLog(`Could not reinstall managed llama.cpp runtime: ${error.message || error}`);
    })
    .finally(() => {
      setRuntimeActionDisabled(false);
    });
});

runtimeRemoveSelectedButton?.addEventListener("click", () => {
  removeSelectedRuntime()
    .catch((error) => {
      llamaRuntimeReadiness = "Runtime removal failed. See logs for the technical detail.";
      renderLocalReadinessChecklist();
      setStatus("Runtime removal failed", "error");
      appendLog(`Could not remove selected llama.cpp runtime: ${error.message || error}`);
    })
    .finally(() => {
      setRuntimeActionDisabled(false);
    });
});

runtimeSelectExistingButton?.addEventListener("click", () => {
  const runtimePath = readFirstRunRuntimePath();
  if (!runtimePath) {
    llamaRuntimeReadiness = "Choose llama-cli or llama-cli.exe from the full llama.cpp release archive. A standalone llama.exe launcher is not the benchmark runtime.";
    renderLocalReadinessChecklist();
    firstRunRuntimePathInput?.focus();
    return;
  }
  llamaRuntimeReadiness = "Looking for an installed llama.cpp runtime...";
  renderLocalReadinessChecklist();
  loadTauriInvoke()
    .then((invoke) => {
      if (!invoke) {
        appendLog("Open the desktop app to select an installed llama.cpp runtime.");
        llamaRuntimeReadiness = "Runtime selection is available inside the desktop app.";
        return null;
      }
      return invoke("select_existing_llama_cpp_runtime", {
        runtimePath,
        runtimeId: null,
      });
    })
    .then((selection) => {
      if (!selection) {
        return;
      }
      llamaRuntimeReadiness = "Installed llama.cpp runtime selected. No install command was run.";
      llamaRuntimeAvailable = true;
      renderLocalReadinessChecklist();
      refreshRuntimeUpdate();
      appendLog(`Selected llama.cpp runtime: ${JSON.stringify(selection)}`);
    })
    .catch((error) => {
      llamaRuntimeReadiness = "No installed llama.cpp runtime selected. See logs for the technical detail.";
      renderLocalReadinessChecklist();
      setStatus("Runtime selection failed", "error");
      appendLog(`Could not select installed llama.cpp runtime: ${error.message || error}`);
    });
});

refreshModelCacheButton?.addEventListener("click", () => {
  modelCachePage = 0;
  refreshModelCache().then(() => keepFocus(refreshModelCacheButton)).catch((error) => {
    if (modelCacheStatus) {
      modelCacheStatus.textContent = "Could not inspect cached models.";
    }
    appendLog(`Could not inspect model cache: ${error.message || error}`);
  });
});

modelCachePreviousButton?.addEventListener("click", () => {
  modelCachePage = Math.max(0, modelCachePage - 1);
  renderModelCache(modelCachePayload);
});

modelCacheNextButton?.addEventListener("click", () => {
  modelCachePage += 1;
  renderModelCache(modelCachePayload);
});

clearModelCacheButton?.addEventListener("click", () => {
  clearModelCache().catch((error) => {
    setPageState('models',{cacheStatus:error.unasked ? error.message : `Could not clear downloads: ${error.message || error}`});
    appendLog(`Could not clear model cache: ${error.message || error}`);
  });
});

downloadStarterGgufButton?.addEventListener("click", () => {
  downloadStarterGguf()
    .then(() => {
      setStatus("Starter model ready", "good");
      if (firstRunStatus) {
        firstRunStatus.textContent = "Starter model verified. Run the local check when the runtime is ready.";
      }
    })
    .catch((error) => {
      const message = error.message || String(error);
      modelPathReadiness = `Starter model download failed: ${String(message).replace(/\.$/, "")}. Retry, or paste a local GGUF path.`;
      if (firstRunStatus) firstRunStatus.textContent = modelPathReadiness;
      renderLocalReadinessChecklist();
      setStatus("Model download failed", "error");
      appendLog(`Could not download starter GGUF: ${message}`);
    })
    .finally(() => {
      if (downloadStarterGgufButton) {
        downloadStarterGgufButton.disabled = false;
        downloadStarterGgufButton.textContent = "Download public starter model (~638 MB)";
      }
      updateFirstRunSupportActions();
    });
});

firstRunModelPathInput?.addEventListener("input", () => {
  const modelPath = currentFirstRunModelPath();
  modelPathReadiness = modelPath
    ? selectableLocalModel(modelPath, discoveredModelPath)
      ? `First-run model selected: ${modelPath}`
      : "Use a local GGUF model file for native first-run."
    : "Download the public starter model above, or paste a local GGUF path.";
  updateFirstRunSupportActions();
  renderLocalReadinessChecklist();
});

firstRunUploadRunIdInput?.addEventListener("input", () => {
  renderAssignmentFromHandoff();
  renderLocalReadinessChecklist();
});

firstRunStartButton?.addEventListener("click", () => {
  runNativeFirstRun().catch((error) => {
    const message = error.message || String(error);
    if (firstRunStatus) {
      firstRunStatus.textContent = message;
    }
    setStatus("First benchmark blocked", "error");
    appendLog(`Could not start native first-run: ${message}`);
  });
});

observedRuntimeStartButton?.addEventListener("click", () => {
  runObservedRuntimeCheck().catch(() => {
    // The bounded, user-safe failure is already rendered in the observed panel.
  });
});

firstRunAgainButton?.addEventListener("click", () => {
  openModelCheck();
  document.querySelector("[data-check-panel]").open=true;
  clearFirstRunLocalState();
  runNativeFirstRun().catch((error) => {
    const message = error.message || String(error);
    if (firstRunStatus) {
      firstRunStatus.textContent = message;
    }
    setStatus("First benchmark blocked", "error");
    appendLog(`Could not rerun native first-run: ${message}`);
  });
});

firstRunAnotherModelButton?.addEventListener("click", () => {
  openModelCheck();
  document.querySelector("[data-check-panel]").open=true;
  clearFirstRunLocalState({ clearModel: true });
  setStatus("Choose another model", "idle");
  appendLog("Cleared local first-run result state; choose another GGUF model to run.");
});

retryFirstRunUploadButton?.addEventListener("click", () => {
  retryFirstRunUpload().catch((error) => {
    const message = error.message || String(error);
    if (firstRunStatus) {
      firstRunStatus.textContent = message;
    }
    setStatus("Upload retry blocked", "error");
    appendLog(`Could not retry first-run upload: ${message}`);
    updateFirstRunSupportActions();
  });
});

copyArtifactPathButton?.addEventListener("click", () => {
  copyArtifactPath().catch((error) => appendLog(`Could not copy artifact path: ${error.message || error}`));
});

copySupportSummaryButton?.addEventListener("click", () => {
  copySupportSummary().catch((error) => appendLog(`Could not copy support summary: ${error.message || error}`));
});

runnerSelfTestButton?.addEventListener("click", () => {
  runDesktopSelfTest().catch((error) => {
    setStatus("Runner self-test failed", "error");
    appendLog(`Runner self-test failed: ${error.message || error}`);
  });
});

checkUpdateButton?.addEventListener("click", () => {
  checkForAppUpdate().catch((error) => appendLog(`Could not check updates: ${error.message || error}`));
});

installUpdateButton?.addEventListener("click", () => {
  installPendingUpdate().catch((error) => appendLog(`Could not install update: ${error.message || error}`));
});

relaunchUpdateButton?.addEventListener("click", () => {
  relaunchAfterUpdate().catch((error) => appendLog(`Could not relaunch: ${error.message || error}`));
});

readinessCheckButton?.addEventListener("click", () => {
  runReadinessCheck().catch(() => {
    // Home says why, and offers to try again.
    if (pageState("home").offline || engineFailure && !llamaRuntimeAvailable) return;
    if (supportDetails) {
      showDesktopPage("settings");
      supportDetails.open = true;
    }
  });
});

openHubButtons.forEach((button) => {
  button.addEventListener("click", () => {
    openHub(button.dataset.hubTarget || "home").catch((error) => appendLog(`Could not open Hub: ${error.message || error}`));
  });
});

viewLogsButton?.addEventListener("click", showLog);

initTheme();
initFirstRunDeepLinkHandoff().catch((error) => appendLog(`Could not initialize first-run handoff: ${error.message || error}`));
renderReleaseStatus().catch((error) => appendLog(`Could not render release status: ${error.message || error}`));
refreshRunnerCliVersion().catch((error) => appendLog(`Could not check Runner CLI version: ${error.message || error}`));
checkRunnerStartupSelfTest().catch((error) => appendLog(`Could not run startup self-test: ${error.message || error}`));
checkDesktopReadiness()
  .then(() => inspectRuntimePlan())
  .catch((error) => appendLog(`Could not check desktop runtime readiness: ${error.message || error}`));
refreshModelCache().catch((error) => appendLog(`Could not inspect model cache: ${error.message || error}`));
restoreFormState().catch((error) => appendLog(`Could not restore pairing state: ${error.message || error}`));
findListener().catch((error) => appendLog(`Could not see whether Runner is listening: ${error.message || error}`));
if (!currentObservedRunId) {
  setStatus("Idle", "idle");
}
renderLocalReadinessChecklist();
window.setTimeout(applyPreviewStateFromUrl, 50);

// First-run setup shares the managed installer with Runtime options.
setupRuntimeButton?.addEventListener("click", () => runtimeInstallManagedButton?.click());

document.querySelector("[data-install-runtime-update]")?.addEventListener("click", () => {
  installRuntimeUpdate();
});

document.querySelector('[data-home-primary]').onclick=()=>{
 const action=document.querySelector('[data-home-primary]').dataset.action;
 if(action==='wait')return;
 if(action==='connect')connectInBrowser({fromHome:true});
 else if(action==='connecting'){showConnection();showDeviceCode();}
 else if(action==='pairing-retry')updateTokenState().catch(error=>appendLog(error.message));
 else if(action==='pause-retry')document.querySelector('[data-slot="admission"] [data-retry]')?.click();
 else if(action==='resume')document.querySelector('[data-slot="admission"] input')?.click();
 else if(action==='hub')openHub('build').catch(error=>appendLog(error.message));
 else if(action==='listen')startListening();
 else if(action==='index')document.querySelector('[data-slot="index-card"]').scrollIntoView({block:'nearest'});
 else if(action==='models')showDesktopPage('models');
 else if(action==='token'){showDesktopPage('settings');document.querySelector('[data-slot="hf"] details').open=true;}
 else if(action==='connection')showConnection();
 else if(action==='settings'){showDesktopPage('settings');supportDetails.open=true;}
 else if(action==='ready')readinessCheckButton?.click();
 else if(pageState('home').privateRunning||pageState('home').privateFailed){const panel=document.querySelector('[data-slot="private-running"]');panel.scrollIntoView({block:'nearest'});const title=panel.querySelector('h2');title.tabIndex=-1;title.focus();}
 else if(observedRuntimeCheckRunning){openModelCheck();const title=document.querySelector('[data-observed-runtime-panel] h2');title.tabIndex=-1;title.focus();title.scrollIntoView({block:'nearest'});}
 else {assignmentPanel?.scrollIntoView({block:'nearest'});assignmentTitle?.focus();}
};
const privateBenchmark=initPrivateBenchmark({invoke:loadTauriInvoke,heldBack,onRun:()=>showDesktopPage('home')});

initModelDiscovery({benchmarkFile:path=>{openModelCheck();privateBenchmark?.chooseFile(path);},invoke:loadTauriInvoke,formatBytes,chooseFolder:async()=>{
  if(!await loadTauriInvoke())throw new Error('Desktop only');
  const {open}=await import('@tauri-apps/plugin-dialog');
  return open({directory:true,multiple:false,title:'Choose a local model folder'});
},useFile:path=>{
  if(firstRunModelPathInput){openModelCheck();document.querySelector("[data-check-panel]").open=true;discoveredModelPath=path;firstRunModelPathInput.value=path;firstRunModelPathInput.dispatchEvent(new Event('input'));firstRunModelPathInput.focus();firstRunModelPathInput.scrollIntoView({block:'center'});}
}});

homeResults=initHomeResults({invoke:loadTauriInvoke,openResult:async (result,apiUrl)=>{await openExternalUrl(activityResultUrl(apiUrl,result.result_id,result.kind));}});

desktopActivity=initDesktopActivity({invoke:loadTauriInvoke,openResult:async (result,apiUrl)=>{await openExternalUrl(activityResultUrl(apiUrl,result.result_id,result.kind));},openRun:async (id,apiUrl)=>{
 await openExternalUrl(activityRunUrl(apiUrl,id));
}});
hfCredentials=initHfCredentials({invoke:loadTauriInvoke,openExternal:openExternalUrl,listener:()=>childProcess});

initBackgroundSettings({invoke:loadTauriInvoke,listen:async callback=>{
 if(!await loadTauriInvoke())return;
 const {listen}=await import('@tauri-apps/api/event');
 return listen('infergrade-background-exit-blocked',callback);
},onBlocked:()=>showDesktopPage('settings')});

finishNotifications=initFinishNotifications({invoke:loadTauriInvoke});
finishNotifications?.setConnectionKey(desktopConnectionKey);

 desktopMachineSettings=initMachineSettings({invoke:loadTauriInvoke,replaced:connectionReplaced,onName:(name,key)=>{if(name===machineName)return;machineName=name;if(name)window.localStorage.setItem(MACHINE_NAME_STORAGE_KEY,key+'\n'+name);renderConnection();}});

initStartupSettings({invoke:loadTauriInvoke});
initGpuSettings({invoke:loadTauriInvoke});
initStorageControls({invoke:loadTauriInvoke,confirmed:()=>refreshModelCache().catch(()=>{})});
initIndexJobs({invoke:loadTauriInvoke,onState:state=>{
 const words=value=>JSON.stringify([value?.state,value?.taken]),changed=words(state)!==words(indexState);
 indexState=state;
 if(!changed)return;
 setPageState('home',{indexRunning:state?.state==='running',indexHold:state?.state==='hold',indexTaken:state?.taken===true});
 renderConnection();
}});
initAdmissionSettings({invoke:loadTauriInvoke,onState:state=>{
 setPageState('home',{admissionError:!!state.error});
 document.documentElement.dataset.admissionPaused=state.error?'unknown':state.paused===true?'true':state.paused===false?'false':'unknown';
 renderLocalReadinessChecklist();


}});

window.addEventListener('focus',()=>{
 if(nativeFirstRunBusy||appUpdateBusy)return;
 updateTokenState().catch(error=>appendLog(error.message));
 // Hub may have let go of the run in the meantime.
 if(!listenerStarting&&savedRunOnScreen()==='hub')checkSavedRun().then(answer=>{if(answer&&!listenerStarting&&(!childProcess||assignmentOnScreen()&&!stoppedRunOnScreen()))renderAssignmentPreflightOutcome(answer);}).catch(error=>appendLog(error.message||error));
 refreshModelCache().catch(error=>appendLog(error.message));
 checkDesktopReadiness().catch(error=>appendLog(error.message));
});

const library=document.querySelector('[data-library]');
library.addEventListener('change',async event=>{
 const id=event.target.dataset.libraryKeep;if(!id)return;
 const wanted=event.target.checked;
 await changeModelCache(event.target,invoke=>invoke('set_desktop_model_keep',{artifactId:id,keep:wanted}),{
  failed:()=>'Could not save Keep. Try again.',applied:downloads=>downloads.some(file=>file.artifact_id===id&&file.keep===wanted)});
});
library.addEventListener('click',async event=>{
 const target=event.target.closest('button');if(!target||target.disabled)return;
 if(target.dataset.libraryPage){setPageState('models',{library:{...pageState('models').library,page:Number(target.dataset.libraryPage)}});library.querySelector('button:not(:disabled)')?.focus();return;}
 if(target.dataset.libraryCheck){openModelCheck();privateBenchmark.chooseFile(target.dataset.libraryCheck);return;}
 const id=target.dataset.libraryDelete;if(!id)return;
 const file=(pageState('models').library?.downloads||[]).find(one=>one.artifact_id===id);
 try{
  if(!await askFirst({title:'Delete this download?',message:`${modelDisplayName(file?.name||'This model file')} is deleted from this machine. You can download it again.`,yes:'Delete'}))return;
 }catch(error){setPageState('models',{cacheStatus:error.message});return;}
 const updated=await changeModelCache(target,invoke=>invoke('clear_desktop_model_cache',{artifactId:id}),{
  failed:()=>'Could not delete the download. Try again.',applied:downloads=>!downloads.some(file=>file.artifact_id===id)});
 if(updated)setPageState('home',{lowDisk:false});
});
