const element = (id) => document.getElementById(id);
const text = (id, value) => { element(id).textContent = value ?? "—"; };
const format = (value, digits = 3) => value == null ? "—" : Number(value).toFixed(digits);
const percent = (value) => value == null ? "—" : (value * 100).toFixed(1) + "%";
const states = { active: "Training", paused: "Paused", complete: "Complete", pending: "Pending", incomplete: "Interrupted" };
const experimentNames = new Map([
    ["E1", "E1 · From scratch"],
    ["E2", "E2 · COCO pretrained"],
    ["E3", "E3 · Standard augmentation"],
    ["E4", "E4 · Enhanced augmentation"],
    ["E5", "E5 · YOLO11n, enhanced"],
    ["E4-revised", "E4-revised · Local"],
    ["E5-revised", "E5-revised · Local"],
    ["E4-revised (pilot)", "E4-revised · Pilot"],
    ["E4-revised (RTX 4060)", "E4-revised · RTX 4060"],
    ["E4-revised (RTX 5070)", "E4-revised · RTX 5070"],
    ["E5-revised (RTX 5070)", "E5-revised · RTX 5070"],
]);

let snapshot;
let shownRun;
let followActive = true;
let starting = false;
let controlling = false;
let pauseRequestPending = false;

const telemetryTrack = element("gpu-telemetry").parentElement;
const headerCode = document.querySelector(".header-code");
const savedCountdownMs = 5000;
let lastCheckpointId;
let savedCountdownEnd = 0;
let tickerStatusTimer;

function initializeTicker() {
    const telemetry = element("gpu-telemetry");
    const telemetryWindow = telemetryTrack.parentElement;
    const tickerPause = element("pause-ticker");

    const tickerResize = new ResizeObserver(() => {
        if (!tickerPause.offsetWidth) return;
        const groupWidth = telemetry.getBoundingClientRect().width;
        const windowWidth = telemetryWindow.getBoundingClientRect().width;
        const groupCount = 1 + Math.ceil(windowWidth / groupWidth);
        while (telemetryTrack.children.length < groupCount) {
            const copy = telemetry.cloneNode(true);
            copy.removeAttribute("id");
            copy.classList.add("telemetry-copy");
            copy.setAttribute("aria-hidden", "true");
            for (const field of copy.children) field.removeAttribute("id");
            telemetryTrack.append(copy);
        }
        while (telemetryTrack.children.length > groupCount) telemetryTrack.lastElementChild.remove();
        telemetryTrack.style.setProperty("--ticker-shift", -groupWidth + "px");
    });
    tickerResize.observe(telemetry);
    tickerResize.observe(telemetryWindow);

    tickerPause.addEventListener("click", () => {
        const paused = tickerPause.getAttribute("aria-pressed") === "true";
        tickerPause.setAttribute("aria-pressed", String(!paused));
    });
}

function initializeTheme(redraw) {
    const themeButton = element("studio-theme");
    const themeKey = "traffic-signs-studio-theme";
    function applyTheme(value) {
        const theme = value === "studio" ? "studio" : "endfield";
        document.documentElement.dataset.theme = theme;
        themeButton.textContent = theme === "endfield" ? "Studio UI" : "Switch to Endfield";
    }
    try {
        applyTheme(localStorage.getItem(themeKey));
    } catch {
        applyTheme("endfield");
    }
    themeButton.addEventListener("click", () => {
        const theme = document.documentElement.dataset.theme === "endfield" ? "studio" : "endfield";
        applyTheme(theme);
        try {
            localStorage.setItem(themeKey, theme);
        } catch {
            // Switching still works when storage is disabled.
        }
        redraw();
    });
}

function duration(seconds) {
    const total = Math.max(0, Math.ceil(seconds));
    const hours = Math.floor(total / 3600);
    const minutes = Math.floor(total / 60) % 60;
    if (hours) return hours + "h " + minutes + "m";
    if (minutes) return minutes + "m " + (total % 60) + "s";
    return total + "s";
}

function estimatedTime(seconds) {
    return seconds == null ? "—" : "≈ " + duration(seconds) + " left";
}

function choices(id, values, selected, labelFor = (value) => value) {
    const select = element(id);
    if (Array.from(select.options, (option) => option.value).join(",") !== values.join(",")) {
        select.replaceChildren(...values.map((value) => new Option(labelFor(value), value)));
    } else {
        for (const option of select.options) {
            const label = labelFor(option.value);
            if (option.text !== label) option.text = label;
        }
    }
    select.value = selected;
    select.disabled = values.length === 0;
}

function experimentName(name) {
    return experimentNames.get(name) ?? name;
}

function experimentLabel(name, runs, activeExperiment) {
    const seeds = runs.filter((run) => run.experiment === name);
    const label = experimentName(name);
    if (name === activeExperiment || seeds.some((run) => run.state === "active" || run.state === "paused")) {
        return label + " · In progress";
    }
    return label + (seeds.some((run) => run.state !== "pending") ? " · Ran" : " · Pending");
}

function visibleStudioRuns() {
    const showUnrun = element("show-unrun").checked;
    return snapshot.runs.filter((run) => run.state !== "pending" || (showUnrun && !run.reference));
}

function renderStatus(label, { eta = "", saving = false, checkpoint = null, training = false } = {}) {
    headerCode.dataset.training = String(training);
    if (checkpoint && checkpoint.id !== lastCheckpointId) {
        lastCheckpointId = checkpoint.id;
        const age = Date.now() - checkpoint.checkpoint_saved_at * 1000;
        if (telemetryTrack.dataset.saving === "true" || (age >= 0 && age <= savedCountdownMs)) {
            savedCountdownEnd = performance.now() + savedCountdownMs;
        } else {
            savedCountdownEnd = 0;
        }
    }
    telemetryTrack.dataset.saving = String(saving);
    for (const group of telemetryTrack.children) {
        group.querySelector(".telemetry-eta").textContent = eta;
    }
    window.clearTimeout(tickerStatusTimer);
    function updateTickerStatus() {
        const remaining = checkpoint ? savedCountdownEnd - performance.now() : 0;
        const seconds = Math.ceil(remaining / 1000);
        const message = saving ? "SAVING...DO NOT CLOSE" :
            seconds > 0 ? `SAVED. RETURN TO IDLE IN ${seconds}S` :
            checkpoint ? "Idle" : label;
        headerCode.hidden = message === "Idle";
        for (const group of telemetryTrack.children) {
            const indicator = group.firstElementChild;
            if (indicator.textContent !== message) indicator.textContent = message;
        }
        if (seconds > 0) tickerStatusTimer = window.setTimeout(updateTickerStatus, remaining - (seconds - 1) * 1000);
    }
    updateTickerStatus();
}

function renderHeader(status) {
    const paused = Boolean(status.job?.paused);
    const checkpoint = status.job?.checkpoint && !status.job.interrupted ? status.job : null;
    const saving = Boolean(status.job && !paused && (status.job.pausing || pauseRequestPending));
    const label = status.job?.interrupted ? "Interrupted" : paused ? "Paused" : status.job?.pausing ? "Pausing" :
        status.active ? "Training" : status.busy ? "Job active" : "Idle";
    const experiment = status.job?.experiment;
    const run = status.runs.find((run) => run.id === status.active) ??
        status.runs.find((run) => run.experiment === experiment);
    const remaining = run?.timing?.experiment_left;
    const eta = remaining != null ? "Est. total time · " + estimatedTime(remaining) :
        status.busy ? "Est. total time unavailable" : "";
    const training = Boolean(status.job && status.active && status.busy && !paused);
    renderStatus(label, { eta, saving, checkpoint, training });

    const gpu = status.gpu;
    const readings = [
        gpu?.name ?? "GPU telemetry",
        gpu ? gpu.utilization + "% utilization" : "Unavailable",
        gpu ? gpu.used_mib + " / " + gpu.total_mib + " MiB" : "",
        gpu ? gpu.temperature + "°C" : "",
    ];
    for (const group of telemetryTrack.children) {
        for (const [index, reading] of readings.entries()) group.children[index + 1].textContent = reading;
    }
}

function render() {
    renderHeader(snapshot);
    const runs = snapshot.runs;
    const canShowUnrun = runs.some((run) => !run.reference && run.state === "pending");
    element("show-unrun").closest("label").hidden = !canShowUnrun;
    const visible = visibleStudioRuns();
    const selected = visible.find((run) => run.id === (followActive ? snapshot.active : shownRun)) ??
        visible.find((run) => run.id === shownRun) ?? visible.findLast((run) => !run.reference && run.state === "complete") ??
        visible.find((run) => !run.reference) ?? visible[0];
    const seeds = visible.filter((run) => run.experiment === selected?.experiment).map((run) => String(run.seed));
    choices("experiment", [...new Set(visible.map((run) => run.experiment))], selected?.experiment ?? "",
        (name) => experimentLabel(name, runs, snapshot.job?.experiment));
    choices("seed", seeds, selected ? String(selected.seed) : "");
    if (!selected) {
        shownRun = undefined;
        element("start").disabled = true;
        text("run-title", "No saved run selected");
        text("start-note", canShowUnrun ? "Enable Show unrun experiments to select a training run." : "No saved runs yet.");
        return;
    }
    shownRun = selected.id;
    const experimentRuns = runs.filter((run) => run.experiment === selected.experiment);
    element("follow").disabled = !snapshot.active || (followActive && snapshot.active === shownRun);
    const paused = Boolean(snapshot.job?.paused);
    const pendingSeeds = experimentRuns.some((run) => run.state === "pending");
    element("start").disabled = starting || selected.reference || Boolean(snapshot.start_block) || !pendingSeeds;
    const canControl = Boolean(snapshot.job);
    const pausing = Boolean(snapshot.job?.pausing);
    const checkpoint = Boolean(snapshot.job?.checkpoint);
    element("pause").disabled = controlling || !canControl || paused || pausing || !snapshot.job?.pause_available;
    element("resume").disabled = controlling || !canControl || !paused;
    element("stop").disabled = controlling || !canControl || checkpoint;
    const startNote = selected.reference ? "Viewing saved results for this experiment." : snapshot.start_block;
    const pauseNote = snapshot.job?.interrupted ? "Training was interrupted. Resume from the last saved epoch." :
        checkpoint ? "Checkpoint saved. You can restart the computer now." :
        pausing ? "Waiting for the current epoch and checkpoint to finish." :
        paused ? "This job is paused in memory." :
        canControl && snapshot.active && !snapshot.job.pause_available ? "Checkpoint pause is unavailable for this running process." : "";
    text("start-note", pauseNote || (startNote ?? (pendingSeeds ?
        "Training stops after the configured seeds finish." : "Select an experiment with pending seeds.")));

    text("model", selected.model.split("/").at(-1));
    text("augmentation", selected.augmentation);
    text("size", selected.size + " px");
    text("batch-size", selected.batch);
    text("optimizer", selected.optimizer);
    text("learning-rate", selected.lr);
    text("dataset-name", snapshot.dataset?.dataset ?? (snapshot.dataset ? "GTSDB" : "Dataset"));
    for (const split of ["train", "val", "test"]) {
        text("n-" + split, snapshot.dataset?.images?.[split]?.toLocaleString());
    }

    const history = selected.history;
    const latest = history.at(-1);
    const progress = selected.progress;
    const timing = selected.timing;
    const completed = visible.filter((run) => run.state === "complete").length;
    const epoch = progress?.epoch ?? latest?.epoch ?? 0;
    const epochs = progress?.epochs ?? selected.epochs;
    text("run-title", runLabel(selected));
    const runState = selected.reference && selected.state === "incomplete" ? "Incomplete" : states[selected.state];
    text("run-caption", runState + " · " + completed + " of " + visible.length + " runs complete");
    text("epoch-count", epoch + " / " + epochs);
    updateProgress("epoch-progress", latest?.epoch ?? 0, epochs);
    text("batch-count", progress ? progress.batch + " / " + progress.batches : "—");
    updateProgress("batch-progress", progress?.batch ?? 0, progress?.batches ?? 1);
    text("experiment-eta", experimentRuns.every((run) => run.state === "complete") ? "Complete" : estimatedTime(timing?.experiment_left));
    text("seed-eta", selected.state === "complete" ? "Complete" : estimatedTime(timing?.seed_left));
    text("epoch-eta", timing?.epoch_left == null ? "" : estimatedTime(timing.epoch_left));
    const batchEstimate = timing?.batch_seconds == null ? "" :
        format(timing.batch_seconds, 2) + "s/batch · " + estimatedTime(timing.batches_left);
    text("batch-eta", batchEstimate);
    text("train-loss", format(latest?.training_loss));
    text("val-loss", format(latest?.validation_loss));
    text("map", percent(latest?.map50_95));
    text("best-map", history.length ? percent(Math.max(...history.map((row) => row.map50_95))) : "—");

    renderCharts(selected);
    renderBenchmark(selected.benchmark);
    const log = element("log");
    const atBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 24;
    const content = snapshot.log.join("\n") || "Waiting for training log output.";
    if (log.textContent !== content) {
        log.textContent = content;
        if (atBottom) log.scrollTop = log.scrollHeight;
    }
    text("log-source", snapshot.log.length ? snapshot.log_name : "");
    element("copy").disabled = !snapshot.log.length;
}

function updateProgress(id, value, maximum) {
    element(id).max = maximum;
    element(id).value = value;
}

function renderBenchmark(benchmark) {
    element("benchmark").hidden = !benchmark;
    if (!benchmark) return;
    text("test-map", percent(benchmark.clean?.map50_95));
    text("test-recall", percent(benchmark.test_operating_points?.tuned?.small_sign_recall));
    const latency = benchmark.benchmark?.p95_ms;
    text("test-latency", latency == null ? "—" : format(latency, 1) + " ms");
    const size = benchmark.benchmark?.checkpoint_bytes;
    text("test-size", size == null ? "—" : format(size / 1048576, 1) + " MiB");
}

function renderCharts(run) {
    const theme = getComputedStyle(document.documentElement);
    const color = (name) => theme.getPropertyValue(name).trim();
    const primary = color("--indigo");
    const dash = document.documentElement.dataset.theme === "endfield" ? [5, 3] : [];
    drawChart("loss-chart", [
        chartSeries(run.history, "training_loss", primary),
        chartSeries(run.history, "validation_loss", color("--rose"), dash),
    ], false);
    drawChart("map-chart", [
        chartSeries(run.history, "map50", primary),
        chartSeries(run.history, "map50_95", color("--green"), dash),
    ], true);
}

function chartSeries(history, key, color, dash = []) {
    const points = history.filter((row) => Number.isFinite(row[key])).map((row) => [row.epoch, row[key]]);
    return { points, color, dash };
}

function drawChart(id, series, isPercentage, showEmpty = false) {
    const canvas = element(id);
    const points = series.flatMap((line) => line.points);
    canvas.hidden = !showEmpty && points.length === 0;
    canvas.nextElementSibling.hidden = points.length > 0;
    if (canvas.hidden || !canvas.clientWidth) return;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    const context = canvas.getContext("2d");
    context.scale(ratio, ratio);
    const isEndfield = document.documentElement.dataset.theme === "endfield";
    const theme = getComputedStyle(document.documentElement);
    context.font = isEndfield ? '12px Saira, sans-serif' : '12px "Segoe UI", sans-serif';
    const left = 40;
    const right = width - 12;
    const top = 12;
    const bottom = height - 24;
    const peak = Math.max(0.01, ...points.map(([, value]) => value));
    const scale = isPercentage ? 1 : peak;
    const epochs = points.map(([epoch]) => epoch);
    const first = Math.min(...epochs);
    const last = Math.max(...epochs);
    const x = (epoch) => left + (epoch - first) * (right - left) / Math.max(1, last - first);
    const y = (value) => bottom - value * (bottom - top) / scale;
    context.fillStyle = theme.getPropertyValue("--muted").trim();
    context.strokeStyle = theme.getPropertyValue("--line").trim();
    context.textAlign = "right";
    context.textBaseline = "middle";
    for (let row = 0; row <= 4; row += 1) {
        const value = scale * row / 4;
        const gridY = y(value);
        if (points.length) {
            context.fillText(isPercentage ? Math.round(value * 100) + "%" : format(value, peak < 1 ? 2 : 1), left - 8, gridY);
        }
        context.beginPath();
        context.moveTo(left, gridY);
        context.lineTo(right, gridY);
        context.stroke();
    }
    if (!points.length) return;
    context.textBaseline = "top";
    context.textAlign = "left";
    context.fillText("Epoch " + first, left, bottom + 8);
    if (last !== first) {
        context.textAlign = "right";
        context.fillText(String(last), right, bottom + 8);
    }
    for (const { points: line, color, dash } of series) {
        if (!line.length) continue;
        context.strokeStyle = color;
        context.fillStyle = color;
        context.lineWidth = 2;
        context.setLineDash(dash);
        context.beginPath();
        if (line.length === 1) {
            const [epoch, value] = line[0];
            context.arc(x(epoch), y(value), 3, 0, Math.PI * 2);
            context.fill();
            continue;
        }
        for (const [index, [epoch, value]] of line.entries()) {
            if (index === 0) context.moveTo(x(epoch), y(value));
            else context.lineTo(x(epoch), y(value));
        }
        context.stroke();
    }
    context.setLineDash([]);
}

function runLabel(run) {
    return experimentName(run.experiment) + " · Seed " + run.seed;
}

async function loadStudioStatus() {
    const response = await fetch("/api/status", { signal: AbortSignal.timeout(7000) });
    if (!response.ok) throw new Error("Cannot read training status.");
    return response.json();
}

async function fetchStatus() {
    snapshot = await loadStudioStatus();
    text("connection", "");
    render();
}

async function refresh() {
    try {
        await fetchStatus();
    } catch {
        renderStatus("Disconnected");
        for (const action of ["start", "pause", "resume", "stop"]) element(action).disabled = true;
        text("connection", "Connection lost. Showing the last update while reconnecting.");
    } finally {
        window.setTimeout(refresh, 4000);
    }
}

async function controlTraining(action) {
    const job = snapshot?.job;
    if (!job || controlling) return;
    if (action === "stop") {
        const experiment = job.experiment ? " " + job.experiment : " the current experiment";
        if (!window.confirm("Stop" + experiment + "? The current epoch may be lost. Saved checkpoints remain available.")) return;
    }
    controlling = true;
    pauseRequestPending = action === "pause";
    render();
    try {
        const response = await fetch("/api/" + action, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ job: job.id }),
        });
        const result = await response.json();
        await fetchStatus();
        if (!response.ok || action === "stop") text("connection", result.message);
    } catch {
        text("connection", "Could not update training. Check the current job status.");
    } finally {
        pauseRequestPending = false;
        controlling = false;
        render();
    }
}

function initializeStudio() {
    initializeTheme(() => {
        const run = snapshot?.runs.find((row) => row.id === shownRun);
        if (run) renderCharts(run);
    });

    element("show-unrun").addEventListener("change", render);
    element("experiment").addEventListener("change", () => {
        followActive = false;
        const selected = visibleStudioRuns().filter((run) => run.experiment === element("experiment").value);
        shownRun = (selected.find((run) => String(run.seed) === element("seed").value) ?? selected[0]).id;
        render();
    });
    element("seed").addEventListener("change", () => {
        followActive = false;
        shownRun = element("experiment").value + "-" + element("seed").value;
        render();
    });
    element("follow").addEventListener("click", () => {
        followActive = true;
        render();
    });
    element("copy").addEventListener("click", async () => {
        try {
            await navigator.clipboard.writeText(element("log").textContent);
            text("copy", "Copied");
        } catch {
            text("copy", "Copy unavailable");
        }
        window.setTimeout(() => text("copy", "Copy log"), 1800);
    });
    element("start").addEventListener("click", async () => {
        starting = true;
        element("start").disabled = true;
        text("start-note", "Starting the selected experiment…");
        try {
            const response = await fetch("/api/start", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ run: shownRun }),
            });
            const result = await response.json();
            text("start-note", result.message);
            if (response.ok) followActive = true;
        } catch {
            text("start-note", "Could not reach the local server.");
        } finally {
            starting = false;
        }
    });

    for (const action of ["pause", "resume", "stop"]) {
        element(action).addEventListener("click", () => controlTraining(action));
    }

    new ResizeObserver(() => {
        const run = snapshot?.runs.find((row) => row.id === shownRun);
        if (run) renderCharts(run);
    }).observe(document.querySelector(".charts"));
    refresh();
}

initializeTicker();
if (element("experiment")) initializeStudio();
