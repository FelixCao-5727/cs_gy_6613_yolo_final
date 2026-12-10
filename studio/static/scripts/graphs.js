const runList = element("graph-runs");
const curveSelect = element("graph-curve");
const selectedRuns = new Set();
const paperExperiments = ["E1", "E2", "E3", "E4-revised (RTX 5070)", "E5-revised (RTX 5070)"];
const curveDashes = [[], [6, 3], [2, 3], [8, 3, 2, 3], [10, 5], [3, 2, 3, 5]];
let graphRuns = [];
let runListKey;
let legendKey;
let comparisonDataKey;

function renderRunList() {
    const visibleRuns = graphRuns.filter((run) => run.history.length > 0);
    const key = JSON.stringify(visibleRuns.map((run) => [run.id, run.epochs]));
    if (key === runListKey) return;
    runListKey = key;

    const groups = new Map();
    for (const run of visibleRuns) {
        if (!groups.has(run.experiment)) {
            const group = document.createElement("fieldset");
            const legend = document.createElement("legend");
            legend.textContent = experimentName(run.experiment);
            group.append(legend);
            const rank = run.epochs === 200 ? paperExperiments.indexOf(run.experiment) : -1;
            groups.set(run.experiment, { group, order: rank === -1 ? paperExperiments.length : rank });
        }
        const checkbox = document.createElement("input");
        checkbox.type = "checkbox";
        checkbox.value = run.id;
        checkbox.checked = selectedRuns.has(run.id);
        checkbox.autocomplete = "off";
        const label = document.createElement("label");
        label.append(checkbox, "Seed " + run.seed);
        groups.get(run.experiment).group.append(label);
    }
    const orderedGroups = [...groups.values()].sort((first, second) => first.order - second.order);
    runList.replaceChildren(...orderedGroups.map(({ group }) => group));
    const empty = element("graph-runs-empty");
    empty.hidden = visibleRuns.length > 0;
    if (!empty.hidden) empty.textContent = "No saved epoch data yet.";
}

function renderGraph() {
    const runs = new Map(graphRuns.map((run) => [run.id, run]));
    const selected = [...selectedRuns].map((id) => runs.get(id)).filter(Boolean);
    const metric = curveSelect.value;
    const isPercentage = metric.startsWith("map");
    const tone = getComputedStyle(document.documentElement).getPropertyValue("--comparison-tone").trim();
    const series = selected.map((run) => {
        const index = graphRuns.indexOf(run);
        // Space adjacent runs around the color wheel and keep their styles when selections change.
        const hue = (255 + index * 137.508) % 360;
        const color = `hsl(${hue} ${tone})`;
        return chartSeries(run.history, metric, color, curveDashes[index % curveDashes.length]);
    });

    const hasData = series.some((line) => line.points.length > 0);
    const empty = element("graph-empty");
    const message = metric && selected.length ? "The selected runs have no saved values for this curve." :
        "Check a test run and choose a curve to plot.";
    if (empty.textContent !== message) empty.textContent = message;
    const curveLabel = curveSelect.selectedOptions[0].text;
    element("comparison-chart").setAttribute("aria-label", hasData ? curveLabel + " by epoch" : "Empty comparison graph");
    renderGraphLegend(hasData ? selected : [], series);
    drawChart("comparison-chart", series, isPercentage, true);
    renderComparisonData(selected, series, hasData ? curveLabel : "", isPercentage);
}

function renderGraphLegend(runs, series) {
    const key = JSON.stringify(runs.map((run, index) => [run.id, series[index].color, series[index].dash]));
    if (key === legendKey) return;
    legendKey = key;

    const list = element("graph-series");
    list.replaceChildren(...runs.map((run, index) => {
        const item = document.createElement("li");
        const swatch = document.createElement("canvas");
        swatch.width = 20;
        swatch.height = 8;
        swatch.setAttribute("aria-hidden", "true");
        const context = swatch.getContext("2d");
        context.strokeStyle = series[index].color;
        context.lineWidth = 2;
        context.setLineDash(series[index].dash);
        context.beginPath();
        context.moveTo(0, 4);
        context.lineTo(20, 4);
        context.stroke();
        item.append(swatch, runLabel(run));
        return item;
    }));
    list.hidden = !runs.length;
}

function renderComparisonData(runs, series, curveLabel, isPercentage) {
    const container = element("comparison-data");
    container.hidden = !curveLabel;
    element("comparison-empty").hidden = Boolean(curveLabel);
    if (!curveLabel) {
        text("comparison-title", "Comparison data by epoch");
        if (comparisonDataKey) {
            container.querySelector("thead").replaceChildren();
            container.querySelector("tbody").replaceChildren();
            comparisonDataKey = undefined;
        }
        return;
    }

    const labels = runs.map(runLabel);
    const columns = series.map((line) => new Map(line.points));
    const epochs = [...new Set(columns.flatMap((column) => [...column.keys()]))].sort((a, b) => a - b);
    const displayValue = isPercentage ? percent : format;
    const values = epochs.map((epoch) => [epoch, ...columns.map((column) => displayValue(column.get(epoch)))]);
    const key = JSON.stringify([curveLabel, labels, values]);
    text("comparison-title", curveLabel + " by epoch");
    if (key === comparisonDataKey) return;
    comparisonDataKey = key;

    const header = document.createElement("tr");
    for (const label of ["Epoch", ...labels]) {
        const cell = document.createElement("th");
        cell.scope = "col";
        cell.textContent = label;
        header.append(cell);
    }
    container.querySelector("thead").replaceChildren(header);
    container.querySelector("tbody").replaceChildren(...values.map(([epoch, ...metrics]) => {
        const row = document.createElement("tr");
        const heading = document.createElement("th");
        heading.scope = "row";
        heading.textContent = epoch;
        row.append(heading);
        for (const value of metrics) row.insertCell().textContent = value;
        return row;
    }));
}

async function refreshGraphRuns() {
    try {
        const status = await loadStudioStatus();
        graphRuns = status.runs;
        renderHeader(status);
        text("connection", "");
        renderRunList();
        renderGraph();
    } catch {
        renderStatus("Disconnected");
        if (runListKey === undefined) text("graph-runs-empty", "Waiting for the local Studio server.");
        text("connection", "Connection lost. Reconnecting to the local Studio server.");
    } finally {
        window.setTimeout(refreshGraphRuns, 4000);
    }
}

runList.addEventListener("change", (event) => {
    const checkbox = event.target;
    if (checkbox.checked) selectedRuns.add(checkbox.value);
    else selectedRuns.delete(checkbox.value);
    renderGraph();
});
curveSelect.addEventListener("change", renderGraph);
initializeTheme(renderGraph);
new ResizeObserver(renderGraph).observe(document.querySelector(".graph-plot"));
refreshGraphRuns();
