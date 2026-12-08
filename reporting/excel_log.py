"""Refresh an experiment workbook from the pipeline's saved records."""

import csv
import json
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
import xml.etree.ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

from filelock import FileLock, Timeout

from project_runtime import project_path
from training import run_dir

TEMPLATE = Path(__file__).parent / "assets" / "templates" / "training_log_template.xlsx"
SHEET_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
NS = f"{{{SHEET_NS}}}"
ET.register_namespace("x", SHEET_NS)

EPOCH_FIELDS = (
    "epoch", "time", "train/box_loss", "train/cls_loss", "train/dfl_loss",
    "val/box_loss", "val/cls_loss", "val/dfl_loss", "metrics/precision(B)",
    "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)", "lr/pg0",
)


def read_epoch_rows(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        positions = {name.strip(): i for i, name in enumerate(next(reader, []))}
        rows = []
        for row in reader:
            if len(row) != len(positions):
                continue
            try:
                values = [float(row[positions[name]]) for name in EPOCH_FIELDS]
            except (KeyError, ValueError):
                continue
            if all(map(isfinite, values)):
                rows.append(values)
        return rows


def read_record(path):
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        # A running trainer or evaluator can still be writing this file.
        return {}


def benchmark_row(seed, metrics):
    clean = metrics.get("clean", {})
    tuned = metrics.get("test_operating_points", {}).get("tuned", {})
    speed = metrics.get("benchmark", {})
    size = speed.get("checkpoint_bytes")
    rain_drop = metrics.get("robustness", {}).get("rain", {}).get("map50_95_drop")
    return [
        seed, clean.get("map50"), clean.get("map50_95"),
        tuned.get("precision"), tuned.get("recall"), tuned.get("f1"), tuned.get("small_sign_recall"),
        speed.get("mean_ms"), speed.get("p95_ms"), speed.get("fps"),
        None if size is None else size / 2**20, speed.get("parameters"),
        None if rain_drop is None else rain_drop * 100,
    ]


def collect_rows(config, experiment, directory, smoke):
    configured = config["experiments"][experiment]
    evaluation = project_path(config["training"]["output"]) / "evaluation" / experiment
    runs, epochs, benchmarks = [], [], []
    seeds = []
    for path in directory.glob("seed-*"):
        if path.is_dir():
            try:
                seeds.append(int(path.name.removeprefix("seed-")))
            except ValueError:
                continue
    for seed in sorted(seeds):
        source = directory / f"seed-{seed}"
        history = read_epoch_rows(source / "results.csv")
        record = read_record(source / "run.json")
        if not history and not record:
            continue
        settings = record.get("settings", {})
        complete = bool(record) and (source / "weights" / "best.pt").is_file()
        runs.append([
            seed, settings.get("model", configured["model"]), settings.get("augmentation", configured["augmentation"]),
            "Complete" if complete else "Incomplete", len(history),
            record.get("elapsed_seconds"), record.get("peak_cuda_mib"),
        ])
        epochs.extend([seed, *row] for row in history)
        metrics = read_record(evaluation / f"seed-{seed}" / "metrics.json") if complete and not smoke else {}
        if metrics:
            benchmarks.append(benchmark_row(seed, metrics))
    return runs, epochs, benchmarks


def fill_sheet(source, experiment, rows):
    sheet = ET.fromstring(source)
    data = sheet.find(f"{NS}sheetData")
    title = data.find(f"{NS}row[@r='2']/{NS}c[@r='B2']/{NS}v")
    title.text = f"{title.text} ({experiment})"
    sample = data.find(f"{NS}row[@r='6']")
    data.remove(sample)
    for index, values in enumerate(rows, start=6):
        row = ET.SubElement(data, f"{NS}row", {**sample.attrib, "r": str(index)})
        for style, value in zip(sample, values, strict=True):
            if value is None or (isinstance(value, float) and not isfinite(value)):
                continue
            column = style.get("r").rstrip("0123456789")
            attrs = {"r": f"{column}{index}", "s": style.get("s", "0")}
            if isinstance(value, str):
                cell = ET.SubElement(row, f"{NS}c", {**attrs, "t": "inlineStr"})
                ET.SubElement(ET.SubElement(cell, f"{NS}is"), f"{NS}t").text = value
            else:
                cell = ET.SubElement(row, f"{NS}c", {**attrs, "t": "n"})
                ET.SubElement(cell, f"{NS}v").text = str(value)
    return ET.tostring(sheet, encoding="utf-8", xml_declaration=True)


def export_excel_log(config, experiment, smoke=False):
    directory = run_dir(config, experiment, config["training"]["seeds"][0], smoke).parent
    if not directory.is_dir():
        return None
    destination = directory / "results.xlsx"
    with FileLock(str(destination) + ".lock", timeout=10):
        datasets = collect_rows(config, experiment, directory, smoke)
        if not datasets[0]:
            return None
        with NamedTemporaryFile(dir=directory, suffix=".xlsx", delete=False) as temp:
            temporary = Path(temp.name)
        try:
            with ZipFile(TEMPLATE) as template, ZipFile(temporary, "w", ZIP_DEFLATED) as workbook:
                sheets = {f"xl/worksheets/sheet{i}.xml": rows for i, rows in enumerate(datasets, start=1)}
                for member in template.namelist():
                    content = template.read(member)
                    if member in sheets:
                        content = fill_sheet(content, experiment, sheets[member])
                    workbook.writestr(member, content)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    return destination


def refresh_excel_log(config, experiment, smoke=False):
    try:
        path = export_excel_log(config, experiment, smoke)
        if path:
            print(f"Updated Excel log {path}", flush=True)
    except (OSError, Timeout) as error:
        print(f"Excel log update deferred for {experiment}. Close the workbook if open and run export-excel. {error}", flush=True)
