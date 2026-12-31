"""Append-only experiment outputs, isolated from historical results."""
import csv
import json
from pathlib import Path


def write_json(path: Path, obj):
    # Never replace a completed report.
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def write_report(folder, summary, rows):
    write_json(folder / "metrics.json", summary)
    fields = ("case_id", "method", "expected_label", "verdict", "status", "error",
              "latency_ms", "retrieval_ms", "generation_ms", "used_ollama",
              "retrieved_document_ids", "citations", "trace", "gateway")
    with (folder / "predictions.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            selected = {k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v)
                        for k, v in row.items()}
            # Prevent spreadsheet formulas in untrusted free-text IDs/errors.
            for k, v in selected.items():
                if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")):
                    selected[k] = "'" + v
            writer.writerow(selected)
    lines = ["# ClaimGuard Phase 10A experiment", "", f"Status: **{summary['status']}**",
             f"Purpose: {summary['purpose']} | Split: {summary['split']}",
             "", "| Method | Accuracy (all selected) | Macro F1 (gold classes) | Valid verdicts | Mean valid method ms |",
             "|---|---:|---:|---:|---:|"]
    def fmt(v):
        return "N/A" if v is None else f"{v:.4f}"
    for method, m in summary["methods"].items():
        lines.append(f"| {method} | {fmt(m['accuracy_all_selected'])} | {fmt(m['macro_f1_gold_classes'])} | "
                     f"{m['valid_verdicts']}/{m['selected_cases']} | {fmt(m['valid_latency_ms']['mean'])} |")
    lines.extend(["", "## Interpretation limits", *["- " + s for s in summary["notes"]]])
    with (folder / "summary.md").open("x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
