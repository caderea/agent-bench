"""Build results/benchmark_summary.xlsx from per-model report.json files.

Usage:
    python scripts/make_excel.py                       # all *report.json under results/
    python scripts/make_excel.py a/qwen_report.json b/deepseek_report.json [-o out.xlsx]

The model is taken from the file-name prefix (qwen_report.json -> Qwen3.5-9B); for a plain
report.json, the parent folder name is used (deepseek_v32_openrouter/report.json -> DeepSeekV3.2).

Sheets:
  Summary       one row per (model, method, env), aggregated over runs with formulas
  <model>       one row per run; raw numbers = Episodes, Successes, Total tokens, Total steps;
                everything else is a formula, so editing a raw number updates every sheet.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

MODELS = [("qwen", "Qwen3.5-9B"), ("deepseek", "DeepSeekV3.2"), ("gpt", "GPT-4o")]
METHOD_ORDER = ["nothinking", "react", "reflact", "vbl"]
ENV_ORDER = ["alfworld", "sciworld", "appworld_normal", "appworld_challenge"]

RUN_HEAD = ["Method", "Env", "Run", "Episodes", "Successes", "Accuracy %", "Avg tokens (k)",
            "Total kTok", "kTok/S", "Avg steps", "Total steps"]
SUM_HEAD = ["Model", "Method", "Env", "Runs", "Episodes", "Accuracy % (mean ± std)",
            "Avg tokens (k, mean ± std)", "Total kTok", "kTok/S", "Avg steps", "Total steps"]

BOLD = Font(bold=True)
KTOK = '#,##0.0,'  # thousands-scaling format: cell keeps raw tokens, shows kTok
FILL = PatternFill("solid", fgColor="DDEBF7")


def model_of(path: Path) -> str:
    stem = path.stem.lower()
    name = path.parent.name.lower() if stem == "report" else stem
    for prefix, model in MODELS:
        if name.startswith(prefix):
            return model
    raise SystemExit(f"cannot tell the model from {path} (expected prefix: {[p for p, _ in MODELS]})")


def _order(key: str):
    method, env = key.split("|", 1)
    return (ENV_ORDER.index(env) if env in ENV_ORDER else 99, env,
            METHOD_ORDER.index(method) if method in METHOD_ORDER else 99, method)


def _header(ws, head):
    ws.append(head)
    for c in ws[1]:
        c.font, c.fill = BOLD, FILL
        c.alignment = Alignment(horizontal="center", wrap_text=True)
    ws.freeze_panes = "A2"
    for i, h in enumerate(head, 1):
        ws.column_dimensions[get_column_letter(i)].width = max(12, len(h) + 2)


def write_model_sheet(ws, report: dict) -> list[tuple[str, str, int, int]]:
    """Returns [(method, env, first_row, last_row)] for the summary formulas."""
    _header(ws, RUN_HEAD)
    groups, r = [], 2
    for key in sorted(report, key=_order):
        method, env = key.split("|", 1)
        first = r
        for i, run in enumerate(report[key]):
            n = run["n_episodes"]
            succ = round(run["success_rate"] * n / 100)
            ws.append([method, env, i, n, succ,
                       f'=IF(D{r}>0,E{r}/D{r}*100,"")',
                       f'=IF(D{r}>0,H{r}/D{r}/1000,"")',
                       run["total_tokens"],
                       f'=IF(N(F{r})>0,100*G{r}/F{r},"")',
                       f'=IF(D{r}>0,K{r}/D{r},"")',
                       run["total_steps"]])
            for col, fmt in (("F", "0.00"), ("G", "0.00"), ("H", KTOK), ("I", "0.00"),
                             ("J", "0.00"), ("K", "#,##0")):
                ws[f"{col}{r}"].number_format = fmt
            r += 1
        if r > first:
            groups.append((method, env, first, r - 1))
    return groups


def _mean_std(rng: str) -> str:
    return (f'=TEXT(AVERAGE({rng}),"0.00")&" ± "&'
            f'TEXT(IF(COUNT({rng})>1,STDEV({rng}),0),"0.00")')


def write_summary(ws, sheets: list[tuple[str, list]]):
    _header(ws, SUM_HEAD)
    r = 2
    for model, groups in sheets:
        q = f"'{model}'!"
        for method, env, a, b in groups:
            rg = lambda col: f"{q}{col}{a}:{col}{b}"
            ws.append([model, method, env,
                       f"=COUNT({rg('D')})",
                       f"=SUM({rg('D')})",
                       _mean_std(rg("F")),
                       _mean_std(rg("G")),
                       f"=SUM({rg('H')})",
                       f'=IF(AVERAGE({rg("F")})>0,100*AVERAGE({rg("G")})/AVERAGE({rg("F")}),"")',
                       f'=IF(E{r}>0,K{r}/E{r},"")',
                       f"=SUM({rg('K')})"])
            for col, fmt in (("E", "#,##0"), ("H", KTOK), ("I", "0.00"), ("J", "0.00"), ("K", "#,##0")):
                ws[f"{col}{r}"].number_format = fmt
            for col in "FG":
                ws[f"{col}{r}"].alignment = Alignment(horizontal="right")
            r += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reports", nargs="*", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=Path("results/benchmark_summary.xlsx"))
    args = ap.parse_args()
    files = args.reports or sorted(Path("results").glob("**/*report.json"))
    if not files:
        raise SystemExit("no report.json found")

    by_model: dict[str, dict] = {}
    for f in files:
        m = model_of(f)
        if m in by_model:
            raise SystemExit(f"two report files map to {m}; pass the files explicitly")
        by_model[m] = json.load(open(f))
        print(f"{f} -> {m}")

    wb = Workbook()
    summary = wb.active
    summary.title = "Summary"
    sheets = []
    for _, model in MODELS:  # fixed model order
        if model in by_model:
            sheets.append((model, write_model_sheet(wb.create_sheet(model), by_model[model])))
    write_summary(summary, sheets)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
