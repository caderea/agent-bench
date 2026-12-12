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
            "Total kTok", "kTok/S", "Avg steps", "Total steps", "Success kTok", "Avg tokens per success (k)"]
SUM_HEAD = ["Model", "Method", "Env", "Runs", "Episodes", "Accuracy % (mean ± std)",
            "Avg tokens (k, mean ± std)", "Total kTok", "kTok/S", "Avg steps", "Total steps",
            "Success kTok", "Avg tokens per success (k)"]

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
            succ = run.get("n_success", round(run["success_rate"] * n / 100))
            succ_tok = run.get("success_tokens")  # missing in reports made before this field existed
            ws.append([method, env, i, n, succ,
                       f'=IF(D{r}>0,E{r}/D{r}*100,"")',
                       f'=IF(D{r}>0,H{r}/D{r}/1000,"")',
                       run["total_tokens"],
                       f'=IF(N(F{r})>0,100*G{r}/F{r},"")',
                       f'=IF(D{r}>0,K{r}/D{r},"")',
                       run["total_steps"],
                       succ_tok,
                       f'=IF(AND(ISNUMBER(L{r}),E{r}>0),L{r}/E{r}/1000,"")'])
            for col, fmt in (("F", "0.00"), ("G", "0.00"), ("H", KTOK), ("I", "0.00"),
                             ("J", "0.00"), ("K", "#,##0"), ("L", KTOK), ("M", "0.00")):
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
                       f"=SUM({rg('K')})",
                       f'=IF(COUNT({rg("L")})=COUNT({rg("D")}),SUM({rg("L")}),"")',
                       f'=IF(AND(ISNUMBER(L{r}),SUM({rg("E")})>0),L{r}/SUM({rg("E")})/1000,"")'])
            for col, fmt in (("E", "#,##0"), ("H", KTOK), ("I", "0.00"), ("J", "0.00"), ("K", "#,##0"),
                             ("L", KTOK), ("M", "0.00")):
                ws[f"{col}{r}"].number_format = fmt
            for col in "FG":
                ws[f"{col}{r}"].alignment = Alignment(horizontal="right")
            r += 1


NOTES = [
    # (tab, column, meaning, calculation)
    ("模型 tab", "Method", "智能体方法：nothinking（只输出动作）/ react / reflact / vbl", "原始值（report.json 的键）"),
    ("模型 tab", "Env", "数据集：alfworld(134) / sciworld(211) / appworld_normal(168) / appworld_challenge(417)", "原始值（report.json 的键）"),
    ("模型 tab", "Run", "第几次重复运行（从 0 开始）", "原始值（列表下标）"),
    ("模型 tab", "Episodes", "这个 run 跑完的题数（不含 crash 的题）", "原始值 = n_episodes"),
    ("模型 tab", "Successes", "成功的题数。ALFWorld：任务完成；ScienceWorld：得分 ≥ 0.7；AppWorld：全部单元测试通过",
     "原始值 = round(success_rate × n_episodes / 100)"),
    ("模型 tab", "Accuracy %", "成功率", "= Successes / Episodes × 100"),
    ("模型 tab", "Avg tokens (k)", "平均每题消耗的 token 数（千）", "= Total tokens / Episodes / 1000"),
    ("模型 tab", "Total kTok", "这个 run 所有 LLM 调用的 token 总数（prompt + completion，含 VBL 的 verify/diagnose/summarize），以千为单位显示",
     "原始值 = total_tokens；单元格存原始 token 数，格式 #,##0.0, 按千显示"),
    ("模型 tab", "kTok/S", "平均每成功一题摊到的 token（千）。成功率越低，这个值越大", "= 100 × Avg tokens / Accuracy %（等于 总 token ÷ 成功题数 ÷ 1000）"),
    ("模型 tab", "Avg steps", "平均每题的环境步数", "= Total steps / Episodes"),
    ("模型 tab", "Total steps", "这个 run 的环境步数总和", "原始值 = total_steps"),
    ("模型 tab", "Success kTok", "只算成功的题：这些题的 token 总和（千）。旧的 report.json 没有这个字段时留空",
     "原始值 = success_tokens；单元格存原始 token 数，按千显示"),
    ("模型 tab", "Avg tokens per success (k)", "成功的题平均每题消耗的 token（千），失败的题不计入。例：2 题，对的 200、错的 300 → 200（kTok/S 则是 500）",
     "= Success kTok / Successes / 1000"),
    ("Summary", "Model", "模型名，由文件名前缀判断：qwen → Qwen3.5-9B，deepseek → DeepSeekV3.2，gpt → GPT-4o", "—"),
    ("Summary", "Method / Env", "同模型 tab", "—"),
    ("Summary", "Runs", "这个 (模型, method, env) 一共有几次 run", "= COUNT(模型 tab 中对应行的 Episodes)"),
    ("Summary", "Episodes", "所有 run 的题数之和", "= SUM(各 run 的 Episodes)"),
    ("Summary", "Accuracy % (mean ± std)", "各 run 成功率的均值 ± 样本标准差（只有 1 个 run 时 std 记为 0）",
     "= AVERAGE(各 run Accuracy %) & \" ± \" & STDEV(各 run Accuracy %)；结果是文本，不能再参与计算"),
    ("Summary", "Avg tokens (k, mean ± std)", "各 run 平均每题 token（千）的均值 ± 样本标准差",
     "= AVERAGE(各 run Avg tokens) & \" ± \" & STDEV(各 run Avg tokens)；结果是文本"),
    ("Summary", "Total kTok", "所有 run 的 token 总和（千）", "= SUM(各 run 的 Total kTok)"),
    ("Summary", "kTok/S", "平均每成功一题摊到的 token（千）", "= 100 × AVERAGE(各 run Avg tokens) / AVERAGE(各 run Accuracy %)"),
    ("Summary", "Avg steps", "所有 run 合起来的平均每题步数", "= Total steps / Episodes（本行）"),
    ("Summary", "Total steps", "所有 run 的步数总和", "= SUM(各 run 的 Total steps)"),
    ("Summary", "Success kTok", "所有 run 中成功题的 token 总和（千）；有任一 run 缺这个值时留空", "= SUM(各 run 的 Success kTok)"),
    ("Summary", "Avg tokens per success (k)", "所有 run 合起来，成功的题平均每题 token（千）",
     "= Success kTok（本行）/ SUM(各 run 的 Successes) / 1000"),
    ("说明", "原始值 vs 公式", "只有 Episodes、Successes、Total kTok、Total steps、Success kTok 是原始数据，其余都是公式；改模型 tab 里的原始值，所有 tab 会自动重算", "—"),
    ("说明", "数据来源", "每个模型的 report.json（由 scripts/report.py 汇总各 run 的 summary.json 生成），用 scripts/make_excel.py 生成本文件，每次运行都会整体重建", "—"),
]


def write_notes(ws):
    _header(ws, ["Tab", "Column", "含义", "计算方式"])
    for row in NOTES:
        ws.append(list(row))
    for col, w in zip("ABCD", (12, 28, 70, 70)):
        ws.column_dimensions[col].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")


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
    write_notes(wb.create_sheet("Column Guide"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
