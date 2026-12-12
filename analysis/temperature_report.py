"""RAG answer accuracy at several LLM temperatures, side by side (terminal tables and, with --out, a PDF).

Reads every rag_summary*.json that analysis/rag_accuracy.py wrote next to a scenario run: rag_summary.json is
temperature 0, rag_summary_t<temp>_s<seed>.json a run at another temperature and LLM seed. The tables have the
columns of the accuracy tables in reports/results_all.pdf with a temperature column added, so the two can be
read together. Several seeds at one temperature are averaged (value and interval bounds); a last table shows
how far the seeds are apart. Retrieval (recall, latency) does not depend on the LLM, so it is not repeated.

    uv run --with reportlab python analysis/temperature_report.py --out reports/results_temperature.pdf
    uv run python analysis/temperature_report.py                       # terminal tables only
    ... --kills results/scenarios/kills_N8/full/<run> --scale results/scenarios/scale/full/<run>
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

ORDER = ["hash", "semantic", "hybrid", "semantic_225", "hybrid_hot_225"]
PAIRS = ["hybrid-semantic", "hybrid-hash"]


# --------------------------------------------------------------------------------------------- loading


def latest_run(scenario: str, root: Path = Path("results/scenarios")) -> Path | None:
    """The newest full run of a scenario that has a temperature-0 RAG summary."""
    runs = sorted(d for d in (root / scenario / "full").glob("*") if (d / "rag_summary.json").exists())
    return runs[-1] if runs else None


def dead_counts(d: dict, nodes: int = 8) -> list[int]:
    if d.get("dead"):
        return [int(k) for k in d["dead"]]
    if "per_dead" in d:
        return sorted(int(k) for k in d["per_dead"])
    sets = max(d["failure_sets"].values())  # summaries written before "dead" was recorded: every set of k nodes
    return [next((k for k in range(1, nodes) if math.comb(nodes, k) == sets), 0)]


def load_run(run_dir: Path, name: str) -> list[dict]:
    """One record per summary file: temperature, seed, and its blocks by number of dead nodes."""
    out = []
    for f in sorted(run_dir.glob("rag_summary*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        dead = dead_counts(d)
        blocks = ({int(k): v for k, v in d["per_dead"].items()} if "per_dead" in d
                  else {dead[0]: {k: d[k] for k in ("accuracy_ci", "recall_ci", "spread")}})
        out.append({"run": name, "file": f, "t": float(d.get("temperature") or 0), "seed": int(d.get("seed") or 0),
                    "questions": d["questions"], "invalid": d["invalid"], "refs": d["references"], "h5": d["h5"],
                    "gold": d["gold_in_context"], "model": d["model"], "blocks": blocks})
    return out


def complete(recs: list[dict]) -> tuple[list[dict], list[dict]]:
    """Keep the summaries over the full question set (a --questions test run is not comparable)."""
    full = max((r["questions"] for r in recs), default=0)
    return [r for r in recs if r["questions"] == full], [r for r in recs if r["questions"] != full]


# --------------------------------------------------------------------------------------------- numbers


def mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else float("nan")


def avg(values):
    """Mean over seeds of a number or of an [estimate, low, high] triple."""
    values = list(values)
    if isinstance(values[0], (list, tuple)):
        return [mean(v[i] for v in values) for i in range(3)]
    return mean(values)


def ci(x, fmt=".3f"):
    return f"{x[0]:{fmt}} [{x[1]:{fmt}}, {x[2]:{fmt}}]"


def tname(t: float) -> str:
    return f"{t:g}"


def by_cell(recs: list[dict]) -> dict:
    """(dead, temperature) -> the blocks of every seed."""
    cells = defaultdict(list)
    for r in recs:
        for kd, blk in r["blocks"].items():
            cells[kd, r["t"]].append(blk)
    return dict(sorted(cells.items()))


def layouts_of(blks: list[dict]) -> list[str]:
    have = set(blks[0]["spread"]["layouts"])
    return [L for L in ORDER if L in have] + sorted(have - set(ORDER))


# --------------------------------------------------------------------------------------------- tables


def build(recs: list[dict]) -> list[dict]:
    """Every table as {title, header, rows, note}."""
    cells = by_cell(recs)
    temps = sorted({t for _, t in cells})
    deads = sorted({kd for kd, _ in cells})
    tables = []

    def add(title, header, rows, note=None, group=0):
        if rows:
            tables.append({"title": title, "header": header, "rows": rows, "note": note, "group": group})

    by_run = defaultdict(list)
    for r in recs:
        by_run[r["run"], r["t"]].append(r)
    rows = []
    for (run, t), rs in sorted(by_run.items()):
        ref = rs[0]["refs"]
        rows.append([run, tname(t), ", ".join(str(r["seed"]) for r in rs), ", ".join(map(str, sorted(rs[0]["blocks"]))),
                     f"{rs[0]['questions']:,}", f"{mean(r['invalid'] for r in rs):.1%}",
                     ci(avg([r["refs"]["none"]["accuracy"], *r["refs"]["none"]["ci"]] for r in rs)),
                     ci(avg([r["refs"]["gold"]["accuracy"], *r["refs"]["gold"]["ci"]] for r in rs)),
                     f"{ref['majority_class']['accuracy']:.3f}"])
    add("Runs included and reference accuracies",
        ["Run", "Temperature", "LLM seeds", "Dead nodes", "Questions", "Invalid answers", "No context",
         "Gold abstract as context", "Majority class"], rows,
        note="No context and Gold abstract: the model asked without any retrieved text, and with the correct abstract. "
             "Both are asked again at each temperature and seed.")

    for metric, title in (("worst", "Worst-set accuracy"), ("mean", "Mean accuracy under failure")):
        rows = []
        for kd in deads:
            ls = layouts_of(next(b for (k, _), b in cells.items() if k == kd))
            for L in ls:
                row = [str(kd), L]
                for t in temps:
                    b = cells.get((kd, t))
                    if not b:
                        row.append("-")
                    elif metric == "worst":
                        row.append(ci(avg(x["spread"]["layouts"][L]["worst_set"] for x in b)))
                    else:
                        row.append(ci(avg(x["accuracy_ci"]["layouts"][L]["failed"] for x in b)))
                rows.append(row)
        add(f"{title} by temperature (95% intervals)", ["Dead", "Layout"] + [f"T = {tname(t)}" for t in temps], rows,
            note="Worst set: the set of dead nodes with the lowest accuracy for that layout." if metric == "worst" else None)

    rows = []
    for kd in deads:
        for pair in PAIRS:
            for label, get in (("worst-set accuracy", lambda x, p: x["spread"]["pairs"].get(p)),
                               ("mean accuracy", lambda x, p: (x["accuracy_ci"]["pairs"].get(p) or {}).get("failed"))):
                row = [str(kd), pair.replace("-", " - "), label]
                for t in temps:
                    vals = [v for x in cells.get((kd, t), []) if (v := get(x, pair))]
                    row.append(ci(avg(vals), "+.3f") if vals else "-")
                rows.append(row)
    add("Hybrid against semantic and hash: paired differences in accuracy by temperature (95% intervals)",
        ["Dead", "Pair", "Difference in"] + [f"T = {tname(t)}" for t in temps], rows,
        note="Same questions in both layouts; bootstrap over questions, stratified by topic. Positive = the hybrid "
             "answers more questions correctly. An interval that excludes 0 is a difference the questions support.")

    rows = []
    for (kd, t), b in cells.items():
        for L in layouts_of(b):
            sp = [x["spread"]["layouts"][L] for x in b]
            rows.append([L, str(kd), tname(t), str(len(b)), str(sp[0]["sets"]), f"{avg(s['healthy'] for s in sp):.3f}",
                         f"{avg(s['mean'] for s in sp):.3f}", ci(avg(s["worst_set"] for s in sp)),
                         f"{avg(s['sd_sets'] for s in sp):.3f}", ci(avg(s["largest_drop"] for s in sp), "+.3f"),
                         f"{avg(s['sets_big_drop'] for s in sp):.1%}", f"{avg(s['gold_min_set'] for s in sp):.3f}",
                         f"{avg(s['blackout'] for s in sp):.1%}"])
    rows.sort(key=lambda r: ((ORDER + [r[0]]).index(r[0]), int(r[1]), float(r[2])))
    add("Answer accuracy by number of dead nodes and temperature (spread over failure sets)",
        ["Layout", "Dead", "Temp", "Seeds", "Sets", "Healthy", "Mean failed", "Worst set [95% interval]",
         "SD across sets", "Largest drop", "Sets dropping > 0.05", "Lowest gold rate", "Blackouts"], rows,
        note="Same columns as the accuracy table in results_all.pdf. Drop = healthy accuracy minus the set's accuracy. "
             "Lowest gold rate and Blackouts describe retrieval, so they do not change with temperature.")

    rows = []
    for (kd, t), b in cells.items():
        for L in layouts_of(b):
            a = [x["accuracy_ci"]["layouts"][L] for x in b]
            rows.append([str(kd), tname(t), L] + [ci(avg(x[k] for x in a), f) for k, f in
                         (("healthy", ".3f"), ("failed", ".3f"), ("loss", "+.3f"), ("topic_p10", ".3f"), ("topic_worst", ".3f"))])
    add("Accuracy per layout with 95% intervals", ["Dead", "Temp", "Layout", "Healthy", "Failed (mean over sets)", "Drop",
                                                   "Topic p10 (failed)", "Worst topic (failed)"], rows, group=1)

    rows = []
    for (run, t), rs in sorted(by_run.items()):
        h = [r["h5"] for r in rs]
        row = [run, tname(t), f"{h[0]['cells']:,}",
               ci(avg([x["pearson_drop"], *x["pearson_drop_ci"]] for x in h), ".2f"), f"{avg(x['spearman_drop'] for x in h):.2f}"]
        row += [f"{avg(x['bands'][i]['accuracy'] for x in h):.3f}" for i in range(len(h[0]["bands"]))]
        rows.append(row)
    if rows:
        bands = [f"Recall {b['recall_band'][0]:g} - {b['recall_band'][1]:g}" for b in recs[0]["h5"]["bands"]]
        add("Topic recall against topic accuracy under failure", ["Run", "Temp", "Cells", "Pearson r of the drops",
                                                                 "Spearman"] + bands, rows,
            note="Cells = layout x failure set x topic. The last columns are the topic accuracy of cells whose topic "
                 "recall under failure falls in that band.")

    rows = []
    for (run, t), rs in sorted(by_run.items()):
        g = [r["gold"] for r in rs]
        rows.append([run, tname(t), f"{avg(x['with']['accuracy'] for x in g):.3f}", f"{g[0]['with']['n']:,}",
                     f"{avg(x['without']['accuracy'] for x in g):.3f}", f"{g[0]['without']['n']:,}"])
    add("Accuracy by whether the gold abstract is among the context chunks",
        ["Run", "Temp", "Accuracy with", "Retrievals with", "Accuracy without", "Retrievals without"], rows)

    rows = []
    for (kd, t), b in cells.items():
        if len(b) < 2:
            continue
        for L in layouts_of(b):
            for label, vals in (("mean failed", [x["spread"]["layouts"][L]["mean"] for x in b]),
                                ("worst set", [x["spread"]["layouts"][L]["worst_set"][0] for x in b])):
                m = mean(vals)
                sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))
                rows.append([str(kd), tname(t), L, label, str(len(vals)), f"{min(vals):.3f}", f"{max(vals):.3f}", f"{sd:.3f}"])
    add("How far the LLM seeds are apart", ["Dead", "Temp", "Layout", "Accuracy", "Seeds", "Lowest", "Highest", "SD"],
        rows, group=1, note="Same prompts, different random draws of the model. This is the noise of the model alone; "
                            "compare it with the differences between layouts above.")
    return tables


def print_tables(tables: list[dict]) -> None:
    for i, tb in enumerate(tables, 1):
        w = [max(len(str(r[c])) for r in [tb["header"]] + tb["rows"]) for c in range(len(tb["header"]))]
        print(f"\nTable {i}. {tb['title']}")
        for r in [tb["header"]] + tb["rows"]:
            print("  ".join(f"{str(x):<{w[c]}}" if c == 0 else f"{str(x):>{w[c]}}" for c, x in enumerate(r)))


def write_pdf(tables: list[dict], out: Path, intro: list[str], foot: str) -> None:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    ss = getSampleStyleSheet()
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=10.5, spaceBefore=8, spaceAfter=3)
    body = ParagraphStyle("body", parent=ss["Normal"], fontSize=8.5, leading=11, spaceAfter=4)
    note = ParagraphStyle("note", parent=body, fontSize=7.5, leading=9.5, textColor=colors.HexColor("#444444"))
    story = [Paragraph("Topic-resilient semantic sharding: RAG accuracy by LLM temperature",
                       ParagraphStyle("t", parent=ss["Title"], fontSize=18))]
    story += [Paragraph(p, body) for p in intro]
    for i, tb in enumerate(tables, 1):
        data = [tb["header"]] + tb["rows"]
        font = 7.5 if len(tb["header"]) < 12 else 7
        st = [("FONT", (0, 0), (-1, -1), "Helvetica", font), ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", font),
              ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8")), ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black),
              ("LINEBELOW", (0, -1), (-1, -1), 0.6, colors.black), ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
              ("ALIGN", (0, 0), (0, -1), "LEFT"), ("TOPPADDING", (0, 0), (-1, -1), 1.5),
              ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5), ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]
        g = tb["group"]
        st += [("LINEABOVE", (0, r), (-1, r), 0.3, colors.grey) for r in range(2, len(data)) if data[r][:g + 1] != data[r - 1][:g + 1]]
        t = Table(data, repeatRows=1, hAlign="LEFT")
        t.setStyle(TableStyle(st))
        parts = [Paragraph(f"Table {i}. {tb['title']}", h2), t]
        if tb["note"]:
            parts += [Spacer(1, 2), Paragraph(tb["note"], note)]
        story.extend([KeepTogether(parts)] if len(data) <= 32 else parts)

    def footer(c, doc):
        c.setFont("Helvetica", 7)
        c.setFillColor(colors.grey)
        c.drawString(15 * mm, 8 * mm, foot)
        c.drawRightString(landscape(A4)[0] - 15 * mm, 8 * mm, f"Page {doc.page}")

    out.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(str(out), pagesize=landscape(A4), leftMargin=15 * mm, rightMargin=15 * mm, topMargin=13 * mm,
                      bottomMargin=14 * mm, title="RAG accuracy by LLM temperature").build(
        story, onFirstPage=footer, onLaterPages=footer)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kills", default=None, help="kills_N8 run directory (default: the newest with a RAG summary)")
    ap.add_argument("--scale", default=None, help="scale run directory (default: the newest with a RAG summary)")
    ap.add_argument("--out", default=None, help="PDF to write (needs reportlab: uv run --with reportlab ...)")
    a = ap.parse_args()
    dirs = {"1-3 dead": Path(a.kills) if a.kills else latest_run("kills_N8"),
            "4 dead": Path(a.scale) if a.scale else latest_run("scale")}
    recs = []
    for name, d in dirs.items():
        if d is None:
            print(f"{name}: no run with rag_summary.json found")
            continue
        keep, dropped = complete(load_run(d, name))
        for r in dropped:
            print(f"{name}: skipping {r['file'].name} ({r['questions']} questions, not the full set)")
        print(f"{name}: {d}  " + ", ".join(f"T={tname(r['t'])} seed {r['seed']}" for r in keep))
        recs += keep
    if not recs:
        raise SystemExit("nothing to report")
    tables = build(recs)
    print_tables(tables)
    temps = sorted({r["t"] for r in recs})
    missing = [f"{n} at T={tname(t)}" for n in dirs for t in temps if not any(r["run"] == n and r["t"] == t for r in recs)]
    if missing:
        print("\nnot run yet: " + "; ".join(missing))
    if a.out:
        intro = [f"Model {recs[0]['model']}, the top-5 chunks the system retrieved as context, {recs[0]['questions']:,} "
                 f"questions, 8 nodes, every set of dead nodes. Temperatures: {', '.join(tname(t) for t in temps)}. "
                 "Temperature 0 is the run reported in results_all.pdf; the other temperatures ask every prompt again "
                 "with the same retrievals, so only the model's randomness differs. Retrieval results (recall, latency) "
                 "are the same at every temperature and are in results_all.pdf.",
                 "Where a temperature has several LLM seeds, each value is the mean over the seeds."
                 + (f" Not run yet: {'; '.join(missing)}." if missing else "")]
        write_pdf(tables, Path(a.out), intro, "RAG accuracy by temperature: " + ", ".join(str(d) for d in dirs.values() if d))
        print(f"-> {a.out}")


if __name__ == "__main__":
    main()
