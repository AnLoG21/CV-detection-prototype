#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Анализ intervals «table_empty → approach» из events.csv.
Запуск: python analyze_events.py [--csv events.csv] [--out intervals_report.txt]
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import DefaultDict, Dict, List, Tuple

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Анализ интервалов пустого стола до подхода")
    p.add_argument("--csv", type=str, default="events.csv", help="Файл событий")
    p.add_argument(
        "--out",
        type=str,
        default="intervals_report.txt",
        help="Текстовый отчёт (UTF-8)",
    )
    return p.parse_args()


def collect_intervals(df: pd.DataFrame) -> DefaultDict[int, List[Tuple[float, int, int]]]:
    """
    Для каждого table_id: список (duration_sec, frame_empty, frame_approach).
    Логика как в main.py: считаем только после явного table_empty (pending).
    """
    intervals: DefaultDict[int, List[Tuple[float, int, int]]] = defaultdict(list)
    pending: Dict[int, Tuple[float, int]] = {}

    df = df.copy()
    # Глобальный хронологический порядок; на одном кадре: table_empty раньше approach
    order = {
        "init_empty": 0,
        "init_occupied": 0,
        "table_empty": 1,
        "approach": 2,
        "table_occupied": 3,
    }
    df["_eo"] = df["event"].map(lambda e: order.get(e, 9))
    df = df.sort_values(["frame", "time_sec", "table_id", "_eo"])

    for _, row in df.iterrows():
        tid = int(row["table_id"])
        ev = row["event"]
        t = float(row["time_sec"])
        fr = int(row["frame"])

        if ev == "table_empty":
            pending[tid] = (t, fr)
        elif ev == "approach":
            if tid in pending:
                t0, f0 = pending.pop(tid)
                intervals[tid].append((t - t0, f0, fr))

    return intervals


def hist_lines(durations: List[float], bins: List[float]) -> List[str]:
    d = np.array(durations, dtype=float)
    lines = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        c = int(np.sum((d >= lo) & (d < hi)))
        pct = 100.0 * c / len(d) if len(d) else 0.0
        lines.append(f"    [{lo:g}, {hi:g}) с: {c:4d}  ({pct:5.1f}%)")
    return lines


def main() -> None:
    args = parse_args()
    path = Path(args.csv)
    if not path.is_file():
        raise SystemExit(f"Нет файла: {path}")

    df = pd.read_csv(path)
    need = {"table_id", "frame", "time_sec", "event"}
    if not need.issubset(df.columns):
        raise SystemExit(f"В CSV нужны колонки: {need}")

    intervals = collect_intervals(df)
    lines: List[str] = []
    lines.append("=== Интервалы: от table_empty до следующего approach ===\n")

    all_dur: List[float] = []
    for tid in sorted(intervals.keys()):
        raw = intervals[tid]
        dur = [x[0] for x in raw]
        all_dur.extend(dur)

    bins = [0, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 1e9]

    for tid in sorted(intervals.keys()):
        raw = intervals[tid]
        dur = np.array([x[0] for x in raw], dtype=float)
        lines.append(f"--- Стол {tid} (n={len(dur)}) ---")
        if len(dur) == 0:
            lines.append("  нет интервалов\n")
            continue

        lines.append(
            f"  min={dur.min():.3f}  max={dur.max():.3f}  mean={dur.mean():.3f}  "
            f"median={np.median(dur):.3f}  std={dur.std():.3f}"
        )
        for q in (90, 95, 99):
            lines.append(f"  p{q}={np.percentile(dur, q):.3f}")
        # Доля «мгновенных» подходов (шум / граница ROI / stride)
        under_05 = float(np.mean(dur < 0.5)) * 100
        lines.append(f"  доля интервалов < 0.5 с: {under_05:.1f}% (много — возможен дребезг/проход)")

        lines.append("  гистограмма (длительность, с):")
        lines.extend(hist_lines(list(dur), bins))

        # Топ-8 самых длинных
        order = np.argsort(-dur)[:8]
        lines.append("  самые длинные интервалы (с, кадр пусто -> кадр подход):")
        for i in order:
            d, f0, f1 = raw[int(i)]
            lines.append(f"    {d:8.2f} s   frame {f0} -> {f1}")
        lines.append("")

    lines.append("=== Все столы вместе ===")
    if all_dur:
        ad = np.array(all_dur, dtype=float)
        lines.append(
            f"n={len(ad)}  mean={ad.mean():.3f}  median={np.median(ad):.3f}  max={ad.max():.3f}"
        )
        lines.append("гистограмма:")
        lines.extend(hist_lines(list(ad), bins))
    lines.append("")

    # Выбросы: длительность > p99 глобально или > 30 с
    if all_dur:
        p99 = np.percentile(all_dur, 99)
        lines.append(f"=== Подозрительно длинные интервалы (> max(30 с, p99={p99:.2f} с)) ===")
        thr = max(30.0, p99)
        found = False
        for tid in sorted(intervals.keys()):
            for d, f0, f1 in intervals[tid]:
                if d >= thr:
                    found = True
                    lines.append(f"  стол {tid}: {d:.2f} с  (frame {f0} -> {f1})")
        if not found:
            lines.append("  нет (порог см. выше)")

    text = "\n".join(lines) + "\n"
    out = Path(args.out)
    out.write_text(text, encoding="utf-8")
    print(f"OK: {out.resolve()} ({len(text)} bytes UTF-8)")
    try:
        print(text)
    except UnicodeEncodeError:
        print("(console: open the file for full UTF-8 report)")


if __name__ == "__main__":
    main()
