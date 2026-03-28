#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Прототип детекции событий у столика по видео (ТЗ: один хорошо видимый стол на ролик).
Детекция людей: YOLOv8n. Зона столика: tables_roi.txt (одна строка x,y,w,h), --roi или selectROI.
Для перевёрнутого ролика: --frame-transform rotate_180 (или flip_h / flip_v).

Запуск:
    python main.py --video video1.mp4 --infer-stride 5
    python main.py --video "Видео 3.mp4" --roi-file tables_roi_video3.txt --frame-transform rotate_90_ccw

Результат: output.mp4, events.csv, report.txt, при необходимости report_approach_frame.png.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

try:
    from ultralytics import YOLO
except ImportError:
    print("Установите зависимости: pip install -r requirements.txt", file=sys.stderr)
    raise


PERSON_CLASS_ID = 0

# (BGR пусто, BGR занято) — различимые пары на видео
TABLE_PALETTE: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = [
    ((0, 200, 0), (0, 0, 255)),
    ((0, 220, 120), (40, 40, 255)),
    ((60, 200, 60), (60, 60, 220)),
    ((200, 200, 0), (0, 180, 255)),
    ((200, 120, 0), (0, 200, 255)),
    ((180, 0, 200), (200, 255, 0)),
    ((100, 200, 200), (200, 80, 80)),
    ((220, 180, 80), (80, 80, 220)),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Детекция событий у одного столика (YOLO + ROI; ТЗ — один стол на видео)"
    )
    p.add_argument("--video", type=str, default="video1.mp4", help="Путь к входному видео")
    p.add_argument("--output", type=str, default="output.mp4", help="Выходное видео")
    p.add_argument(
        "--events-csv",
        type=str,
        default="events.csv",
        help="Файл событий (CSV)",
    )
    p.add_argument(
        "--report",
        type=str,
        default="report.txt",
        help="Текстовый отчёт",
    )
    p.add_argument(
        "--approach-frame",
        type=str,
        default="report_approach_frame.png",
        help="Скриншот первого подхода",
    )
    p.add_argument("--model", type=str, default="yolov8n.pt", help="Веса YOLO")
    p.add_argument("--conf", type=float, default=0.35, help="Порог уверенности person")
    p.add_argument(
        "--overlap",
        type=float,
        default=0.12,
        help="Мин. доля площади бокса человека в пересечении со столом (0–1)",
    )
    p.add_argument(
        "--roi",
        type=str,
        default=None,
        help="Один стол: x,y,w,h без файла",
    )
    p.add_argument(
        "--roi-file",
        type=str,
        default=None,
        help="Файл: строки x,y,w,h (# — комментарий); по ТЗ достаточно одной строки",
    )
    p.add_argument(
        "--frame-transform",
        type=str,
        default="none",
        choices=[
            "none",
            "rotate_180",
            "rotate_90_cw",
            "rotate_90_ccw",
            "flip_h",
            "flip_v",
        ],
        help="Поворот/отражение кадра до YOLO и ROI (90°: см. README для видео 3)",
    )
    p.add_argument(
        "--ignore-tables-file",
        action="store_true",
        help="Не подхватывать tables_roi.txt: один стол через --roi или selectROI",
    )
    p.add_argument(
        "--infer-stride",
        type=int,
        default=1,
        metavar="N",
        help="YOLO каждый N-й кадр",
    )
    p.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        metavar="T",
        help="Только первые T секунд",
    )
    return p.parse_args()


def apply_frame_transform(frame: np.ndarray, name: str) -> np.ndarray:
    """Кадр в координатах, в которых задаётся ROI и пишется output.mp4."""
    key = (name or "none").strip().lower()
    if key in ("none", ""):
        return frame
    if key == "rotate_180":
        return cv2.rotate(frame, cv2.ROTATE_180)
    if key in ("rotate_90_cw", "rotate_90_clockwise"):
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if key in ("rotate_90_ccw", "rotate_90_counterclockwise"):
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if key == "flip_h":
        return cv2.flip(frame, 1)
    if key == "flip_v":
        return cv2.flip(frame, 0)
    raise SystemExit(f"Неизвестный --frame-transform: {name}")


def resolve_video_path(user_path: str) -> Path:
    p = Path(user_path)
    if p.is_file():
        return p.resolve()
    here = Path.cwd()
    cands = sorted(here.glob("*.mp4"))
    if not cands:
        raise SystemExit(f"Файл видео не найден: {p.resolve()}\nВ папке нет других .mp4.")
    if user_path == "video1.mp4":
        prefer = [c for c in cands if "1" in c.stem]
        chosen = prefer[0] if prefer else cands[0]
        print(f"Файл video1.mp4 не найден, используется: {chosen.name}")
        return chosen.resolve()
    raise SystemExit(f"Файл видео не найден: {p.resolve()}")


def parse_roi_arg(s: str) -> Tuple[int, int, int, int]:
    parts = [x.strip() for x in s.replace(" ", "").split(",")]
    if len(parts) != 4:
        raise SystemExit("ROI нужен формат x,y,w,h (четыре целых числа)")
    x, y, w, h = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
    if w <= 0 or h <= 0:
        raise SystemExit("ROI: ширина и высота > 0")
    return x, y, w, h


def load_rois_from_file(path: Path) -> List[Tuple[int, int, int, int]]:
    if not path.is_file():
        raise SystemExit(f"Файл ROI не найден: {path.resolve()}")
    rois: List[Tuple[int, int, int, int]] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            rois.append(parse_roi_arg(line))
        except SystemExit as e:
            msg = e.args[0] if e.args else "ошибка ROI"
            raise SystemExit(f"{path.name}, строка {line_no}: {msg}") from None
    if not rois:
        raise SystemExit(f"В {path.name} нет ни одной строки ROI (x,y,w,h)")
    return rois


def resolve_table_rois(args: argparse.Namespace, first_frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
    if args.roi:
        return [parse_roi_arg(args.roi)]
    if args.roi_file:
        return load_rois_from_file(Path(args.roi_file))
    default_file = Path("tables_roi.txt")
    if default_file.is_file() and not args.ignore_tables_file:
        rois = load_rois_from_file(default_file)
        print(f"Загружено столиков из {default_file.name}: {len(rois)}")
        return rois
    return [select_table_roi(first_frame)]


def roi_to_xyxy(roi: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    x, y, w, h = roi
    return x, y, x + w, y + h


def person_overlaps_table(
    px1: float,
    py1: float,
    px2: float,
    py2: float,
    table_roi: Tuple[int, int, int, int],
    min_overlap_ratio: float,
) -> bool:
    tx1, ty1, tx2, ty2 = roi_to_xyxy(table_roi)
    ix1 = max(px1, tx1)
    iy1 = max(py1, ty1)
    ix2 = min(px2, tx2)
    iy2 = min(py2, ty2)
    if ix2 <= ix1 or iy2 <= iy1:
        return False
    inter = (ix2 - ix1) * (iy2 - iy1)
    person_area = max((px2 - px1) * (py2 - py1), 1.0)
    return (inter / person_area) >= min_overlap_ratio


def table_occupied_by_detections(
    boxes_xyxy: np.ndarray,
    classes: np.ndarray,
    confidences: np.ndarray,
    table_roi: Tuple[int, int, int, int],
    conf_th: float,
    overlap_th: float,
) -> bool:
    if boxes_xyxy is None or len(boxes_xyxy) == 0:
        return False
    for (x1, y1, x2, y2), cls, cf in zip(boxes_xyxy, classes, confidences):
        if int(cls) != PERSON_CLASS_ID or float(cf) < conf_th:
            continue
        if person_overlaps_table(
            float(x1), float(y1), float(x2), float(y2), table_roi, overlap_th
        ):
            return True
    return False


def occupied_vector(
    xyxy: np.ndarray,
    cls: np.ndarray,
    conf_arr: np.ndarray,
    table_rois: List[Tuple[int, int, int, int]],
    conf_th: float,
    overlap_th: float,
) -> List[bool]:
    return [
        table_occupied_by_detections(xyxy, cls, conf_arr, roi, conf_th, overlap_th)
        for roi in table_rois
    ]


def select_table_roi(first_frame: np.ndarray) -> Tuple[int, int, int, int]:
    window = "Выберите зону столика (Enter — OK, C — отмена)"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    roi = cv2.selectROI(window, first_frame, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(window)
    x, y, w, h = roi
    if w <= 0 or h <= 0:
        raise SystemExit("ROI не выбран. Запустите снова.")
    return int(x), int(y), int(w), int(h)


def build_writer(path: str, fps: float, width: int, height: int) -> cv2.VideoWriter:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(path, fourcc, fps, (width, height))
    if not out.isOpened():
        raise RuntimeError(f"Не удалось открыть VideoWriter: {path}")
    return out


def color_for_table(table_id: int, occupied: bool) -> Tuple[int, int, int]:
    empty_c, occ_c = TABLE_PALETTE[table_id % len(TABLE_PALETTE)]
    return occ_c if occupied else empty_c


def run() -> None:
    args = parse_args()
    if args.infer_stride < 1:
        raise SystemExit("--infer-stride >= 1")
    if args.roi:
        parse_roi_arg(args.roi)

    video_path = resolve_video_path(args.video)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Не удалось открыть видео: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    ok, first = cap.read()
    if not ok or first is None:
        raise SystemExit("Не удалось прочитать первый кадр.")

    first = apply_frame_transform(first, args.frame_transform)
    out_w, out_h = int(first.shape[1]), int(first.shape[0])
    if args.frame_transform != "none":
        print(
            f"Кадр: «{args.frame_transform}» -> размер для записи {out_w}x{out_h} "
            f"(ROI в этих координатах)"
        )

    table_rois = resolve_table_rois(args, first)
    for i, r in enumerate(table_rois):
        print(f"Стол {i}: (x, y, w, h) = {r}")

    n_tables = len(table_rois)
    model = YOLO(args.model)
    out_path = Path(args.output)
    writer = build_writer(str(out_path), fps, out_w, out_h)

    events: List[dict] = []
    prev_occupied: Optional[List[bool]] = None
    pending_empty_time: List[Optional[float]] = [None] * n_tables
    delays_by_table: List[List[float]] = [[] for _ in range(n_tables)]

    last_xyxy = np.zeros((0, 4))
    last_conf = np.zeros((0,))

    stride = args.infer_stride
    max_sec = args.max_seconds

    def process_frame(
        frame: np.ndarray, index: int, do_infer: bool
    ) -> Tuple[List[bool], np.ndarray]:
        nonlocal prev_occupied, pending_empty_time, last_xyxy, last_conf
        t_sec = index / fps

        if do_infer:
            results = model.predict(
                frame,
                conf=args.conf,
                classes=[PERSON_CLASS_ID],
                verbose=False,
            )[0]
            boxes = results.boxes
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                cls = boxes.cls.cpu().numpy()
                conf_arr = boxes.conf.cpu().numpy()
            else:
                xyxy = np.zeros((0, 4))
                cls = np.zeros((0,))
                conf_arr = np.zeros((0,))
            last_xyxy = xyxy
            last_conf = conf_arr
        else:
            xyxy = last_xyxy
            conf_arr = last_conf
            cls = np.full((len(xyxy),), float(PERSON_CLASS_ID)) if len(xyxy) else np.zeros((0,))

        occ = occupied_vector(
            xyxy, cls, conf_arr, table_rois, args.conf, args.overlap
        )

        if prev_occupied is None:
            for tid in range(n_tables):
                events.append(
                    {
                        "table_id": tid,
                        "frame": index,
                        "time_sec": round(t_sec, 4),
                        "event": "init_occupied" if occ[tid] else "init_empty",
                    }
                )
            pending_empty_time = [None] * n_tables
            prev_occupied = occ[:]
        else:
            for tid in range(n_tables):
                if occ[tid] == prev_occupied[tid]:
                    continue
                if occ[tid]:
                    events.append(
                        {
                            "table_id": tid,
                            "frame": index,
                            "time_sec": round(t_sec, 4),
                            "event": "approach",
                        }
                    )
                    events.append(
                        {
                            "table_id": tid,
                            "frame": index,
                            "time_sec": round(t_sec, 4),
                            "event": "table_occupied",
                        }
                    )
                    if pending_empty_time[tid] is not None:
                        delays_by_table[tid].append(t_sec - pending_empty_time[tid])
                        pending_empty_time[tid] = None
                else:
                    events.append(
                        {
                            "table_id": tid,
                            "frame": index,
                            "time_sec": round(t_sec, 4),
                            "event": "table_empty",
                        }
                    )
                    pending_empty_time[tid] = t_sec
            prev_occupied = occ[:]

        vis = frame.copy()
        for tid, roi in enumerate(table_rois):
            x, y, w, h = roi
            col = color_for_table(tid, occ[tid])
            cv2.rectangle(vis, (x, y), (x + w, y + h), col, 2)
            label = f"T{tid} {'OCC' if occ[tid] else 'EMP'}"
            cv2.putText(
                vis,
                label,
                (x, max(y - 6, 16)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                col,
                2,
                cv2.LINE_AA,
            )

        if do_infer:
            for (x1, y1, x2, y2), cf in zip(xyxy, conf_arr):
                if float(cf) < args.conf:
                    continue
                cv2.rectangle(
                    vis, (int(x1), int(y1)), (int(x2), int(y2)), (255, 128, 0), 1
                )

        return occ, vis

    _, vis0 = process_frame(first, 0, do_infer=True)
    writer.write(vis0)
    screenshot_saved = False
    approach_frame_path = Path(args.approach_frame)
    if any(
        e.get("event") == "approach" and e.get("frame") == 0 for e in events
    ):
        cv2.imwrite(str(approach_frame_path), vis0)
        screenshot_saved = True

    frame_idx = 1
    while True:
        if max_sec is not None and (frame_idx / fps) > max_sec:
            break
        ok, frame = cap.read()
        if not ok:
            break
        frame = apply_frame_transform(frame, args.frame_transform)
        do_infer = frame_idx % stride == 0
        _, vis = process_frame(frame, frame_idx, do_infer=do_infer)
        writer.write(vis)
        if not screenshot_saved and any(
            e.get("event") == "approach" and e.get("frame") == frame_idx
            for e in events
        ):
            cv2.imwrite(str(approach_frame_path), vis)
            screenshot_saved = True
        frame_idx += 1

    cap.release()
    writer.release()

    df = pd.DataFrame(events)
    df.to_csv(args.events_csv, index=False, encoding="utf-8-sig")

    all_delays: List[float] = [d for lst in delays_by_table for d in lst]

    report_lines = [
        "Отчёт: детекция у столика (ТЗ — один стол на видео)" if n_tables == 1 else "Отчёт: детекция по заданным столикам",
        f"Видео: {video_path}",
        f"frame_transform: {args.frame_transform}",
        f"Число зон ROI (столов): {n_tables}",
        f"infer_stride: {stride}",
        f"max_seconds: {max_sec if max_sec is not None else 'всё видео'}",
        "",
        "По столам (интервалы «опустел → подошёл следующий»):",
    ]
    for tid in range(n_tables):
        dlist = delays_by_table[tid]
        if dlist:
            report_lines.append(
                f"  Стол {tid} ROI={table_rois[tid]}: n={len(dlist)}, "
                f"среднее={float(np.mean(dlist)):.3f} с, медиана={float(np.median(dlist)):.3f} с"
            )
        else:
            report_lines.append(
                f"  Стол {tid} ROI={table_rois[tid]}: нет завершённых интервалов"
            )

    report_lines.append("")
    if all_delays:
        report_lines.append(
            f"По всем столам суммарно: n={len(all_delays)}, "
            f"среднее={float(np.mean(all_delays)):.3f} с, медиана={float(np.median(all_delays)):.3f} с"
        )
    else:
        report_lines.append("Нет ни одного завершённого интервала по всем столам.")

    report_text = "\n".join(report_lines) + "\n"
    Path(args.report).write_text(report_text, encoding="utf-8")

    print(report_text)
    print(
        f"Сохранено: {out_path.resolve()}, {args.events_csv}, {args.report}"
    )


if __name__ == "__main__":
    run()
