# CV-detection-prototype

Прототип детекции событий у **одного** столика по видео: движение людей через **YOLOv8n**, зона столика задаётся вручную (файл ROI или `cv2.selectROI`), события и метрики — **Pandas**.

**Репозиторий:** [github.com/AnLoG21/CV-detection-prototype](https://github.com/AnLoG21/CV-detection-prototype)

## Соответствие ТЗ

| Требование | Реализация |
|------------|------------|
| Python 3.8+, OpenCV, Pandas | `requirements.txt` |
| Детекция людей без обучения | Ultralytics YOLOv8n |
| Один столик, координаты вручную | `tables_roi*.txt` или `cv2.selectROI` / `--roi` |
| События: пусто / занят / подход после пустоты | `events.csv`, логика в `main.py` |
| Среднее время «опустел → следующий подход» | `report.txt` |
| Визуализация: рамка столика, цвет по состоянию | `output.mp4` (зелёный пусто, красный занят) |
| Запуск | `python main.py --video video1.mp4` |
| Пример проблемного кадра | см. `docs/EXAMPLE_FRAME.md` |

Исходные **видео** в репозиторий не входят (объём); положите свои файлы локально (например `Видео 1.mp4`). Веса **`yolov8n.pt`** подтянутся при первом запуске.

## Установка

```bash
git clone https://github.com/AnLoG21/CV-detection-prototype.git
cd CV-detection-prototype
pip install -r requirements.txt
```

## Структура

| Файл | Назначение |
|------|------------|
| `main.py` | Основной пайплайн, комментарии в коде |
| `requirements.txt` | Зависимости |
| `tables_roi.txt` | ROI для **Видео 1** (2560×1440), один стол |
| `tables_roi_video2.txt` | ROI для **Видео 2** (1920×1080) |
| `tables_roi_video3.txt` | ROI для **Видео 3** + комментарий про поворот |
| `analyze_events.py` | Опционально: разбор интервалов из `events.csv` |

## Выбранные столики и видео

| Видео | Разрешение | ROI |
|--------|------------|-----|
| **Видео 1** | 2560×1440 | `tables_roi.txt` → `1420,360,420,340` |
| **Видео 2** | 1920×1080 | `tables_roi_video2.txt` → `465,585,862,315` |
| **Видео 3** | 1920×1080 в файле → после `rotate_90_ccw` кадр **1080×1920** | `tables_roi_video3.txt` |

## Запуск

**Видео 1** (файл `video1.mp4` или свой путь; при отсутствии `video1.mp4` в папке возможен автовыбор `*.mp4` с «1» в имени):

```bash
python main.py --video video1.mp4 --infer-stride 5
```

**Видео 2:**

```bash
python main.py --video "Видео 2.mp4" --roi-file tables_roi_video2.txt --infer-stride 5 --output output_video2.mp4 --events-csv events_video2.csv --report report_video2.txt --approach-frame report_approach_video2.png
```

**Видео 3** (исходно повёрнуто на 90° по часовой):

```bash
python main.py --video "Видео 3.mp4" --roi-file tables_roi_video3.txt --frame-transform rotate_90_ccw --infer-stride 5 --output output_video3.mp4 --events-csv events_video3.csv --report report_video3.txt --approach-frame report_approach_video3.png
```

Ручной выбор столика: **`--ignore-tables-file`** (без `tables_roi.txt`) или **`--roi x,y,w,h`**.

Справка по флагам: `python main.py -h`.

### `--frame-transform`

`none` · `rotate_180` · `rotate_90_cw` · `rotate_90_ccw` · `flip_h` · `flip_v` — применяется к каждому кадру до детекции; в `output.mp4` пишется уже исправленный кадр.

## Результаты прогона

- `output.mp4` — видео с рамкой **T0** и подписью **EMP** / **OCC**;
- `events.csv` — временные метки событий;
- `report.txt` — среднее и медиана интервалов «опустел → подход»;
- при первом «подходе» — PNG (имя задаётся `--approach-frame`).

Численный разбор интервалов:

```bash
python analyze_events.py --csv events.csv --out intervals_report.txt
```

## Полученный результат (пример)

После полного прогона откройте **`report.txt`**: там строка со **средним временем** между уходом (стол пуст) и подходом следующего человека. Конкретное значение зависит от вашего видео и ROI.

## Зависимости

Python 3.8+, OpenCV, Pandas, Ultralytics, NumPy (см. `requirements.txt`).
