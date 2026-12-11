"""Render the paper figures from the verified result CSV files."""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = ROOT / "assets"
SCALE = 2
FONT_PATH = Path(r"C:\Windows\Fonts\arial.ttf")
BOLD_PATH = Path(r"C:\Windows\Fonts\arialbd.ttf")


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(BOLD_PATH if bold else FONT_PATH), size * SCALE)


def text_center(draw: ImageDraw.ImageDraw, xy: tuple[float, float], value: str,
                face: ImageFont.FreeTypeFont, fill: str = "#222222") -> None:
    box = draw.textbbox((0, 0), value, font=face)
    draw.text((xy[0] * SCALE - (box[2] - box[0]) / 2,
               xy[1] * SCALE - (box[3] - box[1]) / 2), value, font=face, fill=fill)


def text_vertical_center(image: Image.Image, xy: tuple[float, float], value: str,
                         face: ImageFont.FreeTypeFont, fill: str = "#222222") -> None:
    measure = ImageDraw.Draw(image)
    box = measure.textbbox((0, 0), value, font=face)
    label = Image.new("RGBA", (box[2] - box[0] + 16, box[3] - box[1] + 16), (255, 255, 255, 0))
    ImageDraw.Draw(label).text((8 - box[0], 8 - box[1]), value, font=face, fill=fill)
    label = label.rotate(90, expand=True, resample=Image.Resampling.BICUBIC)
    image.paste(
        label,
        (int(xy[0] * SCALE - label.width / 2), int(xy[1] * SCALE - label.height / 2)),
        label,
    )


def save(image: Image.Image, name: str) -> None:
    OUTPUT.mkdir(exist_ok=True)
    image.resize((image.width // SCALE, image.height // SCALE), Image.Resampling.LANCZOS).save(
        OUTPUT / name, optimize=True
    )


def validation_figure() -> None:
    with (RESULTS / "validation.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    width, height = 980, 530
    image = Image.new("RGB", (width * SCALE, height * SCALE), "white")
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = 115, 55, 955, 440
    colors = ("#4C78A8", "#F58518", "#54A24B")
    labels = ("Observed", "Pooled prediction", "Weekday prediction")
    keys = ("observed_sellout_fraction", "predicted_sellout_pooled", "predicted_sellout_weekday")

    for tick in range(0, 101, 20):
        y = bottom - (bottom - top) * tick / 100
        draw.line((left * SCALE, y * SCALE, right * SCALE, y * SCALE), fill="#dddddd", width=SCALE)
        text_center(draw, (78, y), f"{tick}%", font(13))

    group_width = (right - left) / len(rows)
    bar_width = 55
    for group_index, row in enumerate(rows):
        center = left + group_width * (group_index + 0.5)
        for bar_index, (key, color) in enumerate(zip(keys, colors)):
            value = 100 * float(row[key])
            x0 = center + (bar_index - 1) * (bar_width + 8) - bar_width / 2
            x1 = x0 + bar_width
            y = bottom - (bottom - top) * value / 100
            draw.rectangle((x0 * SCALE, y * SCALE, x1 * SCALE, bottom * SCALE), fill=color)
            text_center(draw, ((x0 + x1) / 2, y - 14), f"{value:.1f}%", font(12))
        text_center(draw, (center, bottom + 29), row["bread"], font(14, bold=True))

    for index, (label, color) in enumerate(zip(labels, colors)):
        x = 230 + index * 245
        draw.rectangle((x * SCALE, 15 * SCALE, (x + 22) * SCALE, 31 * SCALE), fill=color)
        draw.text(((x + 30) * SCALE, 12 * SCALE), label, font=font(13), fill="#222222")

    draw.line((left * SCALE, bottom * SCALE, right * SCALE, bottom * SCALE), fill="#333333", width=2 * SCALE)
    draw.line((left * SCALE, top * SCALE, left * SCALE, bottom * SCALE), fill="#333333", width=2 * SCALE)
    text_vertical_center(image, (24, (top + bottom) / 2), "Sellout percentage", font(14, bold=True))
    save(image, "figure_1_validation.png")


def policy_figure() -> None:
    with (RESULTS / "monte_carlo_policy_comparison.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    width, height = 980, 560
    image = Image.new("RGB", (width * SCALE, height * SCALE), "white")
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = 125, 45, 950, 460
    colors = {"Current": "#777777", "Fixed": "#4C78A8", "Weekday": "#F58518"}

    def x_coord(value: float) -> float:
        return left + (right - left) * (value - 10) / 70

    def y_coord(value: float) -> float:
        return bottom - (bottom - top) * (value - 55) / 45

    for tick in range(10, 81, 10):
        x = x_coord(tick)
        draw.line((x * SCALE, top * SCALE, x * SCALE, bottom * SCALE), fill="#e3e3e3", width=SCALE)
        text_center(draw, (x, bottom + 27), str(tick), font(13))
    for tick in range(60, 101, 10):
        y = y_coord(tick)
        draw.line((left * SCALE, y * SCALE, right * SCALE, y * SCALE), fill="#e3e3e3", width=SCALE)
        text_center(draw, (85, y), f"{tick}%", font(13))

    seen_current = False
    for row in rows:
        policy = row["policy"]
        if policy == "Current" and seen_current:
            continue
        seen_current = seen_current or policy == "Current"
        x = x_coord(float(row["avg_weekly_waste"]))
        y = y_coord(float(row["full_demand_service_pct"]))
        radius = 7
        draw.ellipse(((x - radius) * SCALE, (y - radius) * SCALE,
                      (x + radius) * SCALE, (y + radius) * SCALE), fill=colors[policy], outline="white", width=2 * SCALE)
        target = f"{100 * float(row['service_target']):.0f}%"
        label = policy if policy == "Current" else f"{policy} {target}"
        offset_x = 12 if policy != "Weekday" else -92
        draw.text(((x + offset_x) * SCALE, (y - 11) * SCALE), label, font=font(12), fill="#222222")

    draw.line((left * SCALE, bottom * SCALE, right * SCALE, bottom * SCALE), fill="#333333", width=2 * SCALE)
    draw.line((left * SCALE, top * SCALE, left * SCALE, bottom * SCALE), fill="#333333", width=2 * SCALE)
    text_center(draw, ((left + right) / 2, 527), "Average weekly waste (bread units)", font(14, bold=True))
    text_vertical_center(image, (25, (top + bottom) / 2), "Cycle service level", font(14, bold=True))
    save(image, "figure_2_policy.png")


if __name__ == "__main__":
    validation_figure()
    policy_figure()
    print("Rendered corrected paper figures")
