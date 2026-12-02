"""Render REC predictions and paired crop comparisons in original pixels."""

from PIL import Image, ImageDraw, ImageOps


COLORS = {
    "gt": "#49e277",
    "coarse": "#55aaff",
    "crop": "#ffcf4a",
    "prediction": "#ff5f68",
}


def annotate(record, frame=None):
    original = Image.open(record["image_path"]).convert("RGB")
    if frame is None:
        frame = [0, 0, *original.size]
    image = original.crop(frame)
    draw = ImageDraw.Draw(image)
    boxes = [(record["gt_bbox"], COLORS["gt"])]
    if record.get("stage1") and record["stage1"]["candidates"]:
        boxes.append((record["stage1"]["candidates"][0]["bbox"], COLORS["coarse"]))
    boxes.extend((crop["bbox"], COLORS["crop"]) for crop in record.get("crops", []))
    if record.get("prediction"):
        boxes.append((record["prediction"], COLORS["prediction"]))
    for box, color in boxes:
        shifted = [
            box[0] - frame[0],
            box[1] - frame[1],
            box[2] - frame[0],
            box[3] - frame[1],
        ]
        draw.rectangle(shifted, outline=color, width=2)
    return image


def save_case(record, path):
    annotate(record).save(path)


def save_comparison(tight, expanded, path):
    panel_size = (640, 480)
    canvas = Image.new("RGB", (1920, 560), "#111820")
    frames = [None, tight["crops"][0]["bbox"], expanded["crops"][0]["bbox"]]
    labels = ["Full image", tight["method"], expanded["method"]]
    for index, (record, frame, label) in enumerate(
        zip([tight, tight, expanded], frames, labels, strict=True)
    ):
        image = ImageOps.contain(annotate(record, frame), panel_size)
        canvas.paste(
            image,
            (index * 640 + (640 - image.width) // 2, 40 + (480 - image.height) // 2),
        )
        draw = ImageDraw.Draw(canvas)
        coverage = record.get("crop_target_coverage", 1)
        draw.text(
            (index * 640 + 12, 12),
            f"{label} | IoU {record['iou']:.3f} | target coverage {coverage:.3f}",
            fill="white",
        )
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 530), tight["expression"], fill="white")
    canvas.save(path, quality=92)
