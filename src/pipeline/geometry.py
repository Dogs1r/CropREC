import math


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def intersection(a, b):
    return [max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]


def iou(a, b):
    overlap = area(intersection(a, b))
    return overlap / max(1e-12, area(a) + area(b) - overlap)


def union(boxes):
    return [
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    ]


def sanitize_crop_box(box, size, scale=1, minimum=64):
    axes = []
    for lo, hi, limit in zip(box[:2], box[2:], size):
        length = min(limit, max(minimum, math.ceil((hi - lo) * scale)))
        start = max(0, min(limit - length, round((lo + hi - length) / 2)))
        axes.append((start, start + length))
    return [axes[0][0], axes[1][0], axes[0][1], axes[1][1]]


def project(box, frame):
    x, y, X, Y = frame
    return [
        x + box[0] * (X - x) / 1000,
        y + box[1] * (Y - y) / 1000,
        x + box[2] * (X - x) / 1000,
        y + box[3] * (Y - y) / 1000,
    ]
