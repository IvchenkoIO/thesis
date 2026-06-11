from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class BBox:
    left: float
    top: float
    right: float
    bottom: float

    def to_absolute(self, width: int, height: int) -> "BBox":
        return BBox(
            round(self.left * width),
            round(self.top * height),
            round(self.right * width),
            round(self.bottom * height),
        )

    def to_relative(self, width: int, height: int) -> "BBox":
        return BBox(
            self.left / width,
            self.top / height,
            self.right / width,
            self.bottom / height,
        )

    def to_tuple(self) -> Tuple[float, float, float, float]:
        return (self.left, self.top, self.right, self.bottom)

    @property
    def h(self) -> float:
        return max(0.0, self.bottom - self.top)

    @property
    def yc(self) -> float:
        return (self.top + self.bottom) / 2.0


def geometry_to_bbox(geometry: List[List[float]]) -> BBox:
    (l, t), (r, b) = geometry
    return BBox(left=float(l), top=float(t), right=float(r), bottom=float(b))


def bbox_to_geometry(bbox: BBox) -> List[List[float]]:
    return [[bbox.left, bbox.top], [bbox.right, bbox.bottom]]


def clamp_int(x: int, lo: int = 0, hi: int = 1000) -> int:
    return lo if x < lo else hi if x > hi else x


def bbox_to_layoutlm(b: BBox) -> List[int]:
    x0 = clamp_int(int(round(b.left * 1000)))
    y0 = clamp_int(int(round(b.top * 1000)))
    x1 = clamp_int(int(round(b.right * 1000)))
    y1 = clamp_int(int(round(b.bottom * 1000)))

    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0

    return [x0, y0, x1, y1]