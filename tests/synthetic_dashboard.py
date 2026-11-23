"""Deterministic enterprise UI fixture with tables, text and colored charts."""

import cv2
import numpy as np


def render_dashboard(dark: bool = False, seed: int = 17) -> np.ndarray:
    rng = np.random.default_rng(seed)
    bg, panel, text, muted = ((27, 30, 37), (37, 41, 49), (224, 228, 235), (132, 144, 161)) if dark else (
        (238, 241, 246), (251, 252, 253), (34, 41, 54), (103, 116, 136))
    image = np.full((1080, 1920, 3), bg, dtype=np.uint8)

    def label(value: str, xy: tuple[int, int], scale: float = 0.55, color: tuple = text) -> None:
        cv2.putText(image, value, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    cv2.rectangle(image, (0, 0), (1919, 63), (31, 48, 76), -1)
    label("STEGALIGHT   /   Enterprise Operations", (28, 40), 0.8, (235, 240, 248))
    label("Finance  |  Reports  |  Settings", (1390, 40), 0.6, (235, 240, 248))
    cv2.rectangle(image, (0, 64), (228, 1079), panel, -1)
    for i, name in enumerate(["Overview", "Transactions", "Audit logs", "Team", "Devices", "Compliance"]):
        label(name, (25, 120 + i * 62), 0.6)
    label("Operations dashboard", (260, 113), 0.9)
    label("Live financial activity / November 2026", (262, 148), 0.55, muted)
    for i, (name, value) in enumerate(zip(["Revenue", "Active users", "Approvals", "Exceptions"],
                                         ["INR 12,845,300", "4,829", "96.4%", "17"])):
        x = 260 + i * 410
        cv2.rectangle(image, (x, 175), (x + 385, 305), panel, -1)
        label(name, (x + 20, 208), 0.58, muted)
        label(value, (x + 20, 260), 0.9)
    cv2.rectangle(image, (260, 330), (1260, 630), panel, -1)
    label("Monthly transaction volume", (280, 365), 0.65)
    for y in range(410, 611, 50):
        cv2.line(image, (285, y), (1235, y), muted, 1)
    for i in range(25):
        x = 300 + i * 37
        height = int(rng.integers(35, 210))
        cv2.rectangle(image, (x, 610 - height), (x + 21, 610), (60, 129, 195), -1)
    cv2.rectangle(image, (1280, 330), (1875, 630), panel, -1)
    label("Regional allocation", (1300, 365), 0.65)
    for i, (name, color) in enumerate(zip(["Bangalore", "Mumbai", "Delhi", "Hyderabad"],
                                         [(64, 143, 172), (111, 101, 177), (44, 155, 132), (193, 135, 55)])):
        y = 405 + i * 53
        label(name, (1300, y + 18), 0.5)
        cv2.rectangle(image, (1430, y), (int(rng.integers(1630, 1840)), y + 24), color, -1)
    cv2.rectangle(image, (260, 650), (1875, 1055), panel, -1)
    label("Recent transactions", (280, 684), 0.65)
    columns = [280, 530, 860, 1130, 1390, 1650]
    for x, heading in zip(columns, ["Transaction", "Account", "Department", "Amount", "Status", "Updated"]):
        label(heading, (x, 724), 0.55, muted)
    for i in range(8):
        y = 764 + i * 37
        cv2.line(image, (280, y + 12), (1850, y + 12), bg, 1)
        values = [f"TXN-{10384 + i}", f"Enterprise client {i + 1}", ["Finance", "Sales", "Operations"][i % 3],
                  f"INR {int(rng.integers(1000, 500000)):,}", "Approved" if i % 3 else "Pending", f"12:{i * 7:02d} IST"]
        for x, value in zip(columns, values):
            label(value, (x, y), 0.47)
    return image
