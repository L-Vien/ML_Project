"""Eight Manim scenes for Bag of Tricks for Efficient Text Classification."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from manim import (
    DOWN,
    LEFT,
    ORIGIN,
    PI,
    RIGHT,
    TAU,
    UP,
    UR,
    ArcBetweenPoints,
    Arrow,
    Circle,
    Circumscribe,
    Create,
    Dot,
    FadeIn,
    FadeOut,
    Flash,
    Group,
    GrowArrow,
    GrowFromEdge,
    ImageMobject,
    Indicate,
    LaggedStart,
    Line,
    MoveAlongPath,
    Rectangle,
    ReplacementTransform,
    RoundedRectangle,
    Scene,
    Square,
    Succession,
    SurroundingRectangle,
    Text,
    Transform,
    TransformFromCopy,
    ValueTracker,
    VGroup,
    always_redraw,
    smooth,
)

ROOT = Path(__file__).resolve().parents[1]
SCENE_CUES = json.loads((ROOT / "assets" / "cues.json").read_text(encoding="utf-8"))
BG = "#0F0F0F"
WHITE = "#ECECEC"
MUTED = "#D3DAE0"
DIM = "#5A626A"
BLUE = "#58C4DD"
YELLOW = "#F4D35E"
GREEN = "#83C167"
RED = "#FC6255"
ORANGE = "#F5A66C"
TEXT_FONT = "STIX Two Text"  # TeX-compatible serif; supports Vietnamese diacritics
FORMULA_HEIGHT = 0.88  # scene units for font_size=38


def txt(s, size=30, color=WHITE, width=None):
    m = Text(s, font=TEXT_FONT, font_size=size * (1.25 if color == MUTED else 1.08), color=color)
    if width and m.width > width:
        m.scale_to_fit_width(width)
    return m


FORMULAS = {
    r"(1,1,1,1,1)": "word_counts.png",
    r"W\in\mathbb{R}^{k\times V}": "weights.png",
    r"W\in\mathbb{R}^{312{.}116\times297{.}141}": "yfcc_dimensions.png",
    r"W\approx BA": "factorization.png",
    r"z=\frac{1}{5}\sum_{i=1}^{5}v_i=(2,2,2)": "mean_vector.png",
    r"p_i=\frac{e^{(Bz)_i}}{\sum_j e^{(Bz)_j}}": "softmax.png",
    r"\hat y=\operatorname{softmax}(BAx)": "prediction.png",
    r"\Rightarrow": "implies.png",
    r"312{.}116\times50=15{.}605{.}800": "flat_cost.png",
    r"P(y)=\prod_{i\in\mathrm{path}(y)}q_i": "path_probability.png",
}


def formula(s, size=38, width=None):
    """Use the pre-rendered STIX Two Math version of each LaTeX expression."""
    asset = ROOT / "assets" / "formulas" / FORMULAS[s]
    m = ImageMobject(str(asset))
    m.scale_to_fit_height(size / 38 * FORMULA_HEIGHT)
    if width and m.width > width:
        m.scale_to_fit_width(width)
    return m


def card(s, color=BLUE, w=2.4, h=0.75, size=27):
    r = RoundedRectangle(
        corner_radius=0.13,
        width=w,
        height=h,
        stroke_color=color,
        stroke_width=2.3,
        fill_color=color,
        fill_opacity=0.075,
    )
    return VGroup(r, txt(s, size, color, w - 0.2).move_to(r))


def arrow(a, b, color=YELLOW):
    return Arrow(a, b, buff=0.10, color=color, stroke_width=3, max_tip_length_to_length_ratio=0.15)


def numeric_strip(values, x, y):
    palette = (BLUE, YELLOW, GREEN)
    cells = VGroup(
        *[
            Square(
                side_length=0.25,
                stroke_color=palette[i],
                stroke_width=1.4,
                fill_color=palette[i],
                fill_opacity=0.10 + 0.23 * value,
            )
            for i, value in enumerate(values)
        ]
    ).arrange(DOWN, buff=0.035)
    return cells.move_to(np.array([x, y, 0]))


class Story(Scene):
    def setup(self):
        self.camera.background_color = BG
        self.scene_cues = SCENE_CUES[type(self).__name__]
        self.target = self.scene_cues["duration"]
        self.elapsed = 0

    def act(self, *animations, seconds=1):
        # Cairo samples animations on [0, duration). Round to the frame grid.
        fps = self.camera.frame_rate
        frames = max(1, round(seconds * fps))
        self.play(*animations, run_time=(frames - 1e-6) / fps, rate_func=smooth)
        self.elapsed += frames / fps

    def wait_until(self, seconds):
        # Static waits use floor(duration * fps), unlike animated frames.
        fps = self.camera.frame_rate
        frames = round((seconds - self.elapsed) * fps)
        if frames > 0:
            self.wait((frames + 1e-6) / fps, frozen_frame=True)
            self.elapsed += frames / fps

    def cue(self, index, edge="start", offset=0):
        target = self.scene_cues["sentences"][index][edge] + offset
        if self.elapsed > target + 0.25:
            raise RuntimeError(
                f"{type(self).__name__}: visual beat {index} is {self.elapsed - target:.2f}s late"
            )
        self.wait_until(target)

    def finish(self):
        if self.elapsed > self.target + 0.25:
            raise RuntimeError(
                f"{type(self).__name__} exceeds audio by {self.elapsed - self.target:.2f}s"
            )
        self.wait_until(self.target)

    def question(self, s):
        q = VGroup(txt("?", 45, RED), txt(s, 29, WHITE, 11.4)).arrange(RIGHT, buff=0.26)
        q.move_to(UP * 1.62)
        self.act(FadeIn(q, shift=UP * 0.12), seconds=0.6)
        pause_start, pause_end = self.scene_cues["pause"]
        if self.elapsed > pause_start + 0.2:
            raise RuntimeError(
                f"Question animation missed the audio pause in {type(self).__name__}"
            )
        self.wait_until(pause_start)
        variant = int(type(self).__name__[5]) % 3
        if variant == 0:
            marker = Circle(radius=0.31, stroke_color=RED, stroke_width=2.3).move_to(UP * 0.82)
            self.add(marker)
            self.act(
                marker.animate.scale(1.35).set_stroke(opacity=0.12), seconds=pause_end - pause_start
            )
        elif variant == 1:
            marker = Line(
                LEFT * 1.8 + UP * 0.85, LEFT * 1.79 + UP * 0.85, stroke_color=YELLOW, stroke_width=5
            )
            self.add(marker)
            self.act(
                Transform(
                    marker,
                    Line(
                        LEFT * 1.8 + UP * 0.85,
                        RIGHT * 1.8 + UP * 0.85,
                        stroke_color=YELLOW,
                        stroke_width=5,
                    ),
                ),
                seconds=pause_end - pause_start,
            )
        else:
            marker = VGroup(
                *[
                    Dot(LEFT * 0.65 + RIGHT * 0.65 * i + UP * 0.85, radius=0.10, color=RED)
                    for i in range(3)
                ]
            )
            self.add(marker)
            self.act(
                *[dot.animate.set_color(YELLOW).shift(UP * 0.16) for dot in marker],
                seconds=pause_end - pause_start,
            )
        self.act(FadeOut(marker), seconds=0.15)
        return q


class Scene0_Hook(Story):
    def construct(self):
        a = card("Phim này hay, không dở", BLUE, 7.3, 0.94, 32).move_to(UP * 0.28)
        b = card("Phim này dở, không hay", BLUE, 7.3, 0.94, 32).move_to(DOWN * 0.92)
        self.act(FadeIn(a, shift=LEFT * 0.25), FadeIn(b, shift=RIGHT * 0.25), seconds=1.0)
        ratings = VGroup(
            *[
                VGroup(*[Dot(radius=0.075, color=YELLOW if i < good else DIM) for i in range(5)])
                .arrange(RIGHT, buff=0.055)
                .next_to(item, RIGHT, buff=0.22)
                for item, good in [(a, 5), (b, 1)]
            ]
        )
        self.cue(1)
        q = self.question("Câu nào là khen, câu nào là chê?")
        self.act(
            FadeOut(q),
            a.animate.set_color(GREEN),
            b.animate.set_color(RED),
            FadeIn(ratings),
            seconds=0.8,
        )
        labels = VGroup(
            txt("KHEN", 24, GREEN).next_to(a, LEFT, buff=0.25),
            txt("CHÊ", 24, RED).next_to(b, LEFT, buff=0.25),
        )
        self.act(FadeIn(labels), seconds=0.5)
        self.cue(3)
        self.act(
            FadeOut(labels),
            FadeOut(ratings),
            a.animate.scale(0.71).move_to(LEFT * 3.10 + UP * 1.45),
            b.animate.scale(0.71).move_to(RIGHT * 3.10 + UP * 1.45),
            seconds=0.85,
        )
        self.cue(4)
        words_a = ["phim", "này", "hay", "không", "dở"]
        words_b = ["phim", "này", "dở", "không", "hay"]
        bag1 = VGroup(
            *[card(w, BLUE, 0.95 if w != "không" else 1.23, 0.70, 21) for w in words_a]
        ).arrange(RIGHT, buff=0.09)
        bag2 = VGroup(
            *[card(w, BLUE, 0.95 if w != "không" else 1.23, 0.70, 21) for w in words_b]
        ).arrange(RIGHT, buff=0.09)
        bag1.move_to(LEFT * 3.10 + DOWN * 0.35)
        bag2.move_to(RIGHT * 3.10 + DOWN * 0.35)
        sacks = VGroup(
            *[
                RoundedRectangle(
                    width=5.8,
                    height=1.08,
                    corner_radius=0.18,
                    stroke_color=BLUE,
                    stroke_width=1.6,
                    fill_opacity=0,
                ).move_to(x + DOWN * 0.35)
                for x in (LEFT * 3.10, RIGHT * 3.10)
            ]
        )
        self.act(Create(sacks), TransformFromCopy(a, bag1), TransformFromCopy(b, bag2), seconds=1.2)
        target_b = bag1.copy().move_to(bag2.get_center())
        self.act(
            bag2[2].animate.move_to(target_b[4].get_center()),
            bag2[4].animate.move_to(target_b[2].get_center()),
            seconds=0.8,
        )
        self.act(
            Indicate(sacks[0], color=YELLOW, scale_factor=1.03),
            Indicate(sacks[1], color=YELLOW, scale_factor=1.03),
            seconds=0.5,
        )
        self.cue(5)
        counts = Group(
            formula(r"(1,1,1,1,1)", 38).move_to(LEFT * 3.10 + DOWN * 1.42),
            formula(r"(1,1,1,1,1)", 38).move_to(RIGHT * 3.10 + DOWN * 1.42),
        )
        self.act(
            FadeIn(counts[0], shift=DOWN * 0.18), FadeIn(counts[1], shift=DOWN * 0.18), seconds=0.65
        )
        self.cue(6)
        self.act(
            counts[0].animate.move_to(DOWN * 1.42),
            counts[1].animate.move_to(DOWN * 1.42).set_opacity(0.35),
            seconds=0.75,
        )
        paradox = txt("Cùng một vector", 31, YELLOW).move_to(DOWN * 2.18)
        final = txt("Làm sao máy phân biệt?", 33, RED).move_to(DOWN * 2.83)
        self.act(FadeIn(paradox), seconds=0.4)
        self.cue(7)
        self.act(FadeIn(final, shift=UP * 0.15), seconds=0.6)
        self.cue(9)
        paper = VGroup(
            txt("Bag of Tricks", 68, WHITE),
            txt("for Efficient Text Classification", 51, WHITE, 12.4),
        ).arrange(DOWN, buff=0.28)
        self.act(
            FadeOut(a),
            FadeOut(b),
            FadeOut(bag1),
            FadeOut(bag2),
            FadeOut(sacks),
            FadeOut(counts),
            FadeOut(paradox),
            FadeOut(final),
            FadeIn(paper, shift=UP * 0.10),
            seconds=0.85,
        )
        self.act(paper.animate.scale(1.055), seconds=4.4)
        self.finish()


class Scene1_Problem(Story):
    def construct(self):
        scale = txt("312.116 nhãn · 543.424 mẫu kiểm thử", 32, BLUE).move_to(UP * 0.1)
        self.act(FadeIn(scale), seconds=0.8)
        self.cue(2)
        q = self.question("312.116 nhãn: kiểm thử 543.424 mẫu mất bao lâu?")
        self.act(FadeOut(q), FadeOut(scale), seconds=0.4)
        left_center = LEFT * 3.4 + UP * 0.35
        right_center = RIGHT * 3.4 + UP * 0.35
        left_dial = Circle(radius=1.10, stroke_color=RED, stroke_width=3).move_to(left_center)
        right_dial = Circle(radius=1.10, stroke_color=GREEN, stroke_width=3).move_to(right_center)
        tag_time = ValueTracker(0)
        fast_time = ValueTracker(0)
        tag_hand = always_redraw(
            lambda: Line(
                left_center,
                left_center
                + np.array([math.sin(tag_time.get_value()), math.cos(tag_time.get_value()), 0])
                * 0.88,
                color=RED,
                stroke_width=5,
            )
        )
        fast_hand = always_redraw(
            lambda: Line(
                right_center,
                right_center
                + np.array([math.sin(fast_time.get_value()), math.cos(fast_time.get_value()), 0])
                * 0.88,
                color=GREEN,
                stroke_width=5,
            )
        )
        slow_label = (
            VGroup(txt("Tagspace · h=200", 26, RED), txt("15:00:00", 36, WHITE))
            .arrange(DOWN, buff=0.12)
            .move_to(left_center + DOWN * 1.70)
        )
        fast_label = (
            VGroup(txt("fastText · h=200 + bigram", 25, GREEN), txt("00:01:37", 36, WHITE))
            .arrange(DOWN, buff=0.12)
            .move_to(right_center + DOWN * 1.70)
        )
        self.act(Create(left_dial), FadeIn(slow_label), seconds=0.7)
        self.add(tag_hand)
        self.cue(4)
        self.add(fast_hand)
        self.act(
            Create(right_dial), FadeIn(fast_label), fast_time.animate.set_value(TAU), seconds=0.95
        )
        done = txt("✓", 40, GREEN).next_to(right_dial, UR, buff=0.04)
        self.act(FadeIn(done, scale=0.65), tag_time.animate.set_value(8 * TAU), seconds=0.75)
        ratio = txt("≈ 557×", 72, YELLOW).move_to(UP * 0.25)
        detail = txt("Tỉ lệ thời gian kiểm thử", 25, MUTED).move_to(DOWN * 2.55)
        self.cue(5)
        self.act(FadeIn(ratio, scale=0.75), FadeIn(detail), seconds=0.55)
        self.cue(6)
        self.act(
            FadeOut(left_dial),
            FadeOut(right_dial),
            FadeOut(tag_hand),
            FadeOut(fast_hand),
            FadeOut(slow_label),
            FadeOut(fast_label),
            FadeOut(ratio),
            FadeOut(detail),
            FadeOut(done),
            seconds=0.45,
        )
        figures = VGroup(
            *[
                VGroup(txt(value, 54, color), txt(label, 24, MUTED)).arrange(DOWN, buff=0.30)
                for value, label, color in [
                    ("35,6%", "Tagspace · Prec@1", RED),
                    ("46,1%", "fastText · Prec@1", GREEN),
                ]
            ]
        )
        figures.arrange(RIGHT, buff=2.1).move_to(UP * 0.48)
        self.act(FadeIn(figures, lag_ratio=0.15), seconds=0.8)
        self.cue(7)
        foot = txt("YFCC100M · h = 200 · fastText có thêm bigram", 23, MUTED, 10.9).move_to(
            DOWN * 1.45
        )
        self.act(FadeIn(foot), figures.animate.scale(1.07), seconds=0.7)
        self.finish()


class Scene2_Baselines(Story):
    def construct(self):
        example = txt("Phim này hay, không dở", 32, BLUE).move_to(UP * 2.75)
        left = txt("TÚI TỪ → TUYẾN TÍNH", 25, BLUE).move_to(LEFT * 3.35 + UP * 1.85)
        right = txt("MẠNG SÂU", 25, ORANGE).move_to(RIGHT * 3.35 + UP * 1.85)
        divide = Line(UP * 2.2, DOWN * 2.2, stroke_width=1, color=DIM)
        self.act(FadeIn(example), FadeIn(left), FadeIn(right), Create(divide), seconds=0.8)
        x = card("x", BLUE, 0.9, 0.72, 32).move_to(LEFT * 5.4 + UP * 0.62)
        rows = (
            VGroup(
                *[
                    VGroup(
                        *[
                            Square(
                                side_length=0.22,
                                stroke_color=DIM,
                                stroke_width=1,
                                fill_color=YELLOW,
                                fill_opacity=0.5 if i < 3 else 0.12,
                            )
                            for _ in range(10)
                        ]
                    ).arrange(RIGHT, buff=0.03)
                    for i in range(6)
                ]
            )
            .arrange(DOWN, buff=0.035)
            .move_to(LEFT * 2.75 + UP * 0.62)
        )
        w = formula(r"W\in\mathbb{R}^{k\times V}", 38).next_to(rows, DOWN, buff=0.25)
        input_link = arrow(x.get_right(), rows.get_left())
        self.act(FadeIn(x), GrowArrow(input_link), FadeIn(rows), FadeIn(w), seconds=1.5)
        rare = txt("Nhãn hiếm: ít ví dụ", 25, RED).next_to(w, DOWN, buff=0.28)
        self.cue(1)
        self.act(rows[-1].animate.set_color(RED), FadeIn(rare), seconds=0.8)
        self.cue(2)
        layers = (
            VGroup(
                *[
                    VGroup(*[Dot(radius=0.11, color=ORANGE) for _ in range(3)]).arrange(
                        DOWN, buff=0.34
                    )
                    for _ in range(5)
                ]
            )
            .arrange(RIGHT, buff=0.64)
            .move_to(RIGHT * 3.32 + UP * 0.35)
        )
        links = VGroup(
            *[
                Line(a.get_center(), b.get_center(), color=DIM, stroke_width=1.5)
                for column in range(4)
                for a in layers[column]
                for b in layers[column + 1]
            ]
        )
        self.act(Create(links), FadeIn(layers, lag_ratio=0.12), seconds=1.0)
        self.act(
            LaggedStart(
                *[Indicate(column, color=ORANGE, scale_factor=1.12) for column in layers],
                lag_ratio=0.7,
            ),
            seconds=0.8,
        )
        timer = txt("nhiều tầng · hàng giờ / epoch", 24, ORANGE).move_to(RIGHT * 3.35 + DOWN * 1.48)
        self.act(FadeIn(timer), seconds=0.6)
        self.cue(4)
        q = txt("Ma trận W lớn cỡ nào?", 31, RED).move_to(DOWN * 2.55)
        self.act(FadeIn(q, shift=UP * 0.13), seconds=0.7)
        self.cue(5)
        bridge = txt("fastText", 64, YELLOW).move_to(ORIGIN)
        self.act(
            FadeOut(example),
            FadeOut(left),
            FadeOut(right),
            FadeOut(divide),
            FadeOut(x),
            FadeOut(input_link),
            FadeOut(rows),
            FadeOut(w),
            FadeOut(rare),
            FadeOut(layers),
            FadeOut(links),
            FadeOut(timer),
            FadeOut(q),
            FadeIn(bridge, scale=0.85),
            seconds=0.85,
        )
        self.finish()


class Scene3_RankConstraint(Story):
    def construct(self):
        dataset = txt("YFCC100M · dự đoán thẻ", 42, YELLOW).move_to(UP * 2.12)
        vocab_box = RoundedRectangle(
            width=4.3,
            height=1.43,
            corner_radius=0.16,
            stroke_color=BLUE,
            fill_color=BLUE,
            fill_opacity=0.08,
        )
        vocab = VGroup(
            vocab_box,
            txt("BỘ TỪ VỰNG", 23, BLUE).move_to(UP * 0.33),
            txt("297.141 từ", 43, BLUE).move_to(DOWN * 0.27),
        ).move_to(LEFT * 2.55 + UP * 0.25)
        tags_box = RoundedRectangle(
            width=4.3,
            height=1.43,
            corner_radius=0.16,
            stroke_color=YELLOW,
            fill_color=YELLOW,
            fill_opacity=0.08,
        )
        tags = VGroup(
            tags_box,
            txt("NHÃN THẺ", 23, YELLOW).move_to(UP * 0.33),
            txt("312.116 nhãn", 43, YELLOW).move_to(DOWN * 0.27),
        ).move_to(RIGHT * 2.55 + UP * 0.25)
        source = txt("Joulin et al. (2017), mục 3.2 · số liệu YFCC100M", 23, MUTED, 11.2).move_to(
            DOWN * 1.7
        )
        self.act(FadeIn(dataset), FadeIn(source), seconds=0.75)
        self.cue(1)
        self.act(FadeIn(vocab, shift=LEFT * 0.18), FadeIn(tags, shift=RIGHT * 0.18), seconds=0.9)
        self.cue(2)
        grid = VGroup(
            *[
                VGroup(
                    *[
                        Square(
                            side_length=0.20,
                            stroke_color=RED,
                            stroke_width=0.8,
                            fill_color=RED,
                            fill_opacity=0.12,
                        )
                        for _ in range(12)
                    ]
                ).arrange(RIGHT, buff=0.02)
                for _ in range(8)
            ]
        )
        grid.arrange(DOWN, buff=0.02).move_to(LEFT * 3.7 + UP * 0.28)
        w = formula(r"W\in\mathbb{R}^{312{.}116\times297{.}141}", 52, 7.4).move_to(
            RIGHT * 2.1 + UP * 0.9
        )
        product = txt("312.116 × 297.141 = 92.742.460.356 ô", 26, RED, 7.8).move_to(
            RIGHT * 2.1 + DOWN * 0.25
        )
        count = txt("float32 · 4 byte / ô ≈ 371 GB", 29, RED, 7.8).move_to(
            RIGHT * 2.1 + DOWN * 1.02
        )
        caption = txt("Ma trận đầy đủ giả định", 23, MUTED).next_to(grid, DOWN, buff=0.27)
        big_bar = Rectangle(
            width=12.0, height=0.29, stroke_width=0, fill_color=RED, fill_opacity=0.9
        ).move_to(DOWN * 2.02)
        self.act(
            FadeOut(dataset),
            FadeOut(vocab),
            FadeOut(tags),
            FadeIn(grid),
            FadeIn(w),
            FadeIn(product),
            FadeIn(count),
            FadeIn(caption),
            source.animate.move_to(DOWN * 2.85),
            GrowFromEdge(big_bar, LEFT),
            seconds=1.3,
        )
        self.cue(3)
        self.act(Indicate(product, color=RED), seconds=0.55)
        self.cue(4)
        self.act(Indicate(count, color=YELLOW), seconds=0.55)
        self.cue(5)
        setup = txt("Ví dụ unigram · Mỗi từ có 50 chiều", 36, YELLOW, 12).move_to(UP * 2.58)
        scope = txt(
            "Chỉ tính A và B ở dạng float32 · Chưa tính các ngăn băm bigram", 23, MUTED, 12.5
        ).move_to(DOWN * 3.14)
        self.act(FadeOut(source), FadeIn(setup), seconds=0.7)
        self.cue(6)
        b_cells = VGroup(
            *[
                VGroup(
                    *[
                        Square(
                            side_length=0.29,
                            stroke_color=BLUE,
                            stroke_width=1,
                            fill_color=BLUE,
                            fill_opacity=0.26,
                        )
                        for _ in range(2)
                    ]
                ).arrange(RIGHT, buff=0.04)
                for _ in range(8)
            ]
        )
        b_cells.arrange(DOWN, buff=0.04).move_to(LEFT * 2.35 + UP * 0.35)
        a_cells = VGroup(
            *[
                VGroup(
                    *[
                        Square(
                            side_length=0.29,
                            stroke_color=YELLOW,
                            stroke_width=1,
                            fill_color=YELLOW,
                            fill_opacity=0.26,
                        )
                        for _ in range(8)
                    ]
                ).arrange(RIGHT, buff=0.04)
                for _ in range(2)
            ]
        )
        a_cells.arrange(DOWN, buff=0.04).move_to(RIGHT * 2.15 + UP * 0.35)
        factor = formula(r"W\approx BA", 45).move_to(UP * 2.69)
        b_label = txt("B · 312.116 × 50", 26, BLUE).next_to(b_cells, DOWN, buff=0.3)
        a_label = txt("A · 50 × 297.141", 26, YELLOW).next_to(a_cells, DOWN, buff=0.3)
        self.act(
            FadeOut(w),
            FadeOut(product),
            FadeOut(count),
            FadeOut(caption),
            FadeOut(setup),
            FadeIn(scope),
            Transform(grid, b_cells),
            FadeIn(a_cells),
            FadeIn(factor),
            FadeIn(b_label),
            FadeIn(a_label),
            seconds=1.25,
        )
        self.cue(7)
        arithmetic = txt("50 × (297.141 + 312.116) = 30.462.850 tham số", 30, WHITE, 12.2).move_to(
            UP * 2.57
        )
        self.act(
            FadeOut(factor),
            FadeIn(arithmetic),
            Indicate(grid, color=BLUE),
            Indicate(a_cells, color=YELLOW),
            seconds=0.6,
        )
        self.cue(8)
        dense = 312_116 * 297_141
        compact = 50 * (297_141 + 312_116)
        progress = ValueTracker(0)

        def fraction():
            return (compact / dense) ** progress.get_value()

        def amount():
            mb = dense * fraction() * 4 / 1e6
            label = f"{mb / 1000:.0f} GB" if mb >= 1000 else f"{mb:.0f} MB"
            return txt(label, 54, GREEN).move_to(RIGHT * 3.12 + UP * 0.32)

        self.act(
            FadeOut(grid),
            FadeOut(a_cells),
            FadeOut(b_label),
            FadeOut(a_label),
            big_bar.animate.move_to(DOWN * 0.78),
            seconds=0.55,
        )
        start = txt("371 GB", 54, RED).move_to(LEFT * 3.12 + UP * 0.32)
        change = Arrow(LEFT * 0.9 + UP * 0.32, RIGHT * 0.9 + UP * 0.32, color=WHITE, buff=0)
        memory = always_redraw(amount)
        anchor = big_bar.get_left().copy()
        big_bar.add_updater(
            lambda bar: bar.stretch_to_fit_width(12 * fraction(), about_point=anchor)
        )
        self.add(memory)
        self.act(FadeIn(start), GrowArrow(change), seconds=0.38)
        self.act(progress.animate.set_value(1), seconds=1.22)
        big_bar.clear_updaters()
        memory.clear_updaters()
        ratio = txt("Số tham số giảm ≈ 3.044 lần", 42, YELLOW).move_to(DOWN * 1.62)
        self.act(
            FadeOut(big_bar),
            FadeIn(ratio, scale=0.85),
            Indicate(memory, color=GREEN, scale_factor=1.07),
            seconds=0.68,
        )
        note = txt("Một bảng A dùng chung", 24, GREEN).move_to(UP * 1.12)
        self.cue(9)
        common = card("nhãn phổ biến", GREEN, 2.4, 0.55, 21).move_to(RIGHT * 5.0 + DOWN * 0.55)
        rare = card("nhãn hiếm", RED, 2.4, 0.55, 21).move_to(RIGHT * 5.0 + DOWN * 1.3)
        shared = VGroup(
            arrow(a_cells.get_right(), common.get_left(), GREEN),
            arrow(a_cells.get_right(), rare.get_left(), RED),
        )
        self.act(
            FadeOut(start),
            FadeOut(change),
            FadeOut(scope),
            FadeOut(arithmetic),
            FadeOut(memory),
            FadeOut(ratio),
            FadeIn(grid),
            FadeIn(a_cells),
            FadeIn(factor),
            FadeIn(b_label),
            FadeIn(a_label),
            FadeIn(note),
            FadeIn(common),
            FadeIn(rare),
            *[GrowArrow(x) for x in shared],
            seconds=1.1,
        )
        self.cue(10)
        self.act(
            FadeOut(grid),
            FadeOut(a_cells),
            FadeOut(factor),
            FadeOut(b_label),
            FadeOut(a_label),
            FadeOut(note),
            FadeOut(common),
            FadeOut(rare),
            FadeOut(shared),
            seconds=0.65,
        )
        sentence = card("Phim này hay, không dở", BLUE, 8.9, 0.79, 33).move_to(UP * 2.01)
        tokens = (
            VGroup(
                *[
                    card(word, BLUE, 1.42 if word != "không" else 1.76, 0.66, 27)
                    for word in ["phim", "này", "hay", "không", "dở"]
                ]
            )
            .arrange(RIGHT, buff=0.25)
            .move_to(UP * 0.94)
        )
        vectors = [(1, 2, 3), (2, 1, 3), (3, 3, 0), (1, 2, 2), (3, 2, 2)]
        strips = VGroup(
            *[
                numeric_strip(vector, tokens[i].get_x(), -0.38).scale(1.13)
                for i, vector in enumerate(vectors)
            ]
        )
        vector_labels = VGroup(
            *[
                txt("(" + ",".join(map(str, v)) + ")", 24, WHITE).move_to(
                    np.array([tokens[i].get_x(), 0.32, 0])
                )
                for i, v in enumerate(vectors)
            ]
        )
        average = numeric_strip((2, 2, 2), 0, -1.60).scale(1.12)
        avg_label = txt("vector trung bình", 27, GREEN).next_to(average, RIGHT, buff=0.35)
        lookup_title = txt("A · Bảng tra từ", 34, YELLOW).move_to(UP * 3.15)
        self.act(FadeIn(sentence), FadeIn(lookup_title), seconds=0.5)
        self.act(TransformFromCopy(sentence, tokens), seconds=0.8)
        self.cue(11)
        self.act(
            LaggedStart(
                *[TransformFromCopy(token, strip) for token, strip in zip(tokens, strips)],
                lag_ratio=0.20,
            ),
            FadeIn(vector_labels),
            seconds=1.55,
        )
        self.cue(12)
        row = txt("(1 + 2 + 3 + 1 + 3) / 5 = 2", 33, BLUE).move_to(DOWN * 2.78)
        self.act(*[Indicate(strip[0], color=BLUE) for strip in strips], FadeIn(row), seconds=0.85)
        self.act(TransformFromCopy(strips, average), FadeIn(avg_label), seconds=0.95)
        numeric = formula(r"z=\frac{1}{5}\sum_{i=1}^{5}v_i=(2,2,2)", 58, 10.7).move_to(DOWN * 2.96)
        self.act(FadeOut(row), FadeIn(numeric), seconds=0.55)
        self.cue(13)
        self.act(
            FadeOut(tokens),
            FadeOut(strips),
            FadeOut(vector_labels),
            FadeOut(avg_label),
            FadeOut(numeric),
            FadeOut(lookup_title),
            average.animate.move_to(LEFT * 4.3 + UP * 0.08),
            seconds=0.6,
        )
        score_title = txt("B · Bảng chấm điểm nhãn", 34, YELLOW).move_to(UP * 3.15)
        b_block = card("B", YELLOW, 1.1, 1.0, 35).move_to(LEFT * 1.75 + UP * 0.08)
        softmax = card("softmax", ORANGE, 2.2, 0.8, 28).move_to(RIGHT * 1.03 + UP * 0.08)
        result = VGroup(txt("KHEN", 23, GREEN), txt("CHÊ", 23, RED))
        result.arrange(DOWN, buff=0.5).move_to(RIGHT * 4.15 + UP * 0.08)
        outputs = VGroup(
            *[
                Rectangle(
                    width=1.05, height=0.16, stroke_width=0, fill_color=c, fill_opacity=0.85
                ).next_to(t, RIGHT, buff=0.18)
                for t, c in zip(result, (GREEN, RED))
            ]
        )
        links = VGroup(
            arrow(average.get_right(), b_block.get_left()),
            arrow(b_block.get_right(), softmax.get_left()),
            arrow(softmax.get_right(), result.get_left()),
        )
        self.act(
            FadeIn(score_title),
            FadeIn(b_block),
            FadeIn(softmax),
            FadeIn(result),
            FadeIn(outputs),
            *[GrowArrow(link) for link in links],
            seconds=1.4,
        )
        math2 = formula(r"p_i=\frac{e^{(Bz)_i}}{\sum_j e^{(Bz)_j}}", 60, 10.4).move_to(DOWN * 1.40)
        illustrative = txt(
            "Xác suất minh họa · hai câu cùng túi từ cho cùng đầu ra", 22, MUTED, 11.0
        ).move_to(DOWN * 2.58)
        self.act(FadeIn(math2), FadeIn(illustrative), seconds=0.7)
        self.cue(14)
        cbow = txt("CBOW · Từ ở giữa → nhãn", 30, YELLOW).move_to(DOWN * 1.43)
        self.act(FadeOut(math2), FadeIn(cbow), seconds=0.55)
        self.cue(15)
        self.act(
            FadeOut(sentence),
            FadeOut(average),
            FadeOut(b_block),
            FadeOut(softmax),
            FadeOut(result),
            FadeOut(outputs),
            FadeOut(links),
            FadeOut(cbow),
            FadeOut(illustrative),
            FadeOut(score_title),
            seconds=0.55,
        )
        flow = VGroup(
            card("túi từ x", BLUE, 1.7, 0.8, 23),
            card("A: tra từ", YELLOW, 2.0, 0.8, 23),
            card("trung bình", GREEN, 2.2, 0.8, 23),
            card("B: chấm nhãn", YELLOW, 2.5, 0.8, 22),
            card("softmax", ORANGE, 1.8, 0.8, 24),
            card("nhãn", GREEN, 1.3, 0.8, 24),
        )
        flow.arrange(RIGHT, buff=0.34).move_to(UP * 0.76)
        for node in flow:
            node[0].stretch(1.16, 1)
            node[1].scale(1.07)
        flow_example = txt("Phim này hay, không dở", 36, BLUE).move_to(UP * 2.30)
        flow_links = VGroup(
            *[
                Arrow(
                    flow[i].get_right(),
                    flow[i + 1].get_left(),
                    buff=0.04,
                    color=YELLOW,
                    stroke_width=2.5,
                    max_tip_length_to_length_ratio=0.18,
                )
                for i in range(len(flow) - 1)
            ]
        )
        self.act(
            LaggedStart(*[FadeIn(item, shift=RIGHT * 0.12) for item in flow], lag_ratio=0.25),
            FadeIn(flow_example),
            *[GrowArrow(link) for link in flow_links],
            seconds=1.3,
        )
        self.act(Succession(*[Indicate(node, scale_factor=1.09) for node in flow]), seconds=5.2)
        self.cue(16)
        equation = formula(r"\hat y=\operatorname{softmax}(BAx)", 55, 9.8).move_to(DOWN * 1.32)
        normalized = txt("x đã chuẩn hóa · Ax là vector trung bình", 25, MUTED).move_to(DOWN * 2.68)
        self.act(FadeIn(equation), FadeIn(normalized), seconds=0.55)
        self.cue(17)
        signal = Dot(flow[0].get_bottom() + DOWN * 0.16, radius=0.105, color=BLUE)
        self.add(signal)
        self.act(
            Succession(
                *[
                    MoveAlongPath(
                        signal,
                        Line(
                            flow[i].get_bottom() + DOWN * 0.16,
                            flow[i + 1].get_bottom() + DOWN * 0.16,
                        ),
                    )
                    for i in range(len(flow) - 1)
                ]
            ),
            seconds=1.6,
        )
        self.cue(18)
        self.act(
            FadeOut(flow_example),
            FadeOut(normalized),
            FadeOut(flow),
            FadeOut(flow_links),
            FadeOut(equation),
            FadeOut(signal),
            seconds=0.55,
        )
        same = (
            Group(
                card("cùng túi từ x", BLUE, 3.3, 0.9, 28),
                formula(r"\Rightarrow", 45),
                card("cùng BAx", YELLOW, 3.3, 0.9, 28),
                formula(r"\Rightarrow", 45),
                card("cùng dự đoán", RED, 3.3, 0.9, 28),
            )
            .arrange(RIGHT, buff=0.2)
            .move_to(UP * 0.25)
        )
        theorem = txt(
            "Với đầu vào chỉ là túi từ, hai câu không thể được phân biệt.", 29, RED, 11.3
        ).move_to(DOWN * 1.2)
        self.act(FadeIn(same, lag_ratio=0.13), seconds=1.1)
        self.cue(19)
        self.act(FadeIn(theorem), seconds=0.7)
        self.finish()


class Scene4_HierarchicalSoftmax(Story):
    def construct(self):
        q = self.question("Chọn 1 trong 312.116 nhãn tốn bao nhiêu phép tính?")
        self.cue(1)
        self.act(FadeOut(q), seconds=0.4)
        dots = VGroup(
            *[
                Dot(radius=0.035, color=RED).move_to(
                    np.array([-2.9 + (i % 20) * 0.30, 1.55 - (i // 20) * 0.24, 0])
                )
                for i in range(160)
            ]
        )
        flat = formula(r"312{.}116\times50=15{.}605{.}800", 50, 11.4).move_to(DOWN * 0.95)
        caption = txt("Softmax phẳng · quét mọi nhãn", 27, MUTED).move_to(DOWN * 1.9)
        flat_cost = txt("O(Kh)", 36, RED).move_to(UP * 2.45)
        self.act(
            FadeIn(dots, lag_ratio=0.01),
            FadeIn(flat),
            FadeIn(caption),
            FadeIn(flat_cost),
            seconds=1.2,
        )
        self.cue(2)
        self.act(FadeOut(dots), FadeOut(flat), FadeOut(caption), FadeOut(flat_cost), seconds=0.45)
        merge = (
            VGroup(
                card("4", BLUE, 0.75, 0.65, 29),
                card("+", MUTED, 0.55, 0.65, 29),
                card("6", BLUE, 0.75, 0.65, 29),
                card("→", YELLOW, 0.7, 0.65, 29),
                card("10", GREEN, 0.9, 0.65, 29),
            )
            .arrange(RIGHT, buff=0.2)
            .move_to(UP * 0.9)
        )
        merge_note = txt("Huffman · ghép hai nút có tần suất thấp nhất", 25, MUTED).move_to(
            DOWN * 0.15
        )
        merge.scale(1.4).shift(UP * 0.25)
        merge_note.shift(DOWN * 0.28)
        self.act(FadeIn(merge, lag_ratio=0.12), FadeIn(merge_note), seconds=0.9)
        self.cue(3)
        self.act(Indicate(merge[-1], color=GREEN), seconds=0.5)
        next_merge = (
            VGroup(
                card("10", BLUE, 0.85, 0.65, 29),
                card("+", MUTED, 0.55, 0.65, 29),
                card("10", BLUE, 0.85, 0.65, 29),
                card("→", YELLOW, 0.7, 0.65, 29),
                card("20", GREEN, 0.9, 0.65, 29),
            )
            .arrange(RIGHT, buff=0.2)
            .move_to(UP * 0.9)
        )
        next_merge.scale(1.4).move_to(merge)
        self.act(ReplacementTransform(merge, next_merge), seconds=0.65)
        self.cue(4)
        self.act(FadeOut(next_merge), FadeOut(merge_note), seconds=0.35)
        xy = [
            (0, 1.55),
            (-3.6, 0.75),
            (1.1, 0.78),
            (-2.3, 0.02),
            (2.1, 0.02),
            (-1.0, -0.72),
            (2.9, -0.78),
            (0.6, -1.50),
            (3.5, -1.52),
            (2.4, -2.27),
            (4.6, -2.27),
        ]
        weights = [100, 40, 60, 25, 35, 15, 20, 10, 10, 6, 4]
        nodes = VGroup(
            *[
                Dot(
                    np.array([x, y, 0]),
                    radius=0.14,
                    color=GREEN if i == 1 else BLUE if i in (3, 5, 7, 9, 10) else YELLOW,
                )
                for i, (x, y) in enumerate(xy)
            ]
        )
        pairs = [(0, 1), (0, 2), (2, 3), (2, 4), (4, 5), (4, 6), (6, 7), (6, 8), (8, 9), (8, 10)]
        edges = VGroup(
            *[
                Line(nodes[a].get_center(), nodes[b].get_center(), stroke_width=2.2, color=DIM)
                for a, b in pairs
            ]
        )
        tags = VGroup(
            *[
                txt(str(n), 23, WHITE).next_to(nodes[i], UP, buff=0.13)
                for i, n in enumerate(weights)
            ]
        )
        tree_title = txt("Tần suất ví dụ: 40, 25, 15, 10, 6, 4", 26, MUTED).move_to(UP * 2.90)
        self.act(Create(edges), FadeIn(nodes), FadeIn(tags), FadeIn(tree_title), seconds=1.3)
        self.cue(5)
        best = Line(nodes[0].get_center(), nodes[1].get_center(), stroke_width=6, color=GREEN)
        product = formula(r"P(y)=\prod_{i\in\mathrm{path}(y)}q_i", 48, 5.2).move_to(
            LEFT * 3.45 + DOWN * 2.30
        )
        self.act(Create(best), Indicate(nodes[1], color=GREEN), seconds=0.8)
        rare_path = VGroup(
            *[
                Line(nodes[a].get_center(), nodes[b].get_center(), stroke_width=5, color=RED)
                for a, b in [(0, 2), (2, 4), (4, 6), (6, 8), (8, 10)]
            ]
        )
        self.act(Create(rare_path), Indicate(nodes[10], color=RED), seconds=0.8)
        self.cue(6)
        legend = txt(
            "Tần suất dùng để xây cây · Mô hình dự đoán xác suất cho từng văn bản", 23, MUTED, 12.5
        ).move_to(UP * 3.04)
        self.act(FadeOut(tree_title), FadeIn(legend), FadeIn(product), seconds=0.65)
        self.cue(7)
        steps = (
            VGroup(*[Dot(radius=0.075, color=YELLOW) for _ in range(18)])
            .arrange(RIGHT, buff=0.13)
            .move_to(LEFT * 3.2 + DOWN * 2.0)
        )
        complexity = txt("log₂(312.116) ≈ 18,25", 28, YELLOW).move_to(LEFT * 3.2 + DOWN * 2.62)
        self.act(FadeOut(product), FadeIn(steps, lag_ratio=0.03), FadeIn(complexity), seconds=0.9)
        training = txt("Huấn luyện · O(h log K) trung bình", 24, YELLOW).move_to(
            LEFT * 3.2 + DOWN * 1.50
        )
        self.act(FadeIn(training), seconds=0.4)
        self.cue(9)
        self.act(
            FadeOut(training),
            FadeOut(steps),
            FadeOut(complexity),
            FadeOut(tags),
            FadeOut(rare_path),
            seconds=0.55,
        )
        # At the root the two conditional probabilities must sum to one.
        p_left = 70
        p_right = 100 - p_left
        left_prob = txt(f"Lá trái  0,{p_left:02d}", 36, GREEN).move_to(LEFT * 3.6 + UP * 1.82)
        right_prob = txt(f"Nhánh phải  0,{p_right:02d}", 36, RED).move_to(RIGHT * 3.34 + UP * 1.82)
        right_edge = edges[1].copy().set_stroke(RED, width=6)
        self.cue(9, offset=1.35)
        self.act(FadeIn(left_prob), Indicate(nodes[1], color=GREEN), seconds=0.7)
        self.cue(9, offset=4.2)
        self.act(Create(right_edge), FadeIn(right_prob), seconds=0.7)
        self.cue(10)
        bound = txt(f"Mọi lá bên phải đều có xác suất ≤ 0,{p_right:02d}", 27, WHITE, 6.55).move_to(
            LEFT * 3.40 + DOWN * 1.74
        )
        self.act(FadeIn(bound), Indicate(right_prob, color=RED), seconds=0.65)
        self.cue(11)
        right_branch = VGroup(*edges[1:], *nodes[2:], right_edge)
        prune = txt(
            f"0,{p_right:02d} < 0,{p_left:02d}   →   Bỏ nhánh phải", 33, YELLOW, 6.6
        ).move_to(LEFT * 3.40 + DOWN * 2.62)
        self.act(
            right_branch.animate.set_opacity(0.16),
            FadeIn(prune),
            Indicate(best, color=GREEN),
            seconds=1.05,
        )
        self.finish()


class Scene5_NgramHashing(Story):
    def construct(self):
        q = self.question("Làm sao phân biệt hai câu ban đầu?")
        self.cue(1)
        self.act(FadeOut(q), seconds=0.4)
        a = (
            VGroup(*[txt(w, 29, WHITE) for w in ["Phim", "này", "hay", "không", "dở"]])
            .arrange(RIGHT, buff=0.12)
            .move_to(LEFT * 3.25 + UP * 1.75)
        )
        b = (
            VGroup(*[txt(w, 29, WHITE) for w in ["Phim", "này", "dở", "không", "hay"]])
            .arrange(RIGHT, buff=0.12)
            .move_to(RIGHT * 3.25 + UP * 1.75)
        )
        self.act(FadeIn(a, shift=LEFT * 0.2), FadeIn(b, shift=RIGHT * 0.2), seconds=0.8)
        ag = ["phim này", "này hay", "hay không", "không dở"]
        bg = ["phim này", "này dở", "dở không", "không hay"]
        left = (
            VGroup(
                *[
                    card(s, BLUE if i == 0 else GREEN if i == 3 else YELLOW, 2.7, 0.58, 22)
                    for i, s in enumerate(ag)
                ]
            )
            .arrange(DOWN, buff=0.11)
            .move_to(LEFT * 3.25 + DOWN * 0.25)
        )
        right = (
            VGroup(
                *[
                    card(s, BLUE if i == 0 else RED if i == 3 else YELLOW, 2.7, 0.58, 22)
                    for i, s in enumerate(bg)
                ]
            )
            .arrange(DOWN, buff=0.11)
            .move_to(RIGHT * 3.25 + DOWN * 0.25)
        )
        self.act(FadeIn(left, lag_ratio=0.12), FadeIn(right, lag_ratio=0.12), seconds=1.4)
        self.cue(4)
        window_a = SurroundingRectangle(VGroup(a[0], a[1]), buff=0.10, color=YELLOW, stroke_width=3)
        window_b = SurroundingRectangle(VGroup(b[0], b[1]), buff=0.10, color=YELLOW, stroke_width=3)
        self.act(Create(window_a), Create(window_b), seconds=0.35)
        self.act(
            Transform(window_a, SurroundingRectangle(VGroup(a[1], a[2]), buff=0.10, color=YELLOW)),
            Transform(window_b, SurroundingRectangle(VGroup(b[1], b[2]), buff=0.10, color=YELLOW)),
            seconds=0.45,
        )
        self.act(
            Transform(window_a, SurroundingRectangle(VGroup(a[2], a[3]), buff=0.10, color=YELLOW)),
            Transform(window_b, SurroundingRectangle(VGroup(b[2], b[3]), buff=0.10, color=YELLOW)),
            seconds=0.45,
        )
        self.act(
            Transform(window_a, SurroundingRectangle(VGroup(a[3], a[4]), buff=0.10, color=GREEN)),
            Transform(window_b, SurroundingRectangle(VGroup(b[3], b[4]), buff=0.10, color=RED)),
            seconds=0.55,
        )
        self.cue(5)
        self.act(
            left[:-1].animate.set_opacity(0.22),
            right[:-1].animate.set_opacity(0.22),
            left[-1].animate.scale(1.12),
            right[-1].animate.scale(1.12),
            seconds=0.65,
        )
        self.act(
            Circumscribe(left[-1], color=GREEN), Circumscribe(right[-1], color=RED), seconds=0.75
        )
        self.cue(8)
        self.act(FadeOut(left), FadeOut(right), FadeOut(window_a), FadeOut(window_b), seconds=0.45)
        distinct = txt("Hai tập bigram khác nhau → hai đầu vào khác nhau", 27, GREEN, 11.4).move_to(
            DOWN * 1.82
        )
        scores = VGroup()
        for y, label, green, red in [(0.35, "Câu 1", 2.6, 0.65), (-0.65, "Câu 2", 0.65, 2.6)]:
            title = txt(label, 27, WHITE).move_to(LEFT * 4.5 + UP * y)
            good = Rectangle(
                width=green, height=0.24, stroke_width=0, fill_color=GREEN, fill_opacity=0.9
            ).move_to(np.array([-2.8 + green / 2, y + 0.16, 0]))
            bad = Rectangle(
                width=red, height=0.24, stroke_width=0, fill_color=RED, fill_opacity=0.9
            ).move_to(np.array([0.8 + red / 2, y + 0.16, 0]))
            scores.add(VGroup(title, good, bad))
        score_labels = VGroup(
            txt("KHEN", 22, GREEN).move_to(LEFT * 1.4 + UP * 1.05),
            txt("CHÊ", 22, RED).move_to(RIGHT * 2.2 + UP * 1.05),
        )
        demo = txt(
            "Minh họa khả năng phân biệt; không phải dự đoán đã huấn luyện", 20, MUTED, 11.3
        ).move_to(DOWN * 2.40)
        self.act(FadeIn(scores), FadeIn(score_labels), FadeIn(distinct), FadeIn(demo), seconds=0.9)
        self.cue(9)
        self.act(
            FadeOut(a),
            FadeOut(b),
            FadeOut(scores),
            FadeOut(score_labels),
            FadeOut(distinct),
            FadeOut(demo),
            seconds=0.6,
        )
        features = (
            VGroup(
                *[
                    card(s, BLUE, 2.5, 0.6, 23)
                    for s in ["không dở", "không hay", "này hay", "hay không"]
                ]
            )
            .arrange(DOWN, buff=0.17)
            .move_to(LEFT * 4.5 + UP * 0.2)
        )
        hashbox = card("hash", YELLOW, 2.0, 1.0, 34).move_to(ORIGIN + UP * 0.2)
        bins = (
            VGroup(*[card(str(i), ORANGE, 0.75, 0.52, 20) for i in range(8)])
            .arrange(DOWN, buff=0.06)
            .move_to(RIGHT * 4.2 + UP * 0.25)
        )
        self.act(FadeIn(features), FadeIn(hashbox), FadeIn(bins), seconds=1.0)
        tok1 = Dot(features[0].get_right(), radius=0.11, color=GREEN)
        tok2 = Dot(features[1].get_right(), radius=0.11, color=RED)
        self.add(tok1, tok2)
        self.act(MoveAlongPath(tok1, Line(tok1.get_center(), hashbox.get_left())), seconds=0.8)
        self.act(
            Indicate(hashbox, color=YELLOW),
            MoveAlongPath(tok1, Line(tok1.get_center(), bins[5].get_left())),
            seconds=0.9,
        )
        self.act(MoveAlongPath(tok2, Line(tok2.get_center(), hashbox.get_left())), seconds=0.8)
        self.act(
            MoveAlongPath(tok2, Line(tok2.get_center(), bins[2].get_left())),
            Flash(bins[2], color=GREEN),
            seconds=0.9,
        )
        self.cue(10)
        tok3 = Dot(features[2].get_right(), radius=0.11, color=ORANGE)
        self.add(tok3)
        self.act(MoveAlongPath(tok3, Line(tok3.get_center(), hashbox.get_left())), seconds=0.55)
        collide = bins[5].get_left() + RIGHT * 0.18
        self.act(
            tok1.animate.move_to(collide + UP * 0.12),
            MoveAlongPath(tok3, Line(tok3.get_center(), collide + DOWN * 0.12)),
            Flash(bins[5], color=RED),
            seconds=0.85,
        )
        self.cue(13)
        collision = txt("HASH COLLISION · va chạm băm", 28, ORANGE).move_to(DOWN * 2.07)
        self.act(FadeIn(collision), bins[5].animate.set_color(ORANGE), seconds=0.55)
        self.cue(14)
        note = txt("8 ngăn minh họa · thực tế 10 triệu ngăn", 24, MUTED, 11.2).move_to(DOWN * 2.63)
        self.act(FadeIn(note), seconds=0.45)
        self.finish()


class Scene6_Experiments(Story):
    def construct(self):
        q = self.question("Thêm bigram: Yelp Full tăng bao nhiêu?")
        self.cue(1)
        self.act(FadeOut(q), seconds=0.4)
        bars = VGroup()
        for i, (label, value, color) in enumerate(
            [
                ("Yelp · unigram", 60.4, BLUE),
                ("Yelp · bigram", 63.9, GREEN),
                ("AG · unigram", 91.5, BLUE),
                ("AG · bigram", 92.5, GREEN),
            ]
        ):
            y = 1.48 - i * 0.87
            name = txt(label, 27, WHITE).move_to(np.array([-4.7, y, 0]))
            width = 6.15 * value / 100
            bar = Rectangle(
                width=width, height=0.4, stroke_width=0, fill_color=color, fill_opacity=0.9
            ).move_to(np.array([-2.3 + width / 2, y, 0]))
            number = txt(f"{value:.1f}%".replace(".", ","), 32, color).move_to(
                np.array([4.82, y, 0])
            )
            bars.add(VGroup(name, bar, number))
        self.act(
            FadeIn(bars[0][0]), GrowFromEdge(bars[0][1], LEFT), FadeIn(bars[0][2]), seconds=0.42
        )
        self.act(
            FadeIn(bars[1][0]),
            TransformFromCopy(bars[0][1], bars[1][1]),
            FadeIn(bars[1][2]),
            seconds=0.46,
        )
        self.act(
            FadeIn(bars[2][0]), GrowFromEdge(bars[2][1], LEFT), FadeIn(bars[2][2]), seconds=0.42
        )
        self.act(
            FadeIn(bars[3][0]),
            TransformFromCopy(bars[2][1], bars[3][1]),
            FadeIn(bars[3][2]),
            seconds=0.46,
        )
        deltas = VGroup()
        for earlier, later, y in ((60.4, 63.9, 0.61), (91.5, 92.5, -1.13)):
            width = 6.15 * (later - earlier) / 100
            deltas.add(
                Rectangle(
                    width=width, height=0.48, stroke_width=0, fill_color=YELLOW, fill_opacity=0.95
                ).move_to(np.array([-2.3 + 6.15 * earlier / 100 + width / 2, y, 0]))
            )
        gain = txt("Yelp Full +3,5 điểm %      ·      AG +1,0 điểm %", 32, YELLOW).move_to(
            DOWN * 2.12
        )
        self.act(FadeIn(deltas), FadeIn(gain), Circumscribe(bars[1][2], color=YELLOW), seconds=0.8)
        self.cue(4)
        hypothesis = txt(
            "Phủ định trong bigram: giả thuyết, chưa được kiểm chứng riêng", 22, MUTED, 12.25
        ).move_to(DOWN * 2.95)
        self.act(FadeIn(hypothesis), seconds=0.5)
        self.cue(6)
        comparison = txt("Yelp Full: VDCNN 64,7%  ·  fastText 63,9%", 30, ORANGE, 11.3).move_to(
            UP * 2.55
        )
        self.act(FadeIn(comparison), seconds=0.7)
        self.cue(7)
        self.act(
            FadeOut(bars),
            FadeOut(deltas),
            FadeOut(gain),
            FadeOut(hypothesis),
            FadeOut(comparison),
            seconds=0.5,
        )
        time_title = txt("Amazon Full · thời gian mỗi epoch (thang log)", 26, YELLOW).move_to(
            UP * 1.98
        )
        times = [
            ("char-CNN lớn · GPU", "5 ngày", 432000, RED),
            ("VDCNN-29 · GPU", "7 giờ", 25200, ORANGE),
            ("fastText · CPU 20 luồng", "9 giây", 9, GREEN),
        ]
        rows = VGroup()
        for i, (name, value, seconds, color) in enumerate(times):
            y = 0.95 - i * 1.05
            label = txt(name, 22, WHITE, 4.1).move_to(np.array([-4.45, y, 0]))
            w = 0.35 + 3.8 * math.log10(seconds + 1) / math.log10(432001)
            bar = RoundedRectangle(
                width=w,
                height=0.28,
                corner_radius=0.10,
                stroke_width=0,
                fill_color=color,
                fill_opacity=0.9,
            ).move_to(np.array([-1.55 + w / 2, y, 0]))
            num = txt(value, 29, color).move_to(np.array([4.1, y, 0]))
            rows.add(VGroup(label, bar, num))
        self.act(FadeIn(time_title), FadeIn(rows, lag_ratio=0.16), seconds=1.0)
        caveat = txt("Phần cứng khác nhau; fastText chạy 5 epoch", 20, MUTED).move_to(DOWN * 2.12)
        self.act(FadeIn(caveat), seconds=0.4)
        self.finish()


class Scene7_Conclusion(Story):
    def construct(self):
        q = self.question("Khi nào mô hình vẫn có thể bị lừa?")
        self.cue(1)
        self.act(FadeOut(q), seconds=0.4)
        tokens = (
            VGroup(
                *[
                    card(
                        w,
                        RED if w == "không" else GREEN if w == "hay" else BLUE,
                        1.35 if w != "không" else 1.55,
                        0.68,
                        25,
                    )
                    for w in ["Phim", "này", "không", "thể", "nói", "là", "hay"]
                ]
            )
            .arrange(RIGHT, buff=0.11)
            .move_to(UP * 0.85)
        )
        arc = ArcBetweenPoints(
            tokens[2].get_bottom() + DOWN * 0.12,
            tokens[6].get_bottom() + DOWN * 0.12,
            angle=PI / 2,
            color=RED,
            stroke_width=3,
        )
        gap = txt(
            "không → hay: cách nhau 4 vị trí; bigram chỉ nối từ kề nhau", 26, MUTED, 11.6
        ).move_to(DOWN * 1.37)
        self.act(FadeIn(tokens, lag_ratio=0.08), Create(arc), FadeIn(gap), seconds=1.1)
        hypothesis = txt("Ví dụ tự dựng · giả thuyết cần kiểm chứng", 20, MUTED).move_to(
            DOWN * 2.15
        )
        self.act(FadeIn(hypothesis), seconds=0.5)
        self.cue(2)
        self.act(Indicate(tokens[2], color=RED), Indicate(tokens[6], color=GREEN), seconds=0.7)
        self.cue(3)
        self.act(FadeOut(tokens), FadeOut(arc), FadeOut(gap), FadeOut(hypothesis), seconds=0.6)
        steps = (
            VGroup(
                card("Embedding · chia sẻ tham số", YELLOW, 3.6, 0.78, 22),
                card("Bigram · giữ thứ tự cục bộ", BLUE, 3.6, 0.78, 22),
                card("Cây nhãn · giảm phép tính", GREEN, 3.6, 0.78, 22),
            )
            .arrange(RIGHT, buff=0.27)
            .move_to(UP * 1.35)
        )
        takeaway = txt("Hãy đo cách đơn giản trước khi tăng độ phức tạp.", 29, WHITE, 11.4).move_to(
            UP * 0.25
        )
        self.act(FadeIn(steps, lag_ratio=0.15), seconds=0.9)
        self.cue(4)
        upper = card("Phim này hay, không dở", GREEN, 6.7, 0.76, 27).move_to(
            LEFT * 0.9 + DOWN * 0.95
        )
        lower = card("Phim này dở, không hay", RED, 6.7, 0.76, 27).move_to(LEFT * 0.9 + DOWN * 1.88)
        good = txt("KHEN ✓", 27, GREEN).move_to(RIGHT * 4.25 + DOWN * 0.95)
        bad = txt("CHÊ ✓", 27, RED).move_to(RIGHT * 4.25 + DOWN * 1.88)
        self.act(FadeIn(upper, shift=LEFT * 0.2), FadeIn(lower, shift=RIGHT * 0.2), seconds=0.65)
        self.cue(5)
        self.act(FadeIn(good), FadeIn(bad), seconds=0.5)
        self.act(FadeIn(takeaway), seconds=0.6)
        self.cue(7)
        self.act(
            Indicate(upper, color=GREEN, scale_factor=1.05),
            Indicate(lower, color=RED, scale_factor=1.05),
            seconds=0.7,
        )
        self.cue(8, edge="end")
        self.act(
            FadeOut(steps),
            FadeOut(takeaway),
            FadeOut(upper),
            FadeOut(lower),
            FadeOut(good),
            FadeOut(bad),
            seconds=0.5,
        )
        main = (
            VGroup(
                txt("Bag of Tricks for Efficient Text Classification", 46, WHITE, 12.4),
                txt(
                    "Armand Joulin · Edouard Grave · Piotr Bojanowski · Tomas Mikolov",
                    29,
                    BLUE,
                    12.2,
                ),
                txt("EACL 2017", 30, YELLOW),
            )
            .arrange(DOWN, buff=0.32)
            .move_to(UP * 1.68)
        )
        divider = Line(LEFT * 2.3, RIGHT * 2.3, color=DIM, stroke_width=2)
        related = (
            VGroup(
                txt("Công trình liên quan", 26, WHITE),
                txt("Biểu diễn từ  ·  Mikolov et al. (2013)", 21, MUTED),
                txt("Phân lớp theo cây  ·  Goodman (2001)", 21, MUTED),
                txt("Băm đặc trưng  ·  Weinberger et al. (2009)", 21, MUTED),
                txt(
                    "Đối chiếu  ·  Wang & Manning (2012), Zhang et al. (2015), Conneau et al. (2016)",
                    20,
                    MUTED,
                    12.4,
                ),
            )
            .arrange(DOWN, buff=0.21)
            .move_to(DOWN * 1.75)
        )
        self.act(FadeIn(main, shift=UP * 0.12), Create(divider), seconds=0.65)
        self.act(FadeIn(related, shift=UP * 0.1), seconds=0.5)
        self.finish()
