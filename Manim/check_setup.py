"""Small installation check, not part of the final project video."""

from manim import (
    BLUE_C, DOWN, GREEN_C, UP, Circle, Create, FadeIn, MathTex,
    Scene, Text, VGroup, Write,
)


class SetupCheck(Scene):
    def construct(self):
        title = Text("Manim is ready", font="Arial", font_size=46).to_edge(UP)
        formula = MathTex(
            r"r_j\sim\operatorname{Bernoulli}(p),\qquad"
            r"\widetilde{h}_j=r_jh_j",
            font_size=40,
        ).shift(DOWN * 0.2)
        units = VGroup(*[
            Circle(radius=0.22, color=BLUE_C, fill_opacity=0.8)
            for _ in range(6)
        ]).arrange(buff=0.5).shift(UP * 1.25)
        caption = Text(
            "Text, LaTeX and video rendering work",
            font="Arial", font_size=26, color=GREEN_C,
        ).to_edge(DOWN)
        self.play(FadeIn(title), Create(units), run_time=1)
        self.play(Write(formula), run_time=1.5)
        self.play(
            *[units[i].animate.set_opacity(0.12) for i in (1, 3, 5)],
            run_time=0.75,
        )
        self.play(FadeIn(caption), run_time=0.5)
        self.wait(1.25)
