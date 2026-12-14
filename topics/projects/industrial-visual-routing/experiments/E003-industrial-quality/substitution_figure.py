"""Visualize bounds from the fixed decision panels, including cross-host overlap."""

from pathlib import Path
import sys
from matplotlib import font_manager
from shared.figures import BLUE, CORAL, INK, PANEL, RULE, SUB, TEAL, Line2D, Rectangle, plt, save
from shared.statistics_utils import read
from shared.evidence import R, parentruns
from analysis_core import verified_file

FONT = R / "browser-home/.local/share/fonts/wqy-zenhei.ttc"


def plot(src, dest):
    font_manager.fontManager.addfont(FONT)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
    table = read(verified_file(src, "substitution.csv"))
    lookup = {(r["source"], r["slice"], r["event"]): r for r in table if r["scale"] == "7B"}
    assert len(lookup) * 2 == len(table)
    fig = plt.figure(figsize=(11.2, 6.8), dpi=155, facecolor="white")

    def text(x, y, s, size=10, color=INK, ha="left"):
        return fig.text(x, y, s, va="center", ha=ha, fontsize=size, color=color)

    def fill(x, y, w, h, color):
        fig.add_artist(Rectangle((x, y), w, h, facecolor=color, transform=fig.transFigure, linewidth=0))

    def line(x, y, z, c=RULE):
        fig.add_artist(Line2D([x, z], [y, y], transform=fig.transFigure, c=c, lw=0.8))

    def interval(x, y, z, r, c, scale, unit="%"):
        low, point, high = [x + (z - x) * float(r[k]) / scale for k in ["low", "value", "high"]]
        assert x <= low <= point <= high <= z
        line(x, y, z)
        fig.add_artist(Line2D([low, high], [y, y], transform=fig.transFigure, c=c, lw=2.5))
        fig.add_artist(
            Line2D([point], [y], marker="o", transform=fig.transFigure, c=c, ms=7, mec="white", mew=1)
        )
        text(z + 0.015, y, f"{100 * float(r['value']):.1f}{unit}", 10.3, c)

    text(0.043, 0.95, "工业视觉路由    /    7B    /    同图判断上限", 10.3, TEAL)
    text(0.956, 0.95, "gpu41     ·     672 × 672     ·     K = 192", 10.2, SUB, "right")
    text(0.043, 0.887, "只在已有路由间切换，能挽回多少错误？", 20.5)
    text(
        0.043,
        0.823,
        "从完整输入 D 的失败图出发。绿色表示八种压缩方法中至少一种答对。数字为图数，右侧为可挽回比例与 95% 区间。",
        10.35,
        SUB,
    )
    left = 0.204
    span = 0.435
    for x, c, label in [
        (left, TEAL, "7B 可挽回"),
        (0.346, BLUE, "仅另一个宿主可挽回"),
        (0.525, "#dde6ed", "两宿主都错"),
    ]:
        fill(x, 0.748, 0.014, 0.021, c)
        text(x + 0.021, 0.759, label, 9.8, SUB)
    text(0.704, 0.76, "0%", 9.0, SUB)
    text(0.857, 0.76, "50%", 9.0, SUB, "right")
    for row, (d, n, label) in enumerate(
        [
            ("TRODO", "verified", "整串"),
            ("MVTec", "positive", "异常"),
            ("VisA", "positive", "异常"),
            ("KSDD2", "positive", "异常"),
        ]
    ):
        y = 0.696 - 0.074 * row

        def num(ev):
            return int(lookup[d, n, ev]["images"])

        m = num("dense_wrong")
        a = num("can_repair_dense")
        b = num("other_host_any_correct")
        h = num("other_host_jointly_wrong_too")
        assert a + b + h == m
        text(0.043, y + 0.011, d + "  " + label, 11.1)
        text(0.043, y - 0.016, f"D 失败 {m:,} 张", 9.0, SUB)
        x = left
        for count, c in [(a, TEAL), (b, BLUE), (h, "#dde6ed")]:
            w = span * count / m
            fill(x, y - 0.023, w, 0.046, c)
            text(
                x + w / 2,
                y + 0.001,
                f"{count:,}",
                9.4,
                INK if c.startswith("#dd") else "white",
                "center",
            )
            x += w
        interval(0.704, y, 0.857, lookup[d, n, "route_correct"], TEAL, 0.5)
    line(0.043, 0.416, 0.956)
    text(0.043, 0.367, "VisA 的代价    /    任一路报警就报异常", 14)
    text(0.043, 0.322, "九路直接求并，与原 D 同图比较。增量按该组全部图计，分母与上图不同。", 9.9, SUB)
    text(0.704, 0.322, "0 pp", 9, SUB)
    text(0.857, 0.322, "20 pp", 9, SUB, "right")
    for n, label, c, y in [
        ("micro", "微小缺陷检出", TEAL, 0.260),
        ("normal", "正常件误报", CORAL, 0.196),
    ]:
        r = lookup["VisA", n, "union_added"]
        b = lookup["VisA", n, "dense_alarm"]["images"]
        f = lookup["VisA", n, "union_alarm"]["images"]
        assert int(f) - int(b) == int(r["images"])
        text(0.043, y, label, 11, c)
        text(left, y, f"{b} / {r['n']}   →   {f} / {r['n']}", 11.3)
        text(0.459, y, "新增 " + r["images"] + " 张", 10.8, c)
        interval(0.704, y, 0.857, r, c, 0.2, " pp")
    line(0.043, 0.135, 0.956)
    text(
        0.043,
        0.092,
        "每个宿主均含 D 与 U、V、N、Q、A、B、C、L。上图第二段为 7B 九者都错且 3B 至少一个答对。实际择优需已知真值。",
        9.3,
        SUB,
    )
    text(
        0.043,
        0.048,
        "固定各臂独立校准的阈值，按类别或表型分层，以图像组为单位配对重采样 2,000 次。联合报警未重新校准，也没有测组合时延。",
        9.3,
        SUB,
    )
    save(fig, dest / "substitution.png")


if __name__ == "__main__":
    (src,) = parentruns()
    plot(src, Path(sys.argv[1]))
