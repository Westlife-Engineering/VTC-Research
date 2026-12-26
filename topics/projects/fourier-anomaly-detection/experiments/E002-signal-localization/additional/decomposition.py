"""Render the prespecified K16 position contrasts from the paired development table."""
from html import escape
from xml.etree import ElementTree

import pandas as pd


def position_chart(path):
    table = pd.read_csv(path, float_precision="round_trip")
    selected = table.query("k == 16 and area == 10 and metric == 'coverage'")
    data = selected.set_index(["effect", "comparison", "arm"], verify_integrity=True)
    ink, light, rule = "#102f42", "#486679", "#d5e1e6"
    groups = [
        ("binding", "F", "对应增益", "真实分带 F", "#006e68"),
        ("binding_interaction", "F-T", "对总能量", "F 增益 − T 增益", "#2856a4"),
        ("binding_interaction", "F-Rand", "对乱带", "F 增益 − 乱带增益", "#84417a"),
    ]
    title = "位置与参考图一一对应，真实分带多贡献了多少？"
    desc = ("微小区域半覆盖，配对差单位为百分点。第一组比较匹配和错配，"
            "随后比较真实分带、总能量、乱带的对应增益。按 L、M、H、N 分开。")
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="title note" '
             'width="1140" height="746" viewBox="0 0 1140 746">',
             f'<title id="title">{title}</title><desc id="note">{desc}</desc>',
             '<rect width="1140" height="746" fill="#fff"/>',
             '<g font-family="Arial, Noto Sans CJK SC, Microsoft YaHei, sans-serif" '
             'style="font-variant-numeric:tabular-nums">']

    def label(x, y, value, size=16, color=ink, weight=400, anchor="start"):
        lines.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" '
                     f'text-anchor="{anchor}">{escape(str(value))}</text>')

    def line(x, y, to_x, to_y, color=rule, width=1):
        lines.append(f'<line x1="{x:g}" y1="{y:g}" x2="{to_x:g}" y2="{to_y:g}" '
                     f'stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>')

    def loc(points):
        assert -12 <= points <= 12
        return 404 + 15 * points

    def value(number):
        return format(number * 100, "+.2f").replace("-", "−")

    label(28, 39, title, 26, ink, 700)
    label(28, 75, "开发集  /  16 张正常参考  /  212 个微小组  /  固定双窗合计 10%  /  半覆盖差，百分点", 17, light)
    label(1112, 39, "E002    /    K16", 16, light, 700, "end")
    line(28, 95, 1112, 95)
    label(28, 126, "比较", 15, light, 700)
    label(187, 126, "档", 15, light, 700, "middle")
    for tick in (-10, -5, 0, 5, 10):
        label(loc(tick), 126, "0" if not tick else f"{tick:+}".replace("-", "−"), 14,
              ink if not tick else light, 700 if not tick else 400, "middle")
    for x, caption in [(668, "两库等权"), (821, "普通 95% 区间"), (909, "A2"),
                       (1004, "Real-IAD"), (1111, "去 Vial")]:
        label(x, 126, caption, 15, light, 700, "end")
    for block, (kind, contrast, name, what, color) in enumerate(groups):
        top = 143 + block * 169
        if block == 1:
            lines.append(f'<rect x="17" y="{top}" width="1106" height="169" fill="#f4f8fb"/>')
        line(28, top, 1112, top)
        label(28, top + 68, name, 19, color, 700)
        label(28, top + 99, what, 14, light)
        for tick in (-10, -5, 0, 5, 10):
            line(loc(tick), top+10, loc(tick), top+159, "#8497a3" if not tick else rule, 1.6 if not tick else 1)
        for i, arm in enumerate("LMHN"):
            r = data.loc[(kind, contrast, arm)]
            assert r.status == "eligible" and r.paired_groups == 212 and r.bootstrap_valid == 2000
            assert abs((r.a2+r.real)/2-r.delta) < 1e-12
            assert r.ci_low <= r.delta <= r.ci_high
            if block:
                base = data.loc[("binding", "F", arm)]
                other = data.loc[("binding", contrast.split("-")[1], arm)]
                for col in ("delta", "a2", "real", "without_vial"):
                    assert abs(base[col]-other[col]-r[col]) < 1e-12
            y = top + 29 + 37*i
            label(187, y+6, arm, 17, ink, 700, "middle")
            left, right = loc(r.ci_low*100), loc(r.ci_high*100)
            line(left, y, right, y, color, 2.8)
            for edge in [left, right]:
                line(edge, y-5, edge, y+5, color, 1.6)
            lines.append(f'<circle cx="{loc(r.delta*100):.2f}" cy="{y}" r="6.2" fill="{color}" '
                         'stroke="white" stroke-width="1.4"/>')
            label(668, y+6, value(r.delta), 17, color, 700, "end")
            label(821, y+6, f"[{value(r.ci_low)}, {value(r.ci_high)}]", 16, ink, 400, "end")
            for x, key in [(909, "a2"), (1004, "real"), (1111, "without_vial")]:
                label(x, y+6, value(r[key]), 16, light, 400, "end")
    line(28, 650, 1112, 650)
    label(28, 686, "对应增益 = 原匹配覆盖率 − 15 次轮换的平均覆盖率。轮换保留各查询块的参考坐标集合，每次重新选窗。", 16, ink)
    label(28, 716, "横线为 2,000 次按组重抽的普通 95% 区间，未校正多重比较。A2 为 MVTec AD 2。去 Vial 后仍对两库等权。", 15, light)
    lines.append("</g></svg>")
    content = ("\n".join(lines)+"\n").encode()
    ElementTree.fromstring(content)
    return content
