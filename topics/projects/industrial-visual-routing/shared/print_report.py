"""Make a paginated, searchable PDF from the same project report, with no online requests.

Run via environment.sh, with the separate browser and print dependencies listed
in REPRODUCE.md. The default verifies the current PDF against a fresh rendering.
"""

import argparse
import base64
import hashlib
import html
import io
import os
import re
from pathlib import Path

import pypdfium2 as pdfium
from markdown_it import MarkdownIt
from PIL import Image
from playwright.sync_api import sync_playwright
from pypdf import PdfReader

T = Path(os.environ["T"])
CACHE = Path(os.environ["R"]) / "tmp"
PDF = T / "REPORT.pdf"
SECTIONS = [
    "研究结论",
    "复现对账",
    "受控对照",
    "里程表",
    "缺陷与误报",
    "部署开销",
    "后端复测",
    "数值与报警",
    "微小缺陷",
    "研究设计",
    "证据与方法",
]


STYLE = """
@page { size: A4; margin: 0; }
* { box-sizing:border-box; }
body { -webkit-print-color-adjust:exact; print-color-adjust:exact; margin:0;
       font-family:"Liberation Sans","WenQuanYi Zen Hei",sans-serif; color:#142f43; }
section { width:210mm; height:296.8mm; position:relative; break-after:page; padding:11mm 14mm 12mm; }
section:last-child { break-after:auto }
header, footer { display:flex; justify-content:space-between; color:#506977;
                font-size:11.5px; align-items:center; letter-spacing:.35px }
header { border-top:4px solid #046e69; padding:10px 0 14px; }
header b { color:#046e69; }
footer {position:absolute; bottom:10.5mm; left:14mm; right:14mm; padding-top:9px; border-top:1px solid #ccdbe2}
main { line-height:1.64; font-size:var(--type,15.5px); text-align:justify; }
p,ul,ol { margin:.59em 0; }
ul,ol { padding-left:1.45em; }
li { margin-bottom:.37em; }
li::marker { color:#006e69; font-weight:700; }
h1,h2,h3 { text-align:left; color:#0e293d; line-height:1.32; }
h1,h2 {font-size:27px; margin:5px 0 14px; letter-spacing:.15px}
h1 {font-size:31px;}
h3 {font-size:1.17em; margin:1em 0 .28em; color:#075c60; }
h1+p,h2+p { border-left:4px solid #018878; margin:0 0 .85em; padding:.75em .82em; background:#eef6f5;}
a, .ref { color:#13687c; text-decoration:none; }
p:last-child { font-size:.87em; color:#557284; text-align:left; }
p:has(img) { margin:8px 0; }
img { display:block; width:100%; height:auto; }
table { width:100%; border-collapse: collapse; margin: .74em 0; font-size:.89em; text-align:left;
        font-variant-numeric:tabular-nums; }
th,td { padding:.39em .57em; border-bottom:1px solid #ccdde1; }
th { font-size:.95em; background:#153950; color:white; font-weight:normal; white-space:nowrap; }
tr:nth-child(even) td { background:#f3f7f9; }
td:first-child { font-weight:bold; white-space:nowrap; }
strong { color:#103b4e; }
"""


def embed(m):
    path = (T / html.unescape(m[1])).resolve()
    assert path.is_relative_to(T) and path.suffix == ".png"
    assert path.is_file() and "/results/" in str(path)
    return 'src="data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode() + '"'


def links(m):
    target, body = html.unescape(m[1]), m[2]
    if target.startswith("https://arxiv.org/pdf/"):
        return m[0]
    p = (T / target.split("#", 1)[0]).resolve()
    assert p.is_relative_to(T)
    # Local Markdown links stay in the Markdown original only.
    return '<span class="ref">' + body + "</span>"


def document(text):
    chunks = re.split(r"(?m)(?=^## )", text)
    assert len(chunks) == len(SECTIONS) and chunks[0].startswith("# ")
    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    pages = []
    for i, (name, part) in enumerate(zip(SECTIONS, chunks, strict=True), 1):
        body = re.sub('src="([^"]+)"', embed, md.render(part))
        body = re.sub(r'<a href="([^"]+)">(.*?)</a>', links, body)
        assert not any(t in body for t in ("file://", "<script", "/home/"))
        pages.append(f"""<section><header><b>VTC RESEARCH　 /　 INDUSTRIAL VISUAL ROUTING</b>
          <span>{i:02d}　 {name}</span></header><main>{body}</main>
          <footer><span>gpu41　 ·　 2026.12.14　 ·　 0e1d653</span>
          <span>工业视觉 Routing 复现实验　　{i:02d} / {len(chunks):02d}</span></footer></section>""")
    return (
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>工业视觉 Routing 复现实验</title>'
        + "<style>"
        + STYLE
        + "</style><body>"
        + "".join(pages)
        + "</body></html>"
    )


def render(markdown):
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--disable-gpu", "--disable-background-networking"])
        page = browser.new_page(offline=True)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on(
            "request", lambda r: errors.append(r.url[:40]) if not r.url.startswith("data:") else None
        )
        page.emulate_media(media="print")
        page.set_content(document(markdown))
        page.evaluate("document.fonts.ready")
        sizes = page.evaluate("""() => {
          if(!Array.from(document.images).every(i => i.complete && i.naturalWidth > 100))
            throw Error("figure unavailable");
          return Array.from(document.querySelectorAll("section")).map(s=>{
            let main=s.querySelector('main'), bottom=s.querySelector('footer').getBoundingClientRect().top;
            let chosen=0, gap=0;
            for (let x=16; x>=12; x-=.1){
              main.style.setProperty('--type',x+'px');
              gap=bottom-main.getBoundingClientRect().bottom;
              if(gap>=15 && main.scrollWidth<=main.clientWidth+1){chosen=x;break;}
            }
            return [Number(chosen.toFixed(1)),Math.round(gap)];
          });
        }""")
        print("Body pixels, free height", sizes, flush=True)
        assert all(x >= 12.5 and y >= 14 for x, y in sizes)
        pdf = page.pdf(print_background=True, prefer_css_page_size=True, tagged=True, outline=True)
        assert not errors, errors
        browser.close()
    return pdf


def inspect(pdf, preview=False):
    reader = PdfReader(io.BytesIO(pdf))
    assert len(reader.pages) == len(SECTIONS)
    doc = pdfium.PdfDocument(pdf)
    hashes = []
    sheet = Image.new("RGB", (4 * 412, ((len(SECTIONS) + 3) // 4) * 584), "#b9c5ca")
    for i, page in enumerate(reader.pages):
        for ref in page.get("/Annots", []):
            obj = ref.get_object()
            if "/A" in obj:
                assert obj["/A"]["/URI"].startswith("https://arxiv.org/pdf/")
        block = doc[i]
        txt = block.get_textpage().get_text_bounded()
        assert SECTIONS[i] in txt and "工业视觉" in txt and "/home/" not in txt and "�" not in txt
        im = block.render(scale=1.42).to_pil().convert("RGB")
        hashes.append(hashlib.sha256(im.tobytes()).hexdigest())
        if preview:
            im.save(CACHE / f"proof-{i + 1}.png")
            im.thumbnail((406, 577), Image.Resampling.LANCZOS)
            sheet.paste(im, (3 + 412 * (i % 4), 3 + 584 * (i // 4)))
    if preview:
        sheet.save(CACHE / "proof.png")
    return hashes


def main():
    cli = argparse.ArgumentParser()
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--draft", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = cli.parse_args()
    text = (CACHE / "report-draft.md" if args.draft else T / "REPORT.md").read_text()
    if not args.draft:
        assert not any(q in text for q in ("待测速", "测速进行中", "XXX", "TODO"))
        for f in re.findall(r"\]\(([^)]+)\)", text):
            if not f.startswith("https://"):
                assert (T / f.split("#", 1)[0]).is_file(), f
    pdf = render(text)
    pixels = inspect(pdf, True)
    if args.draft:
        (CACHE / "report-draft.pdf").write_bytes(pdf)
    elif args.write:
        PDF.write_bytes(pdf)
    else:
        assert inspect(PDF.read_bytes()) == pixels
    print(len(pixels), "verified pages", len(pdf), "bytes")


if __name__ == "__main__":
    main()
