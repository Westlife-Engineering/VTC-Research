"""Private browser test and deterministic visual plates. No web server, no remote URI."""

from __future__ import annotations
import sys, os, csv, json, subprocess, hashlib
from pathlib import Path
from urllib.parse import unquote, urlparse


def load_js(p):
    return json.loads(p.read_text("utf8").split("=", 1)[1].strip().removesuffix(";"))


def cell(group):
    return tuple(group[k] for k in ("scope", "arm", "event"))


def source_audit(base, dest):
    from shared.evidence import load, digest
    from shared.statistics_utils import read
    from analysis_core import verified_file

    run = base.parent
    catalog = load(verified_file(run, "manifest.json"))
    receipt = load(run / "complete.json")
    for key in receipt["outputs"]:
        verified_file(run, str(Path(key).relative_to("outputs")))
    assert catalog == load_js(base / "catalog.js")
    sampled = read(base / "sampled.csv")
    den = read(base / "denominators.csv")

    def key(r):
        return (r["source"], r["category"], *cell(r))

    counts = {key(r): r for r in den}
    choices = {}
    for r in sampled:
        assert r["sha"] == hashlib.sha256(("42|case|" + r["id"]).encode()).hexdigest()
        choices.setdefault(key(r), []).append(r["id"])
    assert len(counts) == len(den) == catalog["groups"] and len(sampled) == catalog["cases"]
    n = 0
    seen = set()
    masks = 0
    for c in catalog["catalog"]:
        data = load_js(base / c["asset"])
        images = data["images"]
        assert len(images) == c["n"]
        for sid, im in images.items():
            assert im["id"] == sid and im["source"] == c["set"] and im["category"] == c["category"]
            assert digest((base / unquote(im["image"])).resolve()) == im["sha"]
            if "mask" in im:
                assert (base / im["mask"]).is_file()
                masks += 1
            assert set(im["arms"]) == {"D", *c["arms"]}
            for a, row in im["arms"].items():
                chosen = row.get("keep", []) + row.get("anchors", [])
                if row["k"] < row["n"]:
                    assert len(chosen) == len(set(chosen)) == row["k"]
                    assert max(chosen) < row["n"] and min(chosen) >= 0
                if row.get("edges"):
                    # Independently count the selected cells by coarse region.
                    from bisect import bisect_right

                    edges = row["edges"]
                    size = len(edges) - 1
                    q = [0] * (size * size)
                    for p in chosen:
                        r, x = divmod(p, 24)
                        q[(bisect_right(edges, r) - 1) * size + bisect_right(edges, x) - 1] += 1
                    assert q == row["quotas"]
            n += 1
        for event in data["events"]:
            k = (c["set"], c["category"], *cell(event))
            assert k not in seen
            seen.add(k)
            assert k in counts
            cnt = counts[k]
            ids = event["items"]
            assert event["eligible"] == int(cnt["eligible"]) and event["n"] == int(cnt["n"])
            assert ids == choices.get(k, []) and len(set(ids)) == len(ids) == min(
                event["eligible"], 5
            ) == int(cnt["taken"])
            field = "numeric_ok" if event["scope"] == "numeric_only" else "ok"
            for sid in ids:
                arms = images[sid]["arms"]
                p = (arms["D"][field], arms[event["arm"]][field])
                assert p == dict(loss=(1, 0), gain=(0, 1), both_wrong=(0, 0))[event["event"]]
    assert n == catalog["unique"] and seen == counts.keys()
    return dict(
        images=n,
        mask_files=masks,
        category_files=len(catalog["catalog"]),
        cells=len(seen),
        references=len(sampled),
    )


def screenshot(base, dest):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as engine:
        browser = engine.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        page = browser.new_page(
            offline=True, viewport=dict(width=1512, height=1180), reduced_motion="reduce"
        )
        page.set_default_timeout(12000)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("requestfailed", lambda r: errors.append(r.url))
        page.on("request", lambda r: errors.append(r.url) if urlparse(r.url).scheme != "file" else None)

        def ready(expr):
            import time

            deadline = time.monotonic() + 12
            while not page.evaluate(expr):
                if errors or time.monotonic() > deadline:
                    raise RuntimeError((expr, errors[:8]))
                page.wait_for_timeout(50)

        page.goto((base / "index.html").as_uri())
        cat = load_js(base / "catalog.js")
        ready("!!data && document.getElementById('target').textContent !== 'Loading…'")
        page.check("#quotas")
        visited = 0
        panels = []
        decoded = 0
        for i, g in enumerate(cat["catalog"]):
            # Load in the same browser with the public form controls, including switching datasets.
            if page.input_value("#set") != g["set"]:
                page.select_option("#set", g["set"])
                ready("q('target').textContent !== 'Loading…'")
            if page.input_value("#category") != g["category"]:
                page.select_option("#category", g["category"])
                ready("q('target').textContent !== 'Loading…'")
            assert page.evaluate("group.asset") == g["asset"]
            decoded += page.evaluate("""async()=>{let n=0;for(const im of Object.values(data.images)){
            for (const src of [im.image,im.mask].filter(Boolean)) {
              const img=new Image();img.src=src;await img.decode();
              if(img.naturalWidth!==im.size[0]||img.naturalHeight!==im.size[1])throw Error('size');
              n++;
            }}return n}""")
            events = load_js(base / g["asset"])["events"]
            main = "exact" if g["set"] == "TRODO" else "classified"
            extras = (
                {"point", "leading"}
                if g["set"] == "TRODO"
                else {"micro", "low_contrast", "high_texture", "highlight"}
            )
            for r in events:
                if r["arm"] != "C" or r["scope"] not in {main, *extras}:
                    continue
                if r["scope"] != main and not r["items"]:
                    continue
                other = "L" if r["event"] == "both_wrong" else "B"
                page.evaluate(
                    """opt=>{q('scope').value=opt.scope;q('arm').value=opt.arm;q('event').value=opt.event;
                    selectArm();q('other').value=opt.other;render();}""",
                    dict(**r, other=other),
                )
                visited += 1
                if not r["items"]:
                    assert page.locator("#empty").is_visible()
                    continue
                ready(
                    "document.querySelectorAll('.original').length===3 && [...document.images].every(i=>i.complete && i.naturalWidth>0)"
                )
                assert page.locator("article").count() == 3
                assert page.locator("#identifier").inner_text().startswith(r["items"][0] + " ")
                assert page.locator("article:nth-child(2) svg circle").count() == 192
                assert page.locator("article:nth-child(2) svg text").count() == 81
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
                valid = page.evaluate("document.querySelector('main').innerText")
                assert "undefined" not in valid and "NaN" not in valid
                # Keep the first pre-sampled member per nonempty primary transition.
                # Include prespecified high-risk strata where both arms fail.
                if r["scope"] == main or r["event"] == "both_wrong":
                    f = f"{i:02d}-{g['set']}-{g['category']}-{r['scope']}-{r['event']}.png"
                    page.screenshot(path=str(dest / f), full_page=True)
                    panels.append(
                        dict(
                            plate=f,
                            source=g["set"],
                            category=g["category"],
                            scope=r["scope"],
                            event=r["event"],
                            arm="C",
                            alongside=other,
                            rank=1,
                            id=r["items"][0],
                            n=r["n"],
                            eligible=r["eligible"],
                        )
                    )
            print(
                "verified",
                g["set"],
                g["category"],
                "decoded",
                decoded,
                "plates",
                len(panels),
                flush=True,
            )
        page.set_viewport_size(dict(width=390, height=844))
        page.select_option("#zoom", "4")
        page.check("#layout")
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        assert not errors, errors[:8]
        report = dict(
            chromium=browser.version,
            visited=visited,
            local_decodes=decoded,
            plates=len(panels),
            page_errors=errors,
        )
        assert panels
        with (dest / "plates.csv").open("w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(panels[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(panels)
        (dest / "browser.json").write_text(json.dumps(report, indent=1) + "\n")
        browser.close()


def main():
    if sys.argv[1] == "--worker":
        screenshot(Path(sys.argv[2]), Path(sys.argv[3]))
        return
    from shared.evidence import parentruns, atomic, R, load, digest

    dest = Path(sys.argv[1])
    (run,) = parentruns()
    base = run / "outputs"
    info = source_audit(base, dest)
    home = R / "browser-home"
    env = dict(
        os.environ,
        HOME=str(home),
        XDG_CACHE_HOME=str(home / "cache"),
        PYTHONPATH="",
        CUDA_VISIBLE_DEVICES="",
        PLAYWRIGHT_BROWSERS_PATH=str(R / "browsers"),
    )
    exe = R / "viewer/bin/python"
    subprocess.run([str(exe), "-u", __file__, "--worker", str(base), str(dest)], env=env, check=True)
    check = load(dest / "browser.json")
    assert check["local_decodes"] == info["images"] + info["mask_files"]
    assert check["plates"] == len(list(dest.glob("*.png")))
    atomic(dest / "audit.json", dict(**info, **check, parent=run.name, env=digest(R / "viewer.env")))


if __name__ == "__main__":
    main()
