"""Exercise the aggregate browser offline with keyboard, mouse and small screen checks."""

import sys, json
from pathlib import Path
from playwright.sync_api import sync_playwright


def verify(path, dest):
    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True, args=["--disable-gpu", "--disable-background-networking"])
        page = b.new_page(
            viewport={"width": 1400, "height": 1000}, offline=True, reduced_motion="reduce"
        )
        page.set_default_timeout(4500)
        errors = []
        network = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.on("request", lambda r: network.append(r.url) if not r.url.startswith("file:") else None)
        page.on("requestfailed", lambda r: errors.append(r.url))
        page.goto(path.as_uri())
        assert not errors, errors
        assert page.locator("script").count() == 1 and page.locator("img,iframe,link").count() == 0

        def fits():
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            assert not page.evaluate(
                "/undefined|NaN|Infinity|\\[object Object\\]/.test(document.body.innerText)"
            )

        tested = arms = comps = 0
        for scale in ["7B", "3B"]:
            page.click(f'[data-model="{scale}"]')
            for dataset in ["TRODO", "VisA", "MVTec", "KSDD2"]:
                page.click(f'[data-source="{dataset}"]')
                assert page.evaluate("model+set") == scale + dataset
                page.select_option("#point", "C")
                page.select_option("#ref", "B")
                assert "C − B" in page.locator("#evidence").inner_text()
                page.select_option("#budget", "all")
                page.select_option("#sort", "cost")
                assert page.evaluate('document.querySelectorAll("#tableBody tr").length===all().length')
                arms += page.locator("#tableBody tr").count()
                assert page.locator("#chart .pt").count() == (15 if scale == "7B" else 5)
                fits()
                if scale == "7B" and dataset == "TRODO":
                    page.screenshot(path=str(dest / "desktop.png"), full_page=True)
                # Test each arm's full text, first comparison, sample rows and budget.
                res = page.evaluate("""()=>{
                    let n=0;for(let z of all()){
                        select(z);
                        if(!document.getElementById("evidence").innerText.includes(qfmt(rows[z].score))) throw Error("score "+z);
                        if(!document.getElementById("sliceBody").rows.length)throw Error("slices "+z);
                        for(let p of Object.keys(rows[z].effects)){
                            b=p;evidence();n++;
                            if(!document.getElementById("evidence").innerText.includes(z+" − "+p))throw Error("pair");
                        }
                    }return n;
                }""")
                comps += res
                page.select_option("#point", "C")
                for view in ["pooled"] if dataset == "TRODO" else ["local", "pooled"]:
                    if dataset != "TRODO":
                        page.select_option("#pool", view)
                    for axis in ["ttft", "peak", "e2e"] + ([] if dataset == "TRODO" else ["decision"]):
                        page.select_option("#axis", axis)
                        assert page.evaluate(
                            'document.querySelector("#hover").innerText.includes(ratio(cost(a)))'
                        )
                        assert not page.evaluate(
                            '/NaN|Infinity/.test(document.querySelector("#chart").innerHTML)'
                        )
                        fits()
                        tested += 1
                page.locator('[data-pick="Q"]').focus()
                page.keyboard.press("Enter")
                assert page.input_value("#point") == "Q"
                page.select_option("#ref", "N")
                assert "Q − N" in page.locator("#evidence").inner_text()
                for op in page.locator("#budget option:enabled").all():
                    page.select_option("#budget", op.get_attribute("value"))
                    assert page.locator("#tableBody tr.picked").count() == 1
        page.click('[data-model="7B"]')
        page.click('[data-source="KSDD2"]')
        page.select_option("#point", "C")
        page.select_option("#ref", "L")
        page.select_option("#axis", "ttft")
        page.select_option("#budget", "192")
        page.select_option("#pool", "local")
        page.select_option("#sort", "score")
        for w in (920, 771, 390, 345):
            page.set_viewport_size({"width": w, "height": 844})
            page.wait_for_timeout(80)
            fits()
            if w == 390:
                page.screenshot(path=str(dest / "mobile.png"), full_page=True)
        assert not errors and not network, (errors, network)
        record = dict(
            arms=arms,
            pairs=comps,
            chart_views=tested,
            external=len(network),
            errors=errors,
            chromium=b.version,
        )
        (dest / "browser.json").write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
        b.close()


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]))
