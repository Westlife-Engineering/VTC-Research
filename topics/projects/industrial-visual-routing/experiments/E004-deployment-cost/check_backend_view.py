"""Check the offline cost explorer under all valid metric, cost, scale and backend choices."""

from pathlib import Path
from playwright.sync_api import sync_playwright
import sys, json


def check(path):
    with sync_playwright() as pw:
        engine = pw.chromium.launch(
            headless=True, args=["--disable-gpu", "--disable-background-networking"]
        )
        p = engine.new_page(offline=True, viewport=dict(width=1320, height=1040))
        p.set_default_timeout(5000)
        errors = []
        external = []
        p.on("pageerror", lambda e: errors.append(str(e)))
        p.on("request", lambda r: external.append(r.url) if not r.url.startswith("file:") else None)
        p.goto(path.as_uri())
        assert not errors, errors
        control = p.locator

        def fits():
            assert p.evaluate("document.documentElement.scrollWidth<=innerWidth")
            assert not p.evaluate(
                r"/\[object Object\]|undefined|NaN|Infinity/.test(document.body.innerText)"
            )

        fits()
        result = p.evaluate("""() => {
          let views=0, rows=0;
          for(const s of ["3B","7B"])for(const d of Object.keys(payload.sets[s])){
            $("scale").value=s;$("dataset").value=d;setup();
            for(const b of ["eager","sdpa"])for(const q of [...$("quality").options])for(const c of [...$("cost").options]){
              $("backend").value=b;$("quality").value=q.value;$("cost").value=c.value;render();
              const cells=[...$("table").tBodies[0].rows];
              if(cells.length!==(s==="3B"?5:15)||cells.length!==$("scatter").querySelectorAll(".point").length)throw Error("cohort");
              for(const el of cells){
                const code=el.cells[0].innerText;
                const r=selected().find(a=>a.a===code);
                if(!r||el.cells[1].innerText!==pc(r.q[q.value].eager)+"%"||
                   el.cells[5].innerText!==rel(r.c[c.value].sdpa))throw Error("table value changed");
                rows++;
              }
              if(/NaN|undefined|Infinity/.test(document.body.innerText))throw Error("invalid text");
              views++;
            }
          }
          return {views,rows}
        }""")
        assert result == dict(views=180, rows=1800)
        control("#reset").click()
        assert control("#focus").inner_text() == "Q"
        control("button[data-arm=C]").click()
        assert control("#focus").inner_text() == "C"
        control("g[data-name=D]").focus()
        p.keyboard.press("Enter")
        assert control("#focus").inner_text() == "D"
        control("#limit").focus()
        p.keyboard.press("Home")
        assert control("#card .warn").count() == 1
        control("#scale").select_option("7B")
        control("#method").select_option("LD")
        control("#cost").select_option("decision")
        control("#dataset").select_option("TRODO")
        assert control("#cost").input_value() == "ttft" and not control("#fpr").is_visible()
        for w in (1110, 800, 390, 335):
            p.set_viewport_size(dict(width=w, height=850))
            fits()
            control("#reset").click()
            fits()
        assert not external and not errors, (external, errors)
        result.update(chromium=engine.version, external=len(external), errors=errors)
        engine.close()
        return result


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1]))))
