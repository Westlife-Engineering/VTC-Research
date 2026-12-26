"""Optional UI regression with an existing local Chromium installation and Playwright."""
from pathlib import Path
import argparse

from playwright.sync_api import sync_playwright


def check(path, capture=None):
    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(headless=True, args=['--disable-gpu', '--disable-dev-shm-usage'])
        page = browser.new_page(viewport={'width': 1200, 'height': 1024}, offline=True)
        errors = []
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.on('request', lambda req: errors.append(req.url) if not req.url.startswith('file:') else None)
        page.goto(path.resolve().as_uri(), wait_until='load')
        assert not errors, errors
        assert page.locator('#effects button').count() >= 1
        for width in (1200, 390):
            page.set_viewport_size({'width': width, 'height': 960})
            assert page.evaluate('document.body.scrollWidth <= innerWidth')
            alignment = page.evaluate("""()=>{
                const mid=el=>{let r=el.getBoundingClientRect();return r.x+r.width/2};
                return mid(document.querySelector('.axis span:nth-child(2)'))-mid(document.querySelector('.track'));
            }""")
            assert abs(alignment) < 1, (width, alignment)
            if capture:
                page.screenshot(path=capture/f'explorer-{width}.png', full_page=True)
        page.locator('#effects button').last.click()
        assert page.locator('#category').input_value() == page.locator('#effects button').last.get_attribute('data-class')
        states = page.evaluate("""()=>{
            let total=0;
            for(const st of Object.keys(data.stages)){
                by('stage').value=st;render();
                for(const layer of Object.keys(data.stages[st])){
                    by('layer').value=layer;render();
                    for(const pair of Object.keys(data.stages[st][layer].pairs)){
                        by('pair').value=pair;render();
                        if (by('pair').value!==pair)throw Error('pair '+pair);
                        for(const opt of [...by('metric').options]){
                            by('metric').value=opt.value;render();
                            if (!by('effects').querySelector('button') || !by('arms').querySelector('tbody tr') ||
                                !by('category').value || /NaN|undefined|null/.test(
                                by('effects').textContent+by('arms').textContent+by('counts').textContent)){
                                throw Error([st,layer,pair,opt.value].join('/'));
                            }
                            total++;
                        }
                    }
                }
            }
            return total;
        }""")
        assert not errors, errors
        print(states, 'offline stage / reader / pair / metric combinations verified')
        browser.close()


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('html', type=Path)
    cli.add_argument('--capture', type=Path)
    args = cli.parse_args()
    check(args.html, args.capture)
