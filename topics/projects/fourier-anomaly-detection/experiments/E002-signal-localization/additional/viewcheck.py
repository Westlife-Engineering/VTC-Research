"""Exercise the offline tables and paired interval controls in headless Chromium."""
import argparse
import csv
import gzip
import sys
from pathlib import Path

sys.path.insert(0,str(Path.home()/'vtc-envs/fad-e002/display'))
from playwright.sync_api import sync_playwright

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('html',type=Path)
    parser.add_argument('screens',type=Path)
    parser.add_argument('--complete',action='store_true')
    opt=parser.parse_args()
    opt.screens.mkdir(parents=True,exist_ok=True)
    requests,errors=[],[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(args=['--disable-gpu','--disable-software-rasterizer'])
        page=browser.new_page(viewport={'width':1440,'height':950},device_scale_factor=1)
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.on('request',lambda r:requests.append(r.url))
        page.goto(opt.html.resolve().as_uri(),wait_until='load')
        assert not errors,errors
        page.evaluate('document.fonts.ready')
        page.screenshot(path=str(opt.screens/'opening.png'),full_page=True)
        studies=page.evaluate('keys')
        assert len(studies)==8 if opt.complete else 0<len(studies)<=8
        views,checks,displayed,class_counts=0,0,0,0
        page.click('#breakdown summary')
        for k in studies:
            page.click('#studies [data-id="'+k+'"]')
            assert page.input_value('#view')==('1' if k=='dispersion' else '0')
            if k=='binding':
                assert page.locator('#methods tr[data-m*="perm"]').count()==0
                page.select_option('#role','auxiliary')
                assert page.locator('#methods tr[data-m*="perm"]').count()==54
                page.select_option('#role','active')
            if opt.complete:
                values=page.evaluate("() => Object.fromEntries(Object.entries(db[current].arms).map(([a,d])=>[a,Object.fromEntries(d.rows.map(r=>[r.m,r.cl]))]))")
                categories=page.evaluate("db[current].classes")
                assert len(categories)==len(set(categories))==7
                with gzip.open(opt.html.parent/k/'tables/class_metrics.csv.gz','rt',encoding='utf8') as f:
                    unique=set()
                    for row in csv.DictReader(f):
                        a,m,area,category=(row[x] for x in ('arm','method','area','category'))
                        assert (a,m,area,category) not in unique
                        unique.add((a,m,area,category))
                        for v in {'5':[2],'10':[0,1],'20':[3]}[area]:
                            item=row['gated_coverage' if v==1 else 'coverage']
                            shown=values[a][m][v][categories.index(category)]
                            if item:
                                assert abs(shown-float(item)*100)<1e-6
                            else:
                                assert shown is None
                            class_counts+=1
                    assert len(unique)==sum(len(v) for v in values.values())*3*7
            page.fill('#filter','__nonexistent__')
            assert page.locator('#methods tr[data-m]').count()==0
            page.fill('#filter','')
            for arm in 'LMHN':
                page.click('#arms [data-id="'+arm+'"]')
                page.select_option('#role','all')
                if opt.complete:
                    with (opt.html.parent/k/'main.csv').open() as handle:
                        raw=[r for r in csv.DictReader(handle) if r['arm']==arm]
                    assert len(raw)==page.locator('#methods tr[data-m]').count()
                for view in range(4):
                    page.select_option('#view',str(view))
                    page.select_option('#order','0')
                    shown=page.eval_on_selector_all('#methods tr[data-m]',
                                  '(rs)=>rs.map(r=>[r.dataset.m,r.querySelector(".value").textContent])')
                    points=[float(v) for m,v in shown if v!='—']
                    assert len(points)>3 and points==sorted(points,reverse=True)
                    if opt.complete and view<2:
                        by_method=dict(shown)
                        for r in raw:
                            item=r['gated_coverage' if view else 'coverage']
                            value=by_method[r['method']]
                            if item:
                                assert abs(float(value)-float(item)*100)<.005001,(r,value)
                            else:
                                assert value=='—'
                            checks+=1
                    rows=page.evaluate("""() => {
                       let n=0;
                       for (const r of listed) {
                         pick=r.m; detail();
                         const items=[...document.querySelectorAll('#material tbody tr')];
                         const compare=section().rows[Number($('versus').value)];
                         if(items.length!==7||!$('breakdown').open)throw Error('classes');
                         for(let j=0;j<7;j++){
                           if(items[j].cells[2].textContent!==pc(r.cl[view][j]))throw Error('class value');
                           if(compare&&items[j].cells[3].textContent!==pc(compare.cl[view][j]))throw Error('opponent');
                         }
                         const rows=[...document.querySelectorAll('.pair tbody tr')];
                         const idx=section().rows.indexOf(r);
                         const own=section().pairs.filter(p=>p[0]===idx);
                         const tests=own.length?own:section().pairs.filter(p=>p[1]===idx);
                         if(rows.length!==tests.length)throw Error('pair count');
                         let eligible=tests.filter(p=>p[3][view].length>3).length;
                         if(eligible!==document.querySelectorAll('.pair tbody .track').length)throw Error('support');
                         if(/undefined|NaN|null|Infinity/.test(document.querySelector('aside').textContent))throw Error(r.m);
                         n+=tests.length;
                       }
                       pick=listed[0].m; detail(); return n;
                    }""")
                    displayed+=rows
                    views+=1
                page.select_option('#view','0')
                page.select_option('#role','active')
            page.select_option('#order','m')
            for width in [390,820,1280]:
                page.set_viewport_size(dict(width=width,height=862))
                assert page.evaluate('document.body.scrollWidth<=window.innerWidth'),(k,width)
            if k in ('dispersion','frequency'):
                page.click('#studies [data-id="'+k+'"]')
                page.screenshot(path=str(opt.screens/(k+'.png')),full_page=True)
            if k=='frequency':
                page.fill('#filter','FPhaseChromaSum')
                page.select_option('#versus',label='Q06')
                assert '与 Q06' in page.locator('#material').inner_text()
                page.locator('#breakdown').screenshot(path=str(opt.screens/'classes.png'))
        page.click('#studies [data-id="extension"]')
        page.click('#arms [data-id="N"]')
        page.select_option('#role','all')
        page.fill('#filter','Lattice')
        page.locator('#methods [data-m=Lattice] button').click()
        assert '只列计数' in page.locator('#comparisons').inner_text()
        page.fill('#filter','BEMD')
        page.locator('#methods [data-m=BEMD] button').click()
        page.set_viewport_size(dict(width=390,height=844))
        assert page.evaluate('document.body.scrollWidth<=window.innerWidth')
        page.screenshot(path=str(opt.screens/'mobile.png'),full_page=True)
        if opt.complete:
            for url in page.eval_on_selector_all('a','items=>items.map(a=>a.getAttribute("href"))'):
                assert (opt.html.parent/url).is_file(),url
        assert not errors and all(url.startswith('file://') for url in requests),(errors,requests)
        print('passed',views,'views',displayed,'pair instances',checks,'CSV matches',class_counts,'class rate checks',len(requests),'local requests')
        browser.close()

if __name__=='__main__':
    main()
