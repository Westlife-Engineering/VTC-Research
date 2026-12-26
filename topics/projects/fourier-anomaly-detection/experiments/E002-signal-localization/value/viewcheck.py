"""Exercise all offline review controls via a local pipe and a temporary browser profile."""
from __future__ import annotations

import argparse
import base64
from contextlib import contextmanager
import itertools
import json
import os
from pathlib import Path
import select
import subprocess
import tempfile
import time

BASE=Path.home()/'blender-toolkit/runtime'
PAGE=Path(__file__).resolve().parents[1]/'results/value-review.html'


@contextmanager
def browser():
    with tempfile.TemporaryDirectory(prefix='e002-view-',dir='/tmp') as tmp:
        scratch=Path(tmp)
        env=dict(os.environ)
        fonts=BASE/'cjk/usr/share/fonts'
        if fonts.exists():
            cfg=scratch/'fonts.conf'
            cfg.write_text(f'<fontconfig><include>/etc/fonts/fonts.conf</include><dir>{fonts}</dir>'
                           f'<cachedir>{scratch}/fc-cache</cachedir></fontconfig>')
            env['FONTCONFIG_FILE']=str(cfg)
        env.update(HOME=tmp,TMPDIR=tmp,XDG_CACHE_HOME=str(scratch/'cache'),CUDA_VISIBLE_DEVICES='')
        client_input,send=os.pipe()
        receive,client_output=os.pipe()
        args=['bash','-c','exec 3<&"$1" 4>&"$2"; shift 2; exec "$@"','review',
              str(client_input),str(client_output),str(BASE/'chrome-headless-shell-linux64/chrome-headless-shell'),
              '--disable-gpu','--disable-background-networking','--disable-sync','--no-first-run','--no-sandbox',
              '--disable-dev-shm-usage','--lang=zh-CN','--remote-debugging-pipe',
              '--host-resolver-rules=MAP * ~NOTFOUND','--user-data-dir='+str(scratch/'profile'),'about:blank']
        worker=subprocess.Popen(args,env=env,cwd=tmp,pass_fds=(client_input,client_output),stdout=subprocess.DEVNULL)
        os.close(client_input)
        os.close(client_output)
        pending=bytearray()
        issues=[]
        serial=itertools.count(1)
        def api(method,params=None,local=True):
            num=next(serial)
            command=dict(id=num,method=method,params=params or {})
            if local:
                command.update(sessionId=session)
            buf=json.dumps(command).encode()+b'\0'
            while buf:
                buf=buf[os.write(send,buf):]
            while True:
                while 0 not in pending:
                    if not select.select([receive],[],[],15)[0]:
                        raise TimeoutError(method)
                    block=os.read(receive,1<<16)
                    if not block:
                        raise RuntimeError('browser stopped')
                    pending.extend(block)
                length=pending.index(0)
                msg=json.loads(pending[:length])
                del pending[:length+1]
                if msg.get('method')=='Runtime.exceptionThrown':
                    issues.append(msg['params'])
                if msg.get('id')==num:
                    if 'error' in msg:
                        raise RuntimeError(msg['error'])
                    return msg.get('result',{})
        def js(code,*args):
            expr='(function(){'+code+'}).apply(null,'+json.dumps(args)+')'
            result=api('Runtime.evaluate',dict(expression=expr,returnByValue=True,awaitPromise=True))
            if 'exceptionDetails' in result:
                raise RuntimeError(str(result['exceptionDetails'])[:1000])
            return result['result'].get('value')
        try:
            print(api('Browser.getVersion',local=False)['product'])
            pages=[x for x in api('Target.getTargets',local=False)['targetInfos'] if x['type']=='page']
            target=pages[0]['targetId'] if pages else api('Target.createTarget',{'url':'about:blank'},False)['targetId']
            session=api('Target.attachToTarget',dict(targetId=target,flatten=True),False)['sessionId']
            api('Runtime.enable')
            api('Page.enable')
            yield api,js,issues
        finally:
            try:
                api('Browser.close',local=False)
            finally:
                try:
                    worker.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    worker.terminate()
                    worker.wait(timeout=5)
                finally:
                    os.close(send)
                    os.close(receive)


def check(screenshots):
    assert PAGE.is_file()
    if screenshots:
        screenshots.mkdir(parents=True,exist_ok=False)
    with browser() as (api,js,issues):
        def save(key):
            if screenshots:
                data=api('Page.captureScreenshot',dict(format='png'))['data']
                (screenshots/(key+'.png')).write_bytes(base64.b64decode(data))
        api('Page.navigate',{'url':PAGE.as_uri()})
        for _ in range(90):
            if js("return location.protocol==='file:' && document.readyState==='complete'"):
                break
            time.sleep(.1)
        assert not issues,issues
        assert js('return document.querySelectorAll("nav button").length')==8
        for w,h in [(1310,970),(386,820)]:
            api('Emulation.setDeviceMetricsOverride',dict(width=w,height=h,deviceScaleFactor=1,mobile=w<500))
            counts=[]
            configurations=0
            for i in range(8):
                js('document.querySelectorAll("nav button")[arguments[0]].click()',i)
                n=js('return document.querySelectorAll("#content tbody tr").length')
                assert n>0,(i,n)
                counts.append(n)
                if not i:
                    assert js('return document.querySelectorAll(".card").length')==2
                    assert js('return document.querySelectorAll(".tag.no").length')==1
                    assert js('return document.querySelector(".card .big").innerText.includes("+6.22")')
                if i in (0,1,2,7):
                    save(f'{w}-{i}')
                cases,visited=js('''
                    const failures=[];
                    let visited=0;
                    const test=()=>{
                        visited++;
                        const text=document.querySelector("#content").innerText;
                        if(!text || /undefined|NaN|Infinity|@@DATA@@/.test(text) ||
                           document.documentElement.scrollWidth>window.innerWidth+1 ||
                           document.querySelectorAll("nav [aria-pressed=true]").length!==1)
                           failures.push(text.slice(0,120));
                        for(const table of document.querySelectorAll("#content table")){
                            const width=table.tHead.rows[0].cells.length;
                            if(!table.tBodies[0].rows.length ||
                               [...table.tBodies[0].rows].some(row=>row.cells.length!==width))
                               failures.push(table.innerText.slice(0,120));
                        }
                    };
                    const selects=[...document.querySelectorAll("select")];
                    const traverse=i=>{
                        if(i===selects.length){
                            if(i)selects[i-1].dispatchEvent(new Event("change"));
                            test();return
                        }
                        const s=selects[i],initial=s.value;
                        for(const v of s.options){s.value=v.value;traverse(i+1)}
                        s.value=initial;
                    };
                    traverse(0);
                    if(selects.length)selects[0].dispatchEvent(new Event("change"));
                    return [failures,visited]
                ''')
                assert not cases,(w,i,cases[:1])
                configurations+=visited
            assert counts==[42,21,16,38,24,10,41,10],counts
            assert configurations==1+7+6*4+15*4*5+4+2*4+2+3*2*7,configurations
            print('viewport',w,h,'default data rows',counts,'combinations',configurations)
        assert js('return performance.getEntriesByType("resource").length')==0
        assert not issues,issues
        print('all tabs and controls exercised at two widths')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--screenshots',type=Path)
    check(parser.parse_args().screenshots)
