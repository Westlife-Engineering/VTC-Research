"""Recheck ON registrations, hashes and pilot replay; retain raw tables in their Run directories."""
import csv,io,json,sys
from kernels.export import RESULT,verified
from repairqa.export import verify

def main():
    ids=sys.argv[1:]
    assert ids and ids==sorted(set(ids))
    lines=['# ON · 运行索引','','每条 gpu39 登记含完整命令、父链、源码快照、模型和数据版本、样本清单与仓外原件路径。','',
           '|阶段|登记|状态|耗时 s|GPU·h|','|---|---|---|---:|---:|']
    hours=0.
    early={}
    names=set()
    failed=[]
    for uid in ids:
        r=json.loads((RESULT/'runs'/(uid+'.json')).read_bytes())
        tag,status=r['tag'],r['status']
        assert tag.startswith(('ON00-','ON01-','ON02-')) and uid==r['run_id']
        assert 'temporalqa/' in r['command'] and tag not in names
        names.add(tag)
        root,files=verify(r)
        hours+=r['gpu_hours']
        lines.append(f"|{tag}|[{uid}](../runs/{uid}.json)|{status}|{r['acceptance']['wall_s']:.1f}|{r['gpu_hours']:.5f}|")
        if status!='passed':
            failed.append(uid)
            continue
        for p in r['parent_run_ids']:
            if p in failed:failed.remove(p)
        for key in files:
            if not key.endswith('.csv'):continue
            t=csv.DictReader(io.StringIO(verified(root/key,files[key]).decode()))
            assert set(t.fieldnames).isdisjoint({'ticket','sha256','raw','reply','id','tokens'})
            if tag=='ON01-score-y':
                early[key]=list(t)
            if tag.startswith('ON01-score-all') and key!='matched.csv' and not key.endswith('_period.csv'):
                field,token={'check.csv':('part','pilot'),'collision.csv':('block','0')}.get(key,('group','Y'))
                assert early.pop(key)==[row for row in t if row[field]==token]
    assert not early and not failed
    lines+=['',f'共 {len(ids)} 项，合计 {hours:.5f} GPU·h，含失败。登记、源码和全部仓外产物均已校验摘要。',
            '', '## 原件和表格','','以下文件在相应登记的 `artifact_uri`。逐图回答、提示和图序记录保留仓外。',
            '', '- ON00 的 `queries.jsonl` 是推理清单，`targets.jsonl` 是评判键，`groups.csv` 给出分组。',
            '- ON01 先导重试与另两色的 `orders.jsonl`、`single.json` 保留生成词元、第一步分数、停止原因、视觉和位置摘要。先导接口中断保留 `stdout.log`，没有用于评分。',
            '- ON01-score-all 逐行复核首组评分，`answers.csv` 给出逐次回答，`swaps.csv` 给出改序对照，`position.csv` 为严格序位成绩，`comparison.csv` 按互换对给出两处同对数量、四答全对与首步和方向的配对净变化。这两表的 `_period.csv` 版采用允许句号口径。`cost.csv` 是读出量，`matched.csv` 给出同题增失。另有 `check.csv` 和 `collision.csv` 的重放、内容与序位负控核对。',
            '- ON02 的 `decisions.jsonl` 保留各组视觉、非视觉、内容和位置摘要与回答。两份 ON02 评分各有 `check.csv`、`answers.csv`、`swaps.csv`、`position.csv`、`cost.csv` 及同题增失 `delta.csv`。另两色核验的 `compression.csv` 比较同题原生和压缩。ON02 的 space 指只用多图的空间偏移，和 ON01 的同名布局分列。',
            '', '复核入口为 [export.py](../../temporalqa/export.py)，按本表顺序传入全部登记 ID。', '']
    (RESULT/'temporalqa'/'RUNS.md').write_text('\n'.join(lines))
if __name__=='__main__':main()
