"""Make the source tables and paired Fourier effects from checked results."""
import csv
from seven import OUT, ALL, AVERAGE, COLUMNS, data
from stats import markdown_table, tokens, ARM_NAMES

NAMES=['判别','缺陷分类','定位','描述','缺陷分析','物体分类','物体分析','七项均分']


def load(name):
    with (OUT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def table(source):
    values={r['arm']:r for r in load('official_scores') if r['source']==source}
    counts={r['arm']:r for r in load('task_results') if r['parser']=='fixed' and r['task']==AVERAGE
            and r['source']==source}
    return markdown_table(['配置','参考','待检','合计',*NAMES,'答对','无效','题数'],[
        [a,*tokens(a).values(),*[f'{float(values[a][c]):.2f}' for c in COLUMNS],
         *(counts[a][k] for k in ('correct','invalid','n'))] for a in ARM_NAMES])


def paired(a,b):
    rows={r['task']:r for r in load('paired_comparison') if r['source']=='ALL' and
          r['parser']=='fixed' and r['candidate']==a and r['reference']==b}
    return markdown_table(['任务','题数','改对','改错','共同答对','共同答错','差值 pp','95% 区间'],[
        [name,*(r[k] for k in ('n','wrong_to_right','right_to_wrong','both_correct','both_wrong')),
         f'{float(r["estimate"]):+.2f}',f'[{float(r["ci95_low"]):+.2f}, {float(r["ci95_high"]):+.2f}]']
        for name,r in zip(NAMES,[rows[t] for t in (*ALL,AVERAGE)])])


if __name__=='__main__':
    with (OUT/'tables.md').open('w') as f:
        print('# 七任务官方成绩与 Fourier 配对\n\n[报告和口径](../../MMAD7-REPORT.md) · '
              '[所有配置和来源的配对](paired_comparison.csv)\n\n'
              '参考、待检和合计均为第一层语言模型的视觉行数。任务成绩为百分比。'
              '判别在每个来源内按路径正常与异常等权，其余任务按题计分。总表等权平均四来源。',file=f)
        for source in ['ALL',*data.SOURCES]:
            print(f'\n## {source}\n\n'+table(source),file=f)
        print('\n## 配对变化\n\n前者减后者。改对、改错按原题计数，区间用 2,000 次待检图分层重抽。',file=f)
        for a,b in [('O-F','Z-F'),('C-F','O-F'),('C-F','Z-F'),('Z-F','Z-V'),('O-F','O-V'),
                    ('C-F','Z-V'),('C-F','C-D'),('C-F','C-S')]:
            print(f'\n### {a} − {b}\n\n'+paired(a,b),file=f)
