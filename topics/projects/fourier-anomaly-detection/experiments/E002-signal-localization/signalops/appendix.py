"""Source-driven comparison tables for the bounded E002 study."""
import math

import pandas as pd

from .figures import CATEGORIES, number
from .provenance import ARMS, ROOT, read


class Tables:
    def __init__(self):
        self.rows=[]

    def lines(self,*rows):
        self.rows.extend([*rows,''])

    def section(self,title,heading):
        self.lines('## '+title, '',heading)

    def table(self,header,rows):
        def row(values):
            assert len(values)==len(header)
            return '| '+' | '.join(map(str,values))+' |'
        self.lines(row(header),row(['---']+['---:']*(len(header)-1)),*(row(x) for x in rows))

    def save(self,path):
        path.write_text('\n'.join(self.rows),encoding='utf8')


def diff(x):
    return number(x,True)


def split_detail(study):
    """Class-level changes with descriptive counts when few independent pairs change."""
    dest=study.target
    df=study.classes
    main=study.main
    c=df[(df.area==10)&(df.hot==1)&(df.ref=='main')].set_index(['arm','method','category'])
    lib=study.primary.set_index(['arm','method','db'])
    paired=pd.read_csv(study.path/'supplement'/'class-contrasts.csv')
    data=paired.set_index(['arm','method','control','category'],verify_integrity=True)
    byclass=c.loc[(slice(None),slice(None),slice(None)),:].reset_index().drop_duplicates('category').sort_values(['db','category'])
    roster=study.scored('roster.csv')
    config=read(ROOT/'meta/inputs.json')
    counts={r['category']:r for r in config['counts'] if r['stage']==study.stage}
    label={'P2a':'首轮三类','P2b':'开发七类','P3':'冻结复核'}[study.stage]
    doc=Tables()
    doc.lines(f'# {study.stage} · {label}逐类对照','',
              '以下均为本机测量。每档分别列单图 Q 和单参考 R。差值为候选减简单对手，单位为百分点。各库、类别只跟踪同一对方法，不另选方法。')
    if study.stage=='P2a':
        doc.lines('**仅作描述。** Real-IAD 只有一个类，八对方法用于展示首轮结果。没有据此筛选算子、参数或档位。首轮查询包含在 P2b 中。')
    doc.section('共同支持','同一场景的光照等权，Real-IAD 仅用 C1。各类的整数分母及全部基础方法的分子可在[逐类表](by-class.csv)核对。')
    doc.table(['类','查询图','正常图','异常图','微小图','微小组','微小区域','校准图','计时组'],
              [[CATEGORIES[r.category],*[counts[r.category][k] for k in ('n','normal','anomaly','tiny','tiny_groups')],
                int(roster[roster.category.eq(r.category)&roster.kind.eq('tiny')].regions.sum()),
                counts[r.category]['cal'],counts[r.category]['timed']] for r in byclass.itertuples()])
    doc.section('两库与两种权限','候选和对手的绝对覆盖率、完全漏窗率均为百分数。每个库内先算组均值，再对类等权。百分数由未舍入的原值计算。')
    rows=[]
    for r in main.itertuples():
        for db in ['a2','real','equal-db']:
            a=lib.loc[r.arm,r.candidate,db]
            b=lib.loc[r.arm,r.opponent,db]
            rows.append([f'{r.arm} {r.candidate}/{r.opponent}',{'a2':'A2','real':'Real-IAD','equal-db':'等权'}[db],
                         number(a.coverage),number(b.coverage),diff(a.coverage-b.coverage),
                         number(a.miss),number(b.miss),diff(a.miss-b.miss)])
    doc.table(['比较','范围','候选覆盖','对手覆盖','覆盖 Δ','候选漏窗','对手漏窗','漏窗 Δ'],rows)
    doc.section('每类配对变化','格内为独立组的覆盖提高数 / 下降数。至少五个组有变化时，括号内另列该类覆盖差。持平数为本类微小组数减去提高、下降两项。')
    for family in 'QR':
        keys=list(main[main.family.eq(family)].itertuples())
        rows=[]
        for r in byclass.itertuples():
            name=CATEGORIES[r.category]
            line=[name]
            for key in keys:
                rec=data.loc[(key.arm,key.candidate,key.opponent,r.category)]
                x,y=int(rec.groups_up),int(rec.groups_down)
                suffix=f' ({diff(rec.delta)})' if x+y>=5 else ''
                line.append(f'{x}/{y}{suffix}')
            rows.append(line)
        doc.table(['类']+[f'{r.arm} {r.candidate}/{r.opponent}' for r in keys],rows)
    doc.section('逐类的原始图数和区域数',
                '同一格先给候选数，后给对手数，括号为共同分母。覆盖数按原始区域计，完全漏窗及微小开窗按微小图计，误开按正常图计。'
                '区域数直接相除与按图、组、类和库等权的主指标不同。')
    rows=[]
    for r in main.itertuples():
        for category in byclass.category:
            a=c.loc[r.arm,r.candidate,category]
            b=c.loc[r.arm,r.opponent,category]
            def counts_pair(num,den):
                assert a[den]==b[den]
                return f'{int(a[num])} / {int(b[num])} ({int(a[den])})'
            rows.append([f'{r.arm} {r.candidate}/{r.opponent}',CATEGORIES[category],
                         counts_pair('tiny_regions_covered_50_draws','tiny_regions_scored'),
                         counts_pair('tiny_complete_miss_draws','tiny_images_scored'),
                         counts_pair('tiny_open_images','tiny_images_scored'),
                         counts_pair('false_open_images','normal_images_calibrated')])
    doc.table(['比较','类','覆盖区域','完全漏窗','微小开窗','正常误开'],rows)
    weak=study.table('weak_class_sensitivity')
    if not weak.empty:
        subset=weak[weak.relation.isin(['main','main-gated'])&weak.metric.isin(['coverage','gated_coverage','miss'])]
        doc.section('去掉弱类再算','每次只删一个微小组不足五组的类，所属库内的其余类重新等权。差值从正到负或从负到正都按反向登记，原比较不变。')
        metrics={'coverage':'固定窗覆盖','miss':'完全漏窗','gated_coverage':'按需覆盖'}
        doc.table(['比较','指标','去掉类别','该类组数','完整差','剔除后差','反向'],
                  [[f'{r.arm} {r.method}/{r.opponent_method}',metrics[r.metric],CATEGORIES[r.category],r.paired_groups,
                    diff(r.full_delta),diff(r.without_class_delta),'是' if r.reversal else '否'] for r in subset.itertuples()])
    doc.section('固定窗质量与计时','每格先列候选再列对手。覆盖、首窗覆盖、完全漏窗、像素 AP 和图级 AUROC 均为百分数。计时单位为 ms，基于相同抽样组的四轮单图墙钟时间。')
    fixed=[]
    gating=[]
    measures=study.base.set_index(['arm','method'])
    for r in main.itertuples():
        a=measures.loc[r.arm,r.candidate]
        b=measures.loc[r.arm,r.opponent]
        name=f'{r.arm} {r.candidate}/{r.opponent}'
        def pair(k):
            return f'{number(a[k])} / {number(b[k])}'
        fixed.append([name,*[pair(k) for k in ('coverage','first','miss','ap','iauroc')],
                      f'{a.p50_ms:.1f} / {b.p50_ms:.1f}',f'{a.p95_ms:.1f} / {b.p95_ms:.1f}'])
        assert a.tiny_images_scored==b.tiny_images_scored and a.normal_images_calibrated==b.normal_images_calibrated
        gating.append([name,*[pair(k) for k in ('gated_coverage','gated_actual','tiny_open','false_open')],
                       f'{int(a.tiny_open_images)} / {int(b.tiny_open_images)}',
                       f'{int(a.false_open_images)} / {int(b.false_open_images)}',
                       f'{a.saved_windows:.2f} / {b.saved_windows:.2f}'])
    doc.table(['比较','覆盖','仅首窗','完全漏窗','像素 AP','I-AUROC','P50','P95'],fixed)
    doc.section('独立校准的按需开窗',
                f'微小图分母为 {int(a.tiny_images_scored)}，正常图分母为 {int(a.normal_images_calibrated)}。'
                '前四列为两库等权百分数。图数是未加权整数，平均省窗数以所有图为分母。不开窗的微小图计零覆盖。')
    doc.table(['比较','门控覆盖','实占面积','微小开窗','正常误开','开窗微小图','误开正常图','平均省窗数'],gating)
    doc.lines('[逐项比较和确认条件](comparisons.csv) · [正常组新增误开](new-false-opens.csv) · [完整配对区间与计数](tables/paired_metrics.csv.gz)')
    doc.save(dest/'DETAILS.md')


def diagnostics(study,confirm):
    doc=Tables()
    size=study.accept['metrics']
    doc.lines('# 机制、参考与参数复核','',
              f"本机测量。P2b 在同一组 {size['tiny_images']} 张微小图、{size['tiny_groups']} 个独立组上作比较。P3 只复核随冻结候选保留的机制。所有机制、参数和敏感性结果均为探索性。")
    doc.section('机制对照的覆盖差','正值表示左侧方法覆盖更高，单位为百分点。括号内为提高组数 / 下降组数。少于五个组变化或区间退化时只列计数。短横线表示该档未安排该比较。')
    for study_case in [study,confirm]:
        s=study_case.stage
        df=study_case.paired
        df=df[df.relation.isin(['mechanism','registration'])&df.metric.eq('coverage')]
        doc.lines('### '+s,'',f'[逐图增减、组增减和区间]({s}/mechanisms.csv) · [全部覆盖与漏窗对照]({s}/tables/paired_metrics.csv.gz)')
        rows=[]
        for (op,baseline),table in df.groupby(['method','opponent_method']):
            values={r.arm:((diff(r.delta)+' ') if r.status=='eligible' else '')+
                    f'({r.group_increased}/{r.group_decreased})' for r in table.itertuples()}
            rows.append([f'{op} − {baseline}',*[values.get(a,'—') for a in ARMS]])
        doc.table(['同档配对',*ARMS],rows)
    df=study.macro
    main=df[df.db.eq('equal-db')&df.ref.eq('main')]
    data=main.set_index(['method','arm','area','hot'],verify_integrity=True)
    def coverage(m,area=10,hot=1):
        return [number(data.loc[(m,a,area,hot),'coverage']) for a in ARMS]
    doc.section('先看固定频带','B1 为 [1/32, 1/8)，B2 为 [1/8, 1/4)，B3 为 [1/4, √2/2]。单位是每个有效像素的周期数。表中为独立定位覆盖率（%）。不同方法各自在当前档对整幅图计算，不按 GT 选带。')
    doc.table(['方法',*ARMS],[[m,*coverage(m)] for m in ['Q08_low','Q08_b1','Q08_b2','Q08_b3','Q08_union','Q08',
                        'Q09_high','Q09_non_dc','Q09','Q15_b1','Q15_b2','Q15_b3','Q15_mean','Q15']])
    q15=pd.read_csv(study.path/'supplement/Q15-selection.csv')
    rows=[]
    for a in ARMS:
        t=q15[(q15.arm==a)&(q15.width==32)]
        n=int(t.images.sum())
        assert n==study.accept['metrics']['queries']
        def count(col):
            return ' / '.join(str(int(t[t[col]==i].images.sum())) for i in (1,2,3))
        rows.append([a,n,count('rarest_band'),count('strongest_band'),int(t[t.rarest_band!=t.strongest_band].images.sum()),
                     f'{int(t.invalid_windows.sum()):,} / {int(t.windows.sum()):,}'])
    doc.lines('Q15 的 32² 主窗在全体正常与异常图上统计选带。无效窗参与固定分母，零功率按零值处理。')
    doc.table(['档位','图','波动选带 B1/B2/B3','平均功率选带 B1/B2/B3','选带不同图数','无效窗 / 总窗'],rows)
    doc.section('只改一个参数','逐行给出同一参数跑完整七类的覆盖率（%）。括号内为固定主参数。每档共用同一套参数。换窗的 Q15 平均功率对照和 R04 总功率、零位移对照均同步变化。')
    methods=[('Q04 σ（3）',['Q04_s1','Q04_s2','Q04','Q04_s4','Q04_s8','Q04_s16']),
             ('Q09 窗边（16）',['Q09_w8','Q09','Q09_w32','Q09_w64']),
             ('Q14 波长（4、8、16）',['Q14','Q14_extended'])]
    for m,names in [('Q15',('','_mean')),('R04',('','_total','_zero','_total_zero'))]:
        methods.append((m+' 窗边（32）',[m+('' if w==32 else f'_w{w}')+n for w in (16,32,64,128) for n in names]))
    for name,variants in methods:
        doc.table([name,*ARMS],[[m,*coverage(m)] for m in variants])
    doc.section('面积与热点比例','候选和对手保持不变。格内是各自覆盖率之差（百分点）。面积变化时热点比例为 1%，热点变化时面积上限为 10%。区域仍需至少一半入窗。')
    rows=[]
    for r in study.main.itertuples():
        vals=[]
        for area,hot in ((5,1),(10,1),(20,1),(10,.1),(10,.5),(10,2)):
            vals.append(diff(data.loc[(r.candidate,r.arm,area,hot),'coverage']-data.loc[(r.opponent,r.arm,area,hot),'coverage']))
        rows.append([f'{r.arm} {r.candidate}/{r.opponent}',*vals])
    doc.table(['比较','5% 面积','主值','20% 面积','0.1% 热点','0.5% 热点','2% 热点'],rows)
    doc.section('同一候选换一张正常参考','每个设定独立校准。各列均为 R 候选减同档简单对手的覆盖差（百分点）。固定 M 时仍用第一张参考，先映到 M，再匹配查询尺寸。M 对 M 复用。')
    alt=study.table('alternate_reference_comparisons')
    rows=[]
    for a in ARMS:
        t=alt[alt.arm.eq(a)].set_index('ref')
        first=t.iloc[0]
        assert t.ref_paired_tiny_images.eq(study.accept['metrics']['tiny_images']).all()
        rows.append([f'{a} {first.candidate}/{first.opponent}',diff(first.main_same_support_delta),
                     *[diff(t.loc[k,'alternate_delta']) for k in ['ref2','ref3','M']],int(t.reversal.sum())])
    doc.table(['比较','第一张','第二张','第三张','第一张固定 M','反向项数'],rows)
    reg=pd.read_csv(study.path/'supplement/registration.csv')
    reg=reg[reg.ref.eq('main')].groupby('arm').sum(numeric_only=True)
    doc.lines('主参考的配准统计以每张查询一次为单位。失败一律退回零位移。通过且位移为零的项目保留，未计入非零平移列。')
    doc.table(['档位','查询图','失败回退','非零平移','缺陷碰到外露带的图','外露带涉及区域 / 所有区域'],
              [[a,*[int(reg.loc[a,k]) for k in ('n','failed','translated','images_with_exposed_gt')],
                f"{int(reg.loc[a,'exposed_regions'])} / {int(reg.loc[a,'regions'])}"] for a in ARMS])
    lights=pd.read_csv(study.path/'supplement/light-ranking.csv')
    doc.section('同一场景在不同光照下的排序','每格为该类在各个非标准光照与标准光之间，方法覆盖排序的 Spearman 相关系数中位数。Q 和 R 各自比较。只使用同场景配对，场景少于五组时只列组数，平坦排名记缺测。')
    rows=[]
    for (cat,f),sub in lights.groupby(['category','family']):
        def show(a):
            frame=sub[sub.arm.eq(a)&~sub.weak]
            return f'{frame.spearman.median():.2f}' if frame.spearman.notna().any() else '—'
        rows.append([f'{CATEGORIES[cat]} {f}',int(sub.groups.min()),*[show(a) for a in ARMS]])
    doc.table(['类与权限','最少场景',*ARMS],rows)
    doc.lines('[逐光照覆盖与误开](P2b/diagnostics/light.csv.gz) · [厚度、贴边、缺陷数与大图小区域](P2b/diagnostics/strata.csv.gz) · [分通道](P2b/diagnostics/channels.csv.gz) · [周期与邻居](P2b/diagnostics/Q20-period.csv.gz)')
    doc.save(study.out/'DIAGNOSTICS.md')


def cross_detail(studies):
    """Aggregate raw joint counts only, keeping model-dependent denominators explicit."""
    doc=Tables()
    doc.lines('# E001 的独立读出与 E002 的窗','',
              '同一原图、同一档位、同一微小图口径。E001 取块 16 和首张 M 参考，E002 的 Q 不用参考，R 用同档首张参考。两套方法分别还原到原坐标后按相同规则定位。下表是共同成功样本的原始计数。位置互补不能当成模型报警率或联用效果。')
    for s in studies:
        st=s.stage
        if s.cross['status']!='passed':
            doc.section(st+' · 缺少父阶段验收','截至本次封存，父阶段没有可用的已验收记录。未从运行中间件推算交叉结论。')
            continue
        def table(name):
            return pd.read_csv(s.cross_path/(name+'.csv'))
        all_spatial=table('complementarity')
        x=all_spatial
        t=table('tiny_by_model_detection')
        f=table('normal_joint')
        x=x[x.kind.eq('tiny')&x.comparison.eq('fixed_model_M')]
        t=t[t.comparison.eq('fixed_model_M')]
        f=f[f.comparison.eq('fixed_model_M')]
        doc.section(st+' · 共同定位','按当阶段的候选展示。P2a 只作描述。每行分别计数，不同方法、档位、光照或开发阶段之间不能相加。每个区域至少一半像素入窗才算覆盖。峰同区表示模型的原图最高点落在信号覆盖的同一缺陷区域。')
        rows=[]
        subgroups=[]
        for r in s.main.itertuples():
            label=f'{r.arm} {r.candidate}'
            def sub(df):
                return df[df.arm.eq(r.arm)&df.method.eq(r.candidate)]
            counts=sub(x).sum(numeric_only=True)
            if counts.get('localized_images',0)==0:
                rows.append([label,'0 / '+str(int(counts.get('planned_images',0))),*['—']*7])
                continue
            n=int(counts.localized_images)
            denominator=f'{n} / {int(counts.planned_images)}'
            rows.append([label,denominator,*[int(counts[k]) for k in ('localized_groups','regions','regions_signal_only',
                  'regions_model_only','regions_both','regions_neither','same_defect_as_peak')]])
            d=sub(t)
            normals=sub(f)
            readout=[label]
            for name in ('detected','missed'):
                part=d[d.model_detection.eq(name)]
                readout.append(' / '.join(str(int(part[k].sum())) for k in ('images','groups','signal_fully_missed_images')))
            readout.append(' / '.join(str(int(normals[k].sum())) for k in ('images_signal_only','images_model_only','images_both','paired_normal_images')))
            subgroups.append(readout)
        doc.table(['档和方法','有热图 / 应有图','独立组','区域','仅信号','仅模型','共同覆盖','共同漏掉','峰同区'],rows)
        if st=='P2b':
            doc.lines('以下单列单参考候选。每行内的两个方法使用同一张正常参考，前一组把参考取为查询档，后一组双方均固定 M 档参考。M 档两行是同一批结果，不能叠加。')
            rows=[]
            for mode, caption in [('matched_scale','同档'), ('fixed_reference_M_both','固定 M')]:
                subset=all_spatial[all_spatial.kind.eq('tiny')&all_spatial.comparison.eq(mode)]
                for r in s.main[s.main.family.eq('R')].itertuples():
                    rdata=subset[subset.arm.eq(r.arm)&subset.method.eq(r.candidate)]
                    counts=rdata.sum(numeric_only=True)
                    loc=int(counts.localized_images)
                    denominators=[loc, int(counts.localized_groups)]
                    nums=[int(counts[k]) for k in ('regions','regions_signal_only','regions_model_only',
                          'regions_both','regions_neither','same_defect_as_peak')] if loc else ['—']*6
                    rows.append([caption,f'{r.arm} {r.candidate}',*denominators,*nums])
            doc.table(['两边参考','档和方法','图数','组数','区域','仅信号','仅模型','共同覆盖','共同漏掉','峰同区'],rows)
        doc.lines('下表按模型门限拆开。前两列的数依次是图数、组数、其中信号窗完全未碰到缺陷的图数。同场景的不同光照可能分属两个报警子组。最后一列按同一张正常图计算，三项误开互斥。')
        doc.table(['档和方法','模型检出','模型漏检','仅信号误开 / 仅模型 / 共同 / 正常图'],subgroups)
        z=table('transitions')
        if len(z):
            z=z[z.ref.eq('main')]
            counts=[]
            for low,high in zip(ARMS,ARMS[1:]):
                both=z[z.low.eq(low)&z.high.eq(high)]
                if both.empty:
                    continue
                # Show the shared image and group counts once, never pooled over operators.
                n=both.groupby(['method','transition'])[['images','groups']].sum()
                assert n.groupby('transition').nunique().le(1).all().all()
                labels=['new_detection','reverse_miss','both_missed','both_detected']
                totals=n.groupby('transition').first().reindex(labels,fill_value=0)
                counts.append([low+' → '+high,*[f'{int(v.images)} / {int(v.groups)}' for v in totals.itertuples()]])
            if counts:
                doc.lines('模型相邻两档的报警变化，每格为图数 / 独立组数。逐方法的两档覆盖差、双方阈值、分数与余量留在转换表。')
                doc.table(['变化','新检出','反向漏检','两档都漏','两档都中'],counts)
        audit=table('audit')
        names={'fixed_model_M':'模型固定 M，主比较','matched_scale':'R 与模型均同档','fixed_reference_M_both':'R 与模型均固定 M','alternate_reference_id':'R 与模型换同一参考'}
        doc.lines('下表按图、档位、方法和参考设定的组合计数。同一图在不同方法、参考设定下重复出现。仅信号表示缺少对应的成功模型读出，不能算作模型漏检。')
        groups=audit.groupby(['comparison','arm'],sort=False).sum(numeric_only=True)
        cols=['planned','jointly_successful','signal_only','model_only','both_failed',
              'signal_missing_threshold','model_missing_threshold','model_missing_heatmap']
        doc.table(['参考条件','查询档','预期','共同成功','仅信号','仅模型','共同失败','信号缺门限','模型缺门限','模型缺热图'],
                  [[names[name],arm,*[int(groups.loc[(name,arm),k]) for k in cols]]
                   for name in names for arm in ARMS if (name,arm) in groups.index])
        doc.lines(f'[全部方法区域计数]({st}/E001/tiny-counts.csv) · [身份与缺项]({st}/E001/audit.csv.gz) · [逐类共同定位]({st}/E001/complementarity.csv.gz) · [报警分组]({st}/E001/tiny_by_model_detection.csv.gz) · [相邻档转换]({st}/E001/transitions.csv.gz) · [正常图误开]({st}/E001/normal_joint.csv.gz) · [门限与排序]({st}/E001/thresholds.csv.gz)')
        if st=='P2b':
            doc.lines(f'[备用与固定参考逐类对照]({st}/E001/alternate_reference.csv.gz) · [相同支持上的参考敏感性]({st}/alternate_reference_comparisons.csv)')
    doc.save(studies[0].out/'CROSS-RESULTS.md')
