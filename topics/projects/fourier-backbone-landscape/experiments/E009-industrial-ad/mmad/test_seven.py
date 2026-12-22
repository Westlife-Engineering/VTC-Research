import io
import json
from unittest import TestCase

import numpy as np
from masks import grid, members
from official import normalized
from seven import join_arm, ALL, AVERAGE, COLUMNS, SLOTS, IMAGES
import stats


class SevenTests(TestCase):
    def test_normalization(self):
        self.assertEqual([normalized('Object '+s) for s in ('Analysis','Structure','Details')],
                         ['Object Analysis']*3)
        self.assertEqual(normalized('Defect Analysis'), 'Defect Analysis')
        self.assertEqual(sum(sum(row) for row in SLOTS.values()),39670)
        self.assertEqual(sum(IMAGES.values()),8366)

    def test_two_runs(self):
        def raw(i, name, pixel):
            return (json.dumps(dict(id=i,image_id='r',arm='C-F',rows=[256,256],status='ok',
                                    parsed='A',raw_response='A.',pixels=[pixel],visual_hashes=['f'],
                                    selected=[None],run_id=name))+'\n').encode()
        row = dict(id='r', questions=[dict(id=i,task=t,options=['Yes','No']) for i,t in enumerate(ALL)])
        a = b''.join(raw(i,'old','p') for i in range(3))
        b = b''.join(raw(i,'new','p') for i in range(3,7))
        def join(first, second):
            out=io.BytesIO()
            join_arm('C-F',[256,256],[('old',io.BytesIO(first)),('new',io.BytesIO(second))],out,[row])
            return out.getvalue()
        self.assertEqual(join(a,b),a+b)
        for bad in (b+b, b.replace(b'"p"',b'"q"'), b.replace(b'"new"',b'"old"')):
            with self.assertRaises(AssertionError):
                join(a,bad)

    def test_native_grid(self):
        for shape in [(25,49),(50,47),(48,48)]:
            a = np.zeros(shape, bool)
            a[0,0]=a[-1,-1]=a[1,2]=True
            y,x=np.where(a)
            h,w=shape
            ids={24*j+i for i in range(24) for j in range(24)
                 if ((24*x<(i+1)*w) & (24*(x+1)>i*w) &
                     (24*y<(j+1)*h) & (24*(y+1)>j*h)).any()}
            self.assertEqual(grid(a),sorted(ids))
            self.assertEqual(grid(~np.zeros_like(a)),list(range(576)))
        self.assertEqual(members('DS-MVTec/r/image/f/01.png',{}),['DS-MVTec/r/mask/f/01_mask.png'])
        self.assertEqual(members('MVTec-LOCO/r/test/f/01.png',{'MVTec-LOCO/r/ground_truth/f/01':['b','a']}),
                         ['a','b'])

    def test_all_tasks_weighted_equally(self):
        rows, idx, slots, src = [],[],[],[]
        for i,s in enumerate(stats.SOURCES):
            for j,k in enumerate([0,1,2,3,4,5,6,7,7]):
                idx.append(len(rows))
                slots.append(k)
                src.append(i)
                rows.append(dict(source=s,category='x',status='normal' if k==0 else 'abnormal'))
        m=stats.Manifest(rows, [dict(options=['a','b'])]*len(rows),np.array(idx),np.array(slots),
                         np.array(src),ALL)
        hit=np.zeros((len(idx),2,11),bool)
        hit[np.isin(slots,[0,7]),:,:]=True
        pred=stats.Predictions(hit,np.zeros_like(hit),{})
        tab=stats.score_tables(m,pred,repetitions=10,average=AVERAGE,columns=COLUMNS)
        self.assertAlmostEqual(tab['main_results'][0]['seven_task_mean_pct'],150/7)

    def test_controlled_slope(self):
        import pandas as pd
        from association import slope
        g = pd.DataFrame(dict(source=['s']*8, product=list('aaaabbbb')))
        x=np.arange(8)
        y=.15*(x%4)
        out=slope(g,x,y,True,False)
        self.assertAlmostEqual(out['slope_pp_per_0_1'],1.5)
        self.assertAlmostEqual(out['hc1_low'],1.5)
        self.assertEqual(out['rank'],3)

    def test_embedded_option_letters(self):
        from data import LETTERS
        from official import last_offered
        parse=lambda self,text,options: LETTERS.findall(text)
        options={'A':'x','B':'y','C':'Both A and B'}
        self.assertEqual(last_offered('C. Both A and B',options,parse),['C','A','B'])
        for text in ('No letter','D.'):
            with self.assertRaises(ValueError):
                last_offered(text,options,parse)
