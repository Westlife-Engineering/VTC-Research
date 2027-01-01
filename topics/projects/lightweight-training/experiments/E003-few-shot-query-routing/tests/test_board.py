import unittest
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import comparison_board as board
import deployment_map


class BoardTest(unittest.TestCase):
    def test_same_name_requires_same_result_and_condition(self):
        rows={}
        r={key:'0' for key in board.FIELDS}
        r.update(k=16,shot=2,arm='k16.left',auroc='.5',threshold='.2')
        board.add_condition(rows,'dev1/main',[r],1)
        other=dict(r,visible_recall=1)
        board.add_condition(rows,'dev1/options',[other],3)
        with self.assertRaisesRegex(ValueError,'inconsistent'):
            board.add_condition(rows,'dev1/main',[other],3)
        with self.assertRaisesRegex(ValueError,'joint'):
            board.point(dict(r,visible_joint='1'))
        with self.assertRaisesRegex(ValueError,'unexpected name'):
            board.point(dict(r,arm='k16.</script>'))

    def test_changed_table_does_not_render(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'arms.csv'
            p.write_text('arm,k\nk16.left,16\n')
            meta={'outputs':{p.name:hashlib.sha256(p.read_bytes()).hexdigest()}}
            self.assertEqual('k16.left',board.read(p.parent,meta,p.name)[0]['arm'])
            p.write_text('arm,k\nk16.right,16\n')
            with self.assertRaisesRegex(ValueError,'changed'):
                board.read(p.parent,meta,p.name)

    def test_tie_readout_reconciles_both_counts_and_paired_transitions(self):
        r = dict(n=96, first_joint_rescued_target_tie=1, first_joint_lost_target_tie=0)
        for metric, counts in [('first_joint', (20, 6, 4)), ('strict_joint', (19, 5, 4)),
                               ('first_loc', (30, 8, 2)), ('strict_loc', (29, 7, 2))]:
            kept, plus, minus = counts
            r.update({metric+'_'+k:v for k, v in dict(base=kept+minus, other=kept+plus,
                      retained=kept, rescued=plus, lost=minus, net=plus-minus).items()})
        x, y = [16, 2, 24, 2, 6, 40, 35, 32], [16, 2, 26, 2, 6, 42, 36, 38]
        self.assertEqual(board.tie_summary(r,x,y,[20,6,4]), [23,24,31,36,1,0])
        with self.assertRaisesRegex(ValueError,'pairing'):
            board.tie_summary(r,x,y,[21,5,3])
        with self.assertRaisesRegex(ValueError,'overlap'):
            board.tie_summary(dict(r,first_joint_lost_target_tie=5),x,y,[20,6,4])
        with self.assertRaisesRegex(ValueError,'source mismatch'):
            board.tie_summary(r,x,y[:-1]+[36],[20,6,4])

    def test_fixed_gate_checks_arms_recall_alarms_and_transitions(self):
        a = [16,2,24,20,19,81,42,33,47,56,57,4,8,0,0.84,1.25]
        b = [16,2,30,11,10,67,38,44,50,67,55,3,7,0,0.84,2.5]
        r = dict(base_k=16,other_k=16,base_threshold=1.25,other_threshold=2.5,
                 visible_joint_n=96,visible_joint_base_count=23,visible_joint_other_count=28,
                 visible_joint_retained=21,visible_joint_rescued=7,visible_joint_lost=2,
                 visible_joint_net=5,visible_joint_ci_lo=0,visible_joint_ci_hi=0.12)
        for field,i in [('visible_recall',10),('normal_fpr',11),('invisible_fpr',12)]:
            r.update({field+'_base_count':a[i],field+'_other_count':b[i],
                      field+'_net':b[i]-a[i],field+'_n':96 if i==10 else 48})
        self.assertEqual(board.gate_summary(r,a,b),[23,28,7,2,0,12])
        for k,v in [('other_threshold',1.25),('visible_joint_rescued',8),('base_k',64),
                    ('normal_fpr_net',0),('visible_recall_base_count',55),('invisible_fpr_n',96),
                    ('visible_joint_ci_lo',0.13),('visible_joint_lost',0)]:
            with self.subTest(k=k), self.assertRaises(ValueError):
                board.gate_summary(dict(r,**{k:v}),a,b)
        with self.assertRaisesRegex(ValueError,'exceeds'):
            board.gate_summary(r,a[:7]+[22]+a[8:],b)

    def test_signed_map_rebuilds_every_cell_and_budget(self):
        from xml.etree import ElementTree
        cells, groups = deployment_map.collect()
        self.assertEqual(len(set(x for group in cells.values() for x in group)), 100)
        for k,counts in [(16,[14,23,8,6,5,0]),(64,[9,27,9,4,3,0])]:
            self.assertEqual([groups[k][c] for c in ('up','zero','flip','down','alarms','interval')],counts)
        svg = deployment_map.figure(cells,groups)
        root = ElementTree.fromstring(svg)
        prefix = '{http://www.w3.org/2000/svg}'
        self.assertEqual(sum(int(g.find(prefix+'text').text) for g in root.findall(prefix+'g')),100)
        self.assertEqual(svg, (deployment_map.RESULT/'deployment.svg').read_text())
        shifted = dict(cells)
        shifted[6,6] = shifted.pop((5,5))
        with self.assertRaisesRegex(ValueError,'outside'):
            deployment_map.figure(shifted,groups)

    def test_product_readout_checks_three_marginals_and_denominator(self):
        r=dict(net=2,normal_fpr=-1,invisible_fpr=0, j_positive_products=4,
               j_negative_products=2,j_zero_products=18,loo_pass_count=21,
               loo_total=24,loo_net_min=1,loo_net_max=3,sign_flip_holm_p=1.0)
        x, y=[16,2,24,17,11],[16,2,26,16,11]
        self.assertEqual(board.product_summary(r,x,y), [4,2,18,1,3,21,1.0])
        for change in (dict(net=-2),dict(normal_fpr=1),dict(loo_total=23),dict(sign_flip_holm_p='nan')):
            with self.assertRaisesRegex(ValueError,'product'):
                board.product_summary(dict(r,**change),x,y)

    def test_signed_deployment_matrix_matches_both_splits_and_repeats(self):
        a,b='k16.wide_ab','k16.r2_ab'
        scope=[dict(base=a,other=b,family='relation')]
        row=dict(base=a,other=b,review_family='relation',expansion_screen='pending_review')
        settings={}
        for split in ('dev1','dev2'):
            for tag in ('main','options','support','s43','s44','b1'):
                start=split+'_' if tag=='main' else split+'_'+tag+'_'
                values=['2','-1','0'] if tag!='b1' else ['','','']
                for key,value in zip(('net','normal_fpr','invisible_fpr'),values):
                    row[start+key]=value
                settings[split+'/'+tag]={a:([16,2,24,17,11],1),b:([16,2,26,16,11],2)}
        expected={a+' '+b:['relation','pending_review',False]}
        self.assertEqual(board.deployment_rows([row],scope,settings),expected)
        for change in (dict(dev2_s43_net='0'),dict(dev2_support_normal_fpr='1'),
                       dict(dev1_options_invisible_fpr=''),dict(dev2_b1_net='2'),
                       dict(expansion_screen='diagnostic'),dict(review_family='alternate')):
            with self.subTest(change=change), self.assertRaises(ValueError):
                board.deployment_rows([dict(row,**change)],scope,settings)
        for rows in ([],[row,row],[dict(row,base=b,other=a)]):
            with self.assertRaises(ValueError):
                board.deployment_rows(rows,scope,settings)
        for split in ('dev1','dev2'):
            for metric,value in zip(('net','normal_fpr','invisible_fpr'),('2','-1','0')):
                row[split+'_b1_'+metric]=value
        self.assertTrue(board.deployment_rows([row],scope,settings)[a+' '+b][2])
