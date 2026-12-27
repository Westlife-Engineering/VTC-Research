"""NQ01. Synthetic prompt records only."""
import unittest
import numpy as np
from repairqa.design import (STANDARD,LETTERS,KEYS,WORDS,PARTS,ACTIONS,
                             inventory,targets,parse,resolve,qa)
from repairqa.decide import decide,shortlist,unique,ordering,STATES,success


def record(part,delta):
    t=targets(part,delta)
    return {k:dict(raw=text,scores=[float(w==text.split()[0]) for w in WORDS]) for k,text in t.items()}


class TestRepair(unittest.TestCase):
    def test_design(self):
        self.assertEqual(tuple(qa()),KEYS)
        self.assertEqual(len(set(WORDS)),len(WORDS))
        self.assertEqual(len(set(qa().values())),11)

    def test_strict(self):
        self.assertEqual(parse("job","  ADD a. "),"Add A")
        self.assertEqual(parse("backwards","B Remove"),"B Remove")
        self.assertEqual(parse("repair"," REMOVE "),"Remove")
        for k,s in (("job","A Add"),("job","Add C or D"),("level","Add"),
                    ("part","nut"),("total","5 6"),("total","-1"),("job","AddE")):
            self.assertEqual(parse(k,s),"")

    def test_truth(self):
        self.assertEqual(STANDARD,(1,1,2,2))
        self.assertEqual(targets("long_screw",-1)["job"],"Add A")
        self.assertEqual(targets("washer",1)["job"],"Remove D")
        for name,k in STATES:
            j=PARTS.index(name)
            t=targets(name,k)
            self.assertEqual(sum(inventory(name,k)),6+k)
            self.assertEqual(t["part"],LETTERS[j])
            self.assertEqual(ACTIONS.index(t["repair"]),int(k>0))
            self.assertNotEqual(t["repair"],t["copy"])

    def test_all_states(self):
        for name,k in STATES:
            raw=record(name,k)
            parsed,answers,sign,scores=decide(raw)
            self.assertEqual(parsed,targets(name,k))
            for label in ("job","hard","constrained","independent","backwards","from_level","from_total"):
                self.assertEqual(answers[label],parsed["job"])
            self.assertTrue(all(x*k>0 for x in sign.values()))
            self.assertEqual(STATES[unique(scores)],(name,k))
            self.assertEqual(resolve([parsed[i] for i in PARTS]),parsed["job"])

    def test_reversed_grade(self):
        for p,k in STATES:
            raw=record(p,k)
            truth=targets(p,k)
            x,y,*_=decide(raw)
            self.assertTrue(all(success(x,y,truth).values()))
            raw["backwards"]["raw"]=targets(p,-k)["backwards"]
            x,y,*_=decide(raw)
            result=success(x,y,truth)
            self.assertTrue(result["job"])
            self.assertFalse(result["backwards"])

    def test_abstain(self):
        for counts in ("1122","0022","2222","1432","1113","112"):
            self.assertEqual(resolve(list(counts)),"")
        self.assertEqual(resolve(["1","1","","2"]),"")
        self.assertIsNone(unique(np.array([0,0,0,1,1,0,0,0])))

    def test_equivalence(self):
        rng=np.random.default_rng(21)
        raw=record("nut",1)
        for part in PARTS:
            raw[part]["scores"]=rng.normal(size=len(WORDS)).tolist()
        scores=shortlist(raw)
        totals=np.array([sum(raw[k]["scores"][WORDS.index(t[k])] for k in PARTS)
                         for t in (targets(*s) for s in STATES)])
        np.testing.assert_allclose(scores-scores[0],totals-totals[0])
        self.assertEqual(unique(scores),unique(totals))

    def test_ties(self):
        np.testing.assert_array_equal(ordering([0,1],[1,2]),[[1,1],[.5,1]])
        self.assertEqual(ordering([1]*6,[1]*6).mean(),.5)


class TestActionEncoding(unittest.TestCase):
    def test_conditions(self):
        from repairqa.control import prompt,NOTES,FORMS,ORDER,DIRECTIONS,questions
        self.assertEqual(len(set(questions())),26)
        for n in NOTES:
            for f in FORMS:
                for o in ORDER:
                    for q in DIRECTIONS:
                        p=prompt(n,f,q,o)
                        self.assertTrue("6 metal pieces" in p)
                        for z in ("5","7"):
                            self.assertEqual(z in p,n==z)

    def test_semantic(self):
        from repairqa.control import action,parse_control,semantic_gap
        for mode in ("repair","copy"):
            for d in (-1,1):
                actual=action(d,mode)
                self.assertEqual(ACTIONS[actual],targets("washer",d)[mode])
                for order in (0,1):
                    word="AB"[actual^order]
                    self.assertEqual(parse_control(word,"letter",order),actual)
                    self.assertEqual(parse_control(ACTIONS[actual],"word",order),actual)
                    scores=[float(w in (ACTIONS[actual],word)) for w in ("Add","Remove","A","B")]
                    for f in ("word","letter"):
                        self.assertEqual(semantic_gap(scores,f,order,mode),d)
        self.assertEqual(parse_control("A","word",1),-1)
        self.assertEqual(parse_control("Add","letter",0),-1)
        self.assertEqual(parse_control("A B","letter",1),-1)


    def test_external_only(self):
        from repairqa.control_score import score,external,truth
        delta=np.repeat([-1,1],24)
        answers=np.empty((48,3,2,2),int)
        answers[:,0,:,:]=1
        answers[:,1,:,:]=np.array([[0,0],[1,1]])
        answers[:,2,:,:]=np.array([[1,1],[0,0]])
        z=np.zeros_like(answers,dtype=float)
        z[:,1]=-1.
        z[:,2]=1.
        for condition,outcome in (("none",0),("correct",48),("conflict",0)):
            summary,ok=score(delta,answers,"blind","word",condition)
            self.assertEqual(summary["four"],outcome)
            self.assertEqual(summary["valid"],192)
            self.assertEqual(summary["opposite"],48 if condition!="none" else 0)
        for row in external(answers,z,"blind","word"):
            self.assertEqual(row["follow"],48)
            self.assertEqual(row["mean_gap_change"],2.)
        v=np.repeat(truth(delta)[:,:,None],2,axis=2)
        for n in range(3):
            answers[:,n]=v
        for cond in ("none","correct","conflict"):
            self.assertEqual(score(delta,answers,"full","letter",cond)[0]["four"],48)

    def test_guess_first(self):
        from repairqa.control_score import score
        delta=np.repeat([-1,1],24)
        answers=np.zeros((48,3,2,2),int)
        answers[:,:,:,1]=1
        stats,_=score(delta,answers,"mean","letter","none")
        self.assertEqual(stats["repair_first"],24)
        self.assertEqual(stats["repair_second"],24)
        for k in ("order_stable","opposite","four","repair_both","copy_both"):
            self.assertEqual(stats[k],0)
        answers[:]=-1
        stats,_=score(delta,answers,"mean","word","correct")
        self.assertEqual(stats["order_stable"],0)
        self.assertEqual(stats["valid"],0)


class TestVisibility(unittest.TestCase):
    def test_mask(self):
        from repairqa.visibility import mask4
        import torch
        pad=torch.ones((2,16),dtype=torch.long)
        pad[1,12:15]=0
        for mode in ("open","sealed","only_end","skip_end","sealed_all"):
            m=mask4(mode,4,4,pad,False)
            self.assertTrue(torch.equal(m[:,:,-1:],mask4(mode,4,4,pad,True)))
            for i in range(2):
                for q in range(16):
                    for k in range(16):
                        ok=k<=q and (i!=1 or not 12<=k<=14)
                        if 4<=k<=7 and q>=8:
                            ok=mode=="open" or (mode=="only_end" and q==8) or (mode=="skip_end" and q>8)
                        if mode=="sealed_all" and q>8 and k in (3,8):
                            ok=False
                        self.assertEqual(m[i,0,q,k]==0,ok)

    def test_positions(self):
        import torch
        from repairqa.visibility import strip
        ids=torch.tensor([[1,2,3,4,5]])
        raw=torch.arange(5)[None,None,:].expand(3,-1,-1)
        x=dict(ids=ids,pos=raw,bare=ids[:,:,None])
        u=torch.tensor([[1,2,151652,151655,151655,151653,3,4,5]])
        v=dict(prefix=3,n=2,ids=u,before=u[:,:3,None],after=u[:,5:,None],
               pos=torch.tensor([0,1,2,3,4,17,18,19,20])[None,None,:].expand(3,-1,-1))
        for k,n in (("text",0),("gap2",2),("marks2",2),("gap16",16),("marks16",16)):
            t=strip(v,x,k)
            self.assertEqual(t["pos"][0,0,-1],4+n)
            self.assertTrue(torch.equal(t["ids"],t["bare"][:,:,0]))
            self.assertEqual(t["text"],5+2*int(k.startswith("marks")))

    def test_subset(self):
        from repairqa.control import questions
        from repairqa.isolate import prompts,CASES
        self.assertEqual(len(CASES),8)
        self.assertTrue(all(k in questions() for k in prompts()))
        self.assertTrue(all(f=="word" and n in ("5","7") for n,f,d,o in CASES))


    def test_tally_photo_difference(self):
        from repairqa.isolate_score import matrix,one
        from repairqa.isolate import CASES
        from repairqa.control import action
        from repairqa.design import ACTIONS
        records=[]
        for order in (0,1):
            data=[]
            for num,_,task,_ in CASES:
                a=action(int(num)-6,task)^order
                data.append(dict(tokens=[a],raw=ACTIONS[a],scores=[1-a,a,0.,0.]))
            records.append(matrix(data))
        stats,_=one(("real","full","sealed"),[records[0]]*2,np.array([0,1]))
        self.assertEqual((stats["correct"],stats["true_four"],stats["wrong_four"]),(16,2,2))
        self.assertEqual((stats["true_photo"],stats["wrong_photo"]),(8,0))
        stress,_=one(("real","full","sealed"),records,np.array([0,1]))
        self.assertEqual((stress["vary"],stress["variants"],stress["correct"]),(8,2,8))


if __name__=="__main__":
    unittest.main()
