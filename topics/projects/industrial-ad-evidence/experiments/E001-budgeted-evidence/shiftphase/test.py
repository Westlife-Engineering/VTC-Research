"""CPU geometry pilot. Check B11 original points from all three probe routes."""
from pathlib import Path
import runpy
import numpy as np
from common import parent_file,save
from reviewpath.cpu import Review
from reviewpath.live import style
from scorecard import parents,read
from shiftphase.geometry import Ordered
from shiftphase.design import MODES

def main():
    pilot=parents()[3]
    assert read(pilot)["probe"]
    original=Review()
    engine=Ordered()
    tests=runpy.run_path(str(Path(__file__).resolve().parents[1]/"tests"/"test_shiftphase_geometry.py"))
    tests["test_full_translation"]()
    checked=tests["exercise"](engine,original)
    replay=0
    for mode in MODES:
        side=672 if mode=="672" else 784
        n=side//14*15
        with np.load(parent_file(pilot,mode+"-bottle_cap.npz")) as a:
            for pair in a["0.base.point"]:
                np.testing.assert_array_equal(original(pair,n,style(pair,n,"inverse")),engine(pair,side,"mirror",0,0))
                replay+=1
    save("summary.json",dict(source=pilot,synthetic=checked,original=replay,engine=engine.meta,pixels=original.meta))

if __name__=="__main__":
    main()
