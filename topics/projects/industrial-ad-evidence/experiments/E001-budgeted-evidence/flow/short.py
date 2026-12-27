"""DINO19b. Add independently audited sparse and matched complete-view traces."""
from flow.simulate import ARMS, run

ARMS["D13"] = {
    "far":"280b12.784b12f.r15.need",
    "up588":"280b12.588b11_12.r15.need",
    "fixed504":"504b12","fixed588":"588b12","dual588":"588b11_12",
    "mix196":"280b12.mix196sample.complete.r15.need",
    "perm196":"280b12.mix196sample.complete.r15.perm",
    "subset196":"280b12.mix196sample.subset.r15.need",
    "mix343":"280b12.mix343.complete.r15.need",
    "center343":"280b12.center343.short.r15.need",
    "center392":"280b12.center392.short.r15.need",
}


if __name__ == "__main__":
    run("D13")
