"""Real-time uint8 RGB downsampling for frozen E001 sizes."""
from fastpixels.coeff import SIDES
from fastpixels.runtime import device_rgb,resize,prepare

__all__=("SIDES","device_rgb","resize","prepare")
