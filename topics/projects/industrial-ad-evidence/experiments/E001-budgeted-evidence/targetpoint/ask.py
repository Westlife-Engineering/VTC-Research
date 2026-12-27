"""NV01. Literal semantically separate tasks. No other goal, answer or reference in context."""
from pointqa.box_read import PROMPT,CAP
PREFIX='The tray has 3 rows and 5 columns of compartments. '
TASKS={'double':'the compartment containing exactly two pushpins','empty':'the compartment containing no pushpins'}
METHODS=('full','mean','both')
def questions():
    box=PROMPT[PROMPT.index('Return a JSON'):]
    out={}
    for name,t in TASKS.items():
        out['box_'+name]=PREFIX+'In this 392 by 392 pixel image, draw a tight bounding box around '+t+'. '+box
    for name,t in TASKS.items():
        out['cell_'+name]=(PREFIX+'Locate '+t+'. Number rows 1 to 3 from top to bottom and columns 1 to 5 from left to right. '
                         'Give only the row number and then the column number, two digits separated by a space.')
    return out
