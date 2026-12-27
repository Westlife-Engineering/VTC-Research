"""NL01b. Explicitly request one box and specify the exact output structure."""
import sys
from pointqa.read import main

PROMPT=("This 392 by 392 pixel image shows a defective product. Locate one visible defect "
        "and draw a tight bounding box around it. If there are several defects, choose just one. "
        "Return a JSON array containing exactly one object with the following format: "
        '[{"bbox_2d": [x1, y1, x2, y2], "label": "defect"}]. '
        "Use integer pixel boundaries from 0 to 392. The origin is at the top left, x increases "
        "to the right and y increases downwards. Give the top left corner first and the bottom right "
        "corner second, with x1 < x2 and y1 < y2. A single JSON code block is allowed. "
        "Do not add any other text.")
CAP=80

if __name__=="__main__":
    assert len(sys.argv)<=2
    main(PROMPT,CAP,"boxes.jsonl",sys.argv[1] if len(sys.argv)==2 else None)
