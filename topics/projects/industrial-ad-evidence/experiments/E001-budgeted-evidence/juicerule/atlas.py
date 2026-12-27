"""RJ00. Inspect icon and liquid in separate orders with no class or filename."""
from PIL import Image, ImageDraw
from common import OUT, expired, save, sha
from locofields.data import fields, queries, load_rgb
from locofields.freeze import dump
from scorecard import parents, read

def order(rows, kind):
    return sorted(rows, key=lambda q: sha((kind + q['ticket']).encode()))

def main():
    ids = parents()
    assert read(ids[1])['inputs'][3] == ids[0]
    assert all(read(k)['inputs'][0] == ids[0] for k in ids[2:])
    source = [r for r in fields(ids[0]) if r['category']=='juice_bottle']
    good = [r['ticket'] for r in source if not r['names'] and r['kind']=='good']
    other = [r['ticket'] for r in source if r['names']==['wrong_juice_type']]
    assert len(good)==94 and len(other)==22 and good==sorted(good)
    keep = set(good[:26]+other)
    rows = [r for r in queries(ids[0]) if r['ticket'] in keep]
    assert len(rows)==48
    boards = {}
    for k in ('icon','liquid'):
        board = Image.new('RGB',(8*172,6*140))
        draw = ImageDraw.Draw(board)
        for i,r in enumerate(order(rows,k)):
            expired()
            x,y = i%8*172,i//8*140
            draw.text((x+72,y),str(i+1))
            with load_rgb(r) as im:
                assert im.size==(800,1600)
                if k=='icon':
                    board.paste(im.crop((288,794,512,944)).resize((168,112)),(x,y+20))
                else:
                    board.paste(im.crop((340,446,460,536)).resize((80,60)),(x+40,y+17))
                    board.paste(im.crop((300,1070,500,1140)).resize((160,56)),(x,y+79))
        p=OUT/(k+'.png')
        board.save(p)
        boards[k]=sha(p.read_bytes())
    save('summary.json',dict(inputs=ids,queries=dump('queries',rows),boards=boards))
if __name__=='__main__':
    main()
