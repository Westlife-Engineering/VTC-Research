"""OI00. Anonymous one-end-at-a-time verification of the independent reference fields."""
from PIL import Image
from common import OUT,sha,save
from scorecard import parents
from locofields.data import load_rgb
from locofields.freeze import dump
from wirepath.design import panel

def main():
    ids=parents()
    jobs=[(q,side) for q in panel(ids[0]) for side in ('left','right')]
    jobs.sort(key=lambda x:sha(('OI00/independent/42/'+x[0]['ticket']+'/'+x[1]).encode()))
    for i,(q,side) in enumerate(jobs):
        if i%10==0:page=Image.new('RGB',(5*234,2*300),'white')
        with load_rgb(q) as im:
            if side=='right':im=im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            view=im.crop((0,0,655,850)).resize((228,296),Image.Resampling.LANCZOS)
            page.paste(view,(i%5*234,(i//5%2)*300))
        if i%10==9:page.save(OUT/f'ends{i//10}.jpg',quality=95)
    save('summary.json',dict(inputs=ids,n=len(jobs),order=dump('order',[dict(ticket=q['ticket'],side=s) for q,s in jobs])))
if __name__=='__main__':main()
