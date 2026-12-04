"""Create internal review images and verify a built video and its captions."""
from pathlib import Path
import argparse
import json
import math

import av
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parent


def get_frame(container, stream, seconds):
    container.seek(max(0,int(seconds/float(stream.time_base))),stream=stream)
    for frame in container.decode(stream):
        if float(frame.pts*stream.time_base)>=seconds:
            return frame.to_image()
    raise RuntimeError(f'No frame at {seconds}')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--suffix',default='preview',choices=['preview','1080p'])
    parser.add_argument('--all-cues',action='store_true',help='Inspect every narrated visual step')
    args=parser.parse_args()
    m=json.loads((ROOT/'output'/f'film_manifest_{args.suffix}.json').read_text(encoding='utf-8'))
    dest=ROOT/'review'/(args.suffix+('_all_cues' if args.all_cues else ''));dest.mkdir(parents=True,exist_ok=True)
    with av.open(m['video']) as c:
        s=c.streams.video[0]
        assert c.streams.audio and c.streams.subtitles
        assert 300<=float(s.duration*s.time_base)<=600
        if args.suffix=='1080p':assert (s.width,s.height)==(1920,1080)
        previous=0
        for cue in m['cues']:
            assert cue['end']>cue['start']>=previous-.001
            previous=cue['end']
        font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
        for ch in m['chapters']:
            beats={}
            for cue_index,cue in enumerate(m['cues']):
                if ch['start']<=cue['start']<ch['start']+ch['duration']:
                    key=cue['beat']+f'_{cue_index:03}' if args.all_cues else cue['beat']
                    beat=beats.setdefault(key,{'start':cue['start'],'end':cue['end']})
                    beat['end']=cue['end']
            rows=math.ceil(len(beats)/2)
            sheet=Image.new('RGB',(1280,rows*390),'#ffffff')
            draw=ImageDraw.Draw(sheet)
            for i,(name,beat) in enumerate(beats.items()):
                t=beat['start']+(beat['end']-beat['start'])*.82 if args.all_cues else beat['start']+min(4.2,(beat['end']-beat['start'])*.6)
                frame=get_frame(c,s,t)
                frame.save(dest/(name+'.png'))
                frame.thumbnail((640,360))
                x=(i%2)*640;y=(i//2)*390
                sheet.paste(frame,(x,y+30))
                draw.text((x+10,y+5),name+'  '+str(round(t,2))+'s',font=font,fill='black')
            sheet.save(dest/(ch['scene']+'_sheet.png'))
    print('Verified video, audio, subtitles, caption ordering and duration.')
    print('Review images:',dest)


if __name__=='__main__':main()
