"""Replace the caption band with reviewed sentence cues aligned to SAPI words.

This is a final subtitle pass: underlying animation frames and audio stay in
place. No speech recognition or estimated proportional word timing is used.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import subprocess
import wave

import imageio_ffmpeg
from PIL import ImageFont

ROOT=Path(__file__).resolve().parent
PROTECTED=[
    'neural network','neural networks','training examples','training set','training error',
    'validation set','validation error','validation data','test error','test time','training time',
    'random units','random masks','retention probability','retention probabilities','keep probability',
    'dropping probability','Bernoulli mask','Bernoulli masks','mask entries','mask value','mask values',
    'independent input masks','independent masks','input features','learned activations','statistically independent',
    'data-loss gradient','shared weights','shared weight','shared parameters','same parameters',
    'outgoing weights','outgoing weight','weight scaling','squared loss','squared error','linear regression',
    'quadratic weight penalty','data fitting','one half','two to the power n','geometric-mean interpretation',
    'arithmetic averaging','classification error','distribution shift','learning rate','softmax layer',
    'max norm','max-norm','one point six two percent','one point three five','one point two five',
    'one point zero five','zero point five seven percentage points','thirty five percent',
    'zero point two','eighty percent','two to three times','one hundred and five hundred',
    'not the same as','Srivastava and colleagues','rely too heavily','which units are available',
    'mainly because','particular partners','favorite partners','many different combinations','optimizer state',
    "configuration's probability",'approximate model averaging','square root','reduces error',
    'supports usefulness','is best','properly tuned','fixed-probability baseline','one minus p divided by p',
]
FUNCTION_WORDS=set('a an the this that these those of to from with without by for in on at as than and or but so because its their our each every no'.split())


def protected_spans(s):
    spans=[]
    for phrase in PROTECTED:
        for match in re.finditer(r'(?<!\w)'+re.escape(phrase)+r'(?!\w)',s,re.I):
            spans.append(match.span())
    return spans


def wrap_caption(s,font):
    """Balance two lines without separating technical terms or spoken decimals."""
    width=lambda x:font.getlength(x)
    if len(s)<=62 and width(s)<=1600:return s
    spans=protected_spans(s)
    candidates=[]
    for match in re.finditer(' ',s):
        pos=match.start();left=s[:pos];right=s[pos+1:]
        if len(left)>67 or len(right)>67 or width(left)>1660 or width(right)>1660:continue
        if any(a<pos<b for a,b in spans):continue
        last=re.sub(r'[^a-z]','',left.split()[-1].lower())
        first=re.sub(r'[^a-z]','',right.split()[0].lower())
        score=abs(width(left)-width(right))/45
        if last in FUNCTION_WORDS:score+=50
        if left.endswith((',', ';', ':', '.', '?')):score-=15
        if first in {'while','without','including','which','when','rather','and','but','so'}:score-=7
        if min(len(left),len(right))<22:score+=12
        candidates.append((score,left+'\n'+right))
    if not candidates:raise ValueError('No safe two-line break: '+s)
    return min(candidates,key=lambda x:x[0])[1]


def build_cues(manifest):
    narration=json.loads((ROOT/'narration.json').read_text(encoding='utf-8'))
    spec=json.loads((ROOT/'subtitles.json').read_text(encoding='utf-8'))
    aligned=json.loads((ROOT/'audio/word_timings.json').read_text(encoding='utf-8-sig'))
    assert aligned['voice']==narration['voice'] and aligned['speech_rate']==narration['speech_rate']
    visual_cues=manifest.get('visual_cues',manifest['cues'])
    starts={}
    for cue in visual_cues:starts.setdefault(cue['beat'],cue['start'])
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',52)
    cues=[]
    for chapter in narration['chapters']:
        for beat in chapter['beats']:
            name=beat['id'];full=beat['text'];parts=spec['beats'][name]
            assert ' '.join(parts)==full,name
            data=aligned['beats'][name]
            assert data['text']==full,name
            audio=ROOT/'audio'/(name+'.wav')
            assert hashlib.sha256(audio.read_bytes()).hexdigest()==data['sha256'],f'Run align_voice.ps1 again for {name}'
            with wave.open(str(audio)) as f:duration=f.getnframes()/f.getframerate()
            offset=0;phrase_starts=[]
            for part in parts:
                assert full[offset:offset+len(part)]==part,(name,part)
                word=next((w for w in data['words'] if w['Start']==offset),None)
                assert word is not None,(name,offset,part)
                phrase_starts.append(starts[name]+max(0,word['Seconds']-.055))
                offset+=len(part)+1
            for i,part in enumerate(parts):
                start=phrase_starts[i]
                end=(phrase_starts[i+1]-.035) if i+1<len(parts) else starts[name]+duration+.08
                end=min(end,manifest['duration'])
                assert end-start>=1.05,(name,part,end-start)
                wrapped=wrap_caption(part,font)
                cues.append({'start':start,'end':end,'text':part,'lines':wrapped.split('\n'),
                             'beat':name,'characters_per_second':round(len(part)/(end-start),2)})
    for a,b in zip(cues,cues[1:]):assert a['end']<=b['start']+.001,(a,b)
    return cues,visual_cues


def timestamp(seconds,ass=False):
    units=100 if ass else 1000
    ticks=round(seconds*units)
    h,ticks=divmod(ticks,3600*units);m,ticks=divmod(ticks,60*units);s,f=divmod(ticks,units)
    return f'{h}:{m:02}:{s:02}.{f:02}' if ass else f'{h:02}:{m:02}:{s:02},{f:03}'


def write_subtitles(cues,srt,ass,width,height):
    srt.write_text('\n\n'.join(f"{i}\n{timestamp(c['start'])} --> {timestamp(c['end'])}\n"+'\n'.join(c['lines'])
                               for i,c in enumerate(cues,1))+'\n',encoding='utf-8')
    fontsize=52*height/1080
    header=f'''[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,{fontsize:.3f},&H00E3EDF2,&H00E3EDF2,&H00130C08,&H00130C08,0,0,0,0,100,100,0,0,1,0.4,0,2,{round(width*.05)},{round(width*.05)},{round(height*28/1080)},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
'''
    events=[]
    for c in cues:
        visible=r'\N'.join(c['lines'])
        events.append(f"Dialogue: 0,{timestamp(c['start'],True)},{timestamp(c['end'],True)},Default,,0,0,0,,{visible}")
    ass.write_text(header+'\n'.join(events)+'\n',encoding='utf-8-sig')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--suffix',default='1080p',choices=['preview','1080p'])
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--source-video',type=Path)
    args=p.parse_args()
    out=ROOT/'output';manifest_path=out/f'film_manifest_{args.suffix}.json'
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    cues,visual_cues=build_cues(manifest)
    video=out/f'Dropout_Explained_{args.suffix}.mp4'
    source=args.source_video.resolve() if args.source_video else video
    srt=out/f'Dropout_Explained_{args.suffix}_phrased.srt'
    ass=out/f'Dropout_Explained_{args.suffix}_phrased.ass'
    width,height=(1920,1080) if args.suffix=='1080p' else (854,480)
    write_subtitles(cues,srt,ass,width,height)
    report={'cues':len(cues),'words_preserved':True,'word_timing_waveforms':'byte-identical',
            'minimum_seconds':round(min(c['end']-c['start'] for c in cues),3),
            'maximum_seconds':round(max(c['end']-c['start'] for c in cues),3),
            'max_characters_per_second':max(c['characters_per_second'] for c in cues),
            'max_lines':max(len(c['lines']) for c in cues)}
    (out/f'subtitle_review_{args.suffix}.json').write_text(json.dumps({'summary':report,'cues':cues},indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)
    if args.prepare_only:return
    target=out/f'Dropout_Explained_{args.suffix}_retimed.mp4'
    band_y=round(935*height/1080)
    filters=f'drawbox=x=0:y={band_y}:w=iw:h=ih-{band_y}:color=0x080C13:t=fill,ass=filename={ass.name}'
    command=[imageio_ffmpeg.get_ffmpeg_exe(),'-y','-hide_banner','-loglevel','warning',
             '-i',str(source),'-i',srt.name,'-map','0:v:0','-map','0:a:0','-map','1:0',
             '-vf',filters,'-c:v','libx264','-crf','18','-preset','medium','-threads','4',
             '-c:a','copy','-c:s','mov_text','-metadata:s:s:0','language=eng','-movflags','+faststart',str(target)]
    subprocess.run(command,cwd=out,check=True)
    os.replace(target,video)
    video.with_suffix('.srt').write_bytes(srt.read_bytes())
    manifest.update(cues=cues,visual_cues=visual_cues,subtitle_timing_method='SAPI word onsets verified against byte-identical WAV clips',
                    subtitle_segmentation='Reviewed sentences and clauses, at most two lines',
                    video_sha256=hashlib.sha256(video.read_bytes()).hexdigest())
    manifest_path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Saved sentence-aligned video:',video,flush=True)


if __name__=='__main__':main()
