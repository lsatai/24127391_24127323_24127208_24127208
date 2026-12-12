import argparse
import asyncio
import html
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import textwrap
import wave

ROOT = Path(__file__).resolve().parent


def run(args, **kwargs):
    subprocess.run([str(x) for x in args], check=True, **kwargs)


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def wav_duration(path):
    with wave.open(str(path)) as f:
        return f.getnframes()/f.getframerate()


def captions(words, duration, text):
    # WordBoundary timestamps originate in the speech service, not uniform estimates.
    if not words:
        raise RuntimeError('Missing speech word boundaries; cannot time captions reliably.')
    chunks = []
    buf = []
    start = 0
    normalized=''.join(c.lower() for c in text if c.isalnum())
    positions=[i for i,c in enumerate(text) if c.isalnum()]
    cursor=0
    source_start=0
    for i, w in enumerate(words):
        token = html.unescape(w['text'])
        key=''.join(c.lower() for c in token if c.isalnum())
        found=normalized.find(key,cursor)
        if found<0 or not key:
            raise ValueError(f'Cannot align spoken token {token!r} with source narration')
        source_end=positions[found+len(key)-1]+1
        while source_end<len(text) and not text[source_end].isspace() and not text[source_end].isalnum():
            source_end+=1
        if not buf:
            start = w['start']
            source_start=positions[found]
        cursor=found+len(key)
        buf.append(token)
        joined = text[source_start:source_end]
        if len(joined) >= 65 or len(buf)>=11 or re.search(r'[.!?]$', joined) or i==len(words)-1:
            end = words[i+1]['start'] if i+1<len(words) else duration
            # Two short lines, with breaks near their midpoint.
            if len(joined)>49:
                joined='\n'.join(textwrap.wrap(joined,width=46,break_long_words=False,break_on_hyphens=False))
            chunks.append({'start':start,'end':max(start+.1,end),'text':joined})
            buf=[]
    # Fill pauses with the adjacent caption for continuous accessibility.
    if chunks: chunks[0]['start']=0
    return chunks


async def synthesize(story, voice, rate, ffmpeg):
    import edge_tts
    assets=ROOT/'assets';assets.mkdir(exist_ok=True)
    semaphore=asyncio.Semaphore(1)
    async def one(i, beat):
        async with semaphore:
            wav=assets/f'{i:02d}.wav'; meta=assets/f'{i:02d}.words.json'
            if wav.exists() and meta.exists():
                print(f'Using cached narration {i+1}/{len(story)}',flush=True)
                return
            mp3=assets/f'{i:02d}.mp3'
            for attempt in range(8):
                try:
                    communicator=edge_tts.Communicate(beat['text'],voice,rate=rate,boundary='WordBoundary')
                    words=[]
                    with mp3.open('wb') as audio:
                        async for chunk in communicator.stream():
                            if chunk['type']=='audio': audio.write(chunk['data'])
                            elif chunk['type']=='WordBoundary':
                                words.append({'text':chunk['text'], 'start':chunk['offset']/1e7,
                                              'end':(chunk['offset']+chunk['duration'])/1e7})
                    if not words: raise RuntimeError('Speech endpoint supplied no word timings')
                    run([ffmpeg,'-y','-v','error','-i',mp3,'-af','apad=pad_dur=0.9',
                         '-ar','48000','-ac','1','-c:a','pcm_s16le',wav])
                    dump(meta,words)
                    print(f'Narration {i+1}/{len(story)} ready ({wav_duration(wav):.1f}s)',flush=True)
                    return
                except Exception as e:
                    if attempt==7: raise
                    print(f'Retrying narration {i}: {e}',flush=True)
                    await asyncio.sleep(2)
    await asyncio.gather(*(one(i,b) for i,b in enumerate(story)))


def stamp(seconds):
    ms=round(seconds*1000)
    h,ms=divmod(ms,3600000); m,ms=divmod(ms,60000);s,ms=divmod(ms,1000)
    return f'{h:02d}:{m:02d}:{s:02d},{ms:03d}'


def ass_stamp(seconds):
    cs=round(seconds*100)
    h,cs=divmod(cs,360000);m,cs=divmod(cs,6000);s,cs=divmod(cs,100)
    return f'{h}:{m:02d}:{s:02d}.{cs:02d}'


CAPTION_FILTER='ass=dropout.ass'


def prepare(story, fps):
    timing=[];srt=[];offset=0;seq=1
    ass=['[Script Info]','ScriptType: v4.00+','PlayResX: 1920','PlayResY: 1080',
         'WrapStyle: 2','ScaledBorderAndShadow: yes','', '[V4+ Styles]',
         'Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding',
         'Style: Default,Arial,42,&H00FAF2ED,&H00FAF2ED,&H00140C08,&HFF140C08,0,0,0,0,100,100,0,0,1,1,0,2,140,140,65,1',
         '', '[Events]', 'Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text']
    # Quantize every beat to a frame boundary; audio padding makes joins exact.
    for i,b in enumerate(story):
        path=ROOT/'assets'/f'{i:02d}.wav'
        duration=math.ceil(wav_duration(path)*fps)/fps
        words=json.loads((ROOT/'assets'/f'{i:02d}.words.json').read_text(encoding='utf-8'))
        cap=captions(words,duration,b['text'])
        timing.append({'duration':duration,'captions':cap,'global_start':offset})
        for c in cap:
            srt.append(f"{seq}\n{stamp(offset+c['start'])} --> {stamp(offset+c['end'])}\n{c['text']}\n")
            text=c['text'].replace('\\','/').replace('{','(').replace('}',')').replace('\n',r'\N')
            ass.append(f"Dialogue: 0,{ass_stamp(offset+c['start'])},{ass_stamp(offset+c['end'])},Default,,0,0,0,,{text}")
            seq+=1
        offset+=duration
    dump(ROOT/'timing.json',timing)
    (ROOT/'dropout.srt').write_text('\n'.join(srt),encoding='utf-8')
    (ROOT/'dropout.ass').write_text('\n'.join(ass)+'\n',encoding='utf-8')
    transcript=['# Dropout: why removing neurons can help\n']
    for i,b in enumerate(story):
        t=timing[i]['global_start']
        transcript.append(f"## {int(t)//60:02d}:{int(t)%60:02d} — {b['title']}\n\n{b['text']}\n\nSource: {b['source']}\n")
    (ROOT/'narration.md').write_text('\n'.join(transcript),encoding='utf-8')
    return timing,offset


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview',action='store_true')
    parser.add_argument('--audio-only',action='store_true')
    parser.add_argument('--skip-audio',action='store_true')
    parser.add_argument('--voice',default='en-US-AndrewNeural')
    parser.add_argument('--rate',default='+5%')
    args=parser.parse_args()
    import imageio_ffmpeg
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    # pydub expects a PATH-visible ffmpeg even though Manim uses PyAV to render.
    bindir=ROOT/'assets'/'bin';bindir.mkdir(parents=True,exist_ok=True)
    import shutil
    exe=bindir/('ffmpeg.exe' if os.name=='nt' else 'ffmpeg')
    if not exe.exists():shutil.copyfile(ffmpeg,exe)
    os.environ['PATH']=str(bindir)+os.pathsep+os.environ.get('PATH','')
    story=json.loads((ROOT/'storyboard.json').read_text(encoding='utf-8'))
    # The downloadable source archive keeps compact MP3 originals. Decode
    # locally on first build so the cached package works without TTS access.
    for i in range(len(story)):
        wav=ROOT/'assets'/f'{i:02d}.wav'
        mp3=ROOT/'assets'/f'{i:02d}.mp3'
        meta=ROOT/'assets'/f'{i:02d}.words.json'
        if not wav.exists() and mp3.exists() and meta.exists():
            run([ffmpeg,'-y','-v','error','-i',mp3,'-af','apad=pad_dur=0.9',
                 '-ar','48000','-ac','1','-c:a','pcm_s16le',wav])
    if not args.skip_audio:asyncio.run(synthesize(story,args.voice,args.rate,ffmpeg))
    fps=15 if args.preview else 30
    timing,total=prepare(story,fps)
    print(f'Film length: {total/60:.2f} minutes',flush=True)
    if not 300<=total<=600:
        raise RuntimeError('Adjust narration rate: course video must be 5–10 minutes.')
    # Make one PCM audio track with precisely frame-aligned chapter boundaries.
    with wave.open(str(ROOT/'narration.wav'),'wb') as out:
        out.setnchannels(1);out.setsampwidth(2);out.setframerate(48000)
        for i,t in enumerate(timing):
            with wave.open(str(ROOT/'assets'/f'{i:02d}.wav'),'rb') as src:
                frames=src.readframes(src.getnframes())
            target=round(t['duration']*48000)*2
            out.writeframes(frames[:target]+b'\0'*max(0,target-len(frames)))
    if args.audio_only:return
    media=ROOT.parent/'work'/'revised_render'
    quality='-ql' if args.preview else '-qh'
    run([sys.executable,'-m','manim',quality,'--fps',str(fps),'--disable_caching',
         '--media_dir',media,ROOT/'dropout.py','DropoutFilm'],cwd=ROOT)
    candidates=list((media/'videos'/'dropout').glob('*/DropoutFilm.mp4'))
    silent=max(candidates,key=lambda p:p.stat().st_mtime)
    final=ROOT/('dropout_preview.mp4' if args.preview else 'dropout_revised_1080p.mp4')
    run([ffmpeg,'-y','-v','error','-i',silent,'-i',ROOT/'narration.wav',
         '-i',ROOT/'dropout.srt','-map','0:v:0','-map','1:a:0','-map','2:s:0',
         '-vf',CAPTION_FILTER,'-c:v','libx264','-preset','veryfast','-crf','18','-threads','4',
         '-c:a','aac','-b:a','192k','-c:s','mov_text',
         '-disposition:s:0','0',
         '-metadata:s:s:0','language=eng','-metadata','title=Dropout: Why Removing Neurons Can Help',
         '-movflags','+faststart','-shortest',final],cwd=ROOT)
    print(f'Finished: {final}',flush=True)


if __name__=='__main__':main()
