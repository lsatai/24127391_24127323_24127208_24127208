"""Render, validate and assemble the narrated Dropout film.

The source narration.json, WAV recordings and scene classes are independently
editable. No paper screenshots or invented experimental measurements are used.
"""
from pathlib import Path
import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import time
import wave

import av
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT/'narration.json').read_text(encoding='utf-8'))


def stamp(seconds):
    ms=round(seconds*1000)
    h,ms=divmod(ms,3600000);m,ms=divmod(ms,60000);s,ms=divmod(ms,1000)
    return f'{h:02}:{m:02}:{s:02},{ms:03}'


def render_one(chapter, quality, still=False):
    scene=chapter['scene']
    logs=ROOT/'build_logs';logs.mkdir(exist_ok=True)
    log=logs/f'{scene}_{quality}{"_still" if still else ""}.log'
    command=[sys.executable,'-m','manim','-q'+quality,
             '--fps','15' if quality=='l' else '30','--disable_caching',
             '--progress_bar','none']
    if still:command.append('-s')
    command+=['dropout.py',scene]
    env=os.environ.copy()
    tex=Path(env.get('LOCALAPPDATA',''))/'Programs/MiKTeX/miktex/bin/x64'
    env['PATH']=str(tex)+os.pathsep+env.get('PATH','')
    env['PYTHONIOENCODING']='utf-8'
    start=time.monotonic()
    with log.open('w',encoding='utf-8') as f:
        result=subprocess.run(command,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
    if result.returncode:
        tail=log.read_text(encoding='utf-8',errors='replace')[-7000:]
        raise RuntimeError(f'{scene} failed; see {log}\n{tail}')
    print(f'Rendered {scene} in {time.monotonic()-start:.1f}s',flush=True)


def assemble(quality):
    level='480p15' if quality=='l' else '1080p30'
    output=ROOT/'output';output.mkdir(exist_ok=True)
    suffix='preview' if quality=='l' else '1080p'
    video=output/f'Dropout_Explained_{suffix}.mp4'
    listing=output/f'concat_{suffix}.txt'
    chapters=[];cues=[];offset=0.0
    for ch in MANIFEST['chapters']:
        path=ROOT/'media/videos/dropout'/level/(ch['scene']+'.mp4')
        if not path.exists():raise FileNotFoundError(path)
        with av.open(str(path)) as container:
            v=container.streams.video[0]
            if not container.streams.audio:raise RuntimeError(f'Missing narration: {path}')
            duration=float(v.duration*v.time_base)
        timeline=json.loads((ROOT/'timelines'/(ch['scene']+'.json')).read_text(encoding='utf-8'))
        chapters.append({'scene':ch['scene'],'title':ch['title'],'start':offset,'duration':duration,
                         'source':ch['source'],'file':str(path)})
        for cue in timeline['cues']:
            cues.append({**cue,'start':offset+cue['start'],'end':offset+min(cue['end'],duration)})
        offset+=duration
    listing.write_text('\n'.join("file '"+Path(ch['file']).as_posix()+"'" for ch in chapters),encoding='utf-8')
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    cmd=[ffmpeg,'-y','-hide_banner','-loglevel','warning','-f','concat','-safe','0',
         '-i',str(listing),'-map','0:v:0','-map','0:a:0','-c','copy','-movflags','+faststart',str(video)]
    subprocess.run(cmd,check=True,cwd=ROOT)
    srt=video.with_suffix('.srt')
    srt.write_text('\n\n'.join(f"{i}\n{stamp(c['start'])} --> {stamp(c['end'])}\n{c['text']}"
                               for i,c in enumerate(cues,1))+'\n',encoding='utf-8')
    # Also include selectable subtitles in the MP4, alongside the visible captions.
    subtitled=output/f'Dropout_Explained_{suffix}_subtitled.mp4'
    cmd=[ffmpeg,'-y','-hide_banner','-loglevel','warning','-i',str(video),'-i',str(srt),
         '-map','0:v','-map','0:a','-map','1:0','-c:v','copy','-c:a','copy','-c:s','mov_text',
         '-metadata:s:s:0','language=eng','-movflags','+faststart',str(subtitled)]
    subprocess.run(cmd,check=True,cwd=ROOT)
    os.replace(subtitled,video)
    summary={'video':str(video),'duration':offset,'chapters':chapters,'cues':cues,
             'source_document':MANIFEST['source_document'],'voice':MANIFEST['voice'],
             'speech_rate':MANIFEST['speech_rate'],'video_sha256':hashlib.sha256(video.read_bytes()).hexdigest()}
    (output/f'film_manifest_{suffix}.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    # Compact, editable production script without an external document dependency.
    script=[]
    for ch in MANIFEST['chapters']:
        script.extend([ch['id']+' '+ch['title'],'Source: '+ch['source']])
        script.extend(b['id']+' '+b['text'] for b in ch['beats'])
        script.append('')
    (output/'narration_script_en.txt').write_text('\n'.join(script),encoding='utf-8')
    with av.open(str(video)) as c:
        v=c.streams.video[0]
        if quality=='h' and (v.width,v.height)!=(1920,1080):raise RuntimeError('Expected 1080p')
        if not c.streams.audio:raise RuntimeError('Missing final audio')
        if not 300<=offset<=600:raise RuntimeError(f'Duration outside 5–10 minutes: {offset}')
        print(json.dumps({'video':str(video),'seconds':round(offset,2),'resolution':[v.width,v.height],
                          'subtitles':len(cues),'chapters':len(chapters)},indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--quality',choices=['l','h'],default='l')
    parser.add_argument('--scenes',nargs='*')
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--stills',action='store_true')
    parser.add_argument('--assemble-only',action='store_true')
    args=parser.parse_args()
    if not args.assemble_only:
        selected=[c for c in MANIFEST['chapters'] if not args.scenes or c['scene'] in args.scenes]
        if args.scenes and len(selected)!=len(set(args.scenes)):raise ValueError('Unknown scene')
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures=[ex.submit(render_one,ch,args.quality,args.stills) for ch in selected]
            for f in concurrent.futures.as_completed(futures):f.result()
    if not args.scenes and not args.stills:
        assemble(args.quality)
        subprocess.run([sys.executable,str(ROOT/'retime_subtitles.py'),'--suffix',
                        'preview' if args.quality=='l' else '1080p'],check=True)


if __name__=='__main__':main()
