"""Package runnable source and existing voice clips, excluding environments/caches."""
from pathlib import Path
import hashlib
import json
from zipfile import ZipFile, ZIP_DEFLATED

ROOT=Path(__file__).resolve().parent
files=[
    'dropout.py','narration.json','generate_voice.ps1','build_video.py',
    'qa_video.py','package_source.py','render_film.ps1','render.ps1',
    'retime_subtitles.py','align_voice.ps1','subtitles.json','audio/word_timings.json',
    'check_setup.py','manim.cfg','pyproject.toml','uv.lock','requirements.txt','README.md',
]
files.extend(str(p.relative_to(ROOT)) for p in sorted((ROOT/'audio').glob('*.wav')))
files.extend('output/'+name for name in ['narration_script_en.txt','Dropout_Explained_1080p.srt','Dropout_Explained_1080p_phrased.ass','storytelling_review_notes.txt'])
out=ROOT/'output';out.mkdir(exist_ok=True)
source=ROOT.parent/'output/documents/Dropout_Theory_EN_v2.docx'
provenance={
    'theory_document':'Dropout_Theory_EN_v2.docx',
    'theory_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
    'paper':'https://jmlr.org/papers/v15/srivastava14a.html',
    'results':'Published paper results, not group reproduction results',
    'figures':'Original Manim constructions; narration distinguishes illustrations from published results; no footer citations',
    'visual_design':'v5: chunk-timed visual sequences, comparison layouts, original probability and numerical diagrams',
    'subtitles':'v6: reviewed sentences/clauses, native SAPI word-onset alignment, at most two lines',
    'style_reference':'https://www.youtube.com/watch?v=YeCJTfX8xYc',
    'narration':'Microsoft Zira Desktop, en-US, speech rate '+str(json.loads((ROOT/'narration.json').read_text(encoding='utf-8'))['speech_rate'])+'; WAV clips included',
    'corrections':'Independent masks do not require independent features; gradient estimation is stochastic.',
    'chapters':[{'scene':c['scene'],'source':c['source']} for c in json.loads((ROOT/'narration.json').read_text(encoding='utf-8'))['chapters']],
}
(out/'source_provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
files.append('output/source_provenance.json')
package=out/'Dropout_Manim_Source.zip'
with ZipFile(package,'w',ZIP_DEFLATED,compresslevel=7) as z:
    for name in files:
        p=ROOT/name
        if not p.is_file():raise FileNotFoundError(p)
        z.write(p,Path('Manim')/p.relative_to(ROOT))
with ZipFile(package) as z:
    assert z.testzip() is None
    assert len([n for n in z.namelist() if n.endswith('.wav')])==52
print(package)
print('Bytes:',package.stat().st_size)
