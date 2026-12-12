"""Compile TeX-style notation to scalable Computer Modern outlines.

The shipped SVG cache avoids system TeX dependencies. If a formula is edited,
Matplotlib's mathtext engine regenerates it. Manim animates the vector paths.
"""
from pathlib import Path
import json
import xml.etree.ElementTree as ET


def render_math(tex,path):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.mathtext import math_to_image
    from matplotlib.font_manager import FontProperties
    matplotlib.rcParams['mathtext.fontset']='cm'
    matplotlib.rcParams['svg.fonttype']='path'
    math_to_image('$'+tex+'$',str(path),prop=FontProperties(size=48),format='svg',color='white')
    # Drop the page rectangle and empty space glyphs before importing into Manim.
    ET.register_namespace('','http://www.w3.org/2000/svg')
    ET.register_namespace('xlink','http://www.w3.org/1999/xlink')
    tree=ET.parse(path)
    for parent in tree.iter():
        for child in list(parent):
            if child.attrib.get('id')=='patch_1' or (child.tag.endswith('path') and not child.attrib.get('d')):
                parent.remove(child)
    tree.write(path,encoding='utf-8',xml_declaration=True)


if __name__=='__main__':
    for meta in (Path(__file__).resolve().parent/'assets'/'math').glob('*.json'):
        data=json.loads(meta.read_text(encoding='utf-8'))
        render_math(data['tex'],meta.with_suffix('.svg'))
        print(data['tex'],flush=True)
