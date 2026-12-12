from manim import *
import json
import os
from pathlib import Path
import numpy as np
import hashlib
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
BG = "#101522"
INK = "#EDF2FA"
MUTED = "#9EAEC4"
CYAN = "#58D8E8"
GOLD = "#FFD166"
CORAL = "#FF7785"
GREEN = "#81D8AD"
config.background_color = BG


def label(s, size=29, color=INK, pos=ORIGIN, font="Arial"):
    t = Text(s, font=font, font_size=size, color=color).move_to(pos)
    if t.width > 12.5:
        t.scale_to_fit_width(12.5)
    return t


def stack(lines, size=30, color=INK, gap=.36):
    return VGroup(*(label(s, size, color) for s in lines)).arrange(DOWN, buff=gap)


def equation(tex, size=36, color=INK, pos=ORIGIN):
    key=hashlib.sha256(tex.encode()).hexdigest()[:20]
    folder=ROOT/'assets'/'math';folder.mkdir(parents=True,exist_ok=True)
    if os.environ.get('DROPOUT_COLLECT_MATH'):
        (folder/f'{key}.json').write_text(json.dumps({'tex':tex}),encoding='utf-8')
        return Rectangle(width=3,height=.4,stroke_width=0).move_to(pos)
    if os.environ.get('DROPOUT_USE_LATEX')=='1':
        m=MathTex(tex,font_size=size,color=color)
    else:
        svg=folder/f'{key}.svg'
        if not svg.exists():
            from math_assets import render_math
            render_math(tex,svg)
        height=float(ET.parse(svg).getroot().attrib['height'].replace('pt',''))
        m=SVGMobject(str(svg),height=height*size/(48*72)).set_color(color)
    m.move_to(pos)
    if m.width > 12:
        m.scale_to_fit_width(12)
    return m


def network(sizes=(4, 5, 5, 2), width=9, height=3.7, center=UP*.15):
    nodes = []
    for i, n in enumerate(sizes):
        x = -width/2 + width*i/(len(sizes)-1)
        nodes.append(VGroup(*(Circle(.16, color=CYAN, fill_color=CYAN,
                                    fill_opacity=.5, stroke_width=2).move_to(
            np.array([x, height/2-height*j/max(n-1, 1), 0])+center) for j in range(n))))
    edges = VGroup()
    edge_info = []
    for li in range(len(nodes)-1):
        for a, na in enumerate(nodes[li]):
            for b, nb in enumerate(nodes[li+1]):
                line = Line(na.get_center(), nb.get_center(), color=MUTED,
                            stroke_width=1.2, stroke_opacity=.32)
                edges.add(line)
                edge_info.append((line, li, a, b))
    group = VGroup(edges, *nodes)
    return group, nodes, edge_info


def card(title, body, color=CYAN, width=3.6):
    box = RoundedRectangle(width=width, height=2.3, corner_radius=.16,
                           stroke_color=color, stroke_width=1.5,
                           fill_color=color, fill_opacity=.05)
    heading = (equation(r'L_2',26,color) if title=='L2' else label(title,26,color)).move_to(box.get_top()+DOWN*.5)
    details = stack(body, 22, gap=.22).move_to(box.get_center()+DOWN*.27)
    if details.width > width-.35:
        details.scale_to_fit_width(width-.35)
    return VGroup(box, heading, details)


class DropoutFilm(Scene):
    def construct(self):
        story = json.loads((ROOT/'storyboard.json').read_text(encoding='utf-8'))
        timing = json.loads((ROOT/'timing.json').read_text(encoding='utf-8'))
        # Preview a selected beat without changing the full source.
        selected = os.environ.get('DROPOUT_BEATS')
        indices = [int(x) for x in selected.split(',')] if selected else range(len(story))
        rng = np.random.default_rng(14)
        self.rng = rng
        segment_clock = 0.0
        for i in indices:
            beat = story[i]
            duration = timing[i]['duration']
            self.clear()
            header = label(beat['title'], 36).move_to(UP*3.17)
            rule = Line(LEFT*6.2+UP*2.7, RIGHT*6.2+UP*2.7, stroke_width=1, color=MUTED).set_opacity(.3)
            self.add(header, rule)
            # Anchor to the audio clock so frame rounding never accumulates
            # across chapters (especially with long, fractional waits).
            start = segment_clock
            segment_clock += duration
            # build.py burns the word-timed ASS captions after rendering.
            # Keeping them out of Cairo's static-frame cache avoids ghost text
            # and lets narration holds render efficiently as frozen frames.
            art, actions = self.art(beat['visual'])
            self.play(FadeIn(art, shift=UP*.12), run_time=.6)
            for k, action in enumerate(actions):
                target = start + .8 + (duration-2.1)*k/max(1, len(actions))
                if self.time < target:
                    self.wait(target-self.time)
                anims = action()
                if anims:
                    self.play(*anims, run_time=1.0)
            if self.time < start+duration-.4:
                self.wait(start+duration-.4-self.time)
            self.play(FadeOut(art), run_time=.4)

    def art(self, kind):
        if kind == 'team':
            players=VGroup()
            for j in range(5):
                head=Circle(.23,color=CYAN,fill_color=CYAN,fill_opacity=.5).move_to(UP*.5)
                body=RoundedRectangle(width=.65,height=.85,corner_radius=.15,color=CYAN,
                                      fill_color=CYAN,fill_opacity=.25).move_to(DOWN*.15)
                name=label(chr(65+j),23,MUTED,[0,-.95,0])
                players.add(VGroup(head,body,name).shift(RIGHT*(j-2)*2))
            practice=label('practice 1',30,GOLD,[0,1.9,0])
            footer=label('Changing partners. One shared task.',28,INK,[0,-1.85,0])
            def lineup(k):
                live=self.rng.random(5)>.35
                return [Transform(practice,label(f'practice {k+1}',30,GOLD,[0,1.9,0]))]+[
                    player.animate.set_opacity(1 if live[j] else .12) for j,player in enumerate(players)]
            return VGroup(players,practice,footer),[lambda k=k:lineup(k) for k in range(7)]

        if kind in ('hook','features','dropout','masks','inference','recap'):
            g, nodes, edges = (network(height=2.7, center=UP*.65)
                               if kind=='inference' else network())
            captions = VGroup(label('input', 22, MUTED, [-4.5,-2.02,0]),
                              label('learned features',22,MUTED,[0,-2.02,0]),
                              label('prediction',22,MUTED,[4.5,-2.02,0]))
            g.add(captions)
            def mask(p=.5, all_on=False):
                masks = [np.ones(len(n),dtype=bool) if j in (0,len(nodes)-1) or all_on
                         else self.rng.random(len(n)) < p for j,n in enumerate(nodes)]
                animations = []
                for j, layer in enumerate(nodes):
                    for k, node in enumerate(layer):
                        animations.append(node.animate.set_fill(CYAN if masks[j][k] else CORAL,
                                                               opacity=.65 if masks[j][k] else .08)
                                          .set_stroke(CYAN if masks[j][k] else CORAL,
                                                      opacity=1 if masks[j][k] else .25))
                for e, j, a, b in edges:
                    animations.append(e.animate.set_opacity(.38 if masks[j][a] and masks[j+1][b] else .025))
                return animations
            def pulse(j):
                return [Indicate(nodes[j], color=GOLD, scale_factor=1.12)]
            if kind == 'features':
                g.add(*(label(s,23,CYAN,[-4.5+3*j,2.32,0]) for j,s in enumerate(['pixels','edges','shapes','decision'])))
                return g, [lambda j=j:pulse(j) for j in range(4)]
            if kind == 'dropout':
                g.remove(captions)
                g.add(label('forward → prediction loss → backpropagation',26,GOLD,[0,-2.02,0]))
                return g,[lambda:mask(all_on=True),lambda:mask(),lambda:pulse(0),lambda:pulse(1),
                          lambda:pulse(2),lambda:pulse(3),lambda:pulse(2),lambda:pulse(1),lambda:mask()]
            if kind == 'inference':
                train = VGroup(label('Training',23,MUTED),
                               equation(r'\mathbb{E}_{m}[mwh]=pwh',34,GOLD)).arrange(DOWN,buff=.2)
                test = VGroup(label('Evaluation',23,MUTED),
                              equation(r'(pw)h=pwh',34,GOLD)).arrange(DOWN,buff=.2)
                formulas=VGroup(train.move_to([-3,-1.65,0]),test.move_to([3,-1.65,0]))
                g.remove(captions); g.add(formulas)
                return g, [lambda:mask(),lambda:mask(),lambda:mask(all_on=True),lambda:[Indicate(formulas,color=GOLD)],lambda:pulse(3)]
            if kind == 'recap':
                return g,[lambda:mask(),lambda:mask(),lambda:mask(),lambda:mask(all_on=True),lambda:pulse(3)]
            return g, [lambda:mask(all_on=True)]+[lambda:mask() for _ in range(7)]+[lambda:mask(all_on=True)]

        if kind == 'overfit':
            axes = Axes(x_range=[0,7,1],y_range=[0,5,1],x_length=10,y_length=3.5,
                        tips=False,axis_config={'color':MUTED,'include_ticks':False}).move_to(UP*.2)
            xs = np.array([.4,1.2,2.,2.8,3.6,4.4,5.2,6.])
            ys = .75*np.array([1.1,1.7,1.4,2.8,2.3,3.8,3.2,4.2])+.6
            dots = VGroup(*(Dot(axes.c2p(x,y),color=GOLD,radius=.07) for x,y in zip(xs,ys)))
            fit = np.poly1d(np.polyfit(xs,ys,7))
            curve = axes.plot(lambda x: float(fit(x)),x_range=[.35,6.05,.025],color=CORAL,use_smoothing=False)
            simple = axes.plot(lambda x:.375*x+1.35,x_range=[0,6.5],color=CYAN)
            new = Dot(axes.c2p(5.65,3.35),radius=.1,color=GREEN).set_opacity(0)
            note = label('illustration: training samples + one unseen example',21,MUTED,[0,-2.03,0])
            g = VGroup(axes,dots,curve,new,note)
            return g,[lambda:[Create(curve)],lambda:[Indicate(dots,color=GOLD)],lambda:[new.animate.set_opacity(1)],
                      lambda:[Transform(curve,simple)],lambda:[Indicate(new,color=GREEN)]]

        if kind in ('formula','example','inverted','quiz'):
            if kind == 'formula':
                lines = [r'm_i\sim\operatorname{Bernoulli}(p)',
                         r'\widetilde{\mathbf{h}}=\mathbf{m}\odot\mathbf{h}',
                         r'p=\Pr(m_i=1)\quad\text{(keep probability)}',
                         r'\Pr(m_i=0)=1-p\quad\text{(drop probability)}']
            elif kind == 'example':
                lines = [r'\mathbf{h}=[2,4,6,8]',r'\mathbf{m}=[1,0,1,0]',
                         r'\widetilde{\mathbf{h}}=\mathbf{m}\odot\mathbf{h}=[2,0,6,0]',
                         r'\mathbb{E}_{\mathbf{m}}[\widetilde{\mathbf{h}}]=p\mathbf{h}=[1,2,3,4]']
            elif kind == 'inverted':
                lines = [r'\text{Training: }\widetilde{\mathbf{h}}=\frac{\mathbf{m}\odot\mathbf{h}}{p}',
                         r'\frac{[2,0,6,0]}{0.5}=[4,0,12,0]',
                         r'\mathbb{E}_{\mathbf{m}}[\widetilde{\mathbf{h}}]=\mathbf{h}',
                         r'\text{Evaluation: }\mathbf{h}\longmapsto\mathbf{h}']
            else:
                lines = [r'h=6\qquad p=0.5',r'\text{Training output: }\widetilde h=\,?',
                         r'\mathbb{E}[\widetilde h]=0.5\times0+0.5\times12=6',
                         r'\text{Evaluation output: }h=6']
            items = VGroup(*(equation(s,36) for s in lines)).arrange(DOWN,buff=.5).move_to(UP*.12)
            for x in items[1:]: x.set_opacity(0)
            return items,[lambda:[Indicate(items[0],color=CYAN)]]+[
                lambda j=j:[items[j].animate.set_opacity(1).set_color(GOLD if j==2 else INK)] for j in range(1,len(items))]

        if kind == 'objective':
            left = card('ordinary training',['examples','prediction loss'],CYAN).move_to(LEFT*3)
            right = card('dropout training',['examples + masks','expected prediction loss'],GOLD,width=4.4).move_to(RIGHT*2.5)
            arrow = Arrow(LEFT*.9,RIGHT*.1,color=MUTED)
            eq = equation(r'\min_{\theta}\;\mathbb{E}_{(x,y)}\,\mathbb{E}_{\mathbf{m}}\!\left[\mathcal{L}\!\left(f_{\theta,\mathbf{m}}(x),y\right)\right]',34,INK,[0,-1.8,0])
            g=VGroup(left,right,arrow,eq)
            return g,[lambda:[Indicate(left,color=CYAN)],lambda:[Indicate(right,color=GOLD)],
                      lambda:[Indicate(eq,color=GOLD)]]

        if kind == 'ensemble':
            icons = VGroup()
            for i in range(8):
                dots = VGroup(*(Circle(.14,stroke_color=CYAN,fill_color=CYAN,
                                      fill_opacity=.8 if (i>>(2-j))&1 else .05,
                                      stroke_opacity=1 if (i>>(2-j))&1 else .2).move_to([j*.5,0,0]) for j in range(3)))
                bits = label(format(i,'03b'),18,MUTED).next_to(dots,DOWN,buff=.22)
                box = RoundedRectangle(width=2.3,height=1.2,corner_radius=.1,color=MUTED,stroke_width=1)
                icons.add(VGroup(box,dots.move_to(box.get_center()+UP*.13),bits.move_to(box.get_center()+DOWN*.32)))
            icons.arrange_in_grid(rows=2,cols=4,buff=.35).move_to(UP*.45)
            eq = equation(r'3\text{ units}\Rightarrow2^3=8\text{ masks}\qquad n\text{ units}\Rightarrow2^n\text{ masks}',30,GOLD,[0,-1.5,0])
            shared=label('All subnetworks share the same stored weights.',25,CYAN,[0,-2.03,0])
            return VGroup(icons,eq,shared),[lambda j=j:[Indicate(icons[j],color=GOLD)] for j in range(8)]

        if kind == 'compare':
            cards = VGroup(card('L2',['penalize large weights','one model'],CYAN),
                           card('dropout',['sample activations','shared parameters'],GOLD),
                           card('ensemble',['train separate models','combine predictions'],GREEN)).arrange(RIGHT,buff=.35).move_to(UP*.2)
            foot = label('Early stopping: select training duration with validation data.',25,MUTED,[0,-1.85,0])
            return VGroup(cards,foot),[lambda j=j:[Indicate(cards[j],color=[CYAN,GOLD,GREEN][j])] for j in range(3)]+[lambda:[Indicate(foot,color=CYAN)]]

        if kind == 'results':
            names=['Standard logistic','Dropout logistic','Dropout ReLU + max-norm']
            values=[1.60,1.35,1.06]
            g=VGroup()
            bars=[]
            for i,(name,val) in enumerate(zip(names,values)):
                y=1.65-i*1.13
                name_m=label(name,23,MUTED,[-3.65,y,0])
                name_m.align_to(LEFT*6,LEFT)
                bar=Rectangle(width=val*3,height=.48,stroke_width=0,fill_color=[CORAL,CYAN,GREEN][i],fill_opacity=.85).move_to([-.6+val*1.5,y,0])
                num=equation(f'{val:.2f}\\%',32,INK).next_to(bar,RIGHT,buff=.22)
                g.add(name_m,bar,num);bars.append(VGroup(bar,num))
            g.add(label('MNIST test error ↓    |    selected Table 2 rows',24,GOLD,[0,2.24,0]),
                  label('Architectures differ. Published results; no reproduction claimed.',22,MUTED,[0,-1.85,0]))
            return g,[lambda j=j:[Indicate(bars[j],color=GOLD)] for j in range(3)]

        if kind == 'rate':
            g,nodes,edges=network(sizes=(4,8,2),width=8,height=3.2,center=UP*.35)
            ptext=equation(r'\text{Keep probability: }p=1.00',32,GOLD,[0,-1.83,0]);g.add(ptext)
            def rate(p):
                on=self.rng.random(8)<p
                anim=[Transform(ptext,equation(r'\text{Keep probability: }p='+f'{p:.2f}',32,GOLD,[0,-1.83,0]))]
                anim += [node.animate.set_opacity(1 if on[k] else .08) for k,node in enumerate(nodes[1])]
                anim += [e.animate.set_opacity(.35 if on[b if li==0 else a] else .025) for e,li,a,b in edges]
                return anim
            return g,[lambda:rate(1),lambda:rate(.8),lambda:rate(.5),lambda:rate(.15),lambda:rate(.5)]

        if kind == 'limits':
            a=card('strengths',['simple mask operation','one test-time network'],GREEN,width=4.8).move_to(LEFT*2.75+UP*.3)
            b=card('trade-offs',['noisier optimization','too much → underfitting'],CORAL,width=4.8).move_to(RIGHT*2.75+UP*.3)
            foot=label('Paper: typically 2–3× training time, same architecture',27,GOLD,[0,-1.65,0])
            return VGroup(a,b,foot),[lambda:[Indicate(a,color=GREEN)],lambda:[Indicate(b,color=CORAL)],lambda:[Indicate(foot,color=GOLD)]]

        if kind == 'code':
            lines=['def dropout(h, p, training, rng):',
                   '    if not training:',
                   '        return h',
                   '    mask = rng.random(h.shape) < p',
                   '    return h * mask / p']
            code=VGroup(*(label(s,27,INK,font='Consolas') for s in lines)).arrange(DOWN,aligned_edge=LEFT,buff=.28).move_to(UP*.2)
            box=SurroundingRectangle(code,buff=.4,color=MUTED,corner_radius=.12,stroke_width=1)
            return VGroup(box,code),[lambda j=j:[Indicate(code[j],color=CYAN,scale_factor=1.025)] for j in [0,1,2,3,4]]

        raise ValueError(kind)
