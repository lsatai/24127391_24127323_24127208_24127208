"""Dropout explainer: original animated diagrams grounded in the group's theory v2.

Narration is unchanged from the reviewed slow-voice edition. Source mappings
live in narration.json; published measurements are distinguished in the voiceover.
"""
from pathlib import Path
import json
import textwrap
import wave
import itertools
import numpy as np
from manim import *

HERE = Path(__file__).resolve().parent
MANIFEST = json.loads((HERE / 'narration.json').read_text(encoding='utf-8'))
CHAPTERS = {c['scene']: c for c in MANIFEST['chapters']}
BG = '#0D121B'
INK = '#F2EDE3'
MUTED = '#9BA4AE'
BLUE = '#79BCD0'
GREEN = '#79D2B4'
ORANGE = '#E6B575'
RED = '#E77973'
DIM = '#35414E'
config.background_color = BG


def text(s, size=28, color=INK, width=None, serif=False):
    obj = Text(s, font='Georgia' if serif else 'Arial', font_size=size,
               color=color, line_spacing=.85)
    if width and obj.width > width:
        obj.scale_to_fit_width(width)
    return obj


def eq(s, size=40, color=INK, width=12.2):
    obj = MathTex(s, font_size=size, color=color)
    if obj.width > width:
        obj.scale_to_fit_width(width)
    return obj


def label(s, pos, size=25, color=INK, width=12, serif=False):
    return text(s, size, color, width, serif).move_to(pos)


def subtitle_chunks(s):
    words = s.split(); chunks = []; current = []
    for word in words:
        current.append(word)
        joined = ' '.join(current)
        if len(joined) >= 72 or (len(current) >= 8 and word[-1] in '.;:?!'):
            chunks.append(joined); current = []
    if current:
        if chunks and len(current) < 3 and len(chunks[-1]) < 80:
            chunks[-1] += ' ' + ' '.join(current)
        else:
            chunks.append(' '.join(current))
    return chunks


def wav_duration(path):
    with wave.open(str(path)) as f:
        return f.getnframes() / f.getframerate()


def value_row(values, y, color=INK, x=0, spacing=1.4, size=40):
    row = VGroup(*[eq(str(v), size, color, width=1.05) for v in values])
    for i, obj in enumerate(row):
        obj.move_to([x + (i-(len(values)-1)/2)*spacing, y, 0])
    return row


def cross_at(point, size=.15, color=RED):
    return VGroup(Line(point+[-size,-size,0],point+[size,size,0],color=color,stroke_width=2.8),
                  Line(point+[-size,size,0],point+[size,-size,0],color=color,stroke_width=2.8))


def clock_at(point, radius=.45, color=ORANGE):
    ring=Circle(radius=radius,color=color,stroke_width=2).move_to(point)
    hands=VGroup(Line(point,point+UP*radius*.7,color=color,stroke_width=2),
                 Line(point,point+RIGHT*radius*.55,color=color,stroke_width=2))
    return VGroup(ring,hands)


def probability_bar(p, center, width=3.9):
    keep=Rectangle(width=width*p,height=.22,stroke_width=0,fill_color=GREEN,fill_opacity=.9)
    drop=Rectangle(width=width*(1-p),height=.22,stroke_width=0,fill_color=RED,fill_opacity=.9)
    keep.move_to(center+LEFT*width*(1-p)/2)
    drop.move_to(center+RIGHT*width*p/2)
    return VGroup(keep,drop)


class Network(VGroup):
    def __init__(self, sizes=(3,5,3), width=7, height=2.6, **kwargs):
        super().__init__(**kwargs)
        self.sizes=sizes; self.layers=[]; self.edge_records=[]; self.kept={}
        self.crosses=[]
        radius=.12 if width<4 else .18
        for li,(x,n) in enumerate(zip(np.linspace(-width/2,width/2,len(sizes)),sizes)):
            ys=np.linspace(height/2,-height/2,n) if n>1 else [0]
            layer=VGroup(*[Circle(radius=radius,stroke_color=INK,stroke_width=1.7,
                                 fill_color=INK,fill_opacity=.65).move_to([x,y,0]) for y in ys])
            self.layers.append(layer)
            self.crosses.append(VGroup(*[cross_at(node.get_center(),radius*.95).set_opacity(0) for node in layer]))
        edges=VGroup()
        for l in range(len(sizes)-1):
            for i,a in enumerate(self.layers[l]):
                for j,b in enumerate(self.layers[l+1]):
                    e=Line(a.get_center(),b.get_center(),stroke_color=MUTED,
                           stroke_width=1,stroke_opacity=.32)
                    edges.add(e); self.edge_records.append((e,l,i,j))
        self.add(edges,*self.layers,*self.crosses)

    def mask(self,kept):
        self.kept=kept
        anims=[]
        for l,layer in enumerate(self.layers):
            for i,node in enumerate(layer):
                on=i in kept.get(l,range(len(layer)))
                anims.extend([node.animate.set_opacity(1 if on else .12),
                              self.crosses[l][i].animate.set_opacity(0 if on else 1)])
        for e,l,i,j in self.edge_records:
            on=i in kept.get(l,range(self.sizes[l])) and j in kept.get(l+1,range(self.sizes[l+1]))
            anims.append(e.animate.set_stroke(opacity=.4 if on else .025))
        return anims

    def reset_mask(self):
        return self.mask({})

    def flow(self,reverse=False,color=ORANGE):
        groups=[]
        order=range(len(self.sizes)-2,-1,-1) if reverse else range(len(self.sizes)-1)
        for layer in order:
            lines=[]
            for e,l,i,j in self.edge_records:
                if l!=layer:continue
                if i not in self.kept.get(l,range(self.sizes[l])):continue
                if j not in self.kept.get(l+1,range(self.sizes[l+1])):continue
                if len(lines)>=6:break
                line=Line(e.get_end(),e.get_start()) if reverse else e.copy()
                line.set_stroke(color=color,width=3,opacity=1)
                lines.append(ShowPassingFlash(line,time_width=.45))
            if lines:groups.append(AnimationGroup(*lines))
        return LaggedStart(*groups,lag_ratio=.45) if groups else Wait(.1)


class FilmScene(Scene):
    def setup(self):
        config.tex_dir=str(HERE/'media'/'Tex'/self.__class__.__name__)
        config.no_latex_cleanup=True
        self.chapter=CHAPTERS[self.__class__.__name__]
        self.beat_by_id={b['id']:b for b in self.chapter['beats']}
        self.cues=[]
        self.caption_bg=Rectangle(width=config.frame_width,height=1.04,
                                  fill_color='#080C13',fill_opacity=1,stroke_width=0)
        self.caption_bg.move_to(DOWN*3.48).set_z_index(100)
        self.caption=VGroup().set_z_index(101)
        heading=text(self.chapter['title'],30,width=11.7,serif=True)
        heading.to_edge(UP,buff=.36).to_edge(LEFT,buff=.55)
        number=text(self.chapter['id'],18,ORANGE).to_corner(UR,buff=.42)
        self.add(self.caption_bg,self.caption,heading,number)
        self.header_objects=[heading,number]
        self.wait(.3)

    def say(self,beat_id,animations=None,run_time=2.2,steps=None):
        """Time visual changes to narration chunks, never mutate caption updaters."""
        beat=self.beat_by_id[beat_id]
        audio=HERE/'audio'/(beat_id+'.wav')
        duration=wav_duration(audio); start=float(self.time)
        self.add_sound(str(audio))
        chunks=subtitle_chunks(beat['text'])
        weights=[len(c.split()) for c in chunks]
        boundaries=np.cumsum([0]+[duration*w/sum(weights) for w in weights])
        steps=steps or {}
        for i,c in enumerate(chunks):
            self.remove(self.caption)
            wrapped='\n'.join(textwrap.wrap(c,width=65))
            self.caption=Text(wrapped,font='Arial',font_size=25,color=INK,
                              line_spacing=.8,should_center=True)
            if self.caption.width>12.4:self.caption.scale_to_fit_width(12.4)
            self.caption.move_to(DOWN*3.43).set_z_index(101)
            self.add(self.caption)
            chunk_start=float(self.time)
            chunk_duration=float(boundaries[i+1]-boundaries[i])
            action=animations if i==0 else steps.get(i)
            if callable(action):action=action()
            if action:
                if isinstance(action,Animation):action=[action]
                self.play(*action,run_time=max(.1,min(run_time,chunk_duration-.08)))
            remaining=start+float(boundaries[i+1])-float(self.time)
            if remaining>.01:self.wait(remaining)
            self.cues.append({'start':chunk_start,'end':float(self.time),
                              'text':c,'beat':beat_id,'visual_change':bool(action)})
        remaining=start+duration+.3-float(self.time)
        if remaining>.01:self.wait(remaining)

    def tear_down(self):
        self.wait(.25)
        out=HERE/'timelines';out.mkdir(exist_ok=True)
        (out/(self.__class__.__name__+'.json')).write_text(json.dumps({
            'scene':self.__class__.__name__,'title':self.chapter['title'],
            'duration':float(self.time),'cues':self.cues},indent=2),encoding='utf-8')


class Opening(FilmScene):
    def construct(self):
        axes=Axes(x_range=[0,6,1],y_range=[0,3,1],x_length=4.7,y_length=2.6,
                  tips=False,axis_config={'color':DIM,'include_ticks':False}).move_to(LEFT*3.3+UP*.2)
        xs=np.array([.3,1.3,2.3,3.3,4.3,5.3])
        ys=np.array([1.6,.8,2.35,1.3,.65,1.9])
        points=VGroup(*[Dot(axes.c2p(x,y),radius=.055,color=INK) for x,y in zip(xs,ys)])
        curve=VMobject(color=ORANGE,stroke_width=3).set_points_smoothly([axes.c2p(x,y) for x,y in zip(xs,ys)])
        new=VGroup(*[cross_at(axes.c2p(x,y),.1,RED) for x,y in [(1.8,.6),(3.8,2.4),(5,1)]])
        net=Network(width=4.5,height=2.3).move_to(RIGHT*3.25+UP*.2)
        familiar=label('Training examples',[-3.3,-1.65,0],23,ORANGE)
        unseen=label('New examples',[-3.3,-2.12,0],23,RED)
        self.add(axes,points,net)
        self.say('01a',[Create(curve),FadeIn(familiar)],steps={
            1:[FadeIn(new),FadeIn(unseen)],2:lambda:[net.flow(color=BLUE)]})
        title=label('DROPOUT',[0,2.05,0],53,ORANGE,serif=True)
        self.say('01b',[FadeOut(VGroup(axes,points,curve,new,familiar,unseen)),
                         net.animate.move_to(UP*.05),Write(title)],steps={
            1:lambda:net.mask({1:[0,2,4]}),2:lambda:[net.flow()]})
        roadmap=VGroup(*[text(s,23,c) for s,c in [('Masks',ORANGE),('One prediction',GREEN),('Evidence',BLUE)]])
        roadmap.arrange(RIGHT,buff=1.6).move_to(DOWN*2)
        links=VGroup(*[Arrow(roadmap[i].get_right()+RIGHT*.15,roadmap[i+1].get_left()+LEFT*.15,
                            color=MUTED,buff=0,stroke_width=2) for i in range(2)])
        self.say('01c',[FadeIn(roadmap),Create(links)],steps={1:lambda:[*net.reset_mask(),Indicate(roadmap[1],color=GREEN)]})


class Overfitting(FilmScene):
    def construct(self):
        axes=Axes(x_range=[0,10,2],y_range=[0,1.1,.2],x_length=8.8,y_length=3,
                  tips=False,axis_config={'color':MUTED,'include_ticks':False}).shift(UP*.25)
        xl=label('Training progress',axes.c2p(5,-.13),23,MUTED)
        yl=text('Error',23,MUTED).rotate(PI/2).next_to(axes.y_axis,LEFT,buff=.25)
        train_f=lambda x:.8*np.exp(-.44*x)+.08
        val_f=lambda x:.68*np.exp(-.55*x)+.22+.013*max(0,x-4)**2
        train=axes.plot(train_f,x_range=[0,4],color=ORANGE)
        valid=axes.plot(val_f,x_range=[0,4],color=GREEN)
        legend=VGroup(text('Training',25,ORANGE),text('Validation',25,GREEN)).arrange(RIGHT,buff=.8).move_to(UP*2.25)
        self.say('02a',[Create(axes),FadeIn(xl),FadeIn(yl)],steps={1:[FadeIn(legend[0])],2:[FadeIn(legend[1])]})
        train_full=axes.plot(train_f,x_range=[0,10],color=ORANGE)
        valid_full=axes.plot(val_f,x_range=[0,10],color=GREEN)
        gap=DashedLine(axes.c2p(9,train_f(9)),axes.c2p(9,val_f(9)),color=RED)
        self.say('02b',[Create(train),Create(valid)],steps={
            1:[Transform(train,train_full),Transform(valid,valid_full)],2:[Create(gap)]})
        chart=VGroup(axes,xl,yl,train,valid,legend,gap)
        clues=VGroup(*[text(s,24) for s in ['Word','Layout','Sender']]).arrange(DOWN,buff=.6).move_to([2.3,.25,0])
        result=Circle(radius=.35,color=ORANGE).move_to([5,.25,0])
        lines=VGroup(*[Line(c.get_right()+RIGHT*.12,result.get_left(),color=ORANGE,stroke_opacity=.6) for c in clues])
        mail=label('Spam?',result.get_center()+DOWN*.8,23,ORANGE)
        self.say('02c',[chart.animate.scale(.58).move_to([-3.3,.25,0])],steps={
            1:[FadeIn(clues),Create(result),Create(lines),FadeIn(mail)],
            2:[Indicate(lines,color=ORANGE)]})
        dropped=cross_at(clues[1].get_center(),.25)
        alt=label('Alternative evidence',[3.5,-1.9,0],25,GREEN)
        self.say('02d',[Indicate(gap,color=RED)],steps={
            1:[FadeIn(dropped),clues[1].animate.set_opacity(.15),lines[1].animate.set_opacity(.1)],
            2:[FadeIn(alt),Indicate(VGroup(lines[0],lines[2]),color=GREEN)]})


class CoAdaptation(FilmScene):
    def construct(self):
        net=Network((3,5,3),width=7.4,height=2.6)
        heading=label('A fixed team',[0,2.25,0],29,ORANGE,serif=True)
        self.add(net)
        partners=VGroup(net.layers[1][1],net.layers[1][3])
        self.say('03a',[FadeIn(heading),net.flow()],steps={
            1:[Indicate(partners,color=ORANGE)],2:[Circumscribe(partners,color=ORANGE,buff=.15)]})
        specific=label('One familiar collaboration',[0,-2.05,0],25,ORANGE)
        self.say('03b',[Write(specific)],steps={1:lambda:[net.flow(color=ORANGE)],
            2:[specific.animate.set_color(RED)]})
        other=Network((3,5,3),width=7.4,height=2.6).scale(.61).move_to([3.35,-.05,0])
        changing=label('Changing partners',[3.35,2.05,0],28,GREEN,serif=True)
        fixed=label('Fixed partners',[-3.35,2.05,0],28,ORANGE,serif=True)
        self.say('03c',[FadeOut(specific),ReplacementTransform(heading,fixed),
                        net.animate.scale(.61).move_to([-3.35,-.05,0]),FadeIn(other),FadeIn(changing)],steps={
            1:lambda:other.mask({1:[0,2,4]}),2:lambda:other.mask({1:[1,3,4]})})
        cooperation=label('Useful across different contexts',[0,-2.05,0],27,GREEN)
        self.say('03d',[FadeIn(cooperation)],steps={
            1:lambda:[other.flow(color=GREEN)],2:lambda:other.mask({1:[0,1,3]})})


class BernoulliMasks(FilmScene):
    def construct(self):
        net=Network((3,4,3),width=4.7,height=2.8).move_to([-3.35,.1,0])
        bern=eq(r'r_j^{(l)}\sim\mathrm{Bernoulli}(p_l)',35,ORANGE,width=5.5).move_to([3.1,2.12,0])
        bar=probability_bar(.5,np.array([3.1,.8,0]))
        choices=VGroup(label('1: keep',[2,.25,0],25,GREEN),label('0: drop',[4.2,.25,0],25,RED))
        keep=label('p = keep probability',[3.1,-.6,0],26,ORANGE)
        self.add(net)
        self.say('04a',[Write(bern),FadeIn(bar)],steps={1:[FadeIn(choices),FadeIn(keep)]})
        headers=VGroup(*[label(s,[x,1.35,0],25,c) for s,x,c in [('h',1.5,BLUE),('r',3,ORANGE),('r h',4.5,GREEN)]])
        h=VGroup(*[eq(str(v),31,BLUE).move_to([1.5,.75-i*.65,0]) for i,v in enumerate([2,1,3,4])])
        r=VGroup(*[eq(str(v),31,GREEN if v else RED).move_to([3,.75-i*.65,0]) for i,v in enumerate([1,0,1,0])])
        out=VGroup(*[eq(str(v),31,GREEN if v else MUTED).move_to([4.5,.75-i*.65,0]) for i,v in enumerate([2,0,3,0])])
        formula=eq(r'\widetilde{\mathbf h}=\mathbf r\odot\mathbf h',34,ORANGE,width=5.5).move_to([3.1,2.12,0])
        self.say('04b',[FadeOut(VGroup(bar,choices,keep)),ReplacementTransform(bern,formula),
                        FadeIn(headers),FadeIn(h),FadeIn(r),TransformFromCopy(h[0],out[0]),TransformFromCopy(h[2],out[2])],steps={
            1:lambda:[*net.mask({1:[0,2]}),FadeIn(out[1]),FadeIn(out[3])]})
        rows=VGroup(*[eq(r'\mathbf r^{('+str(i+1)+r')}=('+s+r')',30,c,width=5.3)
                     for i,(s,c) in enumerate([('1,0,1,0',ORANGE),('0,1,1,1',GREEN),('1,1,0,0',BLUE)])])
        rows.arrange(DOWN,buff=.6).move_to([3.1,.2,0])
        fresh=label('Each example gets its own mask',[3.1,2.12,0],24,ORANGE,width=5.4)
        self.say('04c',[FadeOut(VGroup(headers,h,r,out)),ReplacementTransform(formula,fresh),FadeIn(rows[0])],steps={
            1:lambda:[FadeIn(rows[1]),*net.mask({1:[1,2,3]})],
            2:lambda:[FadeIn(rows[2]),*net.mask({1:[0,1]})]})
        derivative=eq(r'\frac{\partial\ell}{\partial\mathbf h}=\mathbf r\odot\frac{\partial\ell}{\partial\widetilde{\mathbf h}}',35,width=5.5).move_to([3.1,.5,0])
        same=label('Same mask',[3.1,2.12,0],29,ORANGE,serif=True)
        gradient=label('Dropped branch: zero gradient',[3.1,-1.15,0],23,RED,width=5.4)
        self.say('04d',lambda:[FadeOut(rows),ReplacementTransform(fresh,same),Write(derivative),net.flow(reverse=True)],steps={
            1:[FadeIn(gradient)],2:[Indicate(net.layers[1][0],color=GREEN)]})
        temporary=label('Temporary removal',[3.1,.8,0],34,GREEN,width=5.3,serif=True)
        self.say('04e',lambda:[FadeOut(VGroup(derivative,gradient,same)),FadeIn(temporary),*net.reset_mask()],steps={
            1:lambda:net.mask({1:[0,2,3]}),2:lambda:[net.flow(color=GREEN)]})


class MaskExample(FilmScene):
    def construct(self):
        h=value_row([2,1,3,4],1.3,BLUE,x=.7,spacing=1.55)
        r=value_row([1,0,1,0],.2,ORANGE,x=.7,spacing=1.55)
        out=value_row([2,0,3,0],-.9,GREEN,x=.7,spacing=1.55)
        labs=VGroup(*[label(s,[-4.8,y,0],25,c) for s,y,c in [('Activation',1.3,BLUE),('Mask',.2,ORANGE),('Output',-.9,GREEN)]])
        separators=VGroup(*[Line([x,-1.35,0],[x,1.8,0],color=DIM,stroke_width=1)
                            for x in [-.85,.7,2.25]])
        rule=eq(r'\widetilde{\mathbf h}=\mathbf r\odot\mathbf h',34,ORANGE).move_to(UP*2.3)
        self.say('05a',[FadeIn(h),FadeIn(labs[0]),Write(rule)],steps={
            1:[FadeIn(r),FadeIn(labs[1]),Create(separators)],
            2:[FadeIn(labs[2]),LaggedStart(*[TransformFromCopy(h[i],out[i]) for i in range(4)],lag_ratio=.25)]})
        count=eq(r'p=0.5,\qquad \mathbb E[K]=np=2',33,ORANGE).move_to(UP*2.3)
        k=label('This draw: K = 2',[.7,-2.05,0],26,GREEN)
        r_one=value_row([0,0,1,0],.2,ORANGE,x=.7,spacing=1.55)
        o_one=value_row([0,0,3,0],-.9,GREEN,x=.7,spacing=1.55)
        r_three=value_row([1,1,0,1],.2,ORANGE,x=.7,spacing=1.55)
        o_three=value_row([2,1,0,4],-.9,GREEN,x=.7,spacing=1.55)
        self.say('05b',[ReplacementTransform(rule,count),FadeIn(k)],steps={
            1:[Transform(r,r_one),Transform(out,o_one),Transform(k,label('Another draw: K = 1',[.7,-2.05,0],26,ORANGE))],
            2:[Transform(r,r_three),Transform(out,o_three),Transform(k,label('Another draw: K = 3',[.7,-2.05,0],26,GREEN))]})
        mask_boxes=VGroup(*[SurroundingRectangle(v,color=ORANGE,buff=.18,stroke_width=1.5) for v in r])
        mask_title=label('Masks: independent draws',[0,2.3,0],29,ORANGE,serif=True)
        feature_title=label('Features may be correlated',[.7,-2.05,0],28,BLUE)
        self.say('05c',[ReplacementTransform(count,mask_title),Create(mask_boxes)],steps={
            1:[ReplacementTransform(k,feature_title),Indicate(h,color=BLUE)],
            2:[Indicate(mask_boxes,color=ORANGE),Indicate(feature_title,color=BLUE)]})


class SharedEnsemble(FilmScene):
    def construct(self):
        title=eq(r'n\ \mathrm{binary\ decisions}\quad\longrightarrow\quad 2^n\ \mathrm{masks}',36,ORANGE).move_to(UP*2.2)
        root=Dot([-5.1,0,0],radius=.06,color=ORANGE)
        levels=[[root]]; branches=VGroup()
        for depth in range(1,4):
            count=2**depth
            level=[Dot([-5.1+depth*1.65,y,0],radius=.055,color=INK)
                   for y in np.linspace(1.55,-1.55,count)]
            for j,node in enumerate(level):
                branches.add(Line(levels[-1][j//2].get_center(),node.get_center(),color=DIM,stroke_width=1.4))
            levels.append(level)
        tree=VGroup(root,branches,*[VGroup(*level) for level in levels[1:]])
        patterns=list(itertools.product([0,1],repeat=3))
        bits=VGroup(*[eq(''.join(map(str,b)),24,ORANGE).move_to([1.05,y,0])
                     for b,y in zip(patterns,np.linspace(1.55,-1.55,8))])
        example=eq(r'2^3=8',52,GREEN).move_to([4,.1,0])
        self.say('06a',[Write(title),LaggedStart(*[Create(b) for b in branches],lag_ratio=.06),FadeIn(root),
                       FadeIn(VGroup(*[VGroup(*level) for level in levels[1:]]))],steps={
            1:[FadeIn(bits),Write(example)]})
        nets=VGroup(*[Network((3,3,2),width=2.55,height=1.4) for _ in range(3)]).arrange(RIGHT,buff=1.55).move_to(UP*.6)
        shared=eq(r'\mathbf W',48,GREEN).move_to(DOWN*1.75)
        outline=SurroundingRectangle(shared,color=GREEN,buff=.25,corner_radius=.1)
        wires=VGroup(*[Line(outline.get_top(),n.get_bottom()+DOWN*.15,color=GREEN,stroke_width=1.6) for n in nets])
        shared_title=label('One set of shared weights',[0,2.25,0],31,GREEN,serif=True)
        self.say('06b',[FadeOut(VGroup(tree,bits,example)),ReplacementTransform(title,shared_title),FadeIn(nets)],steps={
            1:lambda:[Write(shared),Create(outline),Create(wires),
                       *nets[0].mask({1:[0,2]}),*nets[1].mask({1:[1,2]}),*nets[2].mask({1:[0,1]})],
            2:lambda:[Indicate(shared,color=GREEN),*[n.flow(color=GREEN) for n in nets]]})
        storage=label('Many configurations',[0,2.25,0],33,ORANGE,serif=True)
        one=label('One parameter set',[0,-2.45,0],25,GREEN)
        self.say('06c',[ReplacementTransform(shared_title,storage),FadeIn(one)],steps={
            1:[Indicate(VGroup(shared,outline),color=GREEN)],
            2:lambda:[*nets[0].mask({1:[1]}),*nets[1].mask({1:[0,1,2]}),*nets[2].mask({1:[2]})]})
        formula=eq(r'P(\mathbf r)=p^s(1-p)^{n-s}',37,ORANGE).move_to(UP*2.2)
        axis=Line([-5.1,-1.5,0],[5.1,-1.5,0],color=MUTED,stroke_width=1.5)
        probability_axis=VGroup(Line([-5.1,-1.5,0],[-5.1,1.15,0],color=MUTED,stroke_width=1.5),
                               text('P(mask)',21,MUTED).rotate(PI/2).move_to([-5.8,-.2,0]),
                               label('0.5',[-5.43,1,0],18,MUTED))
        bars=VGroup(); bit_labels=VGroup()
        for i,b in enumerate(patterns):
            x=-4.55+i*1.3
            bar=Rectangle(width=.6,height=.625,stroke_width=0,fill_color=ORANGE,fill_opacity=.85).move_to([x,-1.1875,0])
            bars.add(bar)
            bit_labels.add(label(''.join(map(str,b)),[x,-1.85,0],20,MUTED))
        p_label=label('p = 0.5',[0,.65,0],32,GREEN)
        unequal=VGroup()
        for i,b in enumerate(patterns):
            probability=.8**sum(b)*.2**(3-sum(b))
            height=probability*5
            unequal.add(Rectangle(width=.6,height=height,stroke_width=0,fill_color=GREEN,
                                 fill_opacity=.85).move_to([-4.55+i*1.3,-1.5+height/2,0]))
        self.say('06d',[FadeOut(VGroup(nets,shared,outline,wires,one)),ReplacementTransform(storage,formula),
                        Create(axis),FadeIn(probability_axis),FadeIn(bit_labels),FadeIn(p_label),LaggedStart(*[GrowFromEdge(b,DOWN) for b in bars],lag_ratio=.1)],steps={
            1:[Transform(bars,unequal),Transform(p_label,label('p = 0.8',[0,1.25,0],32,GREEN))]})


class TestTimeScaling(FilmScene):
    def construct(self):
        nets=VGroup(*[Network((3,4,2),width=2.6,height=1.6) for _ in range(3)]).arrange(RIGHT,buff=1.5).move_to(UP*.2)
        self.add(nets)
        self.play(*nets[0].mask({1:[0,2]}),*nets[1].mask({1:[1,3]}),*nets[2].mask({1:[0,1,3]}),run_time=.5)
        many=label('Many sampled networks',[0,2.2,0],30,ORANGE,serif=True)
        full=Network((3,4,2),width=7.2,height=2.4).move_to(UP*.2)
        test=label('One full network at test time',[0,2.2,0],31,GREEN,serif=True)
        self.say('07a',[FadeIn(many)],steps={1:[FadeOut(nets),FadeIn(full),ReplacementTransform(many,test)]})
        source=Circle(radius=.22,color=INK,fill_color=INK,fill_opacity=.8).move_to([-2.5,.5,0])
        dest=Circle(radius=.22,color=INK,fill_color=INK,fill_opacity=.8).move_to([2.5,.5,0])
        edge=Arrow(source.get_right(),dest.get_left(),buff=.15,color=ORANGE,stroke_width=5)
        h_label=eq('h',32,BLUE).next_to(source,DOWN,buff=.25)
        w_label=eq('w',44,ORANGE).move_to([0,1.12,0])
        rule=eq(r'w_{\mathrm{test}}=p\,w',42,GREEN).move_to(DOWN*1.45)
        self.say('07b',[FadeOut(full),FadeIn(VGroup(source,dest,h_label)),Create(edge),Write(w_label)],steps={
            1:[Write(rule)],2:[Transform(w_label,eq(r'0.5w',44,GREEN).move_to([0,1.12,0])),edge.animate.set_stroke(color=GREEN,width=2.5)]})
        sample_axis=Line([-4.7,-1.4,0],[4.7,-1.4,0],color=MUTED)
        samples=VGroup(*[Rectangle(width=.45,height=1.5 if on else .025,stroke_width=0,
                                  fill_color=ORANGE if on else DIM,fill_opacity=.9)
                         .move_to([x,-1.4+(.75 if on else .0125),0]) for x,on in zip([-3.3,-1.1,1.1,3.3],[1,0,1,0])])
        marks=VGroup(*[label(s,[x,-1.8,0],24,MUTED) for s,x in zip(['h','0','h','0'],[-3.3,-1.1,1.1,3.3])])
        mean=DashedLine([-4.7,-.65,0],[4.7,-.65,0],color=GREEN)
        mean_label=eq(r'ph',30,GREEN).move_to([5.15,-.65,0])
        expectation=eq(r'\mathbb E[rh\mid h]=ph',43,GREEN).move_to(UP*1.55)
        sample_p=eq(r'p=0.5',29,ORANGE).move_to(UP*.65)
        self.say('07c',[FadeOut(VGroup(source,dest,h_label,edge,w_label,rule)),Create(sample_axis),FadeIn(marks),
                        FadeIn(sample_p),LaggedStart(*[GrowFromEdge(b,DOWN) for b in samples],lag_ratio=.18)],steps={
            1:[Create(mean),FadeIn(mean_label),Write(expectation)],2:[Indicate(expectation,color=GREEN)]})
        nonlin=eq(r'\mathbb E[\phi(Z)]\ne\phi(\mathbb E[Z])',40,ORANGE).move_to(UP*2.15)
        left=VGroup(label('Apply ReLU, then average',[-3.1,1.15,0],24,ORANGE,width=5.7),
                    eq(r'(-1,1)\to(0,1)\to0.5',34,ORANGE,width=5.6).move_to([-3.1,-.05,0]))
        right=VGroup(label('Average, then apply ReLU',[3.1,1.15,0],24,BLUE,width=5.7),
                     eq(r'(-1,1)\to0\to0',34,BLUE,width=5.6).move_to([3.1,-.05,0]))
        approx=label('Deep model averaging: approximate',[0,-1.8,0],28,ORANGE)
        example_values=eq(r'P(Z=-1)=P(Z=1)=\tfrac12',28,MUTED).move_to(DOWN*.95)
        self.say('07d',[FadeOut(VGroup(test,sample_axis,samples,marks,mean,mean_label,expectation,sample_p)),Write(nonlin)],steps={
            1:[FadeIn(left),FadeIn(right),FadeIn(example_values)],2:[FadeIn(approx)],3:[Indicate(nonlin,color=ORANGE)]})
        feature=label('Fixed features',[-4,1,0],29,BLUE,serif=True)
        softmax=label('Softmax',[0,1,0],29,ORANGE,serif=True)
        geometric=label('Normalized\ngeometric mean',[4,.9,0],27,GREEN,width=3.5,serif=True)
        arrows=VGroup(Arrow([-2.4,1,0],[-1.2,1,0],color=MUTED,buff=0),Arrow([1.2,1,0],[2.3,1,0],color=MUTED,buff=0))
        special=label('An exact special case',[0,-.85,0],32,GREEN,serif=True)
        arithmetic=label('Arithmetic averaging remains different',[0,-1.8,0],25,ORANGE)
        self.say('07e',[FadeOut(VGroup(nonlin,left,right,approx,example_values)),FadeIn(feature),FadeIn(softmax),Create(arrows)],steps={
            1:[FadeIn(geometric),FadeIn(special)],2:[FadeIn(arithmetic)]})


class InvertedConvention(FilmScene):
    def construct(self):
        paper_title=label('Paper convention',[-3.35,2.15,0],29,BLUE,serif=True)
        inv_title=label('Inverted convention',[3.35,2.15,0],29,ORANGE,serif=True)
        divider=Line([0,1.7,0],[0,-1.05,0],color=DIM)
        train_label=label('TRAIN',[-5.8,.95,0],19,MUTED)
        test_label=label('TEST',[-5.8,-.15,0],19,MUTED)
        paper_train=eq(r'rh',43,BLUE).move_to([-3.35,.95,0])
        paper_test=eq(r'ph',43,BLUE).move_to([-3.35,-.15,0])
        inv_train=eq(r'\frac r p h',43,ORANGE).move_to([3.35,.95,0])
        inv_test=eq(r'h',43,GREEN).move_to([3.35,-.15,0])
        self.add(paper_title,inv_title,divider,train_label,test_label,paper_train,paper_test)
        expectation=eq(r'\mathbb E\!\left[\frac r p h\mid h\right]=h',34,GREEN).move_to(DOWN*2)
        self.say('08a',[Write(inv_train)],steps={1:[Write(expectation)],2:[Write(inv_test),Circumscribe(inv_test,color=GREEN)]})
        before=eq(r'(2,0,3,0)',33,BLUE,width=5.5).move_to([-3.35,-1.25,0])
        after=eq(r'(4,0,6,0)',33,ORANGE,width=5.5).move_to([3.35,-1.25,0])
        scale=label('p = 0.5',[0,-2.15,0],27,ORANGE)
        arrow=Arrow([-1.25,-1.25,0],[1.25,-1.25,0],color=ORANGE,buff=.15)
        self.say('08b',[FadeOut(expectation),Write(before),FadeIn(scale)],steps={
            1:[Create(arrow),TransformFromCopy(before,after)],2:[Indicate(after,color=ORANGE)]})
        naming=label('Paper p: KEEP     PyTorch p: DROP',[0,.8,0],28,ORANGE)
        bar=probability_bar(.8,np.array([0,-.05,0]),width=8)
        percentages=VGroup(label('80% keep',[-1,-.65,0],26,GREEN),label('20% drop',[3.2,-.65,0],25,RED))
        code=label('nn.Dropout(p=0.2)',[0,-1.75,0],32,GREEN)
        old=VGroup(divider,train_label,test_label,paper_train,paper_test,inv_train,inv_test,before,after,scale,arrow)
        self.say('08c',[FadeOut(old),FadeOut(paper_title),FadeOut(inv_title),FadeIn(naming)],steps={
            1:[FadeIn(bar),FadeIn(percentages)],2:[Write(code)]})
        once=label('Scale once',[0,1.75,0],42,ORANGE,serif=True)
        train=eq(r'\mathrm{train}:\ \frac r p h',40,ORANGE).move_to([-3,.05,0])
        test=eq(r'\mathrm{test}:\ h',40,GREEN).move_to([3,.05,0])
        flow=Arrow([-1,.05,0],[1,.05,0],color=MUTED,buff=.1)
        self.say('08d',[FadeOut(VGroup(naming,bar,percentages,code)),FadeIn(once),Write(train),Create(flow),Write(test)],steps={
            1:[Circumscribe(test,color=GREEN)],2:[Indicate(train,color=ORANGE)]})


class LinearIdentity(FilmScene):
    def construct(self):
        assumptions=VGroup(*[text(s,24,c) for s,c in [('Linear model',BLUE),('Squared loss',ORANGE),('Independent masks',GREEN)]])
        assumptions.arrange(RIGHT,buff=.7).move_to(UP*2.2)
        objective=eq(r'\mathbb E_R\!\left[\|\mathbf y-(R\odot X)\mathbf w\|^2\right]',44).move_to(UP*.7)
        self.say('09a',[FadeIn(assumptions[0])],steps={
            1:[FadeIn(assumptions[1]),FadeIn(assumptions[2])],2:[Write(objective)]})
        decomp=MathTex(
            r'\mathbb E[(y-S)^2]',r'=',r'(y-\mathbb E[S])^2',r'+',r'\mathrm{Var}(S)',font_size=35,color=INK)
        decomp[2].set_color(BLUE);decomp[4].set_color(ORANGE)
        decomp.move_to(DOWN*.75)
        variance=label('Expected squared error',[0,-1.9,0],25,BLUE)
        self.say('09b',[Write(decomp[0]),FadeIn(variance)],steps={
            1:[Write(decomp[1:]),Transform(variance,label('Mean error + prediction variance',[0,-1.9,0],25,ORANGE))]})
        identity=MathTex(r'\|\mathbf y-pX\mathbf w\|^2',r'+',r'p(1-p)\|\Gamma\mathbf w\|^2',font_size=40,color=INK)
        identity[0].set_color(BLUE);identity[2].set_color(ORANGE);identity.move_to(UP*.55)
        gamma=eq(r'\Gamma_{jj}=\sqrt{\sum_i X_{ij}^{\,2}}',36,GREEN).move_to(DOWN*.9)
        braces=VGroup(Brace(identity[0],DOWN,color=BLUE),Brace(identity[2],DOWN,color=ORANGE))
        self.say('09c',[FadeOut(VGroup(decomp,variance)),ReplacementTransform(objective,identity),Create(braces)],steps={
            1:[Write(gamma)],2:[Indicate(gamma,color=GREEN)]})
        ridge=MathTex(r'\|\mathbf y-X\boldsymbol\beta\|^2',r'+',r'\frac{1-p}{p}\|\Gamma\boldsymbol\beta\|^2',font_size=40,color=INK)
        ridge[0].set_color(BLUE);ridge[2].set_color(ORANGE);ridge.move_to(UP*.55)
        beta=eq(r'\boldsymbol\beta=p\mathbf w,\qquad\lambda=\frac{1-p}{p}',32,GREEN).move_to(DOWN*.9)
        strengths=VGroup(*[eq(s,28,c,width=3.6) for s,c in [
            (r'p=.8\Rightarrow\lambda=.25',BLUE),(r'p=.5\Rightarrow\lambda=1',ORANGE),(r'p=.2\Rightarrow\lambda=4',RED)]])
        strengths.arrange(RIGHT,buff=.55).move_to(DOWN*2.1)
        self.say('09d',[FadeOut(braces),ReplacementTransform(identity,ridge),ReplacementTransform(gamma,beta)],steps={
            1:[LaggedStart(*[FadeIn(s) for s in strengths],lag_ratio=.35)]})
        exact=label('Exact under these assumptions',[0,-2.1,0],28,GREEN,serif=True)
        self.say('09e',[FadeOut(strengths),FadeIn(exact),Circumscribe(assumptions,color=GREEN,buff=.2)],steps={
            1:[Transform(exact,label('Deep networks: no general L2 identity',[0,-2.1,0],27,ORANGE))]})


def domain_icons():
    image_icon=VGroup(Rectangle(width=1.3,height=1,color=BLUE,stroke_width=2),
                      Circle(radius=.1,color=BLUE,fill_color=BLUE,fill_opacity=1).shift(UP*.2+RIGHT*.3),
                      VMobject(color=BLUE,stroke_width=2).set_points_as_corners([[-.5,-.3,0],[-.1,.15,0],[.2,-.25,0],[.5,.05,0]]))
    sound=VGroup(*[Line([x,-h,0],[x,h,0],color=ORANGE,stroke_width=3)
                   for x,h in zip(np.linspace(-.6,.6,9),[.1,.22,.38,.5,.25,.4,.2,.3,.12])])
    writing=VGroup(*[Line([-.6,y,0],[.6-(i%2)*.25,y,0],color=GREEN,stroke_width=2.5)
                     for i,y in enumerate([.45,.15,-.15,-.45])])
    dna=VGroup()
    for y in np.linspace(-.5,.5,7):
        x=.45*np.cos(y*5)
        dna.add(Line([-x,y,0],[x,y,0],color=BLUE,stroke_width=2),
                Dot([-x,y,0],radius=.045,color=ORANGE),Dot([x,y,0],radius=.045,color=GREEN))
    icons=VGroup(image_icon,sound,writing,dna)
    icons.arrange(RIGHT,buff=1.65).move_to(UP*.5)
    names=VGroup(*[label(name,icon.get_center()+DOWN*1.3,25,c)
                   for name,icon,c in zip(['Vision','Speech','Text','Biology'],icons,[BLUE,ORANGE,GREEN,BLUE])])
    return icons,names


class PublishedEvidence(FilmScene):
    def construct(self):
        arch=label('MNIST  /  Table 9',[0,2.25,0],28,ORANGE,serif=True)
        architecture=label('ReLU 784–1024–1024–2048–10',[0,1.7,0],22,MUTED)
        axes=Axes(x_range=[0,4.5,1],y_range=[0,2,.5],x_length=8.8,y_length=2.45,
                  tips=False,axis_config={'color':MUTED,'include_ticks':False}).shift(UP*.1+RIGHT*.1)
        yl=text('Test error (%)',23,MUTED).rotate(PI/2).next_to(axes.y_axis,LEFT,buff=.85)
        ticks=VGroup(*[label(str(v),axes.c2p(-.16,v),18,MUTED) for v in [.5,1,1.5,2]])
        self.say('10a',[FadeIn(arch),Create(axes),FadeIn(yl),FadeIn(ticks)],steps={
            1:[FadeIn(architecture)],2:[Indicate(yl,color=GREEN)]})
        names=['L2','Max-norm','Dropout\n+ L2','Dropout\n+ max-norm']
        values=[1.62,1.35,1.25,1.05];colors=[MUTED,BLUE,ORANGE,GREEN]
        bars=VGroup();labels=VGroup();nums=VGroup()
        for i,(name,v,color) in enumerate(zip(names,values,colors)):
            base=axes.c2p(i+.7,0);top=axes.c2p(i+.7,v)
            bar=Rectangle(width=.7,height=top[1]-base[1],fill_color=color,fill_opacity=.9,stroke_width=0).move_to((base+top)/2)
            bars.add(bar);nums.add(label(f'{v:.2f}%',top+UP*.21,24,color))
            labels.add(label(name,base+DOWN*.4,19,color,width=1.85))
        self.say('10b',[GrowFromEdge(bars[0],DOWN),FadeIn(labels[0]),FadeIn(nums[0])],steps={
            1:[LaggedStart(GrowFromEdge(bars[1],DOWN),GrowFromEdge(bars[2],DOWN),lag_ratio=.65),FadeIn(labels[1:3]),FadeIn(nums[1:3])],
            2:[GrowFromEdge(bars[3],DOWN),FadeIn(labels[3]),FadeIn(nums[3])]})
        reduction=label('1.62% → 1.05%',[0,-2.42,0],27,GREEN)
        relative=label('−0.57 points     ≈35.2% relative reduction',[0,-2.42,0],25,GREEN)
        self.say('10c',[Write(reduction),Indicate(bars[3],color=GREEN)],steps={
            1:[ReplacementTransform(reduction,relative)],2:[Indicate(arch,color=ORANGE)]})
        icons,domain_names=domain_icons()
        chart=VGroup(arch,architecture,axes,yl,ticks,bars,labels,nums,relative)
        broader=label('Evidence across several domains',[0,2.2,0],31,ORANGE,serif=True)
        conditions=label('Benefits depend on the setting',[0,-2.15,0],28,GREEN)
        self.say('10d',[FadeOut(chart),FadeIn(broader),LaggedStart(*[FadeIn(icon) for icon in icons],lag_ratio=.2),FadeIn(domain_names)],steps={
            1:[FadeIn(conditions)],2:[Indicate(conditions,color=ORANGE)]})


class PracticalLimits(FilmScene):
    def construct(self):
        formula=eq(r'\mathbb E[K]=np',43,ORANGE).move_to(UP*2.2)
        wide=Network((3,8,2),width=4.2,height=2.65).move_to([-3.3,.1,0])
        narrow=Network((3,4,2),width=4.2,height=2.65).move_to([3.3,.1,0])
        wide_name=eq(r'n=8,\ p=.5',29,BLUE).move_to([-3.3,-1.7,0])
        narrow_name=eq(r'n=4,\ p=.25',29,ORANGE).move_to([3.3,-1.7,0])
        means=VGroup(label('4 active on average',[-3.3,-2.3,0],23,BLUE),
                     label('1 active on average',[3.3,-2.3,0],23,ORANGE))
        self.say('11a',[FadeIn(formula),FadeIn(wide),FadeIn(narrow)],steps={
            1:lambda:[FadeIn(wide_name),FadeIn(narrow_name),FadeIn(means),*wide.mask({1:[0,2,4,6]}),*narrow.mask({1:[2]})],
            2:[Circumscribe(narrow.layers[1],color=RED,buff=.13)]})
        stacks=VGroup()
        for x,count in [(-3.1,'100'),(3.1,'500')]:
            cards=VGroup(*[RoundedRectangle(width=1.4,height=1.7,corner_radius=.08,color=MUTED,stroke_width=1.5,
                                            fill_color=BG,fill_opacity=1).move_to([x+i*.09,.25+i*.08,0]) for i in range(4)])
            stacks.add(VGroup(cards,label(count,[x,-1.35,0],34,ORANGE)))
        data_title=label('Labeled examples still matter',[0,2.2,0],31,ORANGE,serif=True)
        no_gain=label('No gain in the paper’s tested setup',[0,-2.2,0],26,RED)
        self.say('11b',[FadeOut(VGroup(formula,wide,narrow,wide_name,narrow_name,means)),FadeIn(data_title)],steps={
            1:[FadeIn(stacks)],2:[FadeIn(no_gain)]})
        timing_title=label('Reported training time',[0,2.2,0],32,ORANGE,serif=True)
        base=Rectangle(width=3,height=.45,stroke_width=0,fill_color=MUTED,fill_opacity=.8).move_to([-1.6,.7,0])
        longer=Rectangle(width=6,height=.45,stroke_width=0,fill_color=ORANGE,fill_opacity=.8).move_to([-.1,-.65,0])
        range_extra=Rectangle(width=2.8,height=.45,stroke_width=0,fill_color=ORANGE,fill_opacity=.25).next_to(longer,RIGHT,buff=0)
        timing_labels=VGroup(label('Baseline',[-4.8,.7,0],23,MUTED),label('Dropout',[-4.8,-.65,0],23,ORANGE),
                             label('2–3×',[4.25,-1.6,0],36,ORANGE))
        clock=clock_at(np.array([4.3,1.1,0]),.55)
        self.say('11c',[FadeOut(VGroup(data_title,stacks,no_gain)),FadeIn(timing_title),GrowFromEdge(base,LEFT),FadeIn(timing_labels[0]),Create(clock)],steps={
            1:[GrowFromEdge(longer,LEFT),FadeIn(range_extra),FadeIn(timing_labels[1:])],
            2:[Indicate(timing_title,color=ORANGE)]})
        conditions=VGroup(*[text(s,29,c,serif=True) for s,c in [('Data',BLUE),('Architecture',ORANGE),('Budget',GREEN)]])
        conditions.arrange(RIGHT,buff=1.6).move_to(UP*.55)
        rings=VGroup(*[SurroundingRectangle(t,color=t.get_color(),buff=.35,corner_radius=.15,stroke_width=1.5) for t in conditions])
        context=label('Evaluate your actual conditions',[0,-1.5,0],31,GREEN,serif=True)
        self.say('11d',[FadeOut(VGroup(timing_title,base,longer,range_extra,timing_labels,clock)),FadeIn(conditions)],steps={
            1:[Create(rings)],2:[Write(context)]})


class ProposedSchedule(FilmScene):
    def construct(self):
        axes=Axes(x_range=[0,1,.2],y_range=[0,1,.2],x_length=6.3,y_length=2.8,
                  tips=False,axis_config={'color':MUTED,'include_ticks':False}).move_to([-1.5,.35,0])
        xl=label('Training progress',axes.c2p(.5,-.16),23,MUTED)
        yl=text('Keep probability p',23,BLUE).rotate(PI/2).next_to(axes.y_axis,LEFT,buff=.75)
        start=label('0.9',axes.c2p(-.065,.9),20,GREEN)
        target=label('0.5',axes.c2p(-.065,.5),20,GREEN)
        curve=axes.plot(lambda x:.9-.4*min(1,x/.45),x_range=[0,1],color=GREEN)
        early=axes.plot(lambda x:.9-.4*x/.45,x_range=[0,.225],color=GREEN)
        tail=axes.plot(lambda x:.9-.4*min(1,x/.45),x_range=[.225,1],color=GREEN)
        net=Network((2,5,2),width=2.65,height=2.1).move_to([4.35,.5,0])
        p_value=eq(r'p=0.9',31,GREEN).move_to([4.35,2.05,0])
        stage=label('Less noise',[4.35,-1.3,0],26,GREEN)
        dot=Dot(axes.c2p(0,.9),radius=.065,color=ORANGE)
        self.say('12a',[Create(axes),FadeIn(VGroup(xl,yl,start,target,net,p_value,stage,dot))],steps={
            1:lambda:[Create(early),dot.animate.move_to(axes.c2p(.225,.7)),Transform(p_value,eq(r'p=0.7',31,GREEN).move_to([4.35,2.05,0])),*net.mask({1:[0,1,2,3]})],
            2:lambda:[Transform(early,curve),MoveAlongPath(dot,tail,rate_func=linear),Transform(p_value,eq(r'p=0.5',31,GREEN).move_to([4.35,2.05,0])),
                       Transform(stage,label('More noise',[4.35,-1.3,0],26,ORANGE)),*net.mask({1:[0,2]})]})
        fixed=DashedLine(axes.c2p(0,.5),axes.c2p(1,.5),color=ORANGE)
        none=DashedLine(axes.c2p(0,1),axes.c2p(1,1),color=MUTED)
        fixed_label=label('Fixed p',axes.c2p(.78,.6),21,ORANGE)
        none_label=label('No Dropout',axes.c2p(.78,1.09),20,MUTED)
        rule=eq(r'\widetilde h=\frac{r}{p(s)}h',32,ORANGE,width=3.2).move_to([4.35,-1.9,0])
        controls=label('A proposed schedule, to be tested',[0,-2.3,0],26,ORANGE)
        self.say('12b',[FadeIn(controls)],steps={
            1:[Write(rule)],2:[Create(fixed),Create(none),FadeIn(fixed_label),FadeIn(none_label)]})
        metrics=VGroup(*[text(s,26,c) for s,c in [('Validation error',BLUE),('Time to target',ORANGE),('Multiple seeds',GREEN)]])
        metrics.arrange(RIGHT,buff=1).move_to(UP*.8)
        links=VGroup(*[Line(metrics[i].get_bottom()+DOWN*.25,[0,-.8,0],color=DIM,stroke_width=1.5) for i in range(3)])
        budget=label('Comparable budgets',[0,-1.15,0],30,ORANGE,serif=True)
        uncertainty=label('A hypothesis, not a measured improvement',[0,-2.15,0],26,GREEN)
        plot=VGroup(axes,xl,yl,start,target,early,net,p_value,stage,dot,fixed,none,fixed_label,none_label,rule,controls)
        self.say('12c',[FadeOut(plot),LaggedStart(*[FadeIn(m) for m in metrics],lag_ratio=.3)],steps={
            1:[Create(links),FadeIn(budget)],2:[FadeIn(uncertainty)]})


class Takeaways(FilmScene):
    def construct(self):
        net=Network((3,5,2),width=5.7,height=2.3).move_to(UP*.3)
        stored=eq(r'\mathbf W',45,GREEN).move_to([4.6,.3,0])
        link=Line(net.get_right()+RIGHT*.2,stored.get_left()+LEFT*.2,color=GREEN,stroke_width=2)
        masks=label('Change the training team',[0,2.15,0],32,ORANGE,serif=True)
        self.add(net)
        self.say('13a',[FadeIn(masks)],steps={
            1:lambda:net.mask({1:[0,2,4]}),2:[Write(stored),Create(link)]})
        convention=label('Consistent scaling',[0,2.15,0],31,GREEN,serif=True)
        validation=label('Choose p and width on validation data',[0,-1.75,0],26,BLUE)
        context=label('Evidence has conditions',[0,-2.35,0],26,ORANGE)
        self.say('13b',lambda:[ReplacementTransform(masks,convention),*net.reset_mask()],steps={
            1:[FadeIn(validation)],2:[FadeIn(context)]})
        lesson=label('Learn to generalize',[0,.9,0],54,ORANGE,serif=True)
        support=label('Useful, even when some partners are missing',[0,-.55,0],28,GREEN)
        self.say('13c',[FadeOut(VGroup(net,stored,link,convention,validation,context)),Write(lesson)],steps={
            1:[FadeIn(support)],2:[Indicate(lesson,color=GREEN)]})
        refs=VGroup(
            text('References and production',33,ORANGE,serif=True),
            text('Group source: Dropout_Theory_EN_v2',25),
            text('Srivastava et al. (2014), JMLR 15:1929–1958',24),
            text('jmlr.org/papers/v15/srivastava14a.html',22,BLUE),
            text('PyTorch documentation: nn.Dropout',22,MUTED),
            text('Original Manim visuals',23,GREEN),
            text('Synthesized English narration',22,MUTED),
        ).arrange(DOWN,buff=.32).move_to(UP*.2)
        self.say('13d',[FadeOut(VGroup(lesson,support)),FadeIn(refs[:4])],steps={
            1:[FadeIn(refs[4:6])],2:[FadeIn(refs[6])]})
