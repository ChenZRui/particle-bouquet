# -*- coding: utf-8 -*-
"""栀子与鸢尾 · 粒子花束。运行本文件即可播放。
依赖：python -m pip install numpy pillow moderngl pygame-ce
空格暂停或继续，R 回到初始视角，Esc 退出。需要支持 OpenGL 3.3 的显卡。
"""
import inspect
import math
import os
import time
from itertools import product
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import moderngl as gl
import numpy as np
import pygame
from PIL import Image, ImageDraw, ImageFont

TAU = math.tau
TURN_SECONDS = 20.0
TIE_Y = -.92
CORD_RADIUS = .112
MILK_BLUE = (179, 214, 248)
IVORY = (255, 251, 242)


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-8)


def mix(a, b, t):
    return np.asarray(a) + (np.asarray(b)-a)*np.asarray(t)[..., None]


def column(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


class Bouquet:
    def __init__(self):
        self.rng = np.random.default_rng(1209)
        self.faces = []
        self.grains = []

    def surface(self, shape, rows, cols, grains, material=0, lip=False, side_rim=False):
        # 花瓣的薄面保留遮挡关系，表面细粒和瓣缘游丝使用同一套几何坐标。
        u, v = np.meshgrid(np.linspace(0, 1, rows), np.linspace(-1, 1, cols), indexing="ij")
        p, c = shape(u, v)
        normal = unit(np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1)))
        mesh = np.concatenate((p, normal, c/255, np.full((*u.shape, 1), material)), axis=-1)
        k = np.arange(rows*cols).reshape(rows, cols)[:-1, :-1].ravel()
        indices = np.column_stack((k, k+cols, k+1, k+1, k+cols, k+cols+1))
        self.faces.append(mesh.reshape(-1, 10)[indices.ravel()].astype("f4"))

        u = self.rng.random(grains)
        v = self.rng.uniform(-1, 1, grains)
        if lip:
            rim = slice(0, grains//10)
            inset = .032*self.rng.random(grains//10)**2
            if side_rim:
                v[rim] = np.where(v[rim] < 0, -1+inset, 1-inset)
            else:
                u[rim] = 1-inset
        p, c = shape(u, v)
        free = self.rng.random(grains) < (.11 if lip else .035)
        phase = self.rng.uniform(0, TAU, grains)
        size = self.rng.uniform(.64, 1.62, grains)
        intensity = self.rng.uniform(.57, 1.13, grains)
        data = np.column_stack((p, c/255*intensity[:, None], phase, free, size))
        self.grains.append(data.astype("f4"))
        # 从瓣缘和纸边抽取细丝，每一束细丝共享出发点和流动方向。
        if lip or material==1:
            count=max(3,grains//110)
            starts=np.arange(count) % len(p)
            anchors=np.repeat(p[starts],18,axis=0)
            shades=np.repeat(c[starts],18,axis=0)/255
            phase=self.rng.uniform(0,TAU,count).repeat(18)
            travel=3+np.tile(np.arange(18)/18,count)
            dust=np.column_stack((anchors,shades,phase,travel,self.rng.uniform(.66,1.34,len(travel))))
            self.grains.append(dust.astype("f4"))
            if material == 0:
                # 单颗亮粒沿瓣缘向外逸出，发射位置随花束一起旋转。
                idx = starts[::5]
                seeds = phase[::18][::5]
                life = (u[idx]*.79 + v[idx]*.08 + seeds/TAU) % 1
                sparks = np.column_stack((p[idx], .76*c[idx]/255+.24, seeds, 5+life,
                                          1.1+.65*abs(v[idx])))
                self.grains.append(sparks.astype("f4"))

    @staticmethod
    def axes(facing, elevation):
        right = np.array([math.cos(facing), 0., -math.sin(facing)])
        axis = np.array([math.cos(elevation)*math.sin(facing), math.sin(elevation),
                         math.cos(elevation)*math.cos(facing)])
        return right, np.cross(axis,right), axis

    def gardenia(self, center, size, azimuth, elevation, phase):
        # 奶白色花瓣层层旋叠，外瓣展开，内瓣的卷边收向花心。
        right, up, axis = self.axes(azimuth, elevation)
        layers = [(7,1.,.03), (6,.80,.17), (5,.59,.28), (5,.39,.35), (4,.22,.39)]
        for layer,(count,reach,level) in enumerate(layers):
            for k in range(count):
                start = phase + TAU*k/count + layer*.68
                def petal(t,s):
                    angle = start+.74*t
                    fan = np.maximum(0,np.sin(math.pi*t**1.18))**.56
                    radius = reach*(.045+.96*t)
                    side = reach*.49*fan*s
                    x = radius*np.cos(angle)-side*np.sin(angle)
                    y = radius*np.sin(angle)+side*np.cos(angle)
                    z = level+reach*(.34*np.sin(math.pi*t)+.31*fan*s*s-.21*t*t+.12*fan*s)
                    pos = center+size*(x[...,None]*right+y[...,None]*up+z[...,None]*axis)
                    vein=(.5+.5*np.cos(s*25+4*t))**8
                    light=np.clip(.08+.60*t+.29*s+.30*abs(s)**5+.09*vein,0,1)
                    base = (159,129,79) if layer>2 else (102,121,125)
                    tint = mix(base, IVORY, light)
                    fold = np.clip(.84+.15*np.cos(angle-.9)+.12*s+.15*abs(s)**6,.53,1.16)
                    return pos,tint*fold[...,None]
                self.surface(petal, 20, 16, int(2750*size*reach+205), lip=True, side_rim=True)

    def iris(self, center, size, azimuth, phase):
        # 三枚旗瓣向上卷起；三枚垂瓣交错展开，金色脉纹从喉部向外延伸。
        right, up, axis = self.axes(azimuth,1.10)
        for fall in (False,True):
            for k in range(3):
                angle=phase+TAU*k/3+(math.pi/3 if fall else 0)
                radial=right*math.cos(angle)+up*math.sin(angle)
                across=-right*math.sin(angle)+up*math.cos(angle)
                def petal(t,s):
                    fan=np.maximum(0,np.sin(math.pi*t**1.39))**.52
                    frill=.078*fan*t*np.sin(12*s+5*t+k)
                    if fall:
                        r=.045+1.03*np.sin(2.16*t)
                        h=.34*np.sin(math.pi*t)-.60*t*t+.13*fan*s*s+frill
                        width=.50
                    else:
                        r=.08+.54*np.sin(2.64*t)+.10*t+.09*s*s*fan
                        h=1.08*t+.06*fan*(1-s*s)+frill
                        width=.41
                    pos=center+size*(r[...,None]*radial+h[...,None]*axis
                                     +(width*fan*s)[...,None]*across)
                    vein=(.5+.5*np.cos(25*s+2*np.sin(5*t)+4*t))**7
                    light=np.clip(.10+.46*t+.23*abs(s)**3+.27*vein+.12*s,0,1)
                    tint=mix((48,69,153),(190,203,255),light)
                    if fall:
                        signal=np.clip((.265-abs(s))*6,0,1)*np.clip((.64-t)*8,0,1)
                        tint=mix(tint,(255,211,118),signal)
                    return pos,tint
                self.surface(petal, 25, 22, int(3900*size+620), lip=True, side_rim=True)

    def spray_flower(self, center, size, angle, index):
        # 两层短瓣围成浅杯，花面朝外，填住主花与纸口之间的空隙。
        right, up, axis = self.axes(angle, .20+.21*math.sin(index*2.4))
        pearl = index % 3 == 1
        for layer, count in enumerate((5, 4)):
            for k in range(count):
                a = TAU*k/count+.63*layer+.9*index
                radial = right*math.cos(a)+up*math.sin(a)
                across = up*math.cos(a)-right*math.sin(a)
                def petal(t, s):
                    fan = np.maximum(0, np.sin(math.pi*t**1.35))**.48
                    reach = 1.-.42*layer
                    r = reach*(.04+.96*t)
                    breadth = reach*fan*(.60*s+.12*t)
                    depth = .13*layer+.36*t+.20*fan*s*s-.15*t**4
                    pos = center+size*(r[...,None]*radial+breadth[...,None]*across+depth[...,None]*axis)
                    light = np.clip(.16+.60*t+.20*abs(s)**3+.10*s, 0, 1)
                    return pos, mix((115,138,150) if pearl else (64,89,153),
                                    IVORY if pearl else (184,205,246), light)
                self.surface(petal, 13, 11, int(1170*size), lip=True, side_rim=True)

    def stem(self, angle, ring, index):
        # 同一束口分出粗细交错的茎尾，越接近切口越舒展。
        direction = np.array([math.sin(angle), math.cos(angle)])
        neck = direction*ring
        foot = direction*(1.56*ring+.012+.014*math.sin(index*2.7))
        bottom = -1.52+.079*math.cos(index*2)
        def stalk(t, s):
            # 可见茎段延伸到包装纸内部，花冠里留给花瓣和花蕊。
            y = bottom+(TIE_Y+.22-bottom)*t
            lower = np.clip((TIE_Y-.10-y)/(TIE_Y-.10-bottom), 0, 1)
            path = neck + (foot-neck)*lower[..., None]**1.45
            path += np.array([direction[1], -direction[0]])*(.006*np.sin(math.pi*lower))[..., None]
            a = math.pi*s
            radius = (.017 if index < 9 else .012)+.003*np.cos(index*1.7)
            p = column(path[...,0]+radius*np.cos(a), y, path[...,1]+radius*np.sin(a))
            light = .47+.26*np.cos(a-.7)+.10*np.cos(a*4+index)
            color = mix((35,76,54), (138,179,111), light)
            shadow = np.clip((y-TIE_Y)/.64,0,1)
            return p, color*(1-.40*shadow[..., None])
        self.surface(stalk, 15, 9, 460, material=3)

    def leaf(self, center, angle, length):
        def blade(t, s):
            fan = np.sin(math.pi*t**.79)**.82
            r = length*t
            serration = 1+.060*np.sin(53*t+angle)*abs(s)**6
            side = length*fan*(.28*serration*s+.11*t*math.sin(angle))
            height = length*(.12*fan-.22*t*t+.17*s*fan*math.cos(angle)-.18*fan*abs(s))
            p = center + column(r*math.sin(angle)+side*math.cos(angle),height,
                                r*math.cos(angle)-side*math.sin(angle))
            veins = np.maximum(np.cos(44*t-6*abs(s)), 0)**10
            midrib = np.exp(-16*abs(s))
            light = .14+.23*veins+.18*(1-abs(s))+.26*midrib+.13*s*math.sin(angle)
            return p, mix((30,60,58),(104,143,118),light)
        self.surface(blade, 17, 12, 460, material=3)

    def paper(self, angle, index):
        # 每张外纸以斜口裹向相邻的一张，受压的纵褶都落到束口上。
        deep, pale = [
            ((34,53,87),(132,151,188)), ((49,67,102),(167,182,209)),
            ((37,51,84),(133,147,188)), ((51,75,105),(145,176,195))
        ][index]
        sweep = (.39,-.46,.36,-.40)[index]
        reach = (1.15,1.22,1.14,1.20)[index]
        def sheet(t, s):
            theta = angle+s*(.74+.34*t)+sweep*t
            ridge = s-.15+.44*(1-t)
            valley = np.sqrt(ridge*ridge+.018**2)
            fold = .12*np.exp(-4.8*valley)-.055*np.exp(-29*(ridge+.28)**2)
            pleats = .014*np.cos(17*s+index)*(1-t)**2
            radius = .109+reach*t**1.13*(.98+.105*s+fold)+t*pleats
            rim = .88+.30*s+.12*s*s+.08*np.cos(angle)+.065*np.sin(2.6*s+index)
            height = TIE_Y+.017+t*rim
            pos = column(radius*np.sin(theta),height,radius*np.cos(theta))
            turn = .5+.5*np.tanh(ridge/.045)
            light = .17+.28*t+.18*turn+.15*np.exp(-6*valley)+.06*s
            return pos,mix(deep,pale,light)

        self.surface(sheet,26,46,1750,material=4)

        # 将纸角沿对角线翻向正面。折回的宽度从打结处向上渐渐展开。
        def lapel(t,s):
            across = (s+1)*.5
            cut = .74-.76*t
            width = .04+.67*t
            on_sheet = cut+width*across
            pos,_ = sheet(t,on_sheet)
            theta = angle+on_sheet*(.74+.34*t)+sweep*t
            lift = t*(.014+.106*across+.031*np.sin(math.pi*across))
            pos += column(lift*np.sin(theta),-.15*t*across,lift*np.cos(theta))
            reflected = .26+.28*t+.32*(1-across)**3+.07*np.sin(3*t+angle)
            return pos,mix((68,89,126),(163,184,208),reflected)
        self.surface(lapel,32,15,380,material=4)

        def lapel_edge(t,s):
            pos,_ = lapel(t,.975+.025*s)
            outward=unit(pos[...,[0,2]])
            pos[...,0]+=.002*outward[...,0]
            pos[...,2]+=.002*outward[...,1]
            return pos,mix((114,139,174),(210,211,216),.36+.40*t)
        self.surface(lapel_edge,32,3,80,material=5)

        # 在斜切的纸口做真实的反折。反面是一条雾蓝衬边，银线距纸边数毫米。
        def cuff(t,s):
            width = .044+.060*(.5+.5*s)
            depth = 1-width*(1-t)
            pos,_ = sheet(depth,s)
            theta = angle+s*(.74+.34*depth)+sweep*depth
            bulge = .010+.016*np.sin(math.pi*t)
            pos += column(bulge*np.sin(theta),.005*np.sin(math.pi*t),bulge*np.cos(theta))
            color = mix((123,149,178),(201,214,225),.24+.49*t+.14*np.cos(2*s+index))
            return pos,color
        self.surface(cuff,8,46,120,material=5)

        def edging(t,s):
            lip = .31+.042*t
            pos,_ = cuff(lip,s)
            theta = angle+s*1.08+sweep
            pos += column(.0018*np.sin(theta),.0008,.0018*np.cos(theta))
            return pos,mix((153,171,192),(225,230,228),.5+.3*np.cos(3*s+index))
        self.surface(edging,3,46,30,material=5)

        # 外纸在绑绳下向外回折，斜切的下摆高低错开，末端露出一小截绿茎。
        def skirt(t,s):
            theta=angle+s*(.79+.15*t)+.16*t
            facet=.5+.5*np.tanh((s-.12)/.045)
            radius=.103+t*(.093+.065*(1-abs(s))+.026*facet)
            drop=.23+.15*s+.048*(1-abs(s))+.030*math.sin(angle)
            height=TIE_Y-.035-t*drop
            pos=column(radius*np.sin(theta),height,radius*np.cos(theta))
            return pos,mix(deep,pale,.22+.20*t+.26*facet)
        self.surface(skirt,14,30,220,material=4)

    def lining(self, angle):
        # 珍珠灰薄纸在外纸后露出一层不规则的软边。
        def tissue(t, s):
            theta=angle+.88*s+.08*t
            wave=np.sin(5.5*s+angle)+.21*np.sin(13*s-angle)
            crest=.5+.5*np.cos(3*s-angle*.5)
            radius=.104+(.96+.13*crest+.055*wave*t)*t**1.12
            height=TIE_Y+.045+t*(1.01+.15*crest+.13*s+.063*wave*t)
            pos=column(radius*np.sin(theta),height,radius*np.cos(theta))
            light=.19+.26*crest+.16*t+.18*t**5
            return pos,mix((68,89,119),(166,186,208),light)
        self.surface(tissue,20,37,1750,material=5)

    def white_cord(self):
        # 三圈白色棉绳贴合束口；正面的结与垂下的绳尾共用同一个系点。
        def turns(t, s):
            a = TAU*(3.20*t+.05)
            b = math.pi*s
            r = CORD_RADIUS+.023*np.cos(b)
            y = TIE_Y-.066+.132*t+.023*np.sin(b)
            p = column(r*np.sin(a), y, r*np.cos(a))
            yarn = .67+.17*np.cos(b)+.14*np.sin(a*13+b)
            return p, mix((151,177,191),(255,251,235), yarn)
        self.surface(turns, 140, 12, 2900, material=2)
        knot = np.array([.012,TIE_Y,.119])
        def bead(t,s):
            b=math.pi*t
            p=knot+column(.062*np.sin(b)*np.cos(math.pi*s),.047*np.cos(b),
                          .049*np.sin(b)*np.sin(math.pi*s))
            return p,mix((166,187,200),(255,250,234),.65+.20*np.sin(5*b+s))
        self.surface(bead,14,15,220,material=2)
        for side in (-1,1):
            for loop in (True,False):
                def cord_path(t):
                    if loop:
                        a=TAU*t
                        span = .192+.023*side
                        return knot+column(side*span*(1-np.cos(a)),.070*(1-np.cos(a))+.071*np.sin(a),
                                           .099*np.sin(a)+.034*(1-np.cos(a)))
                    return knot+column(side*(.26*t+.078*np.sin(4.6*t)),
                                       -(.405+.068*side)*t,.026+.071*np.sin(5*t))
                def silk(t,s):
                    p=cord_path(t)
                    tangent=unit(cord_path(t+.0005)-cord_path(t-.0005))
                    across=unit(np.cross(tangent,[0,0,1]))
                    normal=unit(np.cross(tangent,across))
                    b=math.pi*s
                    width=.017+(.049 if loop else .025)*np.sin(math.pi*t)**2
                    roll=(.78 if loop else 1.65)*np.sin(math.pi*t)+side*.32*t
                    satin=across*np.cos(roll)[...,None]+normal*np.sin(roll)[...,None]
                    back=normal*np.cos(roll)[...,None]-across*np.sin(roll)[...,None]
                    p=p+(width*np.cos(b))[...,None]*satin+(.010*np.sin(b))[...,None]*back
                    return p,mix((139,158,181),(251,245,231),.46+.33*np.cos(b-.8)+.14*abs(np.cos(b))**12)
                self.surface(silk,54,16,520,material=6)

    def halo_dust(self):
        # 少量奶蓝微光围着花冠呼吸，近处的光点更亮。
        n = 165
        a = self.rng.uniform(0, TAU, n)
        r = self.rng.uniform(1.10, 1.70, n)
        p = column(r*np.sin(a), self.rng.uniform(-.56, 1.65, n), r*np.cos(a))
        c = mix((80,130,163), MILK_BLUE, self.rng.uniform(.12,.92,n))/255
        self.grains.append(np.column_stack((p,c,self.rng.uniform(0,TAU,n),
                                 np.full(n,2.),self.rng.uniform(.7,2.5,n))).astype("f4"))

    def arrange(self):
        # 外圈交叠的栀子与鸢尾，中央再抬高两枝，转到背面也能看见花面。
        for k in range(7):
            angle=.50+k*TAU/7
            center=np.array([.90*math.sin(angle),.59+.14*math.cos(2*angle+.4),
                             .89*math.cos(angle)])
            self.stem(angle,.086,k)
            if k in (1,3,5,6):
                self.gardenia(center,.67+.045*math.cos(k),angle,.52+.11*math.sin(angle),k*.83)
            else:
                self.iris(center,.64+.04*math.sin(angle),angle,k*.37)
        iris_top=np.array([.08,1.04,-.20])
        white_top=np.array([-.39,1.00,.15])
        self.iris(iris_top,.69,-.38,.34)
        self.gardenia(white_top,.56,-.52,.96,1.87)
        self.stem(-.38,.031,7)
        self.stem(2.62,.031,8)
        # 高低两层错开半个花位，侧面转过来时仍有花瓣挡在枝条前面。
        for k in range(14):
            angle = .50+(k+.5)*TAU/14
            tier = k % 2
            radius = .83+.13*tier+.04*math.cos(3*angle)
            center = np.array([radius*math.sin(angle), .19+.13*tier+.044*math.sin(2*angle),
                               radius*math.cos(angle)])
            self.spray_flower(center, .30+.035*math.sin(1.9*k)+.045*tier, angle, k)
            self.stem(angle,.092 if tier else .053,k+9)
        # 叶尖从纸口内侧穿出，纸褶顺着花茎方向收进绳结。
        for i,angle in enumerate((.38,1.71,3.02,4.61,5.59)):
            branch=np.array([.76*math.sin(angle),.14+.05*math.cos(i),.76*math.cos(angle)])
            self.leaf(branch,angle+.43,.35+.05*math.sin(i))
        for k in range(5):
            self.lining(.23+k*TAU/5)
        for i, angle in enumerate((.37,1.95,3.55,5.10)):
            self.paper(angle,i)
        self.white_cord()
        self.halo_dust()
        return np.concatenate(self.faces),np.concatenate(self.grains)


QUAD_VERT = """#version 330
in vec2 pos; out vec2 uv;
void main(){uv=pos*.5+.5;gl_Position=vec4(pos,0,1);}
"""
BACKGROUND = """#version 330
uniform sampler2D code; uniform vec2 viewport,atlas; uniform float scroll,clock;
in vec2 uv;out vec4 frag;
void main(){
    vec2 px=vec2(uv.x,1.-uv.y)*viewport;
    float fontScale=clamp(viewport.y/770.,.83,1.25);
    vec2 textUV=vec2((px.x/fontScale-18.)/atlas.x,(px.y/fontScale+scroll)/atlas.y);
    vec3 ink=texture(code,textUV).rgb*step(0.,textUV.x)*step(textUV.x,1.);
    vec2 p=(uv-vec2(.58,.58))*vec2(viewport.x/viewport.y,1.);
    float fog=exp(-dot(p,p)*5.5);
    vec3 field=mix(vec3(.035,.053,.082),vec3(.140,.217,.288),fog*.92);
    field+=ink*(.52-.24*smoothstep(.20,.69,uv.x));
    for(int i=0;i<26;i++){
        float fi=float(i);
        vec2 q=vec2(fract(sin(fi*51.7+2.)*4356.1),fract(sin(fi*14.13+8.)*3911.7));
        q+=.009*vec2(sin(clock*.19+fi),cos(clock*.15+fi*2.));
        vec2 d=(uv-q)*vec2(viewport.x/viewport.y,1.);
        float b=exp(-dot(d,d)*(3900.+900.*mod(fi,4.)));
        field+=vec3(.041,.065,.083)*b*(.7+.3*sin(fi+clock*.47));
    }
    frag=vec4(field,1);
}
"""
PROJECT = """
uniform vec2 viewport; uniform vec2 turn; uniform float clock;
vec3 rotateView(vec3 p){
    float z=turn.x*p.z-turn.y*p.x;
    return vec3(turn.x*p.x+turn.y*p.z,.978*p.y-.208*z,.208*p.y+.978*z);
}
vec4 project(vec3 p){
    vec3 v=rotateView(p);
    float zoom=min(viewport.y/4.23,viewport.x/4.15)/(1.-v.z/12.);
    float center=mix(.5,.595,smoothstep(.86,1.55,viewport.x/viewport.y));
    return vec4(vec2(center*2.-1.,.012)+2.*v.xy*zoom/viewport,-v.z*.15,1.);
}
"""
FACE_VERT = "#version 330\n"+PROJECT+"""
in vec3 pos,normal,color;in float material;out vec3 tint,n,paperPos;flat out float mat;
void main(){gl_Position=project(pos);tint=color;n=rotateView(normal);mat=material;paperPos=pos;}
"""
FACE_FRAG = """#version 330
in vec3 tint,n,paperPos;flat in float mat;out vec4 frag;
void main(){
    vec3 norm=normalize(n);
    float light=abs(dot(norm,normalize(vec3(-.48,.77,.62))));
    float rim=pow(1.-abs(norm.z),2.);
    float shade=mat<.5 ? .48+.44*light+.18*rim : (mat<1.5 ? .36+.31*light+.17*rim : .57+.36*light+.12*rim);
    vec3 silk=tint*shade;
    if(mat<.5) silk+=vec3(.018,.032,.049)*(1.-light)+.045*pow(rim,2.);
    if(mat>3.5){
        // 珠光纸正面、浅色内衬与缎带使用不同的反光强度。
        float sheen=pow(max(0.,dot(faceforward(norm,vec3(0.,0.,-1.),norm),normalize(vec3(-.36,.48,.8)))),7.);
        float opacity=mat<4.5 ? .78 : (mat<5.5 ? .58 : .88);
        vec3 reflected=tint*(.63+.31*light+.09*rim);
        reflected+=vec3(.80,.88,1.)*sheen*(mat>5.5 ? .13 : .055);
        if(mat<5.5){
            float fiber=sin(88.*paperPos.y+19.*paperPos.x+3.*sin(11.*paperPos.z));
            reflected*=.97+.033*fiber;
        }
        frag=vec4(reflected,opacity);
        return;
    }
    frag=vec4(silk,mat>2.5 ? .83 : (mat>1.5 ? .36 : (mat<.5 ? .43 : .24)));
}
"""
GRAIN_VERT = "#version 330\n"+PROJECT+"""
in vec3 pos,color;in float phase,freegrain,diameter;out vec3 tint;out float alpha;flat out float spark;
void main(){
    float p=phase+clock*(.65+.25*sin(phase));
    vec3 drift=vec3(sin(p+pos.y),.56*cos(p+pos.x),cos(p));
    vec3 xyz=pos+(.003+.065*min(2.,freegrain))*drift;
    if(freegrain>=3.){
        float travel=fract(freegrain-3.+clock*.23);
        float arc=phase+travel*3.8+.34*sin(.69*clock+phase);
        xyz=pos+(.055+.090*fract(phase*2.14))*travel*
            vec3(cos(arc),.78*sin(arc*.8)+.43,sin(arc));
    }
    spark=step(5.,freegrain);
    float life=fract(freegrain-5.+clock*(.23+.07*sin(phase)));
    if(spark>.5){
        vec3 outwards=normalize(vec3(pos.x,.48+.25*sin(phase),pos.z)+vec3(.001,0.,0.));
        xyz=pos+life*(.26+.27*fract(phase))*outwards;
        xyz+=.056*life*vec3(sin(p+life*5.),life*2.,cos(p+life*5.));
    }
    gl_Position=project(xyz);gl_Position.z-=.0045+.004*min(freegrain,2.);
    gl_PointSize=clamp((diameter+.34*min(freegrain,2.))*viewport.y/630.*2.7,2.4,9.);
    tint=color;alpha=(.52+.27*pow(.5+.5*sin(p),2.))*(freegrain>=3.?.50:1.);
    if(spark>.5){
        gl_PointSize=clamp(viewport.y/710.*diameter*9.,6.,24.);
        alpha=sin(3.14159*life)*(.66+.30*sin(p)*sin(p));
    }

}
"""
GRAIN_FRAG = """#version 330
in vec3 tint;in float alpha;flat in float spark;out vec4 frag;
void main(){float d=length(gl_PointCoord-.5)*2.;if(d>1.)discard;
    float core=.74*exp(-17.*d*d)+.20*exp(-4.8*d*d);
    if(spark>.5)core=3.6*exp(-95.*d*d)+.47*exp(-12.*d*d)+.10*exp(-3.*d*d);
    frag=vec4(tint*core,alpha);}
"""
WIRE_VERT = "#version 330\n"+PROJECT+"""
in vec3 pos;out float z;
void main(){gl_Position=project(pos);z=rotateView(pos).z;}
"""
WIRE_FRAG = """#version 330
in float z;out vec4 frag;
void main(){frag=vec4(.58,.73,.84,clamp(.16+.030*z,.085,.26));}
"""
BRIGHT_PASS = """#version 330
uniform sampler2D scene;in vec2 uv;out vec4 frag;
vec3 emission(vec3 c){
    float peak=max(max(c.r,c.g),c.b);
    return min(c,vec3(3.))*smoothstep(.34,.93,peak);
}
void main(){
    vec2 px=1./vec2(textureSize(scene,0));
    vec3 sum=vec3(0.);
    for(int j=0;j<4;j++) for(int i=0;i<4;i++){
        sum+=emission(texture(scene,uv+(vec2(i,j)-1.5)*px).rgb);
    }
    frag=vec4(sum/16.,1.);
}
"""
FINISH = """#version 330
uniform sampler2D scene,bloom;in vec2 uv;out vec4 frag;
vec3 haze(float level){
    vec2 stepUV=exp2(level)*.74/vec2(textureSize(bloom,0));
    return .25*(textureLod(bloom,uv+stepUV,level).rgb
               +textureLod(bloom,uv-stepUV,level).rgb
               +textureLod(bloom,uv+vec2(stepUV.x,-stepUV.y),level).rgb
               +textureLod(bloom,uv+vec2(-stepUV.x,stepUV.y),level).rgb);
}
void main(){
    vec3 c=texture(scene,uv).rgb;
    vec3 nearLight=haze(.5);
    vec3 glow=.26*nearLight+.56*haze(2.)+.76*haze(3.6);
    // 密集的花心留下暗部，稀疏的轮廓和飞出的粒子保留宽光晕。
    float density=max(nearLight.r,max(nearLight.g,nearLight.b));
    glow*=1.-.83*smoothstep(.06,.56,density);
    vec3 radiance=c+glow*vec3(.85,.95,1.05);
    float peak=max(.0001,max(radiance.r,max(radiance.g,radiance.b)));
    float shoulder=max(peak-.58,0.);
    float mapped=min(peak,.58)+.42*(1.-exp(-shoulder/.42));
    frag=vec4(radiance*mapped/peak,1.);
}
"""


def source_atlas():
    methods=(Bouquet.arrange,Bouquet.gardenia,Bouquet.iris,Bouquet.stem,
             Bouquet.paper,Bouquet.lining,Bouquet.white_cord,Bouquet.leaf)
    lines=[]
    for func in methods:
        source,first=inspect.getsourcelines(func)
        lines.extend((first+i,line.rstrip()[4:]) for i,line in enumerate(source))
        lines.append((0,""))
    paths=Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts"
    def face(filename):
        try:return ImageFont.truetype(str(paths/filename),16)
        except OSError:return ImageFont.load_default(size=16)
    mono,han=face("consola.ttf"),face("msyh.ttc")
    row=24
    image=Image.new("RGB",(1280,row*len(lines)))
    draw=ImageDraw.Draw(image)
    for i,(number,line) in enumerate(lines):
        if not number:continue
        y=i*row+3
        draw.text((0,y),f"{number:3}",font=mono,fill=(54,71,90))
        comment=line.lstrip().startswith("#")
        color=(109,135,146) if comment else (128,150,184) if line.lstrip().startswith("def ") else (111,129,148)
        draw.text((49,y),line,font=han if comment else mono,fill=color)
    return image,row


class Player:
    def __init__(self,width=1200,height=740,hidden=False,vsync=True):
        pygame.display.init()
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION,3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION,3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK,pygame.GL_CONTEXT_PROFILE_CORE)
        pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE,24)
        screen=pygame.display.get_desktop_sizes()[0]
        self.size=(min(width,int(screen[0]*.94)),min(height,int(screen[1]*.90)))
        flags=pygame.OPENGL|pygame.DOUBLEBUF|pygame.RESIZABLE
        if hidden:flags|=pygame.HIDDEN
        pygame.display.set_caption("栀子与鸢尾 · 粒子花束")
        pygame.display.set_mode(self.size,flags,vsync=int(vsync))
        self.ctx=gl.create_context(require=330)
        self.ctx.enable(gl.PROGRAM_POINT_SIZE)
        self.ctx.blend_func=(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA)
        self.bg=self.ctx.program(vertex_shader=QUAD_VERT,fragment_shader=BACKGROUND)
        self.face=self.ctx.program(vertex_shader=FACE_VERT,fragment_shader=FACE_FRAG)
        self.grain=self.ctx.program(vertex_shader=GRAIN_VERT,fragment_shader=GRAIN_FRAG)
        self.wire=self.ctx.program(vertex_shader=WIRE_VERT,fragment_shader=WIRE_FRAG)
        self.bright=self.ctx.program(vertex_shader=QUAD_VERT,fragment_shader=BRIGHT_PASS)
        self.post=self.ctx.program(vertex_shader=QUAD_VERT,fragment_shader=FINISH)
        self.post["bloom"].value=1
        quad=self.ctx.buffer(np.array([[-1,-1],[1,-1],[-1,1],[1,1]],dtype="f4"))
        self.background=self.ctx.simple_vertex_array(self.bg,quad,"pos")
        self.extract=self.ctx.simple_vertex_array(self.bright,quad,"pos")
        self.finish=self.ctx.simple_vertex_array(self.post,quad,"pos")
        mesh,grains=Bouquet().arrange()
        self.petals=self.ctx.vertex_array(self.face,[(self.ctx.buffer(mesh),"3f 3f 3f 1f","pos","normal","color","material")])
        self.stars=self.ctx.vertex_array(self.grain,[(self.ctx.buffer(grains),"3f 3f 1f 1f 1f","pos","color","phase","freegrain","diameter")])
        corners=np.array(list(product((-1.49,1.49),(-1.97,1.75),(-1.44,1.44))),dtype="f4")
        edges=[corners[j] for i in range(8) for mask in (1,2,4) if i<(i^mask) for j in (i,i^mask)]
        self.edges=self.ctx.simple_vertex_array(self.wire,self.ctx.buffer(np.array(edges,dtype="f4")),"pos")
        code,self.row=source_atlas()
        self.atlas=self.ctx.texture(code.size,3,code.tobytes(),alignment=1)
        self.atlas.filter=(gl.LINEAR,gl.LINEAR)
        self.atlas.repeat_x=False
        self.bg["atlas"].value=code.size
        self.target=None
        self.resize(*self.size)

    def resize(self,w,h):
        if min(w,h)<1:return
        if self.target is not None:
            if self.size==(w,h):return
            self.target.release();self.color.release();self.depth.release()
            self.bloom_target.release();self.bloom.release()
        self.size=(w,h)
        self.color=self.ctx.texture(self.size,4,dtype="f2")
        self.color.repeat_x=self.color.repeat_y=False
        self.depth=self.ctx.depth_renderbuffer(self.size)
        self.target=self.ctx.framebuffer([self.color],self.depth)
        self.bloom=self.ctx.texture((max(1,w//4),max(1,h//4)),4,dtype="f2")
        self.bloom.repeat_x=self.bloom.repeat_y=False
        self.bloom_target=self.ctx.framebuffer([self.bloom])
        self.bloom_levels=min(4,int(math.log2(max(self.bloom.size))))

    def render(self,t):
        ctx=self.ctx
        self.target.use()
        ctx.viewport=(0,0,*self.size)
        self.target.depth_mask=True
        self.target.clear()
        ctx.disable(gl.DEPTH_TEST|gl.BLEND)
        self.atlas.use(0)
        self.bg["viewport"].value=self.size
        self.bg["clock"].value=t
        # 保留快滚的节奏，让源码在整个场景后面平滑经过。
        self.bg["scroll"].value=self.row*(7.35*t+.19*math.sin(6*t))
        self.background.render(gl.TRIANGLE_STRIP)
        angle=TAU*t/TURN_SECONDS
        for program in (self.wire,self.face,self.grain):
            program["viewport"].value=self.size
            program["turn"].value=(math.cos(angle),math.sin(angle))
        ctx.enable(gl.BLEND)
        self.edges.render(gl.LINES)
        ctx.disable(gl.BLEND)
        ctx.enable(gl.DEPTH_TEST)
        self.target.color_mask=(False,False,False,False)
        self.target.use()
        self.petals.render(gl.TRIANGLES)
        self.target.color_mask=(True,True,True,True)
        self.target.use()
        ctx.depth_func="<="
        ctx.enable(gl.BLEND)
        self.petals.render(gl.TRIANGLES)
        ctx.blend_func=(gl.SRC_ALPHA,gl.ONE)
        self.target.depth_mask=False
        self.target.use()
        self.grain["clock"].value=t
        self.stars.render(gl.POINTS)
        self.target.depth_mask=True
        ctx.blend_func=(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA)
        ctx.depth_func="<"
        ctx.disable(gl.DEPTH_TEST|gl.BLEND)
        self.bloom_target.use()
        self.color.use(0)
        self.extract.render(gl.TRIANGLE_STRIP)
        self.bloom.build_mipmaps(max_level=self.bloom_levels)
        ctx.screen.use()
        ctx.viewport=(0,0,*self.size)
        self.color.use(0)
        self.bloom.use(1)
        self.finish.render(gl.TRIANGLE_STRIP)

    def play(self):
        start=time.perf_counter()
        paused_at=None
        timer=pygame.time.Clock()
        while True:
            for event in pygame.event.get():
                if event.type==pygame.QUIT:return
                if event.type in (pygame.WINDOWSIZECHANGED,pygame.WINDOWRESIZED):
                    self.resize(*pygame.display.get_window_size())
                if event.type==pygame.KEYDOWN:
                    if event.key==pygame.K_ESCAPE:return
                    now=time.perf_counter()
                    if event.key==pygame.K_r:start,paused_at=now,None
                    if event.key==pygame.K_SPACE:
                        if paused_at is None:paused_at=now
                        else:start+=now-paused_at;paused_at=None
            self.render((paused_at if paused_at is not None else time.perf_counter())-start)
            pygame.display.flip()
            timer.tick(60 if paused_at is None else 20)


if __name__=="__main__":
    try:
        Player().play()
    finally:
        pygame.quit()

