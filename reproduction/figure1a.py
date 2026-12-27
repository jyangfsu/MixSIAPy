"""Rebuild both panels with Matplotlib, Pillow and NumPy.

Run: python reproduction/figure1a.py
The supplied interface screenshot is embedded at its native resolution in the
vector formats. All other elements, including the icons, are drawn as vectors.
"""
from pathlib import Path
import argparse
import hashlib
import xml.etree.ElementTree as ET
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams.update({'pdf.fonttype': 42, 'pdf.compression': 9,
                     'svg.image_inline': True, 'svg.hashsalt': 'MixSIAPy-fig01',
                     'axes.spines.right': False, 'axes.spines.top': False,
                     'legend.frameon': False, 'font.size': 7, 'text.usetex': False,
                     'text.hinting': 'none', 'image.composite_image':False})
from matplotlib.patches import FancyBboxPatch, Polygon, Circle, Ellipse
from matplotlib.font_manager import FontProperties
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
W,H = 504,540
WIDTH_IN = 6.97
HEIGHT_IN = WIDTH_IN * H / W
# Figure 2: 8.2 pt titles on a 502.487496 pt canvas, placed at the same width.
TITLE_PT = round(8.2 * (WIDTH_IN * 72) / 502.487496, 2)
T = '#123B49'
INK = '#122F3C'
TEXT = '#293F49'
TEAL = '#126D69'
SOFT = '#E4F4EF'
RULE = '#ABC6C8'
YELLOW = '#F6CE62'
FAINT = '#F3F8F8'
FACE = 'Arial' if 'Arial' in {f.name for f in mpl.font_manager.fontManager.ttflist} else 'DejaVu Sans'
ROOTS = [
    ('.github/', 'Automated tests and web deployment'),
    ('tests/', 'Unit and integration tests'),
    ('benchmarks/', 'Numerical agreement, runtime and GPU scaling'),
    ('reproduction/', 'Scripts and data for the paper'),
    ('mixsiapy/', 'Python package and shared analysis code'),
]
SUBDIRS = [
    ('data/', 'Example datasets in CSV format'),
    ('docs/', 'User manual and deployment guides'),
    ('examples/', 'Executable Python analyses'),
    ('gui/', 'Local and hosted graphical interfaces'),
    ('reference_r/', 'MixSIAR code and examples in R'),
]
MODULES = [
    ('data.py', 'Input checks and formula coding'),
    ('model.py', 'PyMC model construction'),
    ('backends.py', 'Backend and device selection'),
    ('results.py', 'Diagnostics and predictions'),
    ('plotting.py', 'Tracer and posterior plots'),
    ('output.py', 'CSV, NetCDF and figure export'),
    ('resources.py', 'Access to package resources'),
    ('geometry.py', 'Mixing polygon area'),
]
PROJECT = ['README.md', 'pyproject.toml', 'Dockerfile', 'LICENSE']

def check_repo(repo):
    entries = [repo/i for i,_ in ROOTS] + [repo/i for i in PROJECT]
    pkg=repo/'mixsiapy'
    entries += [pkg/i for i,_ in SUBDIRS + MODULES] + [pkg/'__init__.py']
    missing = [p.name for p in entries if not p.exists()]
    if missing:
        raise ValueError('Check repository entries: '+str(missing))

def draw(source):
    fig=plt.figure(figsize=(WIDTH_IN,HEIGHT_IN), dpi=144, facecolor='white')
    ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,W), ylim=(H,0))
    ax.axis('off')
    labels=[]
    def label(x,y,string,pt=6.6,bold=False,ink=INK,anchor='left',mx=None):
        t=ax.text(x,y,string,va='center',ha=anchor,color=ink,zorder=12,
                  fontproperties=FontProperties(family=FACE, size=pt, weight='bold' if bold else 'normal'))
        labels.append((t,mx))
        return t

    def rect(x,y,w,h,fc,ec='none',rad=3,lw=.6,z=1):
        p=FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={rad}',
                         facecolor=fc,edgecolor=ec,linewidth=lw,zorder=z)
        ax.add_patch(p)

    def line(points,color=RULE,lw=.7,z=3):
        ax.plot(*zip(*points),color=color,lw=lw,solid_joinstyle='round',
                solid_capstyle='round',zorder=z)

    def poly(points,fill,edge='none',lw=.5,z=4):
        ax.add_patch(Polygon(points,closed=True,facecolor=fill,edgecolor=edge,
                             linewidth=lw,joinstyle='round',zorder=z))

    def folder(x,y,wide=12):
        def points(coords):
            return [(x + a*wide/14, y + b*wide/14) for a,b in coords]
        edge='#795418'
        poly(points([(0,4.6),(0,-4.7),(5,-4.7),(6.7,-3.1),(12.6,-3.1),(12.6,4.6)]),
             '#E8A535',edge,.50)
        poly(points([(1.2,3.6),(1.2,-2),(11.6,-2),(11.6,3.6)]),'#FFFCF0',edge,.32)
        poly(points([(0,4.6),(1.6,-.8),(14,-.8),(12.5,4.6)]),'#FFDB72',edge,.54)

    def pyicon(x,y):
        edge='#567D92'
        poly([(x,y-7.1),(x+8.2,y-7.1),(x+12,y-3.3),(x+12,y+7.1),(x,y+7.1)],
             '#EFF6FA',edge,.54)
        poly([(x+8.2,y-7.1),(x+8.2,y-3.3),(x+12,y-3.3)],'#C4DFEA',edge,.44)
        label(x+6,y+1.2,'Py',5.3,True,'#2D617B','center')

    def heading(y,letter,phrase):
        h=label(5.2,y,f'({letter})  {phrase}',TITLE_PT,True,'#000000')
        ext=h.get_window_extent(renderer=fig.canvas.get_renderer())
        end=ax.transData.inverted().transform((ext.x1,0))[0]
        line([(end+8,y+.6),(498,y+.6)],RULE,.6)

    heading(9.5,'a','MixSIAPy package organisation')
    xx=226
    rect(xx,20,272,246,FAINT,'#91B2B3',5,.67)
    rect(xx,20,272,30,T,T,5,.1,2)
    rect(xx,38,272,12,T,T,0,.1,2)
    folder(235,34.8,15)
    label(257,29.9,'Core modules in mixsiapy/',8.6,True,'white')
    label(257,40.4,'NUTS backends: PyMC, Nutpie, NumPyro and BlackJAX',
          6.7,False,'#E1F7F3',mx=491)
    for j,(name,desc) in enumerate(MODULES):
        x=232+133*(j%2)
        y=56+35.4*(j//2)
        rect(x,y,127,30.8,'white','#BED2D6',3,.54,2)
        pyicon(x+6.2,y+15.4)
        label(x+23.3,y+10.7,name,7.8,True,INK)
        label(x+23.3,y+20.0,desc,6.43,False,TEXT,mx=x+123)

    rect(232,198.8,260,24.7,'#FFE18A','#D1A33C',3.2,.53,3)
    label(362,210.7,'__init__.py    Shared Python API',8.5,True,INK,'center')
    centres=[276,362,448]
    line([(362,223.5),(362,230)],TEAL,.8)
    line([(276,230),(448,230)],TEAL,.8)
    for j,(cx,title) in enumerate(zip(centres,['Python scripts','Local GUI','Hosted web app'])):
        line([(cx,230),(cx,234.3)],TEAL,.8)
        ax.add_patch(Circle((cx,234.4),1.05,fc=TEAL,ec='none',zorder=6))
        cy=244
        if j==0:
            rect(cx-6.7,cy-4.8,13.4,9.6,'white',TEAL,1.2,.8,4)
            line([(cx-4,cy-2),(cx-1.9,cy),(cx-4,cy+2)],TEAL,.82,5)
            line([(cx,cy+2),(cx+3.5,cy+2)],TEAL,.82,5)
        elif j==1:
            rect(cx-6.7,cy-5.2,13.4,8.7,'white',TEAL,1.1,.8,4)
            line([(cx,cy+3.5),(cx,cy+5.5)],TEAL,.78,5)
            line([(cx-3.4,cy+5.5),(cx+3.4,cy+5.5)],TEAL,.78,5)
            line([(cx-6.7,cy-2.6),(cx+6.7,cy-2.6)],TEAL,.6,5)
        else:
            ax.add_patch(Circle((cx,cy),5.4,ec=TEAL,lw=.77,fc='white',zorder=4))
            ax.add_patch(Ellipse((cx,cy),5.1,10.8,ec=TEAL,lw=.67,fc='none',zorder=5))
            line([(cx-5.3,cy),(cx+5.3,cy)],TEAL,.65,5)
        label(cx,257,title,7.05,True,T,'center')

    # Directory tree on the left. The selected package opens into the right panel.
    yy=[30 + j*21.6 for j in range(10)]
    mid=yy[4]
    rect(6,mid-10.1,199.4,20.3,SOFT,'#82B9B2',3.2,.6,1)
    line([(9,yy[0]-6),(9,mid)],'#76949A',.75)
    line([(25.2,mid+6.8),(25.2,yy[-1])],'#76949A',.75)
    for j,(name,desc) in enumerate(ROOTS+SUBDIRS):
        y=yy[j]
        x=9 if j<5 else 25.2
        line([(x,y),(x+7.1,y)],'#76949A',.73)
        folder(x+9.6,y,11.7)
        label(x+26.3,y-4.15,name,7.95,True,TEAL if j==4 else INK)
        label(x+26.3,y+4.55,desc,6.78,False,TEXT,mx=203 if j==4 else 219)
    line([(205.4,mid),(221,mid)],TEAL,1.05)
    poly([(219.2,mid-2.8),(224.6,mid),(219.2,mid+2.8)],TEAL)
    rect(6,238.4,209.5,27.6,'#FFFAE8','#DEBC60',3.4,.56)
    label(14,246.5,'Selected project files',7.15,True,INK)
    for x,fn in zip([14,68.8,129,177],PROJECT):
        label(x,257.3,fn,6.5,False,TEXT)
    heading(279.6,'b','MixSIAPy graphical user interface')
    # Keep the entire 2:1 capture intact. No redrawing of controls or UI text.
    picture=ax.imshow(np.asarray(source),extent=(6,498,535,289),origin='upper',
                      interpolation='none',aspect='auto',zorder=1)
    rect(5.9,288.9,492.2,246.2,'none','#B4CACA',0,.35,4)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    seen=[]
    for txt,mx in labels:
        bbox=txt.get_window_extent(renderer).transformed(ax.transData.inverted())
        # DejaVu Sans can be wider than the manuscript's Arial. Fit long
        # descriptions to their boxes without changing the published layout.
        if mx and bbox.xmax>mx:
            txt.set_fontsize(txt.get_fontsize()*(mx-bbox.xmin-.5)/bbox.width)
            bbox=txt.get_window_extent(renderer).transformed(ax.transData.inverted())
        if mx and bbox.xmax>mx:
            raise ValueError(f'{txt.get_text()} too wide: {bbox.xmax:.1f} > {mx:.1f}')
        assert bbox.xmin>0 and bbox.xmax<W and bbox.ymin>0 and bbox.ymax<H
        for prev,box in seen:
            if (min(box.xmax,bbox.xmax)-max(box.xmin,bbox.xmin)>.25 and
                min(box.ymax,bbox.ymax)-max(box.ymin,bbox.ymin)>.25):
                raise ValueError(f'Label collision: {prev} / {txt.get_text()}')
        seen.append((txt.get_text(),bbox))
    return fig,picture,len(labels)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--repo',type=Path,help='Optional: verify against an unpacked project tree.')
    ap.add_argument('--preview',action='store_true')
    opts=ap.parse_args()
    if opts.repo:
        check_repo(opts.repo)
    fn=HERE/'data'/'interface.png'
    with Image.open(fn) as im:
        assert im.size==(3600,1800)
        screen=im.convert('RGB')
    fig,picture,count=draw(screen)
    out=HERE/'outputs'
    out.mkdir(exist_ok=True)
    if opts.preview:
        picture.set_interpolation('lanczos')
        fig.savefig(out/'Figure1_preview.png',dpi=180)
        plt.close(fig)
        return
    from io import StringIO
    svg_out=StringIO()
    fig.savefig(svg_out,format='svg',dpi=600,metadata={'Date':None,'Title':'MixSIAPy package and graphical interface'})
    # Smooth display at manuscript zoom without changing the embedded capture.
    svg_text=svg_out.getvalue().replace('image-rendering:crisp-edges;image-rendering:pixelated',
                                        'image-rendering:auto')
    (out/'Figure1.svg').write_text(svg_text,encoding='utf-8')
    fig.savefig(out/'Figure1.pdf',dpi=600,metadata={'CreationDate':None,'Title':'MixSIAPy package and graphical interface'})
    svg=ET.parse(out/'Figure1.svg')
    els=svg.findall('.//{*}text')
    assert len(els)==count
    assert len(svg.findall('.//{*}image'))==1
    picture.set_interpolation('lanczos')
    fig.savefig(out/'Figure1.png', dpi=600)
    plt.close(fig)
    print(f'Figure 1: {count} editable labels, 1 unmodified screenshot, {WIDTH_IN} in wide.')
    print('Interface SHA-256:',hashlib.sha256(fn.read_bytes()).hexdigest())


if __name__=='__main__':
    main()
