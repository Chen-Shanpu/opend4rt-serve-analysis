"""Run XeLaTeX and BibTeX. Use --quick for a single layout pass."""
import sys, subprocess, shutil, os
from pathlib import Path
base=Path(__file__).resolve().parent
paper=base/'paper'
tex=['xelatex','-no-shell-escape','-interaction=nonstopmode','-halt-on-error','main.tex']
seq=[tex] if '--quick' in sys.argv else [tex,['bibtex','main'],tex,tex]
for cmd in seq:
    r=subprocess.run(cmd,cwd=paper,capture_output=True)
    if r.returncode:
        print(r.stdout.decode('utf8','replace')[-1400:],r.stderr.decode('utf8','replace')[-400:]);sys.exit(1)
if '--quick' not in sys.argv:shutil.copyfile(paper/'main.pdf',base/'TossScope.pdf')
for s in (paper/'main.log').read_text('utf8',errors='replace').splitlines():
    if any(t in s for t in ['Overfull','Missing character','undefined references','multiply defined']):print(s)
if '--check' in sys.argv:
    import fitz
    from PIL import Image
    qa=base/'qa';qa.mkdir(exist_ok=True)
    doc=fitz.open(paper/'main.pdf')
    sheet=Image.new('RGB',(3*393,((len(doc)+2)//3)*509),'#cccccc')
    for i,p in enumerate(doc):
        pix=p.get_pixmap(matrix=fitz.Matrix(1.5,1.5))
        im=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
        im.save(qa/f'p{i+1}.png')
        im.thumbnail((392,508),Image.Resampling.LANCZOS)
        sheet.paste(im,((i%3)*393,(i//3)*509))
        blocks=[q for q in p.get_text('blocks') if q[1]<725 and q[4].strip()]
        print(i+1,' '.join(str(round(max([q[3] for q in blocks if test(q)]+[0]))) for test in [lambda q:q[0]<302 and q[2]<310,lambda q:q[0]>300]),' // '.join(t[4].strip().replace('\n','')[:14] for t in blocks[:2]))
    sheet.save(qa/'all.png')


