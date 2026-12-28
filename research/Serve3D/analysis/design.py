"""Phase space of evidence selection and paired risk curves."""
from plates import *
from matplotlib.lines import Line2D
def design():
    data=read(OUT/'observation_policy.csv')
    g=read(OUT/'twins.csv')
    f=plot(7,2.25)
    x0=[.001,.338,.676]
    for xx,t in zip(x0,['(a) Two candidate flights','(b) One additional observation','(c) Value of a second view']):
        title(f,xx,.949,t)
    a=f.add_axes([.068,.20,.225,.542])
    # Distinct physical perturbations with equal true endpoints 29/31 deg.
    for k,c,m in [('time',B,'o'),('depth',O,'s'),('mixed',T,'^')]:
        p=np.array([[float(r['onset_ms'])/5,float(r['view15'])/.25]for r in g if r['kind']==k])
        a.scatter(*p.T,marker=m,facecolor=c,edgecolor='white',lw=.28,s=14,zorder=3)
    a.plot([0,4.5],[0,4.5],'--',c=G,lw=.8)
    a.set(xlim=(-.22,4.42),ylim=(-.68,13.5),xticks=[0,1,2,3,4],yticks=[0,4,8,12],xlabel='Timing separation (σ)',ylabel='View separation (σ)')
    a.text(1.25,9.4,'View',color=O,fontsize=8.4,weight='bold')
    a.text(2.95,1.26,'Time',color=B,fontsize=8.4,weight='bold')
    grid(a)
    b=f.add_axes([.397,.20,.234,.548])
    sets=['time','depth','mixed','all']
    z=[q for k in sets for q in data if q['kind']==k and float(q['sigma_ms'])==5 and float(q['sigma_px'])==.25 and int(q['yaw'])==15]
    for j,(k,c) in enumerate(zip(['time','view','select'],[B,O,T])):
        y=[float(r[k])for r in z]
        b.bar(np.arange(4)+(j-1)*.241,y,width=.232,color=c,zorder=2)
    b.set(ylim=(0,55),xticks=range(4),xticklabels=['Time','Depth','Both','All'],yticks=[0,25,50],ylabel='Pair error (%)',xlabel='Ambiguity source')
    grid(b)
    c=f.add_axes([.734,.20,.251,.548]);grid(c)
    z=[q for q in data if q['kind']=='all' and float(q['sigma_ms'])==5 and float(q['sigma_px'])==.25]
    for k,color,m,ls in [('time',B,'o','--'),('view',O,'s','-.'),('select',T,'^','-')]:
        line(c,[float(r['yaw']) for r in z],[float(r[k]) for r in z],color,ls,m)
    c.set(xlim=(-1,46),ylim=(0,50),xticks=[0,15,30,45],yticks=[0,15,30,45],ylabel='Pair error (%)',xlabel='Auxiliary yaw (°)')
    for xx,label,col,m in [(.014,'Time',B,'o'),(.119,'Depth',O,'s'),(.231,'Both',T,'^')]:
        f.add_artist(Line2D([xx],[.833],transform=f.transFigure,marker=m,ms=4,mec=col,mfc=col));txt(f,xx+.015,.833,label,K,8.2,False,'left')
    for xx,label,col,m in [(.393,'Always time',B,'o'),(.607,'Always view',O,'s'),(.818,'Adaptive',T,'^')]:
        f.add_artist(Line2D([xx,xx+.026],[.833,.833],transform=f.transFigure,marker=m,ms=3.5,color=col));txt(f,xx+.041,.833,label,K,8.35,False,'left')
    save(f,'design')
def residual():
    f=plot(3.35,1.68)
    a=f.add_axes([.145,.23,.815,.60]);grid(a)
    table=read(OUT/'profiles.csv')
    for k,c,m in [('C1',B,'o'),('C2',T,'s'),('C3',O,'^')]:
        r=[q for q in table if q['case']==k and abs(float(q['dv']))<=.30]
        x=[float(q['dv']) for q in r];y=[float(q['at_ref']) for q in r]
        a.plot(x,y,c=c,lw=1.6,label=k)
        z=min((q for q in r if (float(q['at_ref'])>30)!=(BASE[k]['theta0']>30)),key=lambda q:abs(float(q['dv'])))
        a.plot(float(z['dv']),float(z['at_ref']),m,color=c,ms=4.9,mec='white',mew=.6)
    a.axhline(30,ls='--',lw=.78,c=G)
    a.set(xlim=(-.31,.31),xticks=[-.30,-.15,0,.15,.30],yticks=[20,25,30,35,40],xlabel='Longitudinal velocity offset (m/s)',ylabel='Angle (°)')
    a.legend(ncol=3,bbox_to_anchor=(.5,1.12),loc='center',handlelength=1.85,handletextpad=.46,columnspacing=1.5)
    save(f,'depth')
if __name__=='__main__':design();residual()
