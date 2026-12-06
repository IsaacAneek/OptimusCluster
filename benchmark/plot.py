"""Static export of measured training time and strong-scaling speedup."""
from pathlib import Path
import csv
import sys
import os

BASE=Path(__file__).resolve().parent


def plot(rows):
    if len(rows)!=9 or any(r['status']!='COMPLETED' for r in rows):return
    sys.path.insert(0,str(BASE/'vendor'))
    config=BASE/'artifacts/matplotlib';config.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR',str(config))
    try:
        import matplotlib
    except ImportError:
        return False
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=['nano_lr','medium_resnet18','heavy_yolo11n']
    titles=['Logistic regression · UCI WDBC','ResNet-18 · CIFAR-10','YOLO11n detection · COCO128']
    fig,axes=plt.subplots(2,3,figsize=(13,7),layout='constrained')
    for col,(name,title) in enumerate(zip(names,titles)):
        cases=sorted([r for r in rows if r['workload']==name],key=lambda r:int(r['workers']))
        counts=[int(r['workers']) for r in cases]
        times=[float(r['training_s']) for r in cases]
        speed=[times[0]/t for t in times]
        ax=axes[0,col]
        ax.plot(counts,times,'o-',color='#1767a6',label='Measured')
        ax.plot(counts,[times[0]/n for n in counts],'--',color='#9b6b32',label='Ideal scaling')
        for n,t in zip(counts,times):ax.annotate(f'{t:.2f}s',(n,t),xytext=(0,8),textcoords='offset points',ha='center',fontsize=9)
        ax.set_title(title,fontsize=11);ax.set_ylabel('Training seconds');ax.margins(y=.18)
        ax.set_ylim(bottom=0)
        ax=axes[1,col]
        ax.plot(counts,speed,'o-',color='#1767a6')
        ax.plot(counts,counts,'--',color='#9b6b32')
        for n,s in zip(counts,speed):ax.annotate(f'{s:.2f}×',(n,s),xytext=(0,8),textcoords='offset points',ha='center',fontsize=9)
        ax.set_ylabel('Speedup vs one worker');ax.set_ylim(0,3.5)
        for ax in axes[:,col]:
            ax.margins(x=.12)
            ax.set_xticks(counts);ax.set_xlabel('Physical workers');ax.grid(alpha=.2)
            ax.spines[['top','right']].set_visible(False)
    axes[0,0].legend(fontsize=9)
    fig.suptitle('Optimus: one measured trial per configuration · fixed work and global batch',fontsize=13)
    fig.savefig(BASE/'comparison.png',dpi=170)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,3.6),layout='constrained')
    for ax,name,title in zip(axes,names,titles):
        for count,color in zip((1,2,3),('#1767a6','#a45a20','#237a51')):
            epoch_rows=[]
            for path in (BASE/'results'/name/f'workers_{count}').glob('epochs_rank_*.csv'):
                with path.open() as stream:epoch_rows.extend(csv.DictReader(stream))
            epochs=sorted({int(r['epoch']) for r in epoch_rows})
            losses=[sum(float(r['loss']) for r in epoch_rows if int(r['epoch'])==e)/count for e in epochs]
            ax.plot(epochs,losses,'o-',markersize=3,color=color,label=f'{count} worker'+('s' if count>1 else ''))
        ax.set_title(title,fontsize=11);ax.set_xlabel('Completed epoch');ax.set_ylabel('Mean rank training loss')
        ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False);ax.legend(fontsize=8)
    fig.suptitle('Training loss by workload · losses across tasks have different meanings',fontsize=12)
    fig.savefig(BASE/'loss_curves.png',dpi=170);plt.close(fig)
    return True


if __name__=='__main__':
    import csv
    with (BASE/'summary.csv').open() as f:plot(list(csv.DictReader(f)))
