"""Draw the archived signed SHAP distribution from per-window attributions kept locally."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter
from figure_paths import OUTPUT_DIR, ARTIFACT_ROOT
root = ARTIFACT_ROOT / "prediction_audit" / "shap"
out = OUTPUT_DIR
out.mkdir(parents=True, exist_ok=True)
raw=pd.read_csv(root/'shap_signed_50_window.csv').query("Skenario=='B'")
stats=pd.read_csv(root/'statistik_rentang_shap.csv').query("Skenario=='B'")
macro=['FSI','EPU','GPRD','GPRD_ACT','GPRD_THREAT']
features=['Close','Open','High','Low','Volume',*macro]
short=['Close','Open','High','Low','Volume','FSI','EPU','GPRD','Acts','Threats']
models=['XGBoost','LSTM','LSTM-Attention']
hs=[1,5,10]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
def save(fig,name):
 fig.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.09)
 plt.close(fig)
fig,axes=plt.subplots(3,3,figsize=(7.15,6.55),layout='constrained',sharey=True)
rng=np.random.default_rng(42)
for i,h in enumerate(hs):
    src=raw.query('Horizon==@h and Feature in @macro')
    limit=abs(src.SHAP_signed).max()*1.08
    for j,m in enumerate(models):
        ax=axes[i,j]
        if i==0: ax.set_title(m,weight='bold')
        ax.axvline(0,color='#697580',ls='--',lw=.75)
        for k,(f,c) in enumerate(zip(macro,['#146888','#ca6b26','#43875b','#a9585d','#7565a9'])):
            vals=src.query('Model==@m and Feature==@f').SHAP_signed
            q=stats.query('Model==@m and Horizon==@h and Feature==@f').iloc[0]
            ax.scatter(vals,k+rng.uniform(-.16,.16,50),s=6,c=c,alpha=.52,linewidths=0)
            ax.hlines(k,q.Q1,q.Q3,color='#1c2428',lw=1.45)
            ax.scatter(q.Median,k,s=15,marker='D',facecolor='#27313a',edgecolor='white',linewidth=.3,zorder=5)
        ax.set(yticks=range(5),yticklabels=short[-5:],xlim=(-limit,limit),ylim=(4.48,-.48))
        ax.tick_params(labelsize=8)
        ax.xaxis.set_major_locator(MaxNLocator(4,symmetric=True))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:.2f}'.replace('.',',')))
        if j==0: ax.set_ylabel(f'$t+{h}$',rotation=0,labelpad=16,va='center',weight='bold')
        ax.grid(axis='x',alpha=.17)
fig.supxlabel('Atribusi SHAP bertanda pada keluaran ternormalisasi')
save(fig,'shap-bertanda-tiga-horizon')
