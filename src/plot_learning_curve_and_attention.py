"""Draw the Original learning curve and the Attention comparison from archived tables."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figure_paths import OUTPUT_DIR, TABLES

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
colors = ["#2b6a99", "#b95b24"]
green, orange = "#038075", "#b95a23"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

def save(fig, name, source, basis):
    fig.savefig(OUTPUT_DIR / f"{name}.pdf", bbox_inches="tight", pad_inches=.14)
    plt.close(fig)

def savefig(fig, name, source, basis):
    fig.savefig(OUTPUT_DIR / f"{name}.pdf", bbox_inches="tight", pad_inches=.13)
    plt.close(fig)

cur=pd.read_csv(TABLES / 'diagnostics/xgboost_learning_curves.csv')
diag=pd.read_csv(TABLES / 'diagnostics/xgboost_original_fold_summary.csv')
assert len(diag)==30 and diag.CV_match.all()
example=diag.query('Horizon==5 and Skenario=="A" and Fold==4').iloc[0]
trace=cur.query('Horizon==5 and Skenario=="A" and Version=="Original" and Fold==4')
assert len(trace)==example.Original_rounds and trace.Round.max()==example.Original_rounds
assert trace.loc[trace.VALID.idxmin(),'Round']==example.Min_val_round
fig,ax=plt.subplots(figsize=(8.9,4.2),layout='constrained')
ax.plot(trace.Round,trace.TRAIN,color=colors[0],label='Latih')
ax.plot(trace.Round,trace.VALID,color=colors[1],label='Validasi')
ax.axvline(example.Min_val_round,color='#3f5347',ls='--',label=f'Min. validasi ({example.Min_val_round})')
ax.axvline(example.Original_rounds,color='.32',ls=':',label=f'Ronde terakhir ({example.Original_rounds})')
ax.legend(frameon=False,ncols=2)
ax.set(xlabel='Ronde boosting',ylabel='RMSE ternormalisasi')
ax.grid(alpha=.2)
save(fig,'xgb_original_fold','xgboost_sensitivitas/learning_curves_all.csv; diagnostik_original_30_fold.csv','XGBoost Original t+5 A, fold 4')

def horizontal_delta(d,idx,val,name,text_label,src):
    fig,ax=plt.subplots(figsize=(8.6,len(d)*.34+1.4),layout='constrained')
    d=d.iloc[::-1]
    v=d[val]
    ax.barh(d[idx],v,color=np.where(v<0,green,orange))
    ax.axvline(0,color='.25',lw=.9)
    ax.set_xlabel(text_label)
    ax.margins(x=.19)
    for i,n in enumerate(v):
        ax.annotate(f'{n:+.2f}'.replace('.',','),(n,i),xytext=(4 if n>=0 else -4,0),textcoords='offset points',ha='left' if n>=0 else 'right',va='center',fontsize=9)
    ax.grid(axis='x',alpha=.17)
    savefig(fig,name,src,'TEST common origins; negatif berarti galat turun')

att=pd.read_csv(TABLES / 'comparison/attention_rmse_change.csv')
att['Case']='t+'+att.Horizon.astype(str)+' | Skenario '+att.Skenario
horizontal_delta(att,'Case','Delta_RMSE_pct','delta_attention','Perubahan RMSE LSTM-Attention terhadap LSTM (%)','terbaru_es_reg/comparison_1_5_10/attention_delta.csv')
