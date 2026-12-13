"""Draw Optuna, validation and training loss figures from saved results."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from figure_paths import OUTPUT_DIR, TABLES

hs = (1, 5, 10)
models = ("XGBoost", "LSTM", "LSTM-Attention")
scenarios = ("A", "B")
styles = dict(A="#2b6a99", B="#b95b24")
plt.rcParams.update({'font.size':10.5,'axes.titlesize':11,'axes.labelsize':11,
                    'axes.spines.top':False,'axes.spines.right':False})

def select(frame):
    return frame[frame.Version.eq(np.where(frame.Model.eq("XGBoost"), "ES_reg", "Original"))].copy()

inputs = {
    "tables/optuna_trials.csv": "optimization/optuna_trials.csv",
    "tables/cv_per_fold.csv": "optimization/validation_rmse_by_fold.csv",
    "optimasi/loss_final_neural_network.csv": "optimization/neural_training_loss.csv",
}

def read(name):
    return pd.read_csv(TABLES / inputs[name])

def save(fig, name, source, basis):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / f"{name}.pdf", bbox_inches="tight", pad_inches=.14)
    plt.close(fig)

def progress_grid(df,y,x,nam,source,basis,mark=None):
    fig,axes=plt.subplots(3,3,figsize=(10.4,6.7),layout='constrained',sharex=True)
    for ih,h in enumerate(hs):
        for im,m in enumerate(models):
            ax=axes[ih,im]
            for s in scenarios:
                z=df.query('Horizon==@h and Model==@m and Skenario==@s').sort_values(x)
                if x=='Trial':ax.step(z[x],z[y],where='post',color=styles[s],lw=1.4)
                else:ax.plot(z[x],z[y],color=styles[s],marker=mark,lw=1.35,ms=3)
            ax.grid(alpha=.15)
            ax.set_title(f'{m} | t+{h}')
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4,integer=True))
    if x=='Fold':
        axes[-1,0].set_xticks([1,2,3,4,5])
    fig.legend(handles=[Line2D([],[],color=styles[s],label=f'Skenario {s}') for s in scenarios],loc='outside upper center',ncols=2,frameon=False)
    fig.supxlabel('Trial COMPLETE berurutan' if x=='Trial' else 'Fold kronologis')
    fig.supylabel('RMSE validasi (skala normalisasi)')
    save(fig,nam,source,basis)
tr=select(read('tables/optuna_trials.csv')).query('state=="COMPLETE"').sort_values(['Horizon','Model','Skenario','number'])
gr=tr.groupby(['Horizon','Model','Skenario'])
assert len(tr)==360 and gr.size().eq(20).all()
tr['Trial']=gr.cumcount()+1
tr['RMSE']=gr.value.cummin()
progress_grid(tr,'RMSE','Trial','optuna','tables/optuna_trials.csv','Paket utama; 20 COMPLETE per studi')
fold=select(read('tables/cv_per_fold.csv'))
assert len(fold)==90
progress_grid(fold,'RMSE_scaled','Fold','validasi-fold','tables/cv_per_fold.csv','Paket utama; 5 fold kronologis per studi',mark='o')
loss=select(read('optimasi/loss_final_neural_network.csv'))
fig,axes=plt.subplots(3,2,figsize=(10.3,6.5),layout='constrained')
for i,h in enumerate(hs):
    for m,ax in zip(models[1:],axes[i]):
        for s in scenarios:
            z=loss.query('Horizon==@h and Model==@m and Skenario==@s')
            ax.plot(z.Epoch,z.loss,color=styles[s],lw=1.4)
        ax.set_title(f'{m} | t+{h}')
        ax.grid(alpha=.15)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5,integer=True))
fig.legend(handles=[Line2D([],[],color=styles[s],label=f'Skenario {s}') for s in scenarios],loc='outside upper center',ncols=2,frameon=False)
fig.supxlabel('Epoch pelatihan akhir')
fig.supylabel('MSE latih (skala normalisasi)')
save(fig,'loss-latih','optimasi/loss_final_neural_network.csv','Paket utama; LSTM dan LSTM-Attention')
