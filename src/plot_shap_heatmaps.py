"""Draw SHAP heatmaps using the saved feature attributions and validate both denominators."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

from figure_paths import OUTPUT_DIR, TABLES
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
stats = pd.read_csv(TABLES / 'shap/attribution_summary.csv').query("Skenario == 'B'")
saved_totals = pd.read_csv(TABLES / 'shap/ohlcv_external_shares.csv')
models = ['XGBoost', 'LSTM', 'LSTM-Attention']
horizons = [1, 5, 10]
columns = pd.MultiIndex.from_product([models, horizons], names=['Model','Horizon'])
features = ['Open','High','Low','Close','Volume','FSI','EPU','GPRD','GPRD_ACT','GPRD_THREAT']
macro = features[5:]
labels = {f:f for f in features} | {'GPRD_ACT':'GPR Acts', 'GPRD_THREAT':'GPR Threats'}
keys = ['Model','Horizon','Feature']
assert not stats.duplicated(keys).any()
all_f = stats.pivot(index='Feature',columns=['Model','Horizon'],values='Relative_all_pct').loc[features, columns]
ext_f = stats.pivot(index='Feature',columns=['Model','Horizon'],values='Relative_macro_pct').loc[macro, columns]
for matrix in [all_f,ext_f]:
    assert np.isfinite(matrix.to_numpy()).all() and (matrix.to_numpy()>=0).all()
    np.testing.assert_allclose(matrix.sum(axis=0),100,rtol=0,atol=1e-8)
np.testing.assert_allclose(all_f.loc[macro].sum(),saved_totals.set_index(['Model','Horizon']).Makro.reindex(columns),atol=1e-9)
np.testing.assert_allclose(all_f.loc[features[:5]].sum(),saved_totals.set_index(['Model','Horizon']).OHLCV.reindex(columns),atol=1e-9)
np.testing.assert_allclose(ext_f, 100*all_f.loc[macro]/all_f.loc[macro].sum(),atol=1e-9)
print('Total sebelum pembulatan:', all_f.sum().to_list(), ext_f.sum().to_list())
print('Attention B t+1', all_f.loc[macro,('LSTM-Attention',1)].sum(), ext_f.loc['EPU',('LSTM-Attention',1)])

plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'figure.facecolor':'white','text.color':'#142536'})
cmap = plt.get_cmap('YlGnBu')

def plot(matrix,name,vmax,ticks,separator=None):
    n = len(matrix)
    fig = plt.figure(figsize=(6.8, 1.24+0.36*n))
    ax = fig.add_axes([.153,.14,.825,.69 if n == 10 else .60])
    arr = matrix.to_numpy()
    norm = Normalize(0,vmax)
    im = ax.imshow(arr, cmap=cmap, norm=norm, aspect='auto', interpolation='nearest')
    ax.set_yticks(range(n),[labels[f] for f in matrix.index],fontsize=10)
    ax.set_xticks(range(9),[f't+{h}' for _ in models for h in horizons],fontsize=10)
    ax.xaxis.tick_top()
    ax.tick_params(axis='both',which='both',length=0,pad=5)
    ax.set_xticks(np.arange(.5,8.6),minor=True)
    ax.set_yticks(np.arange(.5,n-.5),minor=True)
    ax.grid(which='minor',color='white',lw=.85)
    for boundary in [2.5,5.5]:
        ax.axvline(boundary,color='#415366',lw=1.2)
    if separator is not None:
        ax.axhline(separator,color='#263c50',lw=1.4)
    for i,model in enumerate(models):
        ax.text((3*i+1.5)/9,1.14 if n==10 else 1.22,model,transform=ax.transAxes,
                ha='center',va='bottom',fontsize=10.5,fontweight='bold',clip_on=False)
    for row in range(n):
        for col in range(9):
            val=arr[row,col]
            rgb = np.array(cmap(norm(val))[:3])
            linear = np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
            lum = linear @ np.array([.2126,.7152,.0722])
            color='white' if lum<.26 else '#0b2132'
            ax.text(col,row,f'{val:.2f}'.replace('.',','),ha='center',va='center',
                    color=color,fontsize=10,fontweight='medium')
    for spine in ax.spines.values():
        spine.set_linewidth(.55)
        spine.set_color('#8b9bad')
    cax = fig.add_axes([.32,.061,.47,.022 if n==10 else .03])
    colorbar=fig.colorbar(im,cax=cax,orientation='horizontal',ticks=ticks)
    colorbar.ax.tick_params(labelsize=8,length=2,pad=2)
    colorbar.set_label('Kepentingan relatif (%)',fontsize=9,labelpad=1)
    colorbar.outline.set_linewidth(.5)
    fig.savefig(OUTPUT_DIR / name, format='pdf',bbox_inches='tight',pad_inches=.08)
    plt.close(fig)

plot(all_f,'shap-relatif-10-fitur-heatmap.pdf',100,[0,25,50,75,100],4.5)
plot(ext_f,'shap-relatif-5-indikator-heatmap.pdf',40,[0,10,20,30,40])
