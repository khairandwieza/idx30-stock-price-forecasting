"""Draw XGBoost sensitivity, the paired-test summary, and leading SHAP features."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MultipleLocator

from figure_paths import OUTPUT_DIR, TABLES

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
variants = ['Original', 'ES_only', 'ES_reg']
models = ['XGBoost', 'LSTM', 'LSTM-Attention']
horizons = [1, 5, 10]
blue, teal, purple = '#375F82', '#168479', '#6D55A0'
green, red, grey = '#12776A', '#AA3D46', '#64768A'
dark, grid = '#162B3D', '#E3E9EF'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10,
    'text.color': dark, 'axes.labelcolor': dark, 'axes.edgecolor': '#9EACB9',
    'xtick.color': dark, 'ytick.color': dark, 'pdf.fonttype': 42
})

def number(value, digits=2, signed=False):
    spec = f'+,.{digits}f' if signed else f',.{digits}f'
    return format(value, spec).translate(str.maketrans(',.','.,')).replace('-', '−')

def save(fig, name):
    fig.savefig(OUTPUT_DIR / name, bbox_inches='tight', pad_inches=.08)
    plt.close(fig)

def clean(ax, axis):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=grid, linewidth=.75)
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(axis='both', length=0, pad=5)

params = pd.read_csv(TABLES / 'optimization/selected_hyperparameters.csv')
params = params.query("Horizon == 5 and Model == 'XGBoost' and Skenario == 'A'").set_index('Version').loc[variants]
tests = pd.read_csv(TABLES / 'diagnostics/xgboost_full_test.csv')
tests = tests.query("Horizon == 5 and Skenario == 'A'").set_index('Version').loc[variants]
assert tests.N.nunique() == 1 and tests.N.iloc[0] == 11800
assert params.Final_rounds_epochs.astype(int).tolist() == [478, 27, 27]
assert tests.RMSE.round(2).tolist() == [587.80, 531.29, 531.29]
assert np.isclose(tests.loc['ES_only','RMSE'], tests.loc['ES_reg','RMSE'], atol=1e-10,rtol=0)

fig, axes = plt.subplots(1, 2, figsize=(7.24, 2.75), layout='constrained')
for ax, values, title, limit, step, digits in [
    (axes[0], tests.RMSE, '(a) RMSE uji (Rp)', 700, 200, 2),
    (axes[1], params.Final_rounds_epochs, '(b) Jumlah pohon', 560, 150, 0),
]:
    bars = ax.bar(['Original','ES-only','ES-Reg'],values,color=[blue,teal,purple],width=.58)
    ax.set_title(title,loc='left',fontweight='bold',pad=11)
    ax.set_ylim(0,limit)
    ax.yaxis.set_major_locator(MultipleLocator(step))
    ax.margins(x=.13)
    clean(ax,'y')
    ax.bar_label(bars,labels=[number(x,digits) for x in values],padding=3,fontsize=10)
save(fig, 'xgboost-konfigurasi-t5-a.pdf')

stats = pd.read_csv(TABLES / 'statistics/main_dm_hac_holm.csv').set_index(['Horizon','Model'])
delta = pd.read_csv(TABLES / 'comparison/scenario_rmse_change.csv').set_index(['Horizon','Model'])
idx = pd.MultiIndex.from_product([horizons,models],names=['Horizon','Model'])
assert len(stats)==len(delta)==9 and stats.index.is_unique and delta.index.is_unique
stats = stats.loc[idx]
delta = delta.loc[idx]
for key in ['RMSE_A','RMSE_B','Delta_RMSE_pct']:
    np.testing.assert_allclose(stats[key],delta[key],rtol=0,atol=1e-10)
assert stats.Lag_HAC.tolist() == [5]*6 + [9]*3
np.testing.assert_array_equal(stats.N_dates, [467]*9)
assert np.all(np.sign(stats.DM_HAC)==-np.sign(delta.Delta_RMSE_pct))
significant = stats.p_Holm_9.lt(.05)
assert significant.tolist() == [True,True,True,False,True,True,False,False,False]
sensitivity = pd.read_csv(TABLES / 'statistics/bandwidth_sensitivity.csv')
sig_by_width = {int(b): set(zip(d.Horizon,d.Model)) for b,d in sensitivity.query('p_Holm_9 < 0.05').groupby('Bandwidth')}
assert sig_by_width == {
  10:{(1,'XGBoost'),(1,'LSTM'),(1,'LSTM-Attention'),(5,'LSTM'),(5,'LSTM-Attention')},
  20:{(1,'XGBoost'),(1,'LSTM'),(1,'LSTM-Attention'),(5,'LSTM')},
  40:{(1,'XGBoost'),(5,'LSTM')},
}
pos = np.array([0,1,2,3.65,4.65,5.65,7.30,8.30,9.30])
fig, ax = plt.subplots(figsize=(7.25,3.95))
fig.subplots_adjust(left=.265,bottom=.23,right=.975,top=.98)
for i, (value, sig) in enumerate(zip(delta.Delta_RMSE_pct,significant)):
    color = (green if value<0 else red) if sig else grey
    ax.barh(pos[i],value,height=.62,color=color)
    ax.text(value+(.65 if value>=0 else -.65),pos[i],number(value,signed=True)+'%'+(' *' if sig else ''),
            va='center',ha='left' if value>=0 else 'right',fontsize=9.7,color=color)
ax.axvline(0,color=dark,lw=1)
for y in [2.83,6.48]:
    ax.axhline(y,color=grid,lw=.8)
ax.set_yticks(pos,models*3)
for i, h in enumerate(horizons):
    ax.text(-.40,pos[3*i+1],f't+{h}',va='center',ha='left',transform=ax.get_yaxis_transform(),
            fontweight='bold',fontsize=10.4)
ax.set_ylim(pos[-1]+.5,-.50)
ax.set_xlim(-25,55)
ax.xaxis.set_major_locator(MultipleLocator(10))
ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:number(v,0)))
ax.set_xlabel('Perubahan RMSE Skenario B terhadap A (%)',labelpad=6)
clean(ax,'x')
ax.legend(handles=[Patch(facecolor=green,label='Turun signifikan *'),
                   Patch(facecolor=red,label='Naik signifikan *'),
                   Patch(facecolor=grey,label='Belum signifikan')],
          loc='upper center',bbox_to_anchor=(.46,-.25),ncol=3,frameon=False,
          fontsize=8.4,columnspacing=1.3,handlelength=1.1)
save(fig,'rmse-a-b-signifikansi-hac-holm.pdf')

attribution = pd.read_csv(TABLES / 'shap/attribution_summary.csv').query("Skenario == 'B'").dropna(subset=['Relative_macro_pct'])
keys = ['Model','Horizon']
assert len(attribution)==45 and attribution.groupby(keys).size().eq(5).all()
np.testing.assert_allclose(attribution.groupby(keys).Relative_macro_pct.sum(),100,rtol=0,atol=1e-8)
winners = attribution.sort_values('Relative_macro_pct',ascending=False).drop_duplicates(keys)
cols = pd.MultiIndex.from_product([models,horizons],names=keys)
winners = winners.set_index(keys).loc[cols]
assert winners.Feature.tolist() == ['EPU']*3 + ['FSI']*3 + ['EPU','EPU','FSI']
assert winners.Relative_macro_pct.round(2).tolist()==[27.92,26.56,29.94,24.54,25.89,33.13,21.51,25.72,32.31]
p=attribution.query("Model == 'LSTM' and Horizon == 5").set_index('Feature').Relative_macro_pct
assert round(p['FSI']-p['GPRD_ACT'],2)==.11

fig, ax = plt.subplots(figsize=(7.25,3.73))
fig.subplots_adjust(left=.225,bottom=.17,right=.98,top=.98)
for i,r in enumerate(winners.itertuples(index=False)):
    color = teal if r.Feature=='FSI' else purple
    ax.barh(pos[i],r.Relative_macro_pct,height=.62,color=color)
    ax.text(r.Relative_macro_pct+.7,pos[i],f'{r.Feature}  {number(r.Relative_macro_pct)}%',
            ha='left',va='center',fontsize=10,color=dark)
for y in [2.83,6.48]:
    ax.axhline(y,color=grid,lw=.8)
ax.set_yticks(pos,[f't+{h}' for _ in models for h in horizons])
for i,m in enumerate(models):
    ax.text(-.298,pos[3*i+1],m,va='center',ha='left',transform=ax.get_yaxis_transform(),
            fontweight='bold',fontsize=9.8)
ax.set_xlim(0,47)
ax.set_ylim(pos[-1]+.5,-.50)
ax.xaxis.set_major_locator(MultipleLocator(10))
ax.set_xlabel('Kepentingan relatif terhadap lima indikator eksternal (%)',labelpad=6)
clean(ax,'x')
save(fig,'shap-indikator-eksternal-tertinggi.pdf')
