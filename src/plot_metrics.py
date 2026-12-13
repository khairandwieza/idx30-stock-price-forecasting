"""Generate the final fold, performance and annual figures from archived summary tables."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator

from figure_paths import OUTPUT_DIR, TABLES

dest = OUTPUT_DIR
dest.mkdir(parents=True, exist_ok=True)
models = ['XGBoost','LSTM','LSTM-Attention']
horizons = [1,5,10]
colors = dict(zip(models,['#23658a','#bd5924','#3b805b']))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
 'axes.spines.right':False,'axes.labelcolor':'#242d35','xtick.color':'#242d35',
 'ytick.color':'#242d35','pdf.fonttype':42,'savefig.facecolor':'white'})
def fmt(x,k=0): return f'{x:,.{k}f}'.translate(str.maketrans(',.','.,'))
def save(fig,name):
    fig.savefig(dest / (name+'.pdf'),bbox_inches='tight',pad_inches=.07,dpi=220)
    plt.close(fig)
def grid(ax):
    ax.set_axisbelow(True); ax.grid(axis='y',alpha=.19)

metrics = pd.concat([pd.read_csv(TABLES / f't{h}/train_test_metrics.csv') for h in horizons])
common_metrics = pd.read_csv(TABLES / 'comparison/common_origin_metrics.csv')
calendar = pd.read_csv(TABLES / 'optimization/trading_calendar.csv').Date.to_list()
folds = pd.read_csv(TABLES / 'optimization/fold_plan.csv').query('Horizon == 1 and Lookback == 10')
endpoints = [calendar.index(a)+1 for a in folds.Train_akhir]
assert endpoints == [328,652,976,1300,1624]

fig,ax=plt.subplots(figsize=(7.2,2.65),layout='constrained')
for i,e in enumerate(endpoints,1):
    ax.barh(i,e,height=.64,color='#23658a',label='Latih' if i==1 else None)
    ax.barh(i,324,left=e,height=.64,color='#e4a44b',label='Validasi' if i==1 else None)
    ax.text(e/2,i,fmt(e),ha='center',va='center',color='white',fontsize=8.5)
    ax.text(e+162,i,'324',ha='center',va='center',color='#262626',fontsize=8.5)
ax.invert_yaxis(); ax.set_yticks(range(1,6),[f'Fold {i}' for i in range(1,6)])
ax.set_xticks([0,*endpoints,1948]); ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:fmt(x)))
ax.set(xlim=(0,1948),xlabel='Urutan sesi perdagangan dalam bagian latih 2015–2022')
ax.legend(loc='upper center',bbox_to_anchor=(.5,1.2),ncol=2,frameon=False)
save(fig,'fold-expanding')

for split in ['train','test']:
    pool=metrics.query('Split == @split')
    for s in 'AB':
        fig, axes=plt.subplots(2,2,figsize=(7.2,4.25),layout='constrained')
        for ax,metric in zip(axes.flat, ['RMSE','MAE','MAPE','R2']):
            for model,marker,offset in zip(models,['o','s','^'],[-.22,0,.22]):
                sub=pool.query('Model == @model and Skenario == @s').sort_values('Horizon')
                positions=np.arange(3)+offset
                if metric=='R2':
                    ax.plot(positions,sub[metric],marker=marker,linestyle='none',color=colors[model],
                            markersize=5.5,label=model)
                else:
                    ax.bar(positions,sub[metric],width=.20,color=colors[model],label=model)
            title={'RMSE':'RMSE (Rp)','MAE':'MAE (Rp)','MAPE':'MAPE (%)','R2':'$R^2$'}[metric]
            ax.set_title(title,loc='left',weight='bold')
            ax.set_xticks(range(3),[f'$t+{h}$' for h in horizons])
            if metric=='R2':
                lim=(.99,1) if split=='train' else (.98,1)
                ax.set_ylim(*lim); ax.set_yticks(np.linspace(*lim,5))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:fmt(x,4)))
            else:
                maxima={'train':{'RMSE':500,'MAE':250,'MAPE':8},'test':{'RMSE':700,'MAE':400,'MAPE':10}}
                ax.set_ylim(0,maxima[split][metric]); ax.yaxis.set_major_locator(MaxNLocator(5))
            grid(ax)
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='outside upper center',ncol=3,frameon=False)
        save(fig,f'metrik-{split}-{s.lower()}')
fig,axes=plt.subplots(1,2,figsize=(7.15,2.87),layout='constrained',sharey=True)
for s,ax in zip('AB',axes):
    for m,marker in zip(models,['o','s','^']):
        q=common_metrics.query('Model == @m and Skenario == @s').sort_values('Horizon')
        ax.plot(range(3),q.RMSE,marker=marker,linewidth=1.4,markersize=4.5,color=colors[m],label=m)
    ax.set(title='Skenario '+s,xticks=range(3),ylim=(0,700))
    ax.set_xticklabels([f'$t+{h}$' for h in horizons])
    grid(ax)
axes[0].set_ylabel('RMSE (Rp)')
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside upper center',frameon=False,ncol=3)
save(fig,'rmse-horizon')

from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm

years = pd.concat([pd.read_csv(TABLES / f"t{h}/annual_metrics.csv") for h in horizons]).query("Split == 'test'")
annual=years.set_index(['Horizon','Model','Skenario','Year']).RMSE
fig=plt.figure(figsize=(7.25,5.05),layout='constrained')
top,bottom=fig.subfigures(2,1,height_ratios=[1.28,1])
ax_top=top.subplots(1,3,sharex=True,sharey=True)
labels=[f'{m} {s}' for m in ['XGBoost','LSTM','LSTM-Att.'] for s in 'AB']
for j,(h,ax) in enumerate(zip(horizons,ax_top)):
    for i,(m,s) in enumerate((m,s) for m in models for s in 'AB'):
        a,b=[annual.loc[h,m,s,y] for y in (2023,2024)]
        ax.hlines(i,a,b,lw=1.15,color='#aab5bf')
        ax.scatter([a,b],[i,i],color=['#23658a','#bd5924'],s=[24,24],zorder=4,
                   marker='o',linewidths=.4,edgecolor='white')
    ax.set_title(f'$t+{h}$',weight='bold')
    ax.set_xlim(0,800)
    ax.set_xticks([0,200,400,600,800])
    ax.grid(axis='x',alpha=.18)
    ax.spines['left'].set_visible(False); ax.tick_params(axis='y',length=0)
    ax.tick_params(axis='x',labelsize=8)
ax_top[0].set_yticks(range(6),labels); ax_top[0].invert_yaxis()
top.suptitle('(a) RMSE menurut tahun target',fontsize=10,weight='semibold')
top.supxlabel('RMSE (Rp)',fontsize=9)
fig.legend(handles=[Line2D([],[],marker='o',markersize=5,color=c,linestyle='none',label=str(y))
                   for y,c in [(2023,'#23658a'),(2024,'#bd5924')]],
           loc='outside upper center',ncol=2,frameon=False,fontsize=9)
ax_btm=bottom.subplots(1,2,sharey=True)
norm=TwoSlopeNorm(vmin=-70,vcenter=0,vmax=70)
for ax,y in zip(ax_btm,[2023,2024]):
    delta=np.array([[(annual.loc[h,m,'B',y]/annual.loc[h,m,'A',y]-1)*100 for h in horizons] for m in models])
    heat=ax.imshow(delta,cmap='RdBu_r',norm=norm,aspect='auto')
    ax.set_title(str(y),weight='bold')
    ax.set_xticks(range(3),[f'$t+{h}$' for h in horizons])
    ax.set_yticks(range(3),['XGBoost','LSTM','LSTM-Att.'])
    ax.tick_params(length=0)
    for i,j in np.ndindex(delta.shape):
        d=delta[i,j]
        ax.text(j,i,('+' if d>0 else '−' if d<0 else '')+fmt(abs(d),2),ha='center',va='center',
                color='white' if abs(d)>42 else '#20252c',fontsize=8.8)
    for side in ax.spines.values(): side.set_visible(False)
bottom.suptitle('(b) Perubahan relatif RMSE dari A ke B (%)',fontsize=10,weight='semibold')
bar=bottom.colorbar(heat,ax=ax_btm,shrink=.77,pad=.022,ticks=[-70,-35,0,35,70])
bar.ax.tick_params(labelsize=8)
save(fig,'performa-tahunan')
