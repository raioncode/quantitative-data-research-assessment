from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
frames={}
quality={}
for name in ['NIFTY_50','NIFTY_BANK']:
    x=pd.read_csv(ROOT/'data'/f'{name}.csv', parse_dates=['Date']).set_index('Date').sort_index()
    x=x.loc['2012-01-01':'2025-12-31']
    price=x[['Open','High','Low','Close']]
    bad=(price.le(0).any(axis=1)|price.isna().any(axis=1)|(x.High<x[['Open','Close','Low']].max(axis=1))|(x.Low>x[['Open','Close','High']].min(axis=1)))
    quality[name]={'rows':len(x),'first':str(x.index.min().date()),'last':str(x.index.max().date()),'duplicate_dates':int(x.index.duplicated().sum()),'bad_ohlc':int(bad.sum()),'zero_or_missing_volume':int((x.Volume.isna()|(x.Volume<=0)).sum()),'abs_close_return_over_10pct':int((x.Close.pct_change().abs()>.10).sum())}
    if x.index.duplicated().any() or bad.any(): raise ValueError(f'{name} contains invalid data; review before continuing')
    frames[name]=x
a,b=frames.values()
quality['dates_only_nifty']=list(a.index.difference(b.index).strftime('%Y-%m-%d'))
quality['dates_only_bank']=list(b.index.difference(a.index).strftime('%Y-%m-%d'))
d=a[['Open','Close']].rename(columns={'Open':'open','Close':'close'}).join(b[['Close']].rename(columns={'Close':'bank_close'}),how='inner')
d['r']=d.close.pct_change()
d['rb']=d.bank_close.pct_change()
d['intraday']=d.close/d.open-1
# The previous session's closing information drives the following session's trade.
def strategy(streak):
    signal=(d.r.lt(0).rolling(streak,min_periods=streak).sum()==streak).shift(1,fill_value=False)
    return signal.astype(int), -signal.astype(int)*d.intraday - signal.astype(int)*0.001

def metrics(signal,p,start,end):
    r=p.loc[start:end].dropna(); trades=r[signal.loc[r.index].astype(bool)]
    eq=(1+r).cumprod(); days=(r.index[-1]-r.index[0]).days
    peaks=np.maximum.accumulate(np.r_[1.,eq.to_numpy()])[1:]
    return {'sessions':len(r),'trades':len(trades),'CAGR':float(eq.iloc[-1]**(365.25/days)-1),'Sharpe':float(np.sqrt(252)*r.mean()/r.std(ddof=1)), 'max_drawdown':float((eq.to_numpy()/peaks-1).min()), 'win_rate':float((trades>0).mean()), 'avg_win':float(trades[trades>0].mean()),'avg_loss':float(trades[trades<0].mean())}

signal,pnl=strategy(1)
results={}
for label,s,e in [('research','2012-01-01','2021-12-31'),('locked_test','2022-01-01','2025-12-31')]:
    results[label]=metrics(signal,pnl,s,e)
    results[label]['sensitivity']={str(k):metrics(*strategy(k),s,e) for k in [1,2,3]}
    # Change the cost assumption and notional by +/-20%, one at a time.
    results[label]['cost_and_size_sensitivity']={}
    for scale in [0.8,1.0,1.2]:
        cost_pnl=-signal*d.intraday-signal*0.001*scale
        results[label]['cost_and_size_sensitivity'][f'cost_{scale}']=metrics(signal,cost_pnl,s,e)
        results[label]['cost_and_size_sensitivity'][f'size_{scale}']=metrics(signal,pnl*scale,s,e)
    rng=np.random.default_rng(42)
    returns=pnl.loc[s:e].to_numpy(); n=len(returns); block=10; mdd=[]
    for _ in range(2000):
        starts=rng.integers(0,n,size=int(np.ceil(n/block)))
        ix=(starts[:,None]+np.arange(block))%n
        sample=returns[ix.ravel()[:n]]
        equity=np.cumprod(1+sample); peaks=np.maximum.accumulate(np.r_[1.,equity])[1:]
        mdd.append(float(np.min(equity/peaks-1)))
    results[label]['block_bootstrap_mdd_5_50_95']=list(map(float,np.quantile(mdd,[.05,.5,.95])))

research=d.loc['2012':'2021'].copy()
next_intraday=research.intraday.shift(-1)
group=next_intraday[research.r<0].dropna()
t=stats.ttest_1samp(group,0)
features=pd.DataFrame({'vol20':research.r.rolling(20).std(),'return20':research.close.pct_change(20)}).dropna()
labels=KMeans(n_clusters=2,random_state=42,n_init=10).fit_predict(StandardScaler().fit_transform(features))
clusters=[]
for k in [0,1]:
    ix=features.index[labels==k]
    clusters.append({'count':len(ix),'mean_rolling_vol':float(features.loc[ix,'vol20'].mean()),'mean_next_intraday':float(next_intraday.reindex(ix).mean())})
results['discovery']={'n':len(group),'next_intraday_mean_after_down':float(group.mean()),'t_stat':float(t.statistic),'p_two_sided_unadjusted':float(t.pvalue),'clusters':clusters,'trials':6}
with (OUT/'quality.json').open('w') as f: json.dump(quality,f,indent=2)
with (OUT/'metrics.json').open('w') as f: json.dump(results,f,indent=2)
df=pd.DataFrame({'signal':signal,'net_return':pnl,'nifty_close':d.close,'bank_close':d.bank_close})
df.to_csv(OUT/'daily_results.csv',index_label='Date')
fig,axes=plt.subplots(2,1,figsize=(9,7),constrained_layout=True)
for ax,(label,s,e) in zip(axes,[('Research: 2012–2021','2012','2021'),('Locked test: 2022–2025','2022','2025')]):
    eq=(1+pnl.loc[s:e]).cumprod(); ax.plot(eq.index,eq.values,color='#2456a5'); ax.axhline(1,color='grey',lw=.7); ax.set_title(label); ax.set_ylabel('Equity (start = 1)'); ax.grid(alpha=.2)
fig.savefig(OUT/'equity_curve.png',dpi=160)
print(json.dumps(results,indent=2)); print(json.dumps(quality,indent=2))
