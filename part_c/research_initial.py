import pandas as pd
import numpy as np
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from pathlib import Path
root = Path(__file__).resolve().parent
a = pd.read_csv(root/'data/NIFTY_50.csv',parse_dates=['Date']).set_index('Date').loc['2012':'2021']
b = pd.read_csv(root/'data/NIFTY_BANK.csv',parse_dates=['Date']).set_index('Date').loc['2012':'2021']
d = a[['Open','High','Low','Close']].join(b[['Open','High','Low','Close']], lsuffix='_n', rsuffix='_b', how='inner')
r = d.Close_n.pct_change()
rb = d.Close_b.pct_change()
future = d.Close_n.shift(-1) / d.Open_n.shift(-1) - 1
spread = rb-r
for th in [0.005, 0.01, 0.015]:
    signal = np.where(spread>th,-1,np.where(spread < -th,1,0))
    z = pd.Series(signal,index=d.index)*future
    z = z[(signal != 0) & z.notna()]
    print('spread',th,'n',len(z),'mean',z.mean(),'t',stats.ttest_1samp(z,0).statistic,'p',stats.ttest_1samp(z,0).pvalue,'netmean',z.mean()-.001)
for k in [1,2,3]:
    down = (r<0).rolling(k).sum()==k
    z = future[down].dropna()
    print('down streak',k,'n',len(z),'mean',z.mean(),'t',stats.ttest_1samp(z,0).statistic,'p',stats.ttest_1samp(z,0).pvalue)
f = pd.DataFrame({'vol20':r.rolling(20).std(),'return20':d.Close_n.pct_change(20)}).dropna()
x=StandardScaler().fit_transform(f)
labels=KMeans(n_clusters=2,random_state=42,n_init=10).fit_predict(x)
for label in [0,1]:
    ix=f.index[labels==label]
    print('cluster',label,'n',len(ix),'mean trailing vol',f.loc[ix,'vol20'].mean(),'mean next intraday',future.reindex(ix).mean())
print('research n',len(d),'start',d.index.min(),'end',d.index.max())
