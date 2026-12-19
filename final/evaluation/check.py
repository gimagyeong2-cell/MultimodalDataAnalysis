from common import *
q=np.load('zero.npy')
def score(r):
 m=np.bincount(24*y[v[r]]+q[r],minlength=576).reshape(24,24)
 return (2*m.diagonal()/np.maximum(1,m.sum(0)+m.sum(1))).mean()
s=np.random.default_rng(42).integers(len(v),size=(1000,len(v)))
print(score(np.arange(len(v))),sum(q==y[v]),np.percentile([score(r) for r in s],[2.5,97.5]))
pd.DataFrame(dict(article_id=d.article_id[v],label=d.label[v],prediction=np.array(labels)[q])).to_csv('zero_val.csv',index=False)
df=pd.read_csv('repeat.csv')
print(df.assign(bound=df.tokens.where((df.low<=0)&(df.high>=0))).groupby(['seed','model']).bound.min())
