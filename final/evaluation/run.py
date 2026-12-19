from common import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import pickle
threadpool_limits(3)
C={'R':.003,'L':.003,**{str(k):float(c) for k,c in zip(*[pd.read_csv(p/'clip_resnet_curve.csv')[x] for x in ['tokens','text_C']])}}
A={'R':np.load(get(b,'img_resnet50.npy')),'L':X}
for k in list(C)[2:]:A[k]=np.load(get(a,'text_front'+k+'.npy'))
def score(y,q):
 m=np.bincount(24*y+q,minlength=576).reshape(24,24)
 return (2*m.diagonal()/np.maximum(1,m.sum(0)+m.sum(1))).mean()
def mix(T,I,w):return (w*T+(1-w)*I).argmax(1)
def weight(T,I,r):return max(np.arange(1,11)/10,key=lambda w:score(y[v[r]],mix(T[r],I[r],w)))
def report(r,q,base):
 s=np.random.default_rng(42).integers(len(r),size=(1000,len(r)))
 return [score(y[r],q),int(sum(y[r]==q)),100*(score(y[r],q)-score(y[r],base)),*np.percentile([100*(score(y[r[i]],q[i])-score(y[r[i]],base[i])) for i in s],[2.5,97.5])]
cols='seed model tokens w F1 correct points low high'.split()
if __name__=='__main__':
 rows=[]
 for seed in [0,42,43,44,45,46]:
  rng=np.random.default_rng(seed)
  u=t if not seed else np.concatenate([rng.choice(t[y[t]==j],300) for j in range(24)])
  print(seed,len(set(u)),flush=True)
  P={};M={};W={}
  for k,x in A.items():
   sc=StandardScaler().fit(x[u])
   lr=LogisticRegression(C=C[k],max_iter=3000).fit(sc.transform(x[u]),y[u])
   P[k]=lr.predict_proba(sc.transform(x[v]))
   M[k]=(sc,lr)
  for k in list(C)[2:]:
   T=P[k]
   for l in ['R','L']:
    I=P[l];q=np.zeros(len(v),int);ws=[]
    halves=np.array_split(np.random.default_rng(42).permutation(len(v)),2)
    for i,j in (halves,halves[::-1]):
     w=weight(T,I,i);ws.append(float(w));q[j]=mix(T[j],I[j],w)
    W[l+k]=float(weight(T,I,np.arange(len(v))))
    rows.append([seed,l,k,ws,*report(v,q,T.argmax(1))])
  pd.DataFrame(rows,columns=cols).to_csv('repeat.csv',index=False)
  if not seed:
   pickle.dump((M,P),open('models.pkl','wb'))
   json.dump(dict(C=C,w_text=W,labels=labels),open('lock.json','w'),indent=2)
