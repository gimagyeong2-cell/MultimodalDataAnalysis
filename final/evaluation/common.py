from pathlib import Path
import numpy as np,pandas as pd,sys,json,hashlib
from zipfile import ZipFile
from io import BytesIO
root=Path('inputs')
a,b=[ZipFile(root/f'기꾸_지훈_특징_{i}of2.zip') for i in (1,2)]
def get(z,name):return BytesIO(z.read(next(x for x in z.namelist() if x.endswith('/'+name) or x==name)))
d=pd.read_csv(get(b,'ids.csv'),dtype=str)
t,v,e=[d.index[d.split==s].to_numpy() for s in ('train','val','test')]
p=Path('clip_curve_outputs')
z=np.load(next(p.glob('*.npz')))
X=np.zeros((len(d),512),np.float32)
idx=pd.Index(d.article_id).get_indexer(z['article_ids'].astype(str))
assert d.article_id.is_unique and set(idx)==set(np.r_[t,v]) and (len(t),len(v),len(e))==(7200,2324,2288)
X[idx]=z['features']
labels=sorted(d.label[t].unique())
y=pd.Index(labels).get_indexer(d.label)
print(len(t),len(v),len(e),len(set(d.image_id[e])&set(d.image_id[idx])))
