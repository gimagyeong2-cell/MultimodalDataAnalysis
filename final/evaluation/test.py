from run import *
cfg=json.load(open('lock.json'))
M,P=pickle.load(open('models.pkl','rb'))
assert cfg['C']==C and cfg['labels']==labels
X[e]=np.load('testX.npy')
assert np.isfinite(X[e]).all() and (np.linalg.norm(X[e],axis=1)>0).all()
Q={k:lr.predict_proba(sc.transform(A[k][e])) for k,(sc,lr) in M.items()}
with open('test_once.npz','xb') as f:np.savez(f,**Q,article_id=d.article_id[e].to_numpy(str))
