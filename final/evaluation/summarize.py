from run import *
cfg=json.load(open('lock.json'))
M,P=pickle.load(open('models.pkl','rb'))
Q=np.load('test_once.npz')
assert np.array_equal(Q['article_id'],d.article_id[e])
rows=[]
for name,r,B in [('validation',v,P),('test',e,Q)]:
 pred={'article_id':d.article_id[r].values,'label':d.label[r].values}
 for k in C:
  q=B[k].argmax(1)
  pred[k]=np.array(labels)[q]
  rows.append([name,k,'','',score(y[r],q),sum(y[r]==q)])
 for k in list(C)[2:]:
  for l in ['R','L']:
   w=cfg['w_text'][l+k]
   q=mix(B[k],B[l],w)
   pred[l+k]=np.array(labels)[q]
   rows.append([name,l,k,w,*report(r,q,B[k].argmax(1))])
 pd.DataFrame(pred).to_csv(name+'_pred.csv',index=False)
pd.DataFrame(rows,columns=['split']+cols[1:]).to_csv('final.csv',index=False)
