from common import *
sys.path.insert(0,'deps')
import torch,clip
from PIL import Image
torch.set_num_threads(4)
m,prep=clip.load('ViT-B-32.pt',device='cpu')
with torch.inference_mode():
 prompts=['a photo about '+l for l in labels]
 h=m.encode_text(clip.tokenize(prompts))
 H=torch.nn.functional.normalize(h).numpy()
 np.save('clip_text_embeddings.npy',H)
 pd.DataFrame(dict(label=labels,prompt=prompts)).to_csv('topics.csv',index=False)
 np.save('zero.npy',(X[v]@H.T).argmax(1))
 if Path('lock.json').exists():
  f=ZipFile(next(Path('inputs').glob('N24News.zip')))
  paths={Path(k).name:k for k in f.namelist()}
  out=[]
  for j in range(0,len(e),16):
   batch=torch.stack([prep(Image.open(BytesIO(f.read(paths[Path(d.image_path[i]).name])))) for i in e[j:j+16]])
   out.append(m.encode_image(batch).numpy())
   if j%160==0:print(j,flush=True)
  np.save('testX.npy',np.vstack(out))
