import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.family']='Noto Sans CJK KR'
BG='#FFFFFF'; INK='#14213D'; MUTED='#5B6475'; BLUE='#257de0'; ORANGE='#E8692A'
# --- curve
c=pd.read_csv('길이별_기여도_보명통일.csv'); Ls=[8,16,32,64,128,256,510]; x=np.arange(7)
fig,ax=plt.subplots(figsize=(5.5,2.75),dpi=200,facecolor=BG); ax.set_facecolor(BG)
for enc,col,mk,lab,cut in [('ResNet-50',BLUE,'o','ResNet-50',128),('CLIP ViT-B/32',ORANGE,'s','CLIP',256)]:
    s=c[c.encoder==enc]; v=s.delta_points.values
    ax.fill_between(x,s.ci_low,s.ci_high,color=col,alpha=0.16,lw=0)
    ax.plot(x,v,color=col,lw=2,marker=mk,ms=5.5,mec=BG,mew=1.1,label=lab,zorder=3)
    i=Ls.index(cut); ax.scatter([x[i]],[v[i]],s=110,facecolor='none',edgecolor=col,lw=1.8,zorder=4)
ax.annotate('+22.0',(0,22.02),xytext=(8,-2),textcoords='offset points',fontsize=12,color=INK,fontweight='bold',va='center')
ax.annotate('+9.4',(0,9.43),xytext=(8,-5),textcoords='offset points',fontsize=12,color=INK,fontweight='bold',va='center')
ax.annotate('128',(4,0.54),xytext=(0,16),textcoords='offset points',fontsize=12,color='#1b64be',ha='center',fontweight='bold')
ax.annotate('256',(5,0.06),xytext=(0,22),textcoords='offset points',fontsize=12,color='#B84E16',ha='center',fontweight='bold')
ax.axhline(0,color=MUTED,lw=0.9)
ax.set_xticks(x); ax.set_xticklabels(Ls,fontsize=12,color=INK); ax.tick_params(axis='y',labelsize=12,colors=INK,length=0); ax.tick_params(axis='x',length=0)
ax.set_xlabel('본문 토큰 수',fontsize=12,color=MUTED,labelpad=2)
ax.set_ylim(-2,26); ax.grid(axis='y',color='#ECEAE3',lw=0.8); ax.set_axisbelow(True)
for sp in ['top','right','left']: ax.spines[sp].set_visible(False)
ax.spines['bottom'].set_color('#C9C6BC')
ax.legend(frameon=False,fontsize=12,loc='upper right',labelcolor=INK)
plt.tight_layout(pad=0.3); plt.savefig('./dense_curve.png',facecolor=BG); plt.close()
# --- topics
a=pd.read_csv('주제별_기여도_구간_보명통일.csv'); a=a[a.tokens==8]
topics=['Dance','Sports','Food','Automobiles','Art & Design','Movies','Education','Economy']
fig,ax=plt.subplots(figsize=(5.5,2.75),dpi=200,facecolor=BG); ax.set_facecolor(BG)
y=np.array([7,6,5,4,2.6,1.6,0.6,-0.4])
for enc,col,mk,off in [('ResNet-50',BLUE,'o',0.17),('CLIP ViT-B/32',ORANGE,'s',-0.17)]:
    s=a[a.encoder==enc].set_index('topic').loc[topics]
    ax.hlines(y+off,s.ci_low,s.ci_high,color=col,lw=1.8,alpha=0.85)
    ax.scatter(s.delta_points,y+off,color=col,marker=mk,s=28,zorder=3,edgecolor=BG,linewidth=0.8,label='ResNet-50' if enc.startswith('Res') else 'CLIP')
ax.axvline(0,color=MUTED,lw=0.9)
ax.axhline(3.3,color='#C9C6BC',lw=0.9,ls=(0,(3,3)))
ax.text(49.5,7.75,'물체가 보이는 주제',fontsize=11.5,color=MUTED,ha='right',va='center')
ax.text(49.5,2.98,'맥락이 필요한 주제',fontsize=11.5,color=MUTED,ha='right',va='center')
ax.set_yticks(y); ax.set_yticklabels(topics,fontsize=12,color=INK)
ax.tick_params(axis='x',labelsize=12,colors=INK,length=0); ax.tick_params(axis='y',length=0)
ax.set_xlim(-10,50); ax.set_ylim(-1,8.2)
ax.set_xlabel('주제별 기여도 (점)',fontsize=12,color=MUTED,labelpad=2)
ax.grid(axis='x',color='#ECEAE3',lw=0.8); ax.set_axisbelow(True)
for sp in ['top','right','left']: ax.spines[sp].set_visible(False)
ax.spines['bottom'].set_color('#C9C6BC')
h,l=ax.get_legend_handles_labels()
plt.tight_layout(pad=0.3,rect=(0,0,1,0.88))
fig.legend(h,l,frameon=False,fontsize=12,loc='upper left',bbox_to_anchor=(0.0,1.0),ncol=2,labelcolor=INK,handletextpad=0.2,columnspacing=1.2,borderaxespad=0.2)
plt.savefig('./dense_topics.png',facecolor=BG); plt.close()
