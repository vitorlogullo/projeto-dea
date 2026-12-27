from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
P=Path(__file__).resolve().parents[2]/'results'/'Resultados_M_2D'
r=pd.read_csv(P/'Resultados.csv',sep=';',decimal=','); v=pd.read_csv(P/'Vertices.csv',sep=';',decimal=',')
x,y=v.Docentes.to_numpy(),v.Matematica.to_numpy(); lo=r.Output.min()-5; hi=r.Input.max()+.35
colors={'Teresina':'#2455bd','Curitiba':'#8b239b','Porto Alegre':'#c62828'}
for all_arrows in [False,True]:
 fig,ax=plt.subplots(figsize=(13,7.2),layout='constrained')
 ax.fill_between(np.r_[x,hi],lo,np.r_[y,y[-1]],color='#e9edf0',label='PPS (recorte)')
 ax.scatter(r.Input,r.Output,c='#92979e',s=30,zorder=3,label='DMUs observadas')
 ax.plot(x,y,'--',c='#13795b',lw=2.6,label='Fronteira forte')
 ax.plot([x[0],x[0]],[lo,y[0]],'--',c='#d97706',lw=2,label='Fronteira fraca')
 ax.plot([x[-1],hi],[y[-1],y[-1]],'--',c='#d97706',lw=2)
 ax.scatter(x,y,c='#13795b',s=55,zorder=6)
 for t in v.itertuples(): ax.annotate(t.Capital,(t.Docentes,t.Matematica),xytext=(0,15),textcoords='offset points',ha='center',color='#13795b')
 ax.text(x[0]-.04,(lo+y[0])/2,'F1',ha='right',color='#a65c00')
 for k in range(len(x)-1): ax.text((x[k]+x[k+1])/2,(y[k]+y[k+1])/2+1.2,f'F{k+2}',ha='center',color='#13795b')
 ax.text((x[-1]+hi)/2,y[-1]+1.2,'F4',ha='center',color='#a65c00')
 for t in sorted(r.itertuples(),key=lambda t:t.Capital in colors):
  if t.Pareto_observada or (not all_arrows and t.Capital not in colors): continue
  special=t.Capital in colors; c=colors.get(t.Capital,'#72777e'); alpha=1 if special else .42; lw=2.2 if special else .9; z=8 if special else 4
  a=(t.Input,t.Output); b=(t.Input_radial,t.Output_radial); d=(t.Alvo_input,t.Alvo_output)
  for start,end,ls in [(a,b,'-'),(b,d,'--')]:
   if np.linalg.norm(np.array(start)-end)>1e-7: ax.annotate('',xy=end,xytext=start,arrowprops=dict(arrowstyle='-|>',color=c,lw=lw,linestyle=ls,alpha=alpha,shrinkA=2,shrinkB=3),zorder=z)
  if t.Folga_input>1e-7: ax.scatter(*b,s=55 if special else 20,facecolors='white',edgecolors=c,alpha=alpha,zorder=z+1)
  ax.scatter(*d,marker='x',s=70 if special else 25,color=c,alpha=alpha,zorder=z+1)
  if special:
   ax.scatter(*a,s=65,c=c,zorder=10); ax.annotate(f'{t.Capital}\nE = {t.Eficiencia_pct:.2f}%'.replace('.',','),a,xytext=(9,-8),textcoords='offset points',color=c,fontsize=10,va='top')
 handles,labels=ax.get_legend_handles_labels(); handles += [Line2D([0],[0],color=c,lw=2,label=n) for n,c in colors.items()]+[Line2D([0],[0],color='#555',lw=1.5,label='Expansão radial'),Line2D([0],[0],color='#555',ls='--',label='Folga do input'),Line2D([0],[0],marker='o',mfc='white',mec='#555',ls='',label='Projeção intermediária'),Line2D([0],[0],marker='x',color='#555',ls='',label='Alvo final Pareto')]
 ax.legend(handles=handles,loc='upper left',bbox_to_anchor=(1.01,1),fontsize=10)
 ax.set(xlim=(r.Input.min()-.25,hi),ylim=(lo,y[-1]+5),xlabel='Docentes por 100 alunos',ylabel='Proficiência em Matemática',title='VRS clássico — '+('Projeções de todas as DMUs ineficientes' if all_arrows else 'Projeções de Teresina, Curitiba e Porto Alegre'))
 ax.grid(alpha=.15); fig.savefig(P/('Projecoes_todas.png' if all_arrows else 'Projecoes_tres.png'),dpi=220); plt.close(fig)
print(r.Pareto_observada.value_counts())
