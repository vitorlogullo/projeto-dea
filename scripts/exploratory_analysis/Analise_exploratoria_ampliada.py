from pathlib import Path
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from docx import Document
from docx.shared import Cm,Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
P=Path(__file__).resolve().parents[2]
raw=pd.read_excel(P/'data'/'Base de dados.xlsx',sheet_name='Anos Iniciais'); d=raw.iloc[:,[4,5,6,8,9,10,11]].copy(); d.columns=['Gasto','Docentes','Aprovação','Não abandono','Português','Matemática','INSE']; names=raw.iloc[:,0].str.split(': ').str[-1]; assert len(d)==26 and not d.isna().any().any()
labels=['Gasto (R$/aluno)','Docentes/100 alunos','Aprovação (%)','Não abandono (%)','Português (Saeb)','Matemática (Saeb)','INSE']; cols=list(d.columns); out=P/'results'/'exploratoria_ampliada';out.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':180})
fmt=lambda x,n=3:f'{x:.{n}f}'.replace('.',',')
D=Document(); body=D._element.body
for e in list(body):
 if e.tag!=qn('w:sectPr'):body.remove(e)
D.styles['Normal'].font.size=Pt(11)
D.styles['Normal'].paragraph_format.space_after=Pt(6)
def p(t):return D.add_paragraph(t)
def h(t):D.add_heading(t,level=3)
def table(title,headers,rows):
 p(title);t=D.add_table(rows=0,cols=len(headers));t.style='Table Grid'
 for i,row in enumerate([headers]+rows):
  cells=t.add_row().cells
  for c,v in zip(cells,row):
   c.text=str(v)
   for pp in c.paragraphs:
    pp.paragraph_format.space_after=Pt(2)
    for r in pp.runs:r.font.size=Pt(9);r.bold=i==0
  tr=t.rows[-1]._tr.get_or_add_trPr();tr.append(OxmlElement('w:cantSplit'))
 p('Fonte: elaboração própria, com base nos dados de 2023.')
def fig(path,caption):
 D.add_picture(str(path),width=Cm(14));D.paragraphs[-1].alignment=WD_ALIGN_PARAGRAPH.CENTER;p(caption);p('Fonte: elaboração própria, com base nos dados de 2023.')
def save(f,name):f.tight_layout();path=out/name;f.savefig(path,bbox_inches='tight');plt.close(f);return path
D.add_heading('4. Resultados',1);D.add_heading('4.1. Análise exploratória dos dados',2);h('4.1.1. Estatísticas descritivas')
p('A Tabela 1 apresenta as estatísticas das 26 redes municipais, com igual peso por unidade. O desvio-padrão é amostral. O coeficiente de variação (CV) é utilizado como diagnóstico numérico da dispersão.')
table('Tabela 1 – Estatísticas descritivas.', ['Variável','Mín.','Máx.','Média','Mediana','DP','CV (%)'],[[c,*[fmt(v,4 if c=='INSE' else 2) for v in [d[c].min(),d[c].max(),d[c].mean(),d[c].median(),d[c].std()]],'—' if c=='INSE' else fmt(100*d[c].std()/d[c].mean(),2)] for c in cols])
f,a=plt.subplots(figsize=(7,2.6));cv=100*d.iloc[:,:6].std()/d.iloc[:,:6].mean();a.barh(cv.index,cv,color='#376b91');a.invert_yaxis();a.set_xlabel('CV (%)');a.bar_label(a.containers[0],fmt='%.2f',padding=3);a.set_xlim(0,31);fig(save(f,'cv.png'),'Figura 4 – Coeficientes de variação dos indicadores.')
p('O gasto e a intensidade docente apresentam maior dispersão relativa. O não abandono concentra-se entre 98,6% e 100%, com cinco redes no teto. O CV das proficiências é apenas numérico, pois a origem da escala Saeb é convencional; não se apresenta CV para o INSE.')
D.add_page_break();h('4.1.2. Correlações de Pearson e Spearman')
for k,method in enumerate(['pearson','spearman'],2):
 m=d.corr(method=method);table(f'Tabela {k} – Matriz de {method.title()}.',['Variável','Gasto','Doc.','Aprov.','Não ab.','Port.','Mat.','INSE'],[[c,*[fmt(v) for v in m.loc[c]]] for c in cols])
f,axs=plt.subplots(1,2,figsize=(8,3.6));
for a,method in zip(axs,['pearson','spearman']):
 m=d.corr(method=method);im=a.imshow(m,vmin=-1,vmax=1,cmap='RdBu');a.set_xticks(range(7),['Gasto','Doc.','Aprov.','Não ab.','Port.','Mat.','INSE'],rotation=60,ha='right');a.set_yticks(range(7),cols if method=='pearson' else ['']*7);a.set_title(method.title());
 for i in range(7):
  for j in range(7):a.text(j,i,fmt(m.iloc[i,j],2),ha='center',va='center',fontsize=7,color='white' if abs(m.iloc[i,j])>.65 else 'black')
f.subplots_adjust(left=.17,right=.86,bottom=.23,wspace=.15);f.colorbar(im,cax=f.add_axes([.90,.25,.018,.55]));path=out/'matrizes.png';f.savefig(path,bbox_inches='tight');plt.close(f);fig(path,'Figura 5 – Mapas de calor das correlações de Pearson e Spearman.')
p('As associações entre as proficiências (0,960 e 0,959) e entre intensidade docente e INSE (0,691 e 0,684) são semelhantes nos dois coeficientes. Já as correlações negativas entre gasto e proficiências são menos intensas em Spearman. Essas diferenças motivam a inspeção das observações individuais, sem estabelecer causalidade.')

def panel(pairs,num,caption):
 f,axs=plt.subplots(2,2,figsize=(8,6.0)); descriptions=[]
 for a,(x,y) in zip(axs.flat,pairs):
  X=d[x].to_numpy();Y=d[y].to_numpy();b,c=np.polyfit(X,Y,1);res=Y-(b*X+c);idx=np.argsort(abs(res))[-3:][::-1];r=d[x].corr(d[y]);a.scatter(X,Y,s=23,color='#376b91');a.plot([X.min(),X.max()],b*np.array([X.min(),X.max()])+c,'--',color='#b05c36');a.set_xlabel(labels[cols.index(x)]);a.set_ylabel(labels[cols.index(y)]);a.set_title(f'r = {fmt(r)} | R² = {fmt(r*r)}',fontsize=10);a.margins(.13);a.grid(alpha=.15)
  for k,i in enumerate(idx):a.annotate(names.iloc[i],(X[i],Y[i]),xytext=(5,8 if k%2==0 else -12),textcoords='offset points',fontsize=7,ha='right' if X[i]>np.quantile(X,.75) else 'left',bbox=dict(fc='white',ec='none',alpha=.75,pad=.3))
  descriptions.append((x,y,[(names.iloc[i],res[i]) for i in idx]))
 fig(save(f,f'fig{num}.png'),f'Figura {num} – {caption}');return descriptions
D.add_page_break();h('4.1.3. Inspeção gráfica das associações')
p('Cada ponto representa uma capital. As retas tracejadas são ajustes por mínimos quadrados ordinários, com intercepto. Os três maiores resíduos verticais absolutos de cada ajuste são identificados nominalmente. Trata-se de um critério exploratório, não de um teste formal de valores atípicos; pontos de alta alavancagem podem não apresentar resíduos elevados.')
allres=panel([('Gasto','Docentes'),('Português','Matemática'),('Aprovação','Não abandono'),('Docentes','INSE')],6,'Relações entre recursos, aprendizagem, fluxo escolar e contexto socioeconômico.')
p('A forte associação entre as proficiências não elimina diferenças individuais entre as áreas avaliadas. A relação entre aprovação e não abandono evidencia a concentração junto ao teto, enquanto a relação entre gasto e docentes apresenta maior dispersão em torno da reta.')
D.add_page_break();allres+=panel([('Gasto','Português'),('Gasto','Matemática'),('Docentes','Português'),('Docentes','Matemática')],7,'Relações entre os recursos educacionais e as proficiências.')
p('Porto Alegre apresenta o maior gasto por aluno e proficiência em Matemática próxima ao mínimo observado; Manaus apresenta o menor gasto e proficiência acima da média. As associações bivariadas não controlam diferenças de contexto, composição, custos ou defasagens temporais.')
D.add_page_break();h('4.1.4. Associações com o contexto socioeconômico')
allres+=panel([('INSE','Gasto'),('INSE','Aprovação'),('INSE','Português'),('INSE','Matemática')],8,'Relações entre INSE, recursos e resultados educacionais.')
table('Tabela 4 – Correlações com o INSE.',['Indicador','Pearson','Spearman'],[[c,fmt(d[c].corr(d.INSE)),fmt(d[c].corr(d.INSE,method='spearman'))] for c in cols[:-1]])
p('O INSE permanece uma variável contextual, não incorporada à fronteira DEA. As associações não representam controle estatístico do contexto socioeconômico.')
D.add_page_break();h('4.1.5. Observações que se afastam das tendências')
table('Tabela 5 – Capitais com os três maiores resíduos absolutos por ajuste.',['Relação (x → y)','1º','2º','3º'],[[x+' → '+y,*[n+' ('+('+' if r>=0 else '')+fmt(r,2)+')' for n,r in rs]] for x,y,rs in allres])
p('Nota: resíduos expressos na unidade do eixo vertical; sinais positivos indicam valores acima da reta. As magnitudes não são diretamente comparáveis entre indicadores de escalas distintas. A seleção não implica exclusão de observações nem classificação de ineficiência.')
p('Os padrões identificados fornecem elementos para a comparação posterior das formulações DEA. Em particular, a concentração do não abandono junto ao teto e a associação entre as proficiências motivam a investigação da sensibilidade à composição dos outputs. As consequências dessas escolhas serão examinadas a partir dos resultados de otimização.')
D.save(out/'Secao_4_1_Resultados_ampliada.docx')
