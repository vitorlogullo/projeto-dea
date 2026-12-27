from pathlib import Path
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from docx import Document
from docx.shared import Cm, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
P=Path(__file__).resolve().parents[2] / 'results'
files=['Resultados_B1.xlsx','Resultados_B1_1.xlsx']; E=[]; A=[]; B=[]
for f in files:
 e=pd.read_excel(P/Path(f).stem/f,'Eficiência').set_index('Capital'); e.index=e.index.str.split(': ').str[-1]; E.append(e)
 a=pd.read_excel(P/Path(f).stem/f,'Fatores e ajustes').set_index('Capital'); a.index=a.index.str.split(': ').str[-1]; A.append(a)
 b=pd.read_excel(P/Path(f).stem/f,'Benchmarks'); b=b[(b.Avaliada!=b.Referência)&(b.Lambda>1e-6)]; B.append(b)
x,y=[e['ERGM (%)'] for e in E]; delta=y-x
m=pd.read_excel(P/'Resultados_M1'/'Resultados_M1.xlsx','Eficiência').set_index('Capital')['Eficiência %']; m.index=m.index.str.split(': ').str[-1]
assert (x<=m+1e-5).all(); assert (y<=x+1e-5).all()
plt.rcParams.update({'font.size':10,'figure.dpi':180})
def save(fig,n):
 fig.tight_layout(); fig.savefig(P/f'ERGM_fig{n}.png',bbox_inches='tight'); plt.close(fig)
fig,ax=plt.subplots(figsize=(6.8,3.4)); ax.boxplot([m,x,y],labels=['M1','B1','B1.1'],showmeans=True); ax.set_ylabel('Eficiência (%)'); ax.grid(axis='y',alpha=.25); save(fig,14)
fig,ax=plt.subplots(figsize=(5.8,4.4)); ax.scatter(x,y,s=25); ax.plot([34,101],[34,101],'--',color='gray',label='Igualdade (y = x)'); ax.set(xlabel='B1 (%)',ylabel='B1.1 (%)',xlim=(34,103),ylim=(34,103)); ax.set_aspect('equal'); ax.legend(loc='upper left');
for name in delta.nsmallest(3).index: ax.annotate(name,(x[name],y[name]),xytext=(-5,-12),textcoords='offset points',ha='right',fontsize=9)
ax.annotate('5 capitais sobrepostas',(100,100),xytext=(-8,-20),textcoords='offset points',ha='right',fontsize=9); save(fig,15)
cols=[c for c in A[0] if '(%)' in c]; labels=['Gasto','Docentes','Aprovação','Não abandono','Português','Matemática']; means=[a.reindex(columns=cols).mean() for a in A]
fig,ax=plt.subplots(figsize=(7,3.5)); t=np.arange(6); ax.bar(t-.18,means[0],.36,label='B1'); ax.bar(t+.18,means[1],.36,label='B1.1'); ax.set_xticks(t,labels,rotation=20); ax.set_ylabel('Ajuste médio (%)'); ax.legend(); ax.grid(axis='y',alpha=.2); save(fig,16)
fig,axs=plt.subplots(1,2,figsize=(7.4,3.5),sharey=True); residuals=[]
for ax,e,k in zip(axs,E,['B1','B1.1']):
 u=e.INSE; v=e['Ineficiência (%)']; fit=np.polyfit(u,v,1); pred=np.polyval(fit,u); r=u.corr(v); res=v-pred; residuals.append(res); ax.scatter(u,v,s=20); ax.plot([u.min(),u.max()],np.polyval(fit,[u.min(),u.max()])); ax.set_title(f'{k}: r = {r:.3f}; R² = {r*r:.3f}'); ax.set_xlabel('INSE');
 for name in res.abs().nlargest(3).index: ax.annotate(name,(u[name],v[name]),xytext=(3,5),textcoords='offset points',fontsize=8)
axs[0].set_ylabel('Ineficiência (%)'); save(fig,17)
d=Document(); sec=d.sections[0]; sec.page_height=Cm(29.7); sec.page_width=Cm(21); sec.top_margin=Cm(2.4); sec.bottom_margin=Cm(2.4); sec.left_margin=Cm(2.5); sec.right_margin=Cm(2.5)
style=d.styles['Normal']; style.font.name='Times New Roman'; style.font.size=Pt(12); style.paragraph_format.space_after=Pt(6); style.paragraph_format.line_spacing=1.15
for s in ['Heading 1','Heading 2']: d.styles[s].font.name='Times New Roman'; d.styles[s].font.size=Pt(12)
def p(t): d.add_paragraph(t).alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
def h(t): d.add_heading(t,2)
def note(t=''):
 q=d.add_paragraph('Nota: B1 = ERGM VRS não radial e não orientada, com os quatro outputs; B1.1 = mesma medida sem não abandono. '+t+' Fonte: elaboração própria, com base nos resultados DEA.'); q.paragraph_format.space_after=Pt(6); [setattr(r.font,'size',Pt(10)) for r in q.runs]
def tab(title,heads,rows,extra=''):
 d.add_paragraph(title).runs[0].bold=True; tb=d.add_table(rows=1,cols=len(heads)); tb.style='Table Grid'
 for c,v in zip(tb.rows[0].cells,heads): c.text=v
 for row in rows:
  for c,v in zip(tb.add_row().cells,row): c.text=str(v)
 for row in tb.rows:
  for c in row.cells:
   for q in c.paragraphs:
    q.paragraph_format.space_after=Pt(2); q.paragraph_format.line_spacing=1; [setattr(r.font,'size',Pt(10)) for r in q.runs]
 note(extra)
def fig(n,title,extra=''):
 d.add_paragraph(f'Figura {n} – {title}').runs[0].bold=True; d.add_picture(str(P/f'ERGM_fig{n}.png'),width=Cm(15.5)); d.paragraphs[-1].alignment=WD_ALIGN_PARAGRAPH.CENTER; note(extra)
def f(v): return f'{v:.2f}'.replace('.',',')
h('4.3. Resultados da medida ERGM não radial e não orientada')
p('A Enhanced Russell Graph Measure (ERGM) foi aplicada às 26 redes municipais sob tecnologia VRS, permitindo contrações individualizadas dos inputs e expansões individualizadas dos outputs. Foram examinadas duas configurações: B1, com gasto, docentes por 100 alunos, aprovação, não abandono e as duas proficiências; e B1.1, com a exclusão do não abandono. Os resultados são expressos em percentuais do índice, sem interpretar seu complemento como percentual de desperdício.')
h('4.3.1. Distribuição dos índices de eficiência')
tab('Tabela 11 – Estatísticas dos índices ERGM',['Indicador','B1','B1.1'],[(k,f(fn(x)),f(fn(y))) for k,fn in [('Média (%)',np.mean),('Mediana (%)',np.median),('Desvio-padrão (p.p.)',lambda z:z.std()),('Mínimo (%)',min),('Máximo (%)',max)]]+[('Plenamente eficientes',6,5),('Ineficientes',20,21)])
p('A média do índice B1 foi de 70,72%, inferior aos 95,24% do modelo VRS não radial orientado a outputs (M1). A diferença de 24,51 pontos percentuais decorre da comparação de medidas distintas: a ERGM incorpora explicitamente as contrações dos inputs ao índice. Para a mesma tecnologia e variáveis, a solução orientada a outputs é admissível na ERGM, cujo índice ótimo não supera o índice M1. Essa propriedade foi confirmada nas 26 observações. As seis unidades plenamente eficientes coincidem com as do M1.')
fig(14,'Distribuição dos índices de eficiência','M1 = VRS não radial orientado a outputs, com quatro outputs. O triângulo indica a média.')
h('4.3.2. Sensibilidade à retirada do não abandono')
p(f'A exclusão do não abandono reduziu a média em {f(-delta.mean())} pontos percentuais. Palmas deixou de integrar o conjunto plenamente eficiente, que passou a compreender Rio Branco, Manaus, Teresina, Goiânia e Curitiba. A alteração modifica simultaneamente as restrições e a composição do denominador da ERGM; portanto, não se atribui toda a diferença exclusivamente à restrição retirada.')
tab('Tabela 12 – Maiores reduções do índice ERGM',['Capital','B1 (%)','B1.1 (%)','Variação (p.p.)'],[(n,f(x[n]),f(y[n]),f(delta[n])) for n in delta.nsmallest(6).index])
fig(15,'Comparação dos índices ERGM','A diagonal tracejada representa igualdade, não regressão. Os cinco pontos eficientes coincidem em (100%, 100%).')
p('Todos os índices B1.1 ficaram abaixo ou iguais aos de B1 nesta base, dentro da tolerância numérica. Trata-se de um resultado empírico das configurações avaliadas, não de uma regra geral para a exclusão de outputs em medidas com médias de fatores.')
h('4.3.3. Ajustes dos inputs e outputs')
tab('Tabela 13 – Ajustes relativos médios dos alvos finais',['Indicador','B1 (%)','B1.1 (%)'],[(l,f(means[0][c]),'—' if pd.isna(means[1][c]) else f(means[1][c])) for l,c in zip(labels,cols)],'Médias das 26 DMUs, incluindo as eficientes. Gasto e docentes: contrações; demais indicadores: expansões. — = não modelado.')
fig(16,'Contrações e expansões médias','A ausência de barra B1.1 para não abandono indica exclusão da variável, não ajuste nulo.')
p('As maiores magnitudes médias correspondem às contrações de recursos. Em Porto Alegre, o modelo B1 apresenta índice de 36,88%, com Manaus como referência exclusiva. O alvo combina contração de 69,43% do gasto e 49,38% da intensidade docente com expansões de 6,96% na aprovação, 0,40% no não abandono, 14,82% em Português e 18,17% em Matemática. São ajustes matemáticos relativos à fronteira observada, não recomendações diretas de redução orçamentária ou de pessoal.')
h('4.3.4. Unidades de referência')
freq=[b.groupby('Referência').Avaliada.nunique() for b in B]; names=sorted(set(freq[0].index)|set(freq[1].index)); tab('Tabela 14 – Frequência das unidades de referência',['Capital','B1','B1.1'],[(n.split(': ')[-1],int(freq[0].get(n,0)),int(freq[1].get(n,0))) for n in names],'Número de DMUs distintas referenciadas, excluindo autorreferências e considerando λ > 10⁻⁶.')
p('Manaus aparece como referência para todas as unidades ineficientes em ambas as configurações (20 e 21, respectivamente), sendo referência exclusiva de 18 capitais em cada uma. A permanência dessa concentração após a retirada do não abandono indica que sua posição de referência não depende exclusivamente desse indicador. Manaus possui os menores valores dos dois inputs da base, característica relevante em uma medida que incorpora contrações. As frequências correspondem às soluções obtidas, não necessariamente a todas as soluções ótimas alternativas.')
h('4.3.5. Relação entre ineficiência e INSE')
tab('Tabela 15 – Associações entre INSE e ineficiência',['Modelo','Pearson','Spearman'],[(k,f(e.INSE.corr(e['Ineficiência (%)'])),f(e.INSE.corr(e['Ineficiência (%)'],method='spearman'))) for k,e in zip(['B1','B1.1'],E)])
fig(17,'INSE e ineficiência nos modelos ERGM','Retas de mínimos quadrados; r = Pearson. Identificam-se os três maiores resíduos absolutos em cada ajuste.')
p('Os coeficientes lineares são próximos de zero em ambas as configurações. Os coeficientes de Spearman são positivos e de pequena magnitude. A mudança em relação às associações negativas observadas nos modelos orientados mostra que o diagnóstico descritivo depende da medida adotada. A ausência de associação linear expressiva não demonstra independência nem ausência de influência socioeconômica. O INSE permanece uma variável contextual, sem ajuste da tecnologia.')
p('Os resultados desta subseção referem-se à otimização da ERGM. A aplicação do mesmo indicador aos alvos obtidos pelo modelo radial constitui um procedimento distinto, apresentado na subseção seguinte.')
d.save(P/'Secao_4_3_Resultados_ERGM.docx')
