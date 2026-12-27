from pathlib import Path
import numpy as np
import pandas as pd
import gurobipy as gp
from gurobipy import GRB
import matplotlib.pyplot as plt

PASTA = Path(__file__).resolve().parents[2]
SAIDA = PASTA / 'results' / 'Resultados_B1'
SAIDA.mkdir(exist_ok=True)
base = pd.read_excel(PASTA / 'data' / 'Base de dados.xlsx', sheet_name='Anos Iniciais')
inputs = ['Gasto', 'Docentes_100']
outputs = ['Aprovacao', 'Nao_abandono', 'Portugues', 'Matematica']
variaveis = inputs + outputs
dados = base.iloc[:, [0,4,5,6,8,9,10,11]].copy()
dados.columns = ['Capital'] + variaveis + ['INSE']
for c in variaveis + ['INSE']:
    dados[c] = pd.to_numeric(dados[c], errors='raise')
assert len(dados)==26 and dados.Capital.is_unique
X = dados[inputs].to_numpy(float)
Y = dados[outputs].to_numpy(float)
assert np.isfinite(X).all() and np.isfinite(Y).all() and (X>0).all() and (Y>0).all()
n,m = X.shape
s = Y.shape[1]
TOL = 1e-6
res, metas, refs, fatores = [], [], [], []
for o in range(n):
    # Normalizacao por DMU: melhora a estabilidade numerica.
    a, b = X/X[o], Y/Y[o]
    with gp.Model(f'B1_{o}') as model:
        model.Params.OutputFlag = 0
        model.Params.FeasibilityTol = 1e-9
        model.Params.OptimalityTol = 1e-9
        t = model.addVar(lb=1/b.mean(axis=1).max(), ub=1, name='t')
        mu = model.addMVar(n, lb=0, name='mu')
        z = model.addMVar(m, lb=0, name='z')
        w = model.addMVar(s, lb=0, name='w')
        model.addConstr(mu.sum()==t)
        model.addConstr(a.T @ mu == z)
        model.addConstr(b.T @ mu == w)
        for i in range(m): model.addConstr(z[i]<=t)
        for r in range(s): model.addConstr(w[r]>=t)
        model.addConstr(w.sum()==s)
        model.setObjective(z.sum()/m, GRB.MINIMIZE)
        model.optimize()
        if model.Status != GRB.OPTIMAL:
            raise RuntimeError(f'{dados.Capital.iloc[o]}: status {model.Status}')
        lam = mu.X/t.X
        xt, yt = lam @ X, lam @ Y
        theta, phi = xt/X[o], yt/Y[o]
        rho = theta.mean()/phi.mean()
        assert np.isclose(rho,model.ObjVal,atol=TOL)
        assert np.isclose(lam.sum(),1,atol=TOL)
        assert (theta<=1+TOL).all() and (phi>=1-TOL).all()
    nome = dados.Capital.iloc[o]
    res.append({'Capital':nome,'ERGM':rho,'ERGM (%)':100*rho,'Ineficiência (%)':100*(1-rho),'Classificação':'Plenamente eficiente' if abs(1-rho)<=TOL else 'Ineficiente','INSE':dados.INSE.iloc[o]})
    metas.append(dict(Capital=nome, **dict(zip(variaveis,np.r_[xt,yt]))))
    fatores.append(dict(Capital=nome, **dict(zip(['Theta '+c for c in inputs]+['Phi '+c for c in outputs],np.r_[theta,phi])), **dict(zip(['Contração (%) '+c for c in inputs]+['Expansão (%) '+c for c in outputs],100*np.r_[1-theta,phi-1]))))
    for j in range(n):
        if lam[j]>TOL: refs.append({'Avaliada':nome,'Referência':dados.Capital.iloc[j],'Lambda':lam[j]})
R,M,F,L = map(pd.DataFrame,(res,metas,fatores,refs))
resumo = pd.DataFrame({'Indicador':['DMUs','Eficiência média (%)','Mínimo (%)','Desvio padrão (p.p.)','Plenamente eficientes','Pearson INSE x ineficiência','Spearman INSE x ineficiência'], 'Valor':[n,R['ERGM (%)'].mean(),R['ERGM (%)'].min(),R['ERGM (%)'].std(),(R['Classificação']=='Plenamente eficiente').sum(),R.INSE.corr(R['Ineficiência (%)']),R.INSE.corr(R['Ineficiência (%)'],method='spearman')]})
with pd.ExcelWriter(SAIDA/'Resultados_B1.xlsx',engine='openpyxl') as writer:
    for nome, tabela in [('Dados',dados),('Eficiência',R),('Metas',M),('Fatores e ajustes',F),('Benchmarks',L),('Resumo',resumo)]:
        tabela.to_excel(writer,sheet_name=nome,index=False)

# Envoltoria superior concava VRS da tecnologia reduzida a duas variaveis.
def fronteira(x,y):
    h=[]
    for j in sorted(range(len(x)),key=lambda j:(x[j],-y[j])):
        if h and (x[j]==x[h[-1]] or y[j]<=y[h[-1]]): continue
        while len(h)>=2:
            a,b=h[-2:]
            if (y[j]-y[b])*(x[b]-x[a]) >= (y[b]-y[a])*(x[j]-x[b]): h.pop()
            else: break
        h.append(j)
    return x[h],y[h]

rotulos={'Gasto':'Gasto por aluno (R$)','Docentes_100':'Docentes por 100 alunos','Aprovacao':'Aprovação (%)','Nao_abandono':'Não abandono (%)','Portugues':'Proficiência em Português','Matematica':'Proficiência em Matemática'}
selecionadas=['Teresina','Curitiba','Porto Alegre']
for i,ci in enumerate(inputs):
    for r,cr in enumerate(outputs):
        x,y=X[:,i],Y[:,r]
        xf,yf=fronteira(x,y)
        fig,ax=plt.subplots(figsize=(10,6))
        ax.scatter(x,y,color='gray',alpha=.65,label='DMUs observadas')
        ax.scatter(M[ci],M[cr],marker='x',color='black',alpha=.65,label='Alvos ERGM 6D')
        ax.plot(xf,yf,'o-',color='green',label='Fronteira forte reduzida (2D)')
        xmin,xmax=ax.get_xlim(); ymin,ymax=ax.get_ylim()
        ax.plot([xf[0],xf[0]],[ymin,yf[0]],'--',color='darkorange',label='Fronteira fraca reduzida')
        ax.plot([xf[-1],xmax],[yf[-1],yf[-1]],'--',color='darkorange')
        for nome,cor in zip(selecionadas,['blue','purple','red']):
            ids=[j for j in range(n) if nome in str(dados.Capital.iloc[j])]
            if not ids: continue
            j=ids[0]; tx,ty=M[ci].iloc[j],M[cr].iloc[j]
            ax.annotate('',xy=(tx,ty),xytext=(x[j],y[j]),arrowprops=dict(arrowstyle='->',color=cor,lw=1.8))
            ax.scatter(x[j],y[j],color=cor,label=nome)
        ax.set(xlim=(xmin,xmax),ylim=(ymin,ymax),xlabel=rotulos[ci],ylabel=rotulos[cr],title='B1 — Projeção dos alvos 6D e fronteira reduzida 2D')
        ax.grid(alpha=.2); ax.legend(fontsize=8); fig.tight_layout()
        fig.savefig(SAIDA/f'Fronteira_{ci}_{cr}.png',dpi=200); plt.close(fig)

ordem=R.sort_values('ERGM (%)')
fig,ax=plt.subplots(figsize=(10,9)); ax.barh(ordem.Capital,ordem['ERGM (%)']); ax.set(xlim=(0,102),xlabel='ERGM (%)',title='B1 — Eficiência das capitais'); fig.tight_layout(); fig.savefig(SAIDA/'Eficiencia.png',dpi=200); plt.close(fig)
fig,ax=plt.subplots(figsize=(8,5)); ax.scatter(R.INSE,R['Ineficiência (%)']); ax.set(xlabel='INSE',ylabel='Ineficiência (%)',title='B1 — INSE e ineficiência'); fig.tight_layout(); fig.savefig(SAIDA/'INSE.png',dpi=200); plt.close(fig)
cols=['Contração (%) '+c for c in inputs]+['Expansão (%) '+c for c in outputs]
fig,ax=plt.subplots(figsize=(11,10)); im=ax.imshow(F[cols].to_numpy(),aspect='auto',cmap='viridis'); ax.set_xticks(range(len(cols)),cols,rotation=35,ha='right'); ax.set_yticks(range(n),dados.Capital); fig.colorbar(im,ax=ax,label='Ajuste relativo (%)'); ax.set_title('B1 — Perfil de ajustes por variável'); fig.tight_layout(); fig.savefig(SAIDA/'Ajustes.png',dpi=200); plt.close(fig)
print(R.to_string(index=False)); print(resumo.to_string(index=False)); print('Arquivos salvos em:',SAIDA)
