# Projeto DEA

Análise Envoltória de Dados (DEA) aplicada a indicadores de gastos, docentes, fluxo escolar, aprendizagem e nível socioeconômico nos anos iniciais do ensino fundamental. A análise exploratória usa dados de 2023 de 26 capitais brasileiras.

## Estrutura

| Pasta | Conteúdo |
| --- | --- |
| [data](data/) | Planilha de entrada. Os modelos leem a aba `Anos Iniciais`. |
| [scripts/exploratory_analysis](scripts/exploratory_analysis/) | Estatísticas descritivas, gráficos e relatório exploratório. |
| [scripts/oriented_models](scripts/oriented_models/) | Modelos DEA radiais e não radiais. |
| [scripts/ergm_models](scripts/ergm_models/) | Modelos ERGM. |
| [scripts/results_analysis](scripts/results_analysis/) | Comparação dos resultados dos modelos. |
| [scripts/geometric_analysis](scripts/geometric_analysis/) | Faces da fronteira e visualização de projeções. |
| [scripts/validation](scripts/validation/) | Rotinas de validação dos modelos. |
| [results](results/) | Planilhas de resultados dos modelos M0, M1, M1.1, M2, M3, M3-R, B1, B1.1 e B2. |

## Instalação e execução

Na raiz do repositório, crie um ambiente virtual e instale as dependências. No PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/oriented_models/M0_BCC_radial.py
```

Os modelos que importam `gurobipy` precisam de uma instalação do Gurobi com uma licença que comporte a dimensão dos modelos. Os modelos escrevem em `results/` e podem atualizar as planilhas incluídas no repositório. As rotinas de validação e comparação usam as planilhas desse diretório como entrada. Para regenerar a comparação opcional do M3-R, execute o M3 primeiro.

O script `M_2D_Grafico_conjunto.py` lê `Resultados.csv` e `Vertices.csv` em `results/Resultados_M_2D/`.

## Scripts a adicionar

- Análise exploratória · `Analise_exploratoria_tendencias.py`
- Modelos ERGM · `B1_1_ERGM_corrigido.py` e `B2_VRS_NA_corrigido.py`
- Análise comparativa · `Analise_resultados_M.py` e `Analise_resultados_B2.py`
- Análise geométrica · `M1_2_Geometria.py`, `M_2D_VRS.py`, `M_2D_Alvos_finais.py` e `M_3D_Graficos_corrigidos.py`

## Licença

O código é distribuído sob a licença [MIT](LICENSE). A licença do código não se estende à planilha de dados.
