# Problema da Clique Máxima

Trabalho prático de **Projeto e Análise de Algoritmos** — **Engenharia de Computação** (PUC Minas).
Estudo de um problema NP-Completo, com implementação de algoritmos exatos, heurísticas e algoritmo de aproximação, e comparação experimental.

- **Autores:** Pedro Henrique Rodrigues da Silva, Diogo Meireles Ribeiro, Pablo Marcelino Las Cazas
- **Professor:** Prof. Walisson Ferreira de Carvalho
- **Artigo:** [Acessar no Overleaf](https://www.overleaf.com/project/6b0f6ebcee503c77d82cf081/share#49be032ed2cc897da7bcaa2672c338f0b412f802a64dcaeb)

## Definição e Contextualização

Dado um grafo simples não direcionado $G = (V, E)$, uma **clique** é um subconjunto $C \subseteq V$ tal que
todo par de vértices distintos de $C$ é adjacente ($\{u, v\} \in E$). A **versão de decisão** (`CLIQUE`: dado $\langle G, k \rangle$,
existe clique em $G$ com $|C| \ge k$?) é um dos 21 problemas **NP-Completos** clássicos de Karp (1972), redutível a partir de `3-SAT`.
O **problema de otimização** correspondente (*Maximum Clique Problem* — determinar uma clique de cardinalidade máxima $\omega(G)$)
é **NP-Difícil** e inaproximável dentro de um fator $n^{1-\varepsilon}$, para todo $\varepsilon > 0$, a menos que $\text{P} = \text{NP}$ (Håstad, 1999; Zuckerman, 2007).
Pelo grafo complementar $\overline{G}$, vale a dualidade clássica $\omega(G) = \alpha(\overline{G}) = |V| - \tau(\overline{G})$ com Conjunto Independente Máximo e Cobertura Mínima por Vértices.

Na prática, a Clique Máxima modela problemas de **bioinformática e quimioinformática** (alinhamento tridimensional de estruturas proteicas e *docking* molecular),
**análise de redes sociais e financeiras** (detecção de comunidades densas e conluio), **teoria de códigos corretores de erros** (construção de códigos binários de distância mínima — origem das famílias `hamming` e `johnson` do benchmark DIMACS) e **visão computacional** (correspondência geométrica robusta).

## Algoritmos implementados

| Tipo | Função | Algoritmo | Complexidade (palavra de $w$ bits) | Referência principal |
|---|---|---|---|---|
| Exato | `brute_force` | Enumeração decrescente de subconjuntos | $\Omega(n^2/w)$ melhor; $\mathcal{O}(2^n \cdot n^2/w)$ pior | Garey & Johnson (1979) |
| Exato | `bron_kerbosch` | Enumeração de cliques maximais com pivô | $\mathcal{O}(3^{n/3})$ cliques maximais | Bron & Kerbosch (1973); Tomita, Tanaka & Takahashi (2006) |
| Exato | `carraghan_pardalos` | Branch and bound com limitante \|C\| + \|P\| | Exponencial | Carraghan & Pardalos (1990) |
| Exato | `mcq` | Branch and bound com limitante por coloração, bit-paralelo | Exponencial | Tomita & Seki (2003); San Segundo et al. (2011) |
| Heurística | `greedy` | Construtiva gulosa por grau residual | $\mathcal{O}(\omega \cdot n^2 / w)$ | Johnson (1974) |
| Metaheurística | `grasp` | GRASP com busca local (1,2)-swap | $\mathcal{O}(I \cdot \omega \cdot n^2 / w)$ | Feo, Resende & Smith (1994); Andrade, Resende & Werneck (2012) |
| Aproximação | `clique_removal` | Ramsey + remoção de conjuntos independentes | $\mathcal{O}(n^3 / w)$, razão $\mathcal{O}(n/\log^2 n)$ | Boppana & Halldórsson (1992) |

Cada função possui docstring com descrição, complexidade e referência bibliográfica completa.
Todas recebem um `Graph`, aceitam `time_limit` (segundos) e retornam um `CliqueResult` com a clique,
o tempo, o número de nós da árvore de busca e se a otimalidade foi provada.

## Estrutura

```
src/maxclique/
  graph.py         grafo com adjacência em bitset (inteiros Python)
  exact.py         algoritmos exatos
  heuristics.py    heurísticas e aproximação
  generators.py    G(n,p), clique plantada, Moon-Moser
  graphio.py       leitura/escrita DIMACS (.clq) e Matrix Market (.mtx), com validação
  benchmark.py     execução padronizada e validação das respostas
  experiments.py   definição e execução paralela dos experimentos
scripts/download_dimacs.py   baixa e converte as instâncias DIMACS
data/dimacs/                 instâncias DIMACS e ótimos conhecidos (ver seção abaixo)
tests/                       testes (networkx como oráculo independente)
notebooks/experimentos.ipynb análise, tabelas e gráficos
results/                     CSVs brutos, environment.json e figures/ (PDF e PNG para o relatório)
```

## Como executar

Linux/macOS:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .

# testes de corretude
.venv/bin/python -m pytest

# instâncias DIMACS (já incluídas em data/dimacs; o script só baixa as ausentes)
.venv/bin/python scripts/download_dimacs.py

# todos os experimentos (grava results/*.csv); --only seleciona experimentos específicos
.venv/bin/python -m maxclique.experiments --workers 10

# notebook (usa os CSVs de results/; RUN_EXPERIMENTS = True para refazer tudo)
.venv/bin/python -m ipykernel install --user --name maxclique
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/experimentos.ipynb
```

Windows (PowerShell): os mesmos comandos, trocando `python3` por `py` e `.venv/bin/` por `.venv\Scripts\`:

```powershell
py -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\pip install -e .
.venv\Scripts\python -m pytest
.venv\Scripts\python -m maxclique.experiments --workers 10
```

Uso direto:

```python
from maxclique import erdos_renyi, read_dimacs, mcq, grasp

g = read_dimacs("data/dimacs/brock200_4.clq")
r = mcq(g, time_limit=60)
print(r.size, r.optimal, r.time_s, r.clique)
```

## Instâncias DIMACS (`data/dimacs/`)

A pasta contém 29 grafos do benchmark do *Second DIMACS Implementation Challenge* (1992-1993), conjunto de
teste padrão da literatura de Clique Máxima (Johnson & Trick, 1996). Cada arquivo `.clq` está no formato DIMACS:
a linha `p edge <n> <m>` declara o número de vértices e arestas, e cada linha `e <u> <v>` descreve uma aresta
(vértices numerados a partir de 1). O arquivo `known_optima.csv` registra, para cada instância, a família e o
tamanho da clique máxima (ω) conhecido na literatura.

**Fonte.** Os grafos foram obtidos no Network Repository (Rossi & Ahmed, 2015), coleção `dimacs`
(<https://networkrepository.com>), distribuídos em formato Matrix Market e convertidos para `.clq` pelo script
`scripts/download_dimacs.py`. O número de arestas de cada grafo convertido coincide com o publicado no benchmark.
As instâncias p_hat300-1 e p_hat300-2 não estão disponíveis nesse repositório e foram substituídas por p_hat700-1.

**Motivação do uso.**

1. O ω de cada instância é conhecido, o que permite medir a qualidade das heurísticas (|C|/ω) mesmo onde nenhum
   algoritmo exato termina dentro do limite de tempo.
2. Validam as implementações exatas: o MCQ reproduziu o ω publicado em todas as instâncias que concluiu.
3. São as mesmas instâncias usadas nos artigos de referência (Tomita & Seki, 2003; San Segundo et al., 2011),
   o que torna os resultados comparáveis com a literatura.
4. Possuem estruturas diversas, algumas construídas para enganar heurísticas, complementando os grafos
   aleatórios G(n,p).

| Família | Origem | Característica |
|---|---|---|
| `brock` | Brockington & Culberson | clique máxima escondida entre vértices de grau baixo, contra heurísticas gulosas |
| `san`, `gen` | gerador de Sanchis | clique de tamanho conhecido embutida por construção |
| `C` | grafo aleatório G(n, 0,9) | aleatório denso |
| `p_hat` | Gendreau, Soriano & Salvail | aleatório com distribuição de graus mais dispersa que G(n,p) |
| `MANN` | Mannino | formulação de cobertura por sistemas triplos de Steiner, muito densa |
| `hamming`, `johnson` | teoria de códigos | estrutura algébrica |
| `keller` | conjectura de Keller | geometria (ladrilhamento por hipercubos) |
| `c-fat` | Berman & Pelc | diagnóstico de falhas; esparsos e fáceis |

Foram selecionadas instâncias de até 700 vértices, viáveis no orçamento de tempo em Python, combinando
casos fáceis e difíceis, todos com ω provado na literatura.

## Experimentos

| Id | Experimento | Massa de teste | Objetivo |
|---|---|---|---|
| E1 | `small` | $G(n, 0{,}5)$, $n \le 30$ | crescimento exponencial, inclusive força bruta |
| E2 | `scaling` | $G(n,p)$, $n \le 1000$, $p \in \{0{,}1..0{,}9\}$ | escalabilidade e maior $n$ resolvido |
| E3 | `density` | $n \in \{60, 150\}$, $p$ de 0,05 a 0,95 | efeito da densidade |
| E4 | `dimacs` | 29 instâncias DIMACS | comparação com ótimos da literatura |
| E5 | `grasp_alpha` | 8 instâncias DIMACS difíceis | sensibilidade ao α e ablação da busca local |
| E6 | `grasp_convergence` | idem | convergência por iteração |
| E7 | `planted` | $G(200, 1/2)$ + clique de tamanho $k$ | recuperação do ótimo pelas heurísticas |
| E8 | `moon_moser` | grafos de Moon-Moser | pior caso da enumeração ($3^{n/3}$ cliques maximais) |

Todas as instâncias aleatórias usam sementes fixas, de modo que os experimentos são reprodutíveis.
O tempo é medido com `time.perf_counter`, com coleta de lixo desativada (e uma coleta forçada antes) durante cada
execução. As execuções são distribuídas entre `--workers` processos de um `ProcessPoolExecutor`; cada execução é
sequencial (um núcleo), mas um mesmo processo executa várias delas em sequência. Os resultados em `results/` foram
obtidos em Linux, CPython 3.12, com 10 processos (ver `results/environment.json`); como os limites de tempo (30 s
e 60 s) dependem do hardware e da carga, os valores de "maior $n$ resolvido" e de instâncias concluídas podem
variar em outra máquina.

## Referências

- ANDRADE, D. V.; RESENDE, M. G. C.; WERNECK, R. F. Fast local search for the maximum independent set problem. *Journal of Heuristics*, 18(4):525-547, 2012.
- BERMAN, P.; PELC, A. Distributed probabilistic fault diagnosis for multiprocessor systems. In: *20th International Symposium on Fault-Tolerant Computing (FTCS-20)*, IEEE, 1990, p. 340-346.
- BROCKINGTON, M.; CULBERSON, J. C. Camouflaging independent sets in quasi-random graphs. In: JOHNSON, D. S.; TRICK, M. A. (Eds.). *Cliques, Coloring, and Satisfiability*. DIMACS Series, v. 26, AMS, 1996, p. 75-88.
- BOLLOBÁS, B.; ERDŐS, P. Cliques in random graphs. *Mathematical Proceedings of the Cambridge Philosophical Society*, 80(3):419-427, 1976.
- BOMZE, I. M.; BUDINICH, M.; PARDALOS, P. M.; PELILLO, M. The maximum clique problem. In: *Handbook of Combinatorial Optimization*, Springer, 1999.
- BOPPANA, R.; HALLDÓRSSON, M. M. Approximating maximum independent sets by excluding subgraphs. *BIT*, 32(2):180-196, 1992.
- BRON, C.; KERBOSCH, J. Algorithm 457: finding all cliques of an undirected graph. *Communications of the ACM*, 16(9):575-577, 1973.
- CARRAGHAN, R.; PARDALOS, P. M. An exact algorithm for the maximum clique problem. *Operations Research Letters*, 9(6):375-382, 1990.
- ERDŐS, P.; RÉNYI, A. On random graphs I. *Publicationes Mathematicae Debrecen*, 6:290-297, 1959.
- FEO, T. A.; RESENDE, M. G. C.; SMITH, S. H. A greedy randomized adaptive search procedure for maximum independent set. *Operations Research*, 42(5):860-878, 1994.
- GENDREAU, M.; SORIANO, P.; SALVAIL, L. Solving the maximum clique problem using a tabu search approach. *Annals of Operations Research*, 41:385-403, 1993.
- GAREY, M. R.; JOHNSON, D. S. *Computers and Intractability: A Guide to the Theory of NP-Completeness*. W. H. Freeman, 1979.
- HÅSTAD, J. Clique is hard to approximate within $n^{1-\varepsilon}$. *Acta Mathematica*, 182(1):105-142, 1999.
- JOHNSON, D. S. Approximation algorithms for combinatorial problems. *Journal of Computer and System Sciences*, 9(3):256-278, 1974.
- JOHNSON, D. S.; TRICK, M. A. (Eds.). *Cliques, Coloring, and Satisfiability: Second DIMACS Implementation Challenge*. AMS, 1996.
- KARP, R. M. Reducibility among combinatorial problems. In: *Complexity of Computer Computations*, Plenum, 1972, p. 85-103.
- KUČERA, L. Expected complexity of graph partitioning problems. *Discrete Applied Mathematics*, 57(2-3):193-212, 1995.
- MATULA, D. W. The largest clique size in a random graph. *Technical Report CS 7608*, Southern Methodist University, Dallas, 1976.
- MOON, J. W.; MOSER, L. On cliques in graphs. *Israel Journal of Mathematics*, 3:23-28, 1965.
- PARDALOS, P. M.; XUE, J. The maximum clique problem. *Journal of Global Optimization*, 4(3):301-328, 1994.
- ROSSI, R. A.; AHMED, N. K. The Network Data Repository with Interactive Graph Analytics and Visualization. *AAAI*, 2015.
- SANCHIS, L. A.; JAGOTA, A. Some experimental and theoretical results on test case generators for the maximum clique problem. *INFORMS Journal on Computing*, 8(2):87-102, 1996.
- SAN SEGUNDO, P.; RODRÍGUEZ-LOSADA, D.; JIMÉNEZ, A. An exact bit-parallel algorithm for the maximum clique problem. *Computers & Operations Research*, 38(2):571-581, 2011.
- TOMITA, E.; SEKI, T. An efficient branch-and-bound algorithm for finding a maximum clique. *DMTCS 2003*, LNCS 2731, p. 278-289, 2003.
- TOMITA, E.; TANAKA, A.; TAKAHASHI, H. The worst-case time complexity for generating all maximal cliques and computational experiments. *Theoretical Computer Science*, 363(1):28-42, 2006.
- ZUCKERMAN, D. Linear degree extractors and the inapproximability of max clique and chromatic number. *Theory of Computing*, 3:103-128, 2007.
