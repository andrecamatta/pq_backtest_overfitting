# pq_backtest_overfitting

Pacote de apoio em Julia para o artigo **Pílulas de Quant** sobre _backtest overfitting_,
construído ao redor do paper de Bailey, Borwein, López de Prado e Zhu
("Pseudo-Mathematics and Financial Charlatanism", _Notices of the AMS_, vol. 61,
no. 5, pp. 458–471, 2014).

Implementa, em Julia 1.10+ e com dependências enxutas:

| Função | Conceito | Referência |
|---|---|---|
| `expected_max_sharpe(N; V)` | Teorema 1 — E[max] de N Sharpe ratios sob H₀ | BBLZ (2014) |
| `min_backtest_length(N; SR_target)` | Teorema 3.1 — MinBTL em anos | BBLZ (2014) |
| `probabilistic_sharpe(SR, T; ...)` | PSR com correção de skew/kurtosis | Bailey & López de Prado (2012, _Journal of Risk_) |
| `deflated_sharpe(SR, T, N; ...)` | DSR aplicado ao threshold inflado | Bailey & López de Prado (2014, _JPM_) |
| `pbo_cscv(M; S)` | PBO via Combinatorially Symmetric CV | Bailey, Borwein, López de Prado e Zhu (2017, _JCF_) |
| `simulate_max_sharpe(...)` | Validação Monte Carlo do Teorema 1 | — |

## Instalação

```julia
using Pkg
Pkg.activate(".")        # neste diretório
Pkg.instantiate()        # baixa Distributions, StatsBase, Combinatorics, DataFrames
```

## Reprodução das tabelas do artigo

```bash
julia --project=. examples/demo_artigo.jl
```

Produz:
1. Tabela com E[max SR] e MinBTL para N = 10, 50, 100, 500, 1.000, 10.000.
2. Validação Monte Carlo (2.000 simulações de matrizes 1.008 × N i.i.d. Normal).
3. PSR vs. DSR sobre o "vencedor" de uma realização com N = 1.000.
4. PBO via CSCV com S = 16 sub-amostras (12.870 combinações).

## Testes

```bash
julia --project=. test/runtests.jl
```

Cobre: anchors numéricos do paper original, monotonicidade do PSR em
skew/kurt, convergência Monte Carlo dentro de 5% do valor teórico, e PBO ≈ 0,5
sob retornos i.i.d. e PBO < 0,3 quando uma estratégia tem drift verdadeiro.

## Licença

MIT.
