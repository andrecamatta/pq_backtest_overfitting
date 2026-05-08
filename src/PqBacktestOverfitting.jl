"""
    PqBacktestOverfitting

Pacote de apoio do artigo Pílulas de Quant sobre backtest overfitting,
ao redor de Bailey, Borwein, López de Prado e Zhu (2014).

Implementa:
- `expected_max_sharpe`        — Teorema 1 do paper original
- `min_backtest_length`        — Teorema 3.1 (MinBTL)
- `probabilistic_sharpe`       — Bailey & López de Prado (2012, Journal of Risk)
- `deflated_sharpe`            — Bailey & López de Prado (2014, JPM)
- `pbo_cscv`                   — Bailey, Borwein, López de Prado, Zhu (2017, JCF)
- `simulate_max_sharpe`        — validação Monte Carlo do Teorema 1
"""
module PqBacktestOverfitting

using Combinatorics: combinations
using DataFrames
using Distributions: Normal, cdf, quantile
using Random: AbstractRNG, default_rng
using Statistics: mean, std, var
using StatsBase: skewness, kurtosis

const γ_EULER = Base.MathConstants.eulergamma  # ≈ 0.5772156649

export expected_max_sharpe, min_backtest_length,
       probabilistic_sharpe, deflated_sharpe, sharpe_ratio,
       pbo_cscv, CSCVResult,
       simulate_max_sharpe

include("statistics.jl")
include("cscv.jl")
include("simulation.jl")

end # module
