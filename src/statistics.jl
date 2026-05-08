"""
    sharpe_ratio(returns; periods_per_year=252)

Sharpe ratio anualizado de uma série de retornos.
"""
function sharpe_ratio(returns::AbstractVector{<:Real}; periods_per_year::Real=252)
    μ = mean(returns)
    σ = std(returns)
    σ == 0 && return zero(μ)
    return (μ / σ) * sqrt(periods_per_year)
end

"""
    expected_max_sharpe(N; V=1.0)

Valor esperado do máximo de N Sharpe ratios independentes sob H₀ (SR verdadeiro = 0),
conforme Teorema 1 (Proposição 2.1) de Bailey, Borwein, López de Prado e Zhu (2014):

    E[max SR_n] ≈ √V · [(1−γ)·Φ⁻¹(1 − 1/N) + γ·Φ⁻¹(1 − 1/(N·e))]

onde γ ≈ 0,5772 é a constante de Euler-Mascheroni e V é a variância cross-section
dos SRs estimados (default 1, equivalente a SR padronizados).
"""
function expected_max_sharpe(N::Integer; V::Real=1.0)
    N < 2 && throw(ArgumentError("N deve ser ≥ 2 (recebido $N)"))
    g = γ_EULER
    Φinv = q -> quantile(Normal(), q)
    term1 = (1 - g) * Φinv(1 - 1 / N)
    term2 = g * Φinv(1 - 1 / (N * MathConstants.e))
    return sqrt(V) * (term1 + term2)
end

"""
    min_backtest_length(N; SR_target=1.0, periods_per_year=252)

Mínimo backtest length (em ANOS) necessário para que o SR esperado do
"vencedor" entre N tentativas independentes não exceda SR_target. Teorema 3.1
de Bailey, Borwein, López de Prado e Zhu (2014):

    MinBTL ≤ [E[max_N] / SR_target]² (anos)

usando E[max_N] da função `expected_max_sharpe(N)` (com V = 1, ou seja, SRs
padronizados anualmente; o resultado já vem em anos de calendário).

Retorna o limite superior em anos.
"""
function min_backtest_length(N::Integer; SR_target::Real=1.0)
    SR_target ≤ 0 && throw(ArgumentError("SR_target deve ser positivo"))
    e_max = expected_max_sharpe(N; V=1.0)
    return (e_max / SR_target)^2
end

"""
    probabilistic_sharpe(SR_obs, T; SR_target=0.0, skew=0.0, kurt=3.0)

Probabilistic Sharpe Ratio (Bailey & López de Prado 2012, *Journal of Risk*).

Estima a probabilidade de que o SR verdadeiro exceda `SR_target`, dado o SR
observado `SR_obs` em T amostras, com skewness `skew` e kurtosis `kurt`
(não-excesso; 3 sob normalidade).

Aceita SR e SR_target em mesma frequência (ambos diários OU ambos anualizados,
desde que T esteja na frequência consistente).
"""
function probabilistic_sharpe(SR_obs::Real, T::Integer;
                              SR_target::Real=0.0,
                              skew::Real=0.0,
                              kurt::Real=3.0)
    T < 2 && throw(ArgumentError("T deve ser ≥ 2"))
    denom = sqrt(1 - skew * SR_obs + ((kurt - 1) / 4) * SR_obs^2)
    z = (SR_obs - SR_target) * sqrt(T - 1) / denom
    return cdf(Normal(), z)
end

"""
    deflated_sharpe(SR_obs, T, N; V=1.0, skew=0.0, kurt=3.0)

Deflated Sharpe Ratio (Bailey & López de Prado 2014, *Journal of Portfolio
Management*). Aplica `probabilistic_sharpe` ao threshold deflacionado pelo
Teorema da Falsa Estratégia:

    SR₀ = √V · E[max_N]
    DSR = PSR(SR_obs; SR_target = SR₀, ...)

`V` é a variância cross-section dos SR estimados nas N tentativas (default 1).
SR_obs e SR₀ devem estar na MESMA frequência (consistente com T).
"""
function deflated_sharpe(SR_obs::Real, T::Integer, N::Integer;
                         V::Real=1.0,
                         skew::Real=0.0,
                         kurt::Real=3.0)
    SR_zero = expected_max_sharpe(N; V=V)
    return probabilistic_sharpe(SR_obs, T;
                                SR_target=SR_zero,
                                skew=skew,
                                kurt=kurt)
end
