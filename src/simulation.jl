"""
    simulate_max_sharpe(; N, T, n_mc, σ=0.01, periods_per_year=252,
                          rng=Random.default_rng())

Validação Monte Carlo do Teorema 1 de Bailey, Borwein, López de Prado e Zhu
(2014). Em cada uma das `n_mc` simulações:

1. Gera matriz T × N de retornos i.i.d. Normal(0, σ²).
2. Calcula SR anualizado de cada coluna (estratégia).
3. Registra o máximo dos N Sharpe ratios.

Retorna `DataFrame` com:
- `n_strategies`         — N usado
- `theoretical_e_max`    — predição do Teorema 1
- `empirical_e_max`      — média MC do max SR
- `empirical_q05_max`    — quantil 5% do max SR
- `empirical_q95_max`    — quantil 95% do max SR
- `min_btl_yrs_sr1`      — MinBTL em anos para SR_target = 1
"""
function simulate_max_sharpe(; N::Vector{<:Integer},
                              T::Integer,
                              n_mc::Integer,
                              σ::Real=0.01,
                              periods_per_year::Real=252,
                              rng::AbstractRNG=default_rng())
    rows = NamedTuple[]
    for n in N
        max_srs = Vector{Float64}(undef, n_mc)
        for k in 1:n_mc
            R = randn(rng, T, n) .* σ
            sr = [sharpe_ratio(view(R, :, j); periods_per_year=periods_per_year)
                  for j in 1:n]
            max_srs[k] = maximum(sr)
        end
        sort!(max_srs)
        empirical_mean = mean(max_srs)
        q05 = max_srs[max(1, round(Int, 0.05 * n_mc))]
        q95 = max_srs[min(n_mc, round(Int, 0.95 * n_mc))]
        # SR estimado tem variância aprox 1 quando padronizado por √(periods/T).
        # Aqui escalamos a teoria pela variância empírica do estimador.
        # Var(SR_anual) ≈ periods_per_year / T quando SR verdadeiro = 0.
        V_sr = periods_per_year / T
        theoretical = expected_max_sharpe(n; V=V_sr)
        push!(rows, (
            n_strategies = n,
            theoretical_e_max = theoretical,
            empirical_e_max = empirical_mean,
            empirical_q05_max = q05,
            empirical_q95_max = q95,
            min_btl_yrs_sr1 = min_backtest_length(n; SR_target=1.0),
        ))
    end
    return DataFrame(rows)
end
