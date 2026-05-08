"""
Resultado de uma execução de PBO via CSCV.
"""
struct CSCVResult
    pbo::Float64               # Probability of Backtest Overfitting
    n_combinations::Int        # nº de partições C(S, S/2) avaliadas
    logits::Vector{Float64}    # logit(rank OOS) por partição
    is_ranks::Vector{Int}      # rank IS do "vencedor" em cada partição
    oos_ranks::Vector{Int}     # rank OOS do "vencedor" em cada partição
end

"""
    pbo_cscv(M; S=16, periods_per_year=252)

Probability of Backtest Overfitting via Combinatorially Symmetric
Cross-Validation, Bailey, Borwein, López de Prado e Zhu (2017),
*Journal of Computational Finance* 20(4).

Argumentos
- `M::AbstractMatrix`: matriz T × N de retornos das N estratégias (cada coluna
  uma estratégia).
- `S::Integer=16`: número de sub-amostras disjuntas (deve ser par).
- `periods_per_year::Real=252`: anualização do Sharpe.

Algoritmo
1. Particiona as T linhas em S sub-matrizes disjuntas de tamanho ≈ T/S.
2. Para cada uma das C(S, S/2) escolhas de S/2 sub-matrizes (in-sample):
   a. n* = argmax do SR no grupo IS (J).
   b. ω_c = rank OOS de n* / (N + 1) ∈ (0, 1).
   c. logit_c = ln(ω_c / (1 − ω_c)).
3. PBO = #{c : logit_c ≤ 0} / C(S, S/2)
       = probabilidade do "vencedor" IS ficar abaixo da mediana OOS.
"""
function pbo_cscv(M::AbstractMatrix{<:Real};
                  S::Integer=16,
                  periods_per_year::Real=252)
    T, N = size(M)
    iseven(S) || throw(ArgumentError("S deve ser par (recebido $S)"))
    T ≥ S || throw(ArgumentError("T=$T < S=$S"))
    N ≥ 2 || throw(ArgumentError("N deve ser ≥ 2"))

    # Sub-amostras: índices das linhas em cada um dos S blocos consecutivos.
    block_size = div(T, S)
    blocks = [((s - 1) * block_size + 1):(s == S ? T : s * block_size) for s in 1:S]

    half = div(S, 2)
    combos = collect(combinations(1:S, half))
    n_combos = length(combos)
    logits = Vector{Float64}(undef, n_combos)
    is_ranks = Vector{Int}(undef, n_combos)
    oos_ranks = Vector{Int}(undef, n_combos)

    for (i, c) in enumerate(combos)
        is_idx = reduce(vcat, [collect(blocks[s]) for s in c])
        oos_idx = reduce(vcat, [collect(blocks[s]) for s in setdiff(1:S, c)])

        sr_is = [sharpe_ratio(view(M, is_idx, n); periods_per_year=periods_per_year)
                 for n in 1:N]
        sr_oos = [sharpe_ratio(view(M, oos_idx, n); periods_per_year=periods_per_year)
                  for n in 1:N]

        n_star = argmax(sr_is)
        # rank OOS do vencedor: 1 = pior, N = melhor.
        oos_rank_winner = sum(sr_oos .< sr_oos[n_star]) + 1

        ω = oos_rank_winner / (N + 1)
        # logit, clipado para evitar Inf nos extremos de ω.
        ω_clip = clamp(ω, 1e-9, 1 - 1e-9)
        logits[i] = log(ω_clip / (1 - ω_clip))
        is_ranks[i] = N  # vencedor IS é sempre rank N (top)
        oos_ranks[i] = oos_rank_winner
    end

    pbo = mean(logits .≤ 0)
    return CSCVResult(pbo, n_combos, logits, is_ranks, oos_ranks)
end
