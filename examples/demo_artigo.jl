# Reproduz a tabela e os números citados no artigo Pílulas de Quant
# "Pseudo-matemática e overfitting de backtest" (ao redor de Bailey, Borwein,
# López de Prado e Zhu, Notices of the AMS, 2014).
#
# Executar:
#   julia --project=. examples/demo_artigo.jl

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using PqBacktestOverfitting
using Random
using Printf
using Statistics: mean, std, var

println("=" ^ 78)
println("Tabela 1 — Predições do Teorema 1 e Teorema 3.1 (BBLZ 2014)")
println("=" ^ 78)
println()
@printf("%-8s %-22s %-26s\n",
        "N", "E[max SR] (V=1)", "MinBTL (anos, SR*=1)")
println("-" ^ 78)
for N in [10, 50, 100, 500, 1_000, 10_000]
    e_max = expected_max_sharpe(N; V=1.0)
    btl = min_backtest_length(N; SR_target=1.0)
    @printf("%-8d %-22.3f %-26.2f\n", N, e_max, btl)
end
println()

println("=" ^ 78)
println("Tabela 2 — Validação Monte Carlo (T = 1008 dias = 4 anos, σ = 1% diário)")
println("=" ^ 78)
println()

Random.seed!(20140501)  # data de publicação do paper original
df = simulate_max_sharpe(
    N = [10, 100, 1_000, 10_000],
    T = 1008,
    n_mc = 2_000,
    σ = 0.01,
)

@printf("%-6s %-18s %-18s %-18s %-18s\n",
        "N", "E[max] teórico", "E[max] empírico", "p05 empírico", "p95 empírico")
println("-" ^ 84)
for r in eachrow(df)
    @printf("%-6d %-18.3f %-18.3f %-18.3f %-18.3f\n",
            r.n_strategies,
            r.theoretical_e_max,
            r.empirical_e_max,
            r.empirical_q05_max,
            r.empirical_q95_max)
end
println()

println("=" ^ 78)
println("Tabela 3 — DSR e PSR sobre o vencedor de uma realização (T = 1008, N = 1000)")
println("=" ^ 78)
println()

Random.seed!(20140501)
T, N = 1008, 1_000
σ = 0.01
R = randn(T, N) .* σ
sr_per_strategy = [sharpe_ratio(view(R, :, j); periods_per_year=252) for j in 1:N]
n_star = argmax(sr_per_strategy)
sr_winner_annual = sr_per_strategy[n_star]
# para PSR/DSR usamos SR observado e T em UNIDADES CONSISTENTES.
# Aqui rodamos no SR diário (não anualizado) com T = 1008 dias.
sr_winner_daily = mean(R[:, n_star]) / std(R[:, n_star])
psr_value = probabilistic_sharpe(sr_winner_daily, T; SR_target=0.0)

V_sr_daily = var(sr_per_strategy) / 252  # converter variância anual → diária
dsr_value = deflated_sharpe(sr_winner_daily, T, N; V=V_sr_daily)

@printf("Sharpe ratio in-sample do vencedor (anualizado): %.3f\n", sr_winner_annual)
@printf("PSR(0)  = %.4f  → probabilidade de SR > 0 (ignora seleção)\n", psr_value)
@printf("DSR     = %.4f  → probabilidade de SR > E[max | N=%d]\n", dsr_value, N)
println()

println("=" ^ 78)
println("Tabela 4 — PBO via CSCV (T = 1008, N = 100, S = 16 sub-amostras)")
println("=" ^ 78)
println()

Random.seed!(20140501)
T_cscv, N_cscv = 1008, 100
M = randn(T_cscv, N_cscv) .* 0.01
result = pbo_cscv(M; S=16, periods_per_year=252)

@printf("Combinações C(16, 8) avaliadas: %d\n", result.n_combinations)
@printf("PBO estimado (sob H₀ retornos i.i.d.): %.3f\n", result.pbo)
println("Esperado teoricamente sob H₀: ≈ 0.5 (vencedor IS é aleatório OOS)")
