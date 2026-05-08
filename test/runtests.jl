using PqBacktestOverfitting
using Test
using Random
using Statistics: mean, std

@testset "PqBacktestOverfitting" begin

    @testset "expected_max_sharpe — valores anchor do paper" begin
        # Para V=1, o paper reporta valores assintoticamente próximos a √(2 ln N).
        for N in [10, 100, 1_000, 10_000]
            e_max = expected_max_sharpe(N; V=1.0)
            upper = sqrt(2 * log(N))
            @test 0 < e_max < upper * 1.05  # cota superior + 5% de folga
            @test e_max > 0.5 * upper       # próximo da cota
        end
    end

    @testset "min_backtest_length — valores anchor do paper (Figura 2)" begin
        # Anchors gráficos: N = 7 → ~2 anos para SR* = 1.
        @test 1.5 < min_backtest_length(7; SR_target=1.0) < 2.5
        # N = 45 → ~5 anos.
        @test 4.0 < min_backtest_length(45; SR_target=1.0) < 6.0
        # Limite assintótico 2 ln N para N grande.
        for N in [100, 1_000]
            btl = min_backtest_length(N; SR_target=1.0)
            @test btl < 2 * log(N)
        end
    end

    @testset "probabilistic_sharpe — limites" begin
        # SR_obs muito alto e amostra grande: PSR → 1.
        @test probabilistic_sharpe(2.0, 1_000) > 0.99
        # SR_obs igual ao alvo: PSR = 0.5 exatamente sob normalidade.
        @test probabilistic_sharpe(0.5, 1_000; SR_target=0.5) ≈ 0.5 atol=1e-8
        # Skewness negativa REDUZ PSR (mais incerteza).
        psr_normal = probabilistic_sharpe(1.0, 252; skew=0.0, kurt=3.0)
        psr_skewed = probabilistic_sharpe(1.0, 252; skew=-1.5, kurt=8.0)
        @test psr_skewed < psr_normal
    end

    @testset "deflated_sharpe — N grande encolhe DSR" begin
        T = 1_008
        sr_obs = 0.10  # SR diário observado
        dsr_small_N = deflated_sharpe(sr_obs, T, 10; V=0.001)
        dsr_large_N = deflated_sharpe(sr_obs, T, 10_000; V=0.001)
        @test dsr_small_N > dsr_large_N
    end

    @testset "Monte Carlo bate Teorema 1" begin
        Random.seed!(42)
        df = simulate_max_sharpe(N=[100], T=1_008, n_mc=500, σ=0.01)
        # Erro relativo MC vs. teórico < 5%.
        rel_err = abs(df.empirical_e_max[1] - df.theoretical_e_max[1]) / df.theoretical_e_max[1]
        @test rel_err < 0.05
    end

    @testset "PBO via CSCV — sob H₀ retornos i.i.d., PBO ≈ 0.5" begin
        Random.seed!(123)
        M = randn(504, 50) .* 0.01
        result = pbo_cscv(M; S=8)  # C(8,4) = 70 combinações
        @test 0.30 < result.pbo < 0.70
        @test result.n_combinations == 70
    end

    @testset "PBO via CSCV — uma estratégia genuinamente boa puxa PBO p/ baixo" begin
        Random.seed!(7)
        T, N = 1_008, 10
        M = randn(T, N) .* 0.01
        # Coluna 1: SR verdadeiro positivo bem acima do ruído (drift 0.003/dia).
        M[:, 1] .+= 0.003
        result = pbo_cscv(M; S=8)
        @test result.pbo < 0.10
    end

end
