# Checks of the deflated pairs that the root step hands to `CTMRGDeflation`, included by the
# preconditioner tests: the pairs are orthogonal to the kept vectors, the kept values follow the
# columns of U (up to the normalization of the decomposed environment) and, for a dense
# decomposition, the deflated pairs are exact singular triplets (eigenpairs) of it.

using ImplicitDifferentiationPEPS: CTMRGDeflation, _resolve_preconditioner,
    _asymmetric_characteristic_root, _c4v_characteristic_root
using TensorOperations: DefaultAllocator
using PEPSKit: EnlargedCorner, half_infinite_environment, _next_coordinate, c4v_enlarge, scheduler_allocator, eachcoordinate

function check_halfinfinite_pairs(psi, env, alg; exact = true, rtol = 1.0e-6)
    preconditioner = _resolve_preconditioner(CTMRGDeflation(), alg)
    (; U, V, pairs) = _asymmetric_characteristic_root(env, psi, alg; preconditioner)
    network = InfiniteSquareNetwork(psi)
    ndeflated = 0
    for (i, co) in enumerate(eachcoordinate(env, 1:4))
        co′ = _next_coordinate(co, size(env)[2:3]...)
        H = half_infinite_environment(
            TensorMap(EnlargedCorner(network, env, co), DefaultAllocator()),
            TensorMap(EnlargedCorner(network, env, co′), DefaultAllocator()),
        )
        for (c, Ub) in blocks(U[i])
            p, Hb, Vb = pairs[i][c], block(H, c), block(V[i], c)
            σU = abs.(diag(Ub' * Hb * Vb'))
            scale = σU[1] / p.σ[1]
            @test σU ≈ scale .* p.σ rtol = rtol
            ndeflated += length(p.σd)
            isempty(p.σd) && continue
            @test norm(Ub' * p.Ad) < rtol
            @test norm(Vb * p.Bd) < rtol
            exact || continue
            @test Hb * p.Bd ≈ p.Ad * Diagonal(scale .* p.σd) rtol = rtol
            @test Hb' * p.Ad ≈ p.Bd * Diagonal(scale .* p.σd) rtol = rtol
        end
    end
    @test ndeflated > 0
    return nothing
end

function check_c4v_pairs(psi, env, alg; exact = true, rtol = 1.0e-6)
    preconditioner = _resolve_preconditioner(CTMRGDeflation(), alg)
    (; U, pairs) = _c4v_characteristic_root(env, psi, alg; preconditioner)
    Q = c4v_enlarge(InfiniteSquareNetwork(psi), env, alg.projector_alg, scheduler_allocator(psi))
    ndeflated = 0
    for (c, Ub) in blocks(U)
        p, Qb = pairs[c], block(Q, c)
        λU = real.(diag(Ub' * Qb * Ub))
        scale = λU[1] / p.λk[1]
        @test λU ≈ scale .* p.λk rtol = rtol
        ndeflated += length(p.λd)
        isempty(p.λd) && continue
        @test norm(Ub' * p.Wd) < rtol
        exact || continue
        @test Qb * p.Wd ≈ p.Wd * Diagonal(scale .* p.λd) rtol = rtol
    end
    @test ndeflated > 0
    return nothing
end
