"""
Testing PEPSKit's hand-written pullbacks of the CTMRG characteristic equations, with the
partition-function methods and the implicit C4v null space of this package, against automatic
differentiation of this package's characteristic equations.
"""

using Test
using Random
using LinearAlgebra
using MPSKit
using PEPSKit
using TensorKit
using Zygote
using ImplicitDifferentiationPEPS
using ImplicitDifferentiationPEPS: c4v_characteristic_pullbacks, halfinfinite_characteristic_pullbacks,
    generate_symmetric_characteristic_equation, generate_asymmetric_characteristic_equation,
    _c4v_characteristic_root, _asymmetric_characteristic_root

using PEPSKit: peps_normalize

include(joinpath(@__DIR__, "models.jl"))

sd = 20261022

boundary_tol = 1.0e-12
vjp_tol = 1.0e-10
residual_tol = 1.0e-9

# random cotangents with the spaces of the characteristic equations
randlike(x::AbstractTensorMap) = randn(scalartype(x), space(x))
randlike(x::AbstractArray) = map(randlike, x)

# distances and norms of (arrays of) tensors, `nothing` for a zero cotangent
_norm(x::AbstractTensorMap) = norm(x)
_norm(x::AbstractArray) = sqrt(sum(y -> _norm(y)^2, x))
_dist(a::AbstractTensorMap, b::AbstractTensorMap) = norm(a - b)
_dist(a::AbstractArray, b::AbstractArray) = sqrt(sum(((x, y),) -> _dist(x, y)^2, zip(a, b)))
_dist(a, ::Nothing) = _norm(a)
_reldist(a, b) = _dist(a, b) / _norm(a)

# the unit cell of a state cotangent
_cells(x) = x.A

function compare(hand_F, F0, hand_env, ad_env, hand_state, ad_state)
    @testset "residuals at the root" begin
        for (r, f) in zip(hand_F, F0)
            @test _dist(r, f) < residual_tol
        end
    end
    @testset "environment VJP" begin
        for (h, a) in zip(hand_env, ad_env)
            @test _reldist(h, a) < vjp_tol
        end
    end
    @testset "state VJP" begin
        @test _reldist(_cells(hand_state), _cells(ad_state)) < vjp_tol
    end
    return nothing
end

function check_c4v(state, env, alg)
    (; C, E, U) = _c4v_characteristic_root(env, state, alg)
    network = InfiniteSquareNetwork(state)
    F_hand, hand_env, hand_state = c4v_characteristic_pullbacks(
        network, C, E, U, PEPSKit.scheduler_allocator(state); alg.projector_alg
    )
    F = generate_symmetric_characteristic_equation(C, E, U; projector_alg = alg.projector_alg)
    u = zerovector(U)
    F0, pb_env = Zygote.pullback((C′, E′, u′) -> F(network, C′, E′, u′), C, E, u)
    _, pb_full = Zygote.pullback((A, C′, E′, u′) -> F(InfiniteSquareNetwork(A), C′, E′, u′), state, C, E, u)
    ΔF = randlike.(F0)
    return compare(F_hand, F0, hand_env(ΔF), pb_env(ΔF), hand_state(ΔF), pb_full(ΔF)[1])
end

function check_halfinf(state, env, alg)
    (; C̃, Ẽ, s, U, V, is) = _asymmetric_characteristic_root(env, state, alg)
    network = InfiniteSquareNetwork(state)
    F_hand, hand_env, hand_state = halfinfinite_characteristic_pullbacks(
        network, C̃, Ẽ, s, U, V, is, PEPSKit.scheduler_allocator(state)
    )
    F = generate_asymmetric_characteristic_equation(is, U, V)
    u, v = zerovector.(U), zerovector.(V)
    F0, pb_env = Zygote.pullback(
        (C′, E′, u′, s′, v′) -> F(network, C′, E′, u′, s′, v′), C̃, Ẽ, u, s, v
    )
    _, pb_full = Zygote.pullback(
        (A, C′, E′, u′, s′, v′) -> F(InfiniteSquareNetwork(A), C′, E′, u′, s′, v′), state, C̃, Ẽ, u, s, v
    )
    ΔF = randlike.(F0)
    return compare(F_hand, F0, hand_env(ΔF), pb_env(ΔF), hand_state(ΔF), pb_full(ΔF)[1])
end

@testset "C4v CTMRG with $projector_alg, PEPS" for projector_alg in (:C4vEighProjector, :C4vQRProjector)
    Random.seed!(sd)
    psi = peps_normalize(symmetrize!(InfinitePEPS(randn, ComplexF64, ℂ^2, ℂ^3, ℂ^3), RotateReflect()))
    alg = C4vCTMRG(; tol = boundary_tol, maxiter = 2000, verbosity = 1, projector_alg)
    env, = leading_boundary(initialize_random_c4v_env(psi, ℂ^16), psi, alg)
    check_c4v(psi, env, alg)
end

@testset "C4v CTMRG, classical Ising partition function" begin
    Random.seed!(sd)
    O, = classical_ising(; beta = 0.85 * log(1 + sqrt(2)) / 2)
    Z = InfinitePartitionFunction(O)
    alg = C4vCTMRG(; tol = boundary_tol, maxiter = 2000, verbosity = 1)
    env, = leading_boundary(initialize_random_c4v_env(randn, ComplexF64, Z, ℂ^16), Z, alg)
    check_c4v(Z, env, alg)
end

@testset "Half-infinite SimultaneousCTMRG, 2x2 PEPS" begin
    Random.seed!(sd)
    psi = peps_normalize(InfinitePEPS(randn, ComplexF64, fill(ℂ^2, 2, 2), fill(ℂ^2, 2, 2)))
    alg = SimultaneousCTMRG(; tol = boundary_tol, maxiter = 1000, verbosity = 1)
    env, = leading_boundary(CTMRGEnv(randn, ComplexF64, psi, ℂ^12), psi, alg)
    check_halfinf(psi, env, alg)
end

@testset "Half-infinite SimultaneousCTMRG, fermionic 2x2 PEPS" begin
    Random.seed!(sd)
    lattice = InfiniteSquare(2, 2)
    S = fℤ₂ ⊠ U1Irrep
    H = MPSKit.add_physical_charge(
        hubbard_model(ComplexF64, U1Irrep, Trivial, lattice; t = 1.0, U = 8.0),
        fill(S((1, 1)), 2, 2),
    )
    V = Vect[S]((0, 0) => 2, (1, 1) => 1, (1, -1) => 1)
    χ = Vect[S]((0, 0) => 4, (1, -1) => 2, (1, 1) => 2, (0, 2) => 1, (0, -2) => 1)
    psi = peps_normalize(InfinitePEPS(physicalspace(H), fill(V, 2, 2), fill(V, 2, 2)))
    alg = SimultaneousCTMRG(; tol = boundary_tol, maxiter = 1000, verbosity = 1)
    env, = leading_boundary(CTMRGEnv(psi, fill(χ, 2, 2)), psi, alg)
    check_halfinf(psi, env, alg)
end

@testset "Half-infinite SimultaneousCTMRG, fermionic dimer partition function" begin
    Random.seed!(sd)
    Z = fermionic_dimer()
    χ = Vect[FermionParity](0 => 6, 1 => 6)
    # critical, so not converged to the usual tolerance
    alg = SimultaneousCTMRG(; tol = 1.0e-8, maxiter = 500, verbosity = 1)
    env, = leading_boundary(CTMRGEnv(randn, ComplexF64, Z, χ), Z, alg)
    check_halfinf(Z, env, alg)
end

@testset "Half-infinite SimultaneousCTMRG, 2x2 classical Ising partition function" begin
    Random.seed!(sd)
    O, = classical_ising(; beta = 0.85 * log(1 + sqrt(2)) / 2)
    Z = InfinitePartitionFunction(fill(O, 2, 2))
    alg = SimultaneousCTMRG(; tol = boundary_tol, maxiter = 1000, verbosity = 1)
    env, = leading_boundary(CTMRGEnv(randn, ComplexF64, Z, ℂ^12), Z, alg)
    check_halfinf(Z, env, alg)
end
