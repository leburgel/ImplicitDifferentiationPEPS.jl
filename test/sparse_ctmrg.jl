"""
Testing CTMRG with the block-Krylov (sparse) projectors and their gradients against dense CTMRG.
"""

using Test
using Random
using LinearAlgebra
using MPSKit
using PEPSKit
using TensorKit
using Zygote
using KrylovKit
using ImplicitDifferentiationPEPS
using ImplicitDifferentiationPEPS: with_block_state

include(joinpath(@__DIR__, "deflated_pairs.jl"))

using PEPSKit: hook_pullback, peps_normalize

sd = 20261202

boundary_tol = 1.0e-12
gradient_tol = 1.0e-10
comp_tol = 1.0e-7

solver_alg = GMRES(; tol = gradient_tol, maxiter = 20, krylovdim = 30, verbosity = 1)
sylvester_alg = GMRES(; tol = 1.0e-12, maxiter = 20, krylovdim = 60)

function gradient(psi, env0, boundary_alg, gradient_alg, H; symm = nothing)
    E, gs = Zygote.withgradient(psi) do ψ
        env, = hook_pullback(leading_boundary, env0, ψ, boundary_alg; alg_rrule = gradient_alg)
        return cost_function(ψ, env, H)
    end
    g = only(gs)
    isnothing(symm) || symmetrize!(g, symm)
    return E, g
end

# the dense and block-Krylov algorithm, with the reverse rule `rrule_alg` of the decomposition
function algorithms(ctmrg, block_decomposition, adjoint; rrule_alg = (;), kwargs...)
    dense = ctmrg(; tol = boundary_tol, maxiter = 2000, verbosity = 1, kwargs...)
    sparse(rrule_alg) = ctmrg(;
        tol = boundary_tol, maxiter = 2000, verbosity = 1,
        decomposition_alg = adjoint(; fwd_alg = block_decomposition(), rrule_alg), kwargs...,
    )
    return dense, sparse
end

function test_sparse(psi, env₀, H, dense_alg, sparse_alg, linsolve_rrule, deflated; symm = nothing)
    env_dense, = leading_boundary(env₀, psi, dense_alg)
    fwd = sparse_alg((;))
    env, info = leading_boundary(env₀, psi, fwd)
    @test info.converged
    @test cost_function(psi, env, H) ≈ cost_function(psi, env_dense, H) rtol = 1.0e-10

    # all gradients at the environment of the block-Krylov forward pass, each continuing from its state
    E_ref, g_ref = gradient(psi, env, dense_alg, ExperimentalImplicitGradient(; solver_alg), H; symm)
    variants = [
        "FixedPointGradient" => (sparse_alg(linsolve_rrule), FixedPointGradient(; solver_alg)),
        "ExperimentalImplicitGradient" => (fwd, ExperimentalImplicitGradient(; solver_alg)),
        "ExperimentalImplicitGradient with CTMRGDeflation" =>
            (fwd, ExperimentalImplicitGradient(; solver_alg, preconditioner = deflated)),
    ]
    for (name, (boundary_alg, gradient_alg)) in variants
        @testset "$name" begin
            E, g = gradient(psi, env, with_block_state(boundary_alg, fwd), gradient_alg, H; symm)
            @test E ≈ E_ref rtol = 1.0e-10
            @test norm(g - g_ref) / norm(g_ref) < comp_tol
        end
    end
    return fwd, env
end

@testset "C4v CTMRG with BlockKrylovEigh" begin
    Random.seed!(sd)
    symm = RotateReflect()
    H = heisenberg_XYZ_c4v(InfiniteSquare())
    psi = peps_normalize(symmetrize!(InfinitePEPS(randn, ComplexF64, ℂ^2, ℂ^3, ℂ^3), symm))
    dense, sparse = algorithms(C4vCTMRG, BlockKrylovEigh, EighAdjoint)
    rrule = LinsolveEighPullback(; solver_alg = sylvester_alg)
    fwd, env = test_sparse(psi, initialize_random_c4v_env(psi, ℂ^16), H, dense, sparse, rrule, :CTMRGDeflation; symm)
    @testset "Deflated Ritz pairs" begin
        check_c4v_pairs(psi, env, with_block_state(fwd, fwd); exact = false)
    end
end

@testset "Half-infinite SimultaneousCTMRG with BlockKrylovSVD, 2x2 unit cell" begin
    Random.seed!(sd)
    lattice = InfiniteSquare(2, 2)
    H = heisenberg_XYZ(lattice)
    psi = peps_normalize(InfinitePEPS(randn, ComplexF64, fill(ℂ^2, 2, 2), fill(ℂ^2, 2, 2)))
    dense, sparse = algorithms(SimultaneousCTMRG, BlockKrylovSVD, SVDAdjoint)
    rrule = LinsolveSVDPullback(; solver_alg = sylvester_alg)
    fwd, env = test_sparse(psi, CTMRGEnv(randn, ComplexF64, psi, ℂ^12), H, dense, sparse, rrule, :CTMRGDeflation)
    @testset "Deflated Ritz pairs" begin
        check_halfinfinite_pairs(psi, env, with_block_state(fwd, fwd); exact = false)
    end

    @testset "Unsupported combinations" begin
        # the dense reverse rules would form the half-infinite environment
        @test_throws ArgumentError gradient(
            psi, env, with_block_state(sparse((; alg = :TruncPullback)), fwd), FixedPointGradient(; solver_alg), H
        )
    end
end

@testset "Half-infinite SimultaneousCTMRG with BlockKrylovSVD, real state" begin
    Random.seed!(sd)
    H = real(heisenberg_XYZ(InfiniteSquare()))
    psi = peps_normalize(InfinitePEPS(randn, Float64, ℂ^2, ℂ^2))
    dense, sparse = algorithms(SimultaneousCTMRG, BlockKrylovSVD, SVDAdjoint)
    env₀ = CTMRGEnv(randn, Float64, psi, ℂ^12)
    env, = leading_boundary(env₀, psi, dense)
    fwd = sparse((;))
    env, = leading_boundary(env, psi, fwd)
    @test scalartype(env.corners[1]) <: Real
    E_ref, g_ref = gradient(psi, env, dense, ExperimentalImplicitGradient(; solver_alg), H)
    for preconditioner in (nothing, :CTMRGDeflation)
        E, g = gradient(psi, env, with_block_state(fwd, fwd), ExperimentalImplicitGradient(; solver_alg, preconditioner), H)
        @test E ≈ E_ref rtol = 1.0e-10
        @test norm(g - g_ref) / norm(g_ref) < comp_tol
    end
end

@testset "Half-infinite SimultaneousCTMRG with BlockKrylovSVD, fermionic Hubbard model" begin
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
    dense, sparse = algorithms(SimultaneousCTMRG, BlockKrylovSVD, SVDAdjoint)
    rrule = LinsolveSVDPullback(; solver_alg = sylvester_alg)
    test_sparse(psi, CTMRGEnv(psi, fill(χ, 2, 2)), H, dense, sparse, rrule, :CTMRGDeflation)
end
