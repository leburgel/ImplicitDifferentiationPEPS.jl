"""
Testing the preconditioners of `ExperimentalImplicitGradient` against the plain gradient.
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

include(joinpath(@__DIR__, "deflated_pairs.jl"))

using PEPSKit: hook_pullback, peps_normalize

sd = 20261014

boundary_tol = 1.0e-12
gradient_tol = 1.0e-10
comp_tol = 1.0e-7

solver_alg = GMRES(; tol = gradient_tol, maxiter = 20, krylovdim = 30, verbosity = 1)

variants = [
    "CTMRGDeflation" => (; preconditioner = :CTMRGDeflation),
    "CTMRGDeflation with explicit settings" =>
        (; preconditioner = (; alg = :CTMRGDeflation, ratio = 0.5, maxdeflation = 8)),
]

function gradient(psi, env0, boundary_alg, gradient_alg, H; symm = nothing)
    _, gs = Zygote.withgradient(psi) do ψ
        env, = hook_pullback(leading_boundary, env0, ψ, boundary_alg; alg_rrule = gradient_alg)
        return cost_function(ψ, env, H)
    end
    g = only(gs)
    isnothing(symm) || symmetrize!(g, symm)
    return g
end

function test_variants(psi, env0, boundary_alg, H; symm = nothing)
    g_ref = gradient(psi, env0, boundary_alg, ExperimentalImplicitGradient(; solver_alg), H; symm)
    for (name, kwargs) in variants
        @testset "$name" begin
            gradient_alg = ExperimentalImplicitGradient(; solver_alg, kwargs...)
            g = gradient(psi, env0, boundary_alg, gradient_alg, H; symm)
            @test norm(g - g_ref) / norm(g_ref) < comp_tol
        end
    end
    return nothing
end

@testset "C4v CTMRG" begin
    Random.seed!(sd)
    symm = RotateReflect()
    H = heisenberg_XYZ_c4v(InfiniteSquare())
    psi = peps_normalize(symmetrize!(InfinitePEPS(randn, ComplexF64, ℂ^2, ℂ^3, ℂ^3), symm))
    boundary_alg = C4vCTMRG(; tol = boundary_tol, maxiter = 2000, verbosity = 1)
    env0, = leading_boundary(initialize_random_c4v_env(psi, ℂ^16), psi, boundary_alg)
    test_variants(psi, env0, boundary_alg, H; symm)
    @testset "Deflated pairs" begin
        check_c4v_pairs(psi, env0, boundary_alg)
    end

    # the QR projector gives no discarded pairs
    boundary_alg = C4vCTMRG(; tol = boundary_tol, maxiter = 2000, verbosity = 1, projector_alg = :C4vQRProjector)
    env0, = leading_boundary(env0, psi, boundary_alg)
    @test_throws ArgumentError gradient(
        psi, env0, boundary_alg, ExperimentalImplicitGradient(; solver_alg, preconditioner = :CTMRGDeflation), H; symm
    )
end

@testset "Half-infinite SimultaneousCTMRG, 2x2 unit cell" begin
    Random.seed!(sd)
    lattice = InfiniteSquare(2, 2)
    H = heisenberg_XYZ(lattice)
    psi = peps_normalize(InfinitePEPS(randn, ComplexF64, fill(ℂ^2, 2, 2), fill(ℂ^2, 2, 2)))
    boundary_alg = SimultaneousCTMRG(; tol = boundary_tol, maxiter = 1000, verbosity = 1)
    env0, = leading_boundary(CTMRGEnv(randn, ComplexF64, psi, ℂ^12), psi, boundary_alg)
    test_variants(psi, env0, boundary_alg, H)
    @testset "Deflated pairs" begin
        check_halfinfinite_pairs(psi, env0, boundary_alg)
    end
end

@testset "Half-infinite SimultaneousCTMRG, fermionic Hubbard model" begin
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
    boundary_alg = SimultaneousCTMRG(; tol = boundary_tol, maxiter = 1000, verbosity = 1)
    env0, = leading_boundary(CTMRGEnv(psi, fill(χ, 2, 2)), psi, boundary_alg)
    test_variants(psi, env0, boundary_alg, H)
    @testset "Deflated pairs" begin
        check_halfinfinite_pairs(psi, env0, boundary_alg)
    end
end

@testset "Unsupported combinations" begin
    @test_throws ArgumentError ExperimentalImplicitGradient(; preconditioner = :NoPreconditioner)
end
