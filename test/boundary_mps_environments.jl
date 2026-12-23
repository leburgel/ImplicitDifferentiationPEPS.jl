"""
Testing the construction and the vector interface of the boundary MPS environments.
"""

using Test
using Random
using LinearAlgebra
using VectorInterface
using PEPSKit
using TensorKit
using ImplicitDifferentiationPEPS

const IDPE = ImplicitDifferentiationPEPS

sd = 20261102
Venv = ℂ^4

Random.seed!(sd)
peps = InfinitePEPS(randn, ComplexF64, fill(ℂ^2, 2, 2), fill(ℂ^2, 2, 2))
peps1 = InfinitePEPS(randn, ComplexF64, fill(ℂ^2, 1, 1), fill(ℂ^2, 1, 1))

@testset "Boundary MPS environments: construction" begin
    env = BoundaryMPSEnv(peps, Venv)
    @test env isa BoundaryMPSEnv
    @test size(env) == size(peps)
    @test scalartype(env) == ComplexF64
    env_ctm = BoundaryMPSEnv(CTMRGEnv(randn, ComplexF64, peps, Venv), peps)
    @test size(env_ctm) == size(env)
    @test all(C -> space(C) == space(first(env.Ct)), env_ctm.Ct)
    @test_throws ArgumentError BoundaryMPSEnv(CTMRGEnv(randn, ComplexF64, peps1, Venv), peps)

    env1 = C4vBoundaryMPSEnv(peps1, Venv)
    @test env1 isa C4vBoundaryMPSEnv
    @test space(C4vBoundaryMPSEnv(CTMRGEnv(randn, ComplexF64, peps1, Venv), peps1).C) == space(env1.C)
    @test_throws ArgumentError C4vBoundaryMPSEnv(peps, Venv)

    # the bottom MPS between the original and the rotated frame
    bottom = IDPE._bottom(env)
    @test IDPE.rotate_bottom(bottom) == (env.ALb, env.ARb, env.Cb, env.GLb, env.GRb)
    @test IDPE._top(env) == (env.ALt, env.ARt, env.Ct, env.GLt, env.GRt)
end

@testset "Boundary MPS environments: vector interface ($(nameof(typeof(env))))" for (env, env2) in (
        (BoundaryMPSEnv(peps, Venv), BoundaryMPSEnv(peps, Venv)),
        (C4vBoundaryMPSEnv(peps1, Venv), C4vBoundaryMPSEnv(peps1, Venv)),
    )
    @test copy(env) == env
    @test copy(env) !== env
    @test env + env ≈ 2 * env
    @test norm(env - env) == 0
    @test real(inner(env, env)) ≈ norm(env)^2
    @test real(complex(real(env))) == real(env)

    @test norm(zerovector(env)) == 0
    @test norm(zerovector!(copy(env))) == 0
    @test norm(zerovector!!(copy(env))) == 0
    @test scale(env, 2) ≈ 2 * env
    @test scale!(copy(env), 2) ≈ 2 * env
    @test scale!!(copy(env), 2) ≈ 2 * env
    @test scale!(similar(env), env, 2) ≈ 2 * env
    @test scale!!(similar(env), env, 2) ≈ 2 * env
    @test add(env, env2, 2, 3) ≈ 3 * env + 2 * env2
    @test add!(copy(env), env2, 2, 3) ≈ 3 * env + 2 * env2
    @test add!!(copy(env), env2, 2, 3) ≈ 3 * env + 2 * env2
    @test inner(env, env2) ≈ conj(inner(env2, env))

    env′ = similar(env)
    @test PEPSKit.update!(env′, env) === env′
    @test env′ == env
end
