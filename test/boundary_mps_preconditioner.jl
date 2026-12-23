"""
Testing the local preconditioner for asymmetric boundary MPS environments against PEPSKit's
CTMRG one.
"""

using Test
using Random
using LinearAlgebra
using MPSKit
using PEPSKit
using TensorKit
using KrylovKit
using ImplicitDifferentiationPEPS

using PEPSKit: _contract_site, apply_local_preconditioner, peps_precondition, peps_normalize

sd = 20261015

boundary_tol = 1.0e-12
boundary_maxiter = 500

# the boundary MPS and the coarse CTMRG environment are compared to a finer CTMRG reference;
# at these bond dimensions both differ from it by about 1e-4
comp_tol = 1.0e-3

## Set up environments
# --------------------

Random.seed!(sd)
T = ComplexF64
peps = peps_normalize(InfinitePEPS(randn, T, ℂ^2, ℂ^2))
network = InfiniteSquareNetwork(peps)
reldiff(a, b) = norm(a - b) / norm(b)

function ctmrg_environment(χ)
    env₀ = CTMRGEnv(randn, T, peps, ℂ^χ)
    env, = leading_boundary(env₀, peps; tol = boundary_tol, maxiter = boundary_maxiter)
    return env
end
env_ref = ctmrg_environment(32)
envs = [
    "CTMRG" => ctmrg_environment(16),
    "boundary MPS" => first(
        leading_boundary(
            BoundaryMPSEnv(randn, T, peps, ℂ^16), peps,
            ImplicitDifferentiationPEPS.BoundaryMPS(; tol = boundary_tol, maxiter = boundary_maxiter),
        )
    ),
]

## Local metric
# -------------

A = peps[1, 1]
g1 = randn(T, space(A))
g2 = randn(T, space(A))
metric(env) = g -> apply_local_preconditioner(g, env, 0.0, (1, 1), _contract_site((1, 1), network, env, PEPSKit.scheduler_allocator(network)), PEPSKit.scheduler_allocator(network))
N_ref = metric(env_ref)

@testset "Local metric ($name)" for (name, env) in envs
    N = metric(env)
    @test dot(A, N(A)) ≈ 1 atol = 1.0e-10
    @test dot(g1, N(g2)) ≈ conj(dot(g2, N(g1))) rtol = 1.0e-8
    @test reldiff(N(g1), N_ref(g1)) < comp_tol
end

## Preconditioned gradient
# ------------------------

# the regularization is δ = 100 ‖∇f‖² / iter, so scan the tracked gradient norm from the regime
# where δ dominates (a plain rescaling) to the one where the metric dominates
g = InfinitePEPS(randn, T, ℂ^2, ℂ^2)
alg = PEPSKit.LocalPreconditioner()

@testset "Preconditioned gradient ($name, ‖∇f‖ = $gradnorm)" for (name, env) in envs,
        gradnorm in (norm(g), 1.0e-1, 1.0e-2, 1.0e-3)
    tol_state = (iter = 1, gradnorm)
    pg = peps_precondition((peps, env), g, tol_state, alg, PEPSKit.scheduler_allocator(peps))
    pg_ref = peps_precondition((peps, env_ref), g, tol_state, alg, PEPSKit.scheduler_allocator(peps))
    @test reldiff(pg[1, 1], pg_ref[1, 1]) < comp_tol
end
