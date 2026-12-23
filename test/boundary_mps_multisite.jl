"""
Testing the boundary MPS contraction and its implicit gradients on unit cells larger than a
single site, on a random 2×3 PEPS, and the split, nested and fixed-point rules on a random 2×2 PEPS.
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

using ImplicitDifferentiationPEPS: constant_site
using PEPSKit: hook_pullback, peps_normalize, cost_function, real_inner, local_expectation_value

const IDPE = ImplicitDifferentiationPEPS

sd = 20261021

D = 3
χ = 16
cell = (2, 3)

boundary_tol = 1.0e-11
gradient_tol = 1.0e-10
rule_tol = 1.0e-6
fd_tol = 1.0e-4
ctmrg_tol = 5.0e-3 # boundary MPS and CTMRG at the same χ differ by a truncation error (2.2e-3 relative here; a random state has a small energy)

solver_alg = GMRES(; tol = gradient_tol, maxiter = 30, krylovdim = 50, verbosity = 1)
reldiff(a, b) = norm(a - b) / norm(b)

# the Heisenberg model in its sublattice-rotated form, which has a uniform ground state on any cell
H = heisenberg_XYZ(ComplexF64, Trivial, InfiniteSquare(cell...); Jx = -1.0, Jy = 1.0, Jz = -1.0)

# a random PEPS with a different tensor on every site (the boundary MPS of a simple-update state
# did not converge)
Random.seed!(sd)
peps = peps_normalize(InfinitePEPS(randn, ComplexF64, fill(ℂ^2, cell), fill(ℂ^D, cell)))
network = InfiniteSquareNetwork(peps)

alg = BoundaryMPS(; tol = boundary_tol, maxiter = 1000, verbosity = 1)
env, info = leading_boundary(initial_boundary_mps_environment(peps, ℂ^χ), peps, alg)

@testset "Multi-site boundary MPS: fixed point" begin
    @test info.converged
    # the characteristic equations, block by block
    ALt, ARt, Ct, GLt, GRt, ALb, ARb, Cb, GLb, GRb, GL, GR = IDPE._unpack(env)
    F = IDPE.generate_full_boundary_mps_characteristic_equation(env; getsite = constant_site)
    x = (
        IDPE._isometry_variables(ALt, ARt)..., Ct, GLt, GRt,
        IDPE._isometry_variables(ALb, ARb)..., Cb, GLb, GRb, GL, GR,
    )
    FS, F_pullback = Zygote.pullback((y...) -> F(network, y...), x...)
    @test maximum(Fi -> maximum(norm, Fi), FS) < 1.0e-6
    # the hand-written environment VJP against Zygote's, on random cotangents
    randlike(t::AbstractTensorMap) = randn(scalartype(t), space(t))
    randlike(t::Union{Tuple, AbstractArray}) = map(randlike, t)
    hand = IDPE.FullBoundaryMPSEnvVJP(network, env)
    for _ in 1:2
        ΔF = randlike(FS)
        @test maximum(map((a, b) -> norm(a - b) / norm(b), hand(ΔF), F_pullback(ΔF))) < 1.0e-10
    end
    # the energy against CTMRG at the same bond dimension
    ctm, = leading_boundary(CTMRGEnv(randn, ComplexF64, peps, ℂ^χ), peps; tol = boundary_tol, maxiter = 1000)
    @test abs(cost_function(peps, env, H) - cost_function(peps, ctm, H)) / abs(cost_function(peps, ctm, H)) < ctmrg_tol
end

@testset "Multi-site boundary MPS: tiled single-site state" begin
    # a single-site state repeated over the cell gives the same terms as the single-site contraction
    peps1 = InfinitePEPS(peps[1, 1])
    env1, = leading_boundary(initial_boundary_mps_environment(peps1, ℂ^χ), peps1, alg)
    peps_tiled = InfinitePEPS(fill(peps[1, 1], cell))
    env_tiled, = leading_boundary(initial_boundary_mps_environment(peps_tiled, ℂ^χ), peps_tiled, alg)
    H1 = heisenberg_XYZ(ComplexF64, Trivial, InfiniteSquare(); Jx = -1.0, Jy = 1.0, Jz = -1.0)
    for (inds1, op) in H1.terms, r in 1:cell[1], c in 1:cell[2]
        inds = map(i -> i + CartesianIndex(r - 1, c - 1), inds1)
        e = local_expectation_value(inds, peps_tiled, op, peps_tiled, env_tiled, nothing)
        e1 = local_expectation_value(inds1, peps1, op, peps1, env1, nothing)
        @test e ≈ e1 atol = 1.0e-8
    end
end

# gradients with the implicit rules, the hand-written VJPs as reference
function gradient(ψ0, env0, H0, gradient_alg)
    return only(
        Zygote.gradient(ψ0) do ψ
            env′, = hook_pullback(leading_boundary, env0, ψ, alg; alg_rrule = gradient_alg)
            return cost_function(ψ, env′, H0)
        end
    )
end

@testset "Multi-site boundary MPS: implicit gradients" begin
    g_ref = gradient(peps, env, H, ExperimentalImplicitGradient(; solver_alg))

    # the directional derivative against a central finite difference, warm-started from `env`
    Random.seed!(sd + 1)
    dir = InfinitePEPS(randn, ComplexF64, fill(ℂ^2, cell), fill(ℂ^D, cell))
    dir = dir / norm(dir)
    energy(ψ) = cost_function(ψ, first(leading_boundary(env, ψ, alg)), H)
    ε = 1.0e-4
    fd = (energy(peps + ε * dir) - energy(peps - ε * dir)) / (2ε)
    @test abs(real_inner(peps, g_ref, dir) - fd) / abs(fd) < fd_tol

    # the preconditioner (block-Krylov and dense) leaves the gradient unchanged
    for gradient_alg in (
            ExperimentalImplicitGradient(; solver_alg, preconditioner = :BoundaryMPSDeflation),
            ExperimentalImplicitGradient(; solver_alg, preconditioner = (; alg = :BoundaryMPSDeflation, dense = true)),
        )
        @test reldiff(gradient(peps, env, H, gradient_alg), g_ref) < rule_tol
    end
end

# the split, nested and fixed-point rules differentiate the eigensolves themselves, so they are
# compared on a small random state
@testset "Multi-site boundary MPS: subroutine rules" begin
    cell_s = (2, 2)
    Random.seed!(sd + 2)
    ψ_s = peps_normalize(InfinitePEPS(randn, ComplexF64, fill(ℂ^2, cell_s), fill(ℂ^2, cell_s)))
    H_s = heisenberg_XYZ(ComplexF64, Trivial, InfiniteSquare(cell_s...); Jx = -1.0, Jy = 1.0, Jz = -1.0)
    env_s, = leading_boundary(initial_boundary_mps_environment(ψ_s, ℂ^8), ψ_s, alg)
    g_ref = gradient(ψ_s, env_s, H_s, ExperimentalImplicitGradient(; solver_alg))
    for gradient_alg in (SplitImplicitGradient, NestedImplicitGradient, FixedPointGradient)
        @test reldiff(gradient(ψ_s, env_s, H_s, gradient_alg(; solver_alg)), g_ref) < rule_tol
    end
end
