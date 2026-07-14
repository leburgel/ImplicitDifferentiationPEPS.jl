"""
Testing gradients of C4v symmetric contraction algorithms, using a general implicit gradient
scheme.

Uses either C4v CTMRG, symmetric boundary MPS (VUMPS, VOMPS or Riemannian optimization) or
pulling-through contraction.

All these contraction schemes use the same implicit differentiation procedure for the gradient
computation.

Uses a 1x1 unit cell.
"""

using Pkg: Pkg
Pkg.activate(@__DIR__)

using Revise

using Test
using Random
using PEPSKit
using TensorKit
using MPSKit
using Zygote
using OptimKit
using KrylovKit
using ImplicitDifferentiationPEPS

using PEPSKit: hook_pullback, peps_retract, real_inner, peps_normalize

sd = 42039482049

## Set up test
# ------------

symm = RotateReflect() # full rotation and Hermitian reflection invariance

## Spaces

P = ComplexSpace(2)
Vpeps = ComplexSpace(3)
Venv = ComplexSpace(20)

## Switchable things

# model
H = heisenberg_XYZ(InfiniteSquare())
# H = transverse_field_ising(InfiniteSquare())

# boundary contraction algorithm
boundary_alg_type = SymmetricPullingThrough
boundary_alg_type = SymmetricCTMRG
# boundary_alg_type = SymmetricBoundaryMPS

# underlying boundary MPS algorithm, if using SymmetricBoundaryMPS
# boundary_mps_alg_type = VUMPS
boundary_mps_alg_type = VOMPS
# boundary_mps_alg_type = GradientGrassmann

# gradient scheme
gradient_iterscheme = :implicit
# gradient_iterscheme = :implicit_expanded


## Algorithm settings

boundary_tol = 1.0e-12
boundary_maxiter = 500
boundary_verbosity = 2

gradient_tol = 1.0e-8
gradient_verbosity = 2
gradient_maxiter = 1
gradient_krylovdim = 500

## Some selection tools

# to pick the appropriate things based on the boundary algorithm type

function _boundary_alg(::Type{SymmetricBoundaryMPS}, boundary_mps_alg; kwargs...)
    return SymmetricBoundaryMPS(boundary_mps_alg(; kwargs...))
end
_boundary_alg(::Type{T}, boundary_mps_alg; kwargs...) where {T} = T(; kwargs...)

## Instantiate algorithms

gradient_solver_alg = GMRES(;
    tol = gradient_tol,
    maxiter = gradient_maxiter,
    verbosity = gradient_verbosity,
    krylovdim = gradient_krylovdim,
)

# boundary
boundary_alg = _boundary_alg(
    boundary_alg_type,
    boundary_mps_alg_type;
    tol = boundary_tol,
    verbosity = boundary_verbosity,
    maxiter = boundary_maxiter,
)

# gradient
gradient_alg = LinSolver(;
    solver_alg = gradient_solver_alg,
    iterscheme = gradient_iterscheme,
)

# comparison CTMRG algorithms
ctmrg_boundary_alg = SimultaneousCTMRG(;
    tol = boundary_tol,
    verbosity = boundary_verbosity,
    maxiter = boundary_maxiter,
)
ctmrg_gradient_alg = LinSolver(;
    solver_alg = gradient_solver_alg,
    iterscheme = :fixed,
)


# Initialization
# --------------

Random.seed!(sd)

psi = peps_normalize(symmetrize!(InfinitePEPS(P, Vpeps, Vpeps), symm))
dir = peps_normalize(symmetrize!(InfinitePEPS(P, Vpeps, Vpeps), symm))
n = InfiniteSquareNetwork(psi)

e0 = symmetric_environment(psi, Venv)
env_ctm0 = CTMRGEnv(psi, Venv)

env0, = leading_boundary(e0, psi, boundary_alg)


# Test stage 1: OptimKit.optimtest
# --------------------------------

steps = -0.01:0.005:0.01

alphas, fs, dfs1, dfs2 = OptimKit.optimtest(
    (psi, env0),
    dir;
    alpha = steps,
    retract = peps_retract,
    inner = real_inner,
) do (peps, env)
    E, gs = Zygote.withgradient(peps) do psi
        env´, = hook_pullback(
            leading_boundary, env, psi, boundary_alg; alg_rrule = gradient_alg
        )
        return cost_function(psi, env´, H)
    end
    g = only(gs)
    symmetrize!(g, symm)
    return E, g
end
@test dfs1 ≈ dfs2 atol = 1.0e-3
@show dfs1
@show dfs2


# Test stage 2: compare to CTMRG gradient
# ---------------------------------------

E_ref, g_ref = Zygote.withgradient(psi) do ψ
    env_ctm, = hook_pullback(
        leading_boundary, env_ctm0, ψ, ctmrg_boundary_alg; alg_rrule = nothing
    )
    return cost_function(ψ, env_ctm, H)
end
g_ref = only(g_ref)
symmetrize!(g_ref, symm)

E_ref2, g_ref2 = Zygote.withgradient(psi) do ψ
    env_ctm2, = hook_pullback(
        leading_boundary, env_ctm0, ψ, ctmrg_boundary_alg; alg_rrule = ctmrg_gradient_alg
    )
    return cost_function(ψ, env_ctm2, H)
end
g_ref2 = only(g_ref2)
symmetrize!(g_ref2, symm)

E_trial, g_trial = Zygote.withgradient(psi) do ψ
    env, = hook_pullback(
        leading_boundary, e0, ψ, boundary_alg; alg_rrule = gradient_alg
    )
    return cost_function(ψ, env, H)
end
g_trial = only(g_trial)
symmetrize!(g_trial, symm)

@show norm(g_ref - g_trial) / norm(g_ref)
@show norm(g_ref2 - g_trial) / norm(g_ref2)
@show norm(g_ref2 - g_ref) / norm(g_ref)
