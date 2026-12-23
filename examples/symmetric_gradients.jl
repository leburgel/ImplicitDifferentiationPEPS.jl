"""
Testing gradients of C4v symmetric contraction algorithms, using a general implicit gradient
scheme, against dense CTMRG with the fixed-point gradient.

Uses either C4v CTMRG, symmetric boundary MPS (VUMPS, VOMPS or Riemannian optimization) or
pulling-through contraction.

All these contraction schemes use the same implicit differentiation procedure for the gradient
computation, which takes no preconditioner. For block-Krylov contractions and the preconditioned
implicit gradient, see `symmetric_c4v_gradients.jl` and `symmetric_boundary_mps_gradients.jl`.

Uses a 1x1 unit cell.
"""

using Pkg: Pkg
Pkg.activate(@__DIR__)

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
boundary_alg_type = SymmetricCTMRG
# boundary_alg_type = SymmetricPullingThrough
# boundary_alg_type = SymmetricBoundaryMPS

# underlying boundary MPS algorithm, if using SymmetricBoundaryMPS
# boundary_mps_alg_type = VUMPS
boundary_mps_alg_type = VOMPS
# boundary_mps_alg_type = GradientGrassmann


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
gradient_alg = ExperimentalImplicitGradient(;
    solver_alg = gradient_solver_alg,
)

# reference: dense CTMRG with the fixed-point gradient
ctmrg_boundary_alg = SimultaneousCTMRG(;
    tol = boundary_tol,
    verbosity = boundary_verbosity,
    maxiter = boundary_maxiter,
)
ctmrg_gradient_alg = FixedPointGradient(;
    solver_alg = gradient_solver_alg,
)

function energy_gradient(psi, env, boundary_alg, gradient_alg)
    E, gs = Zygote.withgradient(psi) do ψ
        env´, = hook_pullback(leading_boundary, env, ψ, boundary_alg; alg_rrule = gradient_alg)
        return cost_function(ψ, env´, H)
    end
    return E, symmetrize!(only(gs), symm)
end


# Initialization
# --------------

Random.seed!(sd)

psi = peps_normalize(symmetrize!(InfinitePEPS(P, Vpeps, Vpeps), symm))
dir = peps_normalize(symmetrize!(InfinitePEPS(P, Vpeps, Vpeps), symm))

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
    return energy_gradient(peps, env, boundary_alg, gradient_alg)
end
@test dfs1 ≈ dfs2 atol = 1.0e-3
@show dfs1
@show dfs2


# Test stage 2: compare to the fixed-point gradient of dense CTMRG
# ----------------------------------------------------------------

E_ref, g_ref = energy_gradient(psi, env_ctm0, ctmrg_boundary_alg, ctmrg_gradient_alg)
E_trial, g_trial = energy_gradient(psi, e0, boundary_alg, gradient_alg)

@show abs(E_trial - E_ref) / abs(E_ref)
@show norm(g_ref - g_trial) / norm(g_ref)
