"""
Testing gradients of symmetric boundary MPS contraction with the preconditioned implicit gradient,
against dense CTMRG with the fixed-point gradient. The preconditioner inverts the pair blocks of
the discarded singular vectors closest to the cut, which a block-Krylov SVD finds.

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
H = heisenberg_XYZ_c4v(InfiniteSquare())
# H = transverse_field_ising_c4v(InfiniteSquare())

# boundary MPS algorithm
boundary_alg_type = VUMPS
# boundary_alg_type = VOMPS
# boundary_alg_type = GradientGrassmann


## Algorithm settings

boundary_tol = 1.0e-12
boundary_maxiter = 500
boundary_verbosity = 2

gradient_tol = 1.0e-8
gradient_verbosity = 2
gradient_maxiter = 5
gradient_krylovdim = 20


## Instantiate algorithms

gradient_solver_alg = GMRES(;
    tol = gradient_tol,
    maxiter = gradient_maxiter,
    verbosity = gradient_verbosity,
    krylovdim = gradient_krylovdim,
)

# symmetric boundary MPS with the preconditioned implicit gradient
boundary_alg = SymmetricBoundaryMPS(
    boundary_alg_type(;
        tol = boundary_tol,
        verbosity = boundary_verbosity,
        maxiter = boundary_maxiter,
    )
)
gradient_alg = ExperimentalImplicitGradient(;
    solver_alg = gradient_solver_alg,
    preconditioner = :BoundaryMPSDeflation,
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

e0 = initial_symmetric_boundary_mps_environment(psi, Venv)
env_ctm0 = CTMRGEnv(psi, Venv)

env0, = leading_boundary(e0, psi, boundary_alg)
env_ctm, = leading_boundary(env_ctm0, psi, ctmrg_boundary_alg)


# Test stage 1: Finite difference test with OptimKit.optimtest
# ------------------------------------------------------------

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

E_ref, g_ref = energy_gradient(psi, env_ctm, ctmrg_boundary_alg, ctmrg_gradient_alg)
E_trial, g_trial = energy_gradient(psi, env0, boundary_alg, gradient_alg)

@show abs(E_trial - E_ref) / abs(E_ref)
@show norm(g_ref - g_trial) / norm(g_ref)
