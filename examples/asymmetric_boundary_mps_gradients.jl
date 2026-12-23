"""
Test gradients of asymmetric boundary MPS contraction with the preconditioned implicit gradient,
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

# Set up test
# -----------

## Spaces

P = ComplexSpace(2)
Vpeps = ComplexSpace(3)
Venv = ComplexSpace(20)

## Switchable things

# model
H = heisenberg_XYZ(InfiniteSquare())
# H = transverse_field_ising(InfiniteSquare())

# boundary MPS algorithm
boundary_alg_type = VUMPS
# boundary_alg_type = VOMPS

## Algorithm settings

boundary_tol = 1.0e-12
boundary_maxiter = 500
boundary_verbosity = 2

gradient_tol = 1.0e-8
gradient_verbosity = 2
gradient_maxiter = 5
gradient_krylovdim = 20

## Instantiate algorithms

# partial algorithms
alg_eigsolve_envs = MPSKit.Defaults.alg_eigsolve(;
    dynamic_tols = false, # this one doesn't scale
    ishermitian = false,
    eager = true,
)
gradient_solver_alg = GMRES(;
    tol = gradient_tol,
    maxiter = gradient_maxiter,
    verbosity = gradient_verbosity,
    krylovdim = gradient_krylovdim,
)

# boundary MPS with the preconditioned implicit gradient
boundary_alg = BoundaryMPS(
    boundary_alg_type(;
        tol = boundary_tol,
        verbosity = boundary_verbosity,
        maxiter = boundary_maxiter,
    ),
    alg_eigsolve_envs,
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
    return E, only(gs)
end

# Initialization
# --------------

Random.seed!(sd)

psi = peps_normalize(InfinitePEPS(P, Vpeps, Vpeps))
dir = peps_normalize(InfinitePEPS(P, Vpeps, Vpeps))
n = InfiniteSquareNetwork(psi)

env0 = initial_boundary_mps_environment(psi, Venv)
env_ctm0 = CTMRGEnv(psi, Venv)

env, = leading_boundary(env0, psi, boundary_alg)
env_ctm, = leading_boundary(env_ctm0, psi, ctmrg_boundary_alg)


# Test stage 0: expectation values
# --------------------------------

# check the energy
e_mps = MPSKit.expectation_value(psi, H, env)
N_mps = network_value(n, env)

# compare to CTMRG
e_ctm = MPSKit.expectation_value(psi, H, env_ctm)
N_ctm = network_value(n, env_ctm)

@show e_mps
@show e_ctm
@show abs(e_mps - e_ctm) / abs(e_ctm)
@show N_mps
@show N_ctm
@show abs(N_mps - N_ctm) / abs(N_ctm)


# Test stage 1: Finite difference test with OptimKit.optimtest
# ------------------------------------------------------------

steps = -0.01:0.005:0.01

alphas, fs, dfs1, dfs2 = OptimKit.optimtest(
    (psi, env),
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
E_trial, g_trial = energy_gradient(psi, env, boundary_alg, gradient_alg)

@show abs(E_trial - E_ref) / abs(E_ref)
@show norm(g_ref - g_trial) / norm(g_ref)
