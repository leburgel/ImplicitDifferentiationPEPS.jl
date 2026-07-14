"""
Testing gradients of C4v symmetric CTMRG, using different gradient schemes.

Uses a 1x1 unit cell.
"""

using Pkg: Pkg
Pkg.activate(@__DIR__)

using Revise

using Test
using Random
using MPSKit
using PEPSKit
using TensorKit
using Zygote
using OptimKit
using KrylovKit
using ImplicitDifferentiationPEPS
using Accessors: @set

using PEPSKit: hook_pullback, peps_retract, real_inner, peps_normalize
using PEPSKit: ctmrg_iteration, compute_gauge_fix_gauge, fix_phases, ScramblingEnvGaugeC4v, calc_elementwise_convergence

sd = 42039482049

## Set up test
# ------------

## Spaces, types and symmetries

P = ComplexSpace(2)
Vpeps = ComplexSpace(3)
Venv = ComplexSpace(20)

T = ComplexF64 # Float64
symm = RotateReflect() # make random single-site PEPS C4v symmetric

# model
H = if T <: Real
    real(heisenberg_XYZ_c4v(InfiniteSquare()))
else
    heisenberg_XYZ_c4v(InfiniteSquare())
end

## Switchable things

# gradient scheme
gradient_iterscheme = :implicit
# gradient_iterscheme = :implicit_expanded
# gradient_iterscheme = :fixed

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
gradient_solver_alg = GMRES(;
    tol = gradient_tol,
    maxiter = gradient_maxiter,
    verbosity = gradient_verbosity,
    krylovdim = gradient_krylovdim,
)

# boundary
boundary_alg = C4vCTMRG(;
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

e0 = initialize_random_c4v_env(psi, Venv)
env_ctm0 = CTMRGEnv(psi, Venv)

env0, = leading_boundary(e0, psi, boundary_alg)


# Test stage 0: check element-wise convergence
# --------------------------------------------

# check C4v element-wise convergence
alg_fixed = @set boundary_alg.projector_alg.trunc = FixedSpaceTruncation() # fix spaces during differentiation
env_conv, info = ctmrg_iteration(InfiniteSquareNetwork(psi), env0, alg_fixed)
signs, corner_phases, edge_phases = compute_gauge_fix_gauge(env_conv, env0, ScramblingEnvGaugeC4v())
env_fixed = fix_phases(env_conv, signs, corner_phases, edge_phases)
display(convert(Array, signs))
@test calc_elementwise_convergence(env0, env_fixed) < 5.0e1 * boundary_tol


# Test stage 1: Finite difference test with OptimKit.optimtest
# ------------------------------------------------------------

steps = -0.01:0.005:0.01

_, _, dfs1, dfs2 = OptimKit.optimtest(
    (psi, env0),
    dir;
    alpha = steps,
    retract = PEPSKit.peps_retract,
    inner = PEPSKit.real_inner,
) do (peps, env)
    E, gs = Zygote.withgradient(peps) do psi
        env´, = PEPSKit.hook_pullback(
            leading_boundary, env, psi, boundary_alg; alg_rrule = gradient_alg
        )
        return cost_function(psi, env´, H)
    end
    g = only(gs)
    return E, g
end
@test dfs1 ≈ dfs2 atol = 1.0e-3
@show dfs1
@show dfs2

# Test stage 2: compare to CTMRG gradient directly
# ------------------------------------------------

boundary_alg′ = @set boundary_alg.maxiter = 3 # pre-converge environment to stabilize gradient comparison
env0, = leading_boundary(e0, psi, boundary_alg′)

E_ref, g_ref = Zygote.withgradient(psi) do ψ
    env, = hook_pullback(
        leading_boundary, env_ctm0, ψ, ctmrg_boundary_alg; alg_rrule = nothing
    )
    return cost_function(ψ, env, H)
end
g_ref = only(g_ref)
symmetrize!(g_ref, symm)

E_ref2, g_ref2 = Zygote.withgradient(psi) do ψ
    env, = hook_pullback(
        leading_boundary, env_ctm0, ψ, ctmrg_boundary_alg; alg_rrule = ctmrg_gradient_alg
    )
    return cost_function(ψ, env, H)
end
g_ref2 = only(g_ref2)
symmetrize!(g_ref2, symm)

E_trial, g_trial = Zygote.withgradient(psi) do ψ
    env, = hook_pullback(
        leading_boundary, env0, ψ, boundary_alg; alg_rrule = gradient_alg,
    )
    return cost_function(ψ, env, H)
end
g_trial = only(g_trial)
symmetrize!(g_trial, symm)

@show norm(g_ref - g_trial) / norm(g_ref)
@show norm(g_ref2 - g_trial) / norm(g_ref2)
@show norm(g_ref2 - g_ref) / norm(g_ref)
