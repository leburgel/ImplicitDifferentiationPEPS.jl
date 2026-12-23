"""
Testing gradients of C4v symmetric CTMRG with block-Krylov projectors and the preconditioned
implicit gradient, against dense C4v CTMRG with the fixed-point gradient.

Uses a 1x1 unit cell.
"""

using Pkg: Pkg
Pkg.activate(@__DIR__)

using Test
using Random
using MPSKit
using PEPSKit
using TensorKit
using Zygote
using OptimKit
using KrylovKit
using ImplicitDifferentiationPEPS

using PEPSKit: hook_pullback, peps_retract, real_inner, peps_normalize
using ImplicitDifferentiationPEPS: with_fresh_block_state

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

# block-Krylov C4v CTMRG with the preconditioned implicit gradient
boundary_alg = C4vCTMRG(;
    tol = boundary_tol,
    verbosity = boundary_verbosity,
    maxiter = boundary_maxiter,
    decomposition_alg = EighAdjoint(; fwd_alg = BlockKrylovEigh()),
)
gradient_alg = ExperimentalImplicitGradient(;
    solver_alg = gradient_solver_alg,
    preconditioner = :CTMRGDeflation,
)

# reference: dense C4v CTMRG with the fixed-point gradient
ref_boundary_alg = C4vCTMRG(;
    tol = boundary_tol,
    verbosity = boundary_verbosity,
    maxiter = boundary_maxiter,
)
ref_gradient_alg = FixedPointGradient(;
    solver_alg = gradient_solver_alg,
)

# energy and symmetrized gradient, each block-Krylov run from a fresh decomposition state
function energy_gradient(psi, env, boundary_alg, gradient_alg)
    alg = with_fresh_block_state(boundary_alg)
    E, gs = Zygote.withgradient(psi) do ψ
        env´, = hook_pullback(leading_boundary, env, ψ, alg; alg_rrule = gradient_alg)
        return cost_function(ψ, env´, H)
    end
    return E, symmetrize!(only(gs), symm)
end

# Initialization
# --------------

Random.seed!(sd)

psi = peps_normalize(symmetrize!(InfinitePEPS(randn, T, P, Vpeps, Vpeps), symm))
dir = peps_normalize(symmetrize!(InfinitePEPS(randn, T, P, Vpeps, Vpeps), symm))

env0 = initialize_random_c4v_env(psi, Venv)


# Test stage 0: compare the block-Krylov contraction to the dense one
# -------------------------------------------------------------------

env, = leading_boundary(env0, psi, with_fresh_block_state(boundary_alg))
env_ref, = leading_boundary(env0, psi, ref_boundary_alg)

E = cost_function(psi, env, H)
E_ref = cost_function(psi, env_ref, H)
@show abs(E - E_ref) / abs(E_ref)
@test E ≈ E_ref rtol = 1.0e-10


# Test stage 1: Finite difference test with OptimKit.optimtest
# ------------------------------------------------------------

steps = -0.01:0.005:0.01

_, _, dfs1, dfs2 = OptimKit.optimtest(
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


# Test stage 2: compare to the fixed-point gradient of dense C4v CTMRG
# --------------------------------------------------------------------

E_ref, g_ref = energy_gradient(psi, env, ref_boundary_alg, ref_gradient_alg)
E_trial, g_trial = energy_gradient(psi, env, boundary_alg, gradient_alg)

@show abs(E_trial - E_ref) / abs(E_ref)
@show norm(g_ref - g_trial) / norm(g_ref)
