"""
Demonstration of PEPS optimization for a Fermi-Hubbard model with a 2x2 unit cell,
in the Mott-insulating phase.

Uses asymmetric CTMRG with block-Krylov projectors and the preconditioned implicit gradient, tested
against dense CTMRG with the fixed-point gradient.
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

using MPSKit: add_physical_charge
using PEPSKit: hook_pullback, peps_retract, real_inner, peps_normalize
using ImplicitDifferentiationPEPS: with_fresh_block_state

sd = 42039482049

## Set up
# -------

## Spaces, sizes, parameters and symmetries

Lx = 2
Ly = 2

t = 1.0
U = 8.0

D = 1
χ = 2

fermion = fℤ₂
particle_symmetry = U1Irrep
spin_symmetry = Trivial
S = fermion ⊠ particle_symmetry
Saux = S((1, 1)) # half filling

## Algorithm settings

boundary_tol = 1.0e-10
boundary_maxiter = 500
boundary_verbosity = 2

gradient_tol = 1.0e-8
gradient_verbosity = 2
gradient_maxiter = 5
gradient_krylovdim = 20

optimizer_tol = 1.0e-5
optimizer_maxiter = 50
optimizer_verbosity = 3
optimizer_memory = 64

reuse_env = true
symmetrization = nothing

## Instantiate algorithms

# partial algorithms
gradient_solver_alg = GMRES(;
    tol = gradient_tol,
    maxiter = gradient_maxiter,
    verbosity = gradient_verbosity,
    krylovdim = gradient_krylovdim,
)

# block-Krylov CTMRG with the preconditioned implicit gradient
boundary_alg = SimultaneousCTMRG(;
    tol = boundary_tol,
    verbosity = boundary_verbosity,
    maxiter = boundary_maxiter,
    decomposition_alg = SVDAdjoint(; fwd_alg = BlockKrylovSVD()),
)
gradient_alg = ExperimentalImplicitGradient(;
    solver_alg = gradient_solver_alg,
    preconditioner = :CTMRGDeflation,
)

# reference: dense CTMRG with the fixed-point gradient
ref_boundary_alg = SimultaneousCTMRG(;
    tol = boundary_tol,
    verbosity = boundary_verbosity,
    maxiter = boundary_maxiter,
)
ref_gradient_alg = FixedPointGradient(;
    solver_alg = gradient_solver_alg,
)

# optimization
optimizer_alg = LBFGS(
    optimizer_memory;
    gradtol = optimizer_tol,
    verbosity = optimizer_verbosity,
    maxiter = optimizer_maxiter
)


## Instantiate spaces

lattice = InfiniteSquare(Lx, Ly)

Vpeps = Vect[S]((0, 0) => 2 * D, (1, 1) => D, (1, -1) => D)
Venv = Vect[S](
    (0, 0) => 4 * χ, (1, -1) => 2 * χ, (1, 1) => 2 * χ, (0, 2) => χ, (0, -2) => χ
)

H₀ = hubbard_model(ComplexF64, particle_symmetry, spin_symmetry, lattice; t, U)
H = add_physical_charge(H₀, fill(Saux, size(lattice)...))

P = physicalspace(H)
Vpeps = fill(Vpeps, size(lattice)...)
Venv = fill(Venv, size(lattice)...)

# energy and gradient, each block-Krylov run from a fresh decomposition state
function energy_gradient(psi, env, boundary_alg, gradient_alg)
    alg = with_fresh_block_state(boundary_alg)
    E, gs = Zygote.withgradient(psi) do ψ
        env´, = hook_pullback(leading_boundary, env, ψ, alg; alg_rrule = gradient_alg)
        return cost_function(ψ, env´, H)
    end
    return E, only(gs)
end


# Initialization
# --------------

Random.seed!(sd)

psi = peps_normalize(InfinitePEPS(P, Vpeps, Vpeps))
dir = peps_normalize(InfinitePEPS(P, Vpeps, Vpeps))

env0 = CTMRGEnv(psi, Venv)


# Test stage 0: compare the block-Krylov contraction to the dense one
# -------------------------------------------------------------------

env, = leading_boundary(env0, psi, with_fresh_block_state(boundary_alg))
env_ref, = leading_boundary(env0, psi, ref_boundary_alg)

E = cost_function(psi, env, H)
E_ref = cost_function(psi, env_ref, H)
@show abs(E - E_ref) / abs(E_ref)
@test E ≈ E_ref rtol = 1.0e-8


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

E_ref, g_ref = energy_gradient(psi, env, ref_boundary_alg, ref_gradient_alg)
E_trial, g_trial = energy_gradient(psi, env, boundary_alg, gradient_alg)

@show abs(E_trial - E_ref) / abs(E_ref)
@show norm(g_ref - g_trial) / norm(g_ref)


# Test stage 3: full optimization
# -------------------------------

psi_final, env_final, E, = fixedpoint(
    H, psi, env;
    boundary_alg = with_fresh_block_state(boundary_alg), gradient_alg, optimizer_alg, reuse_env, symmetrization,
)
@show E
