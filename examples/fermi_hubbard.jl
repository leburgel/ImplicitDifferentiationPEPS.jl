"""
Demonstration of PEPS optimization for a Fermi-Hubbard model with a 2x2 unit cell,
in the Mott-insulating phase.

Uses asymmetric CTMRG contraction with root-differentiation gradients.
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

using MPSKit: add_physical_charge
using PEPSKit: hook_pullback, peps_retract, real_inner, peps_normalize, iterscheme
using PEPSKit: ctmrg_iteration, compute_gauge_fix_gauge, fix_phases, fix_relative_phases, ScramblingEnvGauge, sdiag_pow
using ImplicitDifferentiationPEPS: check_asymmetric_environment, generate_asymmetric_characteristic_equation
using ImplicitDifferentiationPEPS: remove_inverse_roots, absorb_inverse_roots

sd = 42039482049

## Set up
# -------

## Spaces, sizes, parameters and symmetries

Lx = 2
Ly = 2

t = 1.0
U = 8.0

D = 1
χ = 1

fermion = fℤ₂
particle_symmetry = U1Irrep
spin_symmetry = Trivial
S = fermion ⊠ particle_symmetry
Saux = S((1, 1)) # half filling

## Switchable things

# boundary MPS algorithm
boundary_alg_type = SimultaneousCTMRG
# boundary_alg_type = SequentialCTMRG

# gradient scheme
gradient_iterscheme = :implicit
# gradient_iterscheme = :implicit_sparse
# gradient_iterscheme = :fixed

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

# boundary
boundary_alg = boundary_alg_type(;
    tol = boundary_tol,
    verbosity = boundary_verbosity,
    maxiter = boundary_maxiter,
)

# gradient
gradient_alg = LinSolver(;
    solver_alg = gradient_solver_alg,
    iterscheme = gradient_iterscheme,
)

# optimization
LBFGS(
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


# Initialization
# --------------

Random.seed!(sd)

psi = peps_normalize(InfinitePEPS(P, Vpeps, Vpeps))
dir = peps_normalize(InfinitePEPS(P, Vpeps, Vpeps))
n = InfiniteSquareNetwork(psi)

env0 = CTMRGEnv(psi, Venv)

env, = leading_boundary(env0, psi, boundary_alg)


# Test stage 0: test validity of unit cell characteristic equations
# -----------------------------------------------------------------

# gauge fix the converged environment
env_conv, info = ctmrg_iteration(InfiniteSquareNetwork(psi), env, boundary_alg)
signs, corner_phases, edge_phases = compute_gauge_fix_gauge(env_conv, env, ScramblingEnvGauge())
env_fixed = fix_phases(env_conv, signs, corner_phases, edge_phases)
S = normalize.(info.S)
U, V = fix_relative_phases(info.U, info.V, signs)

# verify element-wise convergence of environment tensors and SVD
check_asymmetric_environment(psi, env, U, S, V; tol = 5.0e1 * boundary_alg.tol);

## characteristic equations based on sparse SVD mapping (C, E, U, S, V) -> (ΔC, ΔE, ΔU, ΔS, ΔV)
# singular value removal/absorption for corners & edges
C′, E′ = remove_inverse_roots(env.corners, env.edges, S)
C″, E″ = absorb_inverse_roots(C′, E′, S)
@test all(C″ .≈ env.corners)
@test all(E″ .≈ env.edges)

# prepare quantities for characteristic equation generation and evaluation
s = TensorMap.(S)
if real(scalartype(psi)) != scalartype(psi)
    s = complex.(s)
end
UL = left_null.(U)
VR = right_null.(V)
u = map(zip(U, UL)) do (Uc, ULc)
    return zeros(scalartype(Uc), MPSKit._lastspace(ULc)' ← MPSKit._lastspace(Uc)')
end
v = map(zip(V, VR)) do (Vc, VRc)
    return zeros(scalartype(Vc), MPSKit._firstspace(Vc) ← MPSKit._firstspace(VRc))
end
is = sdiag_pow.(s, -1);

# check if characteristic equations are actually satisfied
F = generate_asymmetric_characteristic_equation(is, U, V, UL, VR, Val(iterscheme(gradient_alg)));
FS = F(psi, C′, E′, u, s, v)
F_nrms = norm.(FS)
@show F_nrms
@test !any(F_nrms .> 1.0e2 * boundary_alg.tol)


# Test stage 1: Finite difference test with OptimKit.optimtest
# ------------------------------------------------------------

steps = -0.01:0.005:0.01

alphas, fs, dfs1, dfs2 = OptimKit.optimtest(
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


# Test stage 2: compare to black-box CTMRG gradient directly
# ----------------------------------------------------------

E_ref, g_ref = Zygote.withgradient(psi) do ψ
    env, = hook_pullback(
        leading_boundary, env0, ψ, boundary_alg; alg_rrule = nothing
    )
    return cost_function(ψ, env, H)
end
g_ref = only(g_ref)

E_trial, g_trial = Zygote.withgradient(psi) do ψ
    env, = hook_pullback(
        leading_boundary, env0, ψ, boundary_alg; alg_rrule = gradient_alg,
    )
    return cost_function(ψ, env, H)
end
g_trial = only(g_trial)

@show norm(g_ref - g_trial) / norm(g_ref)


# Test stage 3: full optimization
# -------------------------------

psi_final, env_final, E, = fixedpoint(
    H, psi, env;
    boundary_alg, gradient_alg, optimizer_alg, reuse_env, symmetrization,
)
@show E
