"""
Testing root-differentiation gradients for symmetric contraction algorithms.
"""

using Test
using Random
using LinearAlgebra
using PEPSKit
using TensorKit
using Zygote
using OptimKit
using KrylovKit
using QuadGK
using ImplicitDifferentiationPEPS

using PEPSKit: hook_pullback, peps_retract, real_inner

# asymmetric CTMRG environment with the corner and edges of a C4v-symmetric one
_asymmetric_env(C, E) = (env = C4vCTMRGEnv(C, E); CTMRGEnv(fill(only(env.corners), 4, 1, 1), env.edges))

include(joinpath(@__DIR__, "models.jl"))

sd = 42039482049

## Set up test
# ------------

steps = -0.01:0.005:0.01
optimtest_tol = 1.0e-3
comp_tol = 1.0e-5

symm = RotateReflect() # full rotation and Hermitian reflection invariance

D = 2
χ = 20

boundary_tol = 1.0e-12
boundary_maxiter = 1000
boundary_verbosity = 2

fpgrad_tol = 1.0e-8
fpgrad_verbosity = 2
fpgrad_maxiter = 5
fpgrad_krylovdim = 20

Vpeps = ComplexSpace(D)
Venv = ComplexSpace(χ)

boundary_algs = [
    SymmetricPullingThrough(;
        tol = boundary_tol,
        verbosity = boundary_verbosity,
        maxiter = boundary_maxiter,
    ),
    SymmetricBoundaryMPS(;
        tol = boundary_tol,
        verbosity = boundary_verbosity,
        maxiter = boundary_maxiter,
    ),
]

# map symmetric boundary MPS environment to the form expected by the contraction algorithm
_initial_env(::SymmetricPullingThrough, e0) = (e0.C, e0.AL)
_initial_env(::SymmetricBoundaryMPS, e0) = e0

gradient_algs = [
    ExperimentalImplicitGradient(;
        solver_alg = KrylovKit.GMRES(;
            tol = fpgrad_tol,
            maxiter = fpgrad_maxiter,
            verbosity = fpgrad_verbosity,
            krylovdim = fpgrad_krylovdim,
        ),
    ),
]

# some things for CTMRG comparison
ctmrg_boundary_alg = SimultaneousCTMRG(;
    tol = boundary_tol,
    verbosity = boundary_verbosity,
    maxiter = boundary_maxiter,
)
ctmrg_gradient_alg = FixedPointGradient(;
    solver_alg = KrylovKit.GMRES(;
        tol = fpgrad_tol,
        maxiter = fpgrad_maxiter,
        verbosity = fpgrad_verbosity,
        krylovdim = fpgrad_krylovdim,
    ),
)

# Test stage 0: setup
# -------------------

T = 0.85 * (2 / log(1 + sqrt(2))) # 0.85 * Tc
beta = 1 / T
O, M, E = classical_ising(; beta)
Z = InfinitePartitionFunction(O)
n = InfiniteSquareNetwork(Z)

function _cost_function(pf, env, E)
    num = PEPSKit.contract_local_tensor((1, 1), E, env, PEPSKit.scheduler_allocator(E))
    den = PEPSKit._contract_site((1, 1), InfiniteSquareNetwork(pf), env, PEPSKit.scheduler_allocator(pf))
    return real(num / den)
end

function pf_retract(x, η, α)
    pf = x[1]
    env = deepcopy(x[2])

    retractions = PEPSKit.norm_preserving_retract.(PEPSKit.unitcell(pf), PEPSKit.unitcell(η), α)
    pf´ = InfinitePartitionFunction(map(first, retractions))
    ξ = InfinitePartitionFunction(map(last, retractions))

    return (pf´, env), ξ
end


# Test stage 1: the actual test
# -----------------------------

# initialization
Random.seed!(sd)
dir = InfinitePartitionFunction(randn, ComplexF64, Vpeps)
symmetrize!(dir, symm)
# try to initialize all environments from the same tensors
e0 = C4vBoundaryMPSEnv(Z, Venv)
AL0, AR0, C0, GL0, GR0 = e0.AL, e0.AR, e0.C, e0.GL, e0.GR
ctmrg_env0 = _asymmetric_env(C0, AL0)

en_ref, g_ref = Zygote.withgradient(Z) do ψ
    ctmrg_env, = hook_pullback(
        leading_boundary, ctmrg_env0, ψ, ctmrg_boundary_alg; alg_rrule = ctmrg_gradient_alg
    )
    return _cost_function(ψ, ctmrg_env, E)
end
g_ref = only(g_ref)
symmetrize!(g_ref, symm)

@testset "Symmetric implicit gradients for classical ising model using boundary_alg=$(typeof(boundary_alg)), gradient_alg=$(typeof(gradient_alg))" for (
        boundary_alg, gradient_alg,
    ) in Iterators.product(
        boundary_algs, gradient_algs
    )

    # fix type
    e00 = _initial_env(boundary_alg, e0)

    # contract and compare free energy and magnetization
    env0, info = leading_boundary(e00, Z, boundary_alg)

    ## Check observables
    λ = network_value(n, env0)
    m = PEPSKit.contract_local_tensor((1, 1), M, env0, PEPSKit.scheduler_allocator(M)) / PEPSKit.contract_local_tensor((1, 1), O, env0, PEPSKit.scheduler_allocator(O))
    e = PEPSKit.contract_local_tensor((1, 1), E, env0, PEPSKit.scheduler_allocator(E)) / PEPSKit.contract_local_tensor((1, 1), O, env0, PEPSKit.scheduler_allocator(O))
    f_exact, m_exact, e_exact = classical_ising_exact(; beta)
    @info "Exact energy = $(e_exact)."

    # should be real-ish
    @test abs(imag(λ)) < 1.0e-4
    @test abs(imag(m)) < 1.0e-4
    @test abs(imag(e)) < 1.0e-4

    # should match exact solution
    @test -log(λ) / beta ≈ f_exact rtol = 1.0e-4
    @test abs(m) ≈ abs(m_exact) rtol = 1.0e-4
    @info "Evaluated energy = $(e)."
    @test e ≈ e_exact rtol = 1.0e-1 # accuracy limited by bond dimension and maxiter

    ## OptimKit.optimtest
    alphas, fs, dfs1, dfs2 = OptimKit.optimtest(
        (Z, env0),
        dir;
        alpha = steps,
        retract = pf_retract,
        inner = real_inner,
    ) do (pf, env)
        en, gs = Zygote.withgradient(pf) do ψ
            env´, = hook_pullback(
                leading_boundary, env, ψ, boundary_alg; alg_rrule = gradient_alg
            )
            return _cost_function(ψ, env´, E)
        end
        g = only(gs)
        symmetrize!(g, symm)
        return en, g
    end
    @test dfs1 ≈ dfs2 atol = optimtest_tol

    ## Direct comparison
    en_trial, g_trial = Zygote.withgradient(Z) do ψ
        env, = hook_pullback(
            leading_boundary, e00, ψ, boundary_alg; alg_rrule = gradient_alg,
        )
        return _cost_function(ψ, env, E)
    end
    g_trial = only(g_trial)
    symmetrize!(g_trial, symm)

    @test norm(g_ref - g_trial) / norm(g_ref) < comp_tol
end
