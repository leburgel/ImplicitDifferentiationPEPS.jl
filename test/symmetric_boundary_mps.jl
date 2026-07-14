"""
Testing root-differentiation gradients for symmetric boundary MPS contraction.
"""

using Test
using Random
using PEPSKit
using MPSKit
using TensorKit
using Zygote
using OptimKit
using KrylovKit
using ImplicitDifferentiationPEPS

using PEPSKit: hook_pullback, peps_retract, real_inner, peps_normalize

sd = 42039482049

## Set up test
# ------------

steps = -0.005:0.005:0.005
optimtest_tol = 1.0e-3
comp_tol = 1.0e-5

symm = RotateReflect() # full rotation and Hermitian reflection invariance

D = 3
χ = 20

boundary_tol = 1.0e-10
boundary_maxiter = 500
boundary_verbosity = 2

fpgrad_tol = 1.0e-6
fpgrad_verbosity = 2
fpgrad_krylovdim = 50
fpgrad_maxiter = 5

models = [
    heisenberg_XYZ(InfiniteSquare()),
    transverse_field_ising(InfiniteSquare()),
]
names = ["Heisenberg", "Ising"]
Pspaces = [ComplexSpace(2), ComplexSpace(2)]
Vspaces = [ComplexSpace(D), ComplexSpace(D)]
Espaces = [ComplexSpace(χ), ComplexSpace(χ)]

boundary_algs = [
    SymmetricBoundaryMPS(;
        tol = boundary_tol,
        verbosity = boundary_verbosity,
        maxiter = boundary_maxiter,
    ),
    SymmetricBoundaryMPS(
        GradientGrassmann(;
            tol = boundary_tol,
            verbosity = boundary_verbosity,
            maxiter = boundary_maxiter,
        )
    ),
    SymmetricBoundaryMPS(
        VOMPS(;
            tol = boundary_tol,
            verbosity = boundary_verbosity,
            maxiter = boundary_maxiter,
        )
    ),
]

gradient_algs = [
    LinSolver(;
        solver_alg = KrylovKit.GMRES(;
            tol = fpgrad_tol, maxiter = fpgrad_maxiter, verbosity = fpgrad_verbosity
        ),
        iterscheme = :implicit,
    ),
    LinSolver(;
        solver_alg = KrylovKit.GMRES(;
            tol = fpgrad_tol, maxiter = fpgrad_maxiter, verbosity = fpgrad_verbosity
        ),
        iterscheme = :fixed,
    ),
]

# some things for CTMRG comparison
ctmrg_boundary_alg = SimultaneousCTMRG(;
    tol = boundary_tol,
    verbosity = boundary_verbosity,
    maxiter = boundary_maxiter,
)
ctmrg_gradient_alg = LinSolver(;
    iterscheme = :fixed,
    solver_alg = KrylovKit.GMRES(;
        tol = fpgrad_tol, maxiter = fpgrad_maxiter, verbosity = fpgrad_verbosity
    ),
)


## Check Optimkit.optimtest and direct gradient comparisons
# ---------------------------------------------------------

@testset "Symmetric boundary MPS (implicit and fixed-point) gradients for $(names[i]) model" verbose = true for i in
    eachindex(
        models
    )
    H = models[i]
    P = Pspaces[i]
    Vpeps = Vspaces[i]
    Venv = Espaces[i]

    # initialization
    Random.seed!(sd)
    psi = InfinitePEPS(P, Vpeps, Vpeps)
    dir = InfinitePEPS(P, Vpeps, Vpeps)
    psi = peps_normalize(symmetrize!(psi, symm))
    dir = peps_normalize(symmetrize!(dir, symm))
    e0 = symmetric_boundary_mps_environment(psi, Venv)
    ctmrg_env0 = CTMRGEnv(psi, Venv)

    E_ref, g_ref = Zygote.withgradient(psi) do ψ
        ctmrg_env, = hook_pullback(
            leading_boundary, ctmrg_env0, ψ, ctmrg_boundary_alg; alg_rrule = ctmrg_gradient_alg
        )
        return cost_function(ψ, ctmrg_env, H)
    end
    g_ref = only(g_ref)
    symmetrize!(g_ref, symm)

    @testset "optimtest for boundary_alg=$(typeof(boundary_alg)), gradient_alg=$(typeof(gradient_alg))" for (
            boundary_alg, gradient_alg,
        ) in Iterators.product(
            boundary_algs, gradient_algs
        )

        # filter ones that make no sense
        (PEPSKit.iterscheme(gradient_alg) == :fixed && isa(boundary_alg, SymmetricBoundaryMPS{<:GradientGrassmann})) && continue

        @info "OptimKit.optimtest of boundary_alg=$(typeof(boundary_alg)), gradient_alg=$(typeof(gradient_alg)) on $(names[i])"
        env0, = leading_boundary(e0, psi, boundary_alg)
        alphas, fs, dfs1, dfs2 = OptimKit.optimtest(
            (psi, env0),
            dir;
            alpha = steps,
            retract = peps_retract,
            inner = real_inner,
        ) do (peps, env)
            E, gs = Zygote.withgradient(peps) do ψ
                env´, = hook_pullback(
                    leading_boundary, env, ψ, boundary_alg; alg_rrule = gradient_alg
                )
                return cost_function(ψ, env´, H)
            end
            g = only(gs)
            symmetrize!(g, symm)
            return E, g
        end
        @test dfs1 ≈ dfs2 atol = optimtest_tol
    end

    @testset "Direct comparison for boundary_alg=$(typeof(boundary_alg)), gradient_alg=$(typeof(gradient_alg))" for (
            boundary_alg, gradient_alg,
        ) in Iterators.product(
            boundary_algs, gradient_algs
        )

        # filter ones that make no sense
        (PEPSKit.iterscheme(gradient_alg) == :fixed && isa(boundary_alg, SymmetricBoundaryMPS{<:GradientGrassmann})) && continue

        @info "Direct gradient comparison of boundary_alg=$(typeof(boundary_alg)), gradient_alg=$(typeof(gradient_alg)) on $(names[i])"

        E_trial, g_trial = Zygote.withgradient(psi) do ψ
            env, = hook_pullback(
                leading_boundary, e0, ψ, boundary_alg; alg_rrule = gradient_alg,
            )
            return cost_function(ψ, env, H)
        end
        g_trial = only(g_trial)
        symmetrize!(g_trial, symm)

        @test norm(g_ref - g_trial) / norm(g_ref) < comp_tol
    end
end
