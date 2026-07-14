"""
Testing root differentiation gradients for asymmetric CTMRG contraction with non-trivial
unit cells.
"""

using Test
using Random
using PEPSKit
using TensorKit
using Zygote
using OptimKit
using KrylovKit
using ImplicitDifferentiationPEPS

using PEPSKit: hook_pullback, peps_retract, real_inner, peps_normalize

sd = 42039482048

## Set up test
# ------------

steps = -0.01:0.005:0.01
optimtest_tol = 1.0e-3
comp_tol = 1.0e-3

D = 2
χ = 20

boundary_tol = 1.0e-12
boundary_maxiter = 200
boundary_verbosity = 2

fpgrad_tol = 1.0e-8
fpgrad_verbosity = 2
fpgrad_maxiter = 5

unitcell = (3, 3)
models = [
    heisenberg_XYZ(InfiniteSquare(unitcell...)),
    transverse_field_ising(InfiniteSquare(unitcell...)),
]
names = ["Heisenberg", "Ising"]
Pspaces = [fill(ComplexSpace(2), unitcell), fill(ComplexSpace(2), unitcell)]
Vspaces = [fill(ComplexSpace(D), unitcell), fill(ComplexSpace(D), unitcell)]
Espaces = [fill(ComplexSpace(χ), unitcell), fill(ComplexSpace(χ), unitcell)]

boundary_algs = [
    SimultaneousCTMRG(;
        tol = boundary_tol,
        verbosity = boundary_verbosity,
        maxiter = boundary_maxiter,
        decomposition_alg = SVDAdjoint(; rrule_alg = :trunc) # use MAK svd_trunc! pullback as trial
    ),
]

gradient_algs = [
    LinSolver(;
        iterscheme = :implicit,
        solver_alg = KrylovKit.GMRES(;
            tol = fpgrad_tol, maxiter = fpgrad_maxiter, verbosity = fpgrad_verbosity
        ),
    ),
    LinSolver(;
        iterscheme = :implicit_sparse,
        solver_alg = KrylovKit.GMRES(;
            tol = fpgrad_tol, maxiter = fpgrad_maxiter, verbosity = fpgrad_verbosity
        ),
    ),
]

# some things for comparison
boundary_alg_ref = SimultaneousCTMRG(;
    tol = boundary_tol,
    verbosity = boundary_verbosity,
    maxiter = boundary_maxiter,
)
gradient_alg_nested = LinSolver(;
    iterscheme = :fixed,
    solver_alg = KrylovKit.GMRES(;
        tol = fpgrad_tol, maxiter = fpgrad_maxiter, verbosity = fpgrad_verbosity
    ),
)


## Check Optimkit.optimtest and direct gradient comparisons
# ---------------------------------------------------------

@testset "Asymmetric unit cell implicit gradients for $(names[i]) model" verbose = true for i in
    eachindex(
        models
    )
    H = models[i]
    P = Pspaces[i]
    Vpeps = Vspaces[i]
    Venv = Espaces[i]

    # initialization
    Random.seed!(sd)
    psi = peps_normalize(InfinitePEPS(P, Vpeps, Vpeps))
    dir = peps_normalize(InfinitePEPS(P, Vpeps, Vpeps))
    e0 = CTMRGEnv(psi, Venv)

    E_ref, g_ref = Zygote.withgradient(psi) do ψ
        env′, = hook_pullback(
            leading_boundary, e0, ψ, boundary_alg_ref; alg_rrule = nothing
        )
        return cost_function(ψ, env′, H)
    end
    g_ref = only(g_ref)

    @testset "optimtest for boundary_alg=$(nameof(typeof(boundary_alg))), gradient_alg=$(typeof(gradient_alg))" for (
            boundary_alg, gradient_alg,
        ) in Iterators.product(
            boundary_algs, gradient_algs
        )
        @info "OptimKit.optimtest of boundary_alg=$(nameof(typeof(boundary_alg))), gradient_alg=$(typeof(gradient_alg)) on $(names[i])"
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
            return E, g
        end
        @test dfs1 ≈ dfs2 atol = optimtest_tol
    end

    @testset "Direct comparison for boundary_alg=$(nameof(typeof(boundary_alg))), gradient_alg=$(typeof(gradient_alg))" for (
            boundary_alg, gradient_alg,
        ) in Iterators.product(
            boundary_algs, gradient_algs
        )
        @info "Direct gradient comparison of boundary_alg=$(nameof(typeof(boundary_alg))), gradient_alg=$(typeof(gradient_alg)) on $(names[i])"

        E_nested, g_nested = Zygote.withgradient(psi) do ψ
            env′, = hook_pullback(
                leading_boundary, e0, ψ, boundary_alg; alg_rrule = gradient_alg_nested
            )
            return cost_function(ψ, env′, H)
        end
        g_nested = only(g_nested)

        E_unnested, g_unnested = Zygote.withgradient(psi) do ψ
            env′, = hook_pullback(
                leading_boundary, e0, ψ, boundary_alg; alg_rrule = gradient_alg,
            )
            return cost_function(ψ, env′, H)
        end
        g_unnested = only(g_unnested)

        @test norm(g_ref - g_unnested) / norm(g_ref) < comp_tol
        @test norm(g_nested - g_unnested) / norm(g_nested) < comp_tol
    end
end
