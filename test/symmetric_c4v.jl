"""
Testing root-differentation gradients for C4v CTMRG contraction.
"""

using Test
using Random
using PEPSKit
using TensorKit
using Zygote
using OptimKit
using KrylovKit
using Accessors
using ImplicitDifferentiationPEPS

using PEPSKit: hook_pullback, peps_retract, real_inner, peps_normalize

sd = 42039482049

## Set up test
# ------------

steps = -0.01:0.005:0.01
optimtest_tol = 1.0e-3
comp_tol = 1.0e-5

symm = RotateReflect() # full rotation and Hermitian reflection invariance

D = 3
χ = 16

boundary_tol = 1.0e-12
boundary_maxiter = 500
boundary_verbosity = 2

fpgrad_tol = 1.0e-8
fpgrad_maxiter = 5
fpgrad_verbosity = 2

models = [
    heisenberg_XYZ_c4v(InfiniteSquare()),
    transverse_field_ising_c4v(InfiniteSquare()),
]
names = ["Heisenberg", "Ising"]
Pspaces = [ComplexSpace(2), ComplexSpace(2)]
Vspaces = [ComplexSpace(D), ComplexSpace(D)]
Espaces = [ComplexSpace(χ), ComplexSpace(χ)]
Ts = [Float64, ComplexF64]

boundary_algs = [
    C4vCTMRG(;
        tol = boundary_tol,
        maxiter = boundary_maxiter,
        verbosity = boundary_verbosity,
        projector_alg = :c4v_eigh,
    ),
    C4vCTMRG(;
        tol = boundary_tol,
        maxiter = boundary_maxiter,
        verbosity = boundary_verbosity,
        projector_alg = :c4v_qr,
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
        iterscheme = :implicit_expanded,
        solver_alg = KrylovKit.GMRES(;
            tol = fpgrad_tol, maxiter = fpgrad_maxiter, verbosity = fpgrad_verbosity
        ),
    ),
]

## Check Optimkit.optimtest and direct gradient comparisons
# ---------------------------------------------------------

@testset "C4v implicit gradients for $(names[i]) model" verbose = true for i in
    eachindex(
        models
    )
    H = models[i]
    P = Pspaces[i]
    Vpeps = Vspaces[i]
    Venv = Espaces[i]

    foreach(Ts) do T
        # initialization
        Random.seed!(sd)
        psi = InfinitePEPS(randn, T, P, Vpeps, Vpeps)
        dir = InfinitePEPS(randn, T, P, Vpeps, Vpeps)
        psi = peps_normalize(symmetrize!(psi, symm))
        dir = peps_normalize(symmetrize!(dir, symm))
        e0 = initialize_random_c4v_env(psi, Venv)
        H′ = T <: Real ? real(H) : H

        @testset "optimtest for T=$(T), boundary_alg=$(nameof(typeof(boundary_alg))), gradient_alg=$(typeof(gradient_alg))" for (
                boundary_alg, gradient_alg,
            ) in Iterators.product(
                boundary_algs, gradient_algs
            )
            Teigh = typeof(boundary_alg.projector_alg.decomposition_alg.fwd_alg)
            @info "OptimKit.optimtest of T=$(T), boundary_alg=$(nameof(typeof(boundary_alg))) with eigh=$Teigh, gradient_alg=$(typeof(gradient_alg)) on $(names[i])"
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
                    return cost_function(ψ, env´, H′)
                end
                g = only(gs)
                symmetrize!(g, symm)
                return E, g
            end
            @test dfs1 ≈ dfs2 atol = optimtest_tol
        end

        foreach(boundary_algs) do boundary_alg

            env0, = leading_boundary(e0, psi, boundary_alg)

            boundary_alg′ = @set boundary_alg.miniter = 30 # large miniter to satisfy characteristic equations
            E_ref, g_ref = Zygote.withgradient(psi) do ψ
                env, = hook_pullback(
                    leading_boundary, env0, ψ, boundary_alg′; alg_rrule = nothing
                )
                return cost_function(ψ, env, H′)
            end
            g_ref = only(g_ref)
            # TODO: figure out why this is not symmetric in the first place
            symmetrize!(g_ref, symm)

            @testset "Direct comparison for boundary_alg=$(nameof(typeof(boundary_alg))), gradient_alg=$(typeof(gradient_alg))" for gradient_alg in gradient_algs

                Teigh = typeof(boundary_alg.projector_alg.decomposition_alg.fwd_alg)
                @info "Direct gradient comparison of boundary_alg=$(nameof(typeof(boundary_alg))) with eigh=$Teigh, gradient_alg=$(typeof(gradient_alg)) on $(names[i])"
                H′ = T <: Real ? real(H) : H

                E_trial, g_trial = Zygote.withgradient(psi) do ψ
                    env, = hook_pullback(
                        leading_boundary, env0, ψ, boundary_alg; alg_rrule = gradient_alg
                    )
                    return cost_function(ψ, env, H′)
                end
                g_trial = only(g_trial)
                # TODO: figure out why this is not symmetric in the first place
                symmetrize!(g_trial, symm)

                @test norm(g_ref - g_trial) / norm(g_ref) < comp_tol
            end
        end
    end
end
