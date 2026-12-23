#
# Optimization for symmetric contraction methods
#

function _rrule(
        gradmode::ExperimentalImplicitGradient,
        config::RuleConfig,
        ::typeof(MPSKit.leading_boundary),
        env0::SymmetricEnv,
        state,
        alg::SymmetricContractionAlgorithm;
        kwargs...,
    )
    _check_plain_implicit(gradmode, alg)

    env, info = leading_boundary(env0, state, alg)
    C, E = env
    U = info.U

    n = InfiniteSquareNetwork(state)

    # PEPSKit's hand-written pullbacks of the characteristic equations at their root
    FS, hand_env, hand_state = c4v_characteristic_pullbacks(
        n, C, E, U, PEPSKit.scheduler_allocator(state); projector_alg = C4vEighProjector()
    )

    # check if characteristic equations are actually satisfied, without the inverse corner in the
    # projector equation
    F_nrms = PEPSKit.characteristic_residual_norms(C4vEighProjector(), FS, C)
    any(F_nrms .> 1.0e2 * _tol(alg))  &&
        @warn "Characteristic equations not satisfied, still using the gradient: $F_nrms"

    # environment and isometry pullback, and state pullback
    vjp_env(x) = hand_env(x)
    vjp_state(x) = hand_state(x)

    # use this to define the full pullback
    function leading_boundary_pullback(Δx_)
        Δself = NoTangent()
        Δenv₀ = ZeroTangent()
        Δalg = NoTangent()

        Δenv, Δinfo = unthunk.(Δx_)
        ΔC, ΔE = unthunk.(Δenv)
        ΔU = isa(Δinfo.U, AbstractZero) ? zerovector(U) : unthunk(Δinfo.U)

        # apply Hermitian projectors to edge and corner cotangents
        ΔE = project_hermitian(ΔE)
        ΔC = project_hermitian(ΔC)

        # get (unused) cotangents
        Δu = ΔU - U * (U' * ΔU)
        norm(Δu) < 1.0e4 * _tol(alg) || @warn "Nonzero Δu cotangent: norm(Δu)=$(norm(Δu))"

        # solve linear problem to invert environment pullback
        Δb = (ΔC, ΔE, Δu)
        Δa, info = reallinsolve(vjp_env, Δb, Δb, gradmode.solver_alg)
        if gradmode.solver_alg.verbosity > 0 && info.converged != 1
            @warn(
                "implicit gradient computation reached maximal number of iterations:", info
            )
        end
        # check if the linear problem actually converged
        linres = _residual_norm(vjp_env, Δa, Δb, info, gradmode.solver_alg)
        if linres > 1.0e2 * gradmode.solver_alg.tol
            msg = "implicit gradient computation did not actually converge:"
            msg *= "\n  ‖ b - A x ‖ = $(linres)"
            @warn msg
        end

        # then plug it into the state pullback to get the state cotangent
        Δstate = (-1) * vjp_state(Δa)

        # TODO: enforce symmetries on the resuting state cotangent?
        Δstate = project_symmetric!(Δstate)

        return Δself, Δenv₀, Δstate, Δalg
    end

    return ((C, E), info), leading_boundary_pullback
end
