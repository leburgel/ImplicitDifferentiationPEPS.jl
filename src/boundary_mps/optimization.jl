#
# Root differentiation for boundary MPS contraction methods, for any unit cell
#

# the single boundary MPS of `SymmetricBoundaryMPS` is a 1×1 unit cell (`_c4v_matrices`)

#
# Shared pieces
#

# cotangents with the structure of `x`, with missing entries replaced by zeros
_zero_like(x::Union{Tuple, AbstractArray}) = map(_zero_like, x)
_zero_like(x::BoundaryMPSEnvs) = _zero_like(_unpack(x))
_zero_like(x) = zerovector(x)
_sanitize(Δ, x) = _sanitize_unthunked(unthunk(Δ), x)
_sanitize_unthunked(::Union{Nothing, AbstractZero}, x) = _zero_like(x)
_sanitize_unthunked(Δ::Union{Tuple, AbstractArray}, x::Union{Tuple, AbstractArray}) = map(_sanitize, Δ, x)
_sanitize_unthunked(Δ::Tangent, x::Tuple) = _sanitize(ChainRulesCore.backing(Δ), x)
# the cotangent of an environment as the tuple of the cotangents of its fields, in the order of `_unpack`
function _sanitize_unthunked(Δ::Union{Tangent, NamedTuple}, x::BoundaryMPSEnvs)
    return map((f, y) -> _sanitize(getproperty(Δ, f), y), fieldnames(typeof(x)), _unpack(x))
end
_sanitize_unthunked(Δ, x) = Δ

# the cotangents of the isometries in the parametrization of the characteristic equations
_perp_cotangents(AL, AR, ΔAL, ΔAR) = (
    map(_perp_left, AL, ΔAL),
    map((A, Δ) -> _perp_right(repartition_right(A), repartition_right(Δ)), AR, ΔAR),
)
# the variables of the characteristic equations at the root, (l, r) = 0
_isometry_variables(AL, AR) = (map(zerovector, AL), map(A -> zerovector(repartition_right(A)), AR))

_network(state, rotate::Bool) = rotate ? bottom_network(InfiniteSquareNetwork(state)) : InfiniteSquareNetwork(state)

# The isometry equations carry the inverse bonds as a preconditioner, so the check undoes it and
# compares ‖F1[r, c] C[r, c]‖ and ‖C[r, c - 1] F2[r, c]‖ with the tolerance. `bonds` lists, per
# boundary MPS, the positions of its isometry residuals, its bonds and the map to their frame.
function _residual_norms(FS, bonds)
    nrms = Any[map(norm, F) for F in FS]
    for (il, ir, C, frame) in bonds
        Fl, Fr = frame(FS[il]), frame(FS[ir])
        nrms[il] = map((f, c) -> norm(f * c), Fl, C)
        nrms[ir] = _cellmap((r, c) -> norm(_at(C, r, c - 1) * Fr[r, c]), size(C))
    end
    return map(maximum, Tuple(nrms))
end
function _warn_unsatisfied(FS, tol; bonds = ())
    F_nrms = _residual_norms(FS, bonds)
    any(F_nrms .> tol) &&
        @warn "Characteristic equations not satisfied, still using the gradient (largest residual of every equation, those of the isometries multiplied by their bond matrices): $F_nrms"
    return nothing
end

# solve vjp_env(Δa) = Δb for the adjoint variables, with the usual checks
function _solve_adjoint(vjp_env, Δb, solver_alg)
    Δa, info = reallinsolve(vjp_env, Δb, Δb, solver_alg)
    if solver_alg.verbosity > 0 && info.converged != 1
        @warn("implicit gradient computation reached maximal number of iterations:", info)
    end
    linres = _residual_norm(vjp_env, Δa, Δb, info, solver_alg)
    linres > 1.0e2 * solver_alg.tol &&
        @warn "implicit gradient computation did not actually converge:\n  ‖ b - A x ‖ = $linres"
    return Δa
end

# The linear problem of the characteristic equations of `generate`: the environment and state VJPs
# after `recombination`, hand-written (`hand`, the implicit rules) or by AD (`hand = nothing`). Two
# tapes: the linear solve only uses the environment cotangents, and the state pullback runs once.
function _characteristic_vjps(
        config, generate, env, state, x, tol;
        network_of = InfiniteSquareNetwork, hand = nothing, recombination = nothing, bonds = (),
    )
    network = network_of(state)
    F_untracked = generate(env; getsite = constant_site)
    F_tracked = generate(env)
    F_environment(y...) = F_untracked(network, y...)
    F_full(A, y...) = F_tracked(network_of(A), y...)

    _warn_unsatisfied(F_environment(x...), tol; bonds)

    vjp_env_plain = if isnothing(hand)
        _, F_vjp_environment = rrule_via_ad(config, F_environment, x...)
        y -> _sanitize(F_vjp_environment(y)[2:end], x)
    else
        hand
    end
    M = isnothing(recombination) ? identity : recombination(vjp_env_plain)
    vjp_state_plain = if isnothing(hand)
        _, F_vjp_full = rrule_via_ad(config, F_full, state, x...)
        y -> F_vjp_full(y)[2]
    else
        y -> state_vjp(hand, y)
    end
    vjp_env(y) = vjp_env_plain(M(y))
    vjp_state(y) = vjp_state_plain(M(y))
    return vjp_env, vjp_state
end

# the state cotangent of the characteristic equations at the adjoint solution
function _implicit_state_cotangent(vjp_env, vjp_state, Δb, solver_alg)
    return (-1) * vjp_state(_solve_adjoint(vjp_env, Δb, solver_alg))
end

# the eigensolvers of the subroutines of the nested and fixed-point rules
function _subroutine_eigsolvers(gradmode, alg)
    alg_eigsolve = adapt_solver(_alg_eigsolve(alg); iter = 1, g_global = _tol(alg))
    # get eigsolve rrule algorithm from the contraction rrule algorithm, with the tolerance
    # finetuned a bit and a reduced verbosity
    alg_eigsolve_rrule = gradmode.solver_alg
    alg_eigsolve_rrule = @set alg_eigsolve_rrule.tol = max(Defaults.eigs_tolfactor * gradmode.solver_alg.tol, alg_eigsolve.tol)
    alg_eigsolve_rrule = @set alg_eigsolve_rrule.verbosity = alg_eigsolve_rrule.verbosity - 2
    return alg_eigsolve, alg_eigsolve_rrule
end

# always pretend we're doing VUMPS, even when we're not
_alg_eigsolve(alg::SymmetricBoundaryMPS{<:VUMPS}) = alg.alg.alg_eigsolve
_alg_eigsolve(alg::BoundaryMPS{<:VUMPS}) = alg.alg.alg_eigsolve
_alg_eigsolve(alg) = MPSKit.Defaults.alg_eigsolve(;
    ishermitian = false,
    tol = Defaults.tol_min,
    tol_factor = Defaults.eigs_tolfactor,
    Defaults.dynamic_tols
)

# the environments of one boundary MPS and the mixed environments, as subroutines of the isometries
# and bonds; each returns the pullback of `(state, isometries and bonds...)`
function _mps_environments_pullback(config, state, (AL, AR, C, GL, GR), rotate, eig_alg, eig_rrule_alg)
    function f(s, al, ar, c)
        return mps_environments(al, ar, c, _network(s, rotate), eig_alg, eig_rrule_alg, GL, GR)
    end
    _, pullback = rrule_via_ad(config, f, state, AL, AR, C)
    return Δg -> _sanitize(pullback(Δg)[2:end], (state, AL, AR, C))
end
function _mixed_environments_pullback(config, state, env::BoundaryMPSEnv, alg, eig_rrule_alg)
    mps = (env.ALt, env.ARt, env.Ct, env.ALb, env.ARb, env.Cb)
    f(s, x...) = mixed_mps_environments(x..., InfiniteSquareNetwork(s), alg.alg_env, eig_rrule_alg, env.GLm, env.GRm)
    _, pullback = rrule_via_ad(config, f, state, mps...)
    return Δg -> _sanitize(pullback(Δg)[2:end], (state, mps...))
end

#
# Fixed-point differentiation using the iterating function
#

# auxiliary: tangent space projections for tangents of left and right isometries
function project_dAL(dAL::E, AL::E) where {E <: EdgeTensor}
    dALp = TensorKitManifolds.Stiefel.project!(copy(dAL), AL)
    return dALp[]
end
function project_dAR(dAR::E, AR::E) where {E <: EdgeTensor}
    ARd = repartition_right(AR)'
    dARd = repartition_right(copy(dAR))' # just to be safe
    dARdp = TensorKitManifolds.Stiefel.project!(dARd, ARd)
    return copy(repartition_left(dARdp[]'))
end

# The fixed-point linear problem of one boundary MPS: the VUMPS iteration with the gauge fix at the
# fixed point applied as constants. Returns a function of `(ΔAL, ΔAR, ΔC)` giving the state cotangent.
function _fixedpoint_mps_solver(config, state, (AL, AR, C, GL, GR), rotate, eig_alg, eig_rrule_alg, solver_alg, tol)
    AL´, AR´, C´ = vumps_iteration(AL, AR, C, _network(state, rotate), eig_alg, eig_rrule_alg, (GL, GR))
    gauge, phases = mps_gauge_fix(AL´, AR´, C´, AL, AR, C, eig_alg)
    function f(s, al, ar, c)
        al´, ar´, c´ = vumps_iteration(al, ar, c, _network(s, rotate), eig_alg, eig_rrule_alg, (GL, GR))
        return apply_mps_gauge_fix(al´, ar´, c´, gauge, phases)
    end

    # check that the fixed point is one of the iterating function
    ΔAL, ΔAR, ΔC = add((AL, AR, C), f(state, AL, AR, C), -1)
    _warn_unsatisfied((ΔAL, map(repartition_right, ΔAR), ΔC), tol; bonds = ((1, 2, C, identity),))

    _, iter_vjp = rrule_via_ad(config, f, state, AL, AR, C)
    # the environment pullback with Stiefel tangent space projections, and the state pullback;
    # PEPSKit's `fixedpoint_gradient` takes both VJPs from one pullback, ∂f(x) = (_, x ∂ₚf, x ∂ₓf);
    # the solution of the linear problem lies in the projected tangent spaces, so the state VJP of
    # its projection is that of the solution
    function ∂f(x)
        r = iter_vjp((map(project_dAL, x[1], AL), map(project_dAR, x[2], AR), x[3]))
        ΔAL, ΔAR, ΔC = _sanitize(r[3:5], (AL, AR, C))
        return (NoTangent(), r[2], (map(project_dAL, ΔAL, AL), map(project_dAR, ΔAR, AR), ΔC))
    end

    return function ((ΔAL, ΔAR, ΔC))
        Δb = (map(project_dAL, ΔAL, AL), map(project_dAR, ΔAR, AR), ΔC)
        return fixedpoint_gradient(Δb, ∂f, Δb, solver_alg)
    end
end

#
# Symmetric boundary MPS
#

"""
    _rrule(
        gradmode::ExperimentalImplicitGradient,
        config::RuleConfig,
        ::typeof(MPSKit.leading_boundary),
        env0::C4vBoundaryMPSEnv,
        state,
        alg::SymmetricBoundaryMPS;
        kwargs...,
    )

Reverse rule for a boundary MPS contraction of a network with a single-site unit cell and
Hermitian reflection and rotation symmetry.
Uses an implicit differentiation approach based on a single characteristic algebraic
equation which characterizes the convergence of the contraction
algorithm.

See [`generate_boundary_mps_characteristic_equation`](@ref).
"""
function _rrule(
        gradmode::ExperimentalImplicitGradient,
        config::RuleConfig,
        ::typeof(MPSKit.leading_boundary),
        env0::C4vBoundaryMPSEnv,
        state,
        alg::SymmetricBoundaryMPS;
        kwargs...,
    )
    _check_boundary_mps_implicit(gradmode, alg)

    env, info = leading_boundary(env0, state, alg)
    network = InfiniteSquareNetwork(state)

    mats = _c4v_matrices(env)
    AL, AR, C, GL, GR = mats
    x = (_isometry_variables(AL, AR)..., C, GL, GR)

    hand = BoundaryMPSEnvVJP(network, mats)
    recombination = isnothing(_preconditioner(gradmode)) ? nothing :
        v -> _boundary_mps_equation_recombination(_preconditioner(gradmode), alg, state, mats, v)
    vjp_env, vjp_state = _characteristic_vjps(
        config, generate_boundary_mps_characteristic_equation, mats, state, x, 1.0e2 * _tol(alg);
        hand, recombination, bonds = ((1, 2, C, identity),),
    )

    function leading_boundary_pullback(Δx_)
        Δenv, _ = unthunk.(Δx_)
        ΔAL, ΔAR, Δc, Δgl, Δgr = _cell(_sanitize(Δenv, env))
        Δb = (_perp_cotangents(AL, AR, ΔAL, ΔAR)..., Δc, Δgl, Δgr)
        Δstate = _implicit_state_cotangent(vjp_env, vjp_state, Δb, gradmode.solver_alg)
        # and finally, project to the symmetric subspace
        return NoTangent(), ZeroTangent(), project_symmetric!(Δstate), NoTangent()
    end

    return (env, info), leading_boundary_pullback
end

# symmetric case, fixed-point differentiation of a single boundary MPS
function _rrule(
        gradmode::FixedPointGradient,
        config::RuleConfig,
        ::typeof(MPSKit.leading_boundary),
        env0::C4vBoundaryMPSEnv,
        state,
        alg::SymmetricBoundaryMPS;
        kwargs...,
    )
    env, info = leading_boundary(env0, state, alg)
    mats = _c4v_matrices(env)

    eig_alg, eig_rrule_alg = _subroutine_eigsolvers(gradmode, alg)
    env_vjp = _mps_environments_pullback(config, state, mats, false, eig_alg, eig_rrule_alg)
    solve = _fixedpoint_mps_solver(config, state, mats, false, eig_alg, eig_rrule_alg, gradmode.solver_alg, 1.0e2 * _tol(alg))

    function leading_boundary_pullback(Δx_)
        Δenv, _ = unthunk.(Δx_)
        ΔAL, ΔAR, ΔC, ΔGL, ΔGR = _cell(_sanitize(Δenv, env))
        # backpropagate through the environment computation first
        Δstate_env, ΔALp, ΔARp, ΔCp = env_vjp((ΔGL, ΔGR))
        Δstate = solve((ΔAL + ΔALp, ΔAR + ΔARp, ΔC + ΔCp)) + Δstate_env
        # and finally, project to the symmetric subspace
        return NoTangent(), ZeroTangent(), project_symmetric!(Δstate), NoTangent()
    end

    return (env, info), leading_boundary_pullback
end

#
# Asymmetric boundary MPS
#

"""
    _rrule(
        gradmode::ExperimentalImplicitGradient,
        config::RuleConfig,
        ::typeof(MPSKit.leading_boundary),
        env0::BoundaryMPSEnv,
        state,
        alg::BoundaryMPS;
        kwargs...,
    )

Reverse rule for a boundary MPS contraction of a network without spatial symmetries, for any
unit cell. Uses an implicit differentiation approach based on the twelve characteristic
equations of the top and bottom boundary MPS and of their mixed environments.

See [`generate_full_boundary_mps_characteristic_equation`](@ref).
"""
function _rrule(
        gradmode::ExperimentalImplicitGradient,
        config::RuleConfig,
        ::typeof(MPSKit.leading_boundary),
        env0::BoundaryMPSEnv,
        state,
        alg::BoundaryMPS;
        kwargs...,
    )
    _check_boundary_mps_implicit(gradmode, alg)
    env, info = leading_boundary(env0, state, alg)
    (; ALt, ARt, Ct, GLt, GRt, ALb, ARb, Cb, GLb, GRb, GLm, GRm) = env

    # variables (lt, rt, ct, glt, grt, lb, rb, cb, glb, grb, gl, gr), in the order of the fields
    x = (
        _isometry_variables(ALt, ARt)..., Ct, GLt, GRt,
        _isometry_variables(ALb, ARb)..., Cb, GLb, GRb, GLm, GRm,
    )
    hand = FullBoundaryMPSEnvVJP(InfiniteSquareNetwork(state), env)
    recombination = if !isnothing(_preconditioner(gradmode))
        v -> _boundary_mps_equation_recombination(_preconditioner(gradmode), alg, state, env, v)
    end
    vjp_env, vjp_state = _characteristic_vjps(
        config, generate_full_boundary_mps_characteristic_equation, env, state, x, 1.0e2 * _tol(alg);
        hand, recombination, bonds = ((1, 2, Ct, identity), (6, 7, _bottom(env)[3], rotate_sites)),
    )

    function leading_boundary_pullback(Δx_)
        Δenv, _ = unthunk.(Δx_)
        ΔALt, ΔARt, Δct, Δglt, Δgrt, ΔALb, ΔARb, Δcb, Δglb, Δgrb, Δgl, Δgr = _sanitize(Δenv, env)
        Δb = (
            _perp_cotangents(ALt, ARt, ΔALt, ΔARt)..., Δct, Δglt, Δgrt,
            _perp_cotangents(ALb, ARb, ΔALb, ΔARb)..., Δcb, Δglb, Δgrb, Δgl, Δgr,
        )
        Δstate = _implicit_state_cotangent(vjp_env, vjp_state, Δb, gradmode.solver_alg)
        return NoTangent(), ZeroTangent(), Δstate, NoTangent()
    end

    return (env, info), leading_boundary_pullback
end

# the hand-written VJP of the twelve equations, with the bottom MPS in the frame of the rotated network
function HandVJP.FullBoundaryMPSEnvVJP(network, env::BoundaryMPSEnv)
    return FullBoundaryMPSEnvVJP(
        BoundaryMPSEnvVJP(network, _top(env)), BoundaryMPSEnvVJP(bottom_network(network), _bottom(env)),
        MixedEnvVJP(network, (env.ALt, env.ARt, env.Ct, env.ALb, env.ARb, env.Cb, env.GLm, env.GRm)),
        rotate_bottom, bottom_state,
    )
end

# the cotangents of the isometries and bonds of both MPS including those through the environments,
# and the state cotangent; the bottom MPS in the frame of `bottom_network(network)`
function _accumulate_subroutines(Δenv, mixed_vjp, env_vjps = nothing)
    ΔALt, ΔARt, Δct, Δglt, Δgrt, ΔALb, ΔARb, Δcb, Δglb, Δgrb, Δgl, Δgr = Δenv
    Δstate, ΔALtp, ΔARtp, Δctp, ΔALbp, ΔARbp, Δcbp = mixed_vjp((Δgl, Δgr))
    Δtop = (ΔALt + ΔALtp, ΔARt + ΔARtp, Δct + Δctp)
    Δbot = (rotate_sites(ΔALb + ΔALbp), rotate_sites(ΔARb + ΔARbp), rotate_bonds(Δcb + Δcbp))
    Δgtop = (Δglt, Δgrt)
    Δgbot = (rotate_sites(Δglb), rotate_sites(Δgrb))
    if !isnothing(env_vjps)
        Δstate_t, Δtop_p... = env_vjps[1](Δgtop)
        Δstate_b, Δbot_p... = env_vjps[2](Δgbot)
        Δtop = map(+, Δtop, Δtop_p)
        Δbot = map(+, Δbot, Δbot_p)
        Δstate = Δstate + Δstate_t + Δstate_b
    end
    return Δtop, Δbot, Δgtop, Δgbot, Δstate
end

# Split: the mixed environments as a subroutine, and separate linear problems for the top and
# the bottom boundary MPS
function _rrule(
        gradmode::SplitImplicitGradient,
        config::RuleConfig,
        ::typeof(MPSKit.leading_boundary),
        env0::BoundaryMPSEnv,
        state,
        alg::BoundaryMPS;
        kwargs...,
    )
    env, info = leading_boundary(env0, state, alg)
    _, eig_rrule_alg = _subroutine_eigsolvers(gradmode, alg)
    mixed_vjp = _mixed_environments_pullback(config, state, env, alg, eig_rrule_alg)

    problems = map(((_top(env), false), (_bottom(env), true))) do (menv, rotate)
        AL, AR, C, GL, GR = menv
        x = (_isometry_variables(AL, AR)..., C, GL, GR)
        vjps = _characteristic_vjps(
            config, generate_boundary_mps_characteristic_equation, menv, state, x, 1.0e2 * _tol(alg);
            network_of = s -> _network(s, rotate), bonds = ((1, 2, C, identity),),
        )
        return menv, vjps
    end

    function leading_boundary_pullback(Δx_)
        Δenv, _ = unthunk.(Δx_)
        Δtop, Δbot, Δgtop, Δgbot, Δstate = _accumulate_subroutines(_sanitize(Δenv, env), mixed_vjp)
        for ((menv, (vjp_env, vjp_state)), (ΔAL, ΔAR, Δc), (Δgl, Δgr)) in zip(problems, (Δtop, Δbot), (Δgtop, Δgbot))
            Δb = (_perp_cotangents(menv[1], menv[2], ΔAL, ΔAR)..., Δc, Δgl, Δgr)
            Δstate += _implicit_state_cotangent(vjp_env, vjp_state, Δb, gradmode.solver_alg)
        end
        return NoTangent(), ZeroTangent(), Δstate, NoTangent()
    end

    return (env, info), leading_boundary_pullback
end

# Nested: all environments as subroutines, and the centre tensor equations of the top and the
# bottom boundary MPS as separate linear problems
function _rrule(
        gradmode::NestedImplicitGradient,
        config::RuleConfig,
        ::typeof(MPSKit.leading_boundary),
        env0::BoundaryMPSEnv,
        state,
        alg::BoundaryMPS;
        kwargs...,
    )
    env, info = leading_boundary(env0, state, alg)
    eig_alg, eig_rrule_alg = _subroutine_eigsolvers(gradmode, alg)
    mixed_vjp = _mixed_environments_pullback(config, state, env, alg, eig_rrule_alg)

    sides = ((_top(env), false), (_bottom(env), true))
    env_vjps = map(((menv, rotate),) -> _mps_environments_pullback(config, state, menv, rotate, eig_alg, eig_rrule_alg), sides)
    problems = map(sides) do (menv, rotate)
        AL, AR, C = menv
        generate(e; getsite = getindex) = generate_nested_boundary_mps_characteristic_equation(e, eig_alg, eig_rrule_alg; getsite)
        vjps = _characteristic_vjps(
            config, generate, menv, state, (_isometry_variables(AL, AR)..., C), 1.0e2 * _tol(alg);
            network_of = s -> _network(s, rotate), bonds = ((1, 2, C, identity),),
        )
        return menv, vjps
    end

    function leading_boundary_pullback(Δx_)
        Δenv, _ = unthunk.(Δx_)
        Δtop, Δbot, _, _, Δstate = _accumulate_subroutines(_sanitize(Δenv, env), mixed_vjp, env_vjps)
        for ((menv, (vjp_env, vjp_state)), (ΔAL, ΔAR, Δc)) in zip(problems, (Δtop, Δbot))
            Δb = (_perp_cotangents(menv[1], menv[2], ΔAL, ΔAR)..., Δc)
            Δstate += _implicit_state_cotangent(vjp_env, vjp_state, Δb, gradmode.solver_alg)
        end
        return NoTangent(), ZeroTangent(), Δstate, NoTangent()
    end

    return (env, info), leading_boundary_pullback
end

# Fixed point: all environments as subroutines, and the fixed points of the VUMPS iterations of
# the top and the bottom boundary MPS as separate linear problems
function _rrule(
        gradmode::FixedPointGradient,
        config::RuleConfig,
        ::typeof(MPSKit.leading_boundary),
        env0::BoundaryMPSEnv,
        state,
        alg::BoundaryMPS;
        kwargs...,
    )
    env, info = leading_boundary(env0, state, alg)
    # the iterations below check the top and bottom fixed points, so only the mixed equations here
    F_mixed = generate_mixed_environment_characteristic_equation(env)
    x_mixed = (_isometry_variables(env.ALt, env.ARt)..., env.Ct, _isometry_variables(env.ALb, env.ARb)..., env.Cb, env.GLm, env.GRm)
    _warn_unsatisfied(F_mixed(InfiniteSquareNetwork(state), x_mixed...), 1.0e2 * _tol(alg))
    eig_alg, eig_rrule_alg = _subroutine_eigsolvers(gradmode, alg)
    mixed_vjp = _mixed_environments_pullback(config, state, env, alg, eig_rrule_alg)

    sides = ((_top(env), false), (_bottom(env), true))
    env_vjps = map(((menv, rotate),) -> _mps_environments_pullback(config, state, menv, rotate, eig_alg, eig_rrule_alg), sides)
    solvers = map(sides) do (menv, rotate)
        return _fixedpoint_mps_solver(config, state, menv, rotate, eig_alg, eig_rrule_alg, gradmode.solver_alg, 1.0e2 * _tol(alg))
    end

    function leading_boundary_pullback(Δx_)
        Δenv, _ = unthunk.(Δx_)
        Δtop, Δbot, _, _, Δstate = _accumulate_subroutines(_sanitize(Δenv, env), mixed_vjp, env_vjps)
        Δstate += solvers[1](Δtop) + solvers[2](Δbot)
        return NoTangent(), ZeroTangent(), Δstate, NoTangent()
    end

    return (env, info), leading_boundary_pullback
end
