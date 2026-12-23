#
# Pullback of regular CTMRG with unit cells using implicit-differentiation gradient
#

# pullback of a regular `CTMRGAlgorithm`, which uses the normal corners and edges in the
# cost function evaluation
# this means that there are only incoming adjoints for the regular corners and edges, and
# we have to transform these into adjoint of the modified corners and edges and inverse
# singular values used in the characteristic equations
# we can do this using the pullback of a dummy absorption of the inverse singular values

# removing inverse roots of singular values from corners and edges
# i.e. what we actually do to get the modified corners and edges
function remove_inverse_roots(
        C::CornerTensors, E::EdgeTensors, S::CornerTensors
    )
    sqS = sdiag_pow.(S, 0.5)
    coordinates = eachcoordinate(C)
    nrows, ncols = size(C)[2:3]
    C′ = map(coordinates) do co
        co′ = _prev_coordinate(co, nrows, ncols)
        return sqS[co′...] * C[co...] * sqS[co...]
    end
    E′ = map(coordinates) do co
        co′ = _edge_sinv_indices(co, nrows, ncols)
        return absorb_left_right(
            E[co...], sqS[co′...], sqS[co...]
        )
    end
    return C′ ./ norm.(C′), E′ ./ norm.(E′)
end

# absorbing inverse roots of singular values into modified corners and edges to obtain
# regular corners and edges
# i.e. the thing we pretend we did right before the cost function evaluation
function absorb_inverse_roots(
        C::CornerTensors, E::EdgeTensors, S::CornerTensors
    )
    # absorb inverse roots
    is = map(inv, S)
    isqS = map(squareroot, is) # do this instead of sdiag_pow(S, -0.5) since dS may be non-diagonal
    coordinates = eachcoordinate(C)
    nrows, ncols = size(C)[2:3]
    C′ = map(coordinates) do co
        co′ = _prev_coordinate(co, nrows, ncols)
        return isqS[co′...] * C[co...] * isqS[co...]
    end
    E′ = map(coordinates) do co
        co′ = _edge_sinv_indices(co, nrows, ncols)
        return absorb_left_right(E[co...], isqS[co′...], isqS[co...])
    end
    return C′ ./ norm.(C′), E′ ./ norm.(E′)
end

# unit cell indices for absorbing square roots of S or S⁻¹ into corners and edges
function _edge_sinv_indices(coordinate, nrows, ncols)
    dir, r, c = coordinate
    r, c = if dir == NORTH
        r, _prev(c, ncols)
    elseif dir == EAST
        _prev(r, nrows), c
    elseif dir == SOUTH
        r, _next(c, ncols)
    elseif dir == WEST
        _next(r, nrows), c
    end
    return (dir, r, c)
end

"""
    halfinfinite_characteristic_pullbacks(network, C̃, Ẽ, s, U, V, is, allocator) -> (F, vjp_env, vjp_state)

PEPSKit's characteristic equations of the half-infinite projector at their root and its
hand-written pullbacks, as variable minus contraction over λ.
"""
halfinfinite_characteristic_pullbacks(args...) =
    _variable_minus_contraction(PEPSKit.halfinfinite_characteristic_pullbacks(args...))

# gauge-fixed root of the asymmetric characteristic equations
# the algorithm of the extra CTMRG step at the root: the forward algorithm at fixed spaces
_asymmetric_root_alg(alg::SimultaneousCTMRG, env) = _set_fixed_truncation(alg, env)

# for real environments the Arnoldi fixed points give σ = e^{iθ} O with O real: return O up to a sign
function _real_sign(σ)
    z = sum(cb -> sum(x -> x^2, last(cb)), blocks(σ)) # e^{2iθ} times a positive number
    return real(σ * sqrt(conj(z) / abs(z)))
end

function _asymmetric_characteristic_root(
        env, state, alg::SimultaneousCTMRG, allocator = PEPSKit.scheduler_allocator(state); preconditioner = nothing
    )
    # a dense decomposition records the pairs that the preconditioner deflates
    alg_root, store = _record_discarded(_asymmetric_root_alg(alg, env), preconditioner)
    env_conv, info = ctmrg_iteration(InfiniteSquareNetwork(state), env, alg_root, allocator)
    signs, = compute_gauge_fix_gauge(env_conv, env, ScramblingEnvGauge(), allocator)
    scalartype(env) <: Real && (signs = map(_real_sign, signs))
    S = normalize.(info.S)
    U, V = fix_relative_phases(info.U, info.V, signs, allocator)

    # pretend the singular values matrices are just arbitrary complex tensors
    s = TensorMap.(S)
    if real(scalartype(env)) != scalartype(env)
        # complex environment, complex things, required to make the derivatives work...
        s = complex.(s)
    end
    # remove the inverse square roots to obtain the modified corners and edges
    C̃, Ẽ = remove_inverse_roots(env.corners, env.edges, S)
    is = sdiag_pow.(s, -1) # also treat them as general complex tensors
    pairs = _root_pairs(alg_root, store, env, preconditioner, U)
    return (; C̃, Ẽ, s, U, V, is, S, info, pairs)
end

# characteristic equation for asymmetric simultaneous CTMRG with generic unit cells and sparse SVD,
# i.e. where computation of the pullback requires solving a Sylvester equation for dU and dV
function PEPSKit._rrule(
        gradmode::ExperimentalImplicitGradient,
        config::RuleConfig,
        ::typeof(MPSKit.leading_boundary),
        env₀::CTMRGEnv,
        state,
        alg::SimultaneousCTMRG;
        allocator = PEPSKit.scheduler_allocator(state),
    )
    alg.projector_alg isa HalfInfiniteProjector || throw(
        ArgumentError("the implicit gradient of SimultaneousCTMRG needs a HalfInfiniteProjector")
    )
    env, = leading_boundary(env₀, state, alg; allocator)
    preconditioner = _resolve_preconditioner(_preconditioner(gradmode), alg)
    (; C̃, Ẽ, s, U, V, is, S, info, pairs) = _asymmetric_characteristic_root(env, state, alg, allocator; preconditioner)

    # pretend we absorbed the inverse roots as the last step of the forward pass
    _, absorb_inverse_roots_vjp = rrule_via_ad(config, absorb_inverse_roots, C̃, Ẽ, s)

    # PEPSKit's hand-written pullbacks of the characteristic equations at their root
    FS, hand_env, hand_state = halfinfinite_characteristic_pullbacks(
        InfiniteSquareNetwork(state), C̃, Ẽ, s, U, V, is, allocator
    )

    # check if characteristic equations are actually satisfied, without the inverse singular
    # values in the projector equations
    F_nrms = PEPSKit.characteristic_residual_norms(alg.projector_alg, FS, s)
    any(F_nrms .> 1.0e2 * alg.tol) &&
        @warn "Characteristic equations not satisfied, still using the gradient: $F_nrms"

    # environment and SVD pullback, and state pullback, of the projector equations recombined by
    # the block inverse
    M = _equation_recombination(preconditioner, alg, pairs, U, V)
    vjp_env(x) = hand_env(M(x))
    vjp_state(x) = hand_state(M(x))
    u = zerovector.(U)
    v = zerovector.(V)

    function leading_boundary_characteristic_pullback((_Δenv, _Δinfo))
        # unpack incoming cotangents
        Δenv = unthunk(_Δenv)

        # apply pullback of the dummy inverse root absorption to get adjoints of modified
        # corners and edges and singular values
        _, ΔC̃, ΔẼ, Δs = absorb_inverse_roots_vjp((Δenv.corners, Δenv.edges))

        # U and V should have zero cotangents
        Δu = zerovector.(u)
        Δv = zerovector.(v)

        # solve linear problem to invert environment pullback
        Δb = (ΔC̃, ΔẼ, Δu, Δs, Δv)
        Δa, info = reallinsolve(vjp_env, Δb, Δb, gradmode.solver_alg) # J^T M ≈ 1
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
        Δself, Δenv₀, Δalg = NoTangent(), ZeroTangent(), NoTangent()

        return Δself, Δenv₀, Δstate, Δalg
    end

    return (env, info), leading_boundary_characteristic_pullback
end
