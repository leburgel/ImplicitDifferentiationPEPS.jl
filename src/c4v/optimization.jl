function _gauge_fix_c4v_projector(::C4vCTMRG{<:C4vEighProjector}, signs, info)
    return info.V * signs[1]'
end
function _gauge_fix_c4v_projector(::C4vCTMRG{<:C4vQRProjector}, signs, info)
    return info.Q * signs[1]'
end

# the projector 1 − U Uᴴ onto the complement of the isometry `U`, in place of the explicit null-space
# basis of PEPSKit's C4v characteristic equations: `u` then lives in the space of `U`
struct ComplementProjector{T}
    U::T
end
Base.:*(P::ComplementProjector, X::AbstractTensorMap) = X - P.U * (P.U' * X)
Base.adjoint(P::ComplementProjector) = P

# PEPSKit writes the characteristic equations as contraction over λ minus variable, this package as
# variable minus contraction over λ: the equations and their pullbacks change sign
_variable_minus_contraction((F, vjp_env, vjp_state)) =
    (scale(F, -1), x -> vjp_env(scale(x, -1)), x -> vjp_state(scale(x, -1)))

"""
    c4v_characteristic_pullbacks(network, C, E, U, allocator; projector_alg) -> (F, vjp_env, vjp_state)

PEPSKit's C4v characteristic equations at their root and its hand-written pullbacks, as variable
minus contraction over λ, with the null space of `U` as the projection `ComplementProjector(U)`
rather than an explicit basis, so that `u` and its cotangent live in the space of `U`.
"""
function c4v_characteristic_pullbacks(network, C, E, U, allocator; projector_alg)
    iC = _c4v_corner_inverse(projector_alg, C)
    P = ComplementProjector(U)
    F, cache = PEPSKit.c4v_characteristic_equation(network, C, E, zerovector(U), U, P, iC, allocator)
    pullback = network[1, 1] isa PartitionFunctionTensor ? _c4v_characteristic_pullback :
        PEPSKit._c4v_characteristic_pullback
    vjp_env, vjp_state = PEPSKit._characteristic_pullbacks(
        pullback, (; cache..., UL = P, iCd = iC', EpC = cache.Ep * cache.Ch, allocator)
    )
    return _variable_minus_contraction((F, vjp_env, vjp_state))
end

# PEPSKit's `_c4v_characteristic_pullback` with the two contractions over the virtual legs of the
# edge written as products of maps, so that it holds for any number of them (a partition function)
function _c4v_characteristic_pullback(cache, (ΔF1, ΔF2, ΔF3), ::Val{state}) where {state}
    (; O, U, UL, iCd, Ch, Eh, Ep, EnVd, EpC, W, C´, E´, λC, λE, Y, allocator) = cache

    # F1 = C´/λC − Ch and F3 = Y/λC − u,  λC = ⟨Ch, C´⟩,  Y = UL' W iC
    ΔλC = -(dot(C´, ΔF1) + dot(Y, ΔF3)) / conj(λC)^2
    ΔC´ = add(Ch, ΔF1, inv(conj(λC)), ΔλC)
    ΔY = ΔF3 / conj(λC)

    # C´ = project_hermitian(U' W)
    ΔC´raw = project_hermitian(ΔC´)
    ΔW = U * ΔC´raw + UL * (ΔY * iCd)

    # F2 = E´/λE − Eh,  λE = ⟨Eh, E´⟩
    ΔλE = -dot(E´, ΔF2) / conj(λE)^2
    ΔE´ = add(Eh, ΔF2, inv(conj(λE)), ΔλE)

    # E´ = _project_hermitian(E´raw),  E´raw = contract_E´(U', EnVd)
    ΔE´raw = PEPSKit._project_hermitian_pullback(ΔE´)

    # EnVd enters E´raw and W = contract_EwCEnVd(Ep, Ch, EnVd), contracted with EpC = Ep Ch: as maps
    # (NNW W…) ← (S… E), ΔEnVd = U ΔE´raw + EpC† ΔW
    n = numind(EnVd) ÷ 2
    EnVd_matrix = permute(EnVd, (ntuple(identity, n), ntuple(i -> n + i, n)))
    N = numind(ΔE´raw)
    ΔE´raw_matrix = permute(ΔE´raw, ((1,), ntuple(i -> i + 1, N - 1)))
    ΔW_matrix = permute(ΔW, ((1,), ntuple(i -> i + 1, N - 1)))
    ΔEnVd_matrix = U * ΔE´raw_matrix + PEPSKit._dag(EpC) * ΔW_matrix
    ΔEnVd = permute(ΔEnVd_matrix, (ntuple(identity, 2n - 1), (2n,)))

    # EnVd = contract_EnVd(Eh, U, O), the network of contract_EPL
    if state
        _, _, ΔO = PEPSKit._epl_pullback(ΔEnVd, Eh, U, O, allocator, Val(true), Val((false, false)))
        return PEPSKit._state_cotangent(fill(ΔO, 1, 1), fill(O, 1, 1))
    end
    ΔEh_EnVd, ΔU_EnVd, _ = PEPSKit._epl_pullback(ΔEnVd, Eh, U, O, allocator)

    # the other paths to Ch, Eh and U: through λC, λE, C´, E´raw and W
    ΔCh = add(C´, ΔF1, -1, conj(ΔλC))
    ΔEh = add(E´, ΔF2, -1, conj(ΔλE))
    ΔU = W * ΔC´raw' + EnVd_matrix * ΔE´raw_matrix'
    ΔEpC = PEPSKit._dag(EnVd_matrix * ΔW_matrix')
    ΔCh = mul!(ΔCh, Ep', ΔEpC, true, true)
    ΔEp = ΔEpC * Ch'
    ΔEh = add!(ΔEh, PEPSKit._physical_flip_pullback(ΔEp))
    ΔEh = add!(ΔEh, ΔEh_EnVd)
    ΔU = add!(ΔU, ΔU_EnVd)

    # input projections: C → project_hermitian(C), E → _project_hermitian(E), U = Ufp + UL u
    ΔC = project_hermitian(ΔCh)
    ΔE = PEPSKit._project_hermitian_pullback(ΔEh)
    Δu = add!(UL' * ΔU, ΔF3, -1)
    return ΔC, ΔE, Δu
end

# gauge-fixed root of the C4v characteristic equations
# the algorithm of the extra CTMRG step at the root: the forward algorithm on fixed spaces
_c4v_root_alg(alg::C4vCTMRG, env) = _set_fixed_truncation(alg, env)

function _c4v_characteristic_root(
        env, state, alg::C4vCTMRG, allocator = PEPSKit.scheduler_allocator(state); preconditioner = nothing
    )
    # fix spaces during differentiation; a dense decomposition records the pairs that the block
    # inverse deflates
    alg_fixed, store = _record_discarded(_c4v_root_alg(alg, env), preconditioner)
    env_conv, info = ctmrg_iteration(InfiniteSquareNetwork(state), env, alg_fixed, allocator)
    signs, corner_phases, edge_phases = compute_gauge_fix_gauge(env_conv, env, ScramblingEnvGauge(), allocator)
    env_fixed = fix_phases(env_conv, signs, corner_phases, edge_phases, allocator)

    # HACK: explicitly keep corner non-diagonal and (possibly) complex
    C, E = env_fixed.corners[1], env_fixed.edges[1]

    # gauge-fix projector accordingly
    U = _gauge_fix_c4v_projector(alg, signs, info)
    pairs = _root_pairs(alg_fixed, store, env, preconditioner, U)
    return (; C, E, U, env_fixed, info, pairs)
end

# C4v implicit gradient using characteristic equations
function PEPSKit._rrule(
        gradmode::ExperimentalImplicitGradient,
        config::RuleConfig,
        ::typeof(MPSKit.leading_boundary),
        env₀::C4vCTMRGEnv,
        state,
        alg::C4vCTMRG;
        allocator = PEPSKit.scheduler_allocator(state),
    )
    # run forward computation
    env, = leading_boundary(env₀, state, alg; allocator)
    preconditioner = _resolve_preconditioner(_preconditioner(gradmode), alg)
    (; C, E, U, env_fixed, info, pairs) = _c4v_characteristic_root(env, state, alg, allocator; preconditioner)

    # PEPSKit's hand-written pullbacks of the characteristic equations at their root
    FS, hand_env, hand_state = c4v_characteristic_pullbacks(
        InfiniteSquareNetwork(state), C, E, U, allocator; alg.projector_alg
    )

    # check if characteristic equations are actually satisfied, without the inverse corner in the
    # projector equation
    F_nrms = PEPSKit.characteristic_residual_norms(alg.projector_alg, FS, C)
    any(F_nrms .> 1.0e2 * alg.tol)  &&
        @warn "Characteristic equations not satisfied, still using the gradient: $F_nrms"

    _, c4v_env_vjp = rrule_via_ad(config, C4vCTMRGEnv, C, E)

    # environment and isometry pullback, and state pullback, of the projector equations recombined
    # by the block inverse
    M = _equation_recombination(preconditioner, alg, pairs, U)
    vjp_env(x) = hand_env(M(x))
    vjp_state(x) = hand_state(M(x))

    function leading_boundary_characteristic_pullback((_Δenv, _Δinfo))
        Δenv, Δinfo = unthunk(_Δenv), unthunk(_Δinfo)

        # accumulate adjoints from all corners & edges through _c4v_env constructor
        _, ΔC, ΔE = c4v_env_vjp(Δenv)

        # apply Hermitian projectors to edge and corner cotangents
        ΔE = project_hermitian(ΔE)
        ΔC = project_hermitian(ΔC)

        # U and V should have zero cotangents
        ΔU = isa(Δinfo.U, AbstractZero) ? zerovector(U) : unthunk(Δinfo.U)
        Δu = ΔU - U * (U' * ΔU)
        norm(Δu) < 1.0e4 * alg.tol || @warn "Nonzero Δu cotangent: norm(Δu)=$(norm(Δu))"

        # solve linear problem to invert environment pullback
        Δb = (ΔC, ΔE, Δu)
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

        # TODO: enforce symmetries on the resuting state cotangent?
        Δstate = project_symmetric!(Δstate)

        Δself, Δenv₀, Δalg = NoTangent(), ZeroTangent(), NoTangent()

        return Δself, Δenv₀, Δstate, Δalg
    end

    # HACK: return gauge-fixed environment with potentially non-diagonal and complex corners
    # this ensures that backpropagation through any subsequent observable evaluations will
    # give non-diagonal and complex corner adjoints, which is required for root
    # differentiation to work here
    # NOTE: this very bad practice, since the return type here is manifestly different from
    # what you would get from a regular forward run without differentiation
    return (env_fixed, info), leading_boundary_characteristic_pullback
end
