#
# Characterizing the asymmetric CTMRG fixed point
#

function check_asymmetric_environment(state, env::CTMRGEnv, U, S, V; tol = 1.0e-10)
    network = InfiniteSquareNetwork(state)

    # check corner and edge normalization
    C, E = env.corners, env.edges
    sum(abs.(norm.(C) .- 1)) < tol || @warn "Corner not normalized: nrm=$(sum(abs.(norm.(C) .- 1)))"
    sum(abs.(norm.(E) .- 1)) < tol || @warn "Edge not normalized: nrm=$(sum(abs.(norm.(E) .- 1)))"

    # check isometry conditions
    map(eachcoordinate(U)) do co
        maybe_iso_U = U[co...]' * U[co...] - id(space(U[co...], 1))
        norm(maybe_iso_U) < tol ||
            @warn "Left projector is not isometric for direction $co: ||U' * U - id||=$(norm(maybe_iso_U))"

        maybe_iso_V = V[co...] * V[co...]' - id(space(V[co...], 1))
        norm(maybe_iso_V) < tol ||
            @warn "Right projector is not isometric for direction $co: ||V * V' - id||=$(norm(maybe_iso_V))"
    end

    # compute projectors
    enlarged_corners = dtmap(eachcoordinate(network, 1:4)) do co
        return TensorMap(EnlargedCorner(network, env, co))
    end
    projectors = dtmap(eachcoordinate(env, 1:4)) do co
        co′ = _next_coordinate(co, size(env)[2:3]...)
        return contract_projectors(
            U[co...], S[co...], V[co...], enlarged_corners[co...], enlarged_corners[co′...]
        )
    end
    PL, PR = map(first, projectors), map(last, projectors)

    # corner and edge element-wise convergence
    for coordinate in eachcoordinate(env, 1:4)
        ΔC = _corners_fixed_point(coordinate, env, enlarged_corners, PL, PR)
        ΔE = _edges_fixed_point(coordinate, env, network, PL, PR)
        norm(ΔC) < tol ||
            @warn "Corner characteristic equation not satisfied for direction $coordinate: norm(C´ / λC - C)=$(norm(ΔC))"
        norm(ΔE) < tol ||
            @warn "Edge characteristic equation not satisfied for direction $coordinate: norm(E´ / λE - E)=$(norm(ΔE))"
    end

    # halfinfinite projectors
    for co in eachcoordinate(env, 1:4)
        co′ = _next_coordinate(co, size(env)[2:3]...)
        M = half_infinite_environment(enlarged_corners[co...], enlarged_corners[co′...])
        S´ = U[co...]' * M * V[co...]'
        ΔS = S´ / dot(S[co...], S´) - S[co...]
        norm(ΔS) < tol ||
            @warn "Singular values not consistent with projectors for direction $co: norm(S´ / λS - S)=$(norm(ΔS))"
    end

    return nothing
end

#
# Characteristic equations for asymmetric CTMRG
#

# Index helpers
# -------------

# unit cell indices for absorbing S⁻¹ into left and right projectors
function _proj_sinv_indices(coordinate, nrows, ncols)
    dir, r, c = coordinate
    r′, c′ = if dir == NORTH
        _prev(r, nrows), c
    elseif dir == EAST
        r, _next(c, ncols)
    elseif dir == SOUTH
        _next(r, nrows), c
    elseif dir == WEST
        r, _prev(c, ncols)
    end
    return dir, r′, c′
end
# unit cell indices for absorbing fourthroot of inverse S^2 into U isometry
function _leftvec_invfroot_indices(coordinate, nrows, ncols)
    dir, r, c = coordinate
    r′, c′ = if dir == NORTH
        _next(r, nrows), _prev(c, ncols)
    elseif dir == EAST
        _prev(r, nrows), _prev(c, ncols)
    elseif dir == SOUTH
        _prev(r, nrows), _next(c, ncols)
    elseif dir == WEST
        _next(r, nrows), _next(c, ncols)
    end
    return _prev(dir, 4), r′, c′
end
# unit cell indices for absorbing forthroot of inverse S^2 into V isometry
function _rightvec_invfroot_indices(coordinate, nrows, ncols)
    dir, r, c = coordinate
    r′, c′ = if dir == NORTH
        r, _next(_next(c, ncols), ncols)
    elseif dir == EAST
        _next(_next(r, nrows), nrows), c
    elseif dir == SOUTH
        r, _prev(_prev(c, ncols), ncols)
    elseif dir == WEST
        _prev(_prev(r, nrows), nrows), c
    end
    return _next(dir, 4), r′, c′
end

# corner coordinate relative to enlarged corner position
function _above_left(co, nrows, ncols)
    dir, r, c = co
    if dir == 1
        return dir, _prev(r, nrows), _prev(c, ncols)
    elseif dir == 2
        return dir, _prev(r, nrows), _next(c, ncols)
    elseif dir == 3
        return dir, _next(r, nrows), _next(c, ncols)
    elseif dir == 4
        return dir, _next(r, nrows), _prev(c, ncols)
    end
end

# edge coordinate relative to enlarged corner position
function _left(co, nrows, ncols)
    dir, r, c = co
    if dir == 1
        return _prev(dir, 4), r, _prev(c, ncols)
    elseif dir == 2
        return _prev(dir, 4), _prev(r, nrows), c
    elseif dir == 3
        return _prev(dir, 4), r, _next(c, ncols)
    elseif dir == 4
        return _prev(dir, 4), _next(r, nrows), c
    end
end
function _above(co, nrows, ncols)
    dir, r, c = co
    if dir == 1
        return dir, _prev(r, nrows), c
    elseif dir == 2
        return dir, r, _next(c, ncols)
    elseif dir == 3
        return dir, _next(r, nrows), c
    elseif dir == 4
        return dir, r, _prev(c, ncols)
    end
end

# projector coordinate relative to enlarged corner position
function _left_projector(co, nrows, ncols)
    dir, r, c = co
    if dir == 1
        return dir, r, _prev(c, ncols)
    elseif dir == 2
        return dir, _prev(r, nrows), c
    elseif dir == 3
        return dir, r, _next(c, ncols)
    elseif dir == 4
        return dir, _next(r, nrows), c
    end
end


# Partial contractions
# --------------------

# corner eigenvalue equation
function _corners_fixed_point(coordinate, env, EC, PL, PR)
    dir, r, c = coordinate
    C′ = if dir == NORTHWEST
        renormalize_northwest_corner((r, c), EC, PL, PR)
    elseif dir == NORTHEAST
        renormalize_northeast_corner((r, c), EC, PL, PR)
    elseif dir == SOUTHEAST
        renormalize_southeast_corner((r, c), EC, PL, PR)
    elseif dir == SOUTHWEST
        renormalize_southwest_corner((r, c), EC, PL, PR)
    end
    C′ /= dot(env.corners[coordinate...], C′)
    return C′ - env.corners[coordinate...]
end

# edge eigenvalue equation
function _edges_fixed_point(coordinate, env, O, PL, PR)
    dir, r, c = coordinate
    E′ = if dir == NORTH
        renormalize_north_edge((r, c), env, PL, PR, O)
    elseif dir == EAST
        renormalize_east_edge((r, c), env, PL, PR, O)
    elseif dir == SOUTH
        renormalize_south_edge((r, c), env, PL, PR, O)
    elseif dir == WEST
        renormalize_west_edge((r, c), env, PL, PR, O)
    end
    E′ /= dot(env.edges[coordinate...], E′)
    return E′ - env.edges[coordinate...]
end

# partial contractions; TODO: implement for different network types
function contract_UdEiCiEi(
        Ud::RightProjector{S, 3}, E::EdgeTensor{S, 3}, iCiEi::EdgeTensor{S, 3}, O::PEPSSandwich,
    ) where {S}
    @autoopt @tensor pr[χ_S; χ_E D_E_above D_E_below] :=
        Ud[χ_S; χ_SW D_S_above D_S_below] *
        E[χ_SW D_W_above D_W_below; χ_NW] *
        iCiEi[χ_NW D_N_above D_N_below; χ_E] *
        ket(O)[d; D_N_above D_E_above D_S_above D_W_above] *
        conj(bra(O)[d; D_N_below D_E_below D_S_below D_W_below])
    return pr
end
function contract_UdEiCiEi(
        Ud::RightProjector{S, 2}, E::EdgeTensor{S, 2}, iCiEi::EdgeTensor{S, 2}, O::PartitionFunctionTensor,
    ) where {S}
    @autoopt @tensor pr[χ_S; χ_E D_E] :=
        Ud[χ_S; χ_SW D_S] *
        E[χ_SW D_W; χ_NW] *
        iCiEi[χ_NW D_N; χ_E] *
        O[D_W D_S; D_N D_E]
    return pr
end

function contract_EiCiEVd(
        EiCi::EdgeTensor{S, 3}, E::EdgeTensor{S, 3}, Vd::LeftProjector{S, 3}, O::PEPSSandwich,
    ) where {S}
    @autoopt @tensor pl[χ_W D_W_above D_W_below; χ_S] :=
        Vd[χ_SE D_S_above D_S_below; χ_S] *
        E[χ_NE D_E_above D_E_below; χ_SE] *
        EiCi[χ_W D_N_above D_N_below; χ_NE] *
        ket(O)[d; D_N_above D_E_above D_S_above D_W_above] *
        conj(bra(O)[d; D_N_below D_E_below D_S_below D_W_below])
    return pl
end
function contract_EiCiEVd(
        EiCi::EdgeTensor{S, 2}, E::EdgeTensor{S, 2}, Vd::LeftProjector{S, 2}, O::PartitionFunctionTensor,
    ) where {S}
    @autoopt @tensor pl[χ_W D_W; χ_S] :=
        Vd[χ_SE D_S; χ_S] *
        E[χ_NE D_E; χ_SE] *
        EiCi[χ_W D_N; χ_NE] *
        O[D_W D_S; D_N D_E]
    return pl
end

function contract_EPL(
        E::EdgeTensor{S, 3}, PL::LeftProjector{S, 3}, O::PEPSSandwich,
    ) where {S}
    @autoopt @tensor eipl[χ_W D_W_above D_W_below D_S_above D_S_below; χ_S] :=
        PL[χ_N D_E_above D_E_below; χ_S] *
        E[χ_W D_N_above D_N_below; χ_N] *
        ket(O)[d; D_N_above D_E_above D_S_above D_W_above] *
        conj(bra(O)[d; D_N_below D_E_below D_S_below D_W_below])
    return eipl
end
function contract_EPL(
        E::EdgeTensor{S, 2}, PL::LeftProjector{S, 2}, O::PartitionFunctionTensor,
    ) where {S}
    @autoopt @tensor eipl[χ_W D_W D_S; χ_S] :=
        PL[χ_N D_E; χ_S] *
        E[χ_W D_N; χ_N] *
        O[D_W D_S; D_N D_E]
    return eipl
end

function contract_EiCiEPL(
        EiCi::EdgeTensor{S, 3}, EPL::LeftProjector{S, 5},
    ) where {S}
    @tensor ecepl[-1 -2 -3; -4] :=
        EPL[1 2 3 -2 -3; -4] *
        EiCi[-1 2 3; 1]
    return ecepl
end
function contract_EiCiEPL(
        EiCi::EdgeTensor{S, 2}, EPL::LeftProjector{S, 3},
    ) where {S}
    @tensor ecepl[-1 -2; -4] :=
        EPL[1 2 -2; -4] *
        EiCi[-1 2; 1]
    return ecepl
end

function contract_PREiCiE(
        PR::RightProjector{S, 3},
        E_N::EdgeTensor{S, 3},
        iCiE_E::EdgeTensor{S, 3},
        O::PEPSSandwich,
    ) where {S}
    @autoopt @tensor prece[χ_SW; χ_SE D_S_above D_S_below] :=
        PR[χ_SW; χ_NW D_W_above D_W_below] *
        E_N[χ_NW D_N_above D_N_below; χ_NE] *
        iCiE_E[χ_NE D_E_above D_E_below; χ_SE] *
        ket(O)[d; D_N_above D_E_above D_S_above D_W_above] *
        conj(bra(O)[d; D_N_below D_E_below D_S_below D_W_below])
    return prece
end
function contract_PREiCiE(
        PR::RightProjector{S, 2},
        E_N::EdgeTensor{S, 2},
        iCiE_E::EdgeTensor{S, 2},
        O::PartitionFunctionTensor,
    ) where {S}
    @autoopt @tensor prece[χ_SW; χ_SE D_S] :=
        PR[χ_SW; χ_NW D_W] *
        E_N[χ_NW D_N; χ_NE] *
        iCiE_E[χ_NE D_E; χ_SE] *
        O[D_W D_S; D_N D_E]
    return prece
end

function contract_PREPL(
        PR::RightProjector{S, 3}, EPL::LeftProjector{S, 5},
    ) where {S}
    @tensor E´[-1 -2 -3; -4] :=
        PR[-1; 1 2 3] * EPL[1 2 3 -2 -3; -4]
    return E´
end
function contract_PREPL(
        PR::RightProjector{S, 2}, EPL::LeftProjector{S, 3},
    ) where {S}
    @tensor E´[-1 -2; -4] :=
        PR[-1; 1 2] * EPL[1 2 -2; -4]
    return E´
end


# "Dense" contraction approach
# ----------------------------

# computation of characteristic equations by constructing full enlarged corners
function contract_asymmetric_characteristic_equation(
        ::Val{:implicit},
        C::CornerTensors, E::EdgeTensors,
        is::CornerTensors, s::CornerTensors,
        u::CornerTensors, v::CornerTensors,
        n::InfiniteSquareNetwork,
        Ud::RightProjectors, Vd::LeftProjectors,
        iCi::CornerTensors,
        ULd::RightProjectors, VRd::LeftProjectors,
        iSfp::CornerTensors,
    )
    coordinates = eachcoordinate(n, 1:4)
    nrows, ncols = size(n)

    # precompute rotated local sandwiches, enlarged corners, and projectors
    Or = map(coordinates) do co
        dir, r, c = co
        return _rotate_north_localsandwich(n[r, c], dir)
    end
    EC = map(coordinates) do co
        return TensorMap(EnlargedCorner(n, CTMRGEnv(iCi, E), co))
    end
    PR = map(coordinates) do co
        co′ = _proj_sinv_indices(co, nrows, ncols)
        return absorb_right(Ud[co...] * EC[co...], is[co′...])
    end
    PLpart = map(coordinates) do co
        co′ = _next_coordinate(co, nrows, ncols)
        return EC[co′...] * Vd[co...]
    end
    PL = map(coordinates) do co
        co′ = _proj_sinv_indices(co, nrows, ncols)
        return absorb_left(PLpart[co...], is[co′...])
    end

    # prepare partial contractions with projectors for F1 and F2

    # absorb corner into right side of edge
    EiCi = map(coordinates) do co
        return E[_left(co, nrows, ncols)...] * iCi[_above_left(co, nrows, ncols)...]
    end
    # pre-contract the top edge and its sandwich into the left projector
    EPL = map(coordinates) do co
        return contract_EPL(E[_above(co, nrows, ncols)...], PL[co...], Or[co...])
    end
    # pre-contract the top-left corner and left edge into the previous to complete the
    # top-left enlarged corner
    EiCiEPL = map(coordinates) do co
        return contract_EiCiEPL(EiCi[co...], EPL[co...])
    end

    # corners
    F1 = map(coordinates) do co
        co´ = _prev_coordinate(co, nrows, ncols)
        C´ = _contract_PR_PL(PR[co´...], EiCiEPL[co...])
        λC = dot(C[co...], C´)
        return C´ / λC - C[co...]
    end

    # edges
    F2 = map(coordinates) do co
        E´ = contract_PREPL(PR[_left_projector(co, nrows, ncols)...], EPL[co...])
        λ_E = dot(E[co...], E´)
        return E´ / λ_E - E[co...]
    end

    # halfinfinite environment
    F345 = map(coordinates) do co
        s´ = _contract_PR_PL(PR[co...], PLpart[co...])
        λs = dot(s[co...], s´)
        fp4 = s´ / λs - s[co...]

        co´ = _next_coordinate(co, nrows, ncols)
        fp3 = (ULd[co...] * EiCiEPL[co...]) * iSfp[co...] / λs - u[co...]
        fp5 = iSfp[co...] * (_contract_PR_M(PR[co...], EC[co´...]) * VRd[co...]) / λs - v[co...]

        return fp3, fp4, fp5
    end
    F3 = map(x -> x[1], F345)
    F4 = map(x -> x[2], F345)
    F5 = map(x -> x[3], F345)

    return F1, F2, F3, F4, F5
end


# "Sparse" contraction approach
# ----------------------------

# computation of characteristic equations using the 'smallest' possible partial contractions
function contract_asymmetric_characteristic_equation(
        ::Val{:implicit_sparse},
        C::CornerTensors, E::Array{<:EdgeTensor, 3},
        is::CornerTensors, s::CornerTensors,
        u::CornerTensors, v::CornerTensors,
        n::InfiniteSquareNetwork,
        Ud::RightProjectors, Vd::LeftProjectors,
        iCi::CornerTensors,
        ULd::RightProjectors, VRd::LeftProjectors,
        iSfp::CornerTensors,
    )

    coordinates = eachcoordinate(n, 1:4)
    nrows, ncols = size(n)

    # pre-processing: fix the twists all isometries beforehand
    # these are the ones to be used in @tensor contractions
    Udt = map(Ud) do ud
        return twistnondual(ud, 2:numind(ud))
    end
    Vdt = map(Vd) do vd
        return twistdual(vd, 1:(numind(vd) - 1))
    end

    # center everything around the corresponding enlarged corner position

    # pre-multiply these modified corners into edges
    EiCi = map(coordinates) do co
        return E[_left(co, nrows, ncols)...] * iCi[_above_left(co, nrows, ncols)...]
    end
    iCiE = map(coordinates) do co
        return absorb_left(E[_above(co, nrows, ncols)...], iCi[_above_left(co, nrows, ncols)...])
    end
    iCiEi = map(coordinates) do co
        co′ = _proj_sinv_indices(co, nrows, ncols)
        return iCiE[co...] * is[co′...]
    end

    # pre-rotate the local sandwiches
    Or = map(coordinates) do co
        dir, r, c = co
        return _rotate_north_localsandwich(n[r, c], dir)
    end

    # prepare the main partial contractions

    # the right projectors, WITH the full inverse on the outer right
    PR = map(coordinates) do co
        return contract_UdEiCiEi(
            Udt[co...],
            E[_left(co, nrows, ncols)...],
            iCiEi[co...],
            Or[co...],
        )
    end

    # the left projector, but WITHOUT the full inverse on the outer left
    # this way, PR * PLpart = S
    PLpart = map(coordinates) do co
        co´ = _next_coordinate(co, nrows, ncols)
        return contract_EiCiEVd(
            EiCi[co´...],
            E[_above(co´, nrows, ncols)...],
            Vdt[co...],
            Or[co[1], co´[2:3]...], # contraction expects one rotation less than _next_coordinate
        )
    end
    # and then also add it
    PL = map(coordinates) do co
        co′ = _proj_sinv_indices(co, nrows, ncols)
        return absorb_left(PLpart[co...], is[co′...])
    end

    # pre-contract the top edge and its sandwich into the left projector
    EPL = map(coordinates) do co
        return contract_EPL(E[_above(co, nrows, ncols)...], PL[co...], Or[co...])
    end

    # pre-contract the top-left corner and left edge into the previous to complete the
    # top-left enlarged corner
    EiCiEPL = map(coordinates) do co
        return contract_EiCiEPL(EiCi[co...], EPL[co...])
    end

    # contract the next enlarged corner with the right projector
    PREiCiE = map(coordinates) do co
        co´ = _next_coordinate(co, nrows, ncols)
        E_N = E[_left(co´, nrows, ncols)...]
        iCiE_E = iCiE[co´...]
        OO = Or[co[1], co´[2:3]...] # contraction expects one rotation less than _next_coordinate
        return contract_PREiCiE(PR[co...], E_N, iCiE_E, OO)
    end

    # corners
    F1 = map(coordinates) do co
        co´ = _prev_coordinate(co, nrows, ncols)
        C´ = _contract_PR_PL(PR[co´...], EiCiEPL[co...])
        λC = dot(C[co...], C´)
        return C´ / λC - C[co...]
    end

    # edges
    F2 = map(coordinates) do co
        E´ = contract_PREPL(PR[_left_projector(co, nrows, ncols)...], EPL[co...])
        λ_E = dot(E[co...], E´)
        return E´ / λ_E - E[co...]
    end

    # halfinfinite environment
    F345 = map(coordinates) do co
        s´ = _contract_PR_PL(PR[co...], PLpart[co...])
        λs = dot(s[co...], s´)
        f4 = s´ / λs - s[co...]

        f3 = (ULd[co...] * EiCiEPL[co...]) * iSfp[co...] / λs - u[co...]
        f5 = iSfp[co...] * (PREiCiE[co...] * VRd[co...]) / λs - v[co...]

        return f3, f4, f5
    end
    F3 = map(x -> x[1], F345)
    F4 = map(x -> x[2], F345)
    F5 = map(x -> x[3], F345)

    return F1, F2, F3, F4, F5
end


# Combine into characteristic equations
# -------------------------------------

# asymmetric simultaneous CTMRG with generic unit cells and sparse SVD
function generate_asymmetric_characteristic_equation(
        iSfp::CornerTensors,
        Ufp::LeftProjectors,
        Vfp::RightProjectors,
        ULfp::LeftProjectors,
        VRfp::RightProjectors,
        style::Val,
    )

    iSfp = real.(DiagonalTensorMap.(iSfp)) # use as constant preconditioner?
    coordinates = eachcoordinate(iSfp)
    nrows, ncols = size(iSfp)[2:3]

    # the main routine which uses both the singular values and their inverses
    function asymmetric_characteristic_equation(state, C, E, u, s, v)
        ## Prepare all the objects we need in the right parametrization
        is = map(inv, s)

        # outspace variation parametrization of isometries
        U = map(coordinates) do co
            return Ufp[co...] + ULfp[co...] * u[co...]
        end
        V = map(coordinates) do co
            return Vfp[co...] + v[co...] * VRfp[co...]
        end

        isqsR = map(fourthroot, adjoint.(is) .* is) # root that goes into the left projector
        isqsL = map(fourthroot, is .* adjoint.(is)) # root that goes into the right projector

        # pre-dagger the isometries, absorb the square roots
        Ud = map(coordinates) do co
            co′ = _leftvec_invfroot_indices(co, nrows, ncols)
            absorb_right(U[co...]', isqsR[co′...])
        end
        Vd = map(coordinates) do co
            co′ = _rightvec_invfroot_indices(co, nrows, ncols)
            absorb_left(V[co...]', isqsL[co′...])
        end
        ULd = map(coordinates) do co
            co′ = _leftvec_invfroot_indices(co, nrows, ncols)
            absorb_right(ULfp[co...]', isqsR[co′...])
        end
        VRd = map(coordinates) do co
            co′ = _rightvec_invfroot_indices(co, nrows, ncols)
            absorb_left(VRfp[co...]', isqsL[co′...])
        end

        # pre-contract full inverses into corners from both sides
        iCi = map(coordinates) do co
            co′ = _prev_coordinate(co, nrows, ncols)
            return is[co′...] * C[co...] * is[co...]
        end

        ## Perform the actual contractions
        F1, F2, F3, F4, F5 = contract_asymmetric_characteristic_equation(
            style,
            C, E,
            is, s,
            u, v,
            InfiniteSquareNetwork(state),
            Ud, Vd,
            iCi,
            ULd, VRd,
            iSfp,
        )

        return F1, F2, F3, F4, F5
    end

    return asymmetric_characteristic_equation
end
