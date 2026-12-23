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


# Contraction of the characteristic equations
# --------------------------------------------

# computation of characteristic equations by constructing full enlarged corners
function contract_asymmetric_characteristic_equation(
        C::CornerTensors, E::EdgeTensors,
        is::CornerTensors, s::CornerTensors,
        u::LeftProjectors, v::RightProjectors,
        n::InfiniteSquareNetwork,
        Ud::RightProjectors, Vd::LeftProjectors,
        iCi::CornerTensors,
        proj_u, proj_v,
        iSfp::CornerTensors;
        getsite = getindex,
    )
    coordinates = eachcoordinate(n, 1:4)
    nrows, ncols = size(n)
    allocator = TensorOperations.DefaultAllocator()

    # precompute rotated local sandwiches, enlarged corners, and projectors
    Or = map(coordinates) do co
        dir, r, c = co
        return _rotate_north_localsandwich(getsite(n, r, c), dir)
    end
    envi = CTMRGEnv(iCi, E)
    EC = map(coordinates) do co
        return TensorMap(_enlarged_corner(n, envi, co; getsite), allocator)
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
        return PEPSKit.contract_EPL(E[_above(co, nrows, ncols)...], PL[co...], Or[co...], allocator)
    end
    # pre-contract the top-left corner and left edge into the previous to complete the
    # top-left enlarged corner
    EiCiEPL = map(coordinates) do co
        return PEPSKit.contract_EiCiEPL(EiCi[co...], EPL[co...], allocator)
    end

    # corners
    F1 = map(coordinates) do co
        co´ = _prev_coordinate(co, nrows, ncols)
        C´ = _contract_PR_PL(PR[co´...], EiCiEPL[co...])
        λC = dot(C[co...], C´)
        return C[co...] - C´ / λC
    end

    # edges
    F2 = map(coordinates) do co
        E´ = PEPSKit.contract_PREPL(PR[_left_projector(co, nrows, ncols)...], EPL[co...], allocator)
        λ_E = dot(E[co...], E´)
        return E[co...] - E´ / λ_E
    end

    # halfinfinite environment
    F345 = map(coordinates) do co
        s´ = _contract_PR_PL(PR[co...], PLpart[co...])
        λs = dot(s[co...], s´)
        fp4 = s[co...] - s´ / λs

        co´ = _next_coordinate(co, nrows, ncols)
        fp3 = u[co...] - (proj_u(co, EiCiEPL[co...]) * iSfp[co...]) / λs
        fp5 = v[co...] - (iSfp[co...] * proj_v(co, _contract_PR_M(PR[co...], EC[co´...]))) / λs

        return fp3, fp4, fp5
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
        Vfp::RightProjectors;
        getsite = getindex,
    )

    iSfp = real.(DiagonalTensorMap.(iSfp)) # use as constant preconditioner?
    coordinates = eachcoordinate(iSfp)
    nrows, ncols = size(iSfp)[2:3]

    # Orthogonal complements without forming a null space: `U_L U_L^† = 1 - U_{fp} U_{fp}^†`.
    # Avoids materializing `ULd`/`VRd` on every evaluation, each as large as an enlarged
    # corner.
    perp_u(co, x) = x - Ufp[co...] * (Ufp[co...]' * x)
    perp_v(co, x) = x - (x * Vfp[co...]') * Vfp[co...]

    # the main routine which uses both the singular values and their inverses
    function asymmetric_characteristic_equation(n, C, E, u, s, v)
        ## Prepare all the objects we need in the right parametrization
        is = map(inv, s)

        # Outspace variation parametrization. Projecting on input keeps the component along
        # the isometry a decoupled identity block, so the adjoint preserves the constraint.
        U = map(coordinates) do co
            return Ufp[co...] + perp_u(co, u[co...])
        end
        V = map(coordinates) do co
            return Vfp[co...] + perp_v(co, v[co...])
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
        # the fourth roots now ride on the objects `ULd`/`VRd` were contracted with
        function proj_u(co, x)
            co′ = _leftvec_invfroot_indices(co, nrows, ncols)
            return perp_u(co, absorb_left(x, isqsR[co′...]))
        end
        function proj_v(co, x)
            co′ = _rightvec_invfroot_indices(co, nrows, ncols)
            return perp_v(co, absorb_right(x, isqsL[co′...]))
        end

        # pre-contract full inverses into corners from both sides
        iCi = map(coordinates) do co
            co′ = _prev_coordinate(co, nrows, ncols)
            return is[co′...] * C[co...] * is[co...]
        end

        ## Perform the actual contractions
        F1, F2, F3, F4, F5 = contract_asymmetric_characteristic_equation(
            C, E,
            is, s,
            u, v,
            n,
            Ud, Vd,
            iCi,
            proj_u, proj_v,
            iSfp;
            getsite,
        )

        return F1, F2, F3, F4, F5
    end

    return asymmetric_characteristic_equation
end
