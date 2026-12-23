# characterize boundary-MPS fixed points, for any unit cell (see `iteration.jl` for the
# conventions)

#
# Effective Hamiltonian contractions, without going through custom structs or planar contractions
#

# add twist first
function ∂C(C::CornerTensor{S}, GL::EdgeTensor{S}, GR::EdgeTensor{S}) where {S}
    GR = twistdual(GR, numind(GR))
    return _∂C(C, GL, GR)
end
# then do the contraction
@generated function _∂C(C::CornerTensor{S}, GL::EdgeTensor{S, N}, GR::EdgeTensor{S, N}) where {S, N}
    C´_e = tensorexpr(:C´, -1, -2)
    C_e = tensorexpr(:C, 1, 2)
    GL_e = tensorexpr(:GL, (-1, (3:(N + 1))...), 1)
    GR_e = tensorexpr(:GR, (2:(N + 1)...,), -2)
    return macroexpand(@__MODULE__, :(return @tensor $C´_e := $GL_e * $C_e * $GR_e))
end

# add a twist first
function ∂AC(AC::EdgeTensor, GL::EdgeTensor, O, GR::EdgeTensor)
    GR = twistdual(GR, numind(GR))
    return _∂AC(AC, GL, O, GR)
end
# then do the contraction
function _∂AC(AC::EdgeTensor{S, 3}, GL::EdgeTensor{S, 3}, O::PEPSSandwich, GR::EdgeTensor{S, 3}) where {S}
    return @autoopt @tensor AC′[χ_SW D_S_above D_S_below; χ_SE] :=
        GL[χ_SW D_W_above D_W_below; χ_NW] *
        AC[χ_NW D_N_above D_N_below; χ_NE] *
        GR[χ_NE D_E_above D_E_below; χ_SE] *
        ket(O)[d; D_N_above D_E_above D_S_above D_W_above] *
        conj(bra(O)[d; D_N_below D_E_below D_S_below D_W_below])
end
function _∂AC(AC::EdgeTensor{S, 2}, GL::EdgeTensor{S, 2}, O::PartitionFunctionTensor, GR::EdgeTensor{S, 2}) where {S}
    return @autoopt @tensor AC′[χ_SW D_S; χ_SE] :=
        GL[χ_SW D_W; χ_NW] *
        AC[χ_NW D_N; χ_NE] *
        GR[χ_NE D_E; χ_SE] *
        O[D_W D_S; D_N D_E]
end

#
# Characteristic equations
#

# Implicit null spaces: AL = AL_fp + P⊥ l and ARR = ARR_fp + r P⊥, as for the CTMRG projectors.
_perp_left(AL, x) = x - AL * (AL' * x)
_perp_right(ARR, x) = x - (x * ARR') * ARR

# the isometries parametrized by the variables `l` and `r`, at a fixed point `(ALfp, ARRfp)`
function _isometries(ALfp, ARRfp, l, r)
    AL = map((A, x) -> A + _perp_left(A, x), ALfp, l)
    ARR = map((A, x) -> A + _perp_right(A, x), ARRfp, r)
    return AL, map(repartition_left, ARR), ARR
end

# inverse of the diagonalized bonds of a fixed point
function _inverse_bonds(C)
    all(x -> all(b -> isdiag(last(b)), blocks(x)), C) ||
        throw(ArgumentError("the characteristic equations need diagonal bond matrices, see `diagonalize_center`"))
    return map(x -> sdiag_pow(real(DiagonalTensorMap(x)), -1), C)
end

# The centre tensor equations of one boundary MPS: with
# AC´[r, c] = ∂AC(AC[r - 1, c]; gl[r, c - 1], O[r, c], gr[r, c + 1]) and λ[r, c] = ⟨AC[r, c], AC´[r, c]⟩,
#     F1 = l[r, c] - P⊥(AC´[r, c] C[r, c]⁻¹)/λ[r, c]
#     F2 = r[r, c] - P⊥(C[r, c - 1]⁻¹ AC´[r, c])/λ[r, c]
#     F3 = c[r, c] - (AL[r, c]' AC´[r, c]/λ[r, c] + AC´[r, c + 1] ARR[r, c + 1]'/λ[r, c + 1])/2
# returns (F1, F2, F3) and λ
function center_equations(n, AL, AR, ARR, c, gl, gr, l, r, ALfp, ARRfp, iCfp; getsite)
    dims = size(AL)
    AC = center_tensors(AL, AR, c)
    AC´ = _cellmap(dims) do i, j
        return ∂AC(_at(AC, i - 1, j), _at(gl, i, j - 1), getsite(n, i, j), _at(gr, i, j + 1))
    end
    AC´R = map(repartition_right, AC´)
    λ = map(dot, AC, AC´)
    F1 = _cellmap((i, j) -> l[i, j] - _perp_left(ALfp[i, j], AC´[i, j] * iCfp[i, j]) / λ[i, j], dims)
    F2 = _cellmap((i, j) -> r[i, j] - _perp_right(ARRfp[i, j], _at(iCfp, i, j - 1) * AC´R[i, j]) / λ[i, j], dims)
    F3 = _cellmap(dims) do i, j
        return c[i, j] - (AL[i, j]' * AC´[i, j] / λ[i, j] + _at(AC´R, i, j + 1) * _at(ARR, i, j + 1)' / _at(λ, i, j + 1)) / 2
    end
    return (F1, F2, F3), λ
end

"""
    generate_boundary_mps_characteristic_equation((AL, AR, C, GL, GR); getsite = getindex)

The characteristic equations of one boundary MPS on top of its network at the fixed point
`(AL, AR, C, GL, GR)` (matrices of tensors, see `BoundaryMPSEnv`), as a function
`(network, l, r, c, gl, gr) -> (F1, F2, F3, F4, F5)` of matrices with the size of the unit cell:
the centre tensor equations (see `center_equations`) and the environment equations

    F4[r, c] = gl[r, c] - T_L(gl[r, c - 1]; O[r, c], AL[r - 1, c], AL[r, c])/λ[r, c]
    F5[r, c] = gr[r, c] - T_R(gr[r, c + 1]; O[r, c], AR[r - 1, c], AR[r, c])/λ[r, c]

with the normalization of [`mps_environments`](@ref).
"""
function generate_boundary_mps_characteristic_equation(
        (ALfp, ARfp, Cfp, GLfp, GRfp)::NTuple{5, Matrix}; getsite = getindex,
    )
    iCfp = _inverse_bonds(Cfp)
    ARRfp = map(repartition_right, ARfp)

    function boundary_mps_characteristic_equation(n, l, r, c, gl, gr)
        AL, AR, ARR = _isometries(ALfp, ARRfp, l, r)
        (F1, F2, F3), λ = center_equations(n, AL, AR, ARR, c, gl, gr, l, r, ALfp, ARRfp, iCfp; getsite)
        F4 = _cellmap(size(AL)) do i, j
            gl´ = _transfer_left(_at(gl, i, j - 1), getsite(n, i, j), _at(AL, i - 1, j), AL[i, j])
            return gl[i, j] - gl´ / λ[i, j]
        end
        F5 = _cellmap(size(AL)) do i, j
            gr´ = _transfer_right(_at(gr, i, j + 1), getsite(n, i, j), _at(AR, i - 1, j), AR[i, j])
            return gr[i, j] - gr´ / λ[i, j]
        end
        return F1, F2, F3, F4, F5
    end

    return boundary_mps_characteristic_equation
end

"""
    generate_mixed_environment_characteristic_equation(env::BoundaryMPSEnv; getsite = getindex)

The characteristic equations of the mixed environments of `env`, as a function
`(network, lt, rt, ct, lb, rb, cb, gl, gr) -> (F1, F2)`:

    gl´[r, c] = ETL(gl[r, c - 1]; O[r, c], ALt[r - 1, c], ARb[r + 1, c])
    λ[r, c]   = tr(Cb[r + 1, c] ∂C(Ct[r - 1, c]; gl´[r, c], gr[r, c + 1]))
    F1[r, c]  = gl[r, c] - gl´[r, c]/λ[r, c]
    F2[r, c]  = gr[r, c] - ETR(gr[r, c + 1]; O[r, c], ARt[r - 1, c], ALb[r + 1, c])/λ[r, c]

with the normalization of [`mixed_mps_environments`](@ref).
"""
function generate_mixed_environment_characteristic_equation(env::BoundaryMPSEnv; getsite = getindex)
    ALtfp, ARtfp, ALbfp, ARbfp = env.ALt, env.ARt, env.ALb, env.ARb
    ARRtfp = map(repartition_right, ARtfp)
    ARRbfp = map(repartition_right, ARbfp)

    function mixed_environment_characteristic_equation(n, lt, rt, ct, lb, rb, cb, gl, gr)
        ALt, ARt, _ = _isometries(ALtfp, ARRtfp, lt, rt)
        ALb, ARb, _ = _isometries(ALbfp, ARRbfp, lb, rb)
        dims = size(ALt)
        gl´ = _cellmap(dims) do i, j
            return edge_transfer_left(_at(gl, i, j - 1), getsite(n, i, j), _at(ALt, i - 1, j), _at(ARb, i + 1, j))
        end
        λ = _cellmap((i, j) -> tr_mixed_bond(_at(cb, i + 1, j), _at(ct, i - 1, j), gl´[i, j], _at(gr, i, j + 1)), dims)
        F1 = map((x, μ, y) -> y - x / μ, gl´, λ, gl)
        F2 = _cellmap(dims) do i, j
            gr´ = edge_transfer_right(_at(gr, i, j + 1), getsite(n, i, j), _at(ARt, i - 1, j), _at(ALb, i + 1, j))
            return gr[i, j] - gr´ / λ[i, j]
        end
        return F1, F2
    end

    return mixed_environment_characteristic_equation
end

"""
    generate_full_boundary_mps_characteristic_equation(env::BoundaryMPSEnv; getsite = getindex)

The twelve characteristic equations of an asymmetric boundary MPS environment, as a function
`(network, lt, rt, ct, glt, grt, lb, rb, cb, glb, grb, gl, gr) -> (F1, …, F12)`: those of the
top MPS, the bottom MPS (on the rotated network) and the mixed environments.
"""
function generate_full_boundary_mps_characteristic_equation(env::BoundaryMPSEnv; getsite = getindex)
    F_top = generate_boundary_mps_characteristic_equation(_top(env); getsite)
    F_bot = generate_boundary_mps_characteristic_equation(_bottom(env); getsite)
    F_mixed = generate_mixed_environment_characteristic_equation(env; getsite)

    function full_boundary_mps_characteristic_equation(
            n, lt, rt, ct, glt, grt, lb, rb, cb, glb, grb, gl, gr,
        )
        return (
            F_top(n, lt, rt, ct, glt, grt)...,
            rotate_bottom(F_bot(bottom_network(n), rotate_bottom((lb, rb, cb, glb, grb))...))...,
            F_mixed(n, lt, rt, ct, lb, rb, cb, gl, gr)...,
        )
    end

    return full_boundary_mps_characteristic_equation
end

"""
    generate_nested_boundary_mps_characteristic_equation((AL, AR, C, GL, GR), eigsolve_alg, rrule_alg; getsite = getindex)

The centre tensor equations of one boundary MPS (see `center_equations`), as a function
`(network, l, r, c) -> (F1, F2, F3)`, with the environments computed from the parametrized
isometries by [`mps_environments`](@ref) instead of being variables.
"""
function generate_nested_boundary_mps_characteristic_equation(
        (ALfp, ARfp, Cfp, GLfp, GRfp)::NTuple{5, Matrix}, eigsolve_alg, rrule_alg;
        getsite = getindex,
    )
    iCfp = _inverse_bonds(Cfp)
    ARRfp = map(repartition_right, ARfp)

    function nested_boundary_mps_characteristic_equation(n, l, r, c)
        AL, AR, ARR = _isometries(ALfp, ARRfp, l, r)
        gl, gr = mps_environments(AL, AR, c, n, eigsolve_alg, rrule_alg, GLfp, GRfp; getsite)
        F, _ = center_equations(n, AL, AR, ARR, c, gl, gr, l, r, ALfp, ARRfp, iCfp; getsite)
        return F
    end

    return nested_boundary_mps_characteristic_equation
end
