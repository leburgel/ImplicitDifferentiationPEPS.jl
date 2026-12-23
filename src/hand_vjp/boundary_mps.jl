# Boundary MPS characteristic equations (`generate_boundary_mps_characteristic_equation`), on
# matrices of tensors over the unit cell (indices periodic), at fixed sandwich O[i, j] = (A, Ā) and
# root (AL, AR, C, GL, GR), with ARR = repartition_right(AR) and iC = inv(C):
#
#     AL´  = AL + PL(l),   PL(X) = X − AL (AL' X)
#     ARR´ = ARR + PR(r),  PR(X) = X − (X ARR') ARR
#     AC[i, j]  = (AL´[i, j] c[i, j] + c[i, j - 1] ARR´[i, j])/2
#     AC´[i, j] = H(AC[i - 1, j]; gl[i, j - 1], O[i, j], gr[i, j + 1]),   λ = ⟨AC, AC´⟩
#     F1[i, j]  = l[i, j] − PL(AC´[i, j] iC[i, j])/λ[i, j]
#     F2[i, j]  = r[i, j] − PR(iC[i, j - 1] AC´R[i, j])/λ[i, j],   AC´R = repartition_right(AC´)
#     F3[i, j]  = c[i, j] − (AL´[i, j]' AC´[i, j]/λ[i, j] + AC´R[i, j + 1] ARR´[i, j + 1]'/λ[i, j + 1])/2
#     F4[i, j]  = gl[i, j] − TL(gl[i, j - 1]; AL´[i - 1, j], AL´[i, j])/λ[i, j]
#     F5[i, j]  = gr[i, j] − TR(gr[i, j + 1]; AR´[i - 1, j], AR´[i, j])/λ[i, j]
#
# The mixed environment equations of the asymmetric boundary MPS couple the top and bottom MPS:
#
#     gl´[i, j] = ETL(gl[i, j - 1]; ALt´[i - 1, j], ARb´[i + 1, j])
#     gr´[i, j] = ETR(gr[i, j + 1]; ARt´[i - 1, j], ALb´[i + 1, j])
#     λ[i, j]   = tr(cb[i + 1, j] ∂C(ct[i - 1, j]; gl´[i, j], gr[i, j + 1]))
#     F11 = gl − gl´/λ,   F12 = gr − gr´/λ
#
# with H = `_∂AC`, TL, TR = `_transfer_left/right` and ETL, ETR = PEPSKit's `edge_transfer_left/right`.
# The bottom MPS enters as the top MPS of the rotated network.
#
# Fermions: H and ∂C twist gr on its last leg, TL and TR the bottom isometry on its virtual legs.
# The adjoints of `@tensor` contractions twist the other factors as in halfinfinite.jl (`_adjtwist`).

const _tw = _adjtwist

# accumulation into matrices of tensors
_acc!(Δ, i, j, x) = (add!(Δ[mod1(i, size(Δ, 1)), mod1(j, size(Δ, 2))], x); Δ)

_g̃r(gr) = twistdual(gr, numind(gr))
_B̃(B) = twistdual(B, 2:3)

"""
    BoundaryMPSEnvVJP(network, (AL, AR, C, GL, GR))

Environment VJP of the boundary MPS characteristic equations at the root, mapping
`(ΔF1, …, ΔF5)` to `(Δl, Δr, Δc, Δgl, Δgr)`.
"""
struct BoundaryMPSEnvVJP{R <: NamedTuple}
    root::R
end

function BoundaryMPSEnvVJP(network, (AL, AR, C, GL, GR)::NTuple{5, AbstractMatrix})
    dims = size(AL)
    O = _cellmap((i, j) -> network[i, j], dims)
    ARR = map(repartition_right, AR)
    iC = map(x -> sdiag_pow(real(DiagonalTensorMap(x)), -1), C)
    AC = _cellmap((i, j) -> (absorb_right(AL[i, j], C[i, j]) + absorb_left(AR[i, j], _at(C, i, j - 1))) / 2, dims)
    AC´ = _cellmap((i, j) -> _∂AC(_at(AC, i - 1, j), _at(GL, i, j - 1), O[i, j], _g̃r(_at(GR, i, j + 1))), dims)
    AC´R = map(repartition_right, AC´)
    λ = map(dot, AC, AC´)
    TL = _cellmap((i, j) -> _transfer_left(_at(GL, i, j - 1), O[i, j], _at(AL, i - 1, j), AL[i, j]), dims)
    TR = _cellmap((i, j) -> _transfer_right(_at(GR, i, j + 1), O[i, j], _at(AR, i - 1, j), AR[i, j]), dims)
    partials = _boundary_mps_partials(O, AL, AR, GL, GR, AC)
    X1 = _cellmap(dims) do i, j
        Y = AC´[i, j] * iC[i, j]
        return Y - AL[i, j] * (AL[i, j]' * Y)
    end
    X2 = _cellmap(dims) do i, j
        Y = _at(iC, i, j - 1) * AC´R[i, j]
        return Y - (Y * ARR[i, j]') * ARR[i, j]
    end
    # the two halves of F3, X3R[i, j] enters F3[i, j - 1]
    X3L = map((L, X) -> L' * X, AL, AC´)
    X3R = map((X, R) -> X * R', AC´R, ARR)
    root = (; O, AL, AR, ARR, C, GL, GR, iC, AC, AC´, AC´R, λ, partials, X1, X2, X3L, X3R, TL, TR)
    return BoundaryMPSEnvVJP(root)
end

# partial contractions shared between applications of the adjoints of H, TL and TR
function _boundary_mps_partials(O::AbstractMatrix{<:PEPSSandwich}, AL, AR, GL, GR, AC)
    dims = size(O)
    A, Ā = map(ket, O), map(bra, O)
    # halves of H for the adjoints with respect to g̃r (PLh) and gl (PRh)
    PLh = _cellmap(dims) do i, j
        gl = _tw(_at(GL, i, j - 1); toout = (1,), edge = (3,))
        X = _tw(_at(AC, i - 1, j); tox = (4,), edge = (3,))
        a = _tw(A[i, j]; tox = (3,), toout = (4,), edge = (1,))
        ā = _tw(Ā[i, j]; tox = (3,), toout = (4,))
        @autoopt @tensor t[χ_sw D_Sa D_Sb; χ_ne D_Ea D_Eb] := gl[χ_sw D_Wa D_Wb; χ_nw] * X[χ_nw D_Na D_Nb; χ_ne] *
            a[d; D_Na D_Ea D_Sa D_Wa] * conj(ā[d; D_Nb D_Eb D_Sb D_Wb])
        return t
    end
    PRh = _cellmap(dims) do i, j
        X = _tw(_at(AC, i - 1, j); tox = (1,), edge = (3,))
        g̃r = _tw(_g̃r(_at(GR, i, j + 1)); toout = (4,), edge = (3,))
        a = _tw(A[i, j]; tox = (5,), toout = (4,), edge = (1,))
        ā = _tw(Ā[i, j]; tox = (5,), toout = (4,))
        @autoopt @tensor t[χ_nw D_Wa D_Wb; D_Sa D_Sb χ_se] := X[χ_nw D_Na D_Nb; χ_ne] * g̃r[χ_ne D_Ea D_Eb; χ_se] *
            a[d; D_Na D_Ea D_Sa D_Wa] * conj(ā[d; D_Nb D_Eb D_Sb D_Wb])
        return t
    end
    # TL and TR for the isometry above (QL1, QR1) and below (QL2, QR2) the site
    QL1 = _cellmap(dims) do i, j
        gl = _tw(_at(GL, i, j - 1); tox = (4,), edge = (1, 3))
        B̃ = _tw(_B̃(AL[i, j]); toout = (4,))
        a = _tw(A[i, j]; tox = (2,), toout = (3,), edge = (4, 1))
        ā = _tw(Ā[i, j]; tox = (2,), toout = (3,))
        @autoopt @tensor t[χ_nw D_Na D_Nb; χ_se D_Ea D_Eb] := conj(gl[χ_sw D_Wa D_Wb; χ_nw]) * B̃[χ_sw D_Sa D_Sb; χ_se] *
            conj(a[d; D_Na D_Ea D_Sa D_Wa]) * ā[d; D_Nb D_Eb D_Sb D_Wb]
        return t
    end
    QL2 = _cellmap(dims) do i, j
        gl = _tw(_at(GL, i, j - 1); tox = (1,), edge = (3,))
        T = _tw(_at(AL, i - 1, j); toout = (4,), edge = (3,))
        a = _tw(A[i, j]; tox = (4,), toout = (3,), edge = (1,))
        ā = _tw(Ā[i, j]; tox = (4,), toout = (3,))
        @autoopt @tensor t[χ_sw D_Sa D_Sb; χ_ne D_Ea D_Eb] := gl[χ_sw D_Wa D_Wb; χ_nw] * a[d; D_Na D_Ea D_Sa D_Wa] *
            conj(ā[d; D_Nb D_Eb D_Sb D_Wb]) * T[χ_nw D_Na D_Nb; χ_ne]
        return t
    end
    QR1 = _cellmap(dims) do i, j
        gr = _tw(_at(GR, i, j + 1); tox = (1,), edge = (4, 3))
        B̃ = _tw(_B̃(AR[i, j]); toout = (1,))
        a = _tw(A[i, j]; tox = (2,), toout = (5,), edge = (4, 1))
        ā = _tw(Ā[i, j]; tox = (2,), toout = (5,))
        @autoopt @tensor t[χ_ne D_Na D_Nb; D_Wa D_Wb χ_sw] := conj(gr[χ_ne D_Ea D_Eb; χ_se]) * B̃[χ_sw D_Sa D_Sb; χ_se] *
            conj(a[d; D_Na D_Ea D_Sa D_Wa]) * ā[d; D_Nb D_Eb D_Sb D_Wb]
        return t
    end
    QR2 = _cellmap(dims) do i, j
        gr = _tw(_at(GR, i, j + 1); tox = (4,), edge = (3,))
        T = _tw(_at(AR, i - 1, j); toout = (1,), edge = (3,))
        a = _tw(A[i, j]; tox = (4,), toout = (5,), edge = (1,))
        ā = _tw(Ā[i, j]; tox = (4,), toout = (5,))
        @autoopt @tensor t[χ_se D_Sa D_Sb; χ_nw D_Wa D_Wb] := gr[χ_ne D_Ea D_Eb; χ_se] * a[d; D_Na D_Ea D_Sa D_Wa] *
            conj(ā[d; D_Nb D_Eb D_Sb D_Wb]) * T[χ_nw D_Na D_Nb; χ_ne]
        return t
    end
    return (; PLh, PRh, QL1, QL2, QR1, QR2)
end
_boundary_mps_partials(O::AbstractMatrix{<:PartitionFunctionTensor}, AL, AR, GL, GR, AC) = (;)

# cotangents of AC´, TL, TR, λ and the halves of F3, shared by the environment and state VJPs
function _output_cotangents(vjp::BoundaryMPSEnvVJP, (ΔF1, ΔF2, ΔF3, ΔF4, ΔF5))
    (; AL, ARR, iC, AC, λ, X1, X2, X3L, X3R, TL, TR) = vjp.root
    dims = size(AL)
    cλ = map(conj, λ)

    # Fi = variable − Xi/λ
    Δλ = _cellmap(dims) do i, j
        s = dot(X1[i, j], ΔF1[i, j]) + dot(X2[i, j], ΔF2[i, j]) + dot(TL[i, j], ΔF4[i, j]) + dot(TR[i, j], ΔF5[i, j]) +
            (dot(X3L[i, j], ΔF3[i, j]) + dot(X3R[i, j], _at(ΔF3, i, j - 1))) / 2
        return s / cλ[i, j]^2
    end
    ΔX3L = _cellmap((i, j) -> ΔF3[i, j] / (-2 * cλ[i, j]), dims)
    ΔX3R = _cellmap((i, j) -> _at(ΔF3, i, j - 1) / (-2 * cλ[i, j]), dims)

    # X1 = PL(AC´ iC), X2 = PR(iC AC´R), X3L = AL' AC´, X3R = AC´R ARR', λ = ⟨AC, AC´⟩
    ΔAC´ = _cellmap(dims) do i, j
        Y = ΔF1[i, j] / -cλ[i, j]
        Y = Y - AL[i, j] * (AL[i, j]' * Y)
        d = Y * iC[i, j]'
        Z = ΔF2[i, j] / -cλ[i, j]
        Z = Z - (Z * ARR[i, j]') * ARR[i, j]
        dR = _at(iC, i, j - 1)' * Z
        d = mul!(d, AL[i, j], ΔX3L[i, j], true, true)
        dR = mul!(dR, ΔX3R[i, j], ARR[i, j], true, true)
        d = add!(d, AC[i, j], Δλ[i, j])
        return add!(d, repartition_left(dR))
    end
    ΔX4 = map((F, l) -> F / -l, ΔF4, cλ)
    ΔX5 = map((F, l) -> F / -l, ΔF5, cλ)
    return ΔAC´, ΔX4, ΔX5, Δλ, ΔX3L, ΔX3R
end

function (vjp::BoundaryMPSEnvVJP)(ΔF)
    (; O, AL, AR, ARR, C, GL, GR, AC, AC´, AC´R) = vjp.root
    ΔF1, ΔF2, ΔF3, ΔF4, ΔF5 = ΔF
    dims = size(AL)
    ΔAC´, ΔX4s, ΔX5s, Δλ, ΔX3L, ΔX3R = _output_cotangents(vjp, ΔF)
    ΔAL = map((X, Δ) -> X * Δ', AC´, ΔX3L)
    ΔARR = map((Δ, X) -> Δ' * X, ΔX3R, AC´R)
    ΔAR = map(zerovector, AR)
    ΔAC = map((X, l) -> X * conj(l), AC´, Δλ)
    Δgl = map(zerovector, GL)
    Δgr = map(zerovector, GR)

    for i in 1:dims[1], j in 1:dims[2]
        _site_adjoints!((ΔAC, ΔAL, ΔAR, Δgl, Δgr), vjp.root, O[i, j], i, j, ΔAC´[i, j], ΔX4s[i, j], ΔX5s[i, j])
    end

    # AC[i, j] = (absorb_right(AL[i, j], c[i, j]) + absorb_left(AR[i, j], c[i, j - 1]))/2
    Δc = map(zerovector, C)
    for i in 1:dims[1], j in 1:dims[2]
        ΔACh = ΔAC[i, j] / 2
        ΔACRh = repartition_right(ΔACh)
        c̃ = twistdual(C[i, j], 1)
        mul!(ΔAL[i, j], ΔACh, c̃', true, true)
        add!(Δc[i, j], twistdual(AL[i, j]' * ΔACh, 1))
        ÃRR = repartition_right(twistdual(AR[i, j], 1))
        _acc!(Δc, i, j - 1, ΔACRh * ÃRR')
        add!(ΔAR[i, j], twistdual(repartition_left(_at(C, i, j - 1)' * ΔACRh), 1))
        add!(ΔARR[i, j], repartition_right(ΔAR[i, j]))
    end

    # through the parametrizations, and the direct terms
    Δl = map((L, X, F) -> add!(X - L * (L' * X), F), AL, ΔAL, ΔF1)
    Δr = map((R, X, F) -> add!(X - (X * R') * R, F), ARR, ΔARR, ΔF2)
    Δc = map((X, F) -> add!(X, F), Δc, ΔF3)
    Δgl = map((X, F) -> add!(X, F), Δgl, ΔF4)
    Δgr = map((X, F) -> add!(X, F), Δgr, ΔF5)
    return (Δl, Δr, Δc, Δgl, Δgr)
end

# adjoints of H (cotangent δ), TL (ΔX4) and TR (ΔX5) at (i, j)
function _site_adjoints!((ΔAC, ΔAL, ΔAR, Δgl, Δgr), root, O::PEPSSandwich, i, j, δ, ΔX4, ΔX5)
    (; AL, AR, GL, GR, AC, partials) = root
    (; PLh, PRh, QL1, QL2, QR1, QR2) = partials
    a0, ā0 = ket(O), bra(O)
    # AC´[i, j] = H(AC[i - 1, j]; gl[i, j - 1], g̃r[i, j + 1])
    gl = _tw(_at(GL, i, j - 1); tox = (4,), toout = (1,), edge = (3,))
    g̃r = _tw(_g̃r(_at(GR, i, j + 1)); tox = (1,), toout = (4,), edge = (3,))
    a = _tw(a0; tox = (2,), toout = (4,), edge = (1,))
    ā = _tw(ā0; tox = (2,), toout = (4,))
    @autoopt @tensor δAC[χ_nw D_Na D_Nb; χ_ne] := conj(gl[χ_sw D_Wa D_Wb; χ_nw]) * δ[χ_sw D_Sa D_Sb; χ_se] *
        conj(g̃r[χ_ne D_Ea D_Eb; χ_se]) * conj(a[d; D_Na D_Ea D_Sa D_Wa]) * ā[d; D_Nb D_Eb D_Sb D_Wb]
    _acc!(ΔAC, i - 1, j, δAC)
    _H_environment_adjoints!((Δgl, Δgr), root, O, i, j, δ)

    # TL(gl[i, j - 1]; AL[i - 1, j], B̃ = twistdual(AL[i, j], 2:3))
    B̃ = _tw(_B̃(AL[i, j]); tox = (1,), toout = (4,))
    a = _tw(a0; tox = (5,), toout = (3,), edge = (4, 1))
    ā = _tw(ā0; tox = (5,), toout = (3,))
    T = _tw(_at(AL, i - 1, j); tox = (1,), toout = (4,), edge = (3,))
    @autoopt @tensor δgl[χ_sw D_Wa D_Wb; χ_nw] := ΔX4[χ_se D_Ea D_Eb; χ_ne] * B̃[χ_sw D_Sa D_Sb; χ_se] *
        conj(a[d; D_Na D_Ea D_Sa D_Wa]) * ā[d; D_Nb D_Eb D_Sb D_Wb] * conj(T[χ_nw D_Na D_Nb; χ_ne])
    _acc!(Δgl, i, j - 1, δgl)
    q1, q2 = QL1[i, j], QL2[i, j]
    @autoopt @tensor δT[χ_nw D_Na D_Nb; χ_ne] := q1[χ_nw D_Na D_Nb; χ_se D_Ea D_Eb] * ΔX4[χ_se D_Ea D_Eb; χ_ne]
    _acc!(ΔAL, i - 1, j, δT)
    @autoopt @tensor δB̃[χ_sw D_Sa D_Sb; χ_se] := q2[χ_sw D_Sa D_Sb; χ_ne D_Ea D_Eb] * conj(ΔX4[χ_se D_Ea D_Eb; χ_ne])
    _acc!(ΔAL, i, j, _B̃(δB̃))

    # TR(gr[i, j + 1]; AR[i - 1, j], B̃ = twistdual(AR[i, j], 2:3))
    B̃ = _tw(_B̃(AR[i, j]); tox = (4,), toout = (1,))
    a = _tw(a0; tox = (3,), toout = (5,), edge = (4, 1))
    ā = _tw(ā0; tox = (3,), toout = (5,))
    T = _tw(_at(AR, i - 1, j); tox = (4,), toout = (1,), edge = (3,))
    @autoopt @tensor δgr[χ_ne D_Ea D_Eb; χ_se] := ΔX5[χ_nw D_Wa D_Wb; χ_sw] * conj(T[χ_nw D_Na D_Nb; χ_ne]) *
        B̃[χ_sw D_Sa D_Sb; χ_se] * conj(a[d; D_Na D_Ea D_Sa D_Wa]) * ā[d; D_Nb D_Eb D_Sb D_Wb]
    _acc!(Δgr, i, j + 1, δgr)
    q1, q2 = QR1[i, j], QR2[i, j]
    @autoopt @tensor δT[χ_nw D_Na D_Nb; χ_ne] := ΔX5[χ_nw D_Wa D_Wb; χ_sw] * q1[χ_ne D_Na D_Nb; D_Wa D_Wb χ_sw]
    _acc!(ΔAR, i - 1, j, δT)
    @autoopt @tensor δB̃[χ_sw D_Sa D_Sb; χ_se] := q2[χ_se D_Sa D_Sb; χ_nw D_Wa D_Wb] * conj(ΔX5[χ_nw D_Wa D_Wb; χ_sw])
    _acc!(ΔAR, i, j, _B̃(δB̃))
    return nothing
end

# adjoints of H with respect to gl and gr at (i, j), from the halves of H
function _H_environment_adjoints!((Δgl, Δgr), root, ::PEPSSandwich, i, j, δ)
    (; PLh, PRh) = root.partials
    p = PRh[i, j]
    @autoopt @tensor δgl[χ_sw D_Wa D_Wb; χ_nw] := δ[χ_sw D_Sa D_Sb; χ_se] * conj(p[χ_nw D_Wa D_Wb; D_Sa D_Sb χ_se])
    _acc!(Δgl, i, j - 1, δgl)
    p = PLh[i, j]
    @autoopt @tensor δg̃r[χ_ne D_Ea D_Eb; χ_se] := conj(p[χ_sw D_Sa D_Sb; χ_ne D_Ea D_Eb]) * δ[χ_sw D_Sa D_Sb; χ_se]
    _acc!(Δgr, i, j + 1, _g̃r(δg̃r))
    return nothing
end

"""
    environment_cotangents(vjp::BoundaryMPSEnvVJP, ΔF)

Environment part `(Δgl, Δgr)` of the VJP of the centre tensor equations `(ΔF1, ΔF2, ΔF3)` alone,
with `ΔF4` and `ΔF5` taken as zero, through the adjoints of H with respect to the environments.
"""
function environment_cotangents(vjp::BoundaryMPSEnvVJP, ΔF)
    (; O, GL, GR) = vjp.root
    ΔAC´, = _output_cotangents(vjp, (ΔF[1], ΔF[2], ΔF[3], map(zerovector, GL), map(zerovector, GR)))
    Δgl = map(zerovector, GL)
    Δgr = map(zerovector, GR)
    for i in 1:size(O, 1), j in 1:size(O, 2)
        _H_environment_adjoints!((Δgl, Δgr), vjp.root, O[i, j], i, j, ΔAC´[i, j])
    end
    return Δgl, Δgr
end

"""
    state_vjp(vjp::BoundaryMPSEnvVJP, ΔF)

VJP of the boundary MPS characteristic equations with respect to the site tensors at the root, as
an `InfinitePEPS` or `InfinitePartitionFunction`.
"""
function state_vjp(vjp::BoundaryMPSEnvVJP, ΔF)
    (; O) = vjp.root
    ΔAC´, ΔX4, ΔX5 = _output_cotangents(vjp, ΔF)
    ΔO = _cellmap((i, j) -> _site_state_cotangent(vjp.root, O[i, j], i, j, ΔAC´[i, j], ΔX4[i, j], ΔX5[i, j]), size(O))
    return _network_state(ΔO, O[1, 1])
end

# cotangent of the site tensor at (i, j) through H, TL and TR, as the ket and as the bra
function _site_state_cotangent(root, O::PEPSSandwich, i, j, δ, δl, δr)
    (; AL, AR, GL, GR, AC) = root
    a0, ā0, gl0, gr0, X0 = ket(O), bra(O), _at(GL, i, j - 1), _at(GR, i, j + 1), _at(AC, i - 1, j)
    g̃r0 = _g̃r(gr0)

    # H: AC´[sw Sa Sb; se] = gl[sw Wa Wb; nw] X[nw Na Nb; ne] g̃r[ne Ea Eb; se] a conj(ā)
    gl = _tw(gl0; tox = (2,), toout = (1,), edge = (3,))
    X = _tw(X0; tox = (2,), edge = (3,))
    g̃r = _tw(g̃r0; tox = (2,), toout = (4,), edge = (3,))
    ā = _tw(ā0; tox = (1,), toout = (4,))
    @autoopt @tensor Δa[d; D_Na D_Ea D_Sa D_Wa] := δ[χ_sw D_Sa D_Sb; χ_se] * conj(gl[χ_sw D_Wa D_Wb; χ_nw]) *
        conj(X[χ_nw D_Na D_Nb; χ_ne]) * conj(g̃r[χ_ne D_Ea D_Eb; χ_se]) * ā[d; D_Nb D_Eb D_Sb D_Wb]
    gl = _tw(gl0; tox = (3,), toout = (1,))
    X = _tw(X0; tox = (3,))
    g̃r = _tw(g̃r0; tox = (3,), toout = (4,))
    a = _tw(a0; tox = (1,), toout = (4,))
    @autoopt @tensor Δa[d; D_Nb D_Eb D_Sb D_Wb] += conj(δ[χ_sw D_Sa D_Sb; χ_se]) * gl[χ_sw D_Wa D_Wb; χ_nw] *
        X[χ_nw D_Na D_Nb; χ_ne] * g̃r[χ_ne D_Ea D_Eb; χ_se] * a[d; D_Na D_Ea D_Sa D_Wa]

    # TL[se Ea Eb; ne] = gl[sw Wa Wb; nw] conj(B̃[sw Sa Sb; se]) a conj(ā) T[nw Na Nb; ne]
    T0, B̃0 = _at(AL, i - 1, j), _B̃(AL[i, j])
    gl = _tw(gl0; tox = (2,), edge = (1, 3))
    B̃ = _tw(B̃0; tox = (2,), toout = (4,))
    ā = _tw(ā0; tox = (1,), toout = (3,))
    T = _tw(T0; tox = (2,), toout = (4,), edge = (3,))
    @autoopt @tensor Δa[d; D_Na D_Ea D_Sa D_Wa] += δl[χ_se D_Ea D_Eb; χ_ne] * conj(gl[χ_sw D_Wa D_Wb; χ_nw]) *
        B̃[χ_sw D_Sa D_Sb; χ_se] * conj(T[χ_nw D_Na D_Nb; χ_ne]) * ā[d; D_Nb D_Eb D_Sb D_Wb]
    gl = _tw(gl0; tox = (3,), edge = (1,))
    B̃ = _tw(B̃0; tox = (3,), toout = (4,))
    a = _tw(a0; tox = (1,), toout = (3,), edge = (4,))
    T = _tw(T0; tox = (3,), toout = (4,))
    @autoopt @tensor Δa[d; D_Nb D_Eb D_Sb D_Wb] += conj(δl[χ_se D_Ea D_Eb; χ_ne]) * gl[χ_sw D_Wa D_Wb; χ_nw] *
        conj(B̃[χ_sw D_Sa D_Sb; χ_se]) * T[χ_nw D_Na D_Nb; χ_ne] * a[d; D_Na D_Ea D_Sa D_Wa]

    # TR[nw Wa Wb; sw] = gr[ne Ea Eb; se] conj(B̃[sw Sa Sb; se]) a conj(ā) T[nw Na Nb; ne]
    T0, B̃0 = _at(AR, i - 1, j), _B̃(AR[i, j])
    gr = _tw(gr0; tox = (2,), edge = (4, 3))
    B̃ = _tw(B̃0; tox = (2,), toout = (1,))
    ā = _tw(ā0; tox = (1,), toout = (5,))
    T = _tw(T0; tox = (2,), toout = (1,), edge = (3,))
    @autoopt @tensor Δa[d; D_Na D_Ea D_Sa D_Wa] += δr[χ_nw D_Wa D_Wb; χ_sw] * conj(gr[χ_ne D_Ea D_Eb; χ_se]) *
        B̃[χ_sw D_Sa D_Sb; χ_se] * conj(T[χ_nw D_Na D_Nb; χ_ne]) * ā[d; D_Nb D_Eb D_Sb D_Wb]
    gr = _tw(gr0; tox = (3,), edge = (4,))
    B̃ = _tw(B̃0; tox = (3,), toout = (1,))
    a = _tw(a0; tox = (1,), toout = (5,), edge = (4,))
    T = _tw(T0; tox = (3,), toout = (1,))
    @autoopt @tensor Δa[d; D_Nb D_Eb D_Sb D_Wb] += conj(δr[χ_nw D_Wa D_Wb; χ_sw]) * gr[χ_ne D_Ea D_Eb; χ_se] *
        conj(B̃[χ_sw D_Sa D_Sb; χ_se]) * T[χ_nw D_Na D_Nb; χ_ne] * a[d; D_Na D_Ea D_Sa D_Wa]
    return Δa
end

"""
    MixedEnvVJP(network, (ALt, ARt, Ct, ALb, ARb, Cb, GL, GR))

Environment VJP of the mixed environment equations at the root, mapping `(ΔF11, ΔF12)` to
`(Δlt, Δrt, Δct, Δlb, Δrb, Δcb, Δgl, Δgr)`.
"""
struct MixedEnvVJP{R <: NamedTuple}
    root::R
end

function MixedEnvVJP(network, (ALt, ARt, Ct, ALb, ARb, Cb, GL, GR)::NTuple{8, AbstractMatrix})
    dims = size(ALt)
    O = _cellmap((i, j) -> network[i, j], dims)
    gl´ = _cellmap((i, j) -> edge_transfer_left(_at(GL, i, j - 1), O[i, j], _at(ALt, i - 1, j), _at(ARb, i + 1, j)), dims)
    gr´ = _cellmap((i, j) -> edge_transfer_right(_at(GR, i, j + 1), O[i, j], _at(ARt, i - 1, j), _at(ALb, i + 1, j)), dims)
    partials = _mixed_partials(O, ALt, ARt, ALb, ARb, GL, GR)
    # bond contraction of λ
    DC = _cellmap((i, j) -> _∂C(_at(Ct, i - 1, j), gl´[i, j], _g̃r(_at(GR, i, j + 1))), dims)
    λ = _cellmap((i, j) -> tr(_at(Cb, i + 1, j) * DC[i, j]), dims)
    root = (; O, ALt, ARt, Ct, ALb, ARb, Cb, GL, GR, partials, gl´, gr´, DC, λ)
    return MixedEnvVJP(root)
end

# adjoints of the bond contraction of the mixed λ, DC[a; b] = gl´[a M; p] ct[p; q] g̃r[q M; b]
function _bond_adjoint_gl(δ, ct, g̃r::AbstractTensorMap{<:Any, <:Any, 3, 1})
    ct, g̃r = _tw(ct; tox = (1,)), _tw(g̃r; tox = (2, 3), toout = (4,))
    return @tensor t[a x y; p] := δ[a; b] * conj(ct[p; q]) * conj(g̃r[q x y; b])
end
function _bond_adjoint_gl(δ, ct, g̃r::AbstractTensorMap{<:Any, <:Any, 2, 1})
    ct, g̃r = _tw(ct; tox = (1,)), _tw(g̃r; tox = (2,), toout = (3,))
    return @tensor t[a x; p] := δ[a; b] * conj(ct[p; q]) * conj(g̃r[q x; b])
end
function _bond_adjoint_c(g::AbstractTensorMap{<:Any, <:Any, 3, 1}, δ, g̃r)
    g, g̃r = _tw(g; tox = (4,), toout = (1,)), _tw(g̃r; tox = (1,), toout = (4,))
    return @tensor t[p; q] := conj(g[a x y; p]) * δ[a; b] * conj(g̃r[q x y; b])
end
function _bond_adjoint_c(g::AbstractTensorMap{<:Any, <:Any, 2, 1}, δ, g̃r)
    g, g̃r = _tw(g; tox = (3,), toout = (1,)), _tw(g̃r; tox = (1,), toout = (3,))
    return @tensor t[p; q] := conj(g[a x; p]) * δ[a; b] * conj(g̃r[q x; b])
end
function _bond_adjoint_gr(g::AbstractTensorMap{<:Any, <:Any, 3, 1}, ct, δ)
    g, ct = _tw(g; tox = (2, 3), toout = (1,)), _tw(ct; tox = (2,))
    return @tensor t[q x y; b] := conj(g[a x y; p]) * conj(ct[p; q]) * δ[a; b]
end
function _bond_adjoint_gr(g::AbstractTensorMap{<:Any, <:Any, 2, 1}, ct, δ)
    g, ct = _tw(g; tox = (2,), toout = (1,)), _tw(ct; tox = (2,))
    return @tensor t[q x; b] := conj(g[a x; p]) * conj(ct[p; q]) * δ[a; b]
end

# partial contractions shared between applications of the adjoints of ETL and ETR
function _mixed_partials(O::AbstractMatrix{<:PEPSSandwich}, ALt, ARt, ALb, ARb, GL, GR)
    dims = size(O)
    A, Ā = map(ket, O), map(bra, O)
    M1 = _cellmap(dims) do i, j
        gl = _tw(_at(GL, i, j - 1); tox = (4,), edge = (3,))
        B = _tw(_at(ARb, i + 1, j); toout = (1,), edge = (3,))
        a = _tw(A[i, j]; tox = (2,), toout = (3,), edge = (1,))
        ā = _tw(Ā[i, j]; tox = (2,), toout = (3,))
        @autoopt @tensor t[χ_nw D_Na D_Nb; χ_se D_Ea D_Eb] := conj(gl[χ_sw D_Wa D_Wb; χ_nw]) * conj(B[χ_se D_Sa D_Sb; χ_sw]) *
            conj(a[d; D_Na D_Ea D_Sa D_Wa]) * ā[d; D_Nb D_Eb D_Sb D_Wb]
        return t
    end
    M2 = _cellmap(dims) do i, j
        gl = _tw(_at(GL, i, j - 1); tox = (1,), edge = (3,))
        T = _tw(_at(ALt, i - 1, j); toout = (4,), edge = (3,))
        a = _tw(A[i, j]; tox = (4,), toout = (3,), edge = (1,))
        ā = _tw(Ā[i, j]; tox = (4,), toout = (3,))
        @autoopt @tensor t[χ_sw D_Sa D_Sb; χ_ne D_Ea D_Eb] := conj(gl[χ_sw D_Wa D_Wb; χ_nw]) * conj(T[χ_nw D_Na D_Nb; χ_ne]) *
            conj(a[d; D_Na D_Ea D_Sa D_Wa]) * ā[d; D_Nb D_Eb D_Sb D_Wb]
        return t
    end
    M3 = _cellmap(dims) do i, j
        gr = _tw(_at(GR, i, j + 1); tox = (1,), edge = (3,))
        B = _tw(_at(ALb, i + 1, j); toout = (4,), edge = (3,))
        a = _tw(A[i, j]; tox = (2,), toout = (5,), edge = (1,))
        ā = _tw(Ā[i, j]; tox = (2,), toout = (5,))
        @autoopt @tensor t[χ_ne D_Na D_Nb; D_Wa D_Wb χ_sw] := conj(gr[χ_ne D_Ea D_Eb; χ_se]) * conj(B[χ_se D_Sa D_Sb; χ_sw]) *
            conj(a[d; D_Na D_Ea D_Sa D_Wa]) * ā[d; D_Nb D_Eb D_Sb D_Wb]
        return t
    end
    M4 = _cellmap(dims) do i, j
        gr = _tw(_at(GR, i, j + 1); tox = (4,), edge = (3,))
        T = _tw(_at(ARt, i - 1, j); toout = (1,), edge = (3,))
        a = _tw(A[i, j]; tox = (4,), toout = (5,), edge = (1,))
        ā = _tw(Ā[i, j]; tox = (4,), toout = (5,))
        @autoopt @tensor t[χ_se D_Sa D_Sb; χ_nw D_Wa D_Wb] := conj(gr[χ_ne D_Ea D_Eb; χ_se]) * conj(T[χ_nw D_Na D_Nb; χ_ne]) *
            conj(a[d; D_Na D_Ea D_Sa D_Wa]) * ā[d; D_Nb D_Eb D_Sb D_Wb]
        return t
    end
    return (; M1, M2, M3, M4)
end
_mixed_partials(O::AbstractMatrix{<:PartitionFunctionTensor}, ALt, ARt, ALb, ARb, GL, GR) = (;)

# cotangents of gl´, gr´, λ and DC, shared by the environment and state VJPs
function _output_cotangents(vjp::MixedEnvVJP, (ΔF11, ΔF12))
    (; Ct, Cb, GR, gl´, gr´, λ) = vjp.root
    dims = size(gl´)
    cλ = map(conj, λ)
    Δλ = _cellmap((i, j) -> (dot(gl´[i, j], ΔF11[i, j]) + dot(gr´[i, j], ΔF12[i, j])) / cλ[i, j]^2, dims)
    Δgr´ = map((F, l) -> F / -l, ΔF12, cλ)
    # λ = tr(cb[i + 1, j] DC[i, j])
    ΔDC = _cellmap((i, j) -> Δλ[i, j] * _at(Cb, i + 1, j)', dims)
    # through DC, and the direct term
    Δgl´ = _cellmap((i, j) -> add!(_bond_adjoint_gl(ΔDC[i, j], _at(Ct, i - 1, j), _g̃r(_at(GR, i, j + 1))), ΔF11[i, j], -inv(cλ[i, j])), dims)
    return Δgl´, Δgr´, Δλ, ΔDC
end

function (vjp::MixedEnvVJP)(ΔF)
    (; O, ALt, ARt, Ct, ALb, ARb, Cb, GL, GR, gl´, DC) = vjp.root
    ΔF11, ΔF12 = ΔF
    dims = size(ALt)
    ΔALt, ΔARt, ΔALb, ΔARb = map(X -> map(zerovector, X), (ALt, ARt, ALb, ARb))
    Δct, Δcb = map(zerovector, Ct), map(zerovector, Cb)
    Δgl, Δgr = map(zerovector, GL), map(zerovector, GR)
    Δgl´s, Δgr´s, Δλs, ΔDCs = _output_cotangents(vjp, ΔF)

    for i in 1:dims[1], j in 1:dims[2]
        Δgl´, Δgr´, δ = Δgl´s[i, j], Δgr´s[i, j], ΔDCs[i, j]

        # λ = tr(cb[i + 1, j] DC[i, j]), the gl´ part is already in Δgl´
        _acc!(Δcb, i + 1, j, Δλs[i, j] * DC[i, j]')
        _acc!(Δct, i - 1, j, _bond_adjoint_c(gl´[i, j], δ, _g̃r(_at(GR, i, j + 1))))
        _acc!(Δgr, i, j + 1, _g̃r(_bond_adjoint_gr(gl´[i, j], _at(Ct, i - 1, j), δ)))

        _mixed_site_adjoints!((ΔALt, ΔARt, ΔALb, ΔARb, Δgl, Δgr), vjp.root, O[i, j], i, j, Δgl´, Δgr´)
    end

    # through the parametrizations
    PL(L, X) = X - L * (L' * X)
    PR(R, X) = (Y = repartition_right(X); RR = repartition_right(R); Y - (Y * RR') * RR)
    Δlt, Δlb = map(PL, ALt, ΔALt), map(PL, ALb, ΔALb)
    Δrt, Δrb = map(PR, ARt, ΔARt), map(PR, ARb, ΔARb)
    Δgl = map((X, F) -> add!(X, F), Δgl, ΔF11)
    Δgr = map((X, F) -> add!(X, F), Δgr, ΔF12)
    return (Δlt, Δrt, Δct, Δlb, Δrb, Δcb, Δgl, Δgr)
end

# adjoints of ETL (cotangent Δgl´) and ETR (Δgr´) at (i, j)
function _mixed_site_adjoints!((ΔALt, ΔARt, ΔALb, ΔARb, Δgl, Δgr), root, O::PEPSSandwich, i, j, Δgl´, Δgr´)
    (; ALt, ARt, ALb, ARb, partials) = root
    (; M1, M2, M3, M4) = partials
    a0, ā0 = ket(O), bra(O)
    # gl´[i, j] = ETL(gl[i, j - 1]; ALt[i - 1, j], ARb[i + 1, j])
    T = _tw(_at(ALt, i - 1, j); tox = (1,), toout = (4,), edge = (3,))
    B = _tw(_at(ARb, i + 1, j); tox = (4,), toout = (1,), edge = (3,))
    a = _tw(a0; tox = (5,), toout = (3,), edge = (1,))
    ā = _tw(ā0; tox = (5,), toout = (3,))
    @autoopt @tensor δgl[χ_sw D_Wa D_Wb; χ_nw] := Δgl´[χ_se D_Ea D_Eb; χ_ne] * conj(T[χ_nw D_Na D_Nb; χ_ne]) *
        conj(B[χ_se D_Sa D_Sb; χ_sw]) * conj(a[d; D_Na D_Ea D_Sa D_Wa]) * ā[d; D_Nb D_Eb D_Sb D_Wb]
    _acc!(Δgl, i, j - 1, δgl)
    m1, m2 = M1[i, j], M2[i, j]
    @autoopt @tensor δT[χ_nw D_Na D_Nb; χ_ne] := m1[χ_nw D_Na D_Nb; χ_se D_Ea D_Eb] * Δgl´[χ_se D_Ea D_Eb; χ_ne]
    _acc!(ΔALt, i - 1, j, δT)
    @autoopt @tensor δB[χ_se D_Sa D_Sb; χ_sw] := m2[χ_sw D_Sa D_Sb; χ_ne D_Ea D_Eb] * Δgl´[χ_se D_Ea D_Eb; χ_ne]
    _acc!(ΔARb, i + 1, j, δB)

    # gr´[i, j] = ETR(gr[i, j + 1]; ARt[i - 1, j], ALb[i + 1, j])
    T = _tw(_at(ARt, i - 1, j); tox = (4,), toout = (1,), edge = (3,))
    B = _tw(_at(ALb, i + 1, j); tox = (1,), toout = (4,), edge = (3,))
    a = _tw(a0; tox = (3,), toout = (5,), edge = (1,))
    ā = _tw(ā0; tox = (3,), toout = (5,))
    @autoopt @tensor δgr[χ_ne D_Ea D_Eb; χ_se] := Δgr´[χ_nw D_Wa D_Wb; χ_sw] * conj(T[χ_nw D_Na D_Nb; χ_ne]) *
        conj(B[χ_se D_Sa D_Sb; χ_sw]) * conj(a[d; D_Na D_Ea D_Sa D_Wa]) * ā[d; D_Nb D_Eb D_Sb D_Wb]
    _acc!(Δgr, i, j + 1, δgr)
    m3, m4 = M3[i, j], M4[i, j]
    @autoopt @tensor δT[χ_nw D_Na D_Nb; χ_ne] := Δgr´[χ_nw D_Wa D_Wb; χ_sw] * m3[χ_ne D_Na D_Nb; D_Wa D_Wb χ_sw]
    _acc!(ΔARt, i - 1, j, δT)
    @autoopt @tensor δB[χ_se D_Sa D_Sb; χ_sw] := m4[χ_se D_Sa D_Sb; χ_nw D_Wa D_Wb] * Δgr´[χ_nw D_Wa D_Wb; χ_sw]
    _acc!(ΔALb, i + 1, j, δB)
    return nothing
end

"""
    state_vjp(vjp::MixedEnvVJP, ΔF)

VJP of the mixed environment equations with respect to the site tensors at the root.
"""
function state_vjp(vjp::MixedEnvVJP, ΔF)
    (; O) = vjp.root
    Δgl´, Δgr´ = _output_cotangents(vjp, ΔF)
    ΔO = _cellmap((i, j) -> _mixed_site_state_cotangent(vjp.root, O[i, j], i, j, Δgl´[i, j], Δgr´[i, j]), size(O))
    return _network_state(ΔO, O[1, 1])
end

# cotangent of the site tensor at (i, j) through ETL and ETR
function _mixed_site_state_cotangent(root, O::PEPSSandwich, i, j, δl, δr)
    (; ALt, ARt, ALb, ARb, GL, GR) = root
    a0, ā0, gl0, gr0 = ket(O), bra(O), _at(GL, i, j - 1), _at(GR, i, j + 1)

    # gl´[se Ea Eb; ne] = gl[sw Wa Wb; nw] T[nw Na Nb; ne] B[se Sa Sb; sw] a conj(ā)
    T0, B0 = _at(ALt, i - 1, j), _at(ARb, i + 1, j)
    gl = _tw(gl0; tox = (2,), edge = (3,))
    T = _tw(T0; tox = (2,), toout = (4,), edge = (3,))
    B = _tw(B0; tox = (2,), toout = (1,), edge = (3,))
    ā = _tw(ā0; tox = (1,), toout = (3,))
    @autoopt @tensor Δa[d; D_Na D_Ea D_Sa D_Wa] := δl[χ_se D_Ea D_Eb; χ_ne] * conj(gl[χ_sw D_Wa D_Wb; χ_nw]) *
        conj(T[χ_nw D_Na D_Nb; χ_ne]) * conj(B[χ_se D_Sa D_Sb; χ_sw]) * ā[d; D_Nb D_Eb D_Sb D_Wb]
    gl = _tw(gl0; tox = (3,))
    T = _tw(T0; tox = (3,), toout = (4,))
    B = _tw(B0; tox = (3,), toout = (1,))
    a = _tw(a0; tox = (1,), toout = (3,))
    @autoopt @tensor Δa[d; D_Nb D_Eb D_Sb D_Wb] += conj(δl[χ_se D_Ea D_Eb; χ_ne]) * gl[χ_sw D_Wa D_Wb; χ_nw] *
        T[χ_nw D_Na D_Nb; χ_ne] * B[χ_se D_Sa D_Sb; χ_sw] * a[d; D_Na D_Ea D_Sa D_Wa]

    # gr´[nw Wa Wb; sw] = gr[ne Ea Eb; se] T[nw Na Nb; ne] B[se Sa Sb; sw] a conj(ā)
    T0, B0 = _at(ARt, i - 1, j), _at(ALb, i + 1, j)
    gr = _tw(gr0; tox = (2,), edge = (3,))
    T = _tw(T0; tox = (2,), toout = (1,), edge = (3,))
    B = _tw(B0; tox = (2,), toout = (4,), edge = (3,))
    ā = _tw(ā0; tox = (1,), toout = (5,))
    @autoopt @tensor Δa[d; D_Na D_Ea D_Sa D_Wa] += δr[χ_nw D_Wa D_Wb; χ_sw] * conj(gr[χ_ne D_Ea D_Eb; χ_se]) *
        conj(T[χ_nw D_Na D_Nb; χ_ne]) * conj(B[χ_se D_Sa D_Sb; χ_sw]) * ā[d; D_Nb D_Eb D_Sb D_Wb]
    gr = _tw(gr0; tox = (3,))
    T = _tw(T0; tox = (3,), toout = (1,))
    B = _tw(B0; tox = (3,), toout = (4,))
    a = _tw(a0; tox = (1,), toout = (5,))
    @autoopt @tensor Δa[d; D_Nb D_Eb D_Sb D_Wb] += conj(δr[χ_nw D_Wa D_Wb; χ_sw]) * gr[χ_ne D_Ea D_Eb; χ_se] *
        T[χ_nw D_Na D_Nb; χ_ne] * B[χ_se D_Sa D_Sb; χ_sw] * a[d; D_Na D_Ea D_Sa D_Wa]
    return Δa
end

"""
    FullBoundaryMPSEnvVJP(top::BoundaryMPSEnvVJP, bottom::BoundaryMPSEnvVJP, mixed::MixedEnvVJP, rotate, rotate_state)

Environment VJP of the twelve characteristic equations of the asymmetric boundary MPS, combining
the top, the bottom (on the rotated network, mapped by `rotate`) and the mixed environment VJPs.
Maps `(ΔF1, …, ΔF12)` to the cotangents of `(lt, rt, ct, glt, grt, lb, rb, cb, glb, grb, gl, gr)`.
"""
struct FullBoundaryMPSEnvVJP{T <: BoundaryMPSEnvVJP, M <: MixedEnvVJP, F, G}
    top::T
    bottom::T
    mixed::M
    rotate::F
    rotate_state::G
end

function (vjp::FullBoundaryMPSEnvVJP)(ΔF)
    Δt = vjp.top(ΔF[1:5])
    Δb = vjp.rotate(vjp.bottom(vjp.rotate(ΔF[6:10])))
    Δm = vjp.mixed(ΔF[11:12])
    add(X, Y) = map((x, y) -> add!(x, y), X, Y)
    return (
        add(Δt[1], Δm[1]), add(Δt[2], Δm[2]), add(Δt[3], Δm[3]), Δt[4], Δt[5],
        add(Δb[1], Δm[4]), add(Δb[2], Δm[5]), add(Δb[3], Δm[6]), Δb[4], Δb[5],
        Δm[7], Δm[8],
    )
end

# the bottom part in the frame of the rotated network; the mixed environments do not enter the
# centre tensor equations
function environment_cotangents(vjp::FullBoundaryMPSEnvVJP, ΔF)
    Δglt, Δgrt = environment_cotangents(vjp.top, ΔF[1:5])
    ΔFb = vjp.rotate(ΔF[6:10])
    Δglb, Δgrb = environment_cotangents(vjp.bottom, ΔFb)
    _, _, _, Δglb, Δgrb = vjp.rotate((ΔFb[1:3]..., Δglb, Δgrb))
    return Δglt, Δgrt, Δglb, Δgrb, map(zerovector, ΔF[11]), map(zerovector, ΔF[12])
end

"""
    state_vjp(vjp::FullBoundaryMPSEnvVJP, ΔF)

VJP of the twelve characteristic equations with respect to the site tensors at the root, with the
bottom contribution rotated back by `rotate_state`.
"""
function state_vjp(vjp::FullBoundaryMPSEnvVJP, ΔF)
    Δtop = state_vjp(vjp.top, ΔF[1:5])
    Δbot = vjp.rotate_state(state_vjp(vjp.bottom, vjp.rotate(ΔF[6:10])))
    Δmixed = state_vjp(vjp.mixed, ΔF[11:12])
    return _network_state(unitcell(Δtop) .+ unitcell(Δbot) .+ unitcell(Δmixed), vjp.top.root.O[1, 1])
end

#
# Partition functions
#
# The same equations with O[W S; N E] in place of the sandwich; H, TL, TR, ETL and ETR dispatch on O.


# adjoints of H with respect to gl and gr at (i, j)
function _H_environment_adjoints!((Δgl, Δgr), root, O0::PartitionFunctionTensor, i, j, δ)
    (; GL, GR, AC) = root
    gl0, g̃r0, X0 = _at(GL, i, j - 1), _g̃r(_at(GR, i, j + 1)), _at(AC, i - 1, j)
    X = _tw(X0; tox = (1,))
    g̃r = _tw(g̃r0; toout = (3,))
    O = _tw(O0; tox = (1,), toout = (2,))
    @tensor δgl[χ_sw D_W; χ_nw] := δ[χ_sw D_S; χ_se] * conj(X[χ_nw D_N; χ_ne]) * conj(g̃r[χ_ne D_E; χ_se]) * conj(O[D_W D_S; D_N D_E])
    _acc!(Δgl, i, j - 1, δgl)
    gl = _tw(gl0; toout = (1,))
    X = _tw(X0; tox = (3,))
    O = _tw(O0; tox = (4,), toout = (2,))
    @tensor δg̃r[χ_ne D_E; χ_se] := conj(gl[χ_sw D_W; χ_nw]) * conj(X[χ_nw D_N; χ_ne]) * δ[χ_sw D_S; χ_se] * conj(O[D_W D_S; D_N D_E])
    _acc!(Δgr, i, j + 1, _g̃r(δg̃r))
    return nothing
end

function _site_adjoints!((ΔAC, ΔAL, ΔAR, Δgl, Δgr), root, O0::PartitionFunctionTensor, i, j, δ, ΔX4, ΔX5)
    (; AL, AR, GL, GR, AC) = root
    gl0, g̃r0, X0 = _at(GL, i, j - 1), _g̃r(_at(GR, i, j + 1)), _at(AC, i - 1, j)

    # AC´ = H: t[sw S; se] = gl[sw W; nw] X[nw N; ne] g̃r[ne E; se] O[W S; N E]
    gl = _tw(gl0; tox = (3,), toout = (1,))
    g̃r = _tw(g̃r0; tox = (1,), toout = (3,))
    O = _tw(O0; tox = (3,), toout = (2,))
    @tensor δX[χ_nw D_N; χ_ne] := conj(gl[χ_sw D_W; χ_nw]) * δ[χ_sw D_S; χ_se] * conj(g̃r[χ_ne D_E; χ_se]) * conj(O[D_W D_S; D_N D_E])
    _acc!(ΔAC, i - 1, j, δX)
    _H_environment_adjoints!((Δgl, Δgr), root, O0, i, j, δ)

    # TL: t[se E; ne] = g̃l[sw W; nw] conj(B[sw S; se]) Õ[W S; N E] T[nw N; ne], (g̃l, Õ) = _twist_left(gl, O)
    T0, B0 = _at(AL, i - 1, j), AL[i, j]
    g̃l0, Õ0 = _twist_left(gl0, O0)
    B = _tw(B0; tox = (1,), toout = (3,))
    O = _tw(Õ0; tox = (1,), toout = (4,), edge = (2,))
    T = _tw(T0; tox = (1,), toout = (3,))
    @tensor δg̃l[χ_sw D_W; χ_nw] := ΔX4[χ_se D_E; χ_ne] * B[χ_sw D_S; χ_se] * conj(O[D_W D_S; D_N D_E]) * conj(T[χ_nw D_N; χ_ne])
    _acc!(Δgl, i, j - 1, first(_twist_left(δg̃l, O0)))
    gl = _tw(g̃l0; tox = (3,), edge = (1,))
    B = _tw(B0; toout = (3,))
    O = _tw(Õ0; tox = (3,), toout = (4,), edge = (2,))
    @tensor δT[χ_nw D_N; χ_ne] := conj(gl[χ_sw D_W; χ_nw]) * B[χ_sw D_S; χ_se] * conj(O[D_W D_S; D_N D_E]) * ΔX4[χ_se D_E; χ_ne]
    _acc!(ΔAL, i - 1, j, δT)
    gl = _tw(g̃l0; tox = (1,))
    O = _tw(Õ0; tox = (2,), toout = (4,))
    T = _tw(T0; toout = (3,))
    @tensor δB[χ_sw D_S; χ_se] := gl[χ_sw D_W; χ_nw] * O[D_W D_S; D_N D_E] * T[χ_nw D_N; χ_ne] * conj(ΔX4[χ_se D_E; χ_ne])
    _acc!(ΔAL, i, j, δB)

    # TR: t[nw W; sw] = g̃r[ne E; se] conj(B[sw S; se]) Õ[W S; N E] T[nw N; ne], (g̃r, Õ) = _twist_right(gr, O)
    T0, B0 = _at(AR, i - 1, j), AR[i, j]
    g̃r0, Õ0 = _twist_right(_at(GR, i, j + 1), O0)
    B = _tw(B0; tox = (3,), toout = (1,))
    O = _tw(Õ0; tox = (4,), toout = (1,), edge = (2,))
    T = _tw(T0; tox = (3,), toout = (1,))
    @tensor δg̃r[χ_ne D_E; χ_se] := ΔX5[χ_nw D_W; χ_sw] * B[χ_sw D_S; χ_se] * conj(O[D_W D_S; D_N D_E]) * conj(T[χ_nw D_N; χ_ne])
    _acc!(Δgr, i, j + 1, first(_twist_right(δg̃r, O0)))
    gr = _tw(g̃r0; tox = (1,), edge = (3,))
    B = _tw(B0; toout = (1,))
    O = _tw(Õ0; tox = (3,), toout = (1,), edge = (2,))
    @tensor δT[χ_nw D_N; χ_ne] := ΔX5[χ_nw D_W; χ_sw] * conj(gr[χ_ne D_E; χ_se]) * B[χ_sw D_S; χ_se] * conj(O[D_W D_S; D_N D_E])
    _acc!(ΔAR, i - 1, j, δT)
    gr = _tw(g̃r0; tox = (3,))
    O = _tw(Õ0; tox = (2,), toout = (1,))
    T = _tw(T0; toout = (1,))
    @tensor δB[χ_sw D_S; χ_se] := gr[χ_ne D_E; χ_se] * O[D_W D_S; D_N D_E] * T[χ_nw D_N; χ_ne] * conj(ΔX5[χ_nw D_W; χ_sw])
    _acc!(ΔAR, i, j, δB)
    return nothing
end

function _site_state_cotangent(root, O::PartitionFunctionTensor, i, j, δ, δl, δr)
    (; AL, AR, GL, GR, AC) = root
    gl0, gr0, g̃r0, X0 = _at(GL, i, j - 1), _at(GR, i, j + 1), _g̃r(_at(GR, i, j + 1)), _at(AC, i - 1, j)

    # H
    gl = _tw(gl0; tox = (2,), toout = (1,))
    X = _tw(X0; tox = (2,))
    g̃r = _tw(g̃r0; tox = (2,), toout = (3,))
    @tensor ΔO[D_W D_S; D_N D_E] := conj(gl[χ_sw D_W; χ_nw]) * δ[χ_sw D_S; χ_se] * conj(X[χ_nw D_N; χ_ne]) * conj(g̃r[χ_ne D_E; χ_se])

    # TL, with respect to Õ, mapped back by the same twists
    T0, B0 = _at(AL, i - 1, j), AL[i, j]
    g̃l0, _ = _twist_left(gl0, O)
    gl = _tw(g̃l0; tox = (2,), edge = (1,))
    B = _tw(B0; tox = (2,), toout = (3,))
    T = _tw(T0; tox = (2,), toout = (3,))
    @tensor ΔÕ[D_W D_S; D_N D_E] := conj(gl[χ_sw D_W; χ_nw]) * B[χ_sw D_S; χ_se] * conj(T[χ_nw D_N; χ_ne]) * δl[χ_se D_E; χ_ne]
    add!(ΔO, last(_twist_left(gl0, ΔÕ)))

    # TR
    T0, B0 = _at(AR, i - 1, j), AR[i, j]
    g̃r0, _ = _twist_right(gr0, O)
    gr = _tw(g̃r0; tox = (2,), edge = (3,))
    B = _tw(B0; tox = (2,), toout = (1,))
    T = _tw(T0; tox = (2,), toout = (1,))
    @tensor ΔÕ[D_W D_S; D_N D_E] := conj(gr[χ_ne D_E; χ_se]) * B[χ_sw D_S; χ_se] * conj(T[χ_nw D_N; χ_ne]) * δr[χ_nw D_W; χ_sw]
    add!(ΔO, last(_twist_right(gr0, ΔÕ)))
    return ΔO
end

function _mixed_site_adjoints!((ΔALt, ΔARt, ΔALb, ΔARb, Δgl, Δgr), root, O0::PartitionFunctionTensor, i, j, Δgl´, Δgr´)
    (; ALt, ARt, ALb, ARb, GL, GR) = root

    # gl´ = ETL: t[se E; ne] = gl[sw W; nw] T[nw N; ne] B[se S; sw] O[W S; N E], T = ALt[i - 1, j], B = ARb[i + 1, j]
    gl0, T0, B0 = _at(GL, i, j - 1), _at(ALt, i - 1, j), _at(ARb, i + 1, j)
    T = _tw(T0; tox = (1,), toout = (3,))
    B = _tw(B0; tox = (3,), toout = (1,))
    O = _tw(O0; tox = (1,), toout = (4,))
    @tensor δgl[χ_sw D_W; χ_nw] := Δgl´[χ_se D_E; χ_ne] * conj(T[χ_nw D_N; χ_ne]) * conj(B[χ_se D_S; χ_sw]) * conj(O[D_W D_S; D_N D_E])
    _acc!(Δgl, i, j - 1, δgl)
    gl = _tw(gl0; tox = (3,))
    B = _tw(B0; toout = (1,))
    O = _tw(O0; tox = (3,), toout = (4,))
    @tensor δT[χ_nw D_N; χ_ne] := conj(gl[χ_sw D_W; χ_nw]) * conj(B[χ_se D_S; χ_sw]) * conj(O[D_W D_S; D_N D_E]) * Δgl´[χ_se D_E; χ_ne]
    _acc!(ΔALt, i - 1, j, δT)
    gl = _tw(gl0; tox = (1,))
    T = _tw(T0; toout = (3,))
    O = _tw(O0; tox = (2,), toout = (4,))
    @tensor δB[χ_se D_S; χ_sw] := conj(gl[χ_sw D_W; χ_nw]) * conj(T[χ_nw D_N; χ_ne]) * conj(O[D_W D_S; D_N D_E]) * Δgl´[χ_se D_E; χ_ne]
    _acc!(ΔARb, i + 1, j, δB)

    # gr´ = ETR: t[nw W; sw] = gr[ne E; se] T[nw N; ne] B[se S; sw] O[W S; N E], T = ARt[i - 1, j], B = ALb[i + 1, j]
    gr0, T0, B0 = _at(GR, i, j + 1), _at(ARt, i - 1, j), _at(ALb, i + 1, j)
    T = _tw(T0; tox = (3,), toout = (1,))
    B = _tw(B0; tox = (1,), toout = (3,))
    O = _tw(O0; tox = (4,), toout = (1,))
    @tensor δgr[χ_ne D_E; χ_se] := Δgr´[χ_nw D_W; χ_sw] * conj(T[χ_nw D_N; χ_ne]) * conj(B[χ_se D_S; χ_sw]) * conj(O[D_W D_S; D_N D_E])
    _acc!(Δgr, i, j + 1, δgr)
    gr = _tw(gr0; tox = (1,))
    B = _tw(B0; toout = (3,))
    O = _tw(O0; tox = (3,), toout = (1,))
    @tensor δT[χ_nw D_N; χ_ne] := conj(gr[χ_ne D_E; χ_se]) * conj(B[χ_se D_S; χ_sw]) * conj(O[D_W D_S; D_N D_E]) * Δgr´[χ_nw D_W; χ_sw]
    _acc!(ΔARt, i - 1, j, δT)
    gr = _tw(gr0; tox = (3,))
    T = _tw(T0; toout = (1,))
    O = _tw(O0; tox = (2,), toout = (1,))
    @tensor δB[χ_se D_S; χ_sw] := conj(gr[χ_ne D_E; χ_se]) * conj(T[χ_nw D_N; χ_ne]) * conj(O[D_W D_S; D_N D_E]) * Δgr´[χ_nw D_W; χ_sw]
    _acc!(ΔALb, i + 1, j, δB)
    return nothing
end

function _mixed_site_state_cotangent(root, O::PartitionFunctionTensor, i, j, δl, δr)
    (; ALt, ARt, ALb, ARb, GL, GR) = root
    gl = _tw(_at(GL, i, j - 1); tox = (2,))
    T = _tw(_at(ALt, i - 1, j); tox = (2,), toout = (3,))
    B = _tw(_at(ARb, i + 1, j); tox = (2,), toout = (1,))
    @tensor ΔO[D_W D_S; D_N D_E] := conj(gl[χ_sw D_W; χ_nw]) * conj(T[χ_nw D_N; χ_ne]) * conj(B[χ_se D_S; χ_sw]) * δl[χ_se D_E; χ_ne]
    gr = _tw(_at(GR, i, j + 1); tox = (2,))
    T = _tw(_at(ARt, i - 1, j); tox = (2,), toout = (1,))
    B = _tw(_at(ALb, i + 1, j); tox = (2,), toout = (3,))
    @tensor ΔO[D_W D_S; D_N D_E] += conj(gr[χ_ne D_E; χ_se]) * conj(T[χ_nw D_N; χ_ne]) * conj(B[χ_se D_S; χ_sw]) * δr[χ_nw D_W; χ_sw]
    return ΔO
end
