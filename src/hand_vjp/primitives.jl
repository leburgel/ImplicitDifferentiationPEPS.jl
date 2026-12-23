# Adjoints of the primitives shared by the hand-written VJPs of the boundary MPS characteristic
# equations, and the partition-function methods of PEPSKit's hand-written pullbacks of the CTMRG
# characteristic equations, which only cover PEPS sandwiches.

# fermionic twists of a factor B in the adjoint with respect to another factor: legs `tox` if not
# dual, legs `toout` if dual, and legs `edge` always
function _adjtwist(B; tox = (), toout = (), edge = ())
    inds = (filter(i -> !isdual(space(B, i)), collect(tox))..., filter(i -> isdual(space(B, i)), collect(toout))..., edge...)
    return twist(B, inds)
end

# EPL = contract_EPL(E, PL, O): EPL[χW DW DS; χS] = PL[χN DE; χS] E[χW DN; χN] O[DW DS; DN DE]
function PEPSKit._epl_pullback(
        ΔEPL, E, PL, O::PartitionFunctionTensor, allocator,
        ::Val{state} = Val(false), ::Val{env} = Val((true, true))
    ) where {state, env}
    ΔE = ΔPL = ΔO = nothing
    if env[1]
        PLe, Oe = _adjtwist(PL; tox = (1,), toout = (3,)), _adjtwist(O; tox = (3,), toout = (1, 2))
        @tensor allocator = allocator ΔE[χW DN; χN] :=
            ΔEPL[χW DW DS; χS] * conj(Oe[DW DS; DN DE]) * conj(PLe[χN DE; χS])
    end
    if env[2]
        Ep, Op = _adjtwist(E; tox = (3,), toout = (1,)), _adjtwist(O; tox = (4,), toout = (1, 2))
        @tensor allocator = allocator ΔPL[χN DE; χS] :=
            ΔEPL[χW DW DS; χS] * conj(Op[DW DS; DN DE]) * conj(Ep[χW DN; χN])
    end
    if state
        Eo, PLo = _adjtwist(E; tox = (2,), toout = (1,)), _adjtwist(PL; tox = (2,), toout = (3,))
        @tensor allocator = allocator ΔO[DW DS; DN DE] :=
            ΔEPL[χW DW DS; χS] * conj(Eo[χW DN; χN]) * conj(PLo[χN DE; χS])
    end
    return ΔE, ΔPL, ΔO
end

# EC = enlarge_northwest_corner(E1, C, E2, O), E1C = E1 C:
#   corner[χS DS; χE DE] = E1C[χS DW; χ2] E2[χ2 DN; χE] O[DW DS; DN DE]
function PEPSKit._ec_pullback(
        ΔEC, E1C, E2, O::PartitionFunctionTensor, allocator,
        ::Val{state} = Val(false), ::Val{env} = Val((true, true))
    ) where {state, env}
    ΔE1C = ΔE2 = ΔO = nothing
    if env[1]
        E2a, Oa = _adjtwist(E2; tox = (1,), toout = (3,)), _adjtwist(O; tox = (1,), toout = (2, 4))
        @tensor allocator = allocator ΔE1C[χS DW; χ2] :=
            ΔEC[χS DS; χE DE] * conj(Oa[DW DS; DN DE]) * conj(E2a[χ2 DN; χE])
    end
    if env[2]
        E1Cb, Ob = _adjtwist(E1C; tox = (3,), toout = (1,)), _adjtwist(O; tox = (3,), toout = (2, 4))
        @tensor allocator = allocator ΔE2[χ2 DN; χE] :=
            ΔEC[χS DS; χE DE] * conj(Ob[DW DS; DN DE]) * conj(E1Cb[χS DW; χ2])
    end
    if state
        E1Co, E2o = _adjtwist(E1C; tox = (2,), toout = (1,)), _adjtwist(E2; tox = (2,), toout = (3,))
        @tensor allocator = allocator ΔO[DW DS; DN DE] :=
            ΔEC[χS DS; χE DE] * conj(E1Co[χS DW; χ2]) * conj(E2o[χ2 DN; χE])
    end
    return ΔE1C, ΔE2, ΔO
end

# Partition-function methods of PEPSKit's partial contractions of the characteristic equations

# EnVd[χNNW DW DS; χE] = Vd[χNNE DE; χE] En[χNNW DN; χNNE] O[DW DS; DN DE]
function PEPSKit.contract_EnVd(
        En::AbstractTensorMap{T, S, 2, 1}, Vd::AbstractTensorMap{T′, S, 2, 1}, O::PartitionFunctionTensor, allocator
    ) where {T, T′, S}
    @autoopt @tensor allocator = allocator EnVd[χ_NNW D_W D_S; χ_E] :=
        Vd[χ_NNE D_E; χ_E] * En[χ_NNW D_N; χ_NNE] * O[D_W D_S; D_N D_E]
    return EnVd
end
function PEPSKit.contract_EwCEnVd(
        Ew::AbstractTensorMap{T, S, 2, 1}, C::AbstractTensorMap{T′, S, 1, 1}, EnVd::AbstractTensorMap{T″, S, 3, 1}, allocator
    ) where {T, T′, T″, S}
    @autoopt @tensor allocator = allocator EwCEnVd[χ_WSW D_S; χ_E] :=
        Ew[χ_WSW D_W; χ_WNW] * C[χ_WNW; χ_NNW] * EnVd[χ_NNW D_W D_S; χ_E]
    return EwCEnVd
end
function PEPSKit.contract_E´(Ud::AbstractTensorMap{T, S, 1, 2}, EnVd::AbstractTensorMap{T′, S, 3, 1}, allocator) where {T, T′, S}
    @tensor allocator = allocator E´[-1 -2; -3] := Ud[-1; 1 2] * EnVd[1 2 -2; -3]
    return E´
end
PEPSKit.contract_EPL(E::AbstractTensorMap{T, S, 2, 1}, PL::AbstractTensorMap{T′, S, 2, 1}, O::PartitionFunctionTensor, allocator) where {T, T′, S} =
    PEPSKit.contract_EnVd(E, PL, O, allocator)
function PEPSKit.contract_EiCiEPL(EiCi::AbstractTensorMap{T, S, 2, 1}, EPL::AbstractTensorMap{T′, S, 3, 1}, allocator) where {T, T′, S}
    @tensor allocator = allocator ecepl[-1 -2; -3] := EPL[1 2 -2; -3] * EiCi[-1 2; 1]
    return ecepl
end
PEPSKit.contract_PREPL(PR::AbstractTensorMap{T, S, 1, 2}, EPL::AbstractTensorMap{T′, S, 3, 1}, allocator) where {T, T′, S} =
    PEPSKit.contract_E´(PR, EPL, allocator)

# Partition-function methods of PEPSKit's adjoints of these contractions

PEPSKit._eplt_legs(EPL::AbstractTensorMap{T, S, 3, 1}) where {T, S} = PEPSKit._twist_for_adjoint_legs(EPL, (1, 2), (3, 4))

# E´[x s; e] = PR[x; a b] EPL[a b s; e]
function PEPSKit._prepl_pullback!(ΔPR, ΔEPL, ΔE´, PR::AbstractTensorMap{T, S, 1, 2}, EPL, allocator) where {T, S}
    cp, temps = allocator_checkpoint!(allocator), AbstractTensorMap[]
    PRt = PEPSKit._twist_for_adjoint!(temps, PR, allocator; contracted = (2, 3), open = (1,))
    contracted, open = PEPSKit._eplt_legs(EPL)
    ΔE´t = PEPSKit._twisted!(temps, ΔE´, open .- 1, allocator)
    ΔPRc = isempty(contracted) ? ΔPR : zerovector!(PEPSKit._temp!(temps, ΔPR, allocator))
    @tensor allocator = allocator ΔPRc[x; a b] += ΔE´t[x s; e] * conj(EPL[a b s; e])
    isempty(contracted) || add!(ΔPR, twist!(ΔPRc, contracted .+ 1))
    @tensor allocator = allocator ΔEPL[a b s; e] += conj(PRt[x; a b]) * ΔE´[x s; e]
    PEPSKit._release!(allocator, cp, temps)
    return ΔPR, ΔEPL
end

# EiCiEPL[x s; e] = EPL[a b s; e] EiCi[x b; a]
function PEPSKit._eiciepl_pullback!(
        ΔEPL, Δ, EiCi::AbstractTensorMap{T, S, 2, 1}, EPL, allocator, ::Val{env} = Val(true)
    ) where {T, S, env}
    cp, temps = allocator_checkpoint!(allocator), AbstractTensorMap[]
    EiCit = PEPSKit._twist_for_adjoint!(temps, EiCi, allocator; contracted = (2, 3), open = (1,))
    contracted, open = PEPSKit._eplt_legs(EPL)
    @tensor allocator = allocator ΔEPL[a b s; e] += Δ[x s; e] * conj(EiCit[x b; a])
    if !env
        PEPSKit._release!(allocator, cp, temps)
        return nothing
    end
    Δt = PEPSKit._twisted!(temps, Δ, open .- 1, allocator)
    @tensor allocator = allocator ΔEiCi[x b; a] := Δt[x s; e] * conj(EPL[a b s; e])
    PEPSKit._release!(allocator, cp, temps)
    return twist!(ΔEiCi, map(i -> i == 1 ? 3 : i, contracted))
end

# Y = absorb_left(A, X) for a (2, 1) map A
function PEPSKit._absorb_left_pullback(Δ, A::AbstractTensorMap{T, S, 2, 1}, X, allocator) where {T, S}
    ΔA = absorb_left(Δ, X')
    cp, temps = allocator_checkpoint!(allocator), AbstractTensorMap[]
    At = PEPSKit._twist_for_adjoint!(temps, A, allocator; contracted = (1,), open = 2:numind(A))
    @tensor allocator = allocator ΔX[a; a′] := Δ[a b; x] * conj(At[a′ b; x])
    PEPSKit._release!(allocator, cp, temps)
    return ΔA, ΔX
end
# Y = absorb_right(A, X) for a (1, 2) map A
function PEPSKit._absorb_right_pullback(Δ, A::AbstractTensorMap{T, S, 1, 2}, X, allocator) where {T, S}
    ΔA = absorb_right(Δ, X')
    cp, temps = allocator_checkpoint!(allocator), AbstractTensorMap[]
    At = PEPSKit._twist_for_adjoint!(temps, A, allocator; contracted = (2,), open = (1, 3:numind(A)...))
    @tensor allocator = allocator ΔX[a′; a] := conj(At[x; a′ b]) * Δ[x; a b]
    PEPSKit._release!(allocator, cp, temps)
    return ΔA, ΔX
end

# the cotangent of an `InfinitePartitionFunction` from those of its tensors
function PEPSKit._state_cotangent(ΔO, O::AbstractMatrix{<:PartitionFunctionTensor})
    return InfinitePartitionFunction(map((Δ, o) -> ProjectTo(o)(Δ), ΔO, O))
end

# Sandwich cotangents and the state cotangent ---------------------------------------------------

_site(O::PEPSSandwich) = ket(O)
_site(O::PartitionFunctionTensor) = O
_network_state(A, ::PEPSSandwich) = InfinitePEPS(A)
_network_state(A, ::PartitionFunctionTensor) = InfinitePartitionFunction(A)
