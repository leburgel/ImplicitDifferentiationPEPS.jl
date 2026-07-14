#
# Auxiliary contractions
#

"""
    absorb_bond_unitary(A, U)

Absorb a bond unitary into an MPS tensor.

```
 ←A←  <--  ←U←A←U'←
  ↓           ↓
```
"""
function absorb_bond_unitary(
        A::MPSKit.GenericMPSTensor{S, N₁}, U::MPSKit.MPSBondTensor{S}
    ) where {S, N₁}
    return absorb_left_right(A, U, U')
end

#
# Pulling through iteration contractions
#

# PEPS contractions

function transfer_north(
        N::EdgeTensor{S, 3}, WR::EdgeTensor{S, 3}, O::PEPSSandwich
    ) where {S}
    return @autoopt @tensor N´[χ_SW D_S_above D_S_below; χ_SE] :=
        WR[χ_SW D_W_above D_W_below; χ_NW] *
        N[χ_NW D_N_above D_N_below; χ_NE] *
        ket(O)[d; D_N_above D_E_above D_S_above D_W_above] *
        conj(bra(O)[d; D_N_below D_E_below D_S_below D_W_below]) *
        conj(WR[χ_SE, D_E_above, D_E_below; χ_NE])
end

function transfer_west(
        W::EdgeTensor{S, 3}, NL::EdgeTensor{S, 3}, O::PEPSSandwich
    ) where {S}
    return @autoopt @tensor W´[χ_SE D_E_above D_E_below; χ_NE] :=
        NL[χ_NW D_N_above D_N_below; χ_NE] *
        W[χ_SW D_W_above D_W_below; χ_NW] *
        ket(O)[d; D_N_above D_E_above D_S_above D_W_above] *
        conj(bra(O)[d; D_N_below D_E_below D_S_below D_W_below]) *
        conj(NL[χ_SW, D_S_above, D_S_below; χ_SE])
end

# partition function contractions

function transfer_north(
        N::EdgeTensor{S, 2},
        WR::EdgeTensor{S, 2},
        partfunc::PartitionFunctionTensor,
    ) where {S}
    return @autoopt @tensor N´[χ_SW D_S; χ_SE] :=
        WR[χ_SW D_W; χ_NW] *
        N[χ_NW D_N; χ_NE] *
        partfunc[D_W D_S; D_N D_E] *
        conj(WR[χ_SE, D_E; χ_NE])
end

function transfer_west(
        W::EdgeTensor{S, 2},
        NL::EdgeTensor{S, 2},
        partfunc::PartitionFunctionTensor,
    ) where {S}
    return @autoopt @tensor W´[χ_SE D_E; χ_NE] :=
        NL[χ_NW D_N; χ_NE] *
        W[χ_SW D_W; χ_NW] *
        partfunc[D_W D_S; D_N D_E] *
        conj(NL[χ_SW, D_S; χ_SE])
end
