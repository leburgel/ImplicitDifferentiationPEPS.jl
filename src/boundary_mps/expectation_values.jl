#
# Expectation values and contractions for boundary MPS environments
#

# Both boundary MPS environments implement PEPSKit's `reduced_densitymatrix1x1`, `2x1` and `1x2`,
# with the same contractions as CTMRG from the tensors around the patch. Other patches are not
# supported.

## The tensors around a patch

# centre tensor of the bottom MPS at one site, in its own leg order
function bottom_center_tensor(ALb, ARb, Cb, r, c)
    return (absorb_right(_at(ALb, r, c), _at(Cb, r, c - 1)) + absorb_left(_at(ARb, r, c), _at(Cb, r, c))) / 2
end

# north, east, south and west tensors around site `(r, c)`, as PEPSKit's CTMRG edges with corners absorbed
function _site_edges(env::BoundaryMPSEnv, r, c)
    (; ALt, ARt, Ct, ALb, ARb, Cb) = env
    GL, GR = env.GLm, env.GRm
    ACt = center_tensor(ALt, ARt, Ct, r - 1, c)
    ACb = bottom_center_tensor(ALb, ARb, Cb, r + 1, c)
    return ACt, _at(GR, r, c + 1), ACb, _at(GL, r, c - 1)
end
# around the vertical pair `(r, c)`, `(r + 1, c)`
function _vertical_pair_edges(env::BoundaryMPSEnv, r, c)
    (; ALt, ARt, Ct, ALb, ARb, Cb, GLt, GRt) = env
    GL, GR = env.GLm, env.GRm
    ACt = center_tensor(ALt, ARt, Ct, r - 1, c)
    ACb = bottom_center_tensor(ALb, ARb, Cb, r + 2, c)
    return ACt, _at(GRt, r, c + 1), _at(GR, r + 1, c + 1), ACb, _at(GL, r + 1, c - 1), _at(GLt, r, c - 1)
end
# around the horizontal pair `(r, c)`, `(r, c + 1)`
function _horizontal_pair_edges(env::BoundaryMPSEnv, r, c)
    (; ALt, ARt, Ct, ALb, ARb, Cb) = env
    GL, GR = env.GLm, env.GRm
    A1t = absorb_right(_at(ALt, r - 1, c), _at(Ct, r - 1, c))
    A2t = _at(ARt, r - 1, c + 1)
    A2b = absorb_right(_at(ALb, r + 1, c + 1), _at(Cb, r + 1, c))
    A1b = _at(ARb, r + 1, c)
    return A1t, A2t, _at(GR, r, c + 2), A2b, A1b, _at(GL, r, c - 1)
end

# the symmetric boundary MPS is its own bottom MPS
_south(A::EdgeTensor{S, 3}) where {S} = (@tensor A´[χ_E D_a D_b; χ_W] := conj(A[χ_W D_a D_b; χ_E]))
_south(A::EdgeTensor{S, 2}) where {S} = (@tensor A´[χ_E D; χ_W] := conj(A[χ_W D; χ_E]))
# the centre tensor of the single boundary MPS (`center_tensor` of a single-site unit cell)
center_tensor(env::C4vBoundaryMPSEnv) = (absorb_right(env.AL, env.C) + absorb_left(env.AR, env.C)) / 2
function _site_edges(env::C4vBoundaryMPSEnv, r, c)
    AC = center_tensor(env)
    return AC, env.GR, _south(AC), env.GL
end
function _vertical_pair_edges(env::C4vBoundaryMPSEnv, r, c)
    AC = center_tensor(env)
    return AC, env.GR, env.GR, _south(AC), env.GL, env.GL
end
function _horizontal_pair_edges(env::C4vBoundaryMPSEnv, r, c)
    A1 = absorb_right(env.AL, env.C)
    return A1, env.AR, env.GR, _south(env.AR), _south(A1), env.GL
end

## Reduced density matrices

function PEPSKit.reduced_densitymatrix1x1(
        ind::CartesianIndex{2}, ket::InfinitePEPS, bra::InfinitePEPS, env::BoundaryMPSEnvs, allocator = nothing
    )
    r, c = Tuple(ind)
    return _densitymatrix1x1(_site_edges(env, r, c)..., ket[r, c], bra[r, c])
end
function _densitymatrix1x1(E_north, E_east, E_south, E_west, A, Ā)
    @tensor EE_SW[χSE χNW DSb DWb; DSt DWt] :=
        E_south[χSE DSt DSb; χSW] * E_west[χSW DWt DWb; χNW]
    @tensor EE_SWA[χSE χNW DNt DEt; dt DSb DWb] :=
        EE_SW[χSE χNW DSb DWb; DSt DWt] * A[dt; DNt DEt DSt DWt]
    @tensor EE_NE[DNb DEb; χSE χNW DNt DEt] :=
        E_north[χNW DNt DNb; χNE] * E_east[χNE DEt DEb; χSE]
    @tensor EEAEE[dt; DNb DEb DSb DWb] :=
        EE_NE[DNb DEb; χSE χNW DNt DEt] * EE_SWA[χSE χNW DNt DEt; dt DSb DWb]
    @tensor ρ[dt; db] := EEAEE[dt; DNb DEb DSb DWb] * conj(Ā[db; DNb DEb DSb DWb])

    return ρ / str(ρ)
end

function PEPSKit.reduced_densitymatrix2x1(
        ind::CartesianIndex{2}, ket::InfinitePEPS, bra::InfinitePEPS, env::BoundaryMPSEnvs, allocator = nothing
    )
    r, c = Tuple(ind)
    return _densitymatrix2x1(_vertical_pair_edges(env, r, c)..., ket[r, c], bra[r, c], ket[r + 1, c], bra[r + 1, c])
end
function _densitymatrix2x1(
        E_north, E_northeast, E_southeast, E_south, E_southwest, E_northwest, A_north, Ā_north, A_south, Ā_south
    )
    @tensor EE_NW[χW χNE DNWt DNt; DNWb DNb] :=
        E_northwest[χW DNWt DNWb; χNW] * E_north[χNW DNt DNb; χNE]
    @tensor EEA_NW[χW DMb dNb χNE DNEb; DNWt DNt] :=
        EE_NW[χW χNE DNWt DNt; DNWb DNb] * conj(Ā_north[dNb; DNb DNEb DMb DNWb])
    @tensor EEAA_NW[χW DMb dNb dNt DMt; χNE DNEt DNEb] :=
        EEA_NW[χW DMb dNb χNE DNEb; DNWt DNt] * A_north[dNt; DNt DNEt DMt DNWt]
    @tensor EEEAA_N[dNt dNb; χW DMt DMb χE] :=
        EEAA_NW[χW DMb dNb dNt DMt; χNE DNEt DNEb] * E_northeast[χNE DNEt DNEb; χE]

    @tensor EE_SE[χE χSW DSEt DSt; DSEb DSb] :=
        E_southeast[χE DSEt DSEb; χSE] * E_south[χSE DSt DSb; χSW]
    @tensor EEA_SE[χE DMb dSb χSW DSWb; DSEt DSt] :=
        EE_SE[χE χSW DSEt DSt; DSEb DSb] * conj(Ā_south[dSb; DMb DSEb DSb DSWb])
    @tensor EEAA_SE[χE DMb dSb dSt DMt; χSW DSWt DSWb] :=
        EEA_SE[χE DMb dSb χSW DSWb; DSEt DSt] * A_south[dSt; DMt DSEt DSt DSWt]
    @tensor EEEAA_S[χW DMt DMb χE; dSt dSb] :=
        EEAA_SE[χE DMb dSb dSt DMt; χSW DSWt DSWb] * E_southwest[χSW DSWt DSWb; χW]

    @tensor ρ[dNt dSt; dNb dSb] :=
        EEEAA_N[dNt dNb; χW DMt DMb χE] * EEEAA_S[χW DMt DMb χE; dSt dSb]

    return ρ / str(ρ)
end

function PEPSKit.reduced_densitymatrix1x2(
        ind::CartesianIndex{2}, ket::InfinitePEPS, bra::InfinitePEPS, env::BoundaryMPSEnvs, allocator = nothing
    )
    r, c = Tuple(ind)
    return _densitymatrix1x2(_horizontal_pair_edges(env, r, c)..., ket[r, c], bra[r, c], ket[r, c + 1], bra[r, c + 1])
end
function _densitymatrix1x2(
        E_northwest, E_northeast, E_east, E_southeast, E_southwest, E_west, A_west, Ā_west, A_east, Ā_east
    )
    @tensor EE_SW[χS χNW DSWt DWt; DSWb DWb] :=
        E_southwest[χS DSWt DSWb; χSW] * E_west[χSW DWt DWb; χNW]
    @tensor EEA_SW[χS DMb dWb χNW DNWb; DSWt DWt] :=
        EE_SW[χS χNW DSWt DWt; DSWb DWb] * conj(Ā_west[dWb; DNWb DMb DSWb DWb])
    @tensor EEAA_SW[χS DMb dWb dWt DMt; χNW DNWt DNWb] :=
        EEA_SW[χS DMb dWb χNW DNWb; DSWt DWt] * A_west[dWt; DNWt DMt DSWt DWt]
    @tensor EEEAA_W[dWt dWb; χS DMt DMb χN] :=
        EEAA_SW[χS DMb dWb dWt DMt; χNW DNWt DNWb] * E_northwest[χNW DNWt DNWb; χN]

    @tensor EE_NE[χN χSE DNEt DEt; DNEb DEb] :=
        E_northeast[χN DNEt DNEb; χNE] * E_east[χNE DEt DEb; χSE]
    @tensor EEA_NE[χN DMb dEb χSE DSEb; DNEt DEt] :=
        EE_NE[χN χSE DNEt DEt; DNEb DEb] * conj(Ā_east[dEb; DNEb DEb DSEb DMb])
    @tensor EEAA_NE[χN DMb dEb dEt DMt; χSE DSEt DSEb] :=
        EEA_NE[χN DMb dEb χSE DSEb; DNEt DEt] * A_east[dEt; DNEt DEt DSEt DMt]
    @tensor EEEAA_E[χS DMt DMb χN; dEt dEb] :=
        EEAA_NE[χN DMb dEb dEt DMt; χSE DSEt DSEb] * E_southeast[χSE DSEt DSEb; χS]

    @tensor ρ[dWt dEt; dWb dEb] :=
        EEEAA_W[dWt dWb; χS DMt DMb χN] * EEEAA_E[χS DMt DMb χN; dEt dEb]

    return ρ / str(ρ)
end

function PEPSKit._contract_densitymatrix(inds::NTuple{N, Val}, state, env::BoundaryMPSEnvs, allocator = nothing) where {N}
    throw(ArgumentError("boundary MPS environments only support 1x1, 2x1 and 1x2 patches, not $(map(x -> typeof(x).parameters[1], inds))"))
end

## Network value

"""
    network_value(network, env::BoundaryMPSEnv)

The value of `network` per unit cell, as the product over the rows `r` of
``⟨t_{r-1}| T_r |b_{r+1}⟩ / ⟨t_r | b_{r+1}⟩``, from the normalized mixed environments.
"""
function PEPSKit.network_value(network::InfiniteSquareNetwork, env::BoundaryMPSEnv; allocator = nothing)
    ALt, ARb, GL = env.ALt, env.ARb, env.GLm
    rows, cols = size(network)
    return prod(1:rows) do r
        λnum = prod(1:cols) do c
            gl´ = edge_transfer_left(_at(GL, r, c - 1), network[r, c], _at(ALt, r - 1, c), _at(ARb, r + 1, c))
            return dot(GL[r, c], gl´) / dot(GL[r, c], GL[r, c])
        end
        g0 = initialize_left_environment(ALt[r, 1], _at(ARb, r + 1, 1); conj_bot = false)
        λdenom, = MPSKit.fixedpoint(g0, :LM; tol = 1.0e-12) do x
            return _through((y, c) -> edge_transfer_left(y, ALt[r, c], _at(ARb, r + 1, c)), x, 1:cols)
        end
        return λnum / λdenom
    end
end
PEPSKit.network_value(state, env::BoundaryMPSEnv; kwargs...) = network_value(InfiniteSquareNetwork(state), env; kwargs...)

# the eigenvalue of the effective Hamiltonian of the centre tensor
function PEPSKit.network_value(network::InfiniteSquareNetwork, env::C4vBoundaryMPSEnv; allocator = nothing)
    @assert size(network) == (1, 1) "No symmetric boundary MPS for larger unit cells"
    AC = center_tensor(env)
    return dot(AC, ∂AC(AC, env.GL, network[1, 1], env.GR))
end
PEPSKit.network_value(state, env::C4vBoundaryMPSEnv; kwargs...) = network_value(InfiniteSquareNetwork(state), env; kwargs...)

## Local tensors

function PEPSKit._contract_site(ind::Tuple{Int, Int}, network::InfiniteSquareNetwork, env::BoundaryMPSEnvs, allocator = nothing)
    return _contract_patch_site(_site_edges(env, ind...)..., network[ind...])
end
function PEPSKit.contract_local_tensor(ind::Tuple{Int, Int}, O::PartitionFunctionTensor, env::BoundaryMPSEnvs, allocator = nothing)
    return _contract_patch_site(_site_edges(env, ind...)..., O)
end
function PEPSKit.contract_local_tensor(ind::CartesianIndex{2}, O::AbstractTensorMap, env::BoundaryMPSEnvs, allocator = nothing)
    return PEPSKit.contract_local_tensor(Tuple(ind), O, env, allocator)
end

function _contract_patch_site(
        E_north::EdgeTensor{S, 2}, E_east::EdgeTensor{S, 2}, E_south::EdgeTensor{S, 2}, E_west::EdgeTensor{S, 2},
        O::PartitionFunctionTensor,
    ) where {S}
    return @autoopt @tensor E_north[χ_NW D_N; χ_NE] * E_east[χ_NE D_E; χ_SE] *
        E_south[χ_SE D_S; χ_SW] * E_west[χ_SW D_W; χ_NW] * O[D_W D_S; D_N D_E]
end
function _contract_patch_site(
        E_north::EdgeTensor{S, 3}, E_east::EdgeTensor{S, 3}, E_south::EdgeTensor{S, 3}, E_west::EdgeTensor{S, 3},
        O::PEPSSandwich,
    ) where {S}
    return @autoopt @tensor E_north[χ_NW D_N_above D_N_below; χ_NE] *
        E_east[χ_NE D_E_above D_E_below; χ_SE] *
        E_south[χ_SE D_S_above D_S_below; χ_SW] *
        E_west[χ_SW D_W_above D_W_below; χ_NW] *
        ket(O)[d; D_N_above D_E_above D_S_above D_W_above] *
        conj(bra(O)[d; D_N_below D_E_below D_S_below D_W_below])
end

# local preconditioner: the boundary MPS counterpart of PEPSKit's CTMRG local metric
function PEPSKit.apply_local_preconditioner(g_rc::PEPSTensor, env::BoundaryMPSEnv, δ, (r, c), norm_pref, allocator = nothing)
    E_north, E_east, E_south, E_west = _site_edges(env, r, c)
    @autoopt @tensor g_rc_prec[d; D_N_below D_E_below D_S_below D_W_below] :=
        g_rc[d; D_N_above D_E_above D_S_above D_W_above] *
        E_north[χ_NW D_N_above D_N_below; χ_NE] *
        E_east[χ_NE D_E_above D_E_below; χ_SE] *
        E_south[χ_SE D_S_above D_S_below; χ_SW] *
        E_west[χ_SW D_W_above D_W_below; χ_NW]
    g_rc_prec = twistdual(g_rc_prec, 2:5)
    return g_rc_prec / norm_pref + δ * g_rc
end
