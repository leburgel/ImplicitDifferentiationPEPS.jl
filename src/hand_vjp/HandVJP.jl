"""
    HandVJP

Hand-written VJPs of the boundary MPS characteristic equations, with respect to the environment
(`BoundaryMPSEnvVJP`, `MixedEnvVJP`, `FullBoundaryMPSEnvVJP`) and the site tensors (`state_vjp`), for
PEPS and partition functions. The CTMRG characteristic equations use PEPSKit's hand-written
pullbacks, to which this module adds the partition-function methods.
"""
module HandVJP

export state_vjp, BoundaryMPSEnvVJP, MixedEnvVJP, FullBoundaryMPSEnvVJP, environment_cotangents

using LinearAlgebra
using TensorKit, TensorOperations
using ChainRulesCore: ProjectTo
using PEPSKit
using PEPSKit: ket, bra, unitcell, PEPSSandwich, PartitionFunctionTensor, absorb_left, absorb_right,
    enlarge_northwest_corner, _left
using PEPSKit: sdiag_pow, @autoopt, twistdual, edge_transfer_left, edge_transfer_right
using ..ImplicitDifferentiationPEPS: repartition_right, repartition_left, _transfer_left, _transfer_right,
    _twist_left, _twist_right, _at, _cellmap, _∂AC, _∂C

include("primitives.jl")
include("boundary_mps.jl")

end # module
