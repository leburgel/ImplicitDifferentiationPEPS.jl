## CTMRG

# symmetric: corner, edge
const SymmetricEnv{TC, TE} = Tuple{TC, TE} where {TC <: CornerTensor, TE <: EdgeTensor}

## Boundary MPS

# symmetric: AL, AR, C, GL, GR
const SymmetricBoundaryMPSEnv{TC, TE} = Tuple{TE, TE, TC, TE, TE} where {TC <: CornerTensor, TE <: EdgeTensor}

#=
asymmetric:
- AL_top
- AR_top
- C_top
- AL_bot
- AR_bot
- C_bot
- GL_mixed
- GR_mixed
- GL_top (required for vertical multisite terms)
- GR_top (required for vertical multisite terms)
- GL_bottom (currently unused)
- GR_bottom (currently unused)

The bottom MPS is rotated 180 degrees, so needs some care with L-R exchanges!
=#
const BoundaryMPSEnv{TC, TE} = Tuple{TE, TE, TC, TE, TE, TC, TE, TE, TE, TE, TE, TE} where {TC <: CornerTensor, TE <: EdgeTensor}
