module ImplicitDifferentiationPEPS

using LinearAlgebra
using VectorInterface
using TensorOperations
using MatrixAlgebraKit
using TensorKit
using MPSKit
using PEPSKit
using ChainRulesCore
using KrylovKit
using OptimKit
using LinearAlgebra
using Zygote
using LoggingExtras
using DocStringExtensions

# overloads
import MPSKit: expectation_value, leading_boundary, loginit!, logiter!, logfinish!, logcancel!
import PEPSKit: cost_function, contract_local_operator, contract_local_norm
import PEPSKit: _rrule, _alg_or_nt, calc_convergence, EnlargedCorner, dtmap
import PEPSKit: fixedpoint
import PEPSKit: eachcoordinate

# specifics
using MatrixAlgebraKit: TruncationStrategy
using MPSKit: tensorexpr
using PEPSKit: NORTH, EAST, SOUTH, WEST, NORTHWEST, NORTHEAST, SOUTHEAST, SOUTHWEST
using PEPSKit: PEPSTensor, PartitionFunctionTensor, PEPSSandwich, ket, bra
using PEPSKit: _prev, _next, rotate_north, _rotl90_localsandwich, _rot180_localsandwich, _rotate_north_localsandwich
using PEPSKit: renormalize_northwest_corner, renormalize_north_edge
using PEPSKit: CTMRGAlgorithm, GradMode, @autoopt, iterscheme
using PEPSKit: north_virtualspace, east_virtualspace, south_virtualspace, west_virtualspace, _elementwise_dual
using PEPSKit: unitcell, checklattice, ctmrg_iteration
using PEPSKit: sdiag_pow, _safe_pow, _elementwise_mult
using PEPSKit: symmetrize_retract_and_finalize!, SymmetrizationStyle
using PEPSKit: hook_pullback, peps_retract, peps_transport!, peps_normalize, real_inner
using PEPSKit: renormalize_northwest_corner, renormalize_northeast_corner,
    renormalize_southeast_corner, renormalize_southwest_corner, renormalize_north_edge,
    renormalize_east_edge, renormalize_south_edge, renormalize_west_edge
using PEPSKit: half_infinite_environment
using PEPSKit: _prev_coordinate, _next_coordinate
using PEPSKit: ProjectorAlgorithm, contract_projectors, truncation_strategy
using PEPSKit: compute_gauge_fix_gauge, fix_phases, fix_relative_phases, fpgrad
using PEPSKit: edge_transfer_left, edge_transfer_right
using PEPSKit: twistdual, twistnondual, mps_transfer_left, mps_transfer_right
using PEPSKit: is_degenerate_spectrum
using PEPSKit: ScramblingEnvGauge, ScramblingEnvGaugeC4v
using PEPSKit: _set_fixed_truncation
using PEPSKit: decomposition_algorithm
using Accessors: @set, @reset
using MPSKitModels: σᶻᶻ, σˣ, S_xx, S_yy, S_zz
import TensorKitManifolds

include("Defaults.jl")

# tools and patches
include("toolbox/utils.jl")
include("toolbox/piracy.jl")

# pulling-through algorithm
include("pulling_through/contractions.jl")
include("pulling_through/environments.jl")
include("pulling_through/pulling_through.jl")

# custom 'environments' as glorified tuples
include("environments/environments.jl")

# C4v-symmetric CTMRG
include("c4v/models.jl")
include("c4v/optimization.jl")

# symmetric contractions
include("symmetric/expectation_values.jl")
include("symmetric/fixedpoints.jl")
include("symmetric/contractions.jl")
include("symmetric/optimization.jl")

# asymmetric CTMRG contractions
include("asymmetric/fixedpoints.jl")
include("asymmetric/optimization.jl")

# boundary MPS
include("boundary_mps/iteration.jl")
include("boundary_mps/expectation_values.jl")
include("boundary_mps/fixedpoints.jl")
include("boundary_mps/contractions.jl")
include("boundary_mps/optimization.jl")

export symmetric_environment, SymmetricPullingThrough, SymmetricCTMRG, SymmetricBoundaryMPS
export transverse_field_ising_c4v, heisenberg_XYZ_c4v
export boundary_mps_environment, BoundaryMPS
export symmetric_boundary_mps_environment

end
