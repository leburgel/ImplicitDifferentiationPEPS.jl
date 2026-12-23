#
# Gradient algorithms selecting the implicit differentiation rules implemented here
#

# All of these solve a linear problem with a `KrylovKit.LinearSolver`, and take the keyword
# arguments of PEPSKit's `ImplicitGradient` (`tol`, `maxiter`, `verbosity`, `solver_alg`).
_implicit_solver_alg(; kwargs...) = ImplicitGradient(; kwargs...).solver_alg

# ‖b - A x‖ of a linear solve: GMRES returns it, other solvers need another application of A
_returns_residual(alg) = alg isa KrylovKit.GMRES
_residual_norm(A, x, b, info, alg) = _returns_residual(alg) ? info.normres : norm(add(b, A(x), -1))

"""
$(TYPEDEF)

Gradient algorithm selecting the implicit differentiation rules implemented in this package,
which solve the linearized characteristic equations of a converged contraction. Where
PEPSKit has an `ImplicitGradient` rule for the same contraction algorithm, this selects the
local implementation instead.

## Fields

$(TYPEDFIELDS)

## Constructors

    ExperimentalImplicitGradient(; preconditioner = nothing, kwargs...)

Takes the keyword arguments of PEPSKit's `ImplicitGradient`, and

* `preconditioner=nothing`: precondition the linear problem with an approximate inverse of its slow block,
  see [`ImplicitPreconditioner`](@ref). Either `nothing`, `:CTMRGDeflation` for `C4vCTMRG` and
  `SimultaneousCTMRG` with a `HalfInfiniteProjector`, or
  `:BoundaryMPSDeflation` for `SymmetricBoundaryMPS` and `BoundaryMPS`.
"""
struct ExperimentalImplicitGradient{A, B} <: GradientAlgorithm{A}
    solver_alg::A
    preconditioner::B
end
ExperimentalImplicitGradient(solver_alg) = ExperimentalImplicitGradient(solver_alg, nothing)
function ExperimentalImplicitGradient(; preconditioner = nothing, kwargs...)
    return ExperimentalImplicitGradient(
        _implicit_solver_alg(; kwargs...), _select_preconditioner(preconditioner)
    )
end

# the preconditioner of a gradient algorithm
_preconditioner(::GradientAlgorithm) = nothing
_preconditioner(gradmode::ExperimentalImplicitGradient) = gradmode.preconditioner

# the boundary MPS implicit rules support their own preconditioner, `BoundaryMPSDeflation`
# (checked when the recombination is built)
_check_boundary_mps_implicit(gradmode, alg) = nothing

# for the rules that support no preconditioners
function _check_plain_implicit(gradmode, alg)
    isnothing(_preconditioner(gradmode)) || throw(
        ArgumentError("preconditioners are not supported for $(nameof(typeof(alg)))")
    )
    return nothing
end

"""
$(TYPEDEF)

Like [`ExperimentalImplicitGradient`](@ref) for `BoundaryMPS`, but differentiating the mixed
environments as a subroutine and solving separate linear problems for the top and the bottom
boundary MPS.

## Fields

$(TYPEDFIELDS)

## Constructors

    SplitImplicitGradient(; kwargs...)

Takes the keyword arguments of PEPSKit's `ImplicitGradient`.
"""
struct SplitImplicitGradient{A} <: GradientAlgorithm{A}
    solver_alg::A
end
SplitImplicitGradient(; kwargs...) = SplitImplicitGradient(_implicit_solver_alg(; kwargs...))

"""
$(TYPEDEF)

Like [`SplitImplicitGradient`](@ref), but also differentiating the environments of the top and
bottom boundary MPS as subroutines.

## Fields

$(TYPEDFIELDS)

## Constructors

    NestedImplicitGradient(; kwargs...)

Takes the keyword arguments of PEPSKit's `ImplicitGradient`.
"""
struct NestedImplicitGradient{A} <: GradientAlgorithm{A}
    solver_alg::A
end
NestedImplicitGradient(; kwargs...) = NestedImplicitGradient(_implicit_solver_alg(; kwargs...))
