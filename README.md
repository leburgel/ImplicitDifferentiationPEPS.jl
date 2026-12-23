# ImplicitDifferentiationPEPS.jl

| **Build Status** | **Coverage** |
|:----------------:|:------------:|
| [![CI][ci-img]][ci-url] | [![codecov][codecov-img]][codecov-url] 

[ci-img]: https://github.com/leburgel/ImplicitDifferentiationPEPS.jl/actions/workflows/Tests.yml/badge.svg
[ci-url]: https://github.com/leburgel/ImplicitDifferentiationPEPS.jl/actions/workflows/Tests.yml

[codecov-img]: https://codecov.io/gh/leburgel/ImplicitDifferentiationPEPS.jl/graph/badge.svg?token=SnlVIOpYs6
[codecov-url]: https://codecov.io/gh/leburgel/ImplicitDifferentiationPEPS.jl

An implementation of implicit differentiation of two-dimensional tensor networks contractions, applied to the optimization of infinite projected entangled-pair states (PEPS).

This repository contains the code implementations of the algorithms presented in the paper ["Implicit differentiation of tensor network algorithms (arXiv:2607.15030)"](https://arxiv.org/abs/2607.15030), as well as the benchmark data generated using these implementations as reported in the paper.
This package essentially extends the [PEPSKit.jl](https://github.com/QuantumKitHub/PEPSKit.jl) package with reverse rules for contractions of two-dimensional tensor networks obtained through implicit differentiation.


## Reverse rules through implicit differentiation

Reverse rules for the different contraction algorithms are implemented here using the framework of the [ChainRules.jl](https://github.com/JuliaDiff/ChainRules.jl) package, leveraging [Zygote.jl](https://github.com/FluxML/Zygote.jl) for reverse-mode AD.
The relevant implementations of the reverse rules for the different contraction algorithms are defined in methods of the `_rrule` function (which has essentially the same form and function as [`ChainRulesCore.rrule`](https://juliadiff.org/ChainRulesCore.jl/stable/rule_author/example.html#The-rrule)) with signatures of the form
```julia
function PEPSKit._rrule(
        gradmode::ExperimentalImplicitGradient,
        config::RuleConfig,
        ::typeof(MPSKit.leading_boundary),
        env₀::<environment type corresponding to contraction algorithm>,
        state,
        alg::<specific contraction algorithm>,
    )
    ...
end
```
Each of these implicit reverse rules relies on the differentiation of an algebraic characteristic equation which encodes the convergence condition of the corresponding contraction algorithm, as described in [the paper](https://arxiv.org/abs/2607.15030).
Implicit rules are provided for the corner transfer matrix renormalization group (CTMRG) algorithm (corresponding to algorithm types `SimultaneousCTMRG` and `C4vCTMRG`), as well as the boundary matrix product state (boundary MPS) algorithm (corresponding to algorithm types `BoundaryMPS` and `SymmetricBoundaryMPS`).

The linear problems of these reverse rules can be preconditioned by passing a preconditioner to the gradient algorithm, as `ExperimentalImplicitGradient(; preconditioner = :CTMRGDeflation)` for CTMRG and `ExperimentalImplicitGradient(; preconditioner = :BoundaryMPSDeflation)` for boundary MPS.
For CTMRG, the projectors can also be computed with block-Krylov decompositions, by setting `decomposition_alg = SVDAdjoint(; fwd_alg = BlockKrylovSVD())` for `SimultaneousCTMRG` or `decomposition_alg = EighAdjoint(; fwd_alg = BlockKrylovEigh())` for `C4vCTMRG`.


## Examples

Some basic (though not very pedagogical) examples demonstrating the use of these reverse rules can be found in the `examples` folder.
All examples run on [this specific version](https://github.com/QuantumKitHub/PEPSKit.jl/tree/dab821eba68e80bf24d74471c301efaa051c89f2) of the PEPSKit.jl package.

To run the examples, start a Julia REPL in the repository root directory and run:
```julia-repl
julia> import Pkg
julia> Pkg.activate("examples")
julia> Pkg.instantiate()
julia> include("examples/<the example you want to run>")
```


## Benchmark data

All raw data corresponding to the benchmarks reported in the paper as well as scripts to reproduce the plots are included in the `benchmarks` folder.
To reproduce the benchmarks plots reported in the paper, start a Julia REPL in the repository root directory and run:
```julia-repl
julia> import Pkg
julia> Pkg.activate("benchmarks")
julia> Pkg.instantiate()
julia> include("benchmarks/<the benchmark plot script you want to run>")
```
