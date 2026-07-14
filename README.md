# ImplicitDifferentiationPEPS.jl

| **Build Status** | **Coverage** |
|:----------------:|:------------:|
| [![CI][ci-img]][ci-url] | [![codecov][codecov-img]][codecov-url] 

[ci-img]: https://github.com/leburgel/ImplicitDifferentiationPEPS.jl/actions/workflows/Tests.yml/badge.svg
[ci-url]: https://github.com/leburgel/ImplicitDifferentiationPEPS.jl/actions/workflows/Tests.yml

[codecov-img]: https://codecov.io/gh/leburgel/ImplicitDifferentiationPEPS.jl/graph/badge.svg?token=MFDKXH3QOA
[codecov-url]: https://codecov.io/gh/leburgel/ImplicitDifferentiationPEPS.jl

Experimental implementation of implicit differentiation of tensor networks contractions, applied to optimization of infinite projected entangled-pair states (PEPS).

## Examples

Setup (run in package root dir):
```bash
julia --project=examples -e 'import Pkg; Pkg.develop(; path=".")'
# include the example you want to run...
```
