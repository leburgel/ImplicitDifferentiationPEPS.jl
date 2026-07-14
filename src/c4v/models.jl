"""
C4v-symmetric version of Hamiltonians where the computation is reduced to only some of the
contributing terms. Eventually, these variants should be obtained by setting a kwargs
`c4v=true` in the original definitions of the Hamiltonians in PEPSKit.
"""

function transverse_field_ising_c4v(lattice::InfiniteSquare; kwargs...)
    return transverse_field_ising_c4v(ComplexF64, Trivial, lattice; kwargs...)
end
function transverse_field_ising_c4v(
        T::Type{<:Number}, S::Union{Type{Trivial}, Type{Z2Irrep}}, lattice::InfiniteSquare;
        J = 1.0, g = 1.0,
    )
    @assert size(lattice) == (1, 1) "only trivial unit cells supported by C4v-symmetric Hamiltonians"
    ZZ = rmul!(σᶻᶻ(T, S), -J)
    X = rmul!(σˣ(T, S), g * -J)
    spaces = fill(domain(X)[1], (lattice.Nrows, lattice.Ncols))
    return LocalOperator(
        spaces,
        (CartesianIndex(1, 1), CartesianIndex(1, 2)) => 2 * ZZ,
        (CartesianIndex(1, 1),) => X,
    )
end

function heisenberg_XYZ_c4v(lattice::InfiniteSquare; kwargs...)
    return heisenberg_XYZ_c4v(ComplexF64, Trivial, lattice; kwargs...)
end
function heisenberg_XYZ_c4v(
        T::Type{<:Number}, S::Type{<:Sector}, lattice::InfiniteSquare;
        Jx = -1.0, Jy = 1.0, Jz = -1.0, spin = 1 // 2,
    )
    @assert size(lattice) == (1, 1) "only trivial unit cells supported by C4v-symmetric Hamiltonians"
    term =
        rmul!(S_xx(T, S; spin = spin), Jx) +
        rmul!(S_yy(T, S; spin = spin), Jy) +
        rmul!(S_zz(T, S; spin = spin), Jz)
    spaces = fill(domain(term)[1], (1, 1))
    return LocalOperator( # horizontal and vertical contributions are identical
        spaces, (CartesianIndex(1, 1), CartesianIndex(1, 2)) => 2 * term
    )
end
