#
# Differentiable boundary MPS iteration, for any unit cell
#

# implementation here is heavily based on https://github.com/tangwei94/VUMPSAutoDiff.jl

# Everything acts on matrices of tensors over the unit cell, indexed like a `CTMRGEnv` (see
# `BoundaryMPSEnv`): `AL[r, c]` is the north edge of site `(r + 1, c)`, `C[r, c]` the bond to the
# right of column `c`, and `GL[r, c]`, `GR[r, c]` the west edge of `(r, c + 1)` and the east edge
# of `(r, c - 1)`. `_at`, `_cellmap` and `rotate_bottom` are defined with `BoundaryMPSEnv`.

# The network rotated by 180°, on which the bottom boundary MPS is a top boundary MPS. Partition
# functions use the planar `transpose` rather than PEPSKit's `rot180`, which differs by a parity
# twist for fermions and gives the wrong bottom MPS for the mixed contractions.
function bottom_network(network::InfiniteSquareNetwork)
    eltype(unitcell(network)) <: PartitionFunctionTensor || return rot180(network)
    return planar_rot180(network)
end
# planar rotation by 180° of a partition-function tensor and of a network, its own inverse and pullback
planar_rot180(t::AbstractTensorMap) = transpose(t, ((4, 3), (2, 1)))
planar_rot180(network::InfiniteSquareNetwork) = InfiniteSquareNetwork(rotate_sites(map(planar_rot180, unitcell(network))))
# the same rotation of a state, or of a state cotangent, that the bottom network is built from
bottom_state(state::InfinitePartitionFunction) = InfinitePartitionFunction(rotate_sites(map(planar_rot180, unitcell(state))))
bottom_state(state) = rot180(state)
function ChainRulesCore.rrule(::typeof(planar_rot180), x::Union{AbstractTensorMap, InfiniteSquareNetwork})
    planar_rot180_pullback(Δ) = (NoTangent(), planar_rot180(unthunk(Δ)))
    return planar_rot180(x), planar_rot180_pullback
end

#
# Initial guesses (the environments of a boundary MPS are `initialize_mps_environments`)
#

function initialize_left_environment(Et::E, Eb::E; conj_bot = false) where {E <: EdgeTensor}
    Vout = conj_bot ? left_virtualspace(Eb) : right_virtualspace(Eb)
    Vin = left_virtualspace(Et)
    return randn(scalartype(Et), Vout ← Vin)
end

function initialize_right_environment(Et::E, Eb::E; conj_bot = false) where {E <: EdgeTensor}
    Vout = right_virtualspace(Et)
    Vin = conj_bot ? right_virtualspace(Eb) : left_virtualspace(Eb)
    return randn(scalartype(Et), Vout ← Vin)
end

#
# Fixed points of periodic products of linear maps
#

# `x` mapped by `t(⋅, i)` for `i` in `is`, by tuple recursion since Zygote's `foldl` adjoint drops
# the gradient of the captured variables
_through(t, x, ::Tuple{}) = x
_through(t, x, is::Tuple) = _through(t, t(x, first(is)), Base.tail(is))
_through(t, x, is::AbstractRange) = _through(t, x, Tuple(is))

# the orbit of `x` under the steps `is`, by tuple recursion
_orbit(t, x, ::Tuple{}) = (x,)
_orbit(t, x, is::Tuple) = (x, _orbit(t, t(x, first(is)), Base.tail(is))...)

# dominant fixed point of a periodic product of maps at every position: `t(x, i)` maps position
# `i - 1` to `i`, and `xs[n]` is the dominant eigenvector of `t(⋅, n) ∘ ⋯ ∘ t(⋅, 1)`
function forward_fixedpoints(t, x0, n, eig_alg, eig_rrule_alg)
    _, xs, = eigsolve(x -> _through(t, x, Tuple(1:n)), x0, 1, :LM, eig_alg; alg_rrule = eig_rrule_alg)
    return _forward_orbit(t, xs[1], n)
end
# all positions from the fixed point `x` at position `n`
function _forward_orbit(t, x, n)
    orbit = _orbit(t, x, Tuple(1:(n - 1))) # positions n, 1, …, n - 1
    return [orbit[i == n ? 1 : i + 1] for i in 1:n]
end
# the same in the opposite direction
function backward_fixedpoints(t, x0, n, eig_alg, eig_rrule_alg)
    _, xs, = eigsolve(x -> _through(t, x, Tuple(n:-1:1)), x0, 1, :LM, eig_alg; alg_rrule = eig_rrule_alg)
    return _backward_orbit(t, xs[1], n)
end
function _backward_orbit(t, x, n)
    orbit = _orbit(t, x, Tuple(n:-1:2)) # positions 1, n, n - 1, …, 2
    return [orbit[i == 1 ? 1 : n - i + 2] for i in 1:n]
end

#
# Environments
#

# The left and right environments of every row, as one vector per row since Zygote's `map`
# pullback rejects a per-row tuple. Captured variables must not be reassigned (`Core.Box`).
function _split_rows(envs, cols)
    rows = length(envs)
    return _cellmap((r, c) -> envs[r][c], (rows, cols)), _cellmap((r, c) -> envs[r][cols + c], (rows, cols))
end

"""
    mps_environments(AL, AR, C, network, eig_alg, eig_rrule_alg, GL0, GR0; getsite = getindex)

The environments `(GL, GR)` of the boundary MPS `(AL, AR, C)` on `network`, from the dominant
eigenvector of the transfer matrix through each row, normalized as in MPSKit.
"""
function mps_environments(
        AL::Matrix{E}, AR::Matrix{E}, C::Matrix{B},
        network, eig_alg, eig_rrule_alg,
        GL0::Matrix{<:EdgeTensor} = initialize_mps_environments(randn, scalartype(AL), AL, AL, network; mixed = false)[1],
        GR0::Matrix{<:EdgeTensor} = initialize_mps_environments(randn, scalartype(AL), AL, AL, network; mixed = false)[2];
        getsite = getindex,
    ) where {E <: EdgeTensor, B <: CornerTensor}
    rows, cols = size(AL)
    envs = map(1:rows) do r
        tl(x, c) = _transfer_left(x, getsite(network, r, c), _at(AL, r - 1, c), AL[r, c])
        trr(x, c) = _transfer_right(x, getsite(network, r, c), _at(AR, r - 1, c), AR[r, c])
        GLr = forward_fixedpoints(tl, GL0[r, cols], cols, eig_alg, eig_rrule_alg)
        GRr = map(x -> x / norm(x), backward_fixedpoints(trr, GR0[r, 1], cols, eig_alg, eig_rrule_alg))
        GLr_normalized = map(1:cols) do c
            nrm = dot(C[r, c], ∂C(_at(C, r - 1, c), GLr[c], GRr[mod1(c + 1, cols)]))
            return GLr[c] / nrm
        end
        return vcat(GLr_normalized, GRr)
    end
    return _split_rows(envs, cols)
end

"""
    mixed_mps_environments(ALt, ARt, Ct, ALb, ARb, Cb, network, eig_alg, eig_rrule_alg, GL0, GR0)

The mixed environments `(GL, GR)` between the top MPS `(ALt, ARt, Ct)` and the bottom MPS
`(ALb, ARb, Cb)`, normalized per site (`GR`) and such that
``\\mathrm{tr}(C_b[r + 1, c]\\, ∂C(C_t[r - 1, c]; G_L[r, c], G_R[r, c + 1])) = 1`` on every bond
(`GL`).
"""
function mixed_mps_environments(
        ALt::Matrix{E}, ARt::Matrix{E}, Ct::Matrix{B},
        ALb::Matrix{E}, ARb::Matrix{E}, Cb::Matrix{B},
        network, eig_alg, eig_rrule_alg,
        GL0::Matrix{<:EdgeTensor} = initialize_mps_environments(randn, scalartype(ALt), ALt, ALb, network; mixed = true)[1],
        GR0::Matrix{<:EdgeTensor} = initialize_mps_environments(randn, scalartype(ALt), ALt, ALb, network; mixed = true)[2];
        getsite = getindex,
    ) where {E <: EdgeTensor, B <: CornerTensor}
    rows, cols = size(ALt)
    envs = map(1:rows) do r
        tl(x, c) = edge_transfer_left(x, getsite(network, r, c), _at(ALt, r - 1, c), _at(ARb, r + 1, c))
        trr(x, c) = edge_transfer_right(x, getsite(network, r, c), _at(ARt, r - 1, c), _at(ALb, r + 1, c))
        GLr = forward_fixedpoints(tl, GL0[r, cols], cols, eig_alg, eig_rrule_alg)
        GRr = map(x -> x / norm(x), backward_fixedpoints(trr, GR0[r, 1], cols, eig_alg, eig_rrule_alg))
        GLr_normalized = map(1:cols) do c
            nrm = tr_mixed_bond(_at(Cb, r + 1, c), _at(Ct, r - 1, c), GLr[c], GRr[mod1(c + 1, cols)])
            return GLr[c] / nrm
        end
        return vcat(GLr_normalized, GRr)
    end
    return _split_rows(envs, cols)
end

# closed contraction of a bond with the top and bottom bonds and the mixed environments
tr_mixed_bond(Cb, Ct, GL, GR) = tr(Cb * ∂C(Ct, GL, GR))

#
# VUMPS step
#

# AC[r, c] ∝ ∂AC(AC[r - 1, c]; GL[r, c - 1], O[r, c], GR[r, c + 1]), from the dominant eigenvector
# of the map around the whole column
function AC_update(
        AC0::Matrix{E}, GL::Matrix{E}, GR::Matrix{E}, network, eig_alg, eig_rrule_alg
    ) where {E <: EdgeTensor}
    rows, cols = size(AC0)
    ACs = map(1:cols) do c
        h(x, r) = ∂AC(x, _at(GL, r, c - 1), network[r, c], _at(GR, r, c + 1))
        return map(x -> x / norm(x), forward_fixedpoints(h, AC0[rows, c], rows, eig_alg, eig_rrule_alg))
    end
    return _cellmap((r, c) -> ACs[c][r], (rows, cols))
end

# C[r, c] ∝ ∂C(C[r - 1, c]; GL[r, c], GR[r, c + 1]), likewise
function C_update(
        C0::Matrix{B}, GL::Matrix{E}, GR::Matrix{E}, eig_alg, eig_rrule_alg
    ) where {E <: EdgeTensor, B <: CornerTensor}
    rows, cols = size(C0)
    Cs = map(1:cols) do c
        h(x, r) = ∂C(x, GL[r, c], _at(GR, r, c + 1))
        return map(x -> x / norm(x), forward_fixedpoints(h, C0[rows, c], rows, eig_alg, eig_rrule_alg))
    end
    return _cellmap((r, c) -> Cs[c][r], (rows, cols))
end

# centre tensors from both isometries, at one site or at all of them
function center_tensor(AL, AR, C, r, c)
    return (absorb_right(_at(AL, r, c), _at(C, r, c)) + absorb_left(_at(AR, r, c), _at(C, r, c - 1))) / 2
end
function center_tensors(AL::Matrix{E}, AR::Matrix{E}, C::Matrix{B}) where {E <: EdgeTensor, B <: CornerTensor}
    return _cellmap((r, c) -> center_tensor(AL, AR, C, r, c), size(AL))
end

function vumps_update(
        AL::Matrix{E}, AR::Matrix{E}, C::Matrix{B}, network, eig_alg, eig_rrule_alg,
        (GL0, GR0)::Tuple{Matrix{E}, Matrix{E}},
    ) where {E <: EdgeTensor, B <: CornerTensor}
    GL, GR = mps_environments(AL, AR, C, network, eig_alg, eig_rrule_alg, GL0, GR0)
    AC´ = AC_update(center_tensors(AL, AR, C), GL, GR, network, eig_alg, eig_rrule_alg)
    C´ = C_update(C, GL, GR, eig_alg, eig_rrule_alg)
    return AC´, C´
end

# the isometries closest to the centre tensors and bonds
function ACC_update(AC::Matrix{E}, C::Matrix{B}) where {E <: EdgeTensor, B <: CornerTensor}
    AL = _cellmap(size(AC)) do r, c
        UAC_l, _ = left_orth(AC[r, c]; positive = true)
        UC_l, _ = left_orth(C[r, c]; positive = true)
        return UAC_l * UC_l'
    end
    AR = _cellmap(size(AC)) do r, c
        _, UAC_r = right_orth(repartition_right(AC[r, c]); positive = true)
        _, UC_r = right_orth(_at(C, r, c - 1); positive = true)
        return repartition_left(UC_r' * UAC_r)
    end
    return AL, AR
end

"""
    vumps_iteration(AL, AR, C, network, eig_alg, eig_rrule_alg, (GL0, GR0))

One differentiable VUMPS step on the boundary MPS `(AL, AR, C)` of `network`, with `(GL0, GR0)`
the initial guesses of its environments. Returns the new `(AL, AR, C)`, in an arbitrary gauge.
"""
function vumps_iteration(
        AL::Matrix{E}, AR::Matrix{E}, C::Matrix{B}, network, eig_alg, eig_rrule_alg,
        env0::Tuple{Matrix{E}, Matrix{E}},
    ) where {E <: EdgeTensor, B <: CornerTensor}
    AC´, C´ = vumps_update(AL, AR, C, network, eig_alg, eig_rrule_alg, env0)
    AL´, AR´ = ACC_update(AC´, C´)
    return AL´, AR´, C´
end

#
# Gauge fixing
#

# The unitary gauge transformation that maps `(AL´, AR´, C´)` back onto a reference `(AL, AR, C)`,
# from the unitary factors of the fixed points of the mixed transfer matrices, then the phases.
# `UL[r, c]` and `UR[r, c]` act on the bond to the right of column `c`.
function mps_gauge_fix(
        AL´::Matrix{E}, AR´::Matrix{E}, C´::Matrix{B}, # new
        AL::Matrix{E}, AR::Matrix{E}, C::Matrix{B}, # reference
        eig_alg,
    ) where {E <: EdgeTensor, B <: CornerTensor}
    rows, cols = size(AL)
    Us = map(1:rows) do r
        # σL[c] on the bond to the right of column c, σR[c] on the bond to its left
        tl(x, c) = mps_transfer_left(x, AL[r, c], AL´[r, c])
        σL0 = initialize_left_environment(AL[r, 1], AL´[r, 1]; conj_bot = true)
        λL, xL, = eigsolve(x -> _through(tl, x, Tuple(1:cols)), σL0, 1, :LM, eig_alg)
        σL = _forward_orbit(tl, xL[1], cols)
        trr(x, c) = mps_transfer_right(x, AR[r, c], twistdual(AR´[r, c], 2:(numind(AR´[r, c]) - 1)), TensorOperations.DefaultAllocator())
        σR0 = initialize_right_environment(AR[r, cols], AR´[r, cols]; conj_bot = true)
        # If Z AL Z = -AL for some unitary Z, both transfer matrices have the largest eigenvalues ±λ,
        # with fixed points W' and W'Z; the left and right gauges must come from the same one, which
        # has the same eigenvalue on both sides
        λR, xR, = eigsolve(x -> _through(trr, x, Tuple(cols:-1:1)), σR0, 2, :LM, eig_alg)
        dominant = findall(λ -> isapprox(abs(λ), abs(λR[1]); rtol = 1.0e-6), λR)
        σR = _backward_orbit(trr, xR[dominant[argmin(abs.(λR[dominant] .- λL[1]))]], cols)
        ULr = map(c -> first(left_orth(σL[c]; positive = true)), 1:cols)
        # for fermions W up to a twist of one leg
        URr = map(c -> twist(last(right_orth(σR[mod1(c + 1, cols)]; positive = true)), 1), 1:cols)
        return ULr, URr
    end
    UL = _cellmap((r, c) -> Us[r][1][c], (rows, cols))
    UR = _cellmap((r, c) -> Us[r][2][c], (rows, cols))
    AL´g, AR´g, C´g = gauge_transform(AL´, AR´, C´, UL, UR)
    λL = map((x, y) -> dot(x, y) / dot(x, x), AL, AL´g)
    λR = map((x, y) -> dot(x, y) / dot(x, x), AR, AR´g)
    λC = map((x, y) -> dot(x, y) / dot(x, x), C, C´g)
    return (UL, UR), (λL, λR, λC)
end

function gauge_transform(AL, AR, C, UL, UR)
    ALg = _cellmap((r, c) -> absorb_left_right(AL[r, c], _at(UL, r, c - 1)', UL[r, c]), size(AL))
    ARg = _cellmap((r, c) -> absorb_left_right(AR[r, c], _at(UR, r, c - 1), UR[r, c]'), size(AR))
    Cg = _cellmap((r, c) -> UL[r, c]' * C[r, c] * UR[r, c]', size(C))
    return ALg, ARg, Cg
end

"""
    apply_mps_gauge_fix(AL, AR, C, (UL, UR), (λL, λR, λC))

Apply the gauge transformation and the phases found by [`mps_gauge_fix`](@ref), as constants, and
normalize the bond matrices.
"""
function apply_mps_gauge_fix(AL, AR, C, (UL, UR), (λL, λR, λC))
    ALg, ARg, Cg = gauge_transform(AL, AR, C, UL, UR)
    ALg = map((x, λ) -> x / λ, ALg, λL)
    ARg = map((x, λ) -> x / λ, ARg, λR)
    Cg = map((x, λ) -> (y = x / λ; y / norm(y)), Cg, λC)
    return ALg, ARg, Cg
end

#
# Gauge of the centre bonds
#

# bring every bond matrix to its singular values by a unitary gauge transformation
function diagonalize_center(
        AL::Matrix{E}, AR::Matrix{E}, C::Matrix{B}, GL::Matrix{G}, GR::Matrix{G}
    ) where {E <: EdgeTensor, B <: CornerTensor, G <: EdgeTensor}
    USV = map(svd_compact, C)
    U = map(first, USV)
    V = map(last, USV)
    C´ = map(x -> x[2], USV)
    AL´ = _cellmap((r, c) -> absorb_left_right(AL[r, c], _at(U, r, c - 1)', U[r, c]), size(AL))
    AR´ = _cellmap((r, c) -> absorb_left_right(AR[r, c], _at(V, r, c - 1), V[r, c]'), size(AR))
    # GL[r, c] lies on the bond to the right of column c, GR[r, c] on the bond to its left, both
    # between the MPS rows r - 1 (above, last and first leg) and r (below, first and last leg)
    GL´ = _cellmap((r, c) -> absorb_left_right(GL[r, c], U[r, c]', _at(U, r - 1, c)), size(GL))
    GR´ = _cellmap((r, c) -> absorb_left_right(GR[r, c], _at(V, r - 1, c - 1), _at(V, r, c - 1)'), size(GR))
    return AL´, AR´, C´, GL´, GR´
end
