#
# Tools required for implementing a differentiable VUMPS iteration
#

# implementation here is heavily based on https://github.com/tangwei94/VUMPSAutoDiff.jl

# left environment
function initialize_left_environment(Et::E, Eb::E, O; conj_bot = false) where {E <: EdgeTensor}
    Vout = conj_bot ? left_virtualspace(Eb) : right_virtualspace(Eb)
    Vin = left_virtualspace(Et)
    V = Vout ⊗ _elementwise_dual(west_virtualspace(O)) ← Vin
    return randn(scalartype(Et), V)
end
function initialize_left_environment(Et::E, Eb::E; conj_bot = false) where {E <: EdgeTensor}
    Vout = conj_bot ? left_virtualspace(Eb) : right_virtualspace(Eb)
    Vin = left_virtualspace(Et)
    return randn(scalartype(Et), Vout ← Vin)
end

function left_mps_environment(
        At::E, Ab::E,
        O::InfiniteSquareNetwork,
        eig_alg = Arnoldi(), eig_rrule_alg = Arnoldi(),
        GL0::E = initialize_left_environment(At, Ab, O[1, 1]; conj_bot = true)
    ) where {E <: EdgeTensor}
    @assert size(O) == (1, 1) "Currently only single-site unit cells are supported."
    o = O[1, 1]
    function _f(x)
        return MPSKit.transfer_left(x, o, At, Ab) # go through MPSKit one to include twists
    end
    _, GLs, _ = eigsolve(_f, GL0, 1, :LM, eig_alg; alg_rrule = eig_rrule_alg)
    return GLs[1]
end
function left_mps_environment(
        At::E, Ab::E,
        eig_alg = Arnoldi(), eig_rrule_alg = Arnoldi(),
        ρL0::CornerTensor = initialize_left_environment(At, Ab; conj_bot = true)
    ) where {E <: EdgeTensor}
    function _f(x)
        return mps_transfer_left(x, At, Ab) # this one has twists built in
    end
    _, ρLs, _ = eigsolve(_f, ρL0, 1, :LM, eig_alg; alg_rrule = eig_rrule_alg)
    return ρLs[1]
end

function left_edge_environment(
        At::E, Ab::E,
        O::InfiniteSquareNetwork,
        eig_alg = Arnoldi(), eig_rrule_alg = Arnoldi(),
        GL0::E = initialize_left_environment(At, Ab, O[1, 1]; conj_bot = false)
    ) where {E <: EdgeTensor}
    @assert size(O) == (1, 1) "Currently only single-site unit cells are supported."
    o = O[1, 1]
    function _f(x)
        return edge_transfer_left(x, o, At, Ab)
    end
    _, GLs, _ = eigsolve(_f, GL0, 1, :LM, eig_alg; alg_rrule = eig_rrule_alg)
    return GLs[1]
end

# right environment
function initialize_right_environment(Et::E, Eb::E, O; conj_bot = false) where {E <: EdgeTensor}
    Vout = right_virtualspace(Et)
    Vin = conj_bot ? right_virtualspace(Eb) : left_virtualspace(Eb)
    V = Vout ⊗ _elementwise_dual(east_virtualspace(O)) ← Vin
    return randn(scalartype(Et), V)
end
function initialize_right_environment(Et::E, Eb::E; conj_bot = false) where {E <: EdgeTensor}
    Vout = right_virtualspace(Et)
    Vin = conj_bot ? right_virtualspace(Eb) : left_virtualspace(Eb)
    return randn(scalartype(Et), Vout ← Vin)
end

function right_mps_environment(
        At::E, Ab::E, O::InfiniteSquareNetwork,
        eig_alg, eig_rrule_alg,
        GR0::E = initialize_right_environment(At, Ab, O[1, 1]; conj_bot = true)
    ) where {E <: EdgeTensor}
    @assert size(O) == (1, 1) "Currently only single-site unit cells are supported."
    o = O[1, 1]
    function _f(x)
        return MPSKit.transfer_right(x, o, At, Ab) # go through MPSKit one to include twists
    end
    _, GRs, _ = eigsolve(_f, GR0, 1, :LM, eig_alg; alg_rrule = eig_rrule_alg)
    return GRs[1]
end
function right_mps_environment(
        At::E, Ab::E,
        eig_alg, eig_rrule_alg,
        GR0::B = initialize_right_environment(At, Ab; conj_bot = true)
    ) where {E <: EdgeTensor, B <: CornerTensor}
    Abtw = twistdual(Ab, 2:(numind(Ab) - 1))
    function _f(x)
        return mps_transfer_right(x, At, Abtw) # this one is defined in PEPSKit.jl without twists...
    end
    _, GRs, _ = eigsolve(_f, GR0, 1, :LM, eig_alg; alg_rrule = eig_rrule_alg)
    return GRs[1]
end

function right_edge_environment(
        At::E, Ab::E, O::InfiniteSquareNetwork,
        eig_alg, eig_rrule_alg,
        GR0::E = initialize_right_environment(At, Ab, O[1, 1]; conj_bot = false)
    ) where {E <: EdgeTensor}
    @assert size(O) == (1, 1) "Currently only single-site unit cells are supported."
    o = O[1, 1]
    function _f(x)
        return edge_transfer_right(x, o, At, Ab)
    end
    _, GRs, _ = eigsolve(_f, GR0, 1, :LM, eig_alg; alg_rrule = eig_rrule_alg)
    return GRs[1]
end

# all environments
function mps_environments(
        AL::E, AR::E, C::CornerTensor,
        O::InfiniteSquareNetwork,
        eig_alg, eig_rrule_alg,
        GL0::E = initialize_left_environment(AL, AL, O[1, 1]; conj_bot = true),
        GR0::E = initialize_right_environment(AR, AR, O[1, 1]; conj_bot = true)
    ) where {E <: EdgeTensor}
    GL = left_mps_environment(AL, AL, O, eig_alg, eig_rrule_alg, GL0)
    GR = right_mps_environment(AR, AR, O, eig_alg, eig_rrule_alg, GR0)

    # normalize
    GR /= norm(GR)
    env_nrm = dot(C, ∂C(C, GL, GR))
    GL *= inv(env_nrm)

    return GL, GR
end

function mixed_mps_environments(
        ALt::E, ARt::E, Ct::B,
        ALb::E, ARb::E, Cb::B,
        O::InfiniteSquareNetwork,
        eig_alg, eig_rrule_alg,
        GL0::E = initialize_left_environment(ALt, ARb, O[1, 1]; conj_bot = false),
        GR0::E = initialize_right_environment(ARt, ALb, O[1, 1]; conj_bot = false)
    ) where {E <: EdgeTensor, B <: CornerTensor}
    GL = left_edge_environment(ALt, ARb, O, eig_alg, eig_rrule_alg, GL0)
    GR = right_edge_environment(ARt, ALb, O, eig_alg, eig_rrule_alg, GR0)

    # normalize
    GR /= norm(GR)
    env_nrm = tr(Cb * ∂C(Ct, GL, GR))
    GL *= inv(env_nrm)

    return GL, GR
end

# AC update
function AC_update(
        GL::E, O::InfiniteSquareNetwork, GR::E,
        eig_alg, eig_rrule_alg,
        AC0::E = initialize_left_environment(GR, GL, rotr90(O)[1, 1]; conj_bot = false)
    ) where {E <: EdgeTensor}
    @assert size(O) == (1, 1) "Currently only single-site unit cells are supported."
    o = O[1, 1]
    function _f(x)
        return ∂AC(x, GL, o, GR)
    end
    _, ACs, _ = eigsolve(_f, AC0, 1, :LM, eig_alg; alg_rrule = eig_rrule_alg)
    return ACs[1]
end

# C update
function C_update(
        GL::E, GR::E,
        eig_alg, eig_rrule_alg,
        C0::B = initialize_left_environment(GR, GL; conj_bot = false)
    ) where {E <: EdgeTensor, B <: CornerTensor}
    function _f(x)
        return ∂C(x, GL, GR)
    end
    _, Cs, _ = eigsolve(_f, C0, 1, :LM, eig_alg; alg_rrule = eig_rrule_alg)
    return Cs[1]
end

# local VUMPS update
function vumps_update(
        AL::E, AR::E, C::CornerTensor,
        O::InfiniteSquareNetwork,
        eig_alg, eig_rrule_alg,
        env0::Tuple{E, E}
    ) where {E <: EdgeTensor}

    GL0, GR0 = env0
    GL, GR = mps_environments(AL, AR, C, O, eig_alg, eig_rrule_alg, GL0, GR0)
    AC0 = 0.5 * (absorb_right(AL, C) + absorb_left(AR, C)) # TODO: multisite application
    AC´ = AC_update(GL, O, GR, eig_alg, eig_rrule_alg, AC0)
    C´ = C_update(GL, GR, eig_alg, eig_rrule_alg, C)

    return AC´, C´
end

# ACC update
function ACC_update(AC::E, C::CornerTensor) where {E <: EdgeTensor}
    # TODO: copy from MPSKit...
    UAC_l, _ = left_orth(AC; positive = true)
    UC_l, _ = left_orth(C; positive = true)

    _, UAC_r = right_orth(repartition_right(AC); positive = true)
    _, UC_r = right_orth(C; positive = true)

    AL´ = UAC_l * UC_l'
    AR´ = repartition_left(UC_r' * UAC_r)

    return AL´, AR´
end

# gauge fixing
function mps_gauge_fix(
        AL´::E, AR´::E, C´::B, # new
        AL::E, AR::E, C::B, # old
        eig_alg, eig_rrule_alg
    ) where {E <: EdgeTensor, B <: CornerTensor}

    # get unitary gauge transform for left isometry
    σL = left_mps_environment(AL, AL´, eig_alg, eig_rrule_alg)
    UL, _ = left_orth(σL; positive = true)
    # get unitary gauge transform for right isometry
    σR = right_mps_environment(AR, AR´, eig_alg, eig_rrule_alg)
    _, UR = right_orth(σR; positive = true)

    # gauge transform
    AL´g = absorb_left_right(AL´, UL, UL')
    AR´g = absorb_left_right(AR´, UR', UR)
    C´g = UL * C´ * UR

    λL = dot(AL, AL´g) / dot(AL, AL)
    AL´g *= inv(λL)

    λR = dot(AR, AR´g) / dot(AR, AR)
    AR´g *= inv(λR)

    λC = dot(C, C´g) / dot(C, C)
    C´g *= inv(λC)
    C´g /= norm(C´g)

    return AL´g, AR´g, C´g, (UL, UR), (λL, λR, λC)
end

function apply_mps_gauge_fix(
        AL::E, AR::E, C::B, # new
        (UL, UR)::Tuple{B, B}, (λL, λR, λC)::Tuple{T, T, T},
    ) where {E <: EdgeTensor, B <: CornerTensor, T <: Number}
    # fix relative phases
    AL´g = absorb_left_right(AL, UL, UL')
    AR´g = absorb_left_right(AR, UR', UR)
    C´g = UL * C * UR
    # fix absolute phases
    AL´g *= inv(λL)
    AR´g *= inv(λR)
    C´g *= inv(λC)
    C´g /= norm(C´g)
    return AL´g, AR´g, C´g
end

# single iteration
function vumps_iteration(
        AL::E, AR::E, C::B,
        O::InfiniteSquareNetwork,
        eig_alg, eig_rrule_alg,
        env0::Tuple{E, E} = (nothing, nothing)
    ) where {E, B}
    AC´, C´ = vumps_update(AL, AR, C, O, eig_alg, eig_rrule_alg, env0)
    AL´, AR´ = ACC_update(AC´, C´)
    return AL´, AR´, C´
end
