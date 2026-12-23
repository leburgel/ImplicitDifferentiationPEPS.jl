#
# Expectation values and contractions for symmetric environments
#

function MPSKit.expectation_value(
        peps::InfinitePEPS,
        O::LocalOperator,
        env::SymmetricEnv;
        kwargs...,
    )
    C, T = env
    env = C4vCTMRGEnv(C, T)
    return expectation_value(peps, O, env; kwargs...)
end

function PEPSKit.network_value(network::InfiniteSquareNetwork, env::SymmetricEnv; kwargs...)
    C, T = env
    env = C4vCTMRGEnv(C, T)
    return network_value(network, env; kwargs...)
end

function PEPSKit.contract_local_tensor(
        ind::Tuple{Int, Int}, O, env::SymmetricEnv, allocator = PEPSKit.scheduler_allocator(O)
    )
    C, T = env
    env = C4vCTMRGEnv(C, T)
    return PEPSKit.contract_local_tensor(ind, O, env, allocator)
end

function PEPSKit._contract_site(
        ind::Tuple{Int, Int}, network, env::SymmetricEnv, allocator = PEPSKit.scheduler_allocator(network)
    )
    C, T = env
    env = C4vCTMRGEnv(C, T)
    return PEPSKit._contract_site(ind, network, env, allocator)
end
