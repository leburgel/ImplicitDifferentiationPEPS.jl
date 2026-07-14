#
# Expectation values and contractions for symmetric environments
#

function MPSKit.expectation_value(
        peps::InfinitePEPS,
        O::LocalOperator,
        env::SymmetricEnv,
    )
    C, T = env
    env = CTMRGEnv(C, T)
    return expectation_value(peps, O, env)
end

function PEPSKit.network_value(network::InfiniteSquareNetwork, env::SymmetricEnv)
    C, T = env
    env = CTMRGEnv(C, T)
    return network_value(network, env)
end

function PEPSKit.contract_local_tensor(
        ind::Tuple{Int, Int}, O, env::SymmetricEnv
    )
    C, T = env
    env = CTMRGEnv(C, T)
    return PEPSKit.contract_local_tensor(ind, O, env)
end

function PEPSKit._contract_site(
        ind::Tuple{Int, Int}, network, env::SymmetricEnv
    )
    C, T = env
    env = CTMRGEnv(C, T)
    return PEPSKit._contract_site(ind, network, env)
end
