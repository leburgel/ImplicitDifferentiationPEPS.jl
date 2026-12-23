#
# ExperimentalImplicitGradient with the block-Krylov projectors of `SparseCTMRG`
#
# Nothing forms or decomposes a dense half-infinite
# environment:
# 1. Root: the extra CTMRG step at the forward environment is in the gauge of its own decomposition
#    (unaligned), warm-started from a copy of the forward pass's state. For C4v it is
#    `root_projector` (on the kept space of the last step), for the half-infinite projector a
#    converged copy of the forward decomposition (`_converged_step_alg`). The gauge fix against the
#    forward environment then works as for the dense projectors.
# 2. Preconditioner: `CTMRGDeflation` with the deflated pairs taken from the root step's Ritz
#    pairs, in the gauge of the environment it decomposed.
#

_c4v_root_alg(alg::C4vCTMRG{<:SparseCTMRG.BlockC4vProjector}, env) = PEPSKit.fix_spaces(
    C4vCTMRG(alg.tol, alg.maxiter, alg.miniter, alg.verbosity, SparseCTMRG.root_projector(alg.projector_alg)), env
)

_asymmetric_root_alg(alg::SparseCTMRG.BlockSimultaneousCTMRG, env) = SparseCTMRG._converged_step_alg(_set_fixed_truncation(alg, env))

# the Ritz pairs of a bond outside the span of its kept vectors `Uk`: values and vector blocks per sector
function _discarded_ritz(vals, Uk, vecs...)
    kept = vec(sum(abs2, Uk' * vecs[1]; dims = 1)) .> 0.5
    return vals[.!kept], map(v -> v[:, .!kept], vecs)...
end

function _root_pairs(alg_root::SparseCTMRG.BlockSimultaneousCTMRG, ::Nothing, env, preconditioner::CTMRGDeflation, U)
    cache = SparseCTMRG.step_cache(alg_root.projector_alg, env)
    return map(eachcoordinate(env, 1:4)) do co
        st = cache[co]
        return Dict(
            map(collect(blocks(st.U))) do (c, Ub)
                σ = real.(collect(diagview(block(st.S, c))))
                vals, A, B = _discarded_ritz(
                    real.(collect(diagview(block(st.ritz, c)))), Matrix(Ub), Matrix(block(st.Ufull, c)), Matrix(block(st.V, c))
                )
                σd, Ad, Bd = _deflated_pairs(preconditioner, σ, vals, A, B)
                return c => (; σ, σd, Ad, Bd)
            end
        )
    end
end
# the kept eigenvalues as the Rayleigh quotients of U's columns, which are kept Ritz vectors: the
# order of the cached kept eigenvalues can differ from U's within a pair ±λ
function _root_pairs(alg_root::SparseCTMRG.BlockC4vCTMRG, ::Nothing, env, preconditioner::CTMRGDeflation, U)
    st = SparseCTMRG.block_state(alg_root.projector_alg).cache[:c4v]
    return Dict(
        map(collect(blocks(U))) do (c, Ub)
            ritz = real.(collect(diagview(block(st.ritz, c))))
            Ub, Bv = Matrix(Ub), Matrix(block(st.Bv, c))
            λk = vec(sum(abs2.(Bv' * Ub) .* ritz; dims = 1))
            vals, B = _discarded_ritz(ritz, Ub, Bv)
            λd, Wd = _deflated_pairs(preconditioner, λk, vals, B)
            return c => (; λk, λd, Wd)
        end
    )
end
