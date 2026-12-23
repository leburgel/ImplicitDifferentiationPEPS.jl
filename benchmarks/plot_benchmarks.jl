"""
Plot the gradient benchmarks: the time of the linear problem of implicit and fixed-point
differentiation, and of the whole gradient, relative to the contraction time, and the speedup of
implicit over fixed-point differentiation. Reads `data/<setup>.toml`and writes for each setup to
`plots/<setup>/`:

- `normalized_linsolve_times_total.pdf`: linear-solve time of each method divided by the
  contraction time, against D²χ
- `normalized_gradient_times_total.pdf`: gradient time of each method divided by the contraction
  time, against D²χ
- `speedups_total.pdf`: linear-solve speedup of implicit over fixed-point differentiation, against D²χ
- `speedups_<method>.pdf`: linear-solve speedup of implicit over fixed-point differentiation,
  against χ for each D, with an inset against D²χ

The times are medians over optimization checkpoints, and the ratios are plotted with the standard
deviations over the checkpoints.
"""

using TOML
using DataFrames
using CairoMakie
include("theme.jl")

const DATA_DIR = joinpath(@__DIR__, "data")
const OUTPUT_DIR = joinpath(@__DIR__, "plots")

# the plotted methods with legend labels and colors, the first one is the reference of the speedups
const METHODS = [
    "fixedpoint" => ("fixed-point", CUSTOM_COLORS[5]),
    "implicit_deflinv" => ("implicit", CUSTOM_COLORS[3]),
    "implicit_blockinv" => ("implicit", CUSTOM_COLORS[3]),
]

# log-scale ticks at 1, 2 and 5 times powers of ten, at 1 to 5 times within a decade and only at
# the powers of ten beyond two decades
function log_ticks(lo, hi)
    mantissas = hi / lo > 100 ? [1] : hi / lo > 10 ? [1, 2, 5] : 1:5
    return [m * 10.0^k for k in floor(Int, log10(lo)):ceil(Int, log10(hi)) for m in mantissas if lo ≤ m * 10.0^k ≤ hi]
end
const LOG_MINOR_TICKS = [m * 10.0^k for k in -4:6 for m in 1:9]
# few log-scale ticks for insets: the powers of ten, or 1, 2 and 5 times them if fewer than two
function inset_log_ticks(lo, hi)
    ticks = log_ticks(lo, hi)
    powers = filter(t -> isinteger(log10(t)), ticks)
    return length(powers) ≥ 2 ? powers : filter(t -> first(string(round(Int, t / 10.0^floor(log10(t))))) in "125", ticks)
end
log_tickformat(values) = [v ≥ 1 ? string(round(Int, v)) : string(round(v; sigdigits = 1)) for v in values]

# per-setup settings, see `DEFAULT_SETTINGS`
const SETTINGS = Dict(
    "bmps_heisenberg" => (;
        normalized_ylims = (0.01, nothing), # room for the legend
        normalized_legend = (0.06, -0.01),
        speedups_legend = (0.06, 1.02),
        speedups_ylims = (0.0, 45.0), # room for the legend and inset
        speedups_yticks = 0:10:50,
        speedups_inset = (0.95, 0.92),
        speedups_inset_ylims = (5, 40),
        speedups_inset_yticks = [8, 16, 32],
    ),
    "c4v_ctmrg_heisenberg" => (;
        normalized_ylims = (nothing, 3.5),
        normalized_legend = (0.94, 0.0),
        speedups_legend = (0.06, 1.02),
        speedups_ylims = (0.0, 14.0), # room for the legend and inset
        speedups_yticks = 0:5:15,
        speedups_inset = (0.95, 0.92),
        speedups_inset_ylims = (2, 9),
        speedups_inset_yticks = [2, 4, 8],
        speedups_yminorticks = 0:13, # in steps of one, also above the last major tick
    ),
    "ctmrg_hubbard" => (;
        normalized_legend = (0.06, 0.0),
        normalized_yminorticks = [0],
        speedups_legend = (0.06, 1.02),
        speedups_ylims = (0.5, 5.75), # room for the legend and inset
        speedups_inset = (0.92, 0.92),
        speedups_inset_ylims = (1.0, 4.0),
        speedups_inset_yticks = [1, 2, 4],
        speedups_yminorticks = 0:0.5:6,
    ),
)
const DEFAULT_SETTINGS = (;
    # y-limits of the normalized times, the speedups against D²χ and against χ (`nothing`:
    # automatic, for the upper limit against χ with room for the legend)
    normalized_ylims = (nothing, nothing),
    normalized_yminorticks = LOG_MINOR_TICKS, # y minor ticks of the normalized linear-solve times
    gradient_normalized_ylims = (nothing, nothing), # of the normalized gradient times
    # legend positions relative to the axis, with some margin to the ticks
    normalized_legend = (0.06, 0.04), # of the normalized times
    speedups_total_ylims = (0.5, nothing),
    speedups_ylims = (0.5, nothing),
    speedups_legend = (0.06, 0.97), # of the speedups against χ
    speedups_inset = (0.97, 0.97), # (halign, valign) of their inset of the speedup against D²χ
    speedups_inset_ylims = (nothing, nothing), # y-limits of the inset
    # ticks of the speedups against χ and of their inset (`automatic`: Makie's)
    speedups_xticks = 10:10:100,
    speedups_yticks = Makie.automatic,
    speedups_yminorticks = IntervalsBetween(4), # (only between major ticks, values for beyond them)
    speedups_inset_xticks = inset_log_ticks,
    speedups_inset_yticks = inset_log_ticks,
)
const D_COLORS = [CUSTOM_COLORS; WONG_COLORS[5]]
const D_MARKERS = [:dtriangle, :xcross, :rect, :diamond, :circle, :star5, :utriangle]
const HLINE = (; linestyle = :dash, color = :dimgrey, linewidth = 1.0)

# x₁ / x₂ and its standard deviation from those of x₁ and x₂
function ratio(x₁, σ₁, x₂, σ₂)
    r = x₁ / x₂
    return r, r * sqrt((σ₁ / x₁)^2 + (σ₂ / x₂)^2)
end

# one row per bond dimension, environment dimension and method of the data of a setup, with the
# linear-solve times divided by the contraction time (`normalized`), the same for the gradient
# times (`gradient_normalized`), and those of the reference method divided by them (`speedup`),
# with their standard deviations (`*_std`)
function load_data(file)
    toml = TOML.parsefile(file)
    reference = toml["reference_method"]
    rows = NamedTuple[]
    for r in toml["results"], method in toml["methods"], i in eachindex(r["chi"])
        D, chi = r["D"], r["chi"][i]
        contraction = (r["contraction_time_median"][i], r["contraction_time_std"][i])
        time(m, kind) = (r[m]["$(kind)_time_median"][i], r[m]["$(kind)_time_std"][i])
        push!(
            rows, (;
                method, D, chi, D²χ = D^2 * chi,
                normalized = ratio(time(method, "linsolve")..., contraction...),
                gradient_normalized = ratio(time(method, "gradient")..., contraction...),
                speedup = ratio(time(reference, "linsolve")..., time(method, "linsolve")...),
            ),
        )
    end
    data = DataFrame(rows)
    for c in (:normalized, :gradient_normalized, :speedup)
        transform!(data, c => identity => [c, Symbol(c, "_std")])
    end
    return data
end

# `column` and its standard deviation of `rows` against `x`
function points(rows, column, x)
    rows = sort(rows, x)
    return rows[!, x], rows[!, column], rows[!, "$(column)_std"]
end

# `column` of each of `methods` against D²χ, on log scales
function plot_total(
        data, column, methods, ylabel, path;
        ylims = (nothing, nothing), legend = (0.06, 0.04), yminorticks = LOG_MINOR_TICKS,
    )
    fig = Figure()
    ax = Axis(
        fig[1, 1]; xlabel = L"D^2\chi", ylabel, xscale = log10, yscale = log10,
        xticks = log_ticks, yticks = log_ticks, xminorticks = LOG_MINOR_TICKS, yminorticks,
        xtickformat = log_tickformat, ytickformat = log_tickformat,
    )
    for (method, (label, color)) in methods
        x, y, σ = points(filter(row -> row.method == method, data), column, :D²χ)
        band!(ax, x, max.(y .- σ, y ./ 2), y .+ σ; color = (color, 0.4)) # clamped for the log scale
        scatterlines!(ax, x, y; color, linewidth = 1.0, markersize = 6, label)
    end
    hlines!(ax, 1.0; HLINE...)
    ylims!(ax, ylims...)
    length(methods) > 1 && axislegend(ax; position = legend)
    return save(path, fig; pt_per_unit = 1)
end

# speedup of `method` against χ, for each D
function plot_speedups(
        data, method, path;
        ylims = (nothing, nothing), legend = (0.06, 0.97), xticks = 10:10:100, yticks = Makie.automatic,
        yminorticks = IntervalsBetween(4), inset = (0.97, 0.97), inset_ylims = (nothing, nothing),
        inset_xticks = inset_log_ticks, inset_yticks = inset_log_ticks,
    )
    fig = Figure()
    ax = Axis(
        fig[1, 1]; xlabel = L"\chi", ylabel = L"t_\text{fixed-point} / t_\text{implicit}",
        xticks, yticks, xminorticksvisible = false, yminorticks,
    )
    hi = 1.0
    for (i, D) in enumerate(sort(unique(data.D)))
        x, y, σ = points(filter(row -> row.method == method && row.D == D, data), "speedup", :chi)
        color = D_COLORS[mod1(i, length(D_COLORS))]
        errorbars!(ax, x, y, σ; whiskerwidth = 3.5, color, linewidth = 1.2)
        scatterlines!(
            ax, x, y; color, linewidth = 1.2, linestyle = (:dot, :dense),
            markersize = 8, marker = D_MARKERS[mod1(i, length(D_MARKERS))], label = L"D=%$D",
        )
        hi = max(hi, maximum(y .+ σ))
    end
    hlines!(ax, 1.0; HLINE...)
    # by default with room for the legend above the data
    ylims!(ax, first(ylims), something(last(ylims), hi + 0.4 * (hi - 1)))
    # in two rows, or in three next to the inset
    axislegend(ax; position = legend, orientation = :horizontal, nbanks = isnothing(inset) ? 2 : 3)
    isnothing(inset) || speedup_inset!(fig[1, 1], data, method, inset; ylims = inset_ylims, xticks = inset_xticks, yticks = inset_yticks)
    return save(path, fig; pt_per_unit = 1)
end

# small inset of the speedup of `method` against D²χ on log scales, at `(halign, valign)` of `pos`
# (y-limits by default with some room around the data and including 1)
function speedup_inset!(
        pos, data, method, (halign, valign);
        ylims = (nothing, nothing), xticks = inset_log_ticks, yticks = inset_log_ticks,
    )
    x, y, σ = points(filter(row -> row.method == method, data), "speedup", :D²χ)
    lo = something(first(ylims), min(0.8, minimum(y .- σ) / 1.2))
    hi = something(last(ylims), 1.2 * maximum(y .+ σ))
    ax = Axis(
        pos; width = Relative(0.32), height = Relative(0.32), halign, valign,
        xscale = log10, yscale = log10, limits = (nothing, nothing, lo, hi), spinewidth = 1.0,
        xlabel = L"D^2\chi", xlabelsize = 8, xlabelpadding = -2, xticklabelsize = 7, yticklabelsize = 7,
        xticklabelpad = -1, yticklabelpad = 2, xticksize = 3, yticksize = 3,
        xticks, yticks, xtickformat = log_tickformat, ytickformat = log_tickformat,
        xminorticksvisible = false, yminorticksvisible = false,
    )
    color = :grey52
    band!(ax, x, max.(y .- σ, lo), y .+ σ; color = (color, 0.35))
    scatterlines!(ax, x, y; color, linewidth = 0.75, markersize = 3.5)
    hlines!(ax, 1.0; HLINE..., linewidth = 0.8)
    return ax
end

function main()
    for file in filter(endswith(".toml"), readdir(DATA_DIR; join = true))
        setup = splitext(basename(file))[1]
        settings = merge(DEFAULT_SETTINGS, get(SETTINGS, setup, (;)))
        data = load_data(file)
        methods = filter(m -> first(m) in data.method, METHODS)
        implicit = methods[2:end]
        dir = mkpath(joinpath(OUTPUT_DIR, setup))
        with_theme(publication_theme()) do
            plot_total(
                data, "normalized", methods, L"t_\text{linsolve} / t_\text{contract}",
                joinpath(dir, "normalized_linsolve_times_total.pdf"); ylims = settings.normalized_ylims,
                legend = settings.normalized_legend, yminorticks = settings.normalized_yminorticks,
            )
            plot_total(
                data, "gradient_normalized", methods, L"t_\text{gradient} / t_\text{contract}",
                joinpath(dir, "normalized_gradient_times_total.pdf"); ylims = settings.gradient_normalized_ylims,
                legend = settings.normalized_legend,
            )
            plot_total(
                data, "speedup", implicit, L"t_\text{fixed-point} / t_\text{implicit}",
                joinpath(dir, "speedups_total.pdf"); ylims = settings.speedups_total_ylims,
            )
            for (method, _) in implicit
                plot_speedups(
                    data, method, joinpath(dir, "speedups_$method.pdf");
                    ylims = settings.speedups_ylims, legend = settings.speedups_legend,
                    xticks = settings.speedups_xticks, yticks = settings.speedups_yticks,
                    yminorticks = settings.speedups_yminorticks,
                    inset = settings.speedups_inset, inset_ylims = settings.speedups_inset_ylims,
                    inset_xticks = settings.speedups_inset_xticks, inset_yticks = settings.speedups_inset_yticks,
                )
            end
        end
        @info "Wrote plots of $setup to $dir"
    end
    return nothing
end

main()
