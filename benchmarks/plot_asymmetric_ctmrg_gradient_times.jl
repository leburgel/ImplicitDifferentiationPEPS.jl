"""
Plot the times for solving the gradient linear problem using implicit differentiation and
fixed-point differentiation normalized by the contraction times with asymmetric CTMRG.
"""

using Pkg: Pkg
Pkg.activate(dirname(@__FILE__))
using TOML
include("utility.jl")

data_dir = joinpath(dirname(@__FILE__), "data/asymmetric_ctmrg_fh")
output_dir = joinpath(dirname(@__FILE__), "plots/asymmetric_ctmrg_fh")

#
## Load and process data
#

data = [TOML.parsefile(fp) for fp in readdir(data_dir; join = true)]
bonddims = sort([dat["bonddim"] for dat in data])
envdims = Dict(dat["bonddim"] => dat["envdims"] for dat in data)
gradient_times = Dict(dat["bonddim"] => dat["gradient_median_times"] for dat in data)
gradient_stds = Dict(dat["bonddim"] => dat["gradient_time_stds"] for dat in data)
contraction_times = Dict(dat["bonddim"] => dat["contraction_min_times"] for dat in data)
contraction_stds = Dict(dat["bonddim"] => dat["contraction_time_stds"] for dat in data)

gradient_times_nested = Dict(D => gradient_times[D]["Simultaneous CTMRG + GMRES fixedpoint"] for D in bonddims)
gradient_times_root = Dict(D => gradient_times[D]["Simultaneous CTMRG + GMRES implicit"] for D in bonddims)
gradient_stds_nested = Dict(D => gradient_stds[D]["Simultaneous CTMRG + GMRES fixedpoint"] for D in bonddims)
gradient_stds_root = Dict(D => gradient_stds[D]["Simultaneous CTMRG + GMRES implicit"] for D in bonddims)

normalized_times_nested = Dict(
    D => copy(gradient_times_nested[D]) ./ contraction_times[D] for D in bonddims
)
normalized_times_root = Dict(
    D => copy(gradient_times_root[D]) ./ contraction_times[D] for D in bonddims
)
normalized_stds_nested = Dict(
    D => division_error_propagate(
            gradient_times_nested[D], contraction_times[D],
            gradient_stds_nested[D], contraction_stds[D]
        ) for D in bonddims
)
normalized_stds_root = Dict(
    D => division_error_propagate(
            gradient_times_root[D], contraction_times[D],
            gradient_stds_root[D], contraction_stds[D]
        ) for D in bonddims
)

# gradient times as a function of D²χ
D²χs_unsorted = Int[]
total_normalized_times_nested_unsorted = Float64[]
total_normalized_times_root_unsorted = Float64[]
total_normalized_stds_nested_unsorted = Float64[]
total_normalized_stds_root_unsorted = Float64[]
for D in bonddims
    append!(D²χs_unsorted, D^2 * envdims[D])
    append!(total_normalized_times_nested_unsorted, normalized_times_nested[D])
    append!(total_normalized_times_root_unsorted, normalized_times_root[D])
    append!(total_normalized_stds_nested_unsorted, normalized_stds_nested[D])
    append!(total_normalized_stds_root_unsorted, normalized_stds_root[D])
end
sp = sortperm(D²χs_unsorted)
D²χs = D²χs_unsorted[sp]
total_normalized_times_nested = total_normalized_times_nested_unsorted[sp]
total_normalized_times_root = total_normalized_times_root_unsorted[sp]
total_normalized_stds_nested = total_normalized_stds_nested_unsorted[sp]
total_normalized_stds_root = total_normalized_stds_root_unsorted[sp]

#
## Plotting arguments
#

colors_nested = Dict(D => CUSTOM_COLORS[5] for D in bonddims)
colors_root = Dict(D => CUSTOM_COLORS[3] for D in bonddims)
markers = Dict(4 => :dtriangle, 6 => :rect, 8 => :diamond, 9 => :circle, 12 => :star5)
linewidth = 1.2
markersize = 7
linestyle_nested = :dot
linestyle_root = :dash
xticks = 10:10:100
whiskerwidth = 3.5
trunc_range = 1:10

hline_linestyle = :dash
hline_color = :dimgrey
hline_linewidth = 1.0

linestyle_total = :solid
linewidth_total = 1.0
markersize_total = 6
marker_total = :circle
alpha_band_total = 0.35
lowerbound_total = 0.4
xlim_upper, ylim_upper = (nothing, 27)
xticks_total = [500, 1000, 5000, 10000]
xminorticks_total = vcat(10:10:90, 200:100:900, 2000:1000:9000, 10000:10000:30000)
yticks_total = [1, 5, 10, 20]
yminorticks_total = vcat(0.1:0.1:0.9, 1:1:9, 10:2:20)

#
## Set up plot
#

with_theme(publication_theme()) do
    # gradient times as functions of χ for all D separately
    fig = Figure(; figure_padding = (2.0, 2.0, 2.0, 3.0))
    ax = Axis(
        fig[1, 1];
        xlabel = L"\chi", ylabel = L"t_\text{linsolve} / t_\text{contract}",
        xticks, xminorticks = IntervalsBetween(2), xminorticksvisible = false,
    )
    ylims!(ax, 0.0, ylim_upper)
    sls_nested, sls_root = [], []
    for D in bonddims
        # fixedpoint
        trunc_range_D = range( # truncate D-specific ranges to at most last(trunc_range)
            first(trunc_range),
            length(envdims[D]) ≥ last(trunc_range) ? last(trunc_range) : length(envdims[D])
        )
        errorbars!(
            ax, envdims[D][trunc_range_D], normalized_times_nested[D][trunc_range_D], normalized_stds_nested[D][trunc_range_D];
            whiskerwidth, color = colors_nested[D], linewidth,
        )
        sl_nested = scatterlines!(
            ax, envdims[D][trunc_range_D], normalized_times_nested[D][trunc_range_D];
            color = colors_nested[D], linewidth, linestyle = linestyle_nested,
            markersize, marker = markers[D], label = L"D=%$D",
        )

        # implicit
        errorbars!(
            ax, envdims[D][trunc_range_D], normalized_times_root[D][trunc_range_D], normalized_stds_root[D][trunc_range_D];
            whiskerwidth, color = colors_root[D], linewidth,
        )
        sl_root = scatterlines!(
            ax, envdims[D][trunc_range_D], normalized_times_root[D][trunc_range_D];
            color = colors_root[D], linewidth, linestyle = linestyle_root,
            markersize, marker = markers[D], label = L"D=%$D"
        )
        push!(sls_nested, sl_nested)
        push!(sls_root, sl_root)
    end
    hlines!(ax, 1.0; linestyle = hline_linestyle, color = hline_color, linewidth = hline_linewidth)
    Legend(
        fig[1, 2], [sls_nested, sls_root], fill([L"D=%$D" for D in bonddims], 2), ["fixed-point", "implicit"];
        groupgap = 0, padding = (-2, 0, 0, 0),
    )
    save(joinpath(output_dir, "asymmetric_ctmrg_fh_normalized_gradient_times.pdf"), fig; pt_per_unit = 1)

    # total gradient times as a function of D²χ
    fig = Figure(; figure_padding = (2.0, 2.0, 2.0, 3.0))
    ax = Axis(
        fig[1, 1];
        xlabel = L"D^2\chi", ylabel = L"t_\text{linsolve} / t_\text{contract}",
        xscale = log10, xticks = xticks_total, xminorticks = xminorticks_total,
        yscale = log10, yticks = yticks_total, yminorticks = yminorticks_total,
        limits = (nothing, xlim_upper, lowerbound_total, ylim_upper),
    )
    scatterlines!(
        ax, D²χs, total_normalized_times_nested;
        color = colors_nested[4], linewidth = linewidth_total, linestyle = linestyle_total,
        markersize = markersize_total, marker = marker_total, label = "fixed-point",
    )
    band!(
        ax, D²χs,
        clamp.(total_normalized_times_nested .- total_normalized_stds_nested, 0.5lowerbound_total, Inf),
        total_normalized_times_nested .+ total_normalized_stds_nested;
        color = colors_nested[4], alpha = alpha_band_total,
    )
    scatterlines!(
        ax, D²χs, total_normalized_times_root;
        color = colors_root[4], linewidth = linewidth_total, linestyle = linestyle_total,
        markersize = markersize_total, marker = marker_total, label = "implicit",
    )
    band!(
        ax, D²χs,
        clamp.(total_normalized_times_root .- total_normalized_stds_root, 0.5lowerbound_total, Inf),
        total_normalized_times_root .+ total_normalized_stds_root;
        color = colors_root[4], alpha = alpha_band_total,
    )
    hlines!(ax, 1.0; linestyle = hline_linestyle, color = hline_color, linewidth = hline_linewidth)
    axislegend(ax; position = (0.95, 1.0))
    save(joinpath(output_dir, "asymmetric_ctmrg_fh_normalized_gradient_times_total.pdf"), fig; pt_per_unit = 1)
end
