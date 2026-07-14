"""
Plot the times for solving the gradient linear problem using implicit differentiation and
fixed-point differentiation normalized by the contraction times with C4v-symmetric CTMRG.
"""

using Pkg: Pkg
Pkg.activate(dirname(@__FILE__))
using TOML
include("utility.jl")

data_dir = joinpath(dirname(@__FILE__), "data/c4v_ctmrg")
output_dir = joinpath(dirname(@__FILE__), "plots/c4v_ctmrg")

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

gradient_times_nested_syl = Dict(D => gradient_times[D]["C4v CTMRG + GMRES fixedpoint (sylvester)"] for D in bonddims)
gradient_times_nested_lin = Dict(D => gradient_times[D]["C4v CTMRG + GMRES fixedpoint (linsolve)"] for D in bonddims)
gradient_times_root = Dict(D => gradient_times[D]["C4v CTMRG + GMRES implicit"] for D in bonddims)
gradient_stds_nested_syl = Dict(D => gradient_stds[D]["C4v CTMRG + GMRES fixedpoint (sylvester)"] for D in bonddims)
gradient_stds_nested_lin = Dict(D => gradient_stds[D]["C4v CTMRG + GMRES fixedpoint (linsolve)"] for D in bonddims)
gradient_stds_root = Dict(D => gradient_stds[D]["C4v CTMRG + GMRES implicit"] for D in bonddims)

normalized_times_nested_syl = Dict(
    D => copy(gradient_times_nested_syl[D]) ./ contraction_times[D] for D in bonddims
)
normalized_times_nested_lin = Dict(
    D => copy(gradient_times_nested_lin[D]) ./ contraction_times[D] for D in bonddims
)
normalized_times_root = Dict(
    D => copy(gradient_times_root[D]) ./ contraction_times[D] for D in bonddims
)
normalized_stds_nested_syl = Dict(
    D => division_error_propagate(
            gradient_times_nested_syl[D], contraction_times[D],
            gradient_stds_nested_syl[D], contraction_stds[D]
        ) for D in bonddims
)
normalized_stds_nested_lin = Dict(
    D => division_error_propagate(
            gradient_times_nested_lin[D], contraction_times[D],
            gradient_stds_nested_lin[D], contraction_stds[D]
        ) for D in bonddims
)
normalized_stds_root = Dict(
    D => division_error_propagate(
            gradient_times_root[D], contraction_times[D],
            gradient_stds_root[D], contraction_stds[D]
        ) for D in bonddims
)

# gradient times as a function of D²χ
trunc_range = 1:10
D²χs_unsorted = Int[]
total_normalized_times_nested_syl_unsorted = Float64[]
total_normalized_times_nested_lin_unsorted = Float64[]
total_normalized_times_root_unsorted = Float64[]
total_normalized_stds_nested_syl_unsorted = Float64[]
total_normalized_stds_nested_lin_unsorted = Float64[]
total_normalized_stds_root_unsorted = Float64[]
for D in bonddims
    append!(D²χs_unsorted, D^2 * envdims[D][trunc_range])
    append!(total_normalized_times_nested_syl_unsorted, normalized_times_nested_syl[D][trunc_range])
    append!(total_normalized_times_nested_lin_unsorted, normalized_times_nested_lin[D][trunc_range])
    append!(total_normalized_times_root_unsorted, normalized_times_root[D][trunc_range])
    append!(total_normalized_stds_nested_syl_unsorted, normalized_stds_nested_syl[D][trunc_range])
    append!(total_normalized_stds_nested_lin_unsorted, normalized_stds_nested_lin[D][trunc_range])
    append!(total_normalized_stds_root_unsorted, normalized_stds_root[D][trunc_range])
end
sp = sortperm(D²χs_unsorted)
D²χs = D²χs_unsorted[sp]
total_normalized_times_nested_syl = total_normalized_times_nested_syl_unsorted[sp]
total_normalized_times_nested_lin = total_normalized_times_nested_lin_unsorted[sp]
total_normalized_times_root = total_normalized_times_root_unsorted[sp]
total_normalized_stds_nested_syl = total_normalized_stds_nested_syl_unsorted[sp]
total_normalized_stds_nested_lin = total_normalized_stds_nested_lin_unsorted[sp]
total_normalized_stds_root = total_normalized_stds_root_unsorted[sp]

#
## Plotting arguments
#

colors_nested = Dict(D => CUSTOM_COLORS[5] for D in bonddims)
colors_root = Dict(D => CUSTOM_COLORS[3] for D in bonddims)
markers = Dict(
    2 => :dtriangle, 3 => :cross, 4 => :rect,
    5 => :diamond, 6 => :circle, 7 => :star5
)
linewidth = 1.2
markersize = 7
linestyle_nested = :dot
linestyle_root = :dash
xticks = 10:10:120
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
lowerbound_syl_total = 0.02
lowerbound_lin_total = 0.02
xticks_total = [100, 1000, 5000]
xminorticks_total = vcat(10:10:90, 200:100:900, 2000:1000:10000)
yticks_total = [0.1, 1.0]
yminorticks_total = vcat(0.01:0.01:0.09, 0.1:0.1:0.9)

#
## Set up plot
#

with_theme(publication_theme()) do
    # gradient times with sylvester eigh rrule
    fig = Figure(; figure_padding = (2.0, 2.0, 2.0, 2.0))
    ax = Axis(
        fig[1, 1];
        xlabel = L"\chi", ylabel = L"t_\text{linsolve} / t_\text{contract}",
        xticks, xminorticksvisible = false,
    )
    ylims!(ax, 0.0, nothing)
    sls_nested, sls_root = [], []
    for D in 2:7
        # fixedpoint
        errorbars!(
            ax, envdims[D][trunc_range], normalized_times_nested_syl[D][trunc_range], normalized_stds_nested_syl[D][trunc_range];
            whiskerwidth, color = colors_nested[D], linewidth,
        )
        sl_nested = scatterlines!(
            ax, envdims[D][trunc_range], normalized_times_nested_syl[D][trunc_range];
            color = colors_nested[D], linewidth, linestyle = linestyle_nested,
            markersize, marker = markers[D], label = L"D=%$D",
        )

        # implicit
        errorbars!(
            ax, envdims[D][trunc_range], normalized_times_root[D][trunc_range], normalized_stds_root[D][trunc_range];
            whiskerwidth, color = colors_root[D], linewidth,
        )
        sl_root = scatterlines!(
            ax, envdims[D][trunc_range], normalized_times_root[D][trunc_range];
            color = colors_root[D], linewidth, linestyle = linestyle_root,
            markersize, marker = markers[D], label = L"D=%$D"
        )
        push!(sls_nested, sl_nested)
        push!(sls_root, sl_root)
    end
    hlines!(ax, 1.0; linestyle = hline_linestyle, color = hline_color, linewidth = hline_linewidth)
    Legend(
        fig[1, 2], [sls_nested, sls_root], fill([L"D=%$D" for D in 2:7], 2), ["fixed-point", "implicit"];
        groupgap = -5, padding = (-2, 0, 0, 17),
    )
    save(joinpath(output_dir, "c4v_ctmrg_normalized_gradient_times_sylvester.pdf"), fig; pt_per_unit = 1)

    # gradient times with linsolve eigh rrule
    fig = Figure(; figure_padding = (2.0, 2.0, 2.0, 2.0))
    ax = Axis(
        fig[1, 1];
        xlabel = L"\chi", ylabel = L"t_\text{linsolve} / t_\text{contract}",
        xticks, xminorticksvisible = false,
    )
    ylims!(ax, 0.0, nothing)
    sls_nested, sls_root = [], []
    for D in 2:7
        # fixedpoint
        errorbars!(
            ax, envdims[D][trunc_range], normalized_times_nested_lin[D][trunc_range], normalized_stds_nested_lin[D][trunc_range];
            whiskerwidth, color = colors_nested[D], linewidth,
        )
        sl_nested = scatterlines!(
            ax, envdims[D][trunc_range], normalized_times_nested_lin[D][trunc_range];
            color = colors_nested[D], linewidth, linestyle = linestyle_nested,
            markersize, marker = markers[D], label = L"D=%$D",
        )

        # implicit
        errorbars!(
            ax, envdims[D][trunc_range], normalized_times_root[D][trunc_range], normalized_stds_root[D][trunc_range];
            whiskerwidth, color = colors_root[D], linewidth,
        )
        sl_root = scatterlines!(
            ax, envdims[D][trunc_range], normalized_times_root[D][trunc_range];
            color = colors_root[D], linewidth, linestyle = linestyle_root,
            markersize, marker = markers[D], label = L"D=%$D"
        )
        push!(sls_nested, sl_nested)
        push!(sls_root, sl_root)
    end
    hlines!(ax, 1.0; linestyle = hline_linestyle, color = hline_color, linewidth = hline_linewidth)
    Legend(
        fig[1, 2], [sls_nested, sls_root], fill([L"D=%$D" for D in 2:7], 2), ["fixed-point", "implicit"];
        groupgap = -5, padding = (-2, 0, 0, 17),
    )
    save(joinpath(output_dir, "c4v_ctmrg_normalized_gradient_times_linsolve.pdf"), fig; pt_per_unit = 1)

    # total sylvester gradient times as a function of D²χ
    fig = Figure(; figure_padding = (2.0, 5.0, 2.0, 2.0))
    ax = Axis(
        fig[1, 1];
        xlabel = L"D^2\chi", ylabel = L"t_\text{linsolve} / t_\text{contract}",
        xscale = log10, xticks = xticks_total, xminorticks = xminorticks_total,
        yscale = log10, yticks = yticks_total, yminorticks = yminorticks_total,
        limits = (nothing, 6000, lowerbound_syl_total, nothing),
    )
    scatterlines!(
        ax, D²χs, total_normalized_times_nested_syl;
        color = colors_nested[2], linewidth = linewidth_total, linestyle = linestyle_total,
        markersize = markersize_total, marker = marker_total, label = "fixed-point",
    )
    band!(
        ax, D²χs,
        clamp.(total_normalized_times_nested_syl .- total_normalized_stds_nested_syl, lowerbound_syl_total, Inf),
        total_normalized_times_nested_syl .+ total_normalized_stds_nested_syl;
        color = colors_nested[2], alpha = alpha_band_total,
    )
    scatterlines!(
        ax, D²χs, total_normalized_times_root;
        color = colors_root[2], linewidth = linewidth_total, linestyle = linestyle_total,
        markersize = markersize_total, marker = marker_total, label = "implicit",
    )
    band!(
        ax, D²χs,
        clamp.(total_normalized_times_root .- total_normalized_stds_root, lowerbound_syl_total, Inf),
        total_normalized_times_root .+ total_normalized_stds_root;
        color = colors_root[2], alpha = alpha_band_total,
    )
    hlines!(ax, 1.0; linestyle = hline_linestyle, color = hline_color, linewidth = hline_linewidth)
    axislegend(ax; position = (0.05, 0.04))
    save(joinpath(output_dir, "c4v_ctmrg_normalized_gradient_times_total_sylvester.pdf"), fig; pt_per_unit = 1)

    # total linsolve gradient times as a function of D²χ
    fig = Figure(; figure_padding = (2.0, 5.0, 2.0, 3.0))
    ax = Axis(
        fig[1, 1];
        xlabel = L"D^2\chi", ylabel = L"t_\text{linsolve} / t_\text{contract}",
        xscale = log10, xticks = xticks_total, xminorticks = xminorticks_total,
        yscale = log10, yticks = yticks_total, yminorticks = yminorticks_total,
        limits = (nothing, 6000, lowerbound_lin_total, nothing),
    )
    scatterlines!(
        ax, D²χs, total_normalized_times_nested_lin;
        color = colors_nested[2], linewidth = linewidth_total, linestyle = linestyle_total,
        markersize = markersize_total, marker = marker_total, label = "fixed-point",
    )
    band!(
        ax, D²χs,
        clamp.(total_normalized_times_nested_lin .- total_normalized_stds_nested_lin, lowerbound_lin_total, Inf),
        total_normalized_times_nested_lin .+ total_normalized_stds_nested_lin;
        color = colors_nested[2], alpha = alpha_band_total,
    )
    scatterlines!(
        ax, D²χs, total_normalized_times_root;
        color = colors_root[2], linewidth = linewidth_total, linestyle = linestyle_total,
        markersize = markersize_total, marker = marker_total, label = "implicit",
    )
    band!(
        ax, D²χs,
        clamp.(total_normalized_times_root .- total_normalized_stds_root, lowerbound_lin_total, Inf),
        total_normalized_times_root .+ total_normalized_stds_root;
        color = colors_root[2], alpha = alpha_band_total,
    )
    hlines!(ax, 1.0; linestyle = hline_linestyle, color = hline_color, linewidth = hline_linewidth)
    axislegend(ax; position = (0.05, 0.04))
    save(joinpath(output_dir, "c4v_ctmrg_normalized_gradient_times_total_linsolve.pdf"), fig; pt_per_unit = 1)
end
