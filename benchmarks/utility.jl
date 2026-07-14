using Colors
using CairoMakie

const REVTEX_PRA_FULL_PTWIDTH = 510.0
const REVTEX_PRA_SINGLE_COL_PTWIDTH = 246.0
const INV_GOLDEN_RATIO = 2 / (1 + sqrt(5))

const WONG_COLORS = [
    colorant"#E69F00",
    colorant"#56B4E9",
    colorant"#009E73",
    colorant"#F0E442",
    colorant"#0072B2",
    colorant"#D55E00",
    colorant"#CC79A7",
]

const CUSTOM_COLORS = [
    colorant"#F9B12D",
    colorant"#C19F13",
    colorant"#72B972",
    colorant"#0A9B8E",
    colorant"#8D88CE",
    colorant"#DA5591",
]

"""
    publication_theme(;
        textwidth = REVTEX_PRA_FULL_PTWIDTH,
        singlewidth = REVTEX_PRA_SINGLE_COL_PTWIDTH,
        single_column = true,
        subplot_height_to_width_ratio = INV_GOLDEN_RATIO,
        nrows = 1, ncols = 1,
        font = "TeX Computer Modern",
        fsmain = 10, fssmall = 8,
    )

Custom Makie theme for publications defaulting to a Physical Review-style RevTeX layout.
This was inspired by TuePlots.jl and MakiePublications.jl.
"""
function publication_theme(;
        textwidth = REVTEX_PRA_FULL_PTWIDTH,
        singlewidth = REVTEX_PRA_SINGLE_COL_PTWIDTH,
        single_column = true,
        subplot_height_to_width_ratio = INV_GOLDEN_RATIO,
        add_label_space = false,
        nrows = 1, ncols = 1,
        font = "TeX Computer Modern",
        fsmain = 10, fssmall = 8,
    )
    width = single_column ? singlewidth : textwidth
    height = subplot_height_to_width_ratio * width * nrows / ncols
    add_label_space && (height += nrows * 15.0)

    theme = Theme(
        size = (width, height),
        figure_padding = 2.0, colgap = 8, rowgap = 8,
        font = font, fontsize = fsmain,
        Axis = (;
            titlefont = font,
            subtitlefont = font,
            xlabelfont = font,
            ylabelfont = font,
            xticklabelfont = font,
            yticklabelfont = font,
            titlesize = fsmain,
            subtitlesize = fsmain,
            xticklabelsize = fssmall,
            yticklabelsize = fssmall,
            xlabelsize = fsmain,
            ylabelsize = fsmain,
            spinewidth = 1.1,
            xgridvisible = false,
            ygridvisible = false,
            xtickalign = 1,
            ytickalign = 1,
            xticksize = 5,
            yticksize = 5,
            xtickwidth = 0.8,
            ytickwidth = 0.8,
            xticksmirrored = true,
            yticksmirrored = true,
            xminorticksvisible = true,
            yminorticksvisible = true,
            xminortickalign = 1,
            yminortickalign = 1,
            xminorticks = IntervalsBetween(5),
            yminorticks = IntervalsBetween(5),
            xminorticksize = 3,
            yminorticksize = 3,
            xminortickwidth = 0.75,
            yminortickwidth = 0.75,
            xlabelpadding = -2,
            ylabelpadding = 2,
        ),
        Axis3 = (;
            titlefont = font,
            xlabelfont = font,
            ylabelfont = font,
            zlabelfont = font,
            xticklabelfont = font,
            yticklabelfont = font,
            zticklabelfont = font,
            titlesize = fsmain,
            subtitlesize = fsmain,
            xticklabelsize = fssmall,
            yticklabelsize = fssmall,
            zticklabelsize = fssmall,
            xlabelsize = fsmain,
            ylabelsize = fsmain,
            zlabelsize = fsmain,
        ),
        Legend = (;
            titlefont = font,
            titlesize = fssmall,
            titlegap = -5,
            labelfont = font,
            labelsize = fssmall,
            nbanks = 1,
            framecolor = (:grey, 0.5),
            framevisible = false,
            padding = (2, 2, 2, 2),
            margin = (0, 0, 0, 0),
            rowgap = -10,
            colgap = 4,
            groupgap = 0,
        ),
        Colorbar = (;
            labelfont = font,
            ticklabelfont = font,
            labelsize = fsmain,
            ticklabelsize = fssmall,
            spinewidth = 1.1,
            tickalign = 1,
            ticksize = 5,
            minorticksize = 3,
            minortickalign = 1,
            ticklabelpad = 2,
            size = 8,
            tickwidth = 0.8,
            minortickwidth = 0.75,
            minorticksvisible = true,
            labelpadding = 2,
        ),
        Label = (;
            font = font,
            fontsize = fssmall,
        ),
        Lines = (;
            linewidth = 1.5,
        ),
        Scatter = (;
            markersize = 7,
            # strokewidth = 1.0, # should be compatible with hollow markers but somehow fucks up errorbars (draws a black outline)
        ),
    )

    return theme
end

function division_error_propagate(vals1, vals2, stds1, stds2)
    return map(zip(vals1, vals2, stds1, stds2)) do (x1, x2, σ1, σ2)
        x1 / x2 * sqrt((σ1 / x1)^2 + (σ2 / x2)^2)
    end
end
