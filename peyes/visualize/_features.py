import warnings
from typing import Union, Sequence

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

import peyes
import peyes._utils.constants as cnst
import peyes._utils.visualization_utils as vis_utils
from peyes._DataModels.Event import EventSequenceType
from peyes._DataModels.EventLabelEnum import EventLabelEnum

from peyes import summarize_events


def _sequence_color(colors: dict, raw_colors: dict, seq_name, index: int):
    """
    Resolves the colour for one event sequence. Falls back to a qualitative palette rather than indexing
    the label colormap by position, which silently returned event-label colours and ran out at six.
    """
    if raw_colors:
        for key in (seq_name, str(seq_name).strip().lower(), str(seq_name).strip().upper()):
            if key in raw_colors:
                val = raw_colors[key]
                return vis_utils.to_rgb(val) if isinstance(val, str) else vis_utils.to_rgb(tuple(val))
    if isinstance(seq_name, str):
        for key in (seq_name, seq_name.strip().lower(), seq_name.strip().upper()):
            color = colors.get(key)
            if color:
                return color
    palette = vis_utils._DISCRETE_COLORMAP
    return vis_utils.to_rgb(palette[index % len(palette)])


def feature_comparison(
        features: Union[str, Sequence[str]],
        *event_sequences: EventSequenceType,
        **kwargs
) -> go.Figure:
    """
    Creates a Ridge Plot comparing the distribution of features across multiple event sequences.
    Each feature is shown in a separate subplot.

    :param features: name(s) of the feature(s) to compare.
    :param event_sequences: array-like of Event objects

    :keyword include_outliers: bool; whether to include outliers in the plot (default is False)
    :keyword labels: array-like of str; labels for each event sequence (default is 1, 2, ...)
    :keyword colors: dict; color map for each label (default is the colormap from `utils.visualization_utils.py`)
    :keyword opacity: float; opacity of the violins (default is 0.75)
    :keyword line_width: float; width of the violin lines (default is 2)
    :keyword show_box: bool; whether to show the box plot (default is True)
    :keyword title: str; title for the plot (default is "Feature Comparison")

    :return: the plotly figure
    """
    include_outliers = kwargs.get("include_outliers", False)
    labels = kwargs.get("labels", list(range(len(event_sequences))))
    raw_colors = kwargs.get("colors", None)
    colors = vis_utils.get_label_colormap(raw_colors)
    line_width = kwargs.get("line_width", 2)
    if isinstance(features, str):
        features = [features]
    fig, nrows, ncols = vis_utils.make_empty_figure(
        list(map(lambda feat: feat.strip().replace("_", " ").title(), features)), sharex=False, sharey=True
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, (seq_name, ev_seq) in enumerate(zip(labels, event_sequences)):
            summary_df = summarize_events(ev_seq)
            if not include_outliers:
                summary_df = summary_df[~summary_df["is_outlier"]]
            for j, feat in enumerate(features):
                color = _sequence_color(colors, raw_colors, seq_name, i)
                color = f"rgb{color}"
                r, c = (j, 0) if ncols == 1 else divmod(j, ncols)
                if feat.lower().strip() == peyes.constants.COUNT_STR:
                    num_events = summary_df.shape[0]
                    fig.add_trace(
                        row=r+1, col=c+1, trace=go.Bar(
                            x=[num_events], y=[seq_name], name=seq_name, legendgroup=seq_name,
                            marker=dict(color=color), showlegend=j == 0, orientation='h',
                        )
                    )
                else:
                    fig.add_trace(
                        row=r + 1, col=c + 1, trace=go.Violin(
                            x=summary_df[feat].dropna().values,
                            name=seq_name, legendgroup=seq_name, scalegroup=feat,
                            line=dict(color=color, width=line_width),
                            opacity=kwargs.get("opacity", 0.75),
                            box_visible=kwargs.get("show_box", True), points=False,
                            orientation='h', spanmode='hard', side='positive',
                            showlegend=j == 0,
                        )
                    )
        fig.update_layout(
            title=kwargs.get("title", "Feature Comparison"),
        )
    return fig


def main_sequence(
        saccades: EventSequenceType,
        y_feature: str = cnst.DURATION_STR,
        include_outliers: bool = True,
) -> (go.Figure, pd.DataFrame):
    """
    Creates a saccades "Main Sequence" plot, showing the relationship between saccade amplitude and either duration or
    peak velocity.

    :param saccades: array-like of saccade Event objects
    :param y_feature: str; the feature to plot on the y-axis. Must be either "duration" or "peak_velocity"
    :param include_outliers: bool; whether to include outliers in the plot (default is True)

    :return:
        - fig: go.Figure; the figure object
        - stat_results: pd.DataFrame; statistics of the inlier (and outlier) trendline(s)
    """
    saccades = [s for s in saccades if s.label == EventLabelEnum.SACCADE]
    if y_feature.lower() == cnst.DURATION_STR.lower():
        params = dict(
            title="Main Sequence: Duration vs. Amplitude",
            trendline_log_x=False, x_feature_units="DVA", y_feature_units="ms",
        )
    elif y_feature.lower() == cnst.PEAK_VELOCITY_STR.lower():
        params = dict(
            title="Main Sequence: Peak Velocity vs. Amplitude",
            trendline_log_x=True, x_feature_units="DVA", y_feature_units="DVA/s",
        )
    else:
        raise KeyError(f"Invalid `y_feature` argument: {y_feature}. Must be `{cnst.DURATION_STR}` or `{cnst.PEAK_VELOCITY_STR}`.")
    fig, stat_results = feature_relationship(
        events=saccades, include_outliers=include_outliers, trendline="trace" if include_outliers else "overall",
        x_feature="amplitude", y_feature=y_feature.lower(),
        marginal_x='box', marginal_y='box', **params
    )
    return fig, stat_results


def feature_relationship(
        events: EventSequenceType, x_feature: str, y_feature: str, title: str = None, **kwargs
) -> (go.Figure, pd.DataFrame):
    """
    Creates a scatter plot of the two features of the provided events, with optional trendline(s).

    :param events: array-like of Event objects
    :param x_feature: str; name of the feature to plot on the x-axis
    :param y_feature: str; name of the feature to plot on the y-axis
    :param title: str; title of the plot. if None, the default title is "`y_feature` vs. `x_feature`"

    :keyword include_outliers: bool; whether to include outliers in the plot (default is True)
    :keyword log_x: bool; whether to use a log scale on the x-axis (default is False)
    :keyword log_y: bool; whether to use a log scale on the y-axis (default is False)
    :keyword marginal_x: str: None, 'rug', 'box', 'violin', 'histogram'; type of marginal plot for the x-axis (default is "box")
    :keyword marginal_y: str: None, 'rug', 'box', 'violin', 'histogram'; type of marginal plot for the y-axis (default is "box")
    :keyword trendline: str: None, 'trace', 'overall'; type of trendline to add to the plot (default is None)
        if None - no trendline is added
        if 'trace' - a trendline is added for each trace
        if 'overall' - a single trendline is added for all traces
    :keyword trendline_color: str; color of the overall trendline (default is 'black'). has no effect if trendline is not 'overall'
    :keyword trendline_log_x: bool; whether to use a log scale on the x-axis of the trendline (default is False)
    :keyword trendline_log_y: bool; whether to use a log scale on the y-axis of the trendline (default is False)
    :keyword x_feature_units: str; units of the x-axis feature (default is "")
    :keyword y_feature_units: str; units of the y-axis feature (default is "")

    :return:
        - fig: go.Figure; the figure object
        - stat_results: pd.DataFrame; statistics of the trendline(s) (if any)
    """
    summary_df = summarize_events(events)
    if x_feature not in summary_df.columns:
        raise KeyError(f"Feature '{x_feature}' not found in the summary DataFrame.")
    if y_feature not in summary_df.columns:
        raise KeyError(f"Feature '{y_feature}' not found in the summary DataFrame.")
    if not kwargs.get("include_outliers", True):
        summary_df = summary_df[~summary_df["is_outlier"]]
    summary_df[cnst.LABEL_STR] = summary_df[cnst.LABEL_STR].map(
        lambda l: EventLabelEnum(l).name.replace("_", " ").title()
    )
    trendline = kwargs.get("trendline", None)
    if trendline is not None:
        if kwargs.get("trendline_log_x", False) and (summary_df[x_feature].dropna() <= 0).any():
            raise ValueError(f"Cannot fit a log-x trendline when `{x_feature}` contains non-positive values")
        if kwargs.get("trendline_log_y", False) and (summary_df[y_feature].dropna() <= 0).any():
            raise ValueError(f"Cannot fit a log-y trendline when `{y_feature}` contains non-positive values")
    if trendline is None:
        trendline_options = dict()
    elif trendline == "trace":
        trendline_options = dict(
            trendline="ols", trendline_scope="trace", trendline_options=dict(
                log_x=kwargs.get("trendline_log_x", False), log_y=kwargs.get("trendline_log_y", False),
            ))
    elif trendline == "overall":
        trendline_options = dict(
            trendline="ols", trendline_scope="overall", trendline_color_override=kwargs.get("trendline_color", 'black'),
            trendline_options=dict(
                log_x=kwargs.get("trendline_log_x", False), log_y=kwargs.get("trendline_log_y", False),
            ))
    else:
        raise ValueError(f"Invalid `trendline` argument: {trendline}")
    marg_x, marg_y = kwargs.get("marginal_x", "box"), kwargs.get("marginal_y", "box")
    fig = px.scatter(
        summary_df, x=x_feature, y=y_feature,
        color=cnst.LABEL_STR, symbol="is_outlier", symbol_map={True: "x", False: "circle"},
        # TODO: use color_discrete_map argument to set default event colors
        log_x=kwargs.get("log_x", False), marginal_x=marg_x, log_y=kwargs.get("log_y", False), marginal_y=marg_y,
        **trendline_options
    )
    stat_results = px.get_trendline_results(fig)

    # remove trendlines from marginal subplots (see https://stackoverflow.com/q/78746094/8543025):
    fig.update_traces(visible=False, selector=dict(name='Overall Trendline'))
    fig.update_traces(visible=True, showlegend=True, selector=dict(name='Overall Trendline', xaxis='x'))

    # update titles
    x_feature_title = x_feature.replace("_", " ").title()
    y_feature_title = y_feature.replace("_", " ").title()
    x_feature_units, y_feature_units = kwargs.get("x_feature_units", ""), kwargs.get("y_feature_units", "")
    fig.update_layout(
        title=title or f"{y_feature_title} vs. {x_feature_title}",
        xaxis_title=f"{x_feature_title} ({x_feature_units})" if x_feature_units else x_feature_title,
        yaxis_title=f"{y_feature_title} ({y_feature_units})" if y_feature_units else y_feature_title,
        legend=dict(xanchor='right', x=1),
    )
    return fig, stat_results
