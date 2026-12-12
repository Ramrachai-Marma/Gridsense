"""GridSense Streamlit dashboard (spec Section 16).

It calls the GridSense API only, never the database. The API base URL (and optional key)
come from Streamlit secrets on Streamlit Community Cloud, else from the GRIDSENSE_API_URL /
GRIDSENSE_API_KEY environment variables (default http://localhost:8000)::

    uv run streamlit run dashboard/app.py        # or: make dashboard

The API runs on a free Render instance that sleeps when idle: while it wakes up (up to a
minute) the dashboard shows a notice and retries instead of failing (Step 7.5).
"""

from __future__ import annotations

import base64
import contextlib
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

TZ = ZoneInfo("Europe/Berlin")
API_TIMEOUT_S = 15.0
WAKE_TIMEOUT_S = 90.0  # Render free instances need up to ~1 minute to start
WAKE_RETRY_S = 5.0
COLD_STATUSES = {502, 503, 504}  # what the hosting platform answers while the API boots
WINDOW_HOURS = 4  # "cheapest 4-hour window" on the Tomorrow page
ATTRIBUTION = (
    "Data: Bundesnetzagentur | SMARD.de · energy-charts.info (Fraunhofer ISE) · "
    "Open-Meteo.com (CC BY 4.0). Forecasts are estimates, not trading advice."
)
HOSTING_NOTE = "Hosted on free tiers (Streamlit Community Cloud, Render, Neon)"
DEVELOPER = "Ramrachai Marma"
TAGLINE = "Day-ahead electricity price and renewable-share forecasting for Germany"
ASSETS = Path(__file__).resolve().parent
WAKING = "Waking up the API, this can take up to a minute…"
FORECAST_TITLE = "Day-ahead electricity forecast"
FORECAST_INTRO = (
    "Forecasts tomorrow's electricity price and renewable share in Germany, so you can see the "
    "cheapest and greenest hours to use power before the market sets the prices."
)
HOW_IT_WORKS = """\
- **Every morning:** collects weather and grid forecasts, and a machine-learning model predicts
  every 15 minutes of tomorrow, before the 12:00 day-ahead auction.
- **Every afternoon:** the real auction prices arrive, and the forecast is scored against them.
- **Every evening:** the system checks its own accuracy and data, and retrains itself if it
  gets worse.
- **How to read the charts:** the line is the most likely value (P50); the shaded band is where
  the real value should fall 8 times out of 10 (P10–P90).
"""
PRODUCTION_LOG = "https://github.com/Ramrachai-Marma/Gridsense#production-log"
FEATURE_LABELS = {
    "slot_of_day": "Time of day (15-min slot)", "hour_local": "Hour of day",
    "quarter": "Quarter of the hour", "dow": "Day of week", "is_weekend": "Weekend",
    "month": "Month", "is_holiday_de": "Public holiday", "is_bridge_day": "Bridge day",
    "price_lag_1d": "Price, same slot yesterday", "price_lag_7d": "Price, same slot last week",
    "price_mean_7d_slot": "Price, 7-day average of the slot",
    "price_mean_1d": "Yesterday's average price", "price_std_1d": "Yesterday's price volatility",
    "price_min_1d": "Yesterday's lowest price", "price_max_1d": "Yesterday's highest price",
    "is_upsampled_history": "Hourly price history (before Oct 2025)",
    "wind_fc_mw": "Wind power forecast (grid operators)",
    "solar_fc_mw": "Solar power forecast (grid operators)",
    "load_fc_mw": "Electricity demand forecast (grid operators)",
    "residual_load_fc": "Residual load forecast",
    "ren_share_fc_provider": "Provider renewable share",
    "wind_speed_100m_fc": "Wind speed at 100 m (weather forecast)",
    "radiation_fc": "Solar radiation (weather forecast)",
    "temp_fc": "Temperature (weather forecast)", "cloud_fc": "Cloud cover (weather forecast)",
    "wind_fc_change_1d": "Wind forecast vs. yesterday's actual",
}  # fmt: skip
CHART_CONFIG = {"scrollZoom": False, "displaylogo": False, "displayModeBar": False}
BLUE, BLUE_BAND, GREEN, GREEN_BAND, HIGHLIGHT = (
    "#1f6feb", "rgba(31,111,235,0.16)", "#2da44e", "rgba(45,164,78,0.16)", "rgba(250,204,21,0.28)"
)  # fmt: skip
GRID_LINE, INK = "#edf1f7", "#0f1f3d"


class ApiError(Exception):
    """The API answered with an error (or could not be reached)."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"{status}: {detail}")
        self.status = status
        self.detail = detail


@dataclass
class Api:
    """Thin client for the GridSense API."""

    base_url: str
    api_key: str = ""
    transport: httpx.BaseTransport | None = None
    wake_timeout_s: float = WAKE_TIMEOUT_S
    retry_s: float = WAKE_RETRY_S
    on_wait: Callable[[float], None] | None = None  # called with seconds waited so far
    on_ready: Callable[[], None] | None = None  # called once the API answers after a wait

    def _client(self) -> httpx.Client:
        headers = {"X-API-Key": self.api_key} if self.api_key else {}
        return httpx.Client(base_url=self.base_url.rstrip("/") + "/api/v1", headers=headers,
                            timeout=API_TIMEOUT_S, transport=self.transport)  # fmt: skip

    @staticmethod
    def _cold(r: httpx.Response) -> bool:
        """A platform 'starting up' answer, not one of the API's own JSON errors."""
        if r.status_code not in COLD_STATUSES:
            return False
        try:
            body = r.json()
        except ValueError:
            return True
        return not (isinstance(body, dict) and ("detail" in body or "status" in body))

    def _send(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        """Request; while the API is asleep, wait and retry (up to ``wake_timeout_s``)."""
        start = time.monotonic()
        waited = False
        while True:
            error: Exception | None = None
            try:
                with self._client() as client:
                    r = client.request(method, path, **kwargs)
                if not self._cold(r):
                    if waited and self.on_ready:
                        self.on_ready()
                    return r
            except (httpx.ConnectError, httpx.TimeoutException, httpx.RemoteProtocolError) as err:
                error = err
            elapsed = time.monotonic() - start
            if elapsed + self.retry_s > self.wake_timeout_s:
                why = error or "the platform says the service is starting"
                raise ApiError(0, f"API not reachable at {self.base_url} after "
                                  f"{elapsed:.0f} s ({why})")  # fmt: skip
            waited = True
            if self.on_wait:
                self.on_wait(elapsed)
            time.sleep(self.retry_s)

    def _call(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            r = self._send(method, path, **kwargs)
        except httpx.HTTPError as err:
            raise ApiError(0, f"API not reachable at {self.base_url} ({err})") from err
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            raise ApiError(r.status_code, detail if isinstance(detail, str) else str(detail))
        return r.json()

    def health(self) -> dict[str, Any]:
        return dict(self._call("GET", "/health"))

    def forecast(self, day: date, target: str) -> dict[str, Any]:
        return dict(self._call("GET", "/forecast", params={"date": day.isoformat(),
                                                           "target": target}))  # fmt: skip

    def recommend(self, request: dict[str, Any]) -> dict[str, Any]:
        return dict(self._call("POST", "/recommend", json=request))

    def metrics(self, days: int, target: str, source: str) -> dict[str, Any]:
        params = {"days": days, "target": target, "source": source}
        return dict(self._call("GET", "/metrics/daily", params=params))

    def model(self, target: str) -> dict[str, Any]:
        return dict(self._call("GET", "/model", params={"target": target}))


def setting(name: str, default: str = "") -> str:
    """Streamlit secret (Community Cloud) or environment variable (local, Docker)."""
    try:
        value = st.secrets.get(name)
    except Exception:  # noqa: BLE001 - no secrets file outside Streamlit Cloud
        value = None
    return str(value or os.environ.get(name) or default)


def api() -> Api:
    """Client configured from secrets/env, with a wake-up notice for a sleeping API."""
    notice = st.empty()
    return Api(
        setting("GRIDSENSE_API_URL", "http://localhost:8000"),
        setting("GRIDSENSE_API_KEY"),
        on_wait=lambda s: notice.info(f"{WAKING} ({s:.0f} s)", icon=":material/hourglass_top:"),
        on_ready=notice.empty,
    )


# ---------------------------------------------------------------------------------- helpers


def slots_frame(forecast: dict[str, Any]) -> pd.DataFrame:
    """Forecast slots as a frame indexed by local start time."""
    df = pd.DataFrame(forecast["slots"])
    if df.empty:
        return pd.DataFrame(columns=["p10", "p50", "p90"])
    df["start"] = pd.to_datetime(df["start"], utc=True).dt.tz_convert(TZ)
    return df.set_index("start")[["p10", "p50", "p90"]].astype(float)


def day_window(day: date) -> tuple[datetime, datetime]:
    """Local start and end of a delivery day (DST aware)."""
    start = datetime.combine(day, datetime.min.time(), tzinfo=TZ)
    return start, datetime.combine(day + timedelta(days=1), datetime.min.time(), tzinfo=TZ)


def cheapest_window_request(day: date) -> dict[str, Any]:
    """A 1 kW load of WINDOW_HOURS hours inside ``day``: the optimizer finds the cheapest block."""
    start, end = day_window(day)
    return {"energy_kwh": float(WINDOW_HOURS), "power_kw": 1.0,
            "earliest_start": start.isoformat(), "latest_end": end.isoformat(),
            "weight_cost": 1.0, "risk_mode": "p50"}  # fmt: skip


def fmt_time(value: str | datetime) -> str:
    """'14:30' style local time."""
    ts = pd.Timestamp(value).tz_convert(TZ)
    return f"{ts:%H:%M}"


def band_figure(
    df: pd.DataFrame, title: str, unit: str, line: str, band: str,
    window: tuple[str, str] | None = None,
) -> go.Figure:  # fmt: skip
    """P50 line with a P10-P90 band, optionally a highlighted window."""
    fig = go.Figure()
    x = df.index
    fig.add_trace(go.Scatter(x=x, y=df["p90"], mode="lines", line={"width": 0},
                             hoverinfo="skip", showlegend=False))  # fmt: skip
    fig.add_trace(go.Scatter(x=x, y=df["p10"], mode="lines", line={"width": 0}, fill="tonexty",
                             fillcolor=band, name="80 % range (P10–P90)",
                             hoverinfo="skip"))  # fmt: skip
    fig.add_trace(go.Scatter(
        x=x, y=df["p50"], mode="lines", line={"color": line, "width": 2.5, "shape": "hv"},
        name="Forecast (P50)", customdata=df[["p10", "p90"]].to_numpy(),
        hovertemplate="%{x|%H:%M}  P50 %{y:.1f}<br>P10 %{customdata[0]:.1f} · "
        "P90 %{customdata[1]:.1f}<extra></extra>",
    ))  # fmt: skip
    if window is not None:
        fig.add_vrect(x0=window[0], x1=window[1], fillcolor=HIGHLIGHT, line_width=0,
                      annotation_text=f"<b>Cheapest window</b><br>{fmt_time(window[0])} – "
                      f"{fmt_time(window[1])}", annotation_position="top left",
                      annotation_align="left", annotation_font={"size": 11, "color": "#6b4e00"},
                      annotation_bgcolor="rgba(255,240,179,0.9)")  # fmt: skip
    fig.update_layout(title=title, height=340, yaxis_title=unit, hovermode="x unified")
    fig.update_xaxes(tickformat="%H:%M", dtick=3 * 3600 * 1000)
    return fig


def inject_style() -> None:
    """Cards, banner and sidebar styling (style.css); the banner picture is inlined."""
    css_file, hero_file = ASSETS / "style.css", ASSETS / "hero.svg"
    css = css_file.read_text(encoding="utf-8") if css_file.exists() else ""
    if hero_file.exists():
        picture = base64.b64encode(hero_file.read_bytes()).decode("ascii")
        css += (
            f'[data-testid="stMain"]{{background-image:url("data:image/svg+xml;base64,{picture}")}}'
        )
    st.html(f"<style>{css}</style>")


def hero(title: str, intro: str) -> Any:
    """Banner with the page title and one plain sentence; returns a slot for a sub-line."""
    with st.container(key="hero"):
        st.title(title)
        st.markdown(intro)
        return st.empty()


def footer() -> None:
    """Data attribution, hosting and developer credit (shown on every page)."""
    st.divider()
    st.caption(ATTRIBUTION)
    st.caption(f"{HOSTING_NOTE} · Developed by **{DEVELOPER}**")


def sidebar_brand() -> None:
    """Logo above the navigation; an About note and the developer credit below it."""
    logo, icon = ASSETS / "logo.svg", ASSETS / "icon.svg"
    if logo.exists():
        st.logo(str(logo), size="large", icon_image=str(icon) if icon.exists() else None)
    with st.sidebar:
        st.markdown(":material/info: **About**")
        st.caption(TAGLINE)
        st.divider()
        st.caption(f"Developed by **{DEVELOPER}**")


def show_error(err: ApiError) -> None:
    if err.status == 404:
        st.info(err.detail)
    else:
        st.error(err.detail)


# ------------------------------------------------------------------------------------ pages


def short_version(model_version: str) -> str:
    """'gridsense-price:3' -> 'v3' (anything else unchanged)."""
    _, sep, number = model_version.rpartition(":")
    return f"v{number}" if sep and number.isdigit() else model_version


def neutral_metric(col: Any, label: str, value: str, note: str | None = None,
                   help: str | None = None, icon: str | None = None, color: str = "off",
                   chart: list[float] | None = None) -> None:  # fmt: skip
    """KPI card: sub-line without an up/down arrow (these are not changes), optional icon and
    sparkline in one of the theme's named colours."""
    col.metric(label, value, note, delta_color=color, delta_arrow="off", help=help, border=True,
               icon=icon, chart_data=chart, chart_type="area")  # fmt: skip


def show_chart(fig: go.Figure, key: str, icon: str = "show_chart") -> None:
    """Plotly chart in a white card with its title as a heading; no scroll/drag zoom (a page
    scroll must not zoom the chart)."""
    title = fig.layout.title.text
    fig.update_layout(
        title=None, dragmode=False, margin={"l": 10, "r": 10, "t": 30, "b": 10},
        plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", font={"color": "#3d4b66"},
        legend={"orientation": "h", "y": 1.02, "x": 1, "xanchor": "right", "yanchor": "bottom"},
    )  # fmt: skip
    fig.update_xaxes(gridcolor=GRID_LINE, linecolor=GRID_LINE)
    fig.update_yaxes(gridcolor=GRID_LINE, zerolinecolor=GRID_LINE)
    with st.container(key=f"card-{key}"):
        if title:
            st.markdown(f":material/{icon}: **{title}**")
        st.plotly_chart(fig, width="stretch", config=CHART_CONFIG)


def tomorrow_page(client: Api | None = None) -> None:
    """Page 1: day-ahead price and renewable share, cheapest 4-hour window, model version."""
    client = client or api()
    subtitle = hero(FORECAST_TITLE, FORECAST_INTRO)
    default = datetime.now(TZ).date() + timedelta(days=1)
    pick, about = st.columns([1, 3], vertical_alignment="bottom")
    with pick.container(key="day-picker"):
        day = st.date_input("Delivery day", value=default, format="YYYY-MM-DD",
                            help="The day the electricity is delivered. Its prices are set by "
                            "the day-ahead auction at 12:00 on the day before.")  # fmt: skip
    with about.expander("How it works"):
        st.markdown(HOW_IT_WORKS)
    try:
        price = client.forecast(day, "price")
    except ApiError as err:
        show_error(err)
        footer()
        return
    prices = slots_frame(price)
    window: tuple[str, str] | None = None
    cheapest: dict[str, Any] | None = None
    try:
        cheapest = client.recommend(cheapest_window_request(day))
        window = (cheapest["recommended_start"], cheapest["recommended_end"])
    except ApiError as err:
        st.warning(f"Cheapest window not available: {err.detail}")

    p50 = prices["p50"]
    curve = [round(v, 1) for v in p50.tolist()]
    cols = [c.container(key=f"kpi-{i}") for i, c in enumerate(st.columns(4))]
    neutral_metric(cols[0], "Average price", f"{p50.mean():.1f} €/MWh", "expected (P50)",
                   icon=":material/bolt:", color="blue", chart=curve)  # fmt: skip
    neutral_metric(cols[1], "Lowest 15-min slot", f"{p50.min():.1f} €/MWh",
                   f"at {fmt_time(p50.idxmin())}", icon=":material/south_east:",
                   color="violet", chart=curve)  # fmt: skip
    neutral_metric(cols[2], "Highest 15-min slot", f"{p50.max():.1f} €/MWh",
                   f"at {fmt_time(p50.idxmax())}", icon=":material/north_east:",
                   color="green", chart=curve)  # fmt: skip
    if cheapest is not None and window is not None:
        avg = cheapest["expected_cost_eur"] * 1000 / WINDOW_HOURS  # 1 kW -> EUR/MWh
        below = 1 - avg / p50.mean() if p50.mean() > 0 else None
        note = f"avg {avg:.1f} €/MWh" + (f" (−{below:.0%})" if below else "")
        neutral_metric(cols[3], f"Cheapest {WINDOW_HOURS}-hour window",
                       f"{fmt_time(window[0])}–{fmt_time(window[1])}", note,
                       icon=":material/schedule:", color="gray")  # fmt: skip

    show_chart(band_figure(prices, f"Electricity price · {day:%a %d %b %Y}", price["unit"],
                           BLUE, BLUE_BAND, window), "price")  # fmt: skip
    try:
        share = client.forecast(day, "ren_share")
        fig = band_figure(slots_frame(share), "Renewable share of electricity demand", "%",
                          GREEN, GREEN_BAND, window)  # fmt: skip
        fig.update_yaxes(range=[0, 105])
        show_chart(fig, "share", icon="eco")
        share_version = short_version(share["model_version"])
    except ApiError as err:
        show_error(err)
        share_version = "—"
    issued = pd.Timestamp(price["issue_time"]).tz_convert(TZ)
    subtitle.caption(
        f"Germany/Luxembourg bidding zone · delivery day **{day:%A %d %B %Y}** · "
        f"issued {issued:%a %d %b, %H:%M}, before the 12:00 auction · price model "
        f"{short_version(price['model_version'])} · renewable-share model {share_version}"
    )
    footer()


def default_plan(now: datetime | None = None) -> tuple[datetime, datetime]:
    """Reference window: tonight 18:00 (or the next slot if later) to tomorrow 07:00."""
    now = (now or datetime.now(TZ)).astimezone(TZ)
    evening = now.replace(hour=18, minute=0, second=0, microsecond=0)
    start = max(evening, pd.Timestamp(now).ceil("15min").to_pydatetime())
    end = datetime.combine(now.date() + timedelta(days=1), datetime.min.time(), tzinfo=TZ)
    return start, end.replace(hour=7)


def window_prices(client: Api, start: datetime, end: datetime) -> pd.DataFrame:
    """Stored price forecasts of every delivery day the window touches."""
    frames = []
    day = start.date()
    while day <= end.date():
        with contextlib.suppress(ApiError):
            frames.append(slots_frame(client.forecast(day, "price")))
        day += timedelta(days=1)
    if not frames:
        return pd.DataFrame(columns=["p10", "p50", "p90"])
    df = pd.concat(frames)
    return df[(df.index >= pd.Timestamp(start)) & (df.index < pd.Timestamp(end))]


def plan_page(client: Api | None = None) -> None:
    """Page 2: form for a load request; shows the recommendation, saving and cost range."""
    client = client or api()
    hero("Plan a load", "When should a flexible load run? GridSense searches every start time "
         "in your window and weighs cost against the share of renewable power.")  # fmt: skip
    start0, end0 = default_plan()
    with st.form("plan"):
        c1, c2 = st.columns(2)
        energy = c1.number_input("Energy (kWh)", min_value=0.25, value=44.0, step=1.0)
        power = c2.number_input("Power (kW)", min_value=0.1, value=11.0, step=0.5)
        c3, c4, c5, c6 = st.columns(4)
        d_start = c3.date_input("Earliest start", value=start0.date(), format="YYYY-MM-DD")
        t_start = c4.time_input("at", value=start0.time(), step=900)
        d_end = c5.date_input("Latest end", value=end0.date(), format="YYYY-MM-DD")
        t_end = c6.time_input("at ", value=end0.time(), step=900)
        weight = st.slider("Cost ↔ green", 0.0, 1.0, 0.8, 0.05,
                           help="1 = cheapest only, 0 = greenest only")  # fmt: skip
        risk = st.radio("Plan on", ["p50", "p90"], horizontal=True,
                        format_func=lambda m: {"p50": "expected price (P50)",
                                               "p90": "cautious price (P90)"}[m])  # fmt: skip
        submitted = st.form_submit_button("Find the best time", type="primary")
    if not submitted:
        footer()
        return
    start = datetime.combine(d_start, t_start, tzinfo=TZ)
    end = datetime.combine(d_end, t_end, tzinfo=TZ)
    request = {"energy_kwh": energy, "power_kw": power, "earliest_start": start.isoformat(),
               "latest_end": end.isoformat(), "weight_cost": weight, "risk_mode": risk}  # fmt: skip
    try:
        rec = client.recommend(request)
    except ApiError as err:
        st.error(err.detail)
        footer()
        return
    st.success(f"Start at **{pd.Timestamp(rec['recommended_start']):%a %H:%M}**, finished by "
               f"{pd.Timestamp(rec['recommended_end']):%a %H:%M}")  # fmt: skip
    cols = st.columns(4)
    neutral_metric(cols[0], "Expected cost", f"€{rec['expected_cost_eur']:.2f}",
                   "at the expected price (P50)" if risk == "p50"
                   else "at the cautious price (P90)")  # fmt: skip
    pct = rec["expected_saving_pct"]
    neutral_metric(cols[1], "Saving vs. starting now", f"€{rec['expected_saving_eur']:.2f}",
                   f"{pct:.1f} % cheaper" if pct is not None else None)  # fmt: skip
    cost_range = rec["cost_range_p10_p90_eur"]
    neutral_metric(cols[2], "Cost range P10–P90",
                   f"€{cost_range[0]:.2f} – €{cost_range[1]:.2f}" if cost_range else "—",
                   "80 % of outcomes")  # fmt: skip
    share = rec["mean_renewable_share_pct"]
    neutral_metric(cols[3], "Renewable share", f"{share:.1f} %" if share is not None else "—",
                   "average during the run")  # fmt: skip
    st.caption(f"Cost if started at {start:%a %H:%M}: €{rec['cost_if_start_now_eur']:.2f} · "
               f"{rec['n_slots']} slots of 15 min · {rec['known_price_slots']} of them at "
               f"published prices · model `{rec['model_version']}`")  # fmt: skip
    prices = window_prices(client, start, end)
    if len(prices):
        window = (rec["recommended_start"], rec["recommended_end"])
        fig = band_figure(prices, "Price forecast in your window", "EUR/MWh", BLUE, BLUE_BAND,
                          window)  # fmt: skip
        fig.update_xaxes(tickformat="%a %H:%M")
        fig.layout.shapes[0].update(fillcolor="rgba(26,127,55,0.25)")
        fig.layout.annotations[0].update(text="<b>Recommended</b>", font={"color": "#116329"},
                                         bgcolor="rgba(218,251,225,0.9)")  # fmt: skip
        show_chart(fig, "plan", icon="schedule")
    footer()


def monitor_status(monitor: dict[str, Any], unit: str) -> None:
    """Badge of the live alert rule: rolling 7-day MAE vs. the champion's backtest MAE."""
    state, streak, need = monitor["status"], monitor["streak"], monitor["consecutive_days"]
    rule = (f"7-day MAE above {monitor['alert_ratio']:g} × backtest MAE "
            f"({monitor['backtest_mae'] or float('nan'):.2f} {unit}) on {need} days in a row "
            "raises an alert")  # fmt: skip
    if state == "ok":
        st.success(f"Monitoring: **ok**. {rule}.")
    elif state == "degraded":
        st.warning(f"Monitoring: **degraded** for {streak} day(s) in a row. {rule}.")
    elif state == "alert":
        st.error(f"Monitoring: **ALERT**, degraded for {streak} days in a row. {rule}.")
    else:
        st.info("Monitoring: no data yet (no evaluated days or no backtest MAE).")
    if state in ("degraded", "alert"):
        st.caption("An alert starts an automatic retraining (at most once every 7 days); the new "
                   "model replaces the current one only if it beats it on the same days. Causes "
                   "and fixes of every incident are in the "
                   f"[production log]({PRODUCTION_LOG}).")  # fmt: skip


def performance_page(client: Api | None = None) -> None:
    """Page 3: daily MAE vs. baseline, coverage over time, cumulative simulated saving."""
    client = client or api()
    hero("Model performance", "How accurate the forecasts are. Every evening each delivered day "
         "is scored against the real auction prices and measured renewable share, and compared "
         "with a simple baseline: the same 15-minute slot one week earlier.")  # fmt: skip
    c1, c2, c3 = st.columns([2, 2, 3])
    target = c1.selectbox("Target", ["price", "ren_share"],
                          format_func=lambda t: {"price": "Price",
                                                 "ren_share": "Renewable share"}[t])  # fmt: skip
    source = c2.radio("Data", ["live", "backtest"], horizontal=True,
                      format_func=lambda s: {"live": "Live",
                                             "backtest": "Backtest (180 days)"}[s],
                      help="Live: forecasts made every morning and scored once the real values "
                      "are known. Backtest: the champion replayed over the last 180 days with "
                      "only the data available at each day's cutoff.")  # fmt: skip
    days = c3.slider("Days", 7, 180, 90)
    try:
        data = client.metrics(days, target, source)
        if not data["days"] and source == "live":
            data = client.metrics(days, target, "backtest")
            st.info("No live evaluations stored yet (the daily evaluation flow fills them). "
                    "Showing the champion's walk-forward backtest instead: every day was "
                    "forecast with only the data available at its cutoff.")  # fmt: skip
    except ApiError as err:
        show_error(err)
        footer()
        return
    df = pd.DataFrame(data["days"])
    if df.empty:
        st.info("No metrics yet.")
        footer()
        return
    df["delivery_date"] = pd.to_datetime(df["delivery_date"])
    unit = "EUR/MWh" if target == "price" else "points"
    if data["source"] == "live":
        st.caption(f"Live evaluation since {df['delivery_date'].min():%d %b %Y}. The first days "
                   "include incidents from before go-live, see the "
                   f"[production log]({PRODUCTION_LOG}).")  # fmt: skip
    monitor = data.get("monitoring") if data["source"] == "live" else None
    if monitor:
        monitor_status(monitor, unit)
    cols = st.columns(4)
    neutral_metric(cols[0], f"MAE ({unit})", f"{df['mae'].mean():.2f}", "average absolute error",
                   help="Mean absolute error of the expected value (P50) over the "
                   "shown days.")  # fmt: skip
    neutral_metric(cols[1], f"Baseline MAE ({unit})", f"{df['baseline_mae'].mean():.2f}",
                   "same slot last week")  # fmt: skip
    neutral_metric(cols[2], "Skill", f"{1 - df['mae'].mean() / df['baseline_mae'].mean():.2f}",
                   "1 = perfect · 0 = baseline")  # fmt: skip
    neutral_metric(cols[3], "Coverage P10–P90", f"{df['coverage_p10_p90'].mean():.1%}",
                   "target 80 %")  # fmt: skip

    mae = go.Figure()
    mae.add_trace(go.Scatter(x=df["delivery_date"], y=df["mae"], name="GridSense",
                             line={"color": BLUE, "width": 2}))  # fmt: skip
    mae.add_trace(go.Scatter(x=df["delivery_date"], y=df["baseline_mae"],
                             name="Baseline (same slot last week)",
                             line={"color": "#8c959f", "dash": "dot"}))  # fmt: skip
    if "mae_7d" in df and df["mae_7d"].notna().any():
        mae.add_trace(go.Scatter(x=df["delivery_date"], y=df["mae_7d"], name="GridSense 7-day",
                                 line={"color": "#0a3069", "width": 3}))  # fmt: skip
    if monitor and monitor.get("backtest_mae"):
        limit = monitor["backtest_mae"] * monitor["alert_ratio"]
        mae.add_hline(y=limit, line_dash="dash", line_color="#cf222e",
                      annotation_text=f"alert limit {limit:.1f} "
                                      f"(backtest × {monitor['alert_ratio']:g})")  # fmt: skip
    mae.update_layout(title="Daily MAE", yaxis_title=unit, height=320, hovermode="x unified",
                      margin={"l": 10, "r": 10, "t": 50, "b": 10})  # fmt: skip
    show_chart(mae, "mae", icon="monitoring")

    cov = go.Figure()
    rolling = df["coverage_p10_p90"].rolling(7, min_periods=1).mean()
    cov.add_trace(go.Bar(x=df["delivery_date"], y=df["coverage_p10_p90"], name="daily",
                         marker_color="rgba(31,111,235,0.35)"))  # fmt: skip
    cov.add_trace(go.Scatter(x=df["delivery_date"], y=rolling, name="7-day mean",
                             line={"color": BLUE, "width": 2}))  # fmt: skip
    cov.add_hline(y=0.8, line_dash="dash", line_color="#cf222e", annotation_text="target 80 %")
    cov.update_layout(title="Share of actuals inside P10–P90", yaxis_tickformat=".0%",
                      height=320, hovermode="x unified",
                      margin={"l": 10, "r": 10, "t": 50, "b": 10})  # fmt: skip
    show_chart(cov, "coverage", icon="target")

    if "saving_eur" in df and df["saving_eur"].notna().any():
        saving = df["saving_eur"].fillna(0).cumsum()
        fig = go.Figure(go.Scatter(x=df["delivery_date"], y=saving, fill="tozeroy",
                                   line={"color": GREEN, "width": 2},
                                   fillcolor=GREEN_BAND, name="cumulative saving"))  # fmt: skip
        fig.update_layout(title="Cumulative simulated saving: 44 kWh EV charge each night "
                          "(18:00–07:00) at the recommended time vs. starting at 18:00",
                          yaxis_title="EUR", height=320,
                          margin={"l": 10, "r": 10, "t": 50, "b": 10})  # fmt: skip
        show_chart(fig, "saving", icon="savings")
        st.caption(f"€{saving.iloc[-1]:.2f} over {len(df)} days "
                   f"(€{df['saving_eur'].mean():.2f} per charge)")  # fmt: skip
    source_label = {"live": "live daily evaluations", "backtest": "walk-forward backtest"}
    st.caption(f"Source: {source_label.get(data['source'], data['source'])} · model "
               f"{short_version(df['model_version'].iloc[-1])}")  # fmt: skip
    footer()


def drift_section(drift: dict[str, Any] | None, link: str | None) -> None:
    """Latest Evidently drift check: share of drifted features, empty inputs, report link."""
    if not drift:
        none_yet = "**Last drift report:** none yet (the monitoring flow creates it)."
        st.markdown(f"**Last drift report:** [open]({link})" if link else none_yet)
        return
    cols = st.columns(3)
    neutral_metric(cols[0], "Drifted features", f"{drift['n_drifted']} / {drift['n_columns']}",
                   "live inputs vs. training data")  # fmt: skip
    neutral_metric(cols[1], "Drift share", f"{drift['drift_share']:.0%}",
                   f"retrain at ≥ {drift['threshold']:.0%}")  # fmt: skip
    checked = pd.Timestamp(drift["checked_at"]).tz_convert(TZ)
    neutral_metric(cols[2], "Checked", f"{checked:%Y-%m-%d %H:%M}", "every evening")
    if drift["retrain_suggested"]:
        st.warning("Drift share at or above the threshold: retraining is suggested.")
    if drift.get("empty_columns"):
        st.error("No live values at all for: "
                 + ", ".join(f"`{c}`" for c in drift["empty_columns"]))  # fmt: skip
    if drift.get("unused_columns"):
        st.caption("Not counted (empty in the training data too, the model never used them): "
                   + ", ".join(f"`{c}`" for c in drift["unused_columns"]))  # fmt: skip
    url = drift.get("report_url") or link
    if url:
        st.markdown(f"**[Open the latest drift report]({url})** (Evidently · reference: the "
                    "champion's training window · current: the last 7 forecast days)")  # fmt: skip


STATUS_COLORS = {"success": "#1a7f37", "failed": "#cf222e", "waiting": "#9a6700",
                 "skipped": "#6e7781"}  # fmt: skip


def status_style(status: str) -> str:
    """CSS for a pipeline status cell: coloured, bold text instead of emoji."""
    return f"color: {STATUS_COLORS.get(status, '#6e7781')}; font-weight: 600"


def model_page(client: Api | None = None) -> None:
    """Page 4: champion info, SHAP drivers, drift report, pipeline status, data attribution."""
    client = client or api()
    hero("Model & data", "The models currently in production, what drives their forecasts, and "
         "the health of the daily data pipelines.")  # fmt: skip
    drift_status: dict[str, Any] | None = None
    for target, label in (("price", "Price model"), ("ren_share", "Renewable-share model")):
        st.subheader(label)
        try:
            info = client.model(target)
        except ApiError as err:
            show_error(err)
            continue
        drift_status = drift_status or info.get("drift")
        m = info["backtest_metrics"]
        cols = st.columns(4)
        name, _, _ = info["model_version"].rpartition(":")
        neutral_metric(cols[0], "Model in production", short_version(info["model_version"]),
                       name or None)  # fmt: skip
        neutral_metric(cols[1], "Trained",
                       f"{pd.Timestamp(info['trained_at']).tz_convert(TZ):%Y-%m-%d}",
                       "retrained weekly")  # fmt: skip
        neutral_metric(cols[2], "Backtest MAE", f"{m.get('mae', float('nan')):.2f}",
                       "180-day walk-forward")  # fmt: skip
        coverage = m.get("coverage_p10_p90", float("nan"))
        neutral_metric(cols[3], "Coverage P10–P90", f"{coverage:.1%}",
                       "target 80 %")  # fmt: skip
        drivers = pd.DataFrame(info["top_drivers"])
        if len(drivers):
            drivers = drivers.iloc[::-1]
            labels = [FEATURE_LABELS.get(f, f) for f in drivers["feature"]]
            fig = go.Figure(go.Bar(x=drivers["mean_abs_shap"], y=labels, orientation="h",
                                   marker_color=BLUE, customdata=drivers["feature"],
                                   hovertemplate="%{y}<br>`%{customdata}`: %{x:.2f}"
                                   "<extra></extra>"))  # fmt: skip
            fig.update_layout(title="What drives the forecast (top 10 inputs, mean |SHAP|)",
                              height=360, xaxis_title="average impact on the forecast",
                              margin={"l": 10, "r": 10, "t": 50, "b": 10})  # fmt: skip
            show_chart(fig, f"shap-{target}", icon="insights")
        with st.expander(f"Details: {len(info['features'])} features, lineage"):
            st.write(
                f"Training data {info['train_window'][0]} to {info['train_window'][1]}; "
                f"backtest {info['backtest_window'][0]} to {info['backtest_window'][1]}."
            )
            st.write(", ".join(f"`{f}`" for f in info["features"]))
            st.caption(f"feature version {info['feature_version']} · git `{info['git_sha']}` · "
                       f"config `{info['config_hash']}` · DVC `{info['dvc_snapshot_id']}` · "
                       f"MLflow run `{info['run_id']}`")  # fmt: skip

    st.subheader("Pipelines")
    st.caption("Latest run of every scheduled job (Europe/Berlin time). \"skipped\" is normal: a "
               "job that already did its work for the day skips the extra runs.")  # fmt: skip
    try:
        health = client.health()
    except ApiError as err:
        st.error(err.detail)
        footer()
        return
    runs = pd.DataFrame(health.get("pipelines", []))
    if len(runs):
        for col in ("started_at", "finished_at"):
            runs[col] = pd.to_datetime(runs[col], utc=True).dt.tz_convert(TZ).dt.strftime(
                "%Y-%m-%d %H:%M")  # fmt: skip
        table = runs.rename(columns={"flow_name": "Job", "started_at": "Started",
                                     "finished_at": "Finished"})  # fmt: skip
        st.dataframe(table.style.map(status_style, subset=["status"]),
                     hide_index=True, width="stretch")  # fmt: skip
    else:
        st.info("No pipeline runs recorded yet.")
    st.subheader("Data drift")
    drift_section(drift_status, health.get("drift_report"))
    st.caption(f"API {health['status']} · database {health['database']}")

    st.subheader("Data sources")
    st.markdown(
        "- Day-ahead prices and generation: **Bundesnetzagentur | SMARD.de** (CC BY 4.0) "
        "and **energy-charts.info** (Fraunhofer ISE)\n"
        "- Weather forecasts: **Open-Meteo.com** (CC BY 4.0)"
    )
    footer()


def main() -> None:
    """Page router."""
    st.set_page_config(page_title="GridSense", page_icon=":material/bolt:", layout="wide")
    pages = [
        st.Page(tomorrow_page, title=FORECAST_TITLE, icon=":material/show_chart:", default=True),
        st.Page(plan_page, title="Plan a load", icon=":material/schedule:"),
        st.Page(performance_page, title="Model performance", icon=":material/monitoring:"),
        st.Page(model_page, title="Model & data", icon=":material/database:"),
    ]
    navigation = st.navigation(pages)
    inject_style()
    sidebar_brand()
    navigation.run()


if __name__ == "__main__":
    main()
