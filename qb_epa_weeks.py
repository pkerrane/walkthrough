"""
QB EPA per Game vs Success Rate — full pipeline in one script.

Pulls 2026 play-by-play with nflreadpy, builds the QB table (the same
summarise/filter your R script did), then renders the base scatter plus one
chart per QB with that QB's bubble AND name enclosed in a black oval, named by
full player name, with EPA/play as the bubble size and in the subtitle.

SETUP (one time)
    pip install nflreadpy pandas numpy matplotlib

RUN
    python qb_epa_full.py
    -> charts land in ./output/ (base) and ./output/circled/ (one per QB)
"""
import os
import sys
import argparse
import re
import unicodedata
from pathlib import Path

import numpy as np
import matplotlib
# draw off-screen at the saved resolution; the Mac's default (Retina) mode
# measures at 2x and put the circle in the wrong place
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.patches import Ellipse
from matplotlib.transforms import IdentityTransform

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
YEAR = 2026        # <-- set the season here (or override on the command line with --year)

# command line: py qb_epa_weeks.py <weeks> [--year 2026] [--minplays N]
#   weeks can be separate numbers or ranges:  4 5   |   1-3   |   1-3 5 8-9
_ap = argparse.ArgumentParser()
_ap.add_argument("weeks", nargs="+", help="week(s): e.g. '4 5' or '1-3' or '1-3 5'")
_ap.add_argument("--year", type=int, default=YEAR, help=f"season (default {YEAR})")
_ap.add_argument("--minplays", type=int, default=None,
                 help="min plays to qualify (default 10 x number of weeks)")
_args = _ap.parse_args()

def _parse_weeks(tokens):
    out = []
    for t in tokens:
        t = str(t).strip()
        if "-" in t:                       # a range like 1-3
            a, b = t.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(t))
    return sorted(set(out))

WEEKS    = _parse_weeks(_args.weeks)
SEASON   = _args.year
# default min plays scales with the span: 10 per week unless overridden
MINPLAYS = _args.minplays if _args.minplays is not None else 10 * len(WEEKS)

def _weeks_label(ws, sep):
    if len(ws) == 1:
        return f"Week {ws[0]}"
    if ws == list(range(ws[0], ws[-1] + 1)):      # consecutive -> a range
        return f"Weeks {ws[0]}-{ws[-1]}"
    return "Weeks " + sep.join(str(w) for w in ws)

WK_LABEL  = _weeks_label(WEEKS, ", ")   # for the title
WK_FOLDER = _weeks_label(WEEKS, "_")    # for the folder name
DBS      = round(0.8 * MINPLAYS)   # dropback floor = 80% of plays
# output -> Walkthrough 26 / Weekly EPA Circled QBs / Week <wk>
_home    = os.environ.get("USERPROFILE") or os.path.expanduser("~")
# main folder: "Walkthrough 26" on the Windows PC, "Walkthrough 2026" on the Mac
_wt       = "Walkthrough 26" if os.name == "nt" else "Walkthrough 2026"
OUTPUT   = Path(_home) / "Documents" / _wt / "Multi-Week EPA Circled QBs" / WK_FOLDER
CREDIT   = "Figure: @PatKerrane  |  Data: @nflfastR"

# Data arrays — filled by load_data() from the live pull.
NAMES, SR, EPAG, EPA_PLAY, CPOE, COL, IDS = [], None, None, None, None, [], []
RUSH_EPA_G = None
FULL_BY_ID = {}

# ---------------------------------------------------------------------------
# DATA  (your R dplyr pipeline, translated to pandas)
# ---------------------------------------------------------------------------
def load_data():
    global NAMES, SR, EPAG, EPA_PLAY, CPOE, COL, IDS, FULL_BY_ID, RUSH_EPA_G
    import nflreadpy as nfl

    pbp = nfl.load_pbp([SEASON]).to_pandas()
    # exclude QB kneels and spikes so EPA/SR match RBSDM
    d = pbp[pbp["epa"].notna() & (pbp["qb_kneel"] != 1) & (pbp["qb_spike"] != 1)
            & (pbp["week"].isin(WEEKS))]

    d = d.copy()
    # rushing EPA: designed runs (rush==1) + scrambles (qb_scramble==1) count as rushing
    d["_rush_epa"] = np.where((d["rush"] == 1) | (d["qb_scramble"] == 1), d["qb_epa"], 0.0)
    # success = qb_epa > 0 (matches RBSDM; nflfastR's "success" column uses epa,
    # which charges the QB for e.g. a receiver's fumble after the catch)
    d["_qb_success"] = (d["qb_epa"] > 0).astype(float)

    qbs = (
        d.groupby(["id", "name"], dropna=True)
         .agg(
             epa=("qb_epa", "mean"),          # EPA per play
             cpoe=("cpoe", "mean"),
             sr=("_qb_success", "mean"),
             g=("game_id", "nunique"),
             n_dropbacks=("pass", "sum"),
             n_plays=("epa", "size"),         # n() = rows in the group
             rush_epa_sum=("_rush_epa", "sum"),
             team=("posteam", "last"),
         )
         .reset_index()
    )
    qbs["epa_g"] = qbs["epa"] * qbs["n_plays"] / qbs["g"]   # EPA per game
    qbs["rush_epa_g"] = qbs["rush_epa_sum"] / qbs["g"]      # rushing EPA per game (scrambles incl.)
    qbs = qbs[(qbs["n_dropbacks"] >= DBS) &
              (qbs["n_plays"] >= MINPLAYS)].reset_index(drop=True)

    # official team colors, joined like your left_join(load_teams())
    teams = nfl.load_teams().to_pandas()[["team_abbr", "team_color"]]
    qbs = qbs.merge(teams, left_on="team", right_on="team_abbr", how="left")

    # full names from the player table, keyed on the UNIQUE player id (gsis_id).
    # this fixes name collisions like two "J.Daniels".
    players = nfl.load_players().to_pandas()
    FULL_BY_ID = dict(zip(players["gsis_id"], players["display_name"]))

    IDS      = qbs["id"].tolist()
    NAMES    = qbs["name"].tolist()
    SR       = qbs["sr"].to_numpy()
    EPAG     = qbs["epa_g"].to_numpy()
    EPA_PLAY = qbs["epa"].to_numpy()
    RUSH_EPA_G = qbs["rush_epa_g"].to_numpy()
    CPOE     = qbs["cpoe"].to_numpy()
    COL      = qbs["team_color"].fillna("#666666").tolist()
    print(f"{len(NAMES)} QBs qualified (>= {DBS} dropbacks, {MINPLAYS} plays)")
    return qbs

# ---------------------------------------------------------------------------
# FULL NAMES  — files are named from these. Unmapped names fall back to the
# abbreviated form and print a warning so you can add a line.
# ---------------------------------------------------------------------------
FULL_NAMES = {
    "D.Lock": "Drew Lock",
    "P.Rivers": "Philip Rivers",        "A.Rodgers": "Aaron Rodgers",
    "J.Flacco": "Joe Flacco",           "M.Stafford": "Matthew Stafford",
    "T.Taylor": "Tyrod Taylor",         "R.Wilson": "Russell Wilson",
    "K.Cousins": "Kirk Cousins",        "G.Smith": "Geno Smith",
    "M.Mariota": "Marcus Mariota",      "C.Wentz": "Carson Wentz",
    "D.Prescott": "Dak Prescott",       "J.Goff": "Jared Goff",
    "J.Brissett": "Jacoby Brissett",    "P.Mahomes": "Patrick Mahomes",
    "L.Jackson": "Lamar Jackson",       "B.Mayfield": "Baker Mayfield",
    "J.Allen": "Josh Allen",            "S.Darnold": "Sam Darnold",
    "J.Browning": "Jake Browning",      "K.Murray": "Kyler Murray",
    "D.Jones": "Daniel Jones",          "T.Tagovailoa": "Tua Tagovailoa",
    "J.Love": "Jordan Love",            "J.Herbert": "Justin Herbert",
    "J.Hurts": "Jalen Hurts",           "J.Burrow": "Joe Burrow",
    "D.Mills": "Davis Mills",           "J.Fields": "Justin Fields",
    "T.Lawrence": "Trevor Lawrence",    "M.Jones": "Mac Jones",
    "B.Purdy": "Brock Purdy",           "B.Young": "Bryce Young",
    "C.Stroud": "C.J. Stroud",          "S.Rattler": "Spencer Rattler",
    "B.Nix": "Bo Nix",                  "D.Maye": "Drake Maye",
    "J.Daniels": "Jayden Daniels",      "M.Penix": "Michael Penix Jr.",
    "C.Williams": "Caleb Williams",     "J.McCarthy": "J.J. McCarthy",
    "S.Sanders": "Shedeur Sanders",     "C.Ward": "Cam Ward",
    "J.Dart": "Jaxson Dart",            "D.Gabriel": "Dillon Gabriel",
    "T.Shough": "Tyler Shough",
}

def full_name(idx_or_abbr):
    # by index -> look up the unique player id; fall back to dict, then abbr
    if isinstance(idx_or_abbr, (int, np.integer)):
        pid  = IDS[idx_or_abbr]
        abbr = NAMES[idx_or_abbr]
        return FULL_BY_ID.get(pid) or FULL_NAMES.get(abbr, abbr)
    # by abbreviation (legacy callers)
    return FULL_NAMES.get(idx_or_abbr, idx_or_abbr)

def slugify(name: str) -> str:
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")

# ---------------------------------------------------------------------------
# CHART
# ---------------------------------------------------------------------------
def bubble_sizes():
    """Map EPA per play -> marker area (bigger bubble = higher EPA/play)."""
    lo, hi = RUSH_EPA_G.min(), RUSH_EPA_G.max()
    return np.interp(RUSH_EPA_G, [lo, hi], [140, 1700])


def draw_base(ax):
    sizes = bubble_sizes()
    ax.axhline(0, color="#444444", linewidth=1.1, linestyle="--", zorder=1)
    ax.axvline(SR.mean(), color="#444444", linewidth=1.1, linestyle="--", zorder=1)
    m, b = np.polyfit(SR, EPAG, 1)
    xs = np.array([SR.min() - 0.006, SR.max() + 0.006])
    ax.plot(xs, m * xs + b, color="#7A7A7A", linewidth=1.2, zorder=1)
    ax.scatter(SR, EPAG, s=sizes, c=COL, alpha=0.9,
               edgecolors="white", linewidths=0.8, zorder=3)
    texts = []
    for name, x, y, s in zip(NAMES, SR, EPAG, sizes):
        dx = 0.0016 + (s ** 0.5) / 1000 * 0.006
        t = ax.annotate(name, (x, y), xytext=(x + dx, y), fontsize=12,
                        va="center", ha="left", color="#111111", zorder=4)
        texts.append(t)
    ax.set_xlim(SR.min() - 0.012, SR.max() + 0.02)
    ax.set_ylim(EPAG.min() - 1.6, EPAG.max() + 1.6)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v*100:.0f}%"))
    ax.set_xlabel("Success Rate", fontsize=15, fontweight="bold")
    ax.set_ylabel("EPA per Game", fontsize=15, fontweight="bold")
    ax.grid(True, color="#E9E9E9", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#CCCCCC")
    ax.tick_params(labelsize=13, length=0)
    return texts, sizes


def new_figure(subtitle=None, note=None):
    fig, ax = plt.subplots(figsize=(20, 13), dpi=100)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    texts, sizes = draw_base(ax)
    fig.text(0.5, 0.965, f"{WK_LABEL} EPA per Game and Success Rate",
             ha="center", va="center", fontsize=20, fontweight="bold")
    if subtitle:
        fig.text(0.5, 0.937, subtitle, ha="center", va="center",
                 fontsize=16, fontweight="bold", color="black")
    if note:
        fig.text(0.5, 0.913, note, ha="center", va="center",
                 fontsize=14, fontweight="bold", color="black")
    fig.text(0.015, 0.012, f"(bubble size = rushing EPA/game incl. scrambles, min {MINPLAYS} plays)",
             ha="left", fontsize=11, color="black")
    fig.text(0.985, 0.012, CREDIT, ha="right", fontsize=11, color="black")
    fig.subplots_adjust(left=0.05, right=0.97, top=0.9, bottom=0.06)
    return fig, ax, texts, sizes


def save_base():
    fig, ax, _t, _s = new_figure()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    p = OUTPUT / "epa_sr_base.png"
    fig.savefig(p, dpi=100, facecolor="white")
    plt.close(fig)
    print(f"wrote {p}")
    return p


def circle_one(idx: int, out_dir: Path):
    """One chart with QB #idx's bubble AND name enclosed by a black oval."""
    epa_rank = int(np.sum(EPAG > EPAG[idx])) + 1   # QB1 = highest EPA/game
    sr_rank  = int(np.sum(SR   > SR[idx]))   + 1   # QB1 = highest success rate
    rush_rank = int(np.sum(RUSH_EPA_G > RUSH_EPA_G[idx])) + 1   # QB1 = highest rushing EPA/game
    epa_play_rank = int(np.sum(EPA_PLAY > EPA_PLAY[idx])) + 1   # QB1 = highest EPA/play
    name  = full_name(idx)
    stats = (f"EPA/Game {EPAG[idx]:.1f} (QB{epa_rank}), "
             f"EPA/play {EPA_PLAY[idx]:+.2f} (QB{epa_play_rank}), "
             f"Rush EPA/G {RUSH_EPA_G[idx]:+.1f} (QB{rush_rank}), "
             f"Success Rate {SR[idx]*100:.0f}% (QB{sr_rank})")
    fig, ax, texts, sizes = new_figure(subtitle=name, note=stats)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    mx, my = ax.transData.transform((SR[idx], EPAG[idx]))
    r_pix = np.sqrt(sizes[idx] / np.pi) * (fig.dpi / 72.0)
    tb = texts[idx].get_window_extent(renderer)

    x0 = min(mx - r_pix, tb.x0); x1 = max(mx + r_pix, tb.x1)
    y0 = min(my - r_pix, tb.y0); y1 = max(my + r_pix, tb.y1)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    pad = 8
    width = (x1 - x0) * 1.42 + 2 * pad
    height = (y1 - y0) * 1.42 + 2 * pad

    ax.add_patch(Ellipse((cx, cy), width=width, height=height, fill=False,
                         edgecolor="black", linewidth=3.2, zorder=6,
                         transform=IdentityTransform(), clip_on=False))
    p = out_dir / f"{slugify(full_name(idx))}.png"
    fig.savefig(p, dpi=100, facecolor="white")
    plt.close(fig)
    return p


def circle_all():
    missing = [NAMES[i] for i in range(len(NAMES))
               if not FULL_BY_ID.get(IDS[i]) and NAMES[i] not in FULL_NAMES]
    if missing:
        print("  ! no full name found for: " + ", ".join(missing))
        print("    (files use the abbreviated name)")
    out_dir = OUTPUT
    out_dir.mkdir(parents=True, exist_ok=True)
    made = [circle_one(i, out_dir) for i in range(len(NAMES))]
    print(f"wrote {len(made)} circled charts -> {out_dir}/")
    return made


if __name__ == "__main__":
    load_data()
    save_base()
    circle_all()
