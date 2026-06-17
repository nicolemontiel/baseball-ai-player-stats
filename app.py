import os
import json
from typing import Dict, Any, Optional

import pandas as pd
import requests
import streamlit as st


API_URL = "https://api.hirefraction.com/api/test/baseball"


FIELD_MAP = {
    "Player name": "Name",
    "position": "Position",
    "Games": "Games",
    "At-bat": "At-Bats",
    "Runs": "Runs",
    "Hits": "Hits",
    "Double (2B)": "Doubles",
    "third baseman": "Triples",
    "home run": "Home Runs",
    "run batted in": "RBIs",
    "a walk": "Walks",
    "Strikeouts": "Strikeouts",
    "stolen base": "Stolen Bases",
    "Caught stealing": "Caught Stealing",
    "AVG": "AVG",
    "On-base Percentage": "OBP",
    "Slugging Percentage": "SLG",
    "On-base Plus Slugging": "OPS",
}


NUMERIC_COLUMNS = [
    "Games",
    "At-Bats",
    "Runs",
    "Hits",
    "Doubles",
    "Triples",
    "Home Runs",
    "RBIs",
    "Walks",
    "Strikeouts",
    "Stolen Bases",
    "Caught Stealing",
    "AVG",
    "OBP",
    "SLG",
    "OPS",
]


RATE_COLUMNS = ["AVG", "OBP", "SLG", "OPS"]


st.set_page_config(
    page_title="Baseball AI Player Stats",
    page_icon="⚾",
    layout="wide",
)


@st.cache_data(ttl=3600)
def fetch_players() -> pd.DataFrame:
    """
    Fetch player data from the provided API endpoint and normalize the field names.
    """
    response = requests.get(API_URL, timeout=20)
    response.raise_for_status()

    data = response.json()

    if not isinstance(data, list):
        raise ValueError("Expected the API to return a JSON list of player objects.")

    df = pd.DataFrame(data)

    # Rename messy API fields to clean app-friendly labels.
    df = df.rename(columns=FIELD_MAP)

    # Keep only the columns we expect, if they exist.
    available_columns = [column for column in FIELD_MAP.values() if column in df.columns]
    df = df[available_columns]

    # Convert numeric columns safely.
    for column in NUMERIC_COLUMNS:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    return df


def format_stat(value: Any, is_rate: bool = False) -> str:
    """
    Format baseball stats for display.
    Rate stats should look like .298 instead of 0.298.
    Counting stats should include commas.
    """
    if pd.isna(value):
        return "N/A"

    if is_rate:
        try:
            return f"{float(value):.3f}".replace("0.", ".")
        except Exception:
            return str(value)

    try:
        return f"{int(value):,}"
    except Exception:
        return str(value)


def create_rule_based_description(player: Dict[str, Any]) -> str:
    """
    Local fallback summary.
    This is not calling a paid AI API, but it gives an AI-style generated summary
    based only on the player's stats.
    """
    name = player.get("Name", "This player")
    position = player.get("Position", "unknown position")

    avg = player.get("AVG")
    obp = player.get("OBP")
    slg = player.get("SLG")
    ops = player.get("OPS")
    home_runs = player.get("Home Runs")
    hits = player.get("Hits")
    walks = player.get("Walks")
    stolen_bases = player.get("Stolen Bases")
    strikeouts = player.get("Strikeouts")
    rbis = player.get("RBIs")

    strengths = []

    if pd.notna(home_runs) and home_runs >= 500:
        strengths.append("historic power")
    elif pd.notna(home_runs) and home_runs >= 300:
        strengths.append("strong power production")

    if pd.notna(ops) and ops >= 1.000:
        strengths.append("elite overall offensive production")
    elif pd.notna(ops) and ops >= 0.900:
        strengths.append("excellent offensive value")
    elif pd.notna(ops) and ops >= 0.800:
        strengths.append("solid offensive value")

    if pd.notna(obp) and obp >= 0.400:
        strengths.append("exceptional on-base ability")
    elif pd.notna(obp) and obp >= 0.360:
        strengths.append("good on-base ability")

    if pd.notna(avg) and avg >= 0.320:
        strengths.append("excellent contact hitting")
    elif pd.notna(avg) and avg >= 0.290:
        strengths.append("reliable contact hitting")

    if pd.notna(stolen_bases) and stolen_bases >= 300:
        strengths.append("speed on the bases")
    elif pd.notna(stolen_bases) and stolen_bases >= 100:
        strengths.append("some base-running impact")

    if not strengths:
        strengths.append("a measurable statistical profile")

    strengths_text = ", ".join(strengths[:3])

    summary = (
        f"{name} played {position} and stands out for {strengths_text}. "
        f"Across the available data, this player recorded {format_stat(hits)} hits, "
        f"{format_stat(home_runs)} home runs, {format_stat(rbis)} RBIs, and an OPS of {format_stat(ops, True)}. "
    )

    if pd.notna(walks) and pd.notna(strikeouts):
        if walks > strikeouts:
            summary += (
                f"The walk-to-strikeout profile is especially strong, with "
                f"{format_stat(walks)} walks compared with {format_stat(strikeouts)} strikeouts."
            )
        else:
            summary += (
                f"The stat line shows clear offensive production, with "
                f"{format_stat(walks)} walks and {format_stat(strikeouts)} strikeouts."
            )

    return summary


def create_openai_description(player: Dict[str, Any]) -> Optional[str]:
    """
    Optional real AI summary.
    To use it:
    1. Install the openai package.
    2. Set OPENAI_API_KEY in your environment.
    3. Restart Streamlit.

    If anything fails, return None and use the local fallback summary.
    """
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        return None

    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)

        player_json = json.dumps(player, indent=2)

        prompt = f"""
You are writing a short baseball stats summary for a player detail page.

Rules:
- Use only the stats provided.
- Do not invent biography, teams, awards, controversies, or historical facts.
- Keep it 2 to 4 sentences.
- Explain what kind of player this stat profile suggests.
- Mention concrete numbers from the stats.

Player stats:
{player_json}
"""

        response = client.responses.create(
            model="gpt-4.1-mini",
            input=prompt,
            temperature=0.4,
        )

        return response.output_text.strip()

    except Exception:
        return None


def get_player_description(player: Dict[str, Any], use_real_ai: bool) -> str:
    """
    Use real AI if available and enabled. Otherwise use the local generated summary.
    """
    if use_real_ai:
        ai_description = create_openai_description(player)
        if ai_description:
            return ai_description

    return create_rule_based_description(player)


def player_stat_card(label: str, value: Any, is_rate: bool = False):
    st.metric(label, format_stat(value, is_rate))


def render_player_list(df: pd.DataFrame):
    st.subheader("Players")

    if df.empty:
        st.warning("No players match your current search/filter.")
        return

    for index, row in df.iterrows():
        player = row.to_dict()

        with st.container(border=True):
            col1, col2, col3, col4, col5 = st.columns([2.2, 1, 1, 1, 1])

            with col1:
                st.markdown(f"### {player.get('Name', 'Unknown Player')}")
                st.caption(f"Position: {player.get('Position', 'N/A')}")

            with col2:
                st.write("AVG")
                st.write(f"**{format_stat(player.get('AVG'), True)}**")

            with col3:
                st.write("HR")
                st.write(f"**{format_stat(player.get('Home Runs'))}**")

            with col4:
                st.write("Hits")
                st.write(f"**{format_stat(player.get('Hits'))}**")

            with col5:
                st.write("OPS")
                st.write(f"**{format_stat(player.get('OPS'), True)}**")

            if st.button("View player details", key=f"view_{index}_{player.get('Name')}"):
                st.session_state["selected_player"] = player
                st.rerun()


def render_player_detail(player: Dict[str, Any], use_real_ai: bool):
    if st.button("← Back to player list"):
        st.session_state.pop("selected_player", None)
        st.rerun()

    st.title(player.get("Name", "Unknown Player"))
    st.caption(f"Position: {player.get('Position', 'N/A')}")

    st.divider()

    st.subheader("AI Player Description")
    with st.spinner("Generating player description..."):
        description = get_player_description(player, use_real_ai)

    st.write(description)

    st.divider()

    st.subheader("Key Stats")

    top_cols = st.columns(5)
    with top_cols[0]:
        player_stat_card("Games", player.get("Games"))
    with top_cols[1]:
        player_stat_card("Hits", player.get("Hits"))
    with top_cols[2]:
        player_stat_card("Home Runs", player.get("Home Runs"))
    with top_cols[3]:
        player_stat_card("RBIs", player.get("RBIs"))
    with top_cols[4]:
        player_stat_card("OPS", player.get("OPS"), True)

    st.subheader("Full Stat Line")

    stat_rows = []
    for column in NUMERIC_COLUMNS:
        if column in player:
            stat_rows.append(
                {
                    "Stat": column,
                    "Value": format_stat(player.get(column), column in RATE_COLUMNS),
                }
            )

    st.dataframe(pd.DataFrame(stat_rows), use_container_width=True, hide_index=True)


def main():
    st.title("⚾ Baseball AI Player Stats")
    st.write(
        "Browse baseball player stats from the provided API, then click a player "
        "to see a generated performance description."
    )

    with st.sidebar:
        st.header("Controls")

        use_real_ai = st.toggle(
            "Use real AI if OPENAI_API_KEY is available",
            value=False,
            help="If turned off, the app uses a local generated summary. If turned on, the app tries OpenAI first and falls back if unavailable.",
        )

        st.caption("API endpoint:")
        st.code(API_URL, language="text")

    try:
        df = fetch_players()
    except Exception as error:
        st.error("Could not load player data.")
        st.exception(error)
        return

    if "selected_player" in st.session_state:
        render_player_detail(st.session_state["selected_player"], use_real_ai)
        return

    with st.sidebar:
        search_text = st.text_input("Search by player name")

        positions = ["All"]
        if "Position" in df.columns:
            positions += sorted(df["Position"].dropna().unique().tolist())

        selected_position = st.selectbox("Filter by position", positions)

        sort_options = [
            "Home Runs",
            "Hits",
            "OPS",
            "AVG",
            "RBIs",
            "Stolen Bases",
            "Games",
        ]
        available_sort_options = [option for option in sort_options if option in df.columns]
        sort_by = st.selectbox("Sort players by", available_sort_options, index=0)

        sort_descending = st.toggle("Sort highest to lowest", value=True)

    filtered_df = df.copy()

    if search_text:
        filtered_df = filtered_df[
            filtered_df["Name"].str.contains(search_text, case=False, na=False)
        ]

    if selected_position != "All":
        filtered_df = filtered_df[filtered_df["Position"] == selected_position]

    if sort_by in filtered_df.columns:
        filtered_df = filtered_df.sort_values(sort_by, ascending=not sort_descending)

    render_player_list(filtered_df)


if __name__ == "__main__":
    main()
