"""Audit the headerless Harvard release with match, side, kill and assist identities."""

import argparse
import hashlib
import json
from pathlib import Path

import duckdb

SHA = "991bb626c4fa584f291715755991fdc3f717b1f2de6ccab5a1aaa7cfec310eca"


def evaluate(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA:
            raise ValueError("Unexpected Dataverse file")
    db = duckdb.connect()
    db.execute("SET threads=2")
    db.execute(
        """CREATE TEMP TABLE data AS SELECT column00 AS player, column01 AS game, column02 AS ts, column03 AS epoch_ms,
        column07 AS side,column08 AS assists,column09 AS deaths,column10 AS lvl,column11 AS win,column18 AS kills
        FROM read_csv(?,header=false)""",
        [str(path)],
    )

    def row(query):
        cursor = db.execute(query)
        return dict(zip([v[0] for v in cursor.description], cursor.fetchone()))

    base = row("""SELECT count(*) parsed_rows,count(game) player_rows,count_if(game IS NULL) missing_match_rows,count(distinct player) players,count(distinct game) games,
        count_if(side NOT IN (100,200)) other_side,count_if(win NOT IN (0,1)) invalid_win,
        max(abs(epoch_ms(ts)-epoch_ms)) maximum_clock_discrepancy_ms,
        min(lvl) min_level,max(lvl) max_level,max(kills) max_kills,max(deaths) max_deaths,max(assists) max_assists
        FROM data""")
    db.execute("""CREATE TEMP TABLE sides AS SELECT game,side,count(*) n,count(distinct player) players,
        min(win) win,max(win)-min(win) varies,min(ts) ts0,max(ts) ts1,
        sum(kills) kills,sum(deaths) deaths,sum(assists) assists FROM data GROUP BY game,side""")
    games = row("""SELECT count(*) games_with_both_sides,count_if(l.n=5 AND r.n=5) five_vs_five,
        count_if(l.n=3 AND r.n=3) three_vs_three,count_if(l.win+r.win<>1) conflicting_winners,
        count_if(l.varies<>0 OR r.varies<>0) mixed_winner_within_side,
        count_if(l.ts0<>l.ts1 OR r.ts0<>r.ts1 OR l.ts0<>r.ts0) differing_game_timestamp,
        count_if(l.players<>l.n OR r.players<>r.n) repeated_within_side
        FROM sides l JOIN sides r ON l.game=r.game AND l.side=100 AND r.side=200""")
    check = row("""SELECT count(*) sides_checked,count_if(s.kills=o.deaths) kills_equal_opposing_deaths,
        count_if(s.kills>o.deaths) kills_exceed_opposing_deaths
        FROM sides s JOIN sides o ON s.game=o.game AND s.side<>o.side WHERE s.n=o.n AND s.n IN (3,5)""")
    bound = row("""SELECT count(*) player_rows_checked,count_if(d.assists>s.kills-d.kills) assists_exceed_other_teammate_kills,
        count_if(d.lvl>18 OR d.lvl<1) outside_level_range
        FROM data d JOIN sides s USING(game,side) WHERE s.n IN (3,5)""")
    unique = row("""SELECT count(*) AS games_checked,count_if(n<>nplayers) AS repeated_players_across_slots
        FROM (SELECT game,count(*) n,count(distinct player) nplayers FROM data WHERE game IS NOT NULL GROUP BY game)""")
    conflict = row("""WITH inconsistent AS (SELECT game,side,mode(win) AS majority FROM data GROUP BY game,side HAVING count(DISTINCT win)>1),
        eligible AS (SELECT player FROM data GROUP BY player HAVING count(*)>=15)
        SELECT count(*) eligible_players_in_mixed_side,count_if(d.win<>i.majority) eligible_label_disagrees_with_majority
        FROM data d JOIN inconsistent i USING(game,side) JOIN eligible USING(player)""")
    db.close()
    if (
        base["invalid_win"]
        or base["other_side"]
        or games["mixed_winner_within_side"] != 1
        or conflict["eligible_label_disagrees_with_majority"]
        or check["kills_exceed_opposing_deaths"]
        or bound["assists_exceed_other_teammate_kills"] != 1
    ):
        raise ValueError(f"Schema checks failed: {base}, {games}, {check}, {bound}, {unique}")
    return {
        "source": "https://doi.org/10.7910/DVN/B0GRWX",
        "file": 3036290,
        "sha256": SHA,
        "columns_zero_based": {
            "0": "player ID",
            "1": "match ID",
            "2": "match timestamp",
            "3": "independent epoch milliseconds",
            "7": "side",
            "8": "assists",
            "9": "deaths",
            "10": "final champion level",
            "11": "side win",
            "18": "kills",
        },
        "observations": base,
        "games": games,
        "unique_players": unique,
        "kills_check": check,
        "assists_check": bound,
        "mixed_side_check": conflict,
        "interpretation": "Executions can yield a death without a player kill. An assist requires a kill by a different allied player. Harvard's DDI ingests the first observation as column labels; the author lab confirms the contents but supplies no column dictionary at its dataset URL.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(evaluate(a.data), indent=2) + "\n", encoding="utf8")
