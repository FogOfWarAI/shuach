"""Select chronological solo and duo cohorts from all five original PUBG shards."""

import argparse
import json
from pathlib import Path

import duckdb


def prepare(cache):
    # Store the raw inputs, names and sortable player keys only under cache.
    inputs = [cache / f"agg_match_stats_{i}.csv" for i in range(5)]
    manifests = [json.loads((cache / f"manifest-{i}.json").read_text()) for i in range(5)]
    if any(f.stat().st_size != m["rows_file_bytes"] for f, m in zip(inputs, manifests)):
        raise ValueError("incomplete source CSV")
    con = duckdb.connect(str(cache / "cohorts.duckdb"))
    con.execute("SET threads=4")
    con.execute("SET memory_limit='3GB'")
    con.execute("SET preserve_insertion_order=false")
    con.execute(
        """CREATE OR REPLACE TABLE raw AS
        SELECT date, match_id, party_size, team_id, team_placement, game_size, player_name,
               player_kills, player_dmg, player_dbno, player_assists, player_survive_time,
               player_dist_walk, player_dist_ride
        FROM read_csv(?, header=true, sample_size=100000)
        WHERE party_size IN (1,2) AND player_name IS NOT NULL""",
        [[str(p) for p in inputs]],
    )
    con.execute("""CREATE OR REPLACE TABLE games AS
        SELECT party_size, match_id, min(date) AS dt, count(*) AS rows,
               count(DISTINCT player_name) AS players, count(DISTINCT team_id) AS teams,
               min(team_placement) AS first_place, max(team_placement) AS last_place
        FROM raw GROUP BY party_size,match_id""")
    results = {
        "source_manifests": manifests,
        "cohort_selection": "Earliest eligible matches across the complete archive, ordered by time then match ID. "
        "Repeated player handles and matches with fewer than two complete teams excluded. "
        "Retained teams must have the expected number of players and a single placement.",
    }
    for party, limit in ((1, 75000), (2, 25000)):
        result = con.execute(
            """SELECT count(*), sum(rows), sum(rows-players) FROM games
                                WHERE party_size=?""",
            [party],
        ).fetchone()
        con.execute(
            """CREATE OR REPLACE TEMP TABLE eligible AS
            SELECT r.match_id,r.team_id FROM raw r JOIN games g USING (party_size,match_id)
            WHERE r.party_size=? AND g.players=g.rows AND g.teams>=2
            GROUP BY r.match_id,r.team_id HAVING count(*)=? AND min(team_placement)=max(team_placement)
              AND min(team_placement)>=1 AND max(team_placement)<=max(game_size)""",
            [party, party],
        )
        con.execute(
            """CREATE OR REPLACE TEMP TABLE selected AS
            SELECT g.match_id,g.dt FROM games g JOIN
            (SELECT match_id FROM eligible GROUP BY match_id HAVING count(*)>=2) e USING (match_id)
            WHERE g.party_size=? ORDER BY g.dt,g.match_id LIMIT ?""",
            [party, limit],
        )
        target = cache / f"cohort-{party}.parquet"
        sql = """SELECT (dense_rank() OVER (ORDER BY s.dt,s.match_id) - 1)::INTEGER AS game,
             (dense_rank() OVER (ORDER BY player_name) - 1)::INTEGER AS player,
             team_id::INTEGER AS team,team_placement::INTEGER AS place,game_size::INTEGER AS field,
             player_kills::FLOAT AS kills,player_dmg::FLOAT AS damage,player_dbno::FLOAT AS dbno,
             player_assists::FLOAT AS assists,player_survive_time::FLOAT AS survival,
             player_dist_walk::FLOAT AS walking,player_dist_ride::FLOAT AS riding
             FROM raw r JOIN selected s USING(match_id) JOIN eligible e USING(match_id,team_id)
             WHERE party_size=? ORDER BY game,team,player"""
        con.sql(sql, params=[party]).write_parquet(str(target), compression="zstd")
        counts = con.execute(
            "SELECT count(*),count(DISTINCT game),count(DISTINCT player) FROM read_parquet(?)",
            [str(target)],
        ).fetchone()
        dates = con.execute("SELECT min(dt),max(dt) FROM selected").fetchone()
        results[str(party)] = {
            "archive_matches": result[0],
            "archive_rows": result[1],
            "repeat_handle_rows_in_archive": result[2],
            "rows": counts[0],
            "matches": counts[1],
            "players": counts[2],
            "first": str(dates[0]),
            "last": str(dates[1]),
        }
    con.close()
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(
        json.dumps(prepare(args.cache), indent=2, allow_nan=False) + "\n",
        encoding="utf8",
        newline="\n",
    )
