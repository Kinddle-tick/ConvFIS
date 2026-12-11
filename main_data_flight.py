"""Rebuild the processed MixTrack datasets from the published flight database."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from frame.basic_protocal import COLUMN_divide_data, FILENAME_data_group_csv, FILENAME_data_group_info, Data
from frame.data_process.data_processor import (
    ClipProcessor, DeduplicateProcessor, LengthFilterProcessor, MaskProcessor, ResampleProcessor,
)

ROOT = Path(__file__).resolve().parent
DATABASE = ROOT / "source" / "quin33.sqlite"
INTERVALS = (6, 10, 20)


def read_tracks(database: Path) -> Data:
    # Preserve the historical route, flight and observation order before shuffling.
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        flights = connection.execute("""
            WITH routes AS (
                SELECT CFDICAO, DDDICAO, COUNT(*) AS flights
                FROM fw_flightProperty GROUP BY CFDICAO, DDDICAO
                ORDER BY flights DESC, CFDICAO, DDDICAO LIMIT 6
            )
            SELECT p.HBID FROM routes JOIN fw_flightProperty AS p USING (CFDICAO, DDDICAO)
            ORDER BY routes.flights DESC, routes.CFDICAO, routes.DDDICAO, p.rowid
        """).fetchall()
        observations = pd.read_sql_query("""
            SELECT HBID, WZSJ AS time, JD AS x, WD AS y, GD AS h, SD AS v
            FROM fw_flightHJ ORDER BY rowid
        """, connection, parse_dates=["time"])

    grouped = observations.set_index("HBID").groupby(level=0, sort=False)
    tracks = []
    for (flight_id,) in flights:
        if flight_id in grouped.groups:
            track = grouped.get_group(flight_id)
            if not track.isna().all().any():
                tracks.append(track)
    data = Data()
    data.extend(tracks)
    return data


def rebuild(raw: Data, seconds: int, folder: Path) -> None:
    limits = {"h": (0, 500), "v": (75, 600)}
    data = raw
    for step in (
        DeduplicateProcessor(),
        MaskProcessor(limits),
        ResampleProcessor(f"{seconds}s", interpolate_kwargs={"method": "polynomial", "order": 2}),
        ClipProcessor(limits),
        LengthFilterProcessor(120),
    ):
        data = data.process_step.apply(step)

    # The sample IDs define the downstream split. Match Data.shuffle(42) on whole tracks.
    order = np.random.RandomState(42).permutation(len(data))
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as staging:
        csv_path = Path(staging) / FILENAME_data_group_csv
        with csv_path.open("w", encoding="utf-8", newline="") as stream:
            for sample_id, index in enumerate(order):
                track = data[int(index)].assign(**{COLUMN_divide_data: sample_id})
                track.to_csv(stream, index=False, header=sample_id == 0, lineterminator="\n")
        info_path = Path(staging) / FILENAME_data_group_info
        info_path.write_text(json.dumps(data.gene_info_dict(), indent=2) + "\n", encoding="utf-8")
        csv_path.replace(folder / csv_path.name)
        info_path.replace(folder / info_path.name)
    print(f"{seconds} s: wrote {len(data)} trajectories to {folder}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, choices=INTERVALS, help="Build one interval (default: all three).")
    args = parser.parse_args()
    raw = read_tracks(DATABASE)
    for seconds in INTERVALS if args.seconds is None else (args.seconds,):
        rebuild(raw, seconds, ROOT / "output" / "data_group" / f"quin33_{seconds}s")


if __name__ == "__main__":
    main()
