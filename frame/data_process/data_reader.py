"""Read a processed MixTrack dataset in trajectory and observation order."""

from pathlib import Path

import pandas as pd

from ..basic_protocal import COLUMN_divide_data, FILENAME_data_group_csv, FILENAME_data_group_info, Data


class DataReaderDataGroup:
    def read(self, dg_path: str | Path) -> Data:
        folder = Path(dg_path)
        tracks = pd.read_csv(folder / FILENAME_data_group_csv)
        columns = tracks.columns.drop(COLUMN_divide_data)
        data = Data()
        data.extend([track[columns] for _, track in tracks.groupby(COLUMN_divide_data, sort=True)])
        data.update_info_by_json(folder / FILENAME_data_group_info)
        return data


