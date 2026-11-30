"""Generic data format for custom catchments (daily CSV): convenience functions.

Default layout (every name can be changed with data_schema, see QuestDL.preprocessing.adapters):
    attributes.csv            gauge_id, area_km2 [, basin, lat, lon, static columns]
    streamflow.csv            date, one column per gauge (m3/s or mm/day)
    forcings/<gauge_id>.csv   date, one column per forcing variable

Dates: a date column, or year, month, day columns.
"""
from QuestDL.preprocessing.adapters import TableAdapter, DataFormatError, AREA_COL


def check_data(data_dir, **schema):
    """Print what was found in a data folder; raise DataFormatError if unusable."""
    return TableAdapter(data_dir, schema or None).check()
