import pandas as pd

from smarteta.weather import parse_isd


def test_parse_isd_units_time_and_missing():
    raw = pd.DataFrame(
        [("2024-01-01T05:51:00", "FM-15", "250,5,N,0031,5", "016093,5,N,5", "-0061,5", "01,0025,9,5"),
         ("2024-07-01T05:51:00", "FM-15", "999,9,9,9999,9", "999999,9,N,9", "+9999,9", "06,0100,9,5"),
         ("2024-07-01T06:10:00", "FM-16", "250,5,N,0031,5", "016093,5,N,5", "+0061,5", None)],
        columns=["DATE", "REPORT_TYPE", "WND", "VIS", "TMP", "AA1"])
    w = parse_isd(raw, "NYC")
    assert len(w) == 2                                                  # special report dropped
    assert w["observed_at"][0] == pd.Timestamp("2024-01-01 00:51")      # winter: UTC-5
    assert w["observed_at"][1] == pd.Timestamp("2024-07-01 01:51")      # summer: UTC-4
    assert w["available_at"][0] == pd.Timestamp("2024-01-01 01:01")     # usable 10 min later
    assert w.loc[0, ["temp_c", "wind_ms", "visibility_km", "precip_mm"]].tolist() == [-6.1, 3.1, 16.093, 2.5]
    assert w.loc[1, ["temp_c", "wind_ms", "visibility_km", "precip_mm"]].isna().all()  # 6-hour rain is not hourly
