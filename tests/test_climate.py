import numpy as np
import pandas as pd

from catmap import climate as cl
from catmap import globalrisk as gr


def test_warming_table_and_baseline():
    assert cl.warming("fort", 2080) == 4.4 and cl.warming("faible", 2030) == 1.5
    assert cl.delta_warming("fort", 2080, 1.2) == 3.2 and cl.delta_warming("faible", 2030, 2.0) == 0.0


def test_rain_multiplier_and_rp_shift():
    assert abs(cl.rain_multiplier(2) - 1.14) < 1e-12
    s = {2: [40.0], 10: [62.5], 100: [90.0]}
    assert abs(cl.equivalent_rp(s, 62.5, 1.0) - 10) < 1e-9
    assert cl.equivalent_rp(s, 62.5, 1.14) < 10 and np.isnan(cl.equivalent_rp(s, 10.0, 1.0))


def test_interp_by_warming():
    h, a, b = np.array([0.0]), np.array([1.0]), np.array([3.0])
    assert cl.interp_by_warming(h, a, b, 0.5, 1.0, 3.0)[0] == 0.5
    assert cl.interp_by_warming(h, a, b, 2.0, 1.0, 3.0)[0] == 2.0
    assert cl.interp_by_warming(h, a, b, 0.0, 1.0, 3.0)[0] == 0.0


def test_multiplier_honesty():
    assert cl.multiplier("seisme", "fort", 2080)[0] == 1.0
    assert cl.multiplier("vent", "fort", 2080)[0] is None
    assert cl.multiplier("vent", "fort", 2080, user={"vent": 1.05})[0] == 1.05


def test_future_frame_and_analyse():
    df = pd.DataFrame({"vent_RP10_gust": [20.0, 25.0], "vent_RP100_gust": [30.0, 35.0], "seisme_RP475_pga": [0.1, 0.2]})
    fut, notes = cl.future_frame(df, "fort", 2080, user={"vent": 1.1})
    assert np.allclose(fut["vent_RP100_gust"], [33.0, 38.5]) and np.allclose(fut["seisme_RP475_pga"], df["seisme_RP475_pga"])
    same, _ = cl.future_frame(df, "fort", 2080)
    assert np.allclose(same["vent_RP100_gust"], df["vent_RP100_gust"])
    sub = pd.DataFrame({"submersion_RP100_raw": [0.0, 0.4]})
    aq = {"rcp4p5": {100: np.array([0.2, 0.8])}, "rcp8p5": {100: np.array([0.5, 1.4])}}
    f_med, _ = cl.future_frame(sub, "median", 2050, submersion=aq)
    assert np.allclose(f_med["submersion_RP100_raw"], [0.2, 0.8])
    f_low, _ = cl.future_frame(sub, "faible", 2050, submersion=aq)
    assert 0.0 < f_low["submersion_RP100_raw"][1] < 0.8 + 1e-9 and f_low["submersion_RP100_raw"][1] > 0.4
    cfg = gr.Config(rps=(100,))
    res = cl.analyse_future(df, cfg, "fort", [2050, 2080], user={"vent": 1.3})
    assert res[2080][0]["analyse_vent_RP100_niveau_A"].mean() >= gr.analyse(df, cfg)[0]["analyse_vent_RP100_niveau_A"].mean()


def test_radar_values_mask():
    df = pd.DataFrame({"vent_RP100_gust": [10.0, 30.0, 40.0]})
    out, _ = gr.analyse(df, gr.Config(rps=(100,)))
    v = gr.radar_values_mask(out, ["vent"], 100, "A", [False, True, True])
    assert v["vent"] > gr.radar_values_mask(out, ["vent"], 100, "A", [True, False, False])["vent"]


def test_river_delta_in_future_frame():
    df = pd.DataFrame({"debordement_RP100_raw": [0.0, 0.5, 1.0]})
    river = {"rcp4p5": {100: np.array([0.0, 0.2, -2.0])}, "rcp8p5": {100: np.array([0.0, 0.6, -2.0])}}
    med, notes = cl.future_frame(df, "median", 2050, river=river)
    assert np.allclose(med["debordement_RP100_raw"], [0.0, 0.7, 0.0])          # 1,0 − 2,0 borné à 0
    fort, _ = cl.future_frame(df, "fort", 2050, river=river)
    assert fort["debordement_RP100_raw"][1] > med["debordement_RP100_raw"][1]
    assert any("Aqueduct" in n for n in notes)
    none, notes0 = cl.future_frame(df, "fort", 2050)
    assert np.allclose(none["debordement_RP100_raw"], df["debordement_RP100_raw"]) and any("non lus" in n for n in notes0)


def test_tropical_cyclone_factor():
    df = pd.DataFrame({"lat": [10.0, -20.0, 48.0], "vent_RP100_gust": [40.0, 40.0, 40.0]})
    tc = {"lat_col": "lat", "band": (5.0, 30.0), "case": "central"}
    f, notes = cl.future_frame(df, "fort", 2080, tc=tc)
    m = 1 + 0.025 * 4.4
    assert np.allclose(f["vent_RP100_gust"], [40 * m, 40 * m, 40.0]) and "Knutson" in notes[0]
    low, _ = cl.future_frame(df, "fort", 2080, tc={**tc, "case": "bas"})
    assert low["vent_RP100_gust"][0] < f["vent_RP100_gust"][0]
    usr, _ = cl.future_frame(df, "fort", 2080, user={"vent": 1.0}, tc=tc)           # le facteur saisi l'emporte
    assert np.allclose(usr["vent_RP100_gust"], 40.0)
    zero, _ = cl.future_frame(df, "faible", 2030, baseline=1.5, tc=tc)
    assert np.allclose(zero["vent_RP100_gust"], 40.0)


def test_pattern_scale_and_wind_factor():
    f = np.array([1.10, 0.90])
    assert np.allclose(cl.pattern_scale(f, "fort", 2080), f)                       # référence
    assert np.allclose(cl.pattern_scale(f, "faible", 2030, baseline=1.0), 1 + (f - 1) * 0.5 / 3.4)
    df = pd.DataFrame({"vent_RP50_gust": [30.0, 30.0]})
    out, notes = cl.future_frame(df, "fort", 2080, wind_fac={"fac": f, "case": "médiane"})
    assert np.allclose(out["vent_RP50_gust"], [33.0, 27.0]) and "Severino" in notes[0]
    usr, _ = cl.future_frame(df, "fort", 2080, user={"vent": 1.0}, wind_fac={"fac": f})
    assert np.allclose(usr["vent_RP50_gust"], 30.0)


def test_wind_factor_by_scenario_horizon():
    df = pd.DataFrame({"vent_RP50_gust": [30.0, 30.0]})
    wf = {"by_sh": {("fort", 2080): np.array([1.1, 0.9])}, "source": "CMIP6 (CDS)", "case": "médiane"}
    out, notes = cl.future_frame(df, "fort", 2080, wind_fac=wf)
    assert np.allclose(out["vent_RP50_gust"], [33.0, 27.0]) and "CMIP6 (CDS)" in notes[0]
    out2, notes2 = cl.future_frame(df, "faible", 2030, wind_fac=wf)
    assert np.allclose(out2["vent_RP50_gust"], 30.0) and "absent" in notes2[0]


def _rain_df():
    return pd.DataFrame({"lat": [45.0, 46.0], "lon": [2.0, 3.0], "pluie_d24h_RP100_mm": [100.0, 200.0]})


def test_rain_theoretical_factor():
    fut, notes = cl.future_frame(_rain_df(), "fort", 2080, baseline=0.0)
    m = cl.rain_multiplier(cl.warming("fort", 2080))
    assert abs(fut["pluie_d24h_RP100_mm"].iloc[0] - 100.0 * m) < 1e-9
    assert any("Pluie" in n for n in notes)


def test_rain_by_sh_and_user_override():
    rf = {"by_sh": {("median", 2050): np.array([1.1, 1.2])}, "source": "CMIP6 (CDS)"}
    fut, _ = cl.future_frame(_rain_df(), "median", 2050, rain_fac=rf)
    assert np.allclose(fut["pluie_d24h_RP100_mm"], [110.0, 240.0])
    fut2, n2 = cl.future_frame(_rain_df(), "fort", 2080, rain_fac=rf)           # absent pour ce scénario : inchangé
    assert np.allclose(fut2["pluie_d24h_RP100_mm"], [100.0, 200.0]) and any("absent" in n for n in n2)
    fut3, _ = cl.future_frame(_rain_df(), "fort", 2080, user={"pluie": 1.0})
    assert np.allclose(fut3["pluie_d24h_RP100_mm"], [100.0, 200.0])


def test_rain_hazard_detected():
    from catmap import globalrisk as g
    assert g.detect(_rain_df())["pluie"]["rps"] == {100: "pluie_d24h_RP100_mm"}


def _rga_df():
    return pd.DataFrame({"lat": [45.0, 46.0, 47.0], "lon": [2.0, 3.0, 4.0], "rga_score_RP10": [0.0, 2.0, 3.5]})


def test_rga_dry_factor_shift_and_clip():
    df = _rga_df()
    fac = {"by_sh": {("fort", 2080): np.array([2.0, np.e, 3.0])}, "source": "CMIP6 (CDS)", "k": 1.0}
    fut, notes = cl.future_frame(df, "fort", 2080, dry_fac=fac)
    assert fut["rga_score_RP10"].iloc[0] == 0.0                       # pas de susceptibilité : inchangé
    assert abs(fut["rga_score_RP10"].iloc[1] - 3.0) < 1e-9            # 2 + ln(e)
    assert fut["rga_score_RP10"].iloc[2] == cl.RGA_MAX                # plafonné
    assert any("RGA" in n and "k" in n for n in notes)
    fut2, _ = cl.future_frame(df, "fort", 2080, dry_fac={**fac, "k": 0.0})
    assert np.allclose(fut2["rga_score_RP10"], df["rga_score_RP10"])


def test_rga_unchanged_without_factor_or_missing_scenario():
    df = _rga_df()
    fut, _ = cl.future_frame(df, "fort", 2080)
    assert np.allclose(fut["rga_score_RP10"], df["rga_score_RP10"])
    fut2, n2 = cl.future_frame(df, "faible", 2030, dry_fac={"by_sh": {("fort", 2080): np.ones(3)}, "k": 1.0})
    assert np.allclose(fut2["rga_score_RP10"], df["rga_score_RP10"]) and any("absent" in n for n in n2)


def test_stagnation_hazard_detected_and_unchanged():
    from catmap import globalrisk as g
    df = pd.DataFrame({"lat": [45.0], "lon": [2.0], "stagnation_d24h_RP100_hauteur_m": [0.3], "stagnation_d6h_RP100_hauteur_m": [0.1]})
    assert g.detect(df)["stagnation"]["rps"] == {100: "stagnation_d24h_RP100_hauteur_m"}
    fut, notes = cl.future_frame(df, "fort", 2080)
    assert fut["stagnation_d24h_RP100_hauteur_m"].iloc[0] == 0.3 and any("Stagnation" in n for n in notes)
