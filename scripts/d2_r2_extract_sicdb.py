#!/usr/bin/env python3
"""
Round 2 Upgraded European Validation Extractor: SICdb v1.0.8 (University Hospital Salzburg, Austria)
Fixes Critical Care Review Round 2 cohort & measurement issues:
  1. Strict Inclusion Parity: Enforces Adult (>=18 y), FIRST ICU stay per PatientID,
     strict ICU LOS >= 24 h (TimeOfStay >= 86400 s; removing the 138 stays <24 h and
     59 repeat admissions), non-cardiac surgery, Sepsis/severe infection, excluding
     primary cardiogenic/hemorrhagic shock, and vasopressor initiation <= 24 h.
  2. Full 6-of-6 HMM Channel Extraction: Discovers and extracts real CentralVenousPressure
     (DataID 2018), real Urine Output (DataID 725, normalized by real WeightOnAdmission),
     real arterial PaO2 (444/689/664/693) + real FiO2 (DataID 2283/727, NO 40% fallback),
     arterial-prioritized MAP (703/706), lactate (454/465/657), and fluid balance.
  3. Eliminates Future Leakage: Replaces whole-stay HoursOfCRRT with strictly time-varying
     epoch-level crrt_active (DataID 730/723/2022), adds time-varying imv_active, and
     computes exact Kotani 2023 NEE vasopressor dose (mcg/kg/min) from medication.csv.gz.
  4. Exact ICU Death vs Post-ICU Ward Death: Uses DischargeState (2215) / OffsetOfDeath
     <= TimeOfStay + 3600 separately from HospitalDischargeType == 3130.
"""

import os
import gzip
import csv
import json
import time
import math
from collections import defaultdict
import numpy as np
import pandas as pd

from _paths import DERIVED_DIR, RESULTS_DIR, SICDB_DIR

OUT_DIR = str(DERIVED_DIR)       # patient-level 72-h epochs (git-ignored)
SUMMARY_DIR = str(RESULTS_DIR)   # aggregate STROBE counts
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(SUMMARY_DIR, exist_ok=True)

SIC_RAW = str(SICDB_DIR)

N_EPOCHS = 12


def sic_nee(drug_id, apm, wt):
    if apm is None or math.isnan(apm) or apm <= 0:
        return 0.0
    apm = float(apm)
    if drug_id == 1550:  # Vasopressin in IE/min (units/min)
        if apm > 0.2:
            apm = apm / 60.0
        return min(max(apm * 2.5, 0.0), 2.0)
    # NE (1562), Epi (1502), Phen (1593), Dopa (1618) in g/min -> mcg/kg/min
    mcg_kg_min = (apm * 1e6) / max(wt, 30.0)
    if drug_id in (1562, 1502):
        val = mcg_kg_min
    elif drug_id == 1593:
        val = mcg_kg_min * 0.1
    elif drug_id == 1618:
        val = mcg_kg_min * 0.01
    else:
        val = 0.0
    return min(max(val, 0.0), 3.0)


def extract_sicdb():
    t0 = time.time()
    print("=== Round 2: Re-Extracting SICdb v1.0.8 (Strict LOS>=24h, First Stay, Full 6-Var incl. CVP) ===", flush=True)
    cases_df = pd.read_csv(os.path.join(SIC_RAW, "cases.csv.gz"))
    strobe = {"total_icu_stays": int(len(cases_df))}

    # 1. Sepsis / severe infection screening across ICU stays (exact parity with MIMIC-IV & eICU-CRD)
    cases_df = cases_df.sort_values(["PatientID", "OffsetAfterFirstAdmission", "CaseID"], na_position="last")
    icd_u_all = cases_df["ICD10Main"].fillna("").str.upper()
    txt_l_all = cases_df["ICD10MainText"].fillna("").str.lower()
    sep_mask_all = (
        (cases_df["AdmissionFormHasSepsis"] == 740)
        | icd_u_all.str.startswith(("A40", "A41", "R65", "R57.2", "R572", "J12", "J13", "J14", "J15", "J18", "K65", "N390", "N39.0", "N10"))
        | txt_l_all.str.contains("sepsis|septisch|pneumoni|peritonit")
    )
    sep_all = cases_df[sep_mask_all].copy()
    strobe["sepsis_icu_stays_all"] = int(len(sep_all))
    strobe["excluded_non_sepsis"] = int(len(cases_df) - len(sep_all))

    # 2. Adults (>=18 y) & First Sepsis ICU stay per PatientID
    ad = sep_all[sep_all["AgeOnAdmission"].notna() & (sep_all["AgeOnAdmission"] >= 18)].copy()
    strobe["excluded_pediatric"] = int(len(sep_all) - len(ad))
    ad_first = ad.drop_duplicates("PatientID", keep="first").copy()
    strobe["excluded_repeat_stays"] = int(len(ad) - len(ad_first))
    strobe["adult_first_sepsis_stays"] = int(len(ad_first))

    # 3. Strict ICU LOS >= 24h (TimeOfStay >= 86400 s)
    los_ok = ad_first[ad_first["TimeOfStay"].notna() & (ad_first["TimeOfStay"] >= 86400)].copy()
    strobe["excl_los_lt_24h"] = int(len(ad_first) - len(los_ok))
    strobe["excl_los_lt_24h_deaths"] = int(
        ((ad_first["TimeOfStay"] < 86400) & (ad_first["HospitalDischargeType"] == 3130)).sum()
    )
    strobe["after_los_ge_24h"] = int(len(los_ok))

    # 4. Exclude cardiac surgery & primary cardiogenic/hemorrhagic shock
    non_cs = los_ok[los_ok["HeartSurgeryAdditionalData"].astype(str) != "740"].copy()
    strobe["excluded_cardiac_surg"] = int(len(los_ok) - len(non_cs))

    icd_u = non_cs["ICD10Main"].fillna("").str.upper()
    comp_shock = icd_u.str.startswith(("R570", "R57.0", "R571", "R57.1"))
    sep_df = non_cs[~comp_shock].copy()
    strobe["excl_cardiogenic_hemorrhagic"] = int(comp_shock.sum())
    strobe["eligible_sepsis_ge24h"] = int(len(sep_df))

    w_med = (sep_df["WeightOnAdmission"] / 1000.0).clip(30.0, 220.0).median()
    cases = {}
    for _, r in sep_df.iterrows():
        cid = int(r["CaseID"])
        wt_raw = float(r["WeightOnAdmission"]) / 1000.0 if pd.notna(r["WeightOnAdmission"]) else np.nan
        wt = float(np.clip(wt_raw, 30.0, 220.0)) if (pd.notna(wt_raw) and 30.0 <= wt_raw <= 250.0) else np.nan
        los_s = float(r["TimeOfStay"])
        ood = r["OffsetOfDeath"]
        mort_hosp = 1 if r.get("HospitalDischargeType") == 3130 else 0
        mort_28d = 1 if (pd.notna(ood) and float(ood) <= 28.0 * 86400.0) else 0
        mort_icu = 1 if (r.get("DischargeState") == 2215 or (pd.notna(ood) and float(ood) <= los_s + 3600.0)) else 0
        ic = f"{r.get('ICD10Main', '')} {r.get('DiagnosisT2', '')}".upper()
        tx = str(r.get("ICD10MainText", "")).lower()
        cases[cid] = {
            "age": float(r["AgeOnAdmission"]),
            "sex_male": 1 if r.get("Sex") == 735 else 0,
            "weight_kg": wt,
            "wt_eff": wt if not math.isnan(wt) else float(w_med),
            "los_h": los_s / 3600.0,
            "mort_hosp": mort_hosp, "mort_28d": mort_28d, "mort_icu": mort_icu,
            "saps3": float(r["saps3"]) if pd.notna(r.get("saps3")) else np.nan,
            "chf": 1 if "I50" in ic else 0,
            "ckd": 1 if "N18" in ic else 0,
            "cirrhosis": 1 if ("K70" in ic or "K74" in ic) else 0,
            "copd": 1 if "J44" in ic else 0,
            "diabetes": 1 if ("E10" in ic or "E11" in ic) else 0,
            "inf_pulm": 1 if any(k in ic for k in ("J12", "J13", "J14", "J15", "J18", "J69")) or "pneumoni" in tx else 0,
            "inf_abd": 1 if any(k in ic for k in ("K65", "K35", "K57", "K81", "K85")) or "peritonit" in tx or "abdom" in tx else 0,
            "inf_uti": 1 if ("N39" in ic or "N10" in ic or "urosepsis" in tx) else 0,
        }
    case_set = set(cases.keys())
    print(f"  [1/4] Eligible adult first sepsis stays (LOS>=24h): {len(case_set):,} ({time.time()-t0:.1f}s)", flush=True)

    # 5. Vasopressors <=24h + NEE dose from medication.csv.gz
    vaso_ids = {1562, 1502, 1550, 1593, 1618}
    vaso_24h = set()
    vaso_ep = defaultdict(lambda: np.zeros(N_EPOCHS, dtype=np.int8))
    vaso_nee_vals = defaultdict(lambda: [[] for _ in range(N_EPOCHS)])

    for ch in pd.read_csv(os.path.join(SIC_RAW, "medication.csv.gz"),
                          usecols=["CaseID", "DrugID", "Offset", "OffsetDrugEnd", "AmountPerMinute"], chunksize=2_000_000):
        ch = ch[ch["CaseID"].isin(case_set) & ch["DrugID"].isin(vaso_ids) & ch["AmountPerMinute"].notna()]
        if ch.empty: continue
        sh = ch["Offset"] / 3600.0
        eh = ch["OffsetDrugEnd"].fillna(ch["Offset"]) / 3600.0
        mask = (sh >= -2.0) & (sh < 72.0) & (ch["AmountPerMinute"] > 0)
        ch = ch[mask].assign(sh=sh[mask], eh=eh[mask])
        for cid, did, s_h, e_h, apm in zip(ch["CaseID"].values, ch["DrugID"].values, ch["sh"].values, ch["eh"].values, ch["AmountPerMinute"].values):
            cid = int(cid)
            if s_h <= 24.0: vaso_24h.add(cid)
            nee = sic_nee(int(did), apm, cases[cid]["wt_eff"])
            e0 = max(0, int(max(0.0, s_h) // 6.0))
            e1 = min(N_EPOCHS - 1, int(min(71.999, max(s_h, e_h)) // 6.0))
            for ep in range(e0, e1 + 1):
                vaso_ep[cid][ep] = 1
                if nee > 0: vaso_nee_vals[cid][ep].append(nee)

    strobe["excluded_no_vasopressor_24h"] = int(len(case_set) - len(vaso_24h))
    shock_set = vaso_24h
    print(f"  [2/4] Vasopressors <=24h (pure septic shock): {len(shock_set):,} ({time.time()-t0:.1f}s)", flush=True)

    # 6. Labs: Lactate (454, 465, 657) & Arterial PaO2 (444, 689, 664, 693)
    lac_ids = {454, 465, 657}
    pao2_ids = {444, 689, 664, 693}
    lac_ep = defaultdict(lambda: [[] for _ in range(N_EPOCHS)])
    pao2_ep = defaultdict(lambda: [[] for _ in range(N_EPOCHS)])
    for ch in pd.read_csv(os.path.join(SIC_RAW, "laboratory.csv.gz"),
                          usecols=["CaseID", "LaboratoryID", "Offset", "LaboratoryValue"], chunksize=3_000_000):
        ch = ch[ch["CaseID"].isin(shock_set) & ch["LaboratoryID"].isin(lac_ids | pao2_ids) & ch["LaboratoryValue"].notna()]
        ch = ch[(ch["Offset"] >= -21600) & (ch["Offset"] < 259200)]
        if ch.empty: continue
        for cid, lid, off, val in zip(ch["CaseID"].values, ch["LaboratoryID"].values, ch["Offset"].values, ch["LaboratoryValue"].values):
            cid = int(cid); lid = int(lid); val = float(val)
            ep = 0 if off < 0 else min(N_EPOCHS - 1, int(off // 21600.0))
            if lid in lac_ids and 0 < val <= 35: lac_ep[cid][ep].append(val)
            elif lid in pao2_ids and 20 <= val <= 600: pao2_ep[cid][ep].append(val)

    print(f"  [3/4] Labs done ({time.time()-t0:.1f}s)", flush=True)

    # 7. data_float_h: MAP (703/706), HR (707/724/708), CVP (2018!), SpO2 (710),
    #    FiO2 (2283/727), FluidPerHour (2200), Urine (725), Other outputs (726/2022/2309-2318),
    #    CRRT (730/723/2022), IMV (2278/2282/2284)
    drain_ids = {726, 2022, 2309, 2310, 2311, 2312, 2313, 2314, 2315, 2316, 2317, 2318}
    imv_ids = {2278, 2282, 2284}
    crrt_ids = {730, 723, 2022}
    all_dids = {703, 706, 707, 724, 708, 710, 2018, 2283, 727, 2200, 725} | drain_ids | imv_ids | crrt_ids

    map_art = defaultdict(lambda: [[] for _ in range(N_EPOCHS)])
    map_ni = defaultdict(lambda: [[] for _ in range(N_EPOCHS)])
    hr_ep = defaultdict(lambda: [[] for _ in range(N_EPOCHS)])
    spo2_ep = defaultdict(lambda: [[] for _ in range(N_EPOCHS)])
    cvp_ep = defaultdict(lambda: [[] for _ in range(N_EPOCHS)])
    fio2_ep = defaultdict(lambda: [[] for _ in range(N_EPOCHS)])
    in_6h = defaultdict(lambda: np.zeros(N_EPOCHS, dtype=np.float64))
    uo_6h = defaultdict(lambda: np.zeros(N_EPOCHS, dtype=np.float64))
    drain_6h = defaultdict(lambda: np.zeros(N_EPOCHS, dtype=np.float64))
    imv_ep = defaultdict(lambda: np.zeros(N_EPOCHS, dtype=np.int8))
    crrt_ep = defaultdict(lambda: np.zeros(N_EPOCHS, dtype=np.int8))
    io_recorded = set()

    for ch in pd.read_csv(os.path.join(SIC_RAW, "data_float_h.csv.gz"), usecols=["CaseID", "DataID", "Offset", "Val"], chunksize=4_000_000):
        ch = ch[ch["CaseID"].isin(shock_set) & ch["DataID"].isin(all_dids) & ch["Val"].notna()]
        ch = ch[(ch["Offset"] >= -7200) & (ch["Offset"] < 259200)]
        if ch.empty: continue
        for cid, did, off, val in zip(ch["CaseID"].values, ch["DataID"].values, ch["Offset"].values, ch["Val"].values):
            cid = int(cid); did = int(did); val = float(val)
            ep = 0 if off < 0 else min(N_EPOCHS - 1, int(off // 21600.0))
            if did == 2200 and off >= 0 and 0 < val <= 5000:
                in_6h[cid][ep] += val
                if off < 86400: io_recorded.add(cid)
            elif did == 725 and off >= 0 and 0 <= val <= 3000:
                uo_6h[cid][ep] += val
                if off < 86400: io_recorded.add(cid)
            elif did in drain_ids and off >= 0 and 0 < val <= 5000:
                drain_6h[cid][ep] += val
                if did == 2022 and val > 0: crrt_ep[cid][ep] = 1
            elif did in (730, 723) and off >= 0 and val > 0:
                crrt_ep[cid][ep] = 1
            elif did in imv_ids and off >= 0 and val > 0:
                imv_ep[cid][ep] = 1
            elif did == 703 and 20 <= val <= 220: map_art[cid][ep].append(val)
            elif did == 706 and 20 <= val <= 220: map_ni[cid][ep].append(val)
            elif did in (707, 724, 708) and 20 <= val <= 250: hr_ep[cid][ep].append(val)
            elif did == 710 and 50 <= val <= 100: spo2_ep[cid][ep].append(val)
            elif did == 2018 and -5 <= val <= 40: cvp_ep[cid][ep].append(val)
            elif did in (2283, 727):
                fv = val * 100.0 if val <= 1.0 else val
                if 21 <= fv <= 100: fio2_ep[cid][ep].append(fv)

    final_set = {cid for cid in shock_set if cid in io_recorded}
    strobe["excluded_incomplete_io"] = int(len(shock_set) - len(final_set))
    strobe["final_septic_shock_stays"] = int(len(final_set))

    rows = []
    for cid in sorted(final_set):
        c = cases[cid]
        cum_bal = 0.0
        last_real_fio2 = np.nan; last_real_fio2_ep = -99
        for ep in range(N_EPOCHS):
            if ep * 6.0 >= c["los_h"]: break
            in_ml = float(in_6h[cid][ep])
            uo_ml = float(uo_6h[cid][ep])
            out_tot = uo_ml + float(drain_6h[cid][ep])
            bal_ml = in_ml - out_tot
            cum_bal += bal_ml
            uo_ml_kg_h = uo_ml / (c["wt_eff"] * 6.0)

            map_v = float(np.median(map_art[cid][ep])) if map_art[cid][ep] else (float(np.median(map_ni[cid][ep])) if map_ni[cid][ep] else np.nan)
            hr_v = float(np.median(hr_ep[cid][ep])) if hr_ep[cid][ep] else np.nan
            spo2_v = float(np.median(spo2_ep[cid][ep])) if spo2_ep[cid][ep] else np.nan
            cvp_v = float(np.median(cvp_ep[cid][ep])) if cvp_ep[cid][ep] else np.nan
            lac_v = float(np.median(lac_ep[cid][ep])) if lac_ep[cid][ep] else np.nan
            pao2_v = float(np.median(pao2_ep[cid][ep])) if pao2_ep[cid][ep] else np.nan
            if fio2_ep[cid][ep]:
                fio2_v = float(np.median(fio2_ep[cid][ep]))
                last_real_fio2 = fio2_v; last_real_fio2_ep = ep; fio2_use = fio2_v
            elif (ep - last_real_fio2_ep) <= 2 and not math.isnan(last_real_fio2):
                fio2_v = np.nan; fio2_use = last_real_fio2
            else:
                fio2_v = np.nan; fio2_use = np.nan
            pf_v = (pao2_v / (fio2_use / 100.0)) if (not math.isnan(pao2_v) and not math.isnan(fio2_use) and fio2_use > 0) else np.nan
            nee_v = float(np.max(vaso_nee_vals[cid][ep])) if vaso_nee_vals[cid][ep] else 0.0

            rows.append({
                "cohort": "SICdb", "stay_id": cid, "epoch": ep, "hour_start": ep * 6,
                "lactate": round(lac_v, 2) if not math.isnan(lac_v) else np.nan,
                "map": round(map_v, 1) if not math.isnan(map_v) else np.nan,
                "hr": round(hr_v, 1) if not math.isnan(hr_v) else np.nan,
                "uop_ml_kg_h": round(uo_ml_kg_h, 3),
                "spo2": round(spo2_v, 1) if not math.isnan(spo2_v) else np.nan,
                "fio2": round(fio2_v, 1) if not math.isnan(fio2_v) else np.nan,
                "pao2": round(pao2_v, 1) if not math.isnan(pao2_v) else np.nan,
                "pf_ratio": round(pf_v, 1) if not math.isnan(pf_v) else np.nan,
                "cvp": round(cvp_v, 1) if not math.isnan(cvp_v) else np.nan,
                "in_fluid_6h_ml": round(in_ml, 1),
                "out_total_6h_ml": round(out_tot, 1),
                "out_uo_6h_ml": round(uo_ml, 1),
                "bal_6h_ml": round(bal_ml, 1),
                "cum_fluid_bal_ml": round(cum_bal, 1),
                "vaso_active": int(vaso_ep[cid][ep]),
                "vaso_dose_6h": round(nee_v, 4),
                "imv_active": int(imv_ep[cid][ep]),
                "crrt_active": int(crrt_ep[cid][ep]),
                "age": c["age"], "sex_male": c["sex_male"],
                "weight_kg": round(c["weight_kg"], 1) if not math.isnan(c["weight_kg"]) else np.nan,
                "chf": c["chf"], "ckd": c["ckd"], "cirrhosis": c["cirrhosis"],
                "copd": c["copd"], "diabetes": c["diabetes"],
                "inf_pulm": c["inf_pulm"], "inf_abd": c["inf_abd"], "inf_uti": c["inf_uti"],
                "saps3": c["saps3"],
                "mort_28d": c["mort_28d"], "mort_hosp": c["mort_hosp"], "mort_icu": c["mort_icu"],
                "icu_los_days": round(c["los_h"] / 24.0, 2),
            })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "sicdb_d2_longitudinal_72h.csv"), index=False)
    strobe["final_epochs"] = int(len(df))

    strobe_path = os.path.join(SUMMARY_DIR, "d2_sicdb_strobe.json")
    s_all = {
        "sicdb_strobe": strobe,
        "sicdb_patients": int(df["stay_id"].nunique()),
        "sicdb_epochs": int(len(df)),
    }
    with open(strobe_path, "w") as f: json.dump(s_all, f, indent=2)

    print(f"SICdb R2 DONE ({time.time()-t0:.1f}s): {df['stay_id'].nunique():,} patients, {len(df):,} epochs", flush=True)
    print("  CVP observed pct:", round(df["cvp"].notna().mean() * 100, 1), "| P/F observed pct:", round(df["pf_ratio"].notna().mean() * 100, 1))
    print("  Min epochs/pt:", int(df.groupby("stay_id")["epoch"].count().min()), "| Med NEE (>0):", round(df[df["vaso_dose_6h"]>0]["vaso_dose_6h"].median(), 3))
    print("  STROBE:", json.dumps(strobe, indent=2))


if __name__ == "__main__":
    extract_sicdb()
