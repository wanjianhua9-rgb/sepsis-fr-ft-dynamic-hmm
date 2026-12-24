#!/usr/bin/env python3
"""
Direction 2: FR-FT Dynamic Hidden Markov Model (HMM) Longitudinal Extraction
Extracts 12 x 6-hour epochs (0-72h) for adult pure septic shock ICU stays from:
  1. MIMIC-IV 3.1 (Primary Derivation Cohort)
  2. eICU-CRD 2.0 (Multicenter US External Validation Cohort, >=80% I/O QC hospitals)

Outputs (patient-level epoch tables to $DERIVED_DIR, counts to $RESULTS_DIR):
  - mimic_d2_longitudinal_72h.csv
  - eicu_d2_longitudinal_72h.csv
  - d2_strobe_counts.json
"""

import os
import gzip
import csv
import json
import time
import math
from collections import defaultdict
from datetime import datetime
import numpy as np
import pandas as pd

from _paths import DERIVED_DIR, RESULTS_DIR, MIMIC_IV_DIR, EICU_CRD_DIR

OUT_DIR = str(DERIVED_DIR)          # patient-level epoch tables (gitignored)
SUMMARY_DIR = str(RESULTS_DIR)      # aggregate STROBE counts
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(SUMMARY_DIR, exist_ok=True)

MIMIC_BASE = str(MIMIC_IV_DIR)
EICU_BASE = str(EICU_CRD_DIR)

N_EPOCHS = 12  # 12 x 6h = 72h


def parse_dt(s):
    if not s:
        return None
    try:
        return datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        try:
            return datetime.strptime(s, "%Y-%m-%d")
        except ValueError:
            return None


def extract_mimic():
    t0 = time.time()
    print("=== [1/2] Extracting MIMIC-IV 3.1 Longitudinal 0-72h Cohort ===", flush=True)
    hosp = os.path.join(MIMIC_BASE, "hosp")
    icu = os.path.join(MIMIC_BASE, "icu")

    counts = {}

    # 1. Patients & admissions
    patients = {}
    with gzip.open(os.path.join(hosp, "patients.csv.gz"), "rt") as f:
        for r in csv.DictReader(f):
            patients[int(r["subject_id"])] = {
                "age": int(r["anchor_age"]),
                "sex_male": 1 if r["gender"] == "M" else 0,
                "dod": parse_dt(r["dod"]),
            }

    adms = {}
    with gzip.open(os.path.join(hosp, "admissions.csv.gz"), "rt") as f:
        for r in csv.DictReader(f):
            adms[int(r["hadm_id"])] = {
                "deathtime": parse_dt(r["deathtime"]),
                "hosp_mort": 1 if r["hospital_expire_flag"] == "1" else 0,
            }

    # 2. Diagnoses (sepsis, comorbidities, exclusions)
    sepsis_hadms = set()
    comorb = defaultdict(lambda: {
        "chf": 0, "ckd": 0, "cirrhosis": 0, "copd": 0, "diabetes": 0,
        "hypertension": 0, "malignancy": 0,
        "inf_pulm": 0, "inf_abd": 0, "inf_uti": 0,
        "excl_hemorrhage": 0, "excl_cardiogenic": 0
    })
    with gzip.open(os.path.join(hosp, "diagnoses_icd.csv.gz"), "rt") as f:
        for r in csv.DictReader(f):
            hid = int(r["hadm_id"])
            c = r["icd_code"].strip().upper()
            v = r["icd_version"]
            if v == "9":
                if c in ("99591", "99592", "78552") or c.startswith("038"): sepsis_hadms.add(hid)
                if c.startswith("428"): comorb[hid]["chf"] = 1
                if c.startswith("585"): comorb[hid]["ckd"] = 1
                if c.startswith(("5712", "5715", "5716")): comorb[hid]["cirrhosis"] = 1
                if c.startswith(("491", "492", "496")): comorb[hid]["copd"] = 1
                if c.startswith("250"): comorb[hid]["diabetes"] = 1
                if c.startswith(("401", "402", "403", "404", "405")): comorb[hid]["hypertension"] = 1
                if c.startswith(("14", "15", "16", "17", "18", "19", "20")): comorb[hid]["malignancy"] = 1
                if c.startswith(("480", "481", "482", "483", "485", "486", "507")): comorb[hid]["inf_pulm"] = 1
                if c.startswith(("567", "540", "562", "575", "5770")): comorb[hid]["inf_abd"] = 1
                if c.startswith(("5990", "590")): comorb[hid]["inf_uti"] = 1
                if c == "78551": comorb[hid]["excl_cardiogenic"] = 1
                if c == "78559": comorb[hid]["excl_hemorrhage"] = 1
            else:
                if c.startswith(("A40", "A41", "R652")): sepsis_hadms.add(hid)
                if c.startswith("I50"): comorb[hid]["chf"] = 1
                if c.startswith("N18"): comorb[hid]["ckd"] = 1
                if c.startswith(("K703", "K74")): comorb[hid]["cirrhosis"] = 1
                if c.startswith("J44"): comorb[hid]["copd"] = 1
                if c.startswith(("E10", "E11")): comorb[hid]["diabetes"] = 1
                if c.startswith(("I10", "I11", "I12", "I13", "I15")): comorb[hid]["hypertension"] = 1
                if c.startswith(("C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9")): comorb[hid]["malignancy"] = 1
                if c.startswith(("J12", "J13", "J14", "J15", "J16", "J18", "J69")): comorb[hid]["inf_pulm"] = 1
                if c.startswith(("K65", "K35", "K57", "K81", "K85")): comorb[hid]["inf_abd"] = 1
                if c.startswith(("N390", "N10")): comorb[hid]["inf_uti"] = 1
                if c == "R570": comorb[hid]["excl_cardiogenic"] = 1
                if c == "R571": comorb[hid]["excl_hemorrhage"] = 1

    # 3. ICU stays screening
    total_icu = 0
    total_sepsis_icu = 0
    first_stays = {}
    with gzip.open(os.path.join(icu, "icustays.csv.gz"), "rt") as f:
        for r in csv.DictReader(f):
            total_icu += 1
            sid, hid = int(r["subject_id"]), int(r["hadm_id"])
            if hid not in sepsis_hadms:
                continue
            total_sepsis_icu += 1
            pinfo = patients.get(sid)
            if not pinfo or pinfo["age"] < 18:
                continue
            intime = parse_dt(r["intime"])
            los = float(r["los"]) if r["los"] else 0.0
            if sid not in first_stays or intime < first_stays[sid]["intime"]:
                first_stays[sid] = {
                    "stay_id": int(r["stay_id"]),
                    "subject_id": sid,
                    "hadm_id": hid,
                    "intime": intime,
                    "icu_los_days": los,
                }

    counts["total_icu_stays"] = total_icu
    counts["sepsis_icu_stays_all"] = total_sepsis_icu
    counts["adult_first_sepsis_stays"] = len(first_stays)

    # Filter LOS >= 24h (1.0 day) for dynamic 0-72h HMM
    stay_los = {v["stay_id"]: v for v in first_stays.values() if v["icu_los_days"] >= 1.0}
    counts["excl_los_lt_24h"] = len(first_stays) - len(stay_los)
    counts["after_los_ge_24h"] = len(stay_los)

    # Exclude cardiogenic/hemorrhagic shock
    stay_map = {}
    excl_comp_shock = 0
    for st, v in stay_los.items():
        cinfo = comorb[v["hadm_id"]]
        if cinfo["excl_cardiogenic"] or cinfo["excl_hemorrhage"]:
            excl_comp_shock += 1
            continue
        stay_map[st] = v
    counts["excl_cardiogenic_hemorrhagic"] = excl_comp_shock
    counts["eligible_sepsis_ge24h"] = len(stay_map)

    stay_ids_set = set(stay_map.keys())
    stay_intime_ts = {k: pd.Timestamp(v["intime"]) for k, v in stay_map.items()}
    print(f"  [1/5] Eligible adult first sepsis ICU stays (LOS>=24h): {len(stay_map):,} ({time.time()-t0:.1f}s)", flush=True)

    # 4. Inputevents: identify vasopressor <=24h (pure septic shock) + 6h fluid input & vaso activity
    vaso_ids = {221906, 221289, 229617, 222315, 221749, 229630, 229632, 221662}
    in_fluid_6h = defaultdict(lambda: np.zeros(N_EPOCHS, dtype=np.float64))
    in_bolus_6h = defaultdict(lambda: np.zeros(N_EPOCHS, dtype=np.float64))
    vaso_epoch = defaultdict(lambda: np.zeros(N_EPOCHS, dtype=np.int8))
    vaso_24h_stays = set()
    weight_kg = {}

    resus_cats = {"02-Fluids (Crystalloids)", "03-IV Fluid Bolus", "04-Fluids (Colloids)"}
    inp_cols = ["stay_id", "starttime", "endtime", "itemid", "amount", "amountuom", "ordercategoryname", "patientweight", "statusdescription"]
    for ch in pd.read_csv(os.path.join(icu, "inputevents.csv.gz"), usecols=inp_cols, chunksize=1_500_000, low_memory=False):
        ch = ch[ch["stay_id"].isin(stay_ids_set) & (ch["statusdescription"] != "Rewritten")]
        if ch.empty:
            continue
        # Weight
        wdf = ch[["stay_id", "patientweight"]].dropna()
        wdf = wdf[(wdf["patientweight"] >= 30) & (wdf["patientweight"] <= 250)].drop_duplicates("stay_id")
        for st, w in zip(wdf["stay_id"].values, wdf["patientweight"].values):
            st = int(st)
            if st not in weight_kg:
                weight_kg[st] = float(w)

        in_ts = ch["stay_id"].map(stay_intime_ts)
        st_h = (pd.to_datetime(ch["starttime"], errors="coerce") - in_ts).dt.total_seconds() / 3600.0
        en_h = (pd.to_datetime(ch["endtime"], errors="coerce") - in_ts).dt.total_seconds() / 3600.0
        ch = ch.assign(st_h=st_h, en_h=en_h)

        # Vasopressors
        vdf = ch[ch["itemid"].isin(vaso_ids) & (ch["st_h"] >= -2.0) & (ch["st_h"] <= 72.0)]
        if not vdf.empty:
            for st, sh, eh in zip(vdf["stay_id"].values, vdf["st_h"].values, vdf["en_h"].values):
                st = int(st)
                if sh <= 24.0:
                    vaso_24h_stays.add(st)
                e0 = max(0, int(sh // 6.0))
                e1 = min(N_EPOCHS - 1, int(max(sh, eh if pd.notna(eh) else sh) // 6.0))
                for e in range(e0, e1 + 1):
                    vaso_epoch[st][e] = 1

        # IV fluids (mL) during [0, 72h)
        fdf = ch[ch["amountuom"].isin(["mL", "ml"]) & (ch["amount"] > 0) & (ch["amount"] <= 10000) & (ch["st_h"] >= 0.0) & (ch["st_h"] < 72.0)]
        if not fdf.empty:
            fdf = fdf.assign(ep=(fdf["st_h"] // 6.0).astype(int).clip(0, N_EPOCHS - 1))
            for (st, ep), val in fdf.groupby(["stay_id", "ep"])["amount"].sum().items():
                in_fluid_6h[int(st)][int(ep)] += float(val)
            bdf = fdf[fdf["ordercategoryname"].isin(resus_cats)]
            if not bdf.empty:
                for (st, ep), val in bdf.groupby(["stay_id", "ep"])["amount"].sum().items():
                    in_bolus_6h[int(st)][int(ep)] += float(val)

    counts["excl_no_vasopressor_24h"] = len(stay_map) - len(vaso_24h_stays)
    shock_stays = {st: stay_map[st] for st in vaso_24h_stays if st in stay_map}
    shock_ids = set(shock_stays.keys())
    shock_hadm_to_stay = {v["hadm_id"]: k for k, v in shock_stays.items()}
    shock_hadms = set(shock_hadm_to_stay.keys())
    counts["pure_septic_shock_stays"] = len(shock_stays)
    print(f"  [2/5] Inputevents done. Pure septic shock (vaso<=24h): {len(shock_stays):,} ({time.time()-t0:.1f}s)", flush=True)

    # 5. Outputevents (total output and urine output) per 6h epoch
    uo_itemids = {226559, 226560, 226561, 226584, 226563, 226564, 226565, 226567, 226557, 226558, 227488, 227489}
    out_total_6h = defaultdict(lambda: np.zeros(N_EPOCHS, dtype=np.float64))
    out_uo_6h = defaultdict(lambda: np.zeros(N_EPOCHS, dtype=np.float64))
    for ch in pd.read_csv(os.path.join(icu, "outputevents.csv.gz"), usecols=["stay_id", "charttime", "itemid", "value"], chunksize=1_500_000):
        ch = ch[ch["stay_id"].isin(shock_ids)]
        if ch.empty:
            continue
        ch["value"] = pd.to_numeric(ch["value"], errors="coerce")
        ch = ch[(ch["value"] > 0) & (ch["value"] <= 5000)]
        dt_h = (pd.to_datetime(ch["charttime"], errors="coerce") - ch["stay_id"].map(stay_intime_ts)).dt.total_seconds() / 3600.0
        ch = ch[(dt_h >= 0.0) & (dt_h < 72.0)].assign(ep=(dt_h[(dt_h >= 0.0) & (dt_h < 72.0)] // 6.0).astype(int).clip(0, N_EPOCHS - 1))
        if ch.empty:
            continue
        for (st, ep), val in ch.groupby(["stay_id", "ep"])["value"].sum().items():
            out_total_6h[int(st)][int(ep)] += float(val)
        uch = ch[ch["itemid"].isin(uo_itemids)]
        if not uch.empty:
            for (st, ep), val in uch.groupby(["stay_id", "ep"])["value"].sum().items():
                out_uo_6h[int(st)][int(ep)] += float(val)

    print(f"  [3/5] Outputevents done ({time.time()-t0:.1f}s)", flush=True)

    # 6. Labevents: lactate, pao2, creatinine, ntprobnp across [-6h, 72h)
    lab_ids = {50813, 50821, 50912, 50963}
    lac_ep = defaultdict(lambda: [[] for _ in range(N_EPOCHS)])
    pao2_ep = defaultdict(lambda: [[] for _ in range(N_EPOCHS)])
    cr_base = {}
    cr_7d_max = {}
    bnp_72h = {}

    for ch in pd.read_csv(
        os.path.join(hosp, "labevents.csv.gz"),
        usecols=["hadm_id", "itemid", "charttime", "valuenum"],
        dtype={"itemid": "int32", "valuenum": "float32"},
        chunksize=4_000_000,
    ):
        ch = ch[ch["itemid"].isin(lab_ids) & ch["hadm_id"].isin(shock_hadms) & ch["valuenum"].notna()]
        if ch.empty:
            continue
        st_ser = ch["hadm_id"].astype("int64").map(shock_hadm_to_stay)
        dt_h = (pd.to_datetime(ch["charttime"], errors="coerce") - st_ser.map(stay_intime_ts)).dt.total_seconds() / 3600.0
        ch = ch.assign(stay_id=st_ser, dt_h=dt_h)

        # Lactate [-6, 72)
        lch = ch[(ch["itemid"] == 50813) & (ch["dt_h"] >= -6.0) & (ch["dt_h"] < 72.0) & (ch["valuenum"] > 0) & (ch["valuenum"] <= 35)]
        for st, dh, val in zip(lch["stay_id"].values, lch["dt_h"].values, lch["valuenum"].values):
            ep = 0 if dh < 0 else min(N_EPOCHS - 1, int(dh // 6.0))
            lac_ep[int(st)][ep].append(float(val))

        # PaO2 [-6, 72)
        pch = ch[(ch["itemid"] == 50821) & (ch["dt_h"] >= -6.0) & (ch["dt_h"] < 72.0) & (ch["valuenum"] >= 20) & (ch["valuenum"] <= 600)]
        for st, dh, val in zip(pch["stay_id"].values, pch["dt_h"].values, pch["valuenum"].values):
            ep = 0 if dh < 0 else min(N_EPOCHS - 1, int(dh // 6.0))
            pao2_ep[int(st)][ep].append(float(val))

        # Creatinine base [-12, 6] and 7d peak [12, 168]
        crch = ch[(ch["itemid"] == 50912) & (ch["valuenum"] > 0) & (ch["valuenum"] <= 25)]
        crb = crch[(crch["dt_h"] >= -12.0) & (crch["dt_h"] <= 6.0)]
        for st, dh, val in zip(crb["stay_id"].values, crb["dt_h"].values, crb["valuenum"].values):
            st = int(st)
            dist = abs(float(dh))
            if st not in cr_base or dist < cr_base[st][0]:
                cr_base[st] = (dist, float(val))
        cr7 = crch[(crch["dt_h"] >= 12.0) & (crch["dt_h"] <= 168.0)]
        for st, val in cr7.groupby("stay_id")["valuenum"].max().items():
            st = int(st)
            if st not in cr_7d_max or float(val) > cr_7d_max[st]:
                cr_7d_max[st] = float(val)

        # NT-proBNP [-24, 72]
        bch = ch[(ch["itemid"] == 50963) & (ch["dt_h"] >= -24.0) & (ch["dt_h"] <= 72.0) & (ch["valuenum"] > 0)]
        for st, val in bch.groupby("stay_id")["valuenum"].max().items():
            st = int(st)
            if st not in bnp_72h or float(val) > bnp_72h[st]:
                bnp_72h[st] = float(val)

    print(f"  [4/5] Labevents done ({time.time()-t0:.1f}s)", flush=True)

    # 7. Chartevents: MAP, HR, SpO2, FiO2, CVP across [-2h, 72h)
    vital_map = {
        220045: "hr",
        220052: "map", 220181: "map", 225312: "map",
        220277: "spo2",
        223835: "fio2",
        220074: "cvp",
        226512: "wt_kg",
    }
    ce_ids = set(vital_map.keys())
    ce_vals = {
        "map": defaultdict(lambda: [[] for _ in range(N_EPOCHS)]),
        "hr": defaultdict(lambda: [[] for _ in range(N_EPOCHS)]),
        "spo2": defaultdict(lambda: [[] for _ in range(N_EPOCHS)]),
        "fio2": defaultdict(lambda: [[] for _ in range(N_EPOCHS)]),
        "cvp": defaultdict(lambda: [[] for _ in range(N_EPOCHS)]),
    }

    ce_chunks = 0
    for ch in pd.read_csv(
        os.path.join(icu, "chartevents.csv.gz"),
        usecols=["stay_id", "charttime", "itemid", "valuenum"],
        dtype={"stay_id": "int32", "itemid": "int32", "valuenum": "float32"},
        chunksize=5_000_000,
    ):
        ce_chunks += 1
        ch = ch[ch["stay_id"].isin(shock_ids) & ch["itemid"].isin(ce_ids) & ch["valuenum"].notna()]
        if ch.empty:
            continue
        dt_h = (pd.to_datetime(ch["charttime"], errors="coerce") - ch["stay_id"].map(stay_intime_ts)).dt.total_seconds() / 3600.0
        mask = (dt_h >= -2.0) & (dt_h < 72.0)
        ch = ch[mask].assign(dt_h=dt_h[mask])
        if ch.empty:
            continue
        for st, iid, dh, val in zip(ch["stay_id"].values, ch["itemid"].values, ch["dt_h"].values, ch["valuenum"].values):
            st = int(st)
            val = float(val)
            vn = vital_map[int(iid)]
            if vn == "wt_kg":
                if 30 <= val <= 250 and st not in weight_kg:
                    weight_kg[st] = val
                continue
            if vn == "hr" and not (20 <= val <= 250): continue
            if vn == "map" and not (20 <= val <= 220): continue
            if vn == "spo2" and not (50 <= val <= 100): continue
            if vn == "cvp" and not (-5 <= val <= 40): continue
            if vn == "fio2":
                if val <= 1.0:
                    val *= 100.0
                if not (21 <= val <= 100):
                    continue
            ep = 0 if dh < 0 else min(N_EPOCHS - 1, int(dh // 6.0))
            ce_vals[vn][st][ep].append(val)

        if ce_chunks % 20 == 0:
            print(f"    chartevents progress: {ce_chunks*5}M rows ({time.time()-t0:.1f}s)", flush=True)

    print(f"  [5/5] Chartevents done ({ce_chunks} chunks, {time.time()-t0:.1f}s)", flush=True)

    # 8. Assemble longitudinal table (stay_id x 12 epochs)
    rows = []
    for st, info in shock_stays.items():
        sid, hid = info["subject_id"], info["hadm_id"]
        pinfo = patients[sid]
        ainfo = adms.get(hid, {})
        cinfo = comorb[hid]
        wt = weight_kg.get(st, np.nan)
        wt_eff = wt if (wt and not math.isnan(wt)) else 80.0

        death_dt = ainfo.get("deathtime") or pinfo.get("dod")
        mort_28d = 0
        if death_dt and info["intime"]:
            if (death_dt - info["intime"]).total_seconds() / 86400.0 <= 28.0:
                mort_28d = 1
        elif ainfo.get("hosp_mort") == 1:
            mort_28d = 1

        cr0 = cr_base[st][1] if st in cr_base else np.nan
        cr7 = cr_7d_max.get(st, np.nan)
        aki_7d = np.nan
        if not math.isnan(cr0) and not math.isnan(cr7) and cr0 > 0:
            aki_7d = 1 if (cr7 >= cr0 * 1.5 or (cr7 - cr0) >= 0.3) else 0

        los_h = info["icu_los_days"] * 24.0
        cum_bal = 0.0
        last_fio2 = 40.0  # fallback room/mild O2 only if never recorded

        for ep in range(N_EPOCHS):
            if ep * 6.0 >= los_h:
                break
            in_ml = float(in_fluid_6h[st][ep])
            bolus_ml = float(in_bolus_6h[st][ep])
            out_ml = float(out_total_6h[st][ep])
            uo_ml = float(out_uo_6h[st][ep])
            bal_ml = in_ml - out_ml
            cum_bal += bal_ml
            uo_ml_kg_h = uo_ml / (wt_eff * 6.0)

            map_v = float(np.median(ce_vals["map"][st][ep])) if ce_vals["map"][st][ep] else np.nan
            hr_v = float(np.median(ce_vals["hr"][st][ep])) if ce_vals["hr"][st][ep] else np.nan
            spo2_v = float(np.median(ce_vals["spo2"][st][ep])) if ce_vals["spo2"][st][ep] else np.nan
            cvp_v = float(np.median(ce_vals["cvp"][st][ep])) if ce_vals["cvp"][st][ep] else np.nan
            if ce_vals["fio2"][st][ep]:
                fio2_v = float(np.median(ce_vals["fio2"][st][ep]))
                last_fio2 = fio2_v
            else:
                fio2_v = np.nan
            lac_v = float(np.median(lac_ep[st][ep])) if lac_ep[st][ep] else np.nan
            pao2_v = float(np.median(pao2_ep[st][ep])) if pao2_ep[st][ep] else np.nan

            pf_v = (pao2_v / ((fio2_v if not math.isnan(fio2_v) else last_fio2) / 100.0)) if not math.isnan(pao2_v) else np.nan
            sf_v = (spo2_v / (fio2_v / 100.0)) if (not math.isnan(spo2_v) and not math.isnan(fio2_v) and fio2_v > 0) else np.nan

            rows.append({
                "cohort": "MIMIC-IV",
                "stay_id": st,
                "epoch": ep,
                "hour_start": ep * 6,
                "lactate": round(lac_v, 2) if not math.isnan(lac_v) else np.nan,
                "map": round(map_v, 1) if not math.isnan(map_v) else np.nan,
                "hr": round(hr_v, 1) if not math.isnan(hr_v) else np.nan,
                "uop_ml_kg_h": round(uo_ml_kg_h, 3),
                "spo2": round(spo2_v, 1) if not math.isnan(spo2_v) else np.nan,
                "fio2": round(fio2_v, 1) if not math.isnan(fio2_v) else np.nan,
                "pao2": round(pao2_v, 1) if not math.isnan(pao2_v) else np.nan,
                "pf_ratio": round(pf_v, 1) if not math.isnan(pf_v) else np.nan,
                "sf_ratio": round(sf_v, 1) if not math.isnan(sf_v) else np.nan,
                "cvp": round(cvp_v, 1) if not math.isnan(cvp_v) else np.nan,
                "in_fluid_6h_ml": round(in_ml, 1),
                "in_bolus_6h_ml": round(bolus_ml, 1),
                "out_total_6h_ml": round(out_ml, 1),
                "bal_6h_ml": round(bal_ml, 1),
                "cum_fluid_bal_ml": round(cum_bal, 1),
                "vaso_active": int(vaso_epoch[st][ep]),
                "age": pinfo["age"],
                "sex_male": pinfo["sex_male"],
                "weight_kg": round(wt, 1) if not math.isnan(wt) else np.nan,
                "chf": cinfo["chf"], "ckd": cinfo["ckd"], "cirrhosis": cinfo["cirrhosis"],
                "copd": cinfo["copd"], "diabetes": cinfo["diabetes"],
                "inf_pulm": cinfo["inf_pulm"], "inf_abd": cinfo["inf_abd"], "inf_uti": cinfo["inf_uti"],
                "ntprobnp_72h": round(bnp_72h[st], 1) if st in bnp_72h else np.nan,
                "mort_28d": mort_28d,
                "mort_hosp": ainfo.get("hosp_mort", 0),
                "aki_7d": aki_7d,
                "icu_los_days": round(info["icu_los_days"], 2),
            })

    df = pd.DataFrame(rows)
    out_csv = os.path.join(OUT_DIR, "mimic_d2_longitudinal_72h.csv")
    df.to_csv(out_csv, index=False)
    print(f"MIMIC-IV DONE: {df['stay_id'].nunique():,} patients, {len(df):,} epochs ({time.time()-t0:.1f}s)", flush=True)
    return counts, df


def extract_eicu():
    t0 = time.time()
    print("\n=== [2/2] Extracting eICU-CRD 2.0 Longitudinal 0-72h Cohort ===", flush=True)
    root = EICU_BASE
    counts = {}

    sepsis_ids = set()
    diag_flags = defaultdict(lambda: {
        "chf": 0, "ckd": 0, "cirrhosis": 0, "copd": 0, "diabetes": 0,
        "inf_pulm": 0, "inf_abd": 0, "inf_uti": 0,
        "excl_cardiogenic": 0, "excl_hemorrhage": 0
    })
    with gzip.open(os.path.join(root, "diagnosis.csv.gz"), "rt", errors="ignore") as f:
        for r in csv.DictReader(f):
            pid = int(r["patientunitstayid"])
            ds = r["diagnosisstring"].lower()
            if "sepsis" in ds or "septic" in ds:
                sepsis_ids.add(pid)
            if "pulmonary" in ds or "pneumonia" in ds: diag_flags[pid]["inf_pulm"] = 1
            if "gi" in ds or "abdominal" in ds or "peritonitis" in ds or "cholangitis" in ds: diag_flags[pid]["inf_abd"] = 1
            if "renal" in ds or "uti" in ds or "urinary" in ds or "pyelonephritis" in ds: diag_flags[pid]["inf_uti"] = 1
            if "cardiogenic shock" in ds: diag_flags[pid]["excl_cardiogenic"] = 1
            if "hemorrhagic shock" in ds or "hypovolemic shock|hemorrhage" in ds: diag_flags[pid]["excl_hemorrhage"] = 1

    total_eicu_stays = 0
    first_stays = {}
    with gzip.open(os.path.join(root, "patient.csv.gz"), "rt", errors="ignore") as f:
        for r in csv.DictReader(f):
            total_eicu_stays += 1
            pid = int(r["patientunitstayid"])
            if pid not in sepsis_ids:
                continue
            age_s = r["age"].strip()
            age = 90 if age_s == "> 89" else (int(age_s) if age_s.isdigit() else 0)
            if age < 18:
                continue
            los_min = float(r["unitdischargeoffset"]) if r["unitdischargeoffset"] else 0.0
            upid = r["uniquepid"]
            visit_num = int(r["unitvisitnumber"]) if r["unitvisitnumber"].isdigit() else 1
            if upid not in first_stays or visit_num < first_stays[upid]["visit_num"]:
                apdx = r["apacheadmissiondx"].lower()
                if "pulmonary" in apdx or "pneumonia" in apdx: diag_flags[pid]["inf_pulm"] = 1
                if "gi" in apdx or "abdominal" in apdx: diag_flags[pid]["inf_abd"] = 1
                if "renal" in apdx or "uti" in apdx or "urinary" in apdx: diag_flags[pid]["inf_uti"] = 1
                hosp_off = float(r["hospitaldischargeoffset"]) if r["hospitaldischargeoffset"] else los_min
                expired = 1 if r["hospitaldischargestatus"] == "Expired" else 0
                mort_28d = 1 if (expired == 1 and hosp_off <= 28 * 1440) else 0
                wt = float(r["admissionweight"]) if r["admissionweight"] else np.nan
                if not (30 <= wt <= 250):
                    wt = np.nan
                first_stays[upid] = {
                    "stay_id": pid, "visit_num": visit_num,
                    "hospital_id": int(r["hospitalid"]),
                    "age": age, "sex_male": 1 if r["gender"] == "Male" else 0,
                    "weight_kg": wt, "los_min": los_min,
                    "mort_hosp": expired, "mort_28d": mort_28d,
                    "icu_los_days": round(los_min / 1440.0, 2),
                }

    counts["total_icu_stays"] = total_eicu_stays
    counts["adult_first_sepsis_stays"] = len(first_stays)

    stays_los = {v["stay_id"]: v for v in first_stays.values() if v["los_min"] >= 1440}
    counts["excl_los_lt_24h"] = len(first_stays) - len(stays_los)

    stays = {}
    excl_cs = 0
    for pid, v in stays_los.items():
        if diag_flags[pid]["excl_cardiogenic"] or diag_flags[pid]["excl_hemorrhage"]:
            excl_cs += 1
            continue
        stays[pid] = v
    counts["excl_cardiogenic_hemorrhagic"] = excl_cs
    counts["eligible_sepsis_ge24h"] = len(stays)
    stay_set = set(stays.keys())

    # Past history comorbidities
    with gzip.open(os.path.join(root, "pastHistory.csv.gz"), "rt", errors="ignore") as f:
        for r in csv.DictReader(f):
            pid = int(r["patientunitstayid"])
            if pid not in stay_set:
                continue
            p = (r["pasthistorypath"] + " " + r["pasthistoryvalue"]).lower()
            if "chf" in p or "congestive heart failure" in p: diag_flags[pid]["chf"] = 1
            if "renal insufficiency" in p or "renal failure" in p or "dialysis" in p: diag_flags[pid]["ckd"] = 1
            if "cirrhosis" in p or "hepatic failure" in p: diag_flags[pid]["cirrhosis"] = 1
            if "copd" in p: diag_flags[pid]["copd"] = 1
            if "diabetes" in p: diag_flags[pid]["diabetes"] = 1

    # Vasopressors
    vaso_kws = ("norepinephrine", "levophed", "epinephrine", "vasopressin", "phenylephrine", "neosynephrine", "dopamine")
    vaso_24h_set = set()
    vaso_ep = defaultdict(lambda: np.zeros(N_EPOCHS, dtype=np.int8))
    with gzip.open(os.path.join(root, "infusionDrug.csv.gz"), "rt", errors="ignore") as f:
        for r in csv.DictReader(f):
            pid = int(r["patientunitstayid"])
            if pid not in stay_set:
                continue
            if any(k in r["drugname"].lower() for k in vaso_kws):
                try:
                    off_h = float(r["infusionoffset"]) / 60.0
                except ValueError:
                    continue
                if -2.0 <= off_h < 72.0:
                    if off_h <= 24.0:
                        vaso_24h_set.add(pid)
                    ep = 0 if off_h < 0 else min(N_EPOCHS - 1, int(off_h // 6.0))
                    vaso_ep[pid][ep] = 1

    counts["excl_no_vasopressor_24h"] = len(stays) - len(vaso_24h_set)
    counts["shock_before_hosp_qc"] = len(vaso_24h_set)

    # IntakeOutput (0-72h) + hospital I/O QC >=80%
    in_6h = defaultdict(lambda: np.zeros(N_EPOCHS, dtype=np.float64))
    out_6h = defaultdict(lambda: np.zeros(N_EPOCHS, dtype=np.float64))
    intake_24h = defaultdict(float)

    for ch in pd.read_csv(
        os.path.join(root, "intakeOutput.csv.gz"),
        usecols=["patientunitstayid", "intakeoutputoffset", "intaketotal", "outputtotal"],
        chunksize=2_000_000,
    ):
        ch = ch[ch["patientunitstayid"].isin(vaso_24h_set)]
        if ch.empty:
            continue
        ch = ch.drop_duplicates(subset=["patientunitstayid", "intakeoutputoffset"])
        ch = ch[(ch["intakeoutputoffset"] >= 0) & (ch["intakeoutputoffset"] < 4320)]
        for pid, off, itot, otot in zip(ch["patientunitstayid"].values, ch["intakeoutputoffset"].values, ch["intaketotal"].values, ch["outputtotal"].values):
            pid = int(pid)
            ep = min(N_EPOCHS - 1, int(off // 360.0))
            if pd.notna(itot) and 0 < itot <= 15000:
                in_6h[pid][ep] += float(itot)
                if off <= 1440:
                    intake_24h[pid] += float(itot)
            if pd.notna(otot) and 0 < otot <= 15000:
                out_6h[pid][ep] += float(otot)

    hosp_tot, hosp_pos = defaultdict(int), defaultdict(int)
    for pid in vaso_24h_set:
        hid = stays[pid]["hospital_id"]
        hosp_tot[hid] += 1
        if intake_24h[pid] > 0:
            hosp_pos[hid] += 1
    good_hosps = {h for h, tot in hosp_tot.items() if tot >= 5 and (hosp_pos[h] / tot) >= 0.80}
    qc_set = {pid for pid in vaso_24h_set if stays[pid]["hospital_id"] in good_hosps}
    counts["excl_hosp_io_qc"] = len(vaso_24h_set) - len(qc_set)
    counts["pure_septic_shock_stays"] = len(qc_set)
    counts["good_hospitals"] = len(good_hosps)
    print(f"  eICU shock after Hospital I/O QC: {len(qc_set):,} stays across {len(good_hosps)} hospitals ({time.time()-t0:.1f}s)", flush=True)

    # Labs: lactate, pao2, fio2 (sometimes in lab.csv.gz)
    lac_ep = defaultdict(lambda: [[] for _ in range(N_EPOCHS)])
    pao2_ep = defaultdict(lambda: [[] for _ in range(N_EPOCHS)])
    fio2_lab_ep = defaultdict(lambda: [[] for _ in range(N_EPOCHS)])
    target_labs = {"lactate", "pao2", "fio2"}
    for ch in pd.read_csv(
        os.path.join(root, "lab.csv.gz"),
        usecols=["patientunitstayid", "labresultoffset", "labname", "labresult"],
        chunksize=3_000_000,
    ):
        ch = ch[ch["patientunitstayid"].isin(qc_set) & ch["labresult"].notna()]
        if ch.empty:
            continue
        ch = ch[(ch["labresultoffset"] >= -360) & (ch["labresultoffset"] < 4320)]
        if ch.empty:
            continue
        ln = ch["labname"].astype(str).str.lower()
        ch = ch[ln.isin(target_labs)].assign(ln=ln[ln.isin(target_labs)])
        for pid, off, lnm, val in zip(ch["patientunitstayid"].values, ch["labresultoffset"].values, ch["ln"].values, ch["labresult"].values):
            pid = int(pid)
            val = float(val)
            ep = 0 if off < 0 else min(N_EPOCHS - 1, int(off // 360.0))
            if lnm == "lactate" and 0 < val <= 35:
                lac_ep[pid][ep].append(val)
            elif lnm == "pao2" and 20 <= val <= 600:
                pao2_ep[pid][ep].append(val)
            elif lnm == "fio2":
                if val <= 1.0:
                    val *= 100.0
                if 21 <= val <= 100:
                    fio2_lab_ep[pid][ep].append(val)

    # Vitals (vitalPeriodic: HR, SpO2, MAP, CVP)
    map_ep = defaultdict(lambda: [[] for _ in range(N_EPOCHS)])
    hr_ep = defaultdict(lambda: [[] for _ in range(N_EPOCHS)])
    spo2_ep = defaultdict(lambda: [[] for _ in range(N_EPOCHS)])
    cvp_ep = defaultdict(lambda: [[] for _ in range(N_EPOCHS)])

    vp_cols = ["patientunitstayid", "observationoffset", "heartrate", "sao2", "systemicmean", "cvp"]
    for ch in pd.read_csv(os.path.join(root, "vitalPeriodic.csv.gz"), usecols=vp_cols, chunksize=5_000_000):
        ch = ch[ch["patientunitstayid"].isin(qc_set)]
        ch = ch[(ch["observationoffset"] >= 0) & (ch["observationoffset"] < 4320)]
        if ch.empty:
            continue
        ch = ch.assign(ep=(ch["observationoffset"] // 360).astype(int).clip(0, N_EPOCHS - 1))
        for (pid, ep), grp in ch.groupby(["patientunitstayid", "ep"]):
            pid, ep = int(pid), int(ep)
            for col, tgt, lo, hi in [
                ("systemicmean", map_ep, 20, 220),
                ("heartrate", hr_ep, 20, 250),
                ("sao2", spo2_ep, 50, 100),
                ("cvp", cvp_ep, -5, 40),
            ]:
                s = grp[col].dropna()
                s = s[(s >= lo) & (s <= hi)]
                if not s.empty:
                    tgt[pid][ep].append(float(s.median()))

    # Supplement MAP with vitalAperiodic if missing
    va_cols = ["patientunitstayid", "observationoffset", "noninvasivemean"]
    for ch in pd.read_csv(os.path.join(root, "vitalAperiodic.csv.gz"), usecols=va_cols, chunksize=3_000_000):
        ch = ch[ch["patientunitstayid"].isin(qc_set) & ch["noninvasivemean"].notna()]
        ch = ch[(ch["observationoffset"] >= 0) & (ch["observationoffset"] < 4320)]
        if ch.empty:
            continue
        ch = ch[(ch["noninvasivemean"] >= 20) & (ch["noninvasivemean"] <= 220)]
        ch = ch.assign(ep=(ch["observationoffset"] // 360).astype(int).clip(0, N_EPOCHS - 1))
        for (pid, ep), val in ch.groupby(["patientunitstayid", "ep"])["noninvasivemean"].median().items():
            pid, ep = int(pid), int(ep)
            if not map_ep[pid][ep]:
                map_ep[pid][ep].append(float(val))

    print(f"  eICU vitals & labs parsed ({time.time()-t0:.1f}s)", flush=True)

    rows = []
    for pid in qc_set:
        st = stays[pid]
        fl = diag_flags[pid]
        wt = st["weight_kg"]
        wt_eff = wt if (wt and not math.isnan(wt)) else 80.0
        los_h = st["los_min"] / 60.0
        cum_bal = 0.0
        last_fio2 = 40.0

        for ep in range(N_EPOCHS):
            if ep * 6.0 >= los_h:
                break
            in_ml = float(in_6h[pid][ep])
            out_ml = float(out_6h[pid][ep])
            bal_ml = in_ml - out_ml
            cum_bal += bal_ml
            uo_ml_kg_h = out_ml / (wt_eff * 6.0)

            map_v = float(np.median(map_ep[pid][ep])) if map_ep[pid][ep] else np.nan
            hr_v = float(np.median(hr_ep[pid][ep])) if hr_ep[pid][ep] else np.nan
            spo2_v = float(np.median(spo2_ep[pid][ep])) if spo2_ep[pid][ep] else np.nan
            cvp_v = float(np.median(cvp_ep[pid][ep])) if cvp_ep[pid][ep] else np.nan
            lac_v = float(np.median(lac_ep[pid][ep])) if lac_ep[pid][ep] else np.nan
            pao2_v = float(np.median(pao2_ep[pid][ep])) if pao2_ep[pid][ep] else np.nan
            if fio2_lab_ep[pid][ep]:
                fio2_v = float(np.median(fio2_lab_ep[pid][ep]))
                last_fio2 = fio2_v
            else:
                fio2_v = np.nan

            pf_v = (pao2_v / ((fio2_v if not math.isnan(fio2_v) else last_fio2) / 100.0)) if not math.isnan(pao2_v) else np.nan
            sf_v = (spo2_v / (fio2_v / 100.0)) if (not math.isnan(spo2_v) and not math.isnan(fio2_v) and fio2_v > 0) else np.nan

            rows.append({
                "cohort": "eICU-CRD",
                "stay_id": pid,
                "hospital_id": st["hospital_id"],
                "epoch": ep,
                "hour_start": ep * 6,
                "lactate": round(lac_v, 2) if not math.isnan(lac_v) else np.nan,
                "map": round(map_v, 1) if not math.isnan(map_v) else np.nan,
                "hr": round(hr_v, 1) if not math.isnan(hr_v) else np.nan,
                "uop_ml_kg_h": round(uo_ml_kg_h, 3),
                "spo2": round(spo2_v, 1) if not math.isnan(spo2_v) else np.nan,
                "fio2": round(fio2_v, 1) if not math.isnan(fio2_v) else np.nan,
                "pao2": round(pao2_v, 1) if not math.isnan(pao2_v) else np.nan,
                "pf_ratio": round(pf_v, 1) if not math.isnan(pf_v) else np.nan,
                "sf_ratio": round(sf_v, 1) if not math.isnan(sf_v) else np.nan,
                "cvp": round(cvp_v, 1) if not math.isnan(cvp_v) else np.nan,
                "in_fluid_6h_ml": round(in_ml, 1),
                "out_total_6h_ml": round(out_ml, 1),
                "bal_6h_ml": round(bal_ml, 1),
                "cum_fluid_bal_ml": round(cum_bal, 1),
                "vaso_active": int(vaso_ep[pid][ep]),
                "age": st["age"],
                "sex_male": st["sex_male"],
                "weight_kg": round(wt, 1) if not math.isnan(wt) else np.nan,
                "chf": fl["chf"], "ckd": fl["ckd"], "cirrhosis": fl["cirrhosis"],
                "copd": fl["copd"], "diabetes": fl["diabetes"],
                "inf_pulm": fl["inf_pulm"], "inf_abd": fl["inf_abd"], "inf_uti": fl["inf_uti"],
                "mort_28d": st["mort_28d"],
                "mort_hosp": st["mort_hosp"],
                "icu_los_days": st["icu_los_days"],
            })

    df = pd.DataFrame(rows)
    out_csv = os.path.join(OUT_DIR, "eicu_d2_longitudinal_72h.csv")
    df.to_csv(out_csv, index=False)
    print(f"eICU-CRD DONE: {df['stay_id'].nunique():,} patients, {len(df):,} epochs ({time.time()-t0:.1f}s)", flush=True)
    return counts, df


def main():
    t_all = time.time()
    m_counts, m_df = extract_mimic()
    e_counts, e_df = extract_eicu()
    summary = {
        "mimic_strobe": m_counts,
        "eicu_strobe": e_counts,
        "mimic_epochs": int(len(m_df)),
        "mimic_patients": int(m_df["stay_id"].nunique()),
        "eicu_epochs": int(len(e_df)),
        "eicu_patients": int(e_df["stay_id"].nunique()),
    }
    with open(os.path.join(SUMMARY_DIR, "d2_strobe_counts.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== ALL DONE ===", f"Total time: {time.time()-t_all:.1f}s")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
