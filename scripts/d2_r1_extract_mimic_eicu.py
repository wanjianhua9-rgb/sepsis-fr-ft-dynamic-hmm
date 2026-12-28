#!/usr/bin/env python3
"""
Round 1 Upgraded Longitudinal Extractor (MIMIC-IV 3.1 + eICU-CRD 2.0)
Fixes Critical Care Review Round 1 EHR measurement issues:
  1. MIMIC-IV IV Fluid Intake: Excludes Enteral Nutrition (13), Oral/Gastric (14),
     Supplements (15), and Pre-Admission/OR (16); prorates continuous infusions
     proportionally across overlapping 6-h epochs [st_h, en_h]. Separates strict
     IV resuscitation boluses (03-IV Fluid Bolus) vs IV maintenance/carrier infusions.
  2. eICU-CRD Urine Output & IV Intake: Uses item-level cellpath/cellvaluenumeric to
     isolate true urinary output (vs stool/chest-tube/dialysis ultrafiltrate) and
     true IV fluid intake (excluding P.O./enteral/tube-feeding flushes).
  3. FiO2 & PaO2/FiO2: Extracts real FiO2 from eICU respiratoryCharting.csv.gz and
     lab.csv.gz; eliminates artificial 40% FiO2 fallback fabrication in both cohorts.
  4. Time-Varying Shock Severity & Organ Support: Extracts Norepinephrine-Equivalent
     dose (Kotani 2023 Crit Care NEE, mcg/kg/min), IMV active flag, and CRRT active flag.
  5. Exact ICU Death Timing: Distinguishes ICU death in epoch t from post-ICU ward death.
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

OUT_DIR = str(DERIVED_DIR)       # patient-level 72-h epochs (git-ignored)
SUMMARY_DIR = str(RESULTS_DIR)   # aggregate STROBE counts
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(SUMMARY_DIR, exist_ok=True)

MIMIC_BASE = str(MIMIC_IV_DIR)
EICU_BASE = str(EICU_CRD_DIR)

N_EPOCHS = 12  # 12 x 6h = 72h


def parse_dt(s):
    if not s:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    return None


def overlap_frac(sh, eh, e):
    """Fraction of [sh, eh] falling inside epoch [6e, 6(e+1))."""
    b0, b1 = 6.0 * e, 6.0 * (e + 1)
    if eh <= sh + 1e-6:
        return 1.0 if (b0 <= sh < b1) else 0.0
    ov = min(eh, b1) - max(sh, b0)
    return max(0.0, ov) / (eh - sh)


def mimic_nee(itemid, rate, rateuom, wt):
    """Kotani et al. (Crit Care 2023) Norepinephrine Equivalent (mcg/kg/min)."""
    if rate is None or math.isnan(rate) or rate <= 0:
        return 0.0
    u = str(rateuom).lower()
    r = float(rate)
    if itemid == 222315:  # Vasopressin
        if "hour" in u or "/hr" in u:
            r_umin = r / 60.0
        else:
            r_umin = r
        return min(max(r_umin * 2.5, 0.0), 2.0)
    if "mg/kg/min" in u:
        r *= 1000.0
    elif "mcg/min" in u and "/kg/" not in u:
        r = r / max(wt, 30.0)
    elif "mcg/kg/hr" in u or "mcg/kg/hour" in u:
        r = r / 60.0
    elif "mcg/kg/min" not in u:
        return 0.0

    if itemid in (221906, 221289, 229617):  # NE, Epi
        val = r * 1.0
    elif itemid in (221749, 229630, 229632):  # Phenylephrine
        val = r * 0.1
    elif itemid == 221662:  # Dopamine
        val = r * 0.01
    else:
        val = 0.0
    return min(max(val, 0.0), 3.0)


def extract_mimic():
    t0 = time.time()
    print("=== [1/2] Round 1 Re-Extracting MIMIC-IV 3.1 ===", flush=True)
    hosp = os.path.join(MIMIC_BASE, "hosp")
    icu = os.path.join(MIMIC_BASE, "icu")
    counts = {}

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
            outtime = parse_dt(r["outtime"])
            los = float(r["los"]) if r["los"] else 0.0
            if sid not in first_stays or intime < first_stays[sid]["intime"]:
                first_stays[sid] = {
                    "stay_id": int(r["stay_id"]),
                    "subject_id": sid,
                    "hadm_id": hid,
                    "intime": intime,
                    "outtime": outtime,
                    "icu_los_days": los,
                }

    counts["total_icu_stays"] = total_icu
    counts["sepsis_icu_stays_all"] = total_sepsis_icu
    counts["adult_first_sepsis_stays"] = len(first_stays)

    stay_los = {v["stay_id"]: v for v in first_stays.values() if v["icu_los_days"] >= 1.0}
    counts["excl_los_lt_24h"] = len(first_stays) - len(stay_los)
    counts["after_los_ge_24h"] = len(stay_los)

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
    print(f"  [1/6] Eligible adult first sepsis stays: {len(stay_map):,} ({time.time()-t0:.1f}s)", flush=True)

    # Inputevents: Prorated IV fluids (excluding enteral/oral/supplements/pre-ICU) + NEE vasopressor dose!
    IV_CATS = {
        "01-Drips", "02-Fluids (Crystalloids)", "03-IV Fluid Bolus", "04-Fluids (Colloids)",
        "05-Med Bolus", "07-Blood Products", "08-Antibiotics (IV)", "10-Prophylaxis (IV)",
        "12-Parenteral Nutrition"
    }
    ENTERAL_CATS = {"13-Enteral Nutrition", "14-Oral/Gastric Intake", "15-Supplements"}
    RESUS_CATS = {"02-Fluids (Crystalloids)", "03-IV Fluid Bolus", "04-Fluids (Colloids)"}
    vaso_ids = {221906, 221289, 229617, 222315, 221749, 229630, 229632, 221662}

    in_iv_6h = defaultdict(lambda: np.zeros(N_EPOCHS, dtype=np.float64))
    in_bolus_strict_6h = defaultdict(lambda: np.zeros(N_EPOCHS, dtype=np.float64))
    in_resus_6h = defaultdict(lambda: np.zeros(N_EPOCHS, dtype=np.float64))
    in_ent_6h = defaultdict(lambda: np.zeros(N_EPOCHS, dtype=np.float64))
    vaso_epoch = defaultdict(lambda: np.zeros(N_EPOCHS, dtype=np.int8))
    vaso_nee_vals = defaultdict(lambda: [[] for _ in range(N_EPOCHS)])
    vaso_24h_stays = set()
    weight_kg = {}

    inp_cols = ["stay_id", "starttime", "endtime", "itemid", "amount", "amountuom",
                "rate", "rateuom", "ordercategoryname", "patientweight", "statusdescription"]
    for ch in pd.read_csv(os.path.join(icu, "inputevents.csv.gz"), usecols=inp_cols, chunksize=1_500_000, low_memory=False):
        ch = ch[ch["stay_id"].isin(stay_ids_set) & (ch["statusdescription"] != "Rewritten")]
        if ch.empty:
            continue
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
        vdf = ch[ch["itemid"].isin(vaso_ids) & (ch["st_h"] >= -2.0) & (ch["st_h"] < 72.0)]
        if not vdf.empty:
            for st, iid, sh, eh, rt, ru, pw in zip(
                vdf["stay_id"].values, vdf["itemid"].values, vdf["st_h"].values, vdf["en_h"].values,
                vdf["rate"].values, vdf["rateuom"].values, vdf["patientweight"].values
            ):
                st = int(st)
                if sh <= 24.0:
                    vaso_24h_stays.add(st)
                eh_use = eh if (pd.notna(eh) and eh >= sh) else sh
                wt_u = float(pw) if (pd.notna(pw) and 30 <= pw <= 250) else weight_kg.get(st, 80.0)
                nee = mimic_nee(int(iid), rt, ru, wt_u)
                e0 = max(0, int(sh // 6.0))
                e1 = min(N_EPOCHS - 1, int(eh_use // 6.0))
                for e in range(e0, e1 + 1):
                    vaso_epoch[st][e] = 1
                    if nee > 0:
                        vaso_nee_vals[st][e].append(nee)

        # Prorated fluids overlapping [0, 72h)
        fdf = ch[ch["amountuom"].isin(["mL", "ml"]) & (ch["amount"] > 0) & (ch["amount"] <= 10000) & (ch["en_h"] > 0.0) & (ch["st_h"] < 72.0)]
        if not fdf.empty:
            for st, sh, eh, amt, cat in zip(
                fdf["stay_id"].values, fdf["st_h"].values, fdf["en_h"].values,
                fdf["amount"].values, fdf["ordercategoryname"].values
            ):
                st = int(st)
                sh_c = float(sh)
                eh_c = float(eh) if (pd.notna(eh) and eh >= sh_c) else sh_c
                amt = float(amt)
                is_iv = cat in IV_CATS
                is_ent = cat in ENTERAL_CATS
                if not is_iv and not is_ent:
                    continue  # skips 16-Pre Admission/Non-ICU!
                e0 = max(0, int(max(0.0, sh_c) // 6.0))
                e1 = min(N_EPOCHS - 1, int(min(71.999, eh_c) // 6.0))
                for e in range(e0, e1 + 1):
                    fr = overlap_frac(sh_c, eh_c, e)
                    if fr <= 0:
                        continue
                    v_ep = amt * fr
                    if is_iv:
                        in_iv_6h[st][e] += v_ep
                        if cat == "03-IV Fluid Bolus":
                            in_bolus_strict_6h[st][e] += v_ep
                        if cat in RESUS_CATS:
                            in_resus_6h[st][e] += v_ep
                    elif is_ent:
                        in_ent_6h[st][e] += v_ep

    counts["excl_no_vasopressor_24h"] = len(stay_map) - len(vaso_24h_stays)
    shock_stays = {st: stay_map[st] for st in vaso_24h_stays if st in stay_map}
    shock_ids = set(shock_stays.keys())
    shock_hadm_to_stay = {v["hadm_id"]: k for k, v in shock_stays.items()}
    shock_hadms = set(shock_hadm_to_stay.keys())
    counts["pure_septic_shock_stays"] = len(shock_stays)
    print(f"  [2/6] Inputevents done. Pure septic shock: {len(shock_stays):,} ({time.time()-t0:.1f}s)", flush=True)

    # Procedureevents: IMV (225792) & CRRT (225802, 225803, 225809)
    imv_epoch = defaultdict(lambda: np.zeros(N_EPOCHS, dtype=np.int8))
    crrt_epoch = defaultdict(lambda: np.zeros(N_EPOCHS, dtype=np.int8))
    crrt_ids = {225802, 225803, 225809}
    for ch in pd.read_csv(os.path.join(icu, "procedureevents.csv.gz"), usecols=["stay_id", "starttime", "endtime", "itemid"], chunksize=500_000):
        ch = ch[ch["stay_id"].isin(shock_ids) & ch["itemid"].isin({225792} | crrt_ids)]
        if ch.empty:
            continue
        in_ts = ch["stay_id"].map(stay_intime_ts)
        sh = (pd.to_datetime(ch["starttime"], errors="coerce") - in_ts).dt.total_seconds() / 3600.0
        eh = (pd.to_datetime(ch["endtime"], errors="coerce") - in_ts).dt.total_seconds() / 3600.0
        for st, iid, s_v, e_v in zip(ch["stay_id"].values, ch["itemid"].values, sh.values, eh.values):
            st = int(st)
            if pd.isna(s_v): continue
            e_v = float(e_v) if (pd.notna(e_v) and e_v >= s_v) else float(s_v) + 1.0
            if e_v <= 0 or s_v >= 72.0: continue
            e0 = max(0, int(max(0.0, s_v) // 6.0))
            e1 = min(N_EPOCHS - 1, int(min(71.999, e_v) // 6.0))
            tgt = imv_epoch if int(iid) == 225792 else crrt_epoch
            for e in range(e0, e1 + 1):
                tgt[st][e] = 1

    # Outputevents (total output and urine output)
    uo_itemids = {226559, 226560, 226561, 226584, 226563, 226564, 226565, 226567, 226557, 226558, 227488, 227489}
    out_total_6h = defaultdict(lambda: np.zeros(N_EPOCHS, dtype=np.float64))
    out_uo_6h = defaultdict(lambda: np.zeros(N_EPOCHS, dtype=np.float64))
    for ch in pd.read_csv(os.path.join(icu, "outputevents.csv.gz"), usecols=["stay_id", "charttime", "itemid", "value"], chunksize=1_500_000):
        ch = ch[ch["stay_id"].isin(shock_ids)]
        if ch.empty: continue
        ch["value"] = pd.to_numeric(ch["value"], errors="coerce")
        ch = ch[(ch["value"] > 0) & (ch["value"] <= 5000)]
        dt_h = (pd.to_datetime(ch["charttime"], errors="coerce") - ch["stay_id"].map(stay_intime_ts)).dt.total_seconds() / 3600.0
        ch = ch[(dt_h >= 0.0) & (dt_h < 72.0)].assign(ep=(dt_h[(dt_h >= 0.0) & (dt_h < 72.0)] // 6.0).astype(int).clip(0, N_EPOCHS - 1))
        if ch.empty: continue
        for (st, ep), val in ch.groupby(["stay_id", "ep"])["value"].sum().items():
            out_total_6h[int(st)][int(ep)] += float(val)
        uch = ch[ch["itemid"].isin(uo_itemids)]
        if not uch.empty:
            for (st, ep), val in uch.groupby(["stay_id", "ep"])["value"].sum().items():
                out_uo_6h[int(st)][int(ep)] += float(val)

    print(f"  [3/6] Outputevents & procedures done ({time.time()-t0:.1f}s)", flush=True)

    # Labevents
    lab_ids = {50813, 50821, 50912, 50963}
    lac_ep = defaultdict(lambda: [[] for _ in range(N_EPOCHS)])
    pao2_ep = defaultdict(lambda: [[] for _ in range(N_EPOCHS)])
    cr_base = {}; cr_7d_max = {}; bnp_72h = {}
    for ch in pd.read_csv(os.path.join(hosp, "labevents.csv.gz"), usecols=["hadm_id", "itemid", "charttime", "valuenum"],
                          dtype={"itemid": "int32", "valuenum": "float32"}, chunksize=4_000_000):
        ch = ch[ch["itemid"].isin(lab_ids) & ch["hadm_id"].isin(shock_hadms) & ch["valuenum"].notna()]
        if ch.empty: continue
        st_ser = ch["hadm_id"].astype("int64").map(shock_hadm_to_stay)
        dt_h = (pd.to_datetime(ch["charttime"], errors="coerce") - st_ser.map(stay_intime_ts)).dt.total_seconds() / 3600.0
        ch = ch.assign(stay_id=st_ser, dt_h=dt_h)
        lch = ch[(ch["itemid"] == 50813) & (ch["dt_h"] >= -6.0) & (ch["dt_h"] < 72.0) & (ch["valuenum"] > 0) & (ch["valuenum"] <= 35)]
        for st, dh, val in zip(lch["stay_id"].values, lch["dt_h"].values, lch["valuenum"].values):
            lac_ep[int(st)][0 if dh < 0 else min(N_EPOCHS - 1, int(dh // 6.0))].append(float(val))
        pch = ch[(ch["itemid"] == 50821) & (ch["dt_h"] >= -6.0) & (ch["dt_h"] < 72.0) & (ch["valuenum"] >= 20) & (ch["valuenum"] <= 600)]
        for st, dh, val in zip(pch["stay_id"].values, pch["dt_h"].values, pch["valuenum"].values):
            pao2_ep[int(st)][0 if dh < 0 else min(N_EPOCHS - 1, int(dh // 6.0))].append(float(val))
        crch = ch[(ch["itemid"] == 50912) & (ch["valuenum"] > 0) & (ch["valuenum"] <= 25)]
        for st, dh, val in zip(crch[(crch["dt_h"] >= -12.0) & (crch["dt_h"] <= 6.0)]["stay_id"].values,
                               crch[(crch["dt_h"] >= -12.0) & (crch["dt_h"] <= 6.0)]["dt_h"].values,
                               crch[(crch["dt_h"] >= -12.0) & (crch["dt_h"] <= 6.0)]["valuenum"].values):
            st = int(st); dist = abs(float(dh))
            if st not in cr_base or dist < cr_base[st][0]: cr_base[st] = (dist, float(val))
        for st, val in crch[(crch["dt_h"] >= 12.0) & (crch["dt_h"] <= 168.0)].groupby("stay_id")["valuenum"].max().items():
            st = int(st)
            if st not in cr_7d_max or float(val) > cr_7d_max[st]: cr_7d_max[st] = float(val)
        for st, val in ch[(ch["itemid"] == 50963) & (ch["dt_h"] >= -24.0) & (ch["dt_h"] <= 72.0) & (ch["valuenum"] > 0)].groupby("stay_id")["valuenum"].max().items():
            st = int(st)
            if st not in bnp_72h or float(val) > bnp_72h[st]: bnp_72h[st] = float(val)

    print(f"  [4/6] Labevents done ({time.time()-t0:.1f}s)", flush=True)

    vital_map = {220045: "hr", 220052: "map", 220181: "map", 225312: "map", 220277: "spo2", 223835: "fio2", 220074: "cvp", 226512: "wt_kg"}
    ce_ids = set(vital_map.keys())
    ce_vals = {k: defaultdict(lambda: [[] for _ in range(N_EPOCHS)]) for k in ("map", "hr", "spo2", "fio2", "cvp")}
    ce_chunks = 0
    for ch in pd.read_csv(os.path.join(icu, "chartevents.csv.gz"), usecols=["stay_id", "charttime", "itemid", "valuenum"],
                          dtype={"stay_id": "int32", "itemid": "int32", "valuenum": "float32"}, chunksize=5_000_000):
        ce_chunks += 1
        ch = ch[ch["stay_id"].isin(shock_ids) & ch["itemid"].isin(ce_ids) & ch["valuenum"].notna()]
        if ch.empty: continue
        dt_h = (pd.to_datetime(ch["charttime"], errors="coerce") - ch["stay_id"].map(stay_intime_ts)).dt.total_seconds() / 3600.0
        mask = (dt_h >= -2.0) & (dt_h < 72.0)
        ch = ch[mask].assign(dt_h=dt_h[mask])
        for st, iid, dh, val in zip(ch["stay_id"].values, ch["itemid"].values, ch["dt_h"].values, ch["valuenum"].values):
            st = int(st); val = float(val); vn = vital_map[int(iid)]
            if vn == "wt_kg":
                if 30 <= val <= 250 and st not in weight_kg: weight_kg[st] = val
                continue
            if vn == "hr" and not (20 <= val <= 250): continue
            if vn == "map" and not (20 <= val <= 220): continue
            if vn == "spo2" and not (50 <= val <= 100): continue
            if vn == "cvp" and not (-5 <= val <= 40): continue
            if vn == "fio2":
                if val <= 1.0: val *= 100.0
                if not (21 <= val <= 100): continue
            ce_vals[vn][st][0 if dh < 0 else min(N_EPOCHS - 1, int(dh // 6.0))].append(val)
        if ce_chunks % 20 == 0:
            print(f"    chartevents: {ce_chunks*5}M rows ({time.time()-t0:.1f}s)", flush=True)

    print(f"  [5/6] Chartevents done ({time.time()-t0:.1f}s)", flush=True)

    rows = []
    for st, info in shock_stays.items():
        sid, hid = info["subject_id"], info["hadm_id"]
        pinfo = patients[sid]; ainfo = adms.get(hid, {}); cinfo = comorb[hid]
        wt = weight_kg.get(st, np.nan)
        wt_eff = wt if (wt and not math.isnan(wt)) else 80.0
        death_dt = ainfo.get("deathtime") or pinfo.get("dod")
        death_h = (death_dt - info["intime"]).total_seconds() / 3600.0 if (death_dt and info["intime"]) else np.nan
        out_h = (info["outtime"] - info["intime"]).total_seconds() / 3600.0 if (info["outtime"] and info["intime"]) else info["icu_los_days"] * 24.0
        icu_mort = 1 if (ainfo.get("hosp_mort") == 1 and not math.isnan(death_h) and death_h <= out_h + 6.0) else 0
        mort_28d = 1 if (not math.isnan(death_h) and death_h <= 28.0 * 24.0) else (1 if ainfo.get("hosp_mort") == 1 and math.isnan(death_h) else 0)

        cr0 = cr_base[st][1] if st in cr_base else np.nan
        cr7 = cr_7d_max.get(st, np.nan)
        aki_7d = 1 if (not math.isnan(cr0) and not math.isnan(cr7) and cr0 > 0 and (cr7 >= cr0 * 1.5 or (cr7 - cr0) >= 0.3)) else (0 if not math.isnan(cr0) and not math.isnan(cr7) and cr0 > 0 else np.nan)

        los_h = info["icu_los_days"] * 24.0
        cum_bal = 0.0
        last_real_fio2 = np.nan
        last_real_fio2_ep = -99

        for ep in range(N_EPOCHS):
            if ep * 6.0 >= los_h: break
            in_ml = float(in_iv_6h[st][ep])
            bolus_strict = float(in_bolus_strict_6h[st][ep])
            resus_ml = float(in_resus_6h[st][ep])
            ent_ml = float(in_ent_6h[st][ep])
            out_ml = float(out_total_6h[st][ep])
            uo_ml = float(out_uo_6h[st][ep])
            bal_ml = (in_ml + ent_ml) - out_ml
            cum_bal += bal_ml
            uo_ml_kg_h = uo_ml / (wt_eff * 6.0)

            map_v = float(np.median(ce_vals["map"][st][ep])) if ce_vals["map"][st][ep] else np.nan
            hr_v = float(np.median(ce_vals["hr"][st][ep])) if ce_vals["hr"][st][ep] else np.nan
            spo2_v = float(np.median(ce_vals["spo2"][st][ep])) if ce_vals["spo2"][st][ep] else np.nan
            cvp_v = float(np.median(ce_vals["cvp"][st][ep])) if ce_vals["cvp"][st][ep] else np.nan
            if ce_vals["fio2"][st][ep]:
                fio2_v = float(np.median(ce_vals["fio2"][st][ep]))
                last_real_fio2 = fio2_v; last_real_fio2_ep = ep
                fio2_use = fio2_v
            elif (ep - last_real_fio2_ep) <= 2 and not math.isnan(last_real_fio2):
                fio2_v = np.nan
                fio2_use = last_real_fio2  # carried forward <=12h ONLY from real observed FiO2
            else:
                fio2_v = np.nan
                fio2_use = np.nan  # NO 40% fallback fabrication!

            lac_v = float(np.median(lac_ep[st][ep])) if lac_ep[st][ep] else np.nan
            pao2_v = float(np.median(pao2_ep[st][ep])) if pao2_ep[st][ep] else np.nan
            pf_v = (pao2_v / (fio2_use / 100.0)) if (not math.isnan(pao2_v) and not math.isnan(fio2_use) and fio2_use > 0) else np.nan
            sf_v = (spo2_v / (fio2_use / 100.0)) if (not math.isnan(spo2_v) and not math.isnan(fio2_use) and fio2_use > 0) else np.nan
            nee_v = float(np.max(vaso_nee_vals[st][ep])) if vaso_nee_vals[st][ep] else 0.0

            rows.append({
                "cohort": "MIMIC-IV", "stay_id": st, "epoch": ep, "hour_start": ep * 6,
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
                "in_bolus_6h_ml": round(bolus_strict, 1),
                "in_resus_6h_ml": round(resus_ml, 1),
                "in_enteral_oral_6h_ml": round(ent_ml, 1),
                "out_total_6h_ml": round(out_ml, 1),
                "out_uo_6h_ml": round(uo_ml, 1),
                "bal_6h_ml": round(bal_ml, 1),
                "cum_fluid_bal_ml": round(cum_bal, 1),
                "vaso_active": int(vaso_epoch[st][ep]),
                "vaso_dose_6h": round(nee_v, 4),
                "imv_active": int(imv_epoch[st][ep]),
                "crrt_active": int(crrt_epoch[st][ep]),
                "age": pinfo["age"], "sex_male": pinfo["sex_male"],
                "weight_kg": round(wt, 1) if not math.isnan(wt) else np.nan,
                "chf": cinfo["chf"], "ckd": cinfo["ckd"], "cirrhosis": cinfo["cirrhosis"],
                "copd": cinfo["copd"], "diabetes": cinfo["diabetes"],
                "inf_pulm": cinfo["inf_pulm"], "inf_abd": cinfo["inf_abd"], "inf_uti": cinfo["inf_uti"],
                "ntprobnp_72h": round(bnp_72h[st], 1) if st in bnp_72h else np.nan,
                "mort_28d": mort_28d, "mort_hosp": ainfo.get("hosp_mort", 0), "mort_icu": icu_mort,
                "death_h": round(death_h, 2) if not math.isnan(death_h) else np.nan,
                "icu_los_days": round(info["icu_los_days"], 2), "aki_7d": aki_7d,
            })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "mimic_d2_longitudinal_72h.csv"), index=False)
    print(f"MIMIC-IV R1 DONE: {df['stay_id'].nunique():,} patients, {len(df):,} epochs ({time.time()-t0:.1f}s)", flush=True)
    return counts, df


def eicu_nee(drugname, drugrate_str, drugamt_str, vol_str, wt_kg):
    if not drugrate_str:
        return 0.0
    try:
        r = float(str(drugrate_str).strip())
    except ValueError:
        return 0.0
    if r <= 0 or math.isnan(r):
        return 0.0
    dn = str(drugname).lower()
    wt = wt_kg if (wt_kg and not math.isnan(wt_kg) and wt_kg >= 30) else 80.0

    # Convert ml/hr to mass rate if possible, else standard concentration
    if "mcg/kg/min" in dn:
        base = r
    elif "mcg/min" in dn:
        base = r / wt
    elif "mcg/kg/hr" in dn or "mcg/kg/hour" in dn:
        base = r / 60.0
    elif "units/min" in dn or "unit/min" in dn:
        return min(max(r * 2.5, 0.0), 2.0) if "vasopressin" in dn else 0.0
    elif "units/hr" in dn or "unit/hr" in dn:
        return min(max((r / 60.0) * 2.5, 0.0), 2.0) if "vasopressin" in dn else 0.0
    elif "ml/hr" in dn:
        conc = None
        try:
            da = float(drugamt_str) if drugamt_str else 0.0
            vf = float(vol_str) if vol_str else 0.0
            if da > 0 and vf > 0:
                conc = da / vf  # usually mg/mL -> *1000 = mcg/mL
        except ValueError:
            pass
        if "vasopressin" in dn:
            u_ml = conc if (conc and 0.1 <= conc <= 2.0) else 0.4
            return min(max((r * u_ml / 60.0) * 2.5, 0.0), 2.0)
        if "norepinephrine" in dn or "levophed" in dn:
            mcg_ml = (conc * 1000.0) if (conc and 0.004 <= conc <= 0.2) else 16.0
            base = (r * mcg_ml / 60.0) / wt
        elif "epinephrine" in dn and "nor" not in dn:
            mcg_ml = (conc * 1000.0) if (conc and 0.004 <= conc <= 0.2) else 16.0
            base = (r * mcg_ml / 60.0) / wt
        elif "phenylephrine" in dn or "neosynephrine" in dn:
            mcg_ml = (conc * 1000.0) if (conc and 0.02 <= conc <= 1.0) else 80.0
            base = (r * mcg_ml / 60.0) / wt
        elif "dopamine" in dn:
            mcg_ml = (conc * 1000.0) if (conc and 0.4 <= conc <= 6.4) else 1600.0
            base = (r * mcg_ml / 60.0) / wt
        else:
            return 0.0
    else:
        if "vasopressin" in dn:
            return min(max((r if r < 0.2 else r / 60.0) * 2.5, 0.0), 2.0)
        base = r / wt if r > 2.0 else r

    if "norepinephrine" in dn or "levophed" in dn: val = base
    elif "epinephrine" in dn and "nor" not in dn: val = base
    elif "phenylephrine" in dn or "neosynephrine" in dn: val = base * 0.1
    elif "dopamine" in dn: val = base * 0.01
    else: val = 0.0
    return min(max(float(val), 0.0), 3.0)


def extract_eicu():
    t0 = time.time()
    print("\n=== [2/2] Round 1 Re-Extracting eICU-CRD 2.0 ===", flush=True)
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
            if "sepsis" in ds or "septic" in ds: sepsis_ids.add(pid)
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
            if pid not in sepsis_ids: continue
            age_s = r["age"].strip()
            age = 90 if age_s == "> 89" else (int(age_s) if age_s.isdigit() else 0)
            if age < 18: continue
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
                icu_expired = 1 if r["unitdischargestatus"] == "Expired" else 0
                mort_28d = 1 if (expired == 1 and hosp_off <= 28 * 1440) else 0
                wt = float(r["admissionweight"]) if r["admissionweight"] else np.nan
                if not (30 <= wt <= 250): wt = np.nan
                first_stays[upid] = {
                    "stay_id": pid, "visit_num": visit_num, "hospital_id": int(r["hospitalid"]),
                    "age": age, "sex_male": 1 if r["gender"] == "Male" else 0,
                    "weight_kg": wt, "los_min": los_min, "mort_hosp": expired, "mort_icu": icu_expired,
                    "mort_28d": mort_28d, "icu_los_days": round(los_min / 1440.0, 2),
                }

    counts["total_icu_stays"] = total_eicu_stays
    counts["adult_first_sepsis_stays"] = len(first_stays)
    stays_los = {v["stay_id"]: v for v in first_stays.values() if v["los_min"] >= 1440}
    counts["excl_los_lt_24h"] = len(first_stays) - len(stays_los)

    stays = {}
    excl_cs = 0
    for pid, v in stays_los.items():
        if diag_flags[pid]["excl_cardiogenic"] or diag_flags[pid]["excl_hemorrhage"]:
            excl_cs += 1; continue
        stays[pid] = v
    counts["excl_cardiogenic_hemorrhagic"] = excl_cs
    counts["eligible_sepsis_ge24h"] = len(stays)
    stay_set = set(stays.keys())

    with gzip.open(os.path.join(root, "pastHistory.csv.gz"), "rt", errors="ignore") as f:
        for r in csv.DictReader(f):
            pid = int(r["patientunitstayid"])
            if pid not in stay_set: continue
            p = (r["pasthistorypath"] + " " + r["pasthistoryvalue"]).lower()
            if "chf" in p or "congestive heart failure" in p: diag_flags[pid]["chf"] = 1
            if "renal insufficiency" in p or "renal failure" in p or "dialysis" in p: diag_flags[pid]["ckd"] = 1
            if "cirrhosis" in p or "hepatic failure" in p: diag_flags[pid]["cirrhosis"] = 1
            if "copd" in p: diag_flags[pid]["copd"] = 1
            if "diabetes" in p: diag_flags[pid]["diabetes"] = 1

    # Vasopressors + NEE dose
    vaso_kws = ("norepinephrine", "levophed", "epinephrine", "vasopressin", "phenylephrine", "neosynephrine", "dopamine")
    vaso_24h_set = set()
    vaso_ep = defaultdict(lambda: np.zeros(N_EPOCHS, dtype=np.int8))
    vaso_nee_vals = defaultdict(lambda: [[] for _ in range(N_EPOCHS)])
    with gzip.open(os.path.join(root, "infusionDrug.csv.gz"), "rt", errors="ignore") as f:
        for r in csv.DictReader(f):
            pid = int(r["patientunitstayid"])
            if pid not in stay_set: continue
            if any(k in r["drugname"].lower() for k in vaso_kws):
                try: off_h = float(r["infusionoffset"]) / 60.0
                except ValueError: continue
                if -2.0 <= off_h < 72.0:
                    if off_h <= 24.0: vaso_24h_set.add(pid)
                    ep = 0 if off_h < 0 else min(N_EPOCHS - 1, int(off_h // 6.0))
                    vaso_ep[pid][ep] = 1
                    nee = eicu_nee(r["drugname"], r["drugrate"], r.get("drugamount", ""), r.get("volumeoffluid", ""), stays[pid]["weight_kg"])
                    if nee > 0: vaso_nee_vals[pid][ep].append(nee)

    counts["excl_no_vasopressor_24h"] = len(stays) - len(vaso_24h_set)
    counts["shock_before_hosp_qc"] = len(vaso_24h_set)

    # IntakeOutput: maintain exact same hospital QC rule (>=80% shock patients with intake_24h > 0),
    # while SEPARATING true IV intake vs PO/Enteral and true Urine Output vs total output + CRRT!
    in_tot_6h = defaultdict(lambda: np.zeros(N_EPOCHS, dtype=np.float64))
    in_iv_6h = defaultdict(lambda: np.zeros(N_EPOCHS, dtype=np.float64))
    in_ent_6h = defaultdict(lambda: np.zeros(N_EPOCHS, dtype=np.float64))
    out_tot_6h = defaultdict(lambda: np.zeros(N_EPOCHS, dtype=np.float64))
    out_uo_6h = defaultdict(lambda: np.zeros(N_EPOCHS, dtype=np.float64))
    crrt_ep = defaultdict(lambda: np.zeros(N_EPOCHS, dtype=np.int8))
    intake_24h = defaultdict(float)
    seen_offset = set()

    PO_KWS = ("p.o.", "oral", "tube feed", "enteral", "nutri", "j-tube", "g-tube", "ng tube", "diet", "breakfast", "lunch", "dinner", "snack", "water")
    URINE_KWS = ("urin", "foley", "void", "urethral", "condom", "nephrost", "suprapubic", "ileal", "urostomy")
    CRRT_KWS = ("fluid removed", "crrt", "cvvh", "dialysis", "ultrafiltr")

    for ch in pd.read_csv(
        os.path.join(root, "intakeOutput.csv.gz"),
        usecols=["patientunitstayid", "intakeoutputoffset", "intaketotal", "outputtotal", "dialysistotal", "cellpath", "celllabel", "cellvaluenumeric"],
        chunksize=2_000_000,
    ):
        ch = ch[ch["patientunitstayid"].isin(vaso_24h_set)]
        if ch.empty: continue
        ch = ch[(ch["intakeoutputoffset"] >= 0) & (ch["intakeoutputoffset"] < 4320)]
        if ch.empty: continue
        # Offset-level totals (deduplicated) for exact QC and overall fluid balance
        ch_ded = ch.drop_duplicates(subset=["patientunitstayid", "intakeoutputoffset"])
        for pid, off, itot, otot, dtot in zip(ch_ded["patientunitstayid"].values, ch_ded["intakeoutputoffset"].values,
                                              ch_ded["intaketotal"].values, ch_ded["outputtotal"].values, ch_ded["dialysistotal"].values):
            pid = int(pid); ep = min(N_EPOCHS - 1, int(off // 360.0))
            if (pid, int(off)) in seen_offset: continue
            seen_offset.add((pid, int(off)))
            if pd.notna(itot) and 0 < itot <= 15000:
                in_tot_6h[pid][ep] += float(itot)
                if off <= 1440: intake_24h[pid] += float(itot)
            if pd.notna(otot) and 0 < otot <= 15000:
                out_tot_6h[pid][ep] += float(otot)
            if pd.notna(dtot) and abs(dtot) > 0:
                crrt_ep[pid][ep] = 1
        # Item-level IV intake vs PO/Enteral and Urine output vs other output
        for pid, off, cp, cl, val in zip(ch["patientunitstayid"].values, ch["intakeoutputoffset"].values,
                                         ch["cellpath"].values, ch["celllabel"].values, ch["cellvaluenumeric"].values):
            if pd.isna(val) or val <= 0 or val > 15000: continue
            pid = int(pid); ep = min(N_EPOCHS - 1, int(off // 360.0))
            cps = f"{cp} {cl}".lower()
            if "intake (ml)" in cps:
                if any(k in cps for k in PO_KWS):
                    in_ent_6h[pid][ep] += float(val)
                else:
                    in_iv_6h[pid][ep] += float(val)
            elif "output (ml)" in cps:
                if any(k in cps for k in URINE_KWS):
                    out_uo_6h[pid][ep] += float(val)
                if any(k in cps for k in CRRT_KWS):
                    crrt_ep[pid][ep] = 1

    hosp_tot, hosp_pos = defaultdict(int), defaultdict(int)
    for pid in vaso_24h_set:
        hid = stays[pid]["hospital_id"]
        hosp_tot[hid] += 1
        if intake_24h[pid] > 0: hosp_pos[hid] += 1
    good_hosps = {h for h, tot in hosp_tot.items() if tot >= 5 and (hosp_pos[h] / tot) >= 0.80}
    qc_set = {pid for pid in vaso_24h_set if stays[pid]["hospital_id"] in good_hosps}
    counts["excl_hosp_io_qc"] = len(vaso_24h_set) - len(qc_set)
    counts["pure_septic_shock_stays"] = len(qc_set)
    counts["good_hospitals"] = len(good_hosps)
    print(f"  eICU shock after Hospital QC: {len(qc_set):,} stays ({len(good_hosps)} hosps) ({time.time()-t0:.1f}s)", flush=True)

    # Labs
    lac_ep = defaultdict(lambda: [[] for _ in range(N_EPOCHS)])
    pao2_ep = defaultdict(lambda: [[] for _ in range(N_EPOCHS)])
    fio2_ep = defaultdict(lambda: [[] for _ in range(N_EPOCHS)])
    target_labs = {"lactate", "pao2", "fio2"}
    for ch in pd.read_csv(os.path.join(root, "lab.csv.gz"), usecols=["patientunitstayid", "labresultoffset", "labname", "labresult"], chunksize=3_000_000):
        ch = ch[ch["patientunitstayid"].isin(qc_set) & ch["labresult"].notna()]
        ch = ch[(ch["labresultoffset"] >= -360) & (ch["labresultoffset"] < 4320)]
        if ch.empty: continue
        ln = ch["labname"].astype(str).str.lower()
        ch = ch[ln.isin(target_labs)].assign(ln=ln[ln.isin(target_labs)])
        for pid, off, lnm, val in zip(ch["patientunitstayid"].values, ch["labresultoffset"].values, ch["ln"].values, ch["labresult"].values):
            pid = int(pid); val = float(val); ep = 0 if off < 0 else min(N_EPOCHS - 1, int(off // 360.0))
            if lnm == "lactate" and 0 < val <= 35: lac_ep[pid][ep].append(val)
            elif lnm == "pao2" and 20 <= val <= 600: pao2_ep[pid][ep].append(val)
            elif lnm == "fio2":
                if val <= 1.0: val *= 100.0
                if 21 <= val <= 100: fio2_ep[pid][ep].append(val)

    # RespiratoryCharting: Real FiO2 & Invasive Ventilation flag!
    imv_ep = defaultdict(lambda: np.zeros(N_EPOCHS, dtype=np.int8))
    for ch in pd.read_csv(os.path.join(root, "respiratoryCharting.csv.gz"),
                          usecols=["patientunitstayid", "respchartoffset", "respchartvaluelabel", "respchartvalue"], chunksize=3_000_000):
        ch = ch[ch["patientunitstayid"].isin(qc_set) & (ch["respchartoffset"] >= -120) & (ch["respchartoffset"] < 4320)]
        if ch.empty: continue
        lbl = ch["respchartvaluelabel"].astype(str).str.lower()
        for pid, off, l_s, val_s in zip(ch["patientunitstayid"].values, ch["respchartoffset"].values, lbl.values, ch["respchartvalue"].values):
            pid = int(pid); ep = 0 if off < 0 else min(N_EPOCHS - 1, int(off // 360.0))
            if "fio2" in l_s:
                try:
                    fv = float(str(val_s).replace("%", "").strip())
                    if fv <= 1.0: fv *= 100.0
                    if 21 <= fv <= 100: fio2_ep[pid][ep].append(fv)
                except ValueError: pass
            elif "peep" in l_s or "vent rate" in l_s or ("rt vent" in l_s and "off" not in str(val_s).lower()):
                imv_ep[pid][ep] = 1

    # Vitals
    map_ep = defaultdict(lambda: [[] for _ in range(N_EPOCHS)])
    hr_ep = defaultdict(lambda: [[] for _ in range(N_EPOCHS)])
    spo2_ep = defaultdict(lambda: [[] for _ in range(N_EPOCHS)])
    cvp_ep = defaultdict(lambda: [[] for _ in range(N_EPOCHS)])
    for ch in pd.read_csv(os.path.join(root, "vitalPeriodic.csv.gz"),
                          usecols=["patientunitstayid", "observationoffset", "heartrate", "sao2", "systemicmean", "cvp"], chunksize=5_000_000):
        ch = ch[ch["patientunitstayid"].isin(qc_set) & (ch["observationoffset"] >= 0) & (ch["observationoffset"] < 4320)]
        if ch.empty: continue
        ch = ch.assign(ep=(ch["observationoffset"] // 360).astype(int).clip(0, N_EPOCHS - 1))
        for (pid, ep), grp in ch.groupby(["patientunitstayid", "ep"]):
            pid, ep = int(pid), int(ep)
            for col, tgt, lo, hi in [("systemicmean", map_ep, 20, 220), ("heartrate", hr_ep, 20, 250), ("sao2", spo2_ep, 50, 100), ("cvp", cvp_ep, -5, 40)]:
                s = grp[col].dropna(); s = s[(s >= lo) & (s <= hi)]
                if not s.empty: tgt[pid][ep].append(float(s.median()))

    for ch in pd.read_csv(os.path.join(root, "vitalAperiodic.csv.gz"),
                          usecols=["patientunitstayid", "observationoffset", "noninvasivemean"], chunksize=3_000_000):
        ch = ch[ch["patientunitstayid"].isin(qc_set) & ch["noninvasivemean"].notna() & (ch["observationoffset"] >= 0) & (ch["observationoffset"] < 4320)]
        if ch.empty: continue
        ch = ch[(ch["noninvasivemean"] >= 20) & (ch["noninvasivemean"] <= 220)].assign(ep=(ch["observationoffset"] // 360).astype(int).clip(0, N_EPOCHS - 1))
        for (pid, ep), val in ch.groupby(["patientunitstayid", "ep"])["noninvasivemean"].median().items():
            pid, ep = int(pid), int(ep)
            if not map_ep[pid][ep]: map_ep[pid][ep].append(float(val))

    print(f"  eICU vitals, labs, respCharting parsed ({time.time()-t0:.1f}s)", flush=True)

    rows = []
    for pid in qc_set:
        st = stays[pid]; fl = diag_flags[pid]
        wt = st["weight_kg"]
        wt_eff = wt if (wt and not math.isnan(wt)) else 80.0
        los_h = st["los_min"] / 60.0
        cum_bal = 0.0
        last_real_fio2 = np.nan; last_real_fio2_ep = -99

        for ep in range(N_EPOCHS):
            if ep * 6.0 >= los_h: break
            in_iv = float(in_iv_6h[pid][ep])
            in_tot = float(in_tot_6h[pid][ep])
            # Fallback if hospital recorded only intaketotal without itemized IV cellpaths
            in_ml = in_iv if in_iv > 0 or in_ent_6h[pid][ep] > 0 else in_tot
            out_tot = float(out_tot_6h[pid][ep])
            uo_ml = float(out_uo_6h[pid][ep])
            bal_ml = in_tot - out_tot
            cum_bal += bal_ml
            uo_ml_kg_h = uo_ml / (wt_eff * 6.0)

            map_v = float(np.median(map_ep[pid][ep])) if map_ep[pid][ep] else np.nan
            hr_v = float(np.median(hr_ep[pid][ep])) if hr_ep[pid][ep] else np.nan
            spo2_v = float(np.median(spo2_ep[pid][ep])) if spo2_ep[pid][ep] else np.nan
            cvp_v = float(np.median(cvp_ep[pid][ep])) if cvp_ep[pid][ep] else np.nan
            lac_v = float(np.median(lac_ep[pid][ep])) if lac_ep[pid][ep] else np.nan
            pao2_v = float(np.median(pao2_ep[pid][ep])) if pao2_ep[pid][ep] else np.nan
            if fio2_ep[pid][ep]:
                fio2_v = float(np.median(fio2_ep[pid][ep]))
                last_real_fio2 = fio2_v; last_real_fio2_ep = ep
                fio2_use = fio2_v
            elif (ep - last_real_fio2_ep) <= 2 and not math.isnan(last_real_fio2):
                fio2_v = np.nan; fio2_use = last_real_fio2
            else:
                fio2_v = np.nan; fio2_use = np.nan

            pf_v = (pao2_v / (fio2_use / 100.0)) if (not math.isnan(pao2_v) and not math.isnan(fio2_use) and fio2_use > 0) else np.nan
            sf_v = (spo2_v / (fio2_use / 100.0)) if (not math.isnan(spo2_v) and not math.isnan(fio2_use) and fio2_use > 0) else np.nan
            nee_v = float(np.max(vaso_nee_vals[pid][ep])) if vaso_nee_vals[pid][ep] else 0.0

            rows.append({
                "cohort": "eICU-CRD", "stay_id": pid, "hospital_id": st["hospital_id"],
                "epoch": ep, "hour_start": ep * 6,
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
                "in_total_raw_6h_ml": round(in_tot, 1),
                "in_enteral_oral_6h_ml": round(float(in_ent_6h[pid][ep]), 1),
                "out_total_6h_ml": round(out_tot, 1),
                "out_uo_6h_ml": round(uo_ml, 1),
                "bal_6h_ml": round(bal_ml, 1),
                "cum_fluid_bal_ml": round(cum_bal, 1),
                "vaso_active": int(vaso_ep[pid][ep]),
                "vaso_dose_6h": round(nee_v, 4),
                "imv_active": int(imv_ep[pid][ep]),
                "crrt_active": int(crrt_ep[pid][ep]),
                "age": st["age"], "sex_male": st["sex_male"],
                "weight_kg": round(wt, 1) if not math.isnan(wt) else np.nan,
                "chf": fl["chf"], "ckd": fl["ckd"], "cirrhosis": fl["cirrhosis"],
                "copd": fl["copd"], "diabetes": fl["diabetes"],
                "inf_pulm": fl["inf_pulm"], "inf_abd": fl["inf_abd"], "inf_uti": fl["inf_uti"],
                "mort_28d": st["mort_28d"], "mort_hosp": st["mort_hosp"], "mort_icu": st["mort_icu"],
                "icu_los_days": st["icu_los_days"],
            })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "eicu_d2_longitudinal_72h.csv"), index=False)
    print(f"eICU-CRD R1 DONE: {df['stay_id'].nunique():,} patients, {len(df):,} epochs ({time.time()-t0:.1f}s)", flush=True)
    return counts, df


def main():
    t_all = time.time()
    mc, m_df = extract_mimic()
    ec, e_df = extract_eicu()
    summary = {
        "mimic_strobe": mc, "eicu_strobe": ec,
        "mimic_epochs": int(len(m_df)), "mimic_patients": int(m_df["stay_id"].nunique()),
        "eicu_epochs": int(len(e_df)), "eicu_patients": int(e_df["stay_id"].nunique()),
    }
    with open(os.path.join(SUMMARY_DIR, "d2_strobe_counts.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n=== ROUND 1 EXTRACTION COMPLETE ({time.time()-t_all:.1f}s) ===", flush=True)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
