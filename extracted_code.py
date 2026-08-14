pip install kneed
import numpy as np
import pywt
import matplotlib.pyplot as plt

from kneed import KneeLocator
from tqdm import tqdm

# ==================================
# CONFIGURATION
# ==================================

INPUT_FILE = '/content/drive/MyDrive/segmented_X.npy'

OUTPUT_FILE = "denoised_signals-1.npy"

SAMPLING_RATE = 250

WAVELET = "sym8"

LEVEL = 5

BATCH_SIZE = 100

print("Configuration loaded")
# ==================================
# LOAD ECG DATA
# ==================================

signals = np.load(
    INPUT_FILE,
    mmap_mode="r"
)

print("Dataset Shape:", signals.shape)

print("Signal Length:", signals.shape[1])

print("Number of Signals:", signals.shape[0])
def adaptive_threshold(d):

    coeff_abs = np.abs(d)

    coeff_sorted = np.sort(coeff_abs)[::-1]

    try:

        x = np.arange(len(coeff_sorted))

        knee = KneeLocator(
            x,
            coeff_sorted,
            curve="convex",
            direction="decreasing"
        )

        if knee.knee is not None:

            threshold = coeff_sorted[knee.knee]

        else:
            raise ValueError

    except:

        # BayesShrink fallback

        sigma_n = (
            np.median(np.abs(d))
            / 0.6745
        )

        var_coeff = np.var(d)

        sigma_x = np.sqrt(
            max(
                var_coeff - sigma_n**2,
                1e-10
            )
        )

        threshold = (
            sigma_n**2
            / sigma_x
        )

    return threshold
# ==================================
# ADAPTIVE WAVELET DENOISING
# ==================================

def adaptive_denoise(signal):
    signal = np.asarray(signal).copy()

    coeffs = pywt.wavedec(
        signal,
        wavelet=WAVELET,
        level=LEVEL
    )

    cA = coeffs[0]

    details = coeffs[1:]

    multipliers = [
        0.2,
        0.2,
        0.5,
        0.8,
        0.8
    ]

    denoised_details = []

    for d, mult in zip(details, multipliers):

        threshold = (
            adaptive_threshold(d)
            * mult
        )

        d_clean = pywt.threshold(
            d,
            threshold,
            mode="soft"
        )

        denoised_details.append(
            d_clean
        )

    coeffs_new = [
        cA
    ] + denoised_details

    clean_signal = pywt.waverec(
        coeffs_new,
        wavelet=WAVELET
    )

    clean_signal = clean_signal[
        :len(signal)
    ]

    return clean_signal
# ==================================
# TEST FIRST SIGNAL
# ==================================

raw_signal = signals[0]

clean_signal = adaptive_denoise(
    raw_signal
)

plt.figure(figsize=(15,4))

plt.plot(
    raw_signal,
    label="Raw",
    alpha=0.7
)

plt.plot(
    clean_signal,
    label="Denoised",
    linewidth=2
)

plt.title(
    "Raw vs Denoised ECG"
)

plt.legend()

plt.show()
# ==================================
# PROCESS ALL SIGNALS
# ==================================

num_signals = signals.shape[0]

signal_length = signals.shape[1]

denoised_signals = np.zeros(
    (
        num_signals,
        signal_length
    ),
    dtype=np.float32
)

for start in tqdm(
    range(
        0,
        num_signals,
        BATCH_SIZE
    )
):

    end = min(
        start + BATCH_SIZE,
        num_signals
    )

    batch = signals[
        start:end
    ]

    for i, signal in enumerate(batch):

        denoised_signals[
            start+i
        ] = adaptive_denoise(
            signal
        )

print(
    "Denoising Complete"
)
# ==================================
# SAVE
# ==================================

np.save(
    OUTPUT_FILE,
    denoised_signals
)

print(
    "Saved:",
    OUTPUT_FILE
)

print(
    "Shape:",
    denoised_signals.shape
)
# ==================================
# RANDOM VISUAL QA
# ==================================

rng = np.random.default_rng(
    42
)

indices = rng.choice(
    len(signals),
    5,
    replace=False
)

for idx in indices:

    plt.figure(
        figsize=(15,4)
    )

    plt.plot(
        signals[idx],
        label="Raw",
        alpha=0.7
    )

    plt.plot(
        denoised_signals[idx],
        label="Denoised",
        linewidth=2
    )

    plt.title(
        f"Signal {idx}"
    )

    plt.legend()

    plt.show()
fs = 250

start = 0
end = 10 * fs

time = np.arange(end-start) / fs

plt.figure(figsize=(18,6))

plt.plot(
    time,
    raw_signal[start:end],
    label="Raw ECG",
    alpha=0.7
)

plt.plot(
    time,
    clean_signal[start:end],
    label="Denoised ECG",
    linewidth=2
)

plt.xlabel("Time (s)")
plt.ylabel("Amplitude (mV)")
plt.title("Raw vs Denoised ECG (First 10 Seconds)")
plt.legend()
plt.grid(True)

plt.show()
import matplotlib.pyplot as plt
import numpy as np

fs = 250

time = np.arange(len(raw_signal)) / fs

plt.figure(figsize=(18,5))

plt.plot(
    time,
    raw_signal,
    linewidth=1
)

plt.title("Raw ECG Signal")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude (mV)")
plt.grid(True)

plt.show()
import matplotlib.pyplot as plt
import numpy as np

fs = 250

time = np.arange(len(clean_signal)) / fs

plt.figure(figsize=(18,5))

plt.plot(
    time,
    clean_signal,
    linewidth=1
)

plt.title("Denoised ECG Signal")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude (mV)")
plt.grid(True)

plt.show()
pip install neurokit2
import numpy as np
import pandas as pd
import neurokit2 as nk
import matplotlib.pyplot as plt
from tqdm import tqdm
RAW_FILE = '/content/drive/MyDrive/segmented_X.npy'
DENOISED_FILE = "denoised_signals-1.npy"

raw_signals = np.load(
    RAW_FILE,
    mmap_mode="r"
)

denoised_signals = np.load(
    DENOISED_FILE,
    mmap_mode="r"
)

print(raw_signals.shape)
print(denoised_signals.shape)
def correlation_score(raw, denoised):

    corr = np.corrcoef(
        raw,
        denoised
    )[0,1]

    return corr
def prd(raw, denoised):

    return (
        100
        *
        np.sqrt(
            np.sum(
                (raw-denoised)**2
            )
            /
            np.sum(
                raw**2
            )
        )
    )
def get_morphology(signal):

    try:

        cleaned = nk.ecg_clean(
            signal,
            sampling_rate=250
        )

        _, rpeaks = nk.ecg_peaks(
            cleaned,
            sampling_rate=250
        )

        r_idx = rpeaks[
            "ECG_R_Peaks"
        ]

        rr = np.diff(r_idx)/250

        hr = (
            60/np.mean(rr)
            if len(rr)>0
            else np.nan
        )

        return {

            "Num_R_Peaks":
            len(r_idx),

            "RR":
            np.mean(rr)
            if len(rr)>0
            else np.nan,

            "Heart_Rate":
            hr

        }

    except:

        return {

            "Num_R_Peaks":
            np.nan,

            "RR":
            np.nan,

            "Heart_Rate":
            np.nan

        }
results = []

for i in tqdm(range(100)):

    raw = raw_signals[i].copy()

    den = denoised_signals[i]

    corr = correlation_score(
        raw,
        den
    )

    prd_score = prd(
        raw,
        den
    )

    raw_morph = get_morphology(raw)

    den_morph = get_morphology(den)

    results.append({

        "Signal_ID":i,

        "Correlation":
        corr,

        "PRD":
        prd_score,

        "Raw_R_Peaks":
        raw_morph["Num_R_Peaks"],

        "Denoised_R_Peaks":
        den_morph["Num_R_Peaks"],

        "Raw_HR":
        raw_morph["Heart_Rate"],

        "Denoised_HR":
        den_morph["Heart_Rate"]

    })
validation_df = pd.DataFrame(
    results
)

validation_df.head()
validation_df.to_csv(
    "denoising_validation.csv",
    index=False
)

print(
    "Validation Saved"
)
validation_df[
    [
        "Correlation",
        "PRD"
    ]
].describe()
plt.figure(
    figsize=(8,5)
)

plt.hist(
    validation_df[
        "Correlation"
    ],
    bins=20
)

plt.title(
    "Correlation Distribution"
)

plt.xlabel(
    "Correlation"
)

plt.ylabel(
    "Count"
)

plt.show()
plt.figure(
    figsize=(8,5)
)

plt.hist(
    validation_df[
        "PRD"
    ],
    bins=20
)

plt.title(
    "PRD Distribution"
)

plt.xlabel(
    "PRD (%)"
)

plt.ylabel(
    "Count"
)

plt.show()
validation_df[
    "Peak_Difference"
] = abs(

    validation_df[
        "Raw_R_Peaks"
    ]

    -

    validation_df[
        "Denoised_R_Peaks"
    ]
)

validation_df[
    "Peak_Difference"
].describe()
validation_df["Correlation"].describe()

validation_df["PRD"].describe()
import numpy as np
import matplotlib.pyplot as plt
import pywt
import random
RAW_FILE = '/content/drive/MyDrive/segmented_X.npy'
DENOISED_FILE = "denoised_signals-1.npy"

raw_signals = np.load(
    RAW_FILE,
    mmap_mode="r"
)

denoised_signals = np.load(
    DENOISED_FILE,
    mmap_mode="r"
)

fs = 250

print(raw_signals.shape)
print(denoised_signals.shape)
idx = random.randint(
    0,
    len(raw_signals)-1
)

raw = raw_signals[idx]

plt.figure(figsize=(18,5))

plt.plot(raw)

plt.title(
    f"Raw ECG - Signal {idx}"
)

plt.xlabel("Samples")
plt.ylabel("Amplitude (mV)")
plt.grid(True)

plt.show()
den = denoised_signals[idx]

plt.figure(figsize=(18,5))

plt.plot(den)

plt.title(
    f"Denoised ECG - Signal {idx}"
)

plt.xlabel("Samples")
plt.ylabel("Amplitude (mV)")
plt.grid(True)

plt.show()
removed = raw - den

plt.figure(figsize=(18,5))

plt.plot(removed)

plt.title(
    "Removed Component (Raw - Denoised)"
)

plt.xlabel("Samples")
plt.ylabel("Amplitude")

plt.grid(True)

plt.show()
import neurokit2 as nk
import numpy as np

FS = 250

def extract_morphology(signal):

    try:

        cleaned = nk.ecg_clean(
            signal,
            sampling_rate=FS
        )

        _, rpeaks = nk.ecg_peaks(
            cleaned,
            sampling_rate=FS
        )

        r_idx = rpeaks["ECG_R_Peaks"]

        if len(r_idx) < 2:

            return None

        signals, waves = nk.ecg_delineate(
            cleaned,
            rpeaks,
            sampling_rate=FS,
            method="dwt"
        )

        rr = np.diff(r_idx) / FS

        heart_rate = 60 / np.mean(rr)

        rr_interval = np.mean(rr)

        # -------------------------
        # QRS Duration
        # -------------------------

        qrs_onsets = waves.get(
            "ECG_R_Onsets",
            []
        )

        qrs_offsets = waves.get(
            "ECG_R_Offsets",
            []
        )

        qrs_duration = []

        for onset, offset in zip(
            qrs_onsets,
            qrs_offsets
        ):

            if (
                not np.isnan(onset)
        and
        not np.isnan(offset)
            ):

                qrs_duration.append(
                    (offset - onset)/FS
                )

        qrs_duration = (
            np.mean(qrs_duration)
            if len(qrs_duration) > 0
            else np.nan
        )

        # -------------------------
        # QT Interval
        # -------------------------

        t_offsets = waves.get(
            "ECG_T_Offsets",
            []
        )

        qt_intervals = []

        for onset, t_off in zip(
            qrs_onsets,
            t_offsets
        ):

            if (
                not np.isnan(onset)
        and
        not np.isnan(t_off)
            ):

                qt_intervals.append(
                    (t_off - onset)/FS
                )

        qt_interval = (
            np.mean(qt_intervals)
            if len(qt_intervals) > 0
            else np.nan
        )

        # -------------------------
        # T-wave amplitude
        # -------------------------

        t_peaks = waves.get(
            "ECG_T_Peaks",
            []
        )

        t_amp = []

        for tp in t_peaks:

            if tp is not None:

                t_amp.append(
                    cleaned[int(tp)]
                )

        t_amp = (
            np.mean(np.abs(t_amp))
            if len(t_amp) > 0
            else np.nan
        )

        return {

            "Heart_Rate":
            heart_rate,

            "RR_Interval":
            rr_interval,

            "QRS_Duration":
            qrs_duration,

            "QT_Interval":
            qt_interval,

            "T_Amplitude":
            t_amp,

            "Num_R_Peaks":
            len(r_idx)
        }

    except Exception as e:

        return None
raw = raw_signals[0]

features = extract_morphology(raw)

print(features)
from tqdm import tqdm
import pandas as pd

results = []

for i in tqdm(range(100)):

    raw = raw_signals[i].copy()

    den = denoised_signals[i]

    raw_feat = extract_morphology(raw)

    den_feat = extract_morphology(den)

    if (
        raw_feat is None
        or den_feat is None
    ):
        continue

    results.append({

        "Signal_ID": i,

        "HR_Diff":
        abs(
            raw_feat["Heart_Rate"]
            -
            den_feat["Heart_Rate"]
        ),

        "RR_Diff":
        abs(
            raw_feat["RR_Interval"]
            -
            den_feat["RR_Interval"]
        ),

        "QRS_Diff":
        abs(
            raw_feat["QRS_Duration"]
            -
            den_feat["QRS_Duration"]
        ),

        "QT_Diff":
        abs(
            raw_feat["QT_Interval"]
            -
            den_feat["QT_Interval"]
        ),

        "Tamp_Diff":
        abs(
            raw_feat["T_Amplitude"]
            -
            den_feat["T_Amplitude"]
        ),

        "Peak_Diff":
        abs(
            raw_feat["Num_R_Peaks"]
            -
            den_feat["Num_R_Peaks"]
        )
    })
morph_df = pd.DataFrame(
    results
)

morph_df.head()
morph_df.describe()
morph_df.to_csv(
    "morphology_preservation_validation.csv",
    index=False
)

print(
    "Saved morphology_preservation.csv"
)
morph_df["QRS_Diff"].hist()
print(morph_df.columns)
morph_df["QRS_Diff"].describe()
morph_df["QRS_Diff"].hist(bins=20)
morph_df["QT_Diff"].isna().mean()
for i in range(10):

    raw = raw_signals[i]

    try:

        cleaned = nk.ecg_clean(
            raw,
            sampling_rate=250
        )

        _, rpeaks = nk.ecg_peaks(
            cleaned,
            sampling_rate=250
        )

        _, waves = nk.ecg_delineate(
            cleaned,
            rpeaks,
            sampling_rate=250,
            method="dwt"
        )

        print(
            i,
            len(waves.get("ECG_T_Offsets", [])),
            len(waves.get("ECG_R_Onsets", [])),
            len(waves.get("ECG_R_Offsets", []))
        )

    except Exception as e:

        print(i, e)
cleaned = nk.ecg_clean(
    raw_signals[0],
    sampling_rate=250
)

_, rpeaks = nk.ecg_peaks(
    cleaned,
    sampling_rate=250
)

_, waves = nk.ecg_delineate(
    cleaned,
    rpeaks,
    sampling_rate=250,
    method="dwt"
)

print(
    waves["ECG_T_Offsets"][:20]
)
print(type(waves["ECG_T_Offsets"]))
print(type(waves["ECG_R_Onsets"]))
print(type(waves["ECG_R_Offsets"]))
print(waves["ECG_R_Onsets"][:10])
print(waves["ECG_R_Offsets"][:10])
print(waves["ECG_T_Offsets"][:10])
cleaned = nk.ecg_clean(
    raw_signals[0],
    sampling_rate=250
)

_, rpeaks = nk.ecg_peaks(
    cleaned,
    sampling_rate=250
)

_, waves = nk.ecg_delineate(
    cleaned,
    rpeaks,
    sampling_rate=250,
    method="dwt"
)

qrs_onsets = waves["ECG_R_Onsets"]
qrs_offsets = waves["ECG_R_Offsets"]

qrs_duration = []

for onset, offset in zip(
    qrs_onsets,
    qrs_offsets
):
    qrs_duration.append(
        (offset-onset)/250
    )

print(
    len(qrs_duration)
)

print(
    np.mean(qrs_duration)
)
t_offsets = waves["ECG_T_Offsets"]

qt_intervals = []

for onset, t_off in zip(
    qrs_onsets,
    t_offsets
):
    qt_intervals.append(
        (t_off-onset)/250
    )

print(
    len(qt_intervals)
)

print(
    np.mean(qt_intervals)
)
t_offsets = waves["ECG_T_Offsets"]

print(
    np.sum(np.isnan(t_offsets))
)

print(
    len(t_offsets)
)
import numpy as np
import pandas as pd
import neurokit2 as nk
import pywt

from scipy.stats import entropy
from tqdm import tqdm
INPUT_FILE = "denoised_signals-1.npy"

signals = np.load(
    INPUT_FILE,
    mmap_mode="r"
)

FS = 250

print(signals.shape)
def wavelet_features(signal):

    coeffs = pywt.wavedec(
        signal,
        wavelet="db4",
        level=5
    )

    names = [
        "cA5",
        "cD5",
        "cD4",
        "cD3",
        "cD2",
        "cD1"
    ]

    features = {}

    for name, c in zip(names, coeffs):

        c = np.asarray(c)

        features[f"{name}_mean"] = np.mean(c)

        features[f"{name}_std"] = np.std(c)

        features[f"{name}_var"] = np.var(c)

        features[f"{name}_energy"] = np.sum(c**2)

        features[f"{name}_rms"] = np.sqrt(
            np.mean(c**2)
        )

        p = np.abs(c)

        p = p / (
            np.sum(p) + 1e-12
        )

        features[
            f"{name}_entropy"
        ] = entropy(p)

    return features
def extract_beats(signal):

    cleaned = nk.ecg_clean(
        signal,
        sampling_rate=FS
    )

    _, rpeaks = nk.ecg_peaks(
        cleaned,
        sampling_rate=FS
    )

    r_idx = rpeaks[
        "ECG_R_Peaks"
    ]

    beats = []

    pre = int(0.2 * FS)
    post = int(0.4 * FS)

    for r in r_idx:

        start = r - pre
        end = r + post

        if (
            start >= 0
            and
            end < len(signal)
        ):

            beats.append(
                cleaned[start:end]
            )

    return cleaned, r_idx, beats
def extract_morphology(signal):

    try:

        cleaned, r_idx, beats = extract_beats(signal)

        if len(beats) < 5:
            return None

        beats = np.array(beats)

        rr = np.diff(r_idx) / FS

        heart_rate = (
            60 / np.mean(rr)
        )

        rr_interval = np.mean(rr)

        # =====================
        # MEDIAN BEAT
        # =====================

        median_beat = np.median(
            beats,
            axis=0
        )

        r_loc = np.argmax(
            median_beat
        )

        baseline = np.mean(
            median_beat[:20]
        )

        j_point = (
            r_loc + int(0.04*FS)
        )

        st_point = (
            r_loc + int(0.08*FS)
        )

        st_dev = (
            median_beat[st_point]
            - baseline
        )

        st_slope = (
            median_beat[st_point+5]
            -
            median_beat[st_point]
        ) / 5

        j_amp = median_beat[j_point]

        t_region = median_beat[
            r_loc+40 :
            r_loc+120
        ]

        t_amp = np.max(
            np.abs(t_region)
        )

        t_inv = int(
            np.min(t_region)
            <
            -0.5 * t_amp
        )

        q_region = median_beat[
            max(0,r_loc-30):
            r_loc
        ]

        q_depth = abs(
            np.min(q_region)
        )

        # =====================
        # BEAT-BY-BEAT
        # =====================

        st_values = []
        t_values = []
        q_values = []

        for beat in beats:

            r = np.argmax(beat)

            baseline_b = np.mean(
                beat[:20]
            )

            st_idx = (
                r + int(0.08*FS)
            )

            if st_idx < len(beat):

                st_values.append(

                    beat[st_idx]
                    -
                    baseline_b

                )

            t_region_b = beat[
                r+40:
                min(
                    len(beat),
                    r+120
                )
            ]

            if len(t_region_b):

                t_values.append(

                    np.max(
                        np.abs(
                            t_region_b
                        )
                    )

                )

            q_region_b = beat[
                max(0,r-30):
                r
            ]

            if len(q_region_b):

                q_values.append(

                    abs(
                        np.min(
                            q_region_b
                        )
                    )

                )

        return {

            "Heart_Rate":
            heart_rate,

            "RR_Interval":
            rr_interval,

            "Num_R_Peaks":
            len(r_idx),

            "ST_segment_deviation":
            st_dev,

            "ST_slope":
            st_slope,

            "J_point_amplitude":
            j_amp,

            "T_wave_amplitude":
            t_amp,

            "T_wave_inversion":
            t_inv,

            "Q_wave_depth":
            q_depth,

            "ST_mean":
            np.mean(st_values),

            "ST_std":
            np.std(st_values),

            "ST_p95": np.percentile(
    st_values,
    95
),

"ST_p05": np.percentile(
    st_values,
    5
),



            "T_amp_mean":
            np.mean(t_values),

            "T_amp_std":
            np.std(t_values),

            "T_amp_max":
            np.max(t_values),

            "Q_depth_mean":
            np.mean(q_values),

            "Q_depth_std":
            np.std(q_values),

            "Q_depth_p95": np.percentile(
    q_values,
    95
),


        }

    except:

        return None
features = []

for i in tqdm(range(100)):

    signal = signals[i].copy()

    morph = extract_morphology(
        signal
    )

    if morph is None:
        continue

    wav = wavelet_features(
        signal
    )

    row = {
        "Signal_ID": i
    }

    row.update(morph)

    row.update(wav)

    features.append(row)
feature_df = pd.DataFrame(
    features
)

print(
    feature_df.shape
)

feature_df.head()
feature_df.isna().sum()
feature_df.to_csv(
    "features_test.csv",
    index=False
)
range(100)
feature_df.shape

feature_df.isna().sum()

feature_df[
    [
        "ST_segment_deviation",
        "ST_mean",
        "ST_std",
        "ST_p95",
        "T_wave_amplitude",
        "Q_wave_depth"
    ]
].describe()
for i in range(5000):
  feature_df.shape

feature_df.isna().sum()

feature_df[
[
"ST_p95",
"ST_p05",
"ST_mean",
"Q_depth_p95",
"T_amp_mean",
]
].describe()
feature_df.nlargest(
    10,
    "ST_max"
)[
[
"Signal_ID",
"ST_max",
"ST_min",
"Q_depth_max"
]
]
feature_df.nlargest(
    10,
    "Q_depth_max"
)[
[
"Signal_ID",
"ST_max",
"ST_min",
"Q_depth_max"
]
]
cols = [
    "ST_p95",
    "ST_p05",
    "ST_mean",
    "Q_depth_p95",
    "T_amp_mean"
]

feature_df[cols].hist(
    figsize=(12,8),
    bins=50
)
ids = [21, 2, 3, 20, 26]

for idx in ids:

    signal = signals[idx]

    plt.figure(figsize=(15,4))
    plt.plot(signal)
    plt.title(f"Signal {idx}")
    plt.show()
cols = [
    "ST_max",
    "ST_min",
    "Q_depth_max",
    "T_amp_mean"
]

for c in cols:

    print("\n", c)

    print(
        feature_df[c].quantile(
            [0.05,0.25,0.50,0.75,0.95,0.99]
        )
    )
feature_df[
[
"ST_p95",
"ST_p05",
"Q_depth_p95",
"T_wave_inversion"
]
].describe(
    percentiles=[
        0.05,
        0.25,
        0.50,
        0.75,
        0.90,
        0.95,
        0.99
    ]
)
feature_df["T_wave_inversion"].value_counts()
import os

SAVE_EVERY = 1000

features = []

outfile = "features_only.csv"

if os.path.exists(outfile):
    os.remove(outfile)

for i in tqdm(range(len(signals))):

    signal = signals[i].copy()

    morph = extract_morphology(signal)

    if morph is None:
        continue

    wav = wavelet_features(signal)

    row = {"Signal_ID": i}

    row.update(morph)
    row.update(wav)

    features.append(row)

    if len(features) >= SAVE_EVERY:

        pd.DataFrame(features).to_csv(
            outfile,
            mode="a",
            header=not os.path.exists(outfile),
            index=False
        )

        features = []

# save remaining rows
if len(features):

    pd.DataFrame(features).to_csv(
        outfile,
        mode="a",
        header=not os.path.exists(outfile),
        index=False
    )
feature_df = pd.read_csv(
    "features_only.csv"
)

feature_df.isna().sum()
feature_df.shape

feature_df.describe(
    percentiles=[
        0.05,
        0.25,
        0.50,
        0.75,
        0.90,
        0.95,
        0.99
    ]
)

feature_df[
[
"ST_p95",
"ST_p05",
"ST_mean",
"Q_depth_p95",
"T_amp_mean"
]
].describe(
    percentiles=[
        0.05,
        0.25,
        0.50,
        0.75,
        0.90,
        0.95,
        0.99
    ]
)
feature_df["T_wave_inversion"].value_counts()
cols = [
    "ST_p95",
    "ST_p05",
    "Q_depth_p95",
    "T_amp_mean"
]

feature_df[cols].hist(
    figsize=(12,8),
    bins=100
)
import pandas as pd

feature_df = pd.read_csv(
    '/content/drive/MyDrive/features_only.csv'
)

print(feature_df.shape)
important_features = [
    "ST_p95",
    "ST_p05",
    "ST_mean",
    "Q_depth_p95",
    "T_amp_mean",
    "T_wave_inversion"
]

feature_df[
    important_features
].describe(
    percentiles=[
        0.01,
        0.05,
        0.10,
        0.25,
        0.50,
        0.75,
        0.90,
        0.95,
        0.99
    ]
)
import matplotlib.pyplot as plt
for col in [
    "ST_p95",
    "ST_p05",
    "Q_depth_p95",
    "T_amp_mean"
]:

    plt.figure(figsize=(8,3))

    feature_df.boxplot(
        column=col
    )

    plt.title(col)

    plt.show()
corr_cols = [
    "ST_p95",
    "ST_p05",
    "ST_mean",
    "Q_depth_p95",
    "T_amp_mean"
]

feature_df[
    corr_cols
].corr()
import matplotlib.pyplot as plt

feature_df[
[
"ST_p95",
"ST_p05",
"ST_mean",
"Q_depth_p95",
"T_amp_mean"
]
].hist(
    bins=100,
    figsize=(15,10)
)

plt.tight_layout()
plt.show()
feature_df[
    "T_wave_inversion"
].value_counts()
for col in [
    "ST_p95",
    "ST_p05",
    "Q_depth_p95"
]:

    print("\n", col)

    print(
        feature_df[col].quantile(
            [
                0.01,
                0.05,
                0.10,
                0.25,
                0.50,
                0.75,
                0.90,
                0.95,
                0.99
            ]
        )
    )
feature_df.describe().to_csv(
    "feature_statistics.csv"
)
feature_df["ST_slope"].describe(
    percentiles=[0.05,0.25,0.50,0.75,0.95]
)
def assign_labels(row):

    # Disease

    if row["ST_p95"] > 0.10:

        disease = 1

        if row["ST_p95"] >= 0.164:
            severity = 2
        else:
            severity = 1

    elif row["ST_p05"] < -0.22:

        disease = 2

        if row["ST_p05"] <= -0.397:
            severity = 2
        else:
            severity = 1

    else:

        disease = 0
        severity = 0

    return pd.Series([disease, severity])

feature_df[
    ["Disease_Label", "Severity_Label"]
] = feature_df.apply(
    assign_labels,
    axis=1
)
feature_df[["Disease_Label", "Severity_Label"]] = (
    feature_df.apply(assign_labels, axis=1)
)
print(feature_df["Disease_Label"].value_counts())
print(feature_df["Severity_Label"].value_counts())
pd.crosstab(
    feature_df["Disease_Label"],
    feature_df["Severity_Label"]
)
feature_df.groupby("Disease_Label")[
    ["ST_p95", "ST_p05", "Q_depth_p95", "ST_slope"]
].describe()
feature_df[
    feature_df["Disease_Label"] == 1
]["ST_p95"].describe(
    percentiles=[0.25,0.50,0.75]
)
feature_df[
    feature_df["Disease_Label"] == 2
]["ST_p05"].describe(
    percentiles=[0.25,0.50,0.75]
)
feature_df[
    ["Disease_Label", "Severity_Label"]
].value_counts()
pd.crosstab(
    feature_df["Disease_Label"],
    feature_df["Severity_Label"]
)
feature_df.to_csv(
    "labeled_dataset.csv",
    index=False
)

print("Saved successfully")
feature_df.to_csv(
    "labeled_dataset.csv",
    index=False
)
feature_df.to_csv(
    "/content/labeled_dataset.csv",
    index=False
)
!pip install sdv -q
import pandas as pd
import numpy as np

from sdv.single_table import CTGANSynthesizer
from sdv.metadata import SingleTableMetadata

from sklearn.utils import shuffle
feature_df = pd.read_csv('/content/drive/MyDrive/labeled_dataset.csv')

print(feature_df.shape)
feature_df.head()
feature_df = feature_df.drop(
    columns=["Signal_ID"],
    errors="ignore"
)

print(feature_df.shape)
pd.crosstab(
    feature_df["Disease_Label"],
    feature_df["Severity_Label"]
)
normal = feature_df[
    feature_df["Disease_Label"] == 0
].copy()

tm_mod = feature_df[
    (feature_df["Disease_Label"] == 1) &
    (feature_df["Severity_Label"] == 1)
].copy()

tm_sev = feature_df[
    (feature_df["Disease_Label"] == 1) &
    (feature_df["Severity_Label"] == 2)
].copy()

sub_mod = feature_df[
    (feature_df["Disease_Label"] == 2) &
    (feature_df["Severity_Label"] == 1)
].copy()

sub_sev = feature_df[
    (feature_df["Disease_Label"] == 2) &
    (feature_df["Severity_Label"] == 2)
].copy()
TARGET = max(
    len(normal),
    len(sub_mod)
)

print("TARGET =", TARGET)
def augment_class(
    class_df,
    disease_label,
    severity_label,
    target_size,
    epochs=300
):

    current_size = len(class_df)

    print(f"\nCurrent size = {current_size}")

    if current_size >= target_size:

        class_df = class_df.copy()

        class_df["is_synthetic"] = 0

        return class_df

    n_generate = target_size - current_size

    print(f"Need {n_generate} synthetic samples")

    train_df = class_df.drop(
        columns=[
            "Disease_Label",
            "Severity_Label"
        ],
        errors="ignore"
    )

    metadata = SingleTableMetadata()

    metadata.detect_from_dataframe(
        train_df
    )
    if "T_wave_inversion" in train_df.columns:
        metadata.update_column(
        column_name="T_wave_inversion",
        sdtype="categorical"
    )

    synthesizer = CTGANSynthesizer(
        metadata=metadata,
        epochs=epochs,
        verbose=True
    )

    synthesizer.fit(train_df)

    synthetic_parts = []

    remaining = n_generate

    while remaining > 0:

        batch_size = min(
            1000,
            remaining
        )

        batch = synthesizer.sample(
            num_rows=batch_size
        )

        synthetic_parts.append(batch)

        remaining -= batch_size

        print(
            f"Remaining: {remaining}"
        )

    synthetic_df = pd.concat(
        synthetic_parts,
        ignore_index=True
    )

    synthetic_df["Disease_Label"] = disease_label
    synthetic_df["Severity_Label"] = severity_label
    synthetic_df["is_synthetic"] = 1

    real_df = class_df.copy()

    real_df["is_synthetic"] = 0

    final_df = pd.concat(
        [
            real_df,
            synthetic_df
        ],
        ignore_index=True
    )

    return final_df
tm_mod_balanced = augment_class(
    tm_mod,
    disease_label=1,
    severity_label=1,
    target_size=TARGET,
    epochs=300
)

print(tm_mod_balanced.shape)
tm_sev_balanced = augment_class(
    tm_sev,
    disease_label=1,
    severity_label=2,
    target_size=TARGET,
    epochs=300
)

print(tm_sev_balanced.shape)
sub_sev_balanced = augment_class(
    sub_sev,
    disease_label=2,
    severity_label=2,
    target_size=TARGET,
    epochs=300
)

print(sub_sev_balanced.shape)
normal["is_synthetic"] = 0
sub_mod["is_synthetic"] = 0
balanced_df = pd.concat(
    [
        normal,
        tm_mod_balanced,
        tm_sev_balanced,
        sub_mod,
        sub_sev_balanced
    ],
    ignore_index=True
)

balanced_df = shuffle(
    balanced_df,
    random_state=42
)

print(balanced_df.shape)
pd.crosstab(
    balanced_df["Disease_Label"],
    balanced_df["Severity_Label"]
)
balanced_df["is_synthetic"].value_counts()
important_features = [
    "ST_p95",
    "ST_p05",
    "ST_mean",
    "Q_depth_p95",
    "T_amp_mean"
]

balanced_df[
    important_features
].describe()
import matplotlib.pyplot as plt

feature = "ST_p95"

real = balanced_df[
    balanced_df["is_synthetic"] == 0
][feature]

synthetic = balanced_df[
    balanced_df["is_synthetic"] == 1
][feature]

plt.figure(figsize=(8,4))

plt.hist(
    real,
    bins=50,
    alpha=0.5,
    label="Real"
)

plt.hist(
    synthetic,
    bins=50,
    alpha=0.5,
    label="Synthetic"
)

plt.legend()
plt.show()
balanced_df.to_csv(
    "balanced_ctgan_dataset.csv",
    index=False
)

print("Saved Successfully")
real.describe()
synthetic.describe()
real_corr = real_df.corr()

syn_corr = synthetic_df.corr()
real_tm_sev = tm_sev

syn_tm_sev = tm_sev_balanced[
    tm_sev_balanced["is_synthetic"] == 1
]
real_tm_sev["ST_p95"].describe()

syn_tm_sev["ST_p95"].describe()
plt.hist(real_tm_sev["ST_p95"],
         bins=50,
         alpha=0.5)

plt.hist(syn_tm_sev["ST_p95"],
         bins=50,
         alpha=0.5)
abs(
real.mean() -
synthetic.mean()
)
abs(
real.std() -
synthetic.std()
)
corr_real = bal_df[features].corr()

corr_syn = synthetic_df[features].corr()

corr_error = (
    corr_real - corr_syn
).abs().mean().mean()
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_selection import mutual_info_classif
feature_df = pd.read_csv(
    '/content/drive/MyDrive/labeled_dataset.csv'
)

print(feature_df.shape)

feature_df.head()
feature_df.info()
pd.crosstab(
    feature_df["Disease_Label"],
    feature_df["Severity_Label"]
)
feature_df.describe()
corr = feature_df.corr(
    numeric_only=True
)

plt.figure(figsize=(18,15))

sns.heatmap(
    corr,
    cmap="coolwarm",
    center=0
)

plt.title("Feature Correlation Matrix")

plt.show()
X = feature_df.drop(
    columns=[
        "Disease_Label",
        "Severity_Label","Signal_ID"
    ],
    errors="ignore"
)

y = feature_df["Disease_Label"]

print(X.shape)
mi_scores = mutual_info_classif(
    X,
    y,
    random_state=42
)
mi_df = pd.DataFrame({
    "Feature": X.columns,
    "MI_Score": mi_scores
})

mi_df = mi_df.sort_values(
    by="MI_Score",
    ascending=False
)

mi_df.reset_index(
    drop=True,
    inplace=True
)

mi_df.head(20)
top20 = mi_df.head(20)

plt.figure(figsize=(10,8))

plt.barh(
    top20["Feature"][::-1],
    top20["MI_Score"][::-1]
)

plt.title(
    "Top 20 Features by Mutual Information"
)

plt.xlabel("MI Score")

plt.show()
mi_df.to_csv(
    "feature_importance_MI.csv",
    index=False
)

print(
    "Saved: feature_importance_MI.csv"
)
top15 = mi_df.head(15)["Feature"].tolist()

corr_top = feature_df[top15].corr()

plt.figure(figsize=(10,8))
sns.heatmap(
    corr_top,
    annot=False,
    cmap="coolwarm"
)

plt.show()
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from sklearn.ensemble import RandomForestClassifier

from imblearn.over_sampling import SMOTE

import matplotlib.pyplot as plt
feature_df = pd.read_csv(
    '/content/drive/MyDrive/labeled_dataset.csv'
)

print(feature_df.shape)
X = feature_df.drop(
    columns=[
        "Signal_ID",
        "Disease_Label",
        "Severity_Label",
        "ST_p95",
        "ST_p05",
        "ST_mean",
        "ST_segment_deviation",
        "ST_std"
    ],
    errors="ignore"
)

y = feature_df["Disease_Label"]

print(X.shape)
print(
    y.value_counts()
)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

print("Train:", X_train.shape)
print("Test :", X_test.shape)
print("Training Distribution")

print(
    y_train.value_counts()
)

print("\nTesting Distribution")

print(
    y_test.value_counts()
)
smote = SMOTE(
    random_state=42,
    k_neighbors=5
)

X_train_smote, y_train_smote = (
    smote.fit_resample(
        X_train,
        y_train
    )
)
print(
    pd.Series(
        y_train_smote
    ).value_counts()
)
rf = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)

rf.fit(
    X_train_smote,
    y_train_smote
)
y_pred = rf.predict(
    X_test
)
acc = accuracy_score(
    y_test,
    y_pred
)

print(
    f"Accuracy = {acc:.4f}"
)
print(
    classification_report(
        y_test,
        y_pred
    )
)
!pip install xgboost -q
from xgboost import XGBClassifier

xgb_disease = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    random_state=42,
    eval_metric="mlogloss"
)

xgb_disease.fit(
    X_train_smote,
    y_train_smote
)

y_pred = xgb_disease.predict(X_test)
from sklearn.metrics import (
    accuracy_score,
    classification_report
)

print(
    "Accuracy:",
    accuracy_score(
        y_test,
        y_pred
    )
)

print(
    classification_report(
        y_test,
        y_pred
    )
)
cm = confusion_matrix(
    y_test,
    y_pred
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Normal",
        "Transmural",
        "Subendocardial"
    ]
)

disp.plot(
    cmap="Blues"
)

plt.show()
importance_df = pd.DataFrame({

    "Feature": X.columns,

    "Importance":
    rf.feature_importances_

})

importance_df = (
    importance_df
    .sort_values(
        "Importance",
        ascending=False
    )
)

importance_df.head(20)
top20 = importance_df.head(20)

plt.figure(figsize=(10,8))

plt.barh(
    top20["Feature"][::-1],
    top20["Importance"][::-1]
)

plt.title(
    "Random Forest Feature Importance"
)

plt.show()
import joblib

joblib.dump(
    rf,
    "disease_classifier_rf.pkl"
)

print("Model Saved")
leakage_features = [
    "ST_p95",
    "ST_p05",
    "ST_mean",
    "ST_segment_deviation",
    "ST_std"
]

X_clean = feature_df.drop(
    columns=[
        "Signal_ID",
        "Disease_Label",
        "Severity_Label"
    ] + leakage_features,
    errors="ignore"
)

y_clean = feature_df["Disease_Label"]

print(X_clean.shape)
print(X_clean.columns.tolist())
from sklearn.model_selection import train_test_split

X_train_clean, X_test_clean, y_train_clean, y_test_clean = train_test_split(
    X_clean,
    y_clean,
    test_size=0.2,
    stratify=y_clean,
    random_state=42
)

print(X_train_clean.shape)
print(X_test_clean.shape)
from imblearn.over_sampling import SMOTE

smote = SMOTE(
    random_state=42,
    k_neighbors=5
)

X_train_smote_clean, y_train_smote_clean = smote.fit_resample(
    X_train_clean,
    y_train_clean
)

print(pd.Series(y_train_smote_clean).value_counts())
from sklearn.ensemble import RandomForestClassifier

rf_clean = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)

rf_clean.fit(
    X_train_smote_clean,
    y_train_smote_clean
)
y_pred_clean = rf_clean.predict(
    X_test_clean
)
from sklearn.metrics import accuracy_score, classification_report

print(
    "Accuracy:",
    accuracy_score(
        y_test_clean,
        y_pred_clean
    )
)

print(
    classification_report(
        y_test_clean,
        y_pred_clean
    )
)
print(X_clean.columns)
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from sklearn.ensemble import RandomForestClassifier

from imblearn.over_sampling import SMOTE

import matplotlib.pyplot as plt

import joblib
feature_df = pd.read_csv(
    '/content/drive/MyDrive/labeled_dataset.csv'
)

print(feature_df.shape)
severity_leakage = [
    "ST_p95",
    "ST_p05",
    "ST_mean",
    "ST_segment_deviation",
    "ST_std",
    "Q_depth_p95",
    "T_amp_mean",
    "ST_slope",
    "T_wave_inversion"
]
X_sev_clean = feature_df.drop(
    columns=[
        "Signal_ID",
        "Disease_Label",
        "Severity_Label"
    ] + severity_leakage,
    errors="ignore"
)

y = feature_df["Severity_Label"]

print(X_sev_clean.shape)
print(y.value_counts())
print(
    pd.Series(y).value_counts()
)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)
print(y_train.value_counts())
smote = SMOTE(
    random_state=42,
    k_neighbors=5
)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train,
    y_train
)

print(
    pd.Series(y_train_smote).value_counts()
)
rf_severity = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)

rf_severity.fit(
    X_train_smote,
    y_train_smote
)
y_pred = rf_severity.predict(
    X_test
)
acc = accuracy_score(
    y_test,
    y_pred
)

print(
    f"Accuracy = {acc:.4f}"
)
print(
    classification_report(
        y_test,
        y_pred
    )
)
xgb_severity = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    random_state=42,
    eval_metric="mlogloss"
)

xgb_severity.fit(
    X_train_sev_smote,
    y_train_sev_smote
)

y_pred_sev = xgb_severity.predict(
    X_test_sev
)
y_pred = xgb_severity.predict(
    X_test_sev
)
acc = accuracy_score(
    y_test,
    y_pred
)

print(
    f"Accuracy = {acc:.4f}"
)
cm = confusion_matrix(
    y_test,
    y_pred
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm
)

disp.plot(
    cmap="Blues"
)

plt.show()
importance_df = pd.DataFrame({

    "Feature": X.columns,

    "Importance":
    rf_severity.feature_importances_

})

importance_df = (
    importance_df
    .sort_values(
        "Importance",
        ascending=False
    )
)

importance_df.head(20)
top20 = importance_df.head(20)

plt.figure(figsize=(10,8))

plt.barh(
    top20["Feature"][::-1],
    top20["Importance"][::-1]
)

plt.title(
    "Severity Classification Feature Importance"
)

plt.show()

joblib.dump(
    rf_severity,
    "severity_classifier.pkl"
)

print("Model Saved")
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from sklearn.ensemble import RandomForestClassifier

from imblearn.over_sampling import SMOTE

import matplotlib.pyplot as plt

import joblib
feature_df = pd.read_csv(
    '/content/drive/MyDrive/labeled_dataset.csv'
)

print(feature_df.shape)
severity_leakage = [
    "ST_p95",
    "ST_p05",
    "ST_mean",
    "ST_segment_deviation",
    "ST_std",
    "Q_depth_p95",
    "T_amp_mean",
    "ST_slope",
    "T_wave_inversion"
]

X_sev_clean = feature_df.drop(
    columns=[
        "Signal_ID",
        "Disease_Label",
        "Severity_Label"
    ] + severity_leakage,
    errors="ignore"
)

y_sev_clean = feature_df["Severity_Label"]

print("Remaining Features:", len(X_sev_clean.columns))
print(X_sev_clean.columns.tolist())
for col in severity_leakage:
    print(col, col in X_sev_clean.columns)
from sklearn.model_selection import train_test_split

X_train_sev, X_test_sev, y_train_sev, y_test_sev = train_test_split(
    X_sev_clean,
    y_sev_clean,
    test_size=0.2,
    stratify=y_sev_clean,
    random_state=42
)

print(X_train_sev.shape)
print(X_test_sev.shape)
from imblearn.over_sampling import SMOTE

smote = SMOTE(
    random_state=42,
    k_neighbors=5
)

X_train_sev_smote, y_train_sev_smote = smote.fit_resample(
    X_train_sev,
    y_train_sev
)

print(pd.Series(y_train_sev_smote).value_counts())
from sklearn.ensemble import RandomForestClassifier

rf_sev_clean = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)

rf_sev_clean.fit(
    X_train_sev_smote,
    y_train_sev_smote
)
y_pred_sev = rf_sev_clean.predict(
    X_test_sev
)
from sklearn.metrics import (
    accuracy_score,
    classification_report
)

print(
    "Accuracy:",
    accuracy_score(
        y_test_sev,
        y_pred_sev
    )
)

print(
    classification_report(
        y_test_sev,
        y_pred_sev
    )
)
importance_df = pd.DataFrame({
    "Feature": X_sev_clean.columns,
    "Importance": rf_sev_clean.feature_importances_
})

importance_df = importance_df.sort_values(
    "Importance",
    ascending=False
)

print(importance_df.head(20))