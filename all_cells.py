pip install kneed
# --- CELL ---
import numpy as np
import pywt
import matplotlib.pyplot as plt

from kneed import KneeLocator
from tqdm import tqdm

# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
denosing validation
# --- CELL ---
pip install neurokit2
# --- CELL ---
import numpy as np
import pandas as pd
import neurokit2 as nk
import matplotlib.pyplot as plt
from tqdm import tqdm
# --- CELL ---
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
# --- CELL ---
def correlation_score(raw, denoised):

    corr = np.corrcoef(
        raw,
        denoised
    )[0,1]

    return corr
# --- CELL ---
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
# --- CELL ---
morphology
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
validation_df = pd.DataFrame(
    results
)

validation_df.head()
# --- CELL ---
validation_df.to_csv(
    "denoising_validation.csv",
    index=False
)

print(
    "Validation Saved"
)
# --- CELL ---
validation_df[
    [
        "Correlation",
        "PRD"
    ]
].describe()
# --- CELL ---
CORRELATION HISTOGRAM
# --- CELL ---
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
# --- CELL ---
PRD HISTOGRAM
# --- CELL ---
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
# --- CELL ---
R PEAK PRESERVATION
# --- CELL ---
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
# --- CELL ---
validation_df["Correlation"].describe()

# --- CELL ---
validation_df["PRD"].describe()
# --- CELL ---
morphology and visual representation
# --- CELL ---
import numpy as np
import matplotlib.pyplot as plt
import pywt
import random
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
morphology preservation validation
# --- CELL ---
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
# --- CELL ---
test on 1st signal
# --- CELL ---
raw = raw_signals[0]

features = extract_morphology(raw)

print(features)
# --- CELL ---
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
# --- CELL ---
morph_df = pd.DataFrame(
    results
)

morph_df.head()
# --- CELL ---
morph_df.describe()
# --- CELL ---
morph_df.to_csv(
    "morphology_preservation_validation.csv",
    index=False
)

print(
    "Saved morphology_preservation.csv"
)
# --- CELL ---
morph_df["QRS_Diff"].hist()
# --- CELL ---
print(morph_df.columns)
# --- CELL ---
morph_df["QRS_Diff"].describe()
# --- CELL ---
morph_df["QRS_Diff"].hist(bins=20)
# --- CELL ---
morph_df["QT_Diff"].isna().mean()
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
print(type(waves["ECG_T_Offsets"]))
print(type(waves["ECG_R_Onsets"]))
print(type(waves["ECG_R_Offsets"]))
# --- CELL ---
print(waves["ECG_R_Onsets"][:10])
print(waves["ECG_R_Offsets"][:10])
print(waves["ECG_T_Offsets"][:10])
# --- CELL ---
debuging qt
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
t_offsets = waves["ECG_T_Offsets"]

print(
    np.sum(np.isnan(t_offsets))
)

print(
    len(t_offsets)
)
# --- CELL ---
feature extraction
# --- CELL ---
import numpy as np
import pandas as pd
import neurokit2 as nk
import pywt

from scipy.stats import entropy
from tqdm import tqdm
# --- CELL ---
INPUT_FILE = "denoised_signals-1.npy"

signals = np.load(
    INPUT_FILE,
    mmap_mode="r"
)

FS = 250

print(signals.shape)
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
feature_df = pd.DataFrame(
    features
)

print(
    feature_df.shape
)

feature_df.head()
# --- CELL ---
feature_df.isna().sum()
# --- CELL ---
feature_df.to_csv(
    "features_test.csv",
    index=False
)
# --- CELL ---
range(100)
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
plotting and caluculating percentile values of the outliers

# --- CELL ---
ids = [21, 2, 3, 20, 26]

for idx in ids:

    signal = signals[idx]

    plt.figure(figsize=(15,4))
    plt.plot(signal)
    plt.title(f"Signal {idx}")
    plt.show()
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
feature_df["T_wave_inversion"].value_counts()
# --- CELL ---
feature extraction on all signals
# --- CELL ---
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
# --- CELL ---
feature_df = pd.read_csv(
    "features_only.csv"
)
# --- CELL ---

feature_df.isna().sum()
# --- CELL ---
feature_df.shape

# --- CELL ---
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

# --- CELL ---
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
# --- CELL ---
feature_df["T_wave_inversion"].value_counts()
# --- CELL ---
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
# --- CELL ---
feature distribution analysis
# --- CELL ---
import pandas as pd

feature_df = pd.read_csv(
    '/content/drive/MyDrive/features_only.csv'
)

print(feature_df.shape)
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
feature_df[
    "T_wave_inversion"
].value_counts()
# --- CELL ---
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
# --- CELL ---
feature_df.describe().to_csv(
    "feature_statistics.csv"
)
# --- CELL ---
feature_df["ST_slope"].describe(
    percentiles=[0.05,0.25,0.50,0.75,0.95]
)
# --- CELL ---
labelling
# --- CELL ---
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
# --- CELL ---
feature_df[["Disease_Label", "Severity_Label"]] = (
    feature_df.apply(assign_labels, axis=1)
)
# --- CELL ---
print(feature_df["Disease_Label"].value_counts())
# --- CELL ---
print(feature_df["Severity_Label"].value_counts())
# --- CELL ---
pd.crosstab(
    feature_df["Disease_Label"],
    feature_df["Severity_Label"]
)
# --- CELL ---
feature_df.groupby("Disease_Label")[
    ["ST_p95", "ST_p05", "Q_depth_p95", "ST_slope"]
].describe()
# --- CELL ---
feature_df[
    feature_df["Disease_Label"] == 1
]["ST_p95"].describe(
    percentiles=[0.25,0.50,0.75]
)
# --- CELL ---
feature_df[
    feature_df["Disease_Label"] == 2
]["ST_p05"].describe(
    percentiles=[0.25,0.50,0.75]
)
# --- CELL ---
feature_df[
    ["Disease_Label", "Severity_Label"]
].value_counts()
# --- CELL ---
pd.crosstab(
    feature_df["Disease_Label"],
    feature_df["Severity_Label"]
)
# --- CELL ---
feature_df.to_csv(
    "labeled_dataset.csv",
    index=False
)

print("Saved successfully")
# --- CELL ---
feature_df.to_csv(
    "labeled_dataset.csv",
    index=False
)
# --- CELL ---
feature_df.to_csv(
    "/content/labeled_dataset.csv",
    index=False
)
# --- CELL ---
data augmentation
# --- CELL ---
!pip install sdv -q
# --- CELL ---
import pandas as pd
import numpy as np

from sdv.single_table import CTGANSynthesizer
from sdv.metadata import SingleTableMetadata

from sklearn.utils import shuffle
# --- CELL ---
feature_df = pd.read_csv('/content/drive/MyDrive/labeled_dataset.csv')

print(feature_df.shape)
feature_df.head()
# --- CELL ---
feature_df = feature_df.drop(
    columns=["Signal_ID"],
    errors="ignore"
)

print(feature_df.shape)
# --- CELL ---
pd.crosstab(
    feature_df["Disease_Label"],
    feature_df["Severity_Label"]
)
# --- CELL ---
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
# --- CELL ---
TARGET = max(
    len(normal),
    len(sub_mod)
)

print("TARGET =", TARGET)
# --- CELL ---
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
# --- CELL ---
tm_mod_balanced = augment_class(
    tm_mod,
    disease_label=1,
    severity_label=1,
    target_size=TARGET,
    epochs=300
)

print(tm_mod_balanced.shape)
# --- CELL ---
tm_sev_balanced = augment_class(
    tm_sev,
    disease_label=1,
    severity_label=2,
    target_size=TARGET,
    epochs=300
)

print(tm_sev_balanced.shape)
# --- CELL ---
sub_sev_balanced = augment_class(
    sub_sev,
    disease_label=2,
    severity_label=2,
    target_size=TARGET,
    epochs=300
)

print(sub_sev_balanced.shape)
# --- CELL ---
normal["is_synthetic"] = 0
sub_mod["is_synthetic"] = 0
# --- CELL ---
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
# --- CELL ---
pd.crosstab(
    balanced_df["Disease_Label"],
    balanced_df["Severity_Label"]
)
# --- CELL ---
balanced_df["is_synthetic"].value_counts()
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
balanced_df.to_csv(
    "balanced_ctgan_dataset.csv",
    index=False
)

print("Saved Successfully")
# --- CELL ---
real.describe()
synthetic.describe()
# --- CELL ---
real_corr = real_df.corr()

syn_corr = synthetic_df.corr()
# --- CELL ---
correct validation of ctgan
# --- CELL ---
real_tm_sev = tm_sev

syn_tm_sev = tm_sev_balanced[
    tm_sev_balanced["is_synthetic"] == 1
]
# --- CELL ---
real_tm_sev["ST_p95"].describe()

syn_tm_sev["ST_p95"].describe()
# --- CELL ---
plt.hist(real_tm_sev["ST_p95"],
         bins=50,
         alpha=0.5)

plt.hist(syn_tm_sev["ST_p95"],
         bins=50,
         alpha=0.5)
# --- CELL ---
abs(
real.mean() -
synthetic.mean()
)
# --- CELL ---
abs(
real.std() -
synthetic.std()
)
# --- CELL ---
corr_real = bal_df[features].corr()

corr_syn = synthetic_df[features].corr()

corr_error = (
    corr_real - corr_syn
).abs().mean().mean()
# --- CELL ---
revised without ctgan
# --- CELL ---
feature analysis
# --- CELL ---
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_selection import mutual_info_classif
# --- CELL ---
feature_df = pd.read_csv(
    '/content/drive/MyDrive/labeled_dataset.csv'
)

print(feature_df.shape)

feature_df.head()
# --- CELL ---
feature_df.info()
# --- CELL ---
pd.crosstab(
    feature_df["Disease_Label"],
    feature_df["Severity_Label"]
)
# --- CELL ---
feature_df.describe()
# --- CELL ---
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
# --- CELL ---
X = feature_df.drop(
    columns=[
        "Disease_Label",
        "Severity_Label","Signal_ID"
    ],
    errors="ignore"
)

y = feature_df["Disease_Label"]

print(X.shape)
# --- CELL ---
mi_scores = mutual_info_classif(
    X,
    y,
    random_state=42
)
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
mi_df.to_csv(
    "feature_importance_MI.csv",
    index=False
)

print(
    "Saved: feature_importance_MI.csv"
)
# --- CELL ---
15 features
# --- CELL ---
top15 = mi_df.head(15)["Feature"].tolist()

corr_top = feature_df[top15].corr()

plt.figure(figsize=(10,8))
sns.heatmap(
    corr_top,
    annot=False,
    cmap="coolwarm"
)

plt.show()
# --- CELL ---
smote balancing
# --- CELL ---
train test splitting leakage prevention
# --- CELL ---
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
# --- CELL ---
feature_df = pd.read_csv(
    '/content/drive/MyDrive/ischemia/labeled_dataset.csv'
)

print(feature_df.shape)
# --- CELL ---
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
# --- CELL ---
print(
    y.value_counts()
)
# --- CELL ---
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

print("Train:", X_train.shape)
print("Test :", X_test.shape)
# --- CELL ---
print("Training Distribution")

print(
    y_train.value_counts()
)

print("\nTesting Distribution")

print(
    y_test.value_counts()
)
# --- CELL ---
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
# --- CELL ---
print(
    pd.Series(
        y_train_smote
    ).value_counts()
)
# --- CELL ---
rf = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)

rf.fit(
    X_train_smote,
    y_train_smote
)
# --- CELL ---
y_pred = rf.predict(
    X_test
)
# --- CELL ---
acc = accuracy_score(
    y_test,
    y_pred
)

print(
    f"Accuracy = {acc:.4f}"
)
# --- CELL ---
print(
    classification_report(
        y_test,
        y_pred
    )
)
# --- CELL ---
xg boost
# --- CELL ---
!pip install xgboost -q
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
import joblib

joblib.dump(
    rf,
    "disease_classifier_rf.pkl"
)

print("Model Saved")
# --- CELL ---
ml model after removing leakage features
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
y_pred_clean = rf_clean.predict(
    X_test_clean
)
# --- CELL ---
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
# --- CELL ---
print(X_clean.columns)
# --- CELL ---
seviarity classifier
# --- CELL ---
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
# --- CELL ---
feature_df = pd.read_csv(
    '/content/drive/MyDrive/ischemia/labeled_dataset.csv'
)

print(feature_df.shape)
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
print(
    pd.Series(y).value_counts()
)
# --- CELL ---
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)
# --- CELL ---
print(y_train.value_counts())
# --- CELL ---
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
# --- CELL ---
rf_severity = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)

rf_severity.fit(
    X_train_smote,
    y_train_smote
)
# --- CELL ---
y_pred = rf_severity.predict(
    X_test
)
# --- CELL ---
acc = accuracy_score(
    y_test,
    y_pred
)

print(
    f"Accuracy = {acc:.4f}"
)
# --- CELL ---
print(
    classification_report(
        y_test,
        y_pred
    )
)
# --- CELL ---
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
# --- CELL ---
y_pred = xgb_severity.predict(
    X_test_sev
)
# --- CELL ---
acc = accuracy_score(
    y_test,
    y_pred
)

print(
    f"Accuracy = {acc:.4f}"
)
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---

# --- CELL ---
joblib.dump(
    rf_severity,
    "severity_classifier.pkl"
)

print("Model Saved")
# --- CELL ---
seviarity training after removing features
# --- CELL ---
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
# --- CELL ---
feature_df = pd.read_csv(
    '/content/drive/MyDrive/labeled_dataset.csv'
)

print(feature_df.shape)
# --- CELL ---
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
# --- CELL ---
for col in severity_leakage:
    print(col, col in X_sev_clean.columns)
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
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
# --- CELL ---
y_pred_sev = rf_sev_clean.predict(
    X_test_sev
)
# --- CELL ---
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
# --- CELL ---
importance_df = pd.DataFrame({
    "Feature": X_sev_clean.columns,
    "Importance": rf_sev_clean.feature_importances_
})

importance_df = importance_df.sort_values(
    "Importance",
    ascending=False
)

print(importance_df.head(20))
# --- CELL ---
xg boost classifier
# --- CELL ---
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

import matplotlib.pyplot as plt
import joblib
# --- CELL ---
X = feature_df.drop(
    columns=[
        "Signal_ID",
        "Disease_Label",
        "Severity_Label"
    ],
    errors="ignore"
)

y = feature_df["Disease_Label"]

print(X.shape)
print(y.value_counts())
# --- CELL ---
%who
# --- CELL ---
import os

print(os.listdir())
# --- CELL ---
import pandas as pd

feature_df = pd.read_csv("labeled_dataset.csv")

print(feature_df.shape)
feature_df.head()
# --- CELL ---
# Features (remove ID and labels)
X = feature_df.drop(
    columns=[
        "Signal_ID",
        "Disease_Label",
        "Severity_Label"
    ],
    errors="ignore"
)

# Target
y = feature_df["Disease_Label"]

print("Feature matrix shape:", X.shape)
print("\nDisease Label Distribution:")
print(y.value_counts())
# --- CELL ---
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training set:", X_train.shape)
print("Testing set :", X_test.shape)
# --- CELL ---
print(feature_df["Disease_Label"].isna().sum())

# --- CELL ---
# Remove rows where Disease_Label is missing
feature_df = feature_df.dropna(subset=["Disease_Label"])

# Check again
print("Missing labels:", feature_df["Disease_Label"].isna().sum())
print("New dataset shape:", feature_df.shape)

# --- CELL ---
# Create feature matrix
X = feature_df.drop(
    columns=[
        "Signal_ID",
        "Disease_Label",
        "Severity_Label"
    ],
    errors="ignore"
)

# Create target
y = feature_df["Disease_Label"]

print("X shape:", X.shape)
print("y shape:", y.shape)
print("\nMissing values in y:", y.isna().sum())
# --- CELL ---
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

print("Training set:", X_train.shape)
print("Testing set :", X_test.shape)

print("\nTraining labels:")
print(y_train.value_counts())
# --- CELL ---
from imblearn.over_sampling import SMOTE

# Apply SMOTE only on the training set
smote = SMOTE(
    random_state=42,
    k_neighbors=5
)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train,
    y_train
)

print("Before SMOTE:")
print(y_train.value_counts())

print("\nAfter SMOTE:")
print(y_train_smote.value_counts())

print("\nBalanced training shape:", X_train_smote.shape)
# --- CELL ---
from xgboost import XGBClassifier

# Create the XGBoost model
xgb_disease = XGBClassifier(
    objective="multi:softmax",
    num_class=3,
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    random_state=42,
    eval_metric="mlogloss"
)

# Train the model
xgb_disease.fit(
    X_train_smote,
    y_train_smote
)

print("✅ XGBoost model trained successfully!")
# --- CELL ---
# Predict disease labels for the test set
y_pred = xgb_disease.predict(X_test)

print("Prediction completed!")
# --- CELL ---
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)

print(f"XGBoost Disease Classification Accuracy: {accuracy*100:.2f}%")
# --- CELL ---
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

print("Remaining features:", X_clean.shape[1])
print("Removed features:")
print(leakage_features)
# --- CELL ---
print(feature_df.columns.tolist())
# --- CELL ---
# Features used to create Disease_Label
leakage_features = [
    "ST_p95",
    "ST_p05",
    "ST_mean",
    "ST_std",
    "ST_segment_deviation"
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

print("Remaining features:", X_clean.shape[1])
# --- CELL ---
from sklearn.model_selection import train_test_split

X_train_clean, X_test_clean, y_train_clean, y_test_clean = train_test_split(
    X_clean,
    y_clean,
    test_size=0.20,
    stratify=y_clean,
    random_state=42
)

print("Training set:", X_train_clean.shape)
print("Testing set :", X_test_clean.shape)

print("\nTraining Label Distribution:")
print(y_train_clean.value_counts())
# --- CELL ---
from imblearn.over_sampling import SMOTE

smote = SMOTE(
    random_state=42,
    k_neighbors=5
)

X_train_clean_smote, y_train_clean_smote = smote.fit_resample(
    X_train_clean,
    y_train_clean
)

print("Before SMOTE:")
print(y_train_clean.value_counts())

print("\nAfter SMOTE:")
print(y_train_clean_smote.value_counts())

print("\nBalanced Training Shape:", X_train_clean_smote.shape)
# --- CELL ---
from xgboost import XGBClassifier

xgb_clean = XGBClassifier(
    objective="multi:softmax",
    num_class=3,
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    random_state=42,
    eval_metric="mlogloss"
)

xgb_clean.fit(
    X_train_clean_smote,
    y_train_clean_smote
)

print("✅ Leakage-free XGBoost model trained successfully!")
# --- CELL ---
# Predict on the unseen test data
y_pred_clean = xgb_clean.predict(X_test_clean)

print("✅ Predictions completed!")
# --- CELL ---
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test_clean, y_pred_clean)

print(f"Leakage-Free XGBoost Accuracy: {accuracy*100:.2f}%")
# --- CELL ---
from sklearn.metrics import classification_report

print(
    classification_report(
        y_test_clean,
        y_pred_clean,
        digits=4
    )
)
# --- CELL ---
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test_clean, y_pred_clean)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Normal", "Transmural", "Subendocardial"]
)

disp.plot(cmap="Blues")

plt.title("Leakage-Free XGBoost Disease Classification")
plt.show()
# --- CELL ---
!pip install shap -q
# --- CELL ---
import shap

print("SHAP version:", shap.__version__)
# --- CELL ---
# Create SHAP explainer
explainer = shap.TreeExplainer(xgb_clean)

print("✅ SHAP Explainer Created")
# --- CELL ---
# Calculate SHAP values for the test dataset
shap_values = explainer.shap_values(X_test_clean)

print("✅ SHAP values calculated!")
# --- CELL ---
# SHAP Summary Plot
shap.summary_plot(
    shap_values,
    X_test_clean,
    max_display=20
)
# --- CELL ---
print(type(shap_values))

if isinstance(shap_values, list):
    print("Number of classes:", len(shap_values))
    for i, sv in enumerate(shap_values):
        print(f"Class {i} shape:", sv.shape)
else:
    print("Shape:", shap_values.shape)
# --- CELL ---
shap.summary_plot(
    shap_values[:, :, 0],
    X_test_clean,
    max_display=20
)
# --- CELL ---
# Class 1 (Transmural)
shap.summary_plot(
    shap_values[:, :, 1],
    X_test_clean,
    max_display=20
)

# Class 2 (Subendocardial)
shap.summary_plot(
    shap_values[:, :, 2],
    X_test_clean,
    max_display=20
)
# --- CELL ---
shap.summary_plot(
    shap_values[:, :, 1],
    X_test_clean,
    max_display=20
)
# --- CELL ---
shap.summary_plot(
    shap_values[:, :, 2],
    X_test_clean,
    max_display=20
)
# --- CELL ---
shap.plots.bar(
    shap.Explanation(
        values=shap_values[:, :, 2],
        data=X_test_clean.values,
        feature_names=X_test_clean.columns
    ),
    max_display=20
)
# --- CELL ---
# Features (all features initially)
X_sev = feature_df.drop(
    columns=[
        "Signal_ID",
        "Disease_Label",
        "Severity_Label"
    ],
    errors="ignore"
)

# Target
y_sev = feature_df["Severity_Label"]

print("Feature matrix:", X_sev.shape)

print("\nSeverity Label Distribution:")
print(y_sev.value_counts())

print("\nMissing values:")
print(y_sev.isna().sum())
# --- CELL ---
from sklearn.model_selection import train_test_split

X_train_sev, X_test_sev, y_train_sev, y_test_sev = train_test_split(
    X_sev,
    y_sev,
    test_size=0.20,
    stratify=y_sev,
    random_state=42
)

print("Training set:", X_train_sev.shape)
print("Testing set :", X_test_sev.shape)

print("\nTraining Severity Distribution:")
print(y_train_sev.value_counts())
# --- CELL ---
from imblearn.over_sampling import SMOTE

smote = SMOTE(
    random_state=42,
    k_neighbors=5
)

X_train_sev_smote, y_train_sev_smote = smote.fit_resample(
    X_train_sev,
    y_train_sev
)

print("Before SMOTE:")
print(y_train_sev.value_counts())

print("\nAfter SMOTE:")
print(y_train_sev_smote.value_counts())

print("\nBalanced Training Shape:", X_train_sev_smote.shape)
# --- CELL ---
from xgboost import XGBClassifier

xgb_severity = XGBClassifier(
    objective="multi:softmax",
    num_class=3,
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    random_state=42,
    eval_metric="mlogloss"
)

xgb_severity.fit(
    X_train_sev_smote,
    y_train_sev_smote
)

print("✅ XGBoost Severity Model Trained Successfully!")
# --- CELL ---
# Predict severity labels
y_pred_sev = xgb_severity.predict(X_test_sev)

print("✅ Severity prediction completed!")
# --- CELL ---
from sklearn.metrics import accuracy_score

accuracy_sev = accuracy_score(
    y_test_sev,
    y_pred_sev
)

print(f"XGBoost Severity Classification Accuracy: {accuracy_sev*100:.2f}%")
# --- CELL ---
# Features used to create Severity_Label
severity_leakage = [
    "ST_p95",
    "ST_p05",
    "ST_mean",
    "ST_std",
    "ST_segment_deviation",
    "ST_slope",
    "T_amp_mean",
    "Q_depth_p95",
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

print("Remaining features:", X_sev_clean.shape[1])
print("Missing labels:", y_sev_clean.isna().sum())
# --- CELL ---
from sklearn.model_selection import train_test_split

X_train_sev_clean, X_test_sev_clean, y_train_sev_clean, y_test_sev_clean = train_test_split(
    X_sev_clean,
    y_sev_clean,
    test_size=0.20,
    stratify=y_sev_clean,
    random_state=42
)

print("Training set:", X_train_sev_clean.shape)
print("Testing set :", X_test_sev_clean.shape)

print("\nTraining Severity Distribution:")
print(y_train_sev_clean.value_counts())
# --- CELL ---
from imblearn.over_sampling import SMOTE

smote = SMOTE(
    random_state=42,
    k_neighbors=5
)

X_train_sev_clean_smote, y_train_sev_clean_smote = smote.fit_resample(
    X_train_sev_clean,
    y_train_sev_clean
)

print("Before SMOTE:")
print(y_train_sev_clean.value_counts())

print("\nAfter SMOTE:")
print(y_train_sev_clean_smote.value_counts())

print("\nBalanced Training Shape:", X_train_sev_clean_smote.shape)
# --- CELL ---
from xgboost import XGBClassifier

xgb_sev_clean = XGBClassifier(
    objective="multi:softmax",
    num_class=3,
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    random_state=42,
    eval_metric="mlogloss"
)

xgb_sev_clean.fit(
    X_train_sev_clean_smote,
    y_train_sev_clean_smote
)

print("✅ Leakage-Free XGBoost Severity Model Trained!")
# --- CELL ---
# Predict severity labels on the test set
y_pred_sev_clean = xgb_sev_clean.predict(X_test_sev_clean)

print("✅ Severity predictions completed!")
# --- CELL ---
from sklearn.metrics import accuracy_score

accuracy_sev_clean = accuracy_score(
    y_test_sev_clean,
    y_pred_sev_clean
)

print(f"Leakage-Free Severity Accuracy: {accuracy_sev_clean*100:.2f}%")
# --- CELL ---
from sklearn.metrics import classification_report

print(classification_report(
    y_test_sev_clean,
    y_pred_sev_clean,
    digits=4
))
# --- CELL ---
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

cm = confusion_matrix(
    y_test_sev_clean,
    y_pred_sev_clean
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Low", "Medium", "High"]
)

disp.plot(cmap="Blues")
plt.title("Leakage-Free XGBoost Severity Classification")
plt.show()
# --- CELL ---
import joblib

joblib.dump(xgb_clean, "xgb_disease_classifier.pkl")
joblib.dump(xgb_sev_clean, "xgb_severity_classifier.pkl")

print("Models saved successfully!")
# --- CELL ---
import shap

explainer_sev = shap.TreeExplainer(xgb_sev_clean)

print("Severity SHAP Explainer Ready")
# --- CELL ---
shap_values_sev = explainer_sev.shap_values(X_test_sev_clean)
# --- CELL ---
joblib.dump(xgb_clean,"disease_classifier.pkl")
joblib.dump(xgb_sev_clean,"severity_classifier.pkl")
# --- CELL ---
import shap

explainer_sev = shap.TreeExplainer(xgb_sev_clean)

print("✅ Severity SHAP Explainer Created")
# --- CELL ---
shap_values_sev = explainer_sev.shap_values(X_test_sev_clean)

print("✅ Severity SHAP Values Calculated")
# --- CELL ---
print(type(shap_values_sev))

if isinstance(shap_values_sev, list):
    print("Number of classes:", len(shap_values_sev))
    for i, sv in enumerate(shap_values_sev):
        print(f"Class {i} shape:", sv.shape)
else:
    print("Shape:", shap_values_sev.shape)
# --- CELL ---
shap.summary_plot(
    shap_values_sev[:, :, 0],
    X_test_sev_clean,
    max_display=20
)
# --- CELL ---
shap.summary_plot(
    shap_values_sev[:, :, 1],
    X_test_sev_clean,
    max_display=20
)
# --- CELL ---
shap.summary_plot(
    shap_values_sev[:, :, 2],
    X_test_sev_clean,
    max_display=20
)
# --- CELL ---
shap.plots.bar(
    shap.Explanation(
        values=shap_values_sev[:, :, 2],
        data=X_test_sev_clean.values,
        feature_names=X_test_sev_clean.columns
    ),
    max_display=20
)
# --- CELL ---
import joblib

joblib.dump(xgb_clean, "xgb_disease_classifier.pkl")
joblib.dump(xgb_sev_clean, "xgb_severity_classifier.pkl")

print("✅ Models saved successfully!")
# --- CELL ---
joblib.dump(
    X_train_clean.columns.tolist(),
    "feature_columns.pkl"
)

print("✅ Feature list saved!")
# --- CELL ---
import os

print(os.listdir())
# --- CELL ---
import joblib

# Load saved models
disease_model = joblib.load("xgb_disease_classifier.pkl")
severity_model = joblib.load("xgb_severity_classifier.pkl")
feature_columns = joblib.load("feature_columns.pkl")

print("✅ Models Loaded Successfully")
# --- CELL ---
import pandas as pd

def predict_ecg(features):

    # Convert dictionary to DataFrame
    sample = pd.DataFrame([features])

    # Arrange columns in the same order used during training
    sample = sample.reindex(columns=feature_columns)

    # Disease prediction
    disease = disease_model.predict(sample)[0]

    # Severity prediction
    severity = severity_model.predict(sample)[0]

    return disease, severity

print("✅ Prediction function created.")
# --- CELL ---
disease_names = {
    0: "Normal",
    1: "Transmural Ischemia",
    2: "Subendocardial Ischemia"
}

severity_names = {
    0: "Low",
    1: "Moderate",
    2: "High"
}

print("Mappings created.")
# --- CELL ---
def predict_ecg(features):

    sample = pd.DataFrame([features])
    sample = sample.reindex(columns=feature_columns)

    disease = disease_model.predict(sample)[0]
    severity = severity_model.predict(sample)[0]

    print("Disease :", disease_names[disease])
    print("Severity:", severity_names[severity])

    return disease, severity
# --- CELL ---
import pandas as pd
import numpy as np

def predict_ecg(features):

    sample = pd.DataFrame([features])
    sample = sample.reindex(columns=feature_columns)

    # Disease prediction
    disease = disease_model.predict(sample)[0]
    disease_prob = disease_model.predict_proba(sample)[0]

    # Severity prediction
    severity = severity_model.predict(sample)[0]
    severity_prob = severity_model.predict_proba(sample)[0]

    print("Disease :", disease_names[disease])
    print("Disease Confidence : {:.2f}%".format(np.max(disease_prob) * 100))

    print()

    print("Severity :", severity_names[severity])
    print("Severity Confidence : {:.2f}%".format(np.max(severity_prob) * 100))

    return disease, severity
# --- CELL ---
sample_features = X_test_sev_clean.iloc[0].to_dict()

predict_ecg(sample_features)
# --- CELL ---
joblib.dump(
    X_train_sev_clean.columns.tolist(),
    "severity_feature_columns.pkl"
)
# --- CELL ---
disease_feature_columns = joblib.load("feature_columns.pkl")
severity_feature_columns = joblib.load("severity_feature_columns.pkl")
# --- CELL ---
def predict_ecg(features):

    # Disease features
    disease_sample = pd.DataFrame([features])
    disease_sample = disease_sample.reindex(columns=disease_feature_columns)

    disease = disease_model.predict(disease_sample)[0]
    disease_prob = disease_model.predict_proba(disease_sample)[0]

    # Severity features
    severity_sample = pd.DataFrame([features])
    severity_sample = severity_sample.reindex(columns=severity_feature_columns)

    severity = severity_model.predict(severity_sample)[0]
    severity_prob = severity_model.predict_proba(severity_sample)[0]

    print("Disease :", disease_names[disease])
    print("Disease Confidence : {:.2f}%".format(disease_prob.max() * 100))

    print()

    print("Severity :", severity_names[severity])
    print("Severity Confidence : {:.2f}%".format(severity_prob.max() * 100))

    return disease, severity
# --- CELL ---
import joblib

joblib.dump(
    X_train_sev_clean.columns.tolist(),
    "severity_feature_columns.pkl"
)

print("✅ Severity feature columns saved!")
# --- CELL ---
disease_feature_columns = joblib.load("feature_columns.pkl")
severity_feature_columns = joblib.load("severity_feature_columns.pkl")
# --- CELL ---
import pandas as pd
import numpy as np

def predict_ecg(features):

    # Disease prediction
    disease_sample = pd.DataFrame([features])
    disease_sample = disease_sample.reindex(columns=disease_feature_columns)

    disease = disease_model.predict(disease_sample)[0]
    disease_prob = disease_model.predict_proba(disease_sample)[0]

    # Severity prediction
    severity_sample = pd.DataFrame([features])
    severity_sample = severity_sample.reindex(columns=severity_feature_columns)

    severity = severity_model.predict(severity_sample)[0]
    severity_prob = severity_model.predict_proba(severity_sample)[0]

    print(f"Disease : {disease_names[disease]}")
    print(f"Disease Confidence : {np.max(disease_prob)*100:.2f}%")

    print()

    print(f"Severity : {severity_names[severity]}")
    print(f"Severity Confidence : {np.max(severity_prob)*100:.2f}%")

    return
# --- CELL ---
sample_features = X_test_sev_clean.iloc[0].to_dict()

predict_ecg(sample_features)
# --- CELL ---
def ecg_pipeline(features):

    print("="*50)
    print("        ECG ANALYSIS REPORT")
    print("="*50)

    predict_ecg(features)

    print("="*50)
    print("Analysis Completed Successfully")
    print("="*50)
# --- CELL ---
sample_features = X_test_sev_clean.iloc[10].to_dict()

ecg_pipeline(sample_features)
# --- CELL ---
import joblib

joblib.dump(xgb_clean, "xgb_disease_classifier.pkl")
joblib.dump(xgb_sev_clean, "xgb_severity_classifier.pkl")

joblib.dump(X_train_clean.columns.tolist(), "disease_feature_columns.pkl")
joblib.dump(X_train_sev_clean.columns.tolist(), "severity_feature_columns.pkl")

print("✅ All models and feature lists saved successfully!")
# --- CELL ---
import os

files = [
    "xgb_disease_classifier.pkl",
    "xgb_severity_classifier.pkl",
    "disease_feature_columns.pkl",
    "severity_feature_columns.pkl"
]

for file in files:
    print(f"{file}: {'✅ Found' if os.path.exists(file) else '❌ Missing'}")
# --- CELL ---
dashboard

# --- CELL ---
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import shap
import json
import os
import subprocess
import sys
import time
import torch
import torch.nn as nn
from streamlit_autorefresh import st_autorefresh
from pipeline import ClinicalECGPipeline

# ==========================================================
# LSTM MODEL
# ==========================================================

class ECGLSTM(nn.Module):
    def __init__(self,
                 input_size=1,
                 hidden_size=128,
                 num_layers=2,
                 num_classes=3):

        super().__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.3,
            bidirectional=True
        )

        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):

        h0 = torch.zeros(
            self.num_layers * 2,
            x.size(0),
            self.hidden_size
        ).to(x.device)

        c0 = torch.zeros(
            self.num_layers * 2,
            x.size(0),
            self.hidden_size
        ).to(x.device)

        out, _ = self.lstm(x, (h0, c0))

        out = self.fc(out[:, -1, :])

        return out


# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="ECG Ischemia Detection Dashboard",
    page_icon="🫀",
    layout="wide"
)

# ==========================================================
# CSS
# ==========================================================

st.markdown("""
<style>

body{
background:#0E1117;
}

.block-container{
padding-top:2rem;
}

.main-title{

font-size:38px;
font-weight:bold;
color:white;
text-align:center;

}

.sub-title{

font-size:18px;
text-align:center;
color:#CCCCCC;

}

.metric-card{

background:#1b1b1b;
padding:15px;
border-radius:12px;
border:1px solid #333;

}

hr{

border:1px solid #333;

}

</style>
""",
unsafe_allow_html=True)

# ==========================================================
# TITLE
# ==========================================================

st.markdown("""
<div class='main-title'>

🫀 ECG Ischemia Detection & Severity Analysis

</div>

<div class='sub-title'>

AI-Based Clinical Decision Support System

Random Forest • XGBoost • LSTM • SHAP

</div>

<hr>

""",
unsafe_allow_html=True)

# ==========================================================
# LOAD MODELS
# ==========================================================

@st.cache_resource
def load_models():

    # ----------------------------
    # Existing Models
    # ----------------------------

    rf_model = joblib.load("rf_model.pkl")

    rf_encoder = joblib.load("label_encoder.pkl")

    pipeline = ClinicalECGPipeline(
        sampling_rate=250
    )

    # ----------------------------
    # LSTM
    # ----------------------------

    lstm_model = None
    lstm_encoder = None
    lstm_ready = False

    try:

        lstm_encoder = joblib.load(
            "lstm_label_encoder.pkl"
        )

        lstm_model = ECGLSTM(
            num_classes=len(
                lstm_encoder.classes_
            )
        )

        lstm_model.load_state_dict(
            torch.load(
                "lstm_model.pth",
                map_location="cpu"
            )
        )

        lstm_model.eval()

        lstm_ready = True

    except:

        lstm_ready = False

    # ----------------------------
    # XGBoost Disease
    # ----------------------------

    disease_model = joblib.load(
        "xgb_disease_classifier.pkl"
    )

    disease_features = joblib.load(
        "disease_feature_columns.pkl"
    )

    # ----------------------------
    # XGBoost Severity
    # ----------------------------

    severity_model = joblib.load(
        "xgb_severity_classifier.pkl"
    )

    severity_features = joblib.load(
        "severity_feature_columns.pkl"
    )

    return (

        rf_model,
        rf_encoder,

        pipeline,

        lstm_model,
        lstm_encoder,
        lstm_ready,

        disease_model,
        severity_model,

        disease_features,
        severity_features

    )


(
rf_model,
label_encoder,

ecg_pipeline,

lstm_model,
lstm_encoder,
lstm_ready,

disease_model,
severity_model,

disease_feature_columns,
severity_feature_columns

) = load_models()

# ==========================================================
# LABELS
# ==========================================================

disease_names = {

0:"Normal",
1:"Transmural Ischemia",
2:"Subendocardial Ischemia"

}

severity_names = {

0:"Low",
1:"Moderate",
2:"High"

}

# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.image(
"https://img.icons8.com/color/96/heart-with-pulse.png",
width=80
)

st.sidebar.title("ECG Input")

input_method = st.sidebar.radio(

"Choose Input Method",

[
"Live Hardware Sync",
"Demo Mode",
"Upload CSV"
]

)

st.sidebar.markdown("---")

st.sidebar.subheader("Model Status")

st.sidebar.success("Random Forest ✔")

st.sidebar.success("LSTM ✔")

st.sidebar.success("XGBoost Disease ✔")

st.sidebar.success("XGBoost Severity ✔")

st.sidebar.markdown("---")

st.sidebar.info(
"""
Lead II ECG

Sampling Rate : 250 Hz

Wavelet : Sym8

SHAP Enabled
"""
)

signal = None


# --- CELL ---
