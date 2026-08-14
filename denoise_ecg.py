import pandas as pd
import matplotlib.pyplot as plt
from pipeline import ClinicalECGPipeline

def main():
    print("--- CardioVision ECG Denoising Utility ---")
    
    # 1. Initialize the clinical pipeline
    pipeline = ClinicalECGPipeline(sampling_rate=250)
    
    # 2. Load the recorded raw ECG data
    # (This is the file generated when you click "Record" in the dashboard)
    try:
        print("Loading raw ECG data from 'recorded_ecg_data.csv'...")
        df = pd.read_csv('recorded_ecg_data.csv', header=None)
        raw_signal = df.iloc[:, 0].values
    except FileNotFoundError:
        print("Error: Could not find 'recorded_ecg_data.csv'.")
        print("Please take a 10-second recording in the Streamlit Dashboard first!")
        return

    # 3. Apply the Adaptive Wavelet Denoising
    print("Applying adaptive wavelet denoising (sym8)...")
    denoised_signal = pipeline.adaptive_denoise(raw_signal)

    # 4. Save the denoised signal to a new CSV file
    denoised_df = pd.DataFrame(denoised_signal, columns=['Denoised_Amplitude'])
    output_filename = 'denoised_ecg_data.csv'
    denoised_df.to_csv(output_filename, index=False)
    print(f"Successfully saved clean signal to '{output_filename}'!")

    # 5. Generate a visual comparison plot
    plt.figure(figsize=(12, 6))
    plt.plot(raw_signal, label="Raw Noisy Signal (ESP32)", color='lightgray', alpha=0.7)
    plt.plot(denoised_signal, label="Denoised Clinical Signal", color='#0044ff', linewidth=1.5)
    plt.title("ECG Denoising Results (Adaptive Wavelet Transform)")
    plt.xlabel("Samples (at 250 Hz)")
    plt.ylabel("Amplitude")
    plt.legend()
    plt.tight_layout()
    
    plot_filename = 'denoising_comparison.png'
    plt.savefig(plot_filename, dpi=300)
    print(f"Saved comparison plot to '{plot_filename}'!")

if __name__ == "__main__":
    main()
