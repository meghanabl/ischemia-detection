import argparse
from pipeline import ClinicalECGPipeline


def parse_args():
    parser = argparse.ArgumentParser(
        description='Extract ECG features from a raw dataset using the ClinicalECGPipeline.'
    )
    parser.add_argument(
        '--input', '-i',
        default='ecg_dataset.csv',
        help='Path to the raw ECG input CSV file. The last column should be the label/target.'
    )
    parser.add_argument(
        '--output', '-o',
        default='extracted_features_duchiychev.csv',
        help='Path to save the extracted features CSV file.'
    )
    parser.add_argument(
        '--sampling-rate', '-s',
        type=int,
        default=250,
        help='Sampling rate used for ECG processing.'
    )
    return parser.parse_args()


def main():
    args = parse_args()
    print(f'Initializing ClinicalECGPipeline with sampling_rate={args.sampling_rate}...')
    pipeline = ClinicalECGPipeline(sampling_rate=args.sampling_rate)
    print(f'Processing dataset: {args.input}')
    pipeline.process_batch(args.input, args.output)
    print(f'Feature extraction complete. Output saved to: {args.output}')


if __name__ == '__main__':
    main()
