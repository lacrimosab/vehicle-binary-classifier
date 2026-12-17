import librosa
import numpy as np
import pandas as pd

SAMPLE_RATE = 22050
DURATION = 5
N_FFT = 1024
HOP_LENGTH = 256


def extract_features(path):
    y, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)


    target_length = SAMPLE_RATE * DURATION
    start = max(0, (len(y) - target_length) // 2)
    y = y[start:start + target_length]

    peak = np.max(np.abs(y))

    if peak > 0:
        y = y / peak

    # stft
    S = np.abs(librosa.stft(
        y,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    ))


    rms = librosa.feature.rms(
        y=y,
        frame_length=N_FFT,
        hop_length=HOP_LENGTH
    )


    zcr = librosa.feature.zero_crossing_rate(
        y,
        frame_length=N_FFT,
        hop_length=HOP_LENGTH
    )


    frames = librosa.util.frame(
        np.pad(y, N_FFT // 2),
        frame_length=N_FFT,
        hop_length=HOP_LENGTH
    )

    min_lag = int(np.ceil(sr / 400))
    max_lag = int(sr / 50)

    periodicity = []

    for frame in frames.T:

        frame = frame - np.mean(frame)

        ac = np.correlate(frame, frame, mode="full")
        ac = ac[len(frame) - 1:]

        if ac[0] > 0:
            ac = ac / ac[0]

            strength = np.max(ac[min_lag:max_lag + 1])
            periodicity.append(max(0.0, strength))
        else:
            periodicity.append(0.0)

    periodicity = np.array(periodicity)

    frequencies = librosa.fft_frequencies(
        sr=sr,
        n_fft=N_FFT
    )

    power = S ** 2

    low_energy = np.sum(power[frequencies <= 300], axis=0)
    total_energy = np.sum(power, axis=0)

    low_ratio = low_energy / (total_energy + 1e-10)

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=13,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )


    features = {}

    for name, values in [
        ("rms", rms),
        ("zcr", zcr),
        ("periodicity", periodicity),
        ("low_ratio", low_ratio)
    ]:
        features[name + "_mean"] = np.mean(values)
        features[name + "_std"] = np.std(values)

    for i in range(13):
        features[f"mfcc_{i+1}_mean"] = np.mean(mfcc[i])
        features[f"mfcc_{i+1}_std"] = np.std(mfcc[i])

    return features


def main():
    metadata = pd.read_csv("metadata.csv")
    records = []

    for index, row in metadata.iterrows():
        features = extract_features(row["path"])

        record = row.to_dict()
        record.update(features)

        records.append(record)

        print(f"Processed {index + 1}/{len(metadata)}")

    df = pd.DataFrame(records)
    df.to_csv("features.csv", index=False)

    print("\nFeature extraction completed.")
    print("Dataset shape:", df.shape)


if __name__ == "__main__":
    main()