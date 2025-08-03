# preprocess_audio.py
import os
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

# Define paths
DATASET_PATH = 'Data/genres_original'
SPECTROGRAM_PATH = 'Data/spectrograms'

def create_spectrograms(dataset_path, spectrogram_path, n_fft=2048, hop_length=512):
    """
    Loads audio files from the dataset path, converts them to mel-spectrograms,
    and saves them as images in the spectrogram path.
    """
    if not os.path.exists(spectrogram_path):
        os.makedirs(spectrogram_path)

    genres = os.listdir(dataset_path)
    for genre in genres:
        genre_path = os.path.join(dataset_path, genre)
        if not os.path.isdir(genre_path):
            continue

        # Create a directory for the genre's spectrograms
        spectrogram_genre_path = os.path.join(spectrogram_path, genre)
        if not os.path.exists(spectrogram_genre_path):
            os.makedirs(spectrogram_genre_path)

        print(f"Processing genre: {genre}")
        for filename in os.listdir(genre_path):
            if filename.endswith('.wav'):
                file_path = os.path.join(genre_path, filename)
                
                try:
                    # Load audio file
                    y, sr = librosa.load(file_path, duration=30)
                    
                    # Generate mel-spectrogram
                    S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length)
                    S_DB = librosa.power_to_db(S, ref=np.max)

                    # Plot and save the spectrogram
                    plt.figure(figsize=(10, 4))
                    librosa.display.specshow(S_DB, sr=sr, hop_length=hop_length, x_axis='time', y_axis='mel')
                    plt.colorbar(format='%+2.0f dB')
                    plt.title(f'Mel-spectrogram for {filename}')
                    
                    # Save the figure
                    output_filename = os.path.splitext(filename)[0] + '.png'
                    output_path = os.path.join(spectrogram_genre_path, output_filename)
                    plt.savefig(output_path)
                    plt.close()

                except Exception as e:
                    print(f"Error processing {file_path}: {e}")

if __name__ == '__main__':
    print("Starting audio preprocessing...")
    create_spectrograms(DATASET_PATH, SPECTROGRAM_PATH)
    print("Preprocessing complete. Spectrograms saved.")
