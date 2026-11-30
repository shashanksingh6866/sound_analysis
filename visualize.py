#!/usr/bin/env python3
"""
Spectrogram visualization demo for Freezam
"""

import analyze as a
import matplotlib.pyplot as plt
import os

def visualize_audio():
    """Create and display spectrogram visualization"""
    print("=== Freezam Spectrogram Visualization ===\n")
    
    # Pick a sample file
    wav_dir = "./music/wav"
    if os.path.exists(wav_dir):
        wav_files = [f for f in os.listdir(wav_dir) if f.endswith('.wav')]
        if wav_files:
            sample_file = os.path.join(wav_dir, wav_files[0])
            print(f"Analyzing: {wav_files[0]}")
            
            try:
                # Generate spectrogram
                framerate, f, t, spect = a.spectrogram(sample_file)
                print(f"Sample rate: {framerate} Hz")
                print(f"Duration: {t[-1]:.2f} seconds")
                print(f"Frequency range: {f[0]:.1f} - {f[-1]:.1f} Hz")
                
                # Display spectrogram (this will open a matplotlib window)
                print("\nGenerating spectrogram plot...")
                print("(A matplotlib window should open showing the spectrogram)")
                a.plot_spectrogram(f, t, spect)
                
            except Exception as e:
                print(f"Error: {e}")
        else:
            print("No WAV files found in music/wav directory")
    else:
        print("music/wav directory not found")

if __name__ == "__main__":
    visualize_audio()
