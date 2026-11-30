#!/usr/bin/env python3
"""
Direct audio comparison without database - compare two audio files
"""

import analyze as a
import os
import numpy as np
from scipy.spatial import distance

def compare_audio_files(file1_path, file2_path):
    """Compare two audio files and return similarity score"""
    print(f"Comparing:")
    print(f"  File 1: {os.path.basename(file1_path)}")
    print(f"  File 2: {os.path.basename(file2_path)}")
    print("-" * 50)
    
    try:
        # Generate spectrograms for both files
        print("Generating spectrograms...")
        framerate1, f1, t1, spect1 = a.spectrogram(file1_path)
        framerate2, f2, t2, spect2 = a.spectrogram(file2_path)
        
        # Generate fingerprints using both methods
        print("Generating fingerprints...")
        
        # Method 1: Peak frequencies
        fp1_method1 = a.fingerprint(f1, spect1)
        fp2_method1 = a.fingerprint(f2, spect2)
        
        # Method 2: Octave-based (need to adjust parameters)
        fp1_method2 = a.fingerprint2(f1, spect1, framerate1)
        fp2_method2 = a.fingerprint2(f2, spect2, framerate2)
        
        # Calculate similarities
        print("\nCalculating similarities...")
        
        # For method 1 (make sure they're same length for comparison)
        min_len1 = min(len(fp1_method1), len(fp2_method1))
        if min_len1 > 0:
            similarity1 = 1 - distance.cosine(fp1_method1[:min_len1], fp2_method1[:min_len1])
            print(f"Method 1 similarity: {similarity1:.4f} (higher = more similar)")
        
        # For method 2
        min_len2 = min(len(fp1_method2), len(fp2_method2))
        if min_len2 > 0:
            similarity2 = 1 - distance.cosine(fp1_method2[:min_len2], fp2_method2[:min_len2])
            print(f"Method 2 similarity: {similarity2:.4f} (higher = more similar)")
        
        # Simple interpretation
        avg_similarity = (similarity1 + similarity2) / 2
        print(f"\nAverage similarity: {avg_similarity:.4f}")
        
        if avg_similarity > 0.8:
            print("🎵 Very similar - likely the same song!")
        elif avg_similarity > 0.6:
            print("🎶 Moderately similar - could be related")
        elif avg_similarity > 0.4:
            print("🎧 Some similarity detected")
        else:
            print("🔇 Low similarity - likely different songs")
            
        return avg_similarity
        
    except Exception as e:
        print(f"Error comparing files: {e}")
        return 0.0

def interactive_comparison():
    """Interactive file comparison"""
    print("=== Freezam Audio Comparison (No Database Needed) ===\n")
    
    # List available files
    wav_dir = "./music/wav"
    snippet_dir = "./music/snippet"
    
    all_files = []
    
    if os.path.exists(wav_dir):
        wav_files = [os.path.join(wav_dir, f) for f in os.listdir(wav_dir) if f.endswith('.wav')]
        all_files.extend(wav_files)
    
    if os.path.exists(snippet_dir):
        snippet_files = [os.path.join(snippet_dir, f) for f in os.listdir(snippet_dir) if f.endswith('.wav')]
        all_files.extend(snippet_files)
    
    if not all_files:
        print("No WAV files found!")
        return
    
    print("Available audio files:")
    for i, file_path in enumerate(all_files):
        print(f"{i+1:2d}. {os.path.basename(file_path)} ({os.path.dirname(file_path)})")
    
    print("\nExample comparisons:")
    print("1. Compare a snippet with full songs")
    print("2. Compare two full songs")
    
    # Example: Compare snippet with first few songs
    if len(all_files) >= 3:
        print(f"\n=== Example: Comparing snippet with full songs ===")
        
        # Find a snippet file
        snippet_file = None
        full_song = None
        
        for file_path in all_files:
            if "snippet" in file_path:
                snippet_file = file_path
                break
        
        for file_path in all_files:
            if "wav" in file_path and "snippet" not in file_path:
                full_song = file_path
                break
        
        if snippet_file and full_song:
            print(f"\nComparing snippet vs full song:")
            compare_audio_files(snippet_file, full_song)
            
            print(f"\n" + "="*60)
            print("You can now manually compare any two files by modifying this script!")
            print("Just change the file paths in the compare_audio_files() function call.")

if __name__ == "__main__":
    interactive_comparison()
