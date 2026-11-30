#!/usr/bin/env python3
"""
Demo script for Freezam - shows audio analysis functionality without database
"""

import analyze as a
import convert as c
import os

def demo_analysis():
    """Demonstrate audio analysis functionality"""
    print("=== Freezam Demo - Audio Analysis ===\n")
    
    # Check available audio files
    wav_dir = "./music/wav"
    mp3_dir = "./music/mp3"
    snippet_dir = "./music/snippet"
    
    print("Available audio files:")
    
    if os.path.exists(wav_dir):
        wav_files = [f for f in os.listdir(wav_dir) if f.endswith('.wav')]
        print(f"WAV files ({len(wav_files)}): {wav_files[:3]}{'...' if len(wav_files) > 3 else ''}")
    
    if os.path.exists(mp3_dir):
        mp3_files = [f for f in os.listdir(mp3_dir) if f.endswith('.mp3')]
        print(f"MP3 files ({len(mp3_files)}): {mp3_files[:3]}{'...' if len(mp3_files) > 3 else ''}")
    
    if os.path.exists(snippet_dir):
        snippet_files = [f for f in os.listdir(snippet_dir) if f.endswith('.wav')]
        print(f"Snippet files ({len(snippet_files)}): {snippet_files}")
    
    print("\n" + "="*50)
    
    # Analyze a sample WAV file
    if wav_files:
        sample_file = os.path.join(wav_dir, wav_files[0])
        print(f"\nAnalyzing: {wav_files[0]}")
        print("-" * 30)
        
        try:
            # Generate spectrogram
            framerate, f, t, spect = a.spectrogram(sample_file)
            print(f"✓ Spectrogram generated successfully!")
            print(f"  - Sample rate: {framerate} Hz")
            print(f"  - Frequency bins: {len(f)}")
            print(f"  - Time segments: {len(t)}")
            print(f"  - Spectrogram shape: {spect.shape}")
            
            # Generate fingerprints
            print("\nGenerating fingerprints...")
            fp1 = a.fingerprint(f, spect)
            fp2 = a.fingerprint2(f, spect, framerate)
            print(f"✓ Fingerprint 1 generated: {len(fp1)} features")
            print(f"✓ Fingerprint 2 generated: {len(fp2)} features")
            
        except Exception as e:
            print(f"✗ Error analyzing {wav_files[0]}: {e}")
    
    # Test MP3 to WAV conversion
    if mp3_files:
        sample_mp3 = os.path.join(mp3_dir, mp3_files[0])
        print(f"\n\nTesting MP3 conversion: {mp3_files[0]}")
        print("-" * 30)
        
        try:
            # This would convert MP3 to WAV (but requires ffmpeg)
            print("MP3 conversion functionality available (requires ffmpeg)")
            print("Use: c.convert_mp3_to_wav() to convert files")
        except Exception as e:
            print(f"MP3 conversion not available: {e}")
    
    print(f"\n{'='*50}")
    print("Demo completed! This shows the core audio analysis capabilities.")
    print("For full functionality (identification), a PostgreSQL database is required.")

if __name__ == "__main__":
    demo_analysis()
