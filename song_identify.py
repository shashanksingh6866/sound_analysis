#!/usr/bin/env python3
"""
Song Identification System - Find which song a snippet belongs to
Enhanced with Type 2 fingerprinting and confidence scoring
"""

import analyze as a
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import distance
import logging

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

def sliding_window_match(snippet_fp, song_fp, window_size=None):
    """
    Use sliding window approach to find best match within a song
    This simulates how Shazam finds matches at different time offsets
    """
    if window_size is None:
        window_size = len(snippet_fp)
    
    if len(song_fp) < window_size:
        return 0.0, 0
    
    best_similarity = 0.0
    best_offset = 0
    
    # Slide the window through the song
    for offset in range(len(song_fp) - window_size + 1):
        song_window = song_fp[offset:offset + window_size]
        
        try:
            # Calculate similarity for this window
            similarity = 1 - distance.cosine(snippet_fp, song_window)
            if similarity > best_similarity:
                best_similarity = similarity
                best_offset = offset
        except:
            continue
    
    return best_similarity, best_offset

def identify_song_advanced(snippet_path, song_directory="./music/wav", confidence_threshold=0.6):
    """
    Advanced song identification using both fingerprinting methods
    """
    print(f"\n🔍 ADVANCED SONG IDENTIFICATION")
    print(f"{'='*60}")
    print(f"Snippet: {os.path.basename(snippet_path)}")
    print(f"Searching in: {song_directory}")
    print(f"Confidence threshold: {confidence_threshold}")
    
    # Process the snippet
    print(f"\n📊 Processing snippet...")
    try:
        framerate_snippet, f_snippet, t_snippet, spect_snippet = a.spectrogram(snippet_path)
        fp_snippet_m1 = a.fingerprint(f_snippet, spect_snippet)
        fp_snippet_m2 = a.fingerprint2(f_snippet, spect_snippet, framerate_snippet)
        
        print(f"✅ Snippet processed: {len(fp_snippet_m1)} features (Method 1), {fp_snippet_m2.shape} (Method 2)")
    except Exception as e:
        print(f"❌ Error processing snippet: {e}")
        return None
    
    # Get all songs in directory
    if not os.path.exists(song_directory):
        print(f"❌ Directory {song_directory} not found!")
        return None
    
    song_files = [f for f in os.listdir(song_directory) if f.endswith('.wav')]
    if not song_files:
        print(f"❌ No WAV files found in {song_directory}")
        return None
    
    print(f"\n🎵 Analyzing {len(song_files)} songs...")
    
    results = []
    
    for i, song_file in enumerate(song_files):
        song_path = os.path.join(song_directory, song_file)
        print(f"   {i+1:2d}/{len(song_files)}: {song_file[:30]}{'...' if len(song_file) > 30 else ''}")
        
        try:
            # Process the song
            framerate_song, f_song, t_song, spect_song = a.spectrogram(song_path)
            fp_song_m1 = a.fingerprint(f_song, spect_song)
            fp_song_m2 = a.fingerprint2(f_song, spect_song, framerate_song)
            
            # Method 1: Sliding window matching
            similarity_m1, offset_m1 = sliding_window_match(fp_snippet_m1, fp_song_m1)
            
            # Method 2: Octave-based matching with flattened fingerprints
            fp_snippet_m2_flat = fp_snippet_m2.flatten()
            fp_song_m2_flat = fp_song_m2.flatten()
            similarity_m2, offset_m2 = sliding_window_match(fp_snippet_m2_flat, fp_song_m2_flat, 
                                                          window_size=len(fp_snippet_m2_flat))
            
            # Combined confidence score
            confidence = (similarity_m1 + similarity_m2) / 2
            
            results.append({
                'song': song_file,
                'path': song_path,
                'confidence': confidence,
                'method1_similarity': similarity_m1,
                'method2_similarity': similarity_m2,
                'method1_offset': offset_m1,
                'method2_offset': offset_m2,
                'duration': len(t_song)
            })
            
        except Exception as e:
            print(f"      ⚠️  Error processing {song_file}: {e}")
            continue
    
    # Sort by confidence
    results.sort(key=lambda x: x['confidence'], reverse=True)
    
    # Display results
    print(f"\n🏆 IDENTIFICATION RESULTS")
    print(f"{'='*60}")
    
    if not results:
        print("❌ No results - all songs failed to process")
        return None
    
    found_match = False
    for i, result in enumerate(results[:5]):  # Show top 5
        confidence = result['confidence']
        
        # Status indicator
        if confidence >= confidence_threshold:
            status = "🟢 MATCH"
            found_match = True
        elif confidence >= confidence_threshold - 0.1:
            status = "🟡 POSSIBLE"
        else:
            status = "🔴 NO MATCH"
        
        print(f"{i+1:2d}. {status} {result['song'][:40]}")
        print(f"     Confidence: {confidence:.4f}")
        print(f"     Method 1: {result['method1_similarity']:.4f} (offset: {result['method1_offset']})")
        print(f"     Method 2: {result['method2_similarity']:.4f} (offset: {result['method2_offset']})")
        print(f"     Song duration: {result['duration']} windows")
        print()
    
    # Best match analysis
    best_match = results[0]
    print(f"🎯 BEST MATCH: {best_match['song']}")
    print(f"   Overall confidence: {best_match['confidence']:.4f}")
    
    if best_match['confidence'] >= confidence_threshold:
        print(f"✅ HIGH CONFIDENCE MATCH FOUND!")
        print(f"   The snippet likely comes from '{best_match['song']}'")
        if best_match['method1_offset'] > 0:
            print(f"   Estimated position: ~{best_match['method1_offset']} windows into the song")
    else:
        print(f"❌ NO HIGH CONFIDENCE MATCH FOUND")
        print(f"   The snippet might not be from any of these songs")
        print(f"   Or the audio quality/version might be significantly different")
    
    # Visualize top matches if requested
    visualize_identification_results(results[:3], snippet_path)
    
    return results

def visualize_identification_results(top_results, snippet_path):
    """Visualize the identification results"""
    if not top_results:
        return
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # Confidence scores
    songs = [r['song'][:20] + '...' if len(r['song']) > 20 else r['song'] for r in top_results]
    confidences = [r['confidence'] for r in top_results]
    method1_scores = [r['method1_similarity'] for r in top_results]
    method2_scores = [r['method2_similarity'] for r in top_results]
    
    x = np.arange(len(songs))
    width = 0.25
    
    ax1.bar(x - width, confidences, width, label='Overall Confidence', color='green', alpha=0.7)
    ax1.bar(x, method1_scores, width, label='Method 1 (Peak Freq)', color='blue', alpha=0.7)
    ax1.bar(x + width, method2_scores, width, label='Method 2 (Octave)', color='red', alpha=0.7)
    
    ax1.set_ylabel('Similarity Score')
    ax1.set_title(f'Song Identification Results for {os.path.basename(snippet_path)}')
    ax1.set_xticks(x)
    ax1.set_xticklabels(songs, rotation=45, ha='right')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 1)
    
    # Confidence threshold line
    ax1.axhline(y=0.6, color='orange', linestyle='--', alpha=0.8, label='Confidence Threshold')
    
    # Match positions (offsets)
    offsets = [r['method1_offset'] for r in top_results]
    durations = [r['duration'] for r in top_results]
    
    ax2.bar(x, offsets, color='purple', alpha=0.7)
    ax2.set_ylabel('Match Position (Windows)')
    ax2.set_title('Estimated Position of Match in Songs')
    ax2.set_xticks(x)
    ax2.set_xticklabels(songs, rotation=45, ha='right')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def run_identification_test():
    """Run identification test with available snippets"""
    print("🎵 SONG IDENTIFICATION SYSTEM TEST 🎵")
    
    snippet_dir = "./music/snippet"
    if not os.path.exists(snippet_dir):
        print(f"❌ Snippet directory {snippet_dir} not found!")
        return
    
    snippets = [f for f in os.listdir(snippet_dir) if f.endswith('.wav')]
    if not snippets:
        print(f"❌ No snippet files found!")
        return
    
    print(f"Found {len(snippets)} snippet(s): {snippets}")
    
    # Test each snippet
    for snippet_file in snippets:
        snippet_path = os.path.join(snippet_dir, snippet_file)
        print(f"\n{'='*80}")
        results = identify_song_advanced(snippet_path, confidence_threshold=0.55)
        print(f"{'='*80}")

if __name__ == "__main__":
    run_identification_test()
