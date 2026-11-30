#!/usr/bin/env python3
"""
Enhanced Audio Comparison with Visual Analysis and Type 2 Fingerprinting
Based on Shazam-like algorithms with improved detection and visualization
"""

import analyze as a
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import distance
from scipy import signal
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

def enhanced_fingerprint_comparison(fp1, fp2, method_name="Unknown"):
    """Enhanced comparison with multiple similarity metrics"""
    results = {}
    
    # Ensure same length for comparison
    min_len = min(len(fp1), len(fp2))
    if min_len == 0:
        return {"similarity": 0.0, "method": method_name, "details": "Empty fingerprints"}
    
    fp1_norm = fp1[:min_len]
    fp2_norm = fp2[:min_len]
    
    # Multiple similarity metrics
    try:
        # Cosine similarity
        cosine_sim = 1 - distance.cosine(fp1_norm, fp2_norm)
        
        # Euclidean distance (normalized)
        euclidean_dist = distance.euclidean(fp1_norm, fp2_norm)
        euclidean_sim = 1 / (1 + euclidean_dist)  # Convert to similarity
        
        # Correlation coefficient
        if np.std(fp1_norm) > 0 and np.std(fp2_norm) > 0:
            correlation = np.corrcoef(fp1_norm, fp2_norm)[0, 1]
        else:
            correlation = 0.0
        
        # Combined similarity score
        combined_sim = (cosine_sim + euclidean_sim + abs(correlation)) / 3
        
        results = {
            "similarity": combined_sim,
            "cosine": cosine_sim,
            "euclidean": euclidean_sim,
            "correlation": correlation,
            "method": method_name,
            "fingerprint_length": min_len
        }
        
    except Exception as e:
        log.error(f"Error in similarity calculation: {e}")
        results = {"similarity": 0.0, "method": method_name, "error": str(e)}
    
    return results

def visualize_comparison(file1_path, file2_path, spect1, spect2, f1, f2, t1, t2, 
                        fp1_method1, fp2_method1, fp1_method2, fp2_method2, results):
    """Create comprehensive visualization of the comparison"""
    
    fig, axes = plt.subplots(3, 2, figsize=(15, 12))
    fig.suptitle(f'Audio Comparison Analysis\n{os.path.basename(file1_path)} vs {os.path.basename(file2_path)}', 
                 fontsize=14, fontweight='bold')
    
    # Spectrograms
    im1 = axes[0,0].pcolormesh(t1, f1[:5000], spect1[:5000], shading='gouraud')  # Limit frequency range for visibility
    axes[0,0].set_title(f'Spectrogram: {os.path.basename(file1_path)}')
    axes[0,0].set_ylabel('Frequency [Hz]')
    axes[0,0].set_xlabel('Time [sec]')
    
    im2 = axes[0,1].pcolormesh(t2, f2[:5000], spect2[:5000], shading='gouraud')
    axes[0,1].set_title(f'Spectrogram: {os.path.basename(file2_path)}')
    axes[0,1].set_ylabel('Frequency [Hz]')
    axes[0,1].set_xlabel('Time [sec]')
    
    # Fingerprint Method 1 comparison
    axes[1,0].plot(fp1_method1, 'b-', label=os.path.basename(file1_path), alpha=0.7)
    axes[1,0].plot(fp2_method1, 'r-', label=os.path.basename(file2_path), alpha=0.7)
    axes[1,0].set_title(f'Method 1 Fingerprints (Similarity: {results["method1"]["similarity"]:.3f})')
    axes[1,0].set_ylabel('Normalized Frequency')
    axes[1,0].set_xlabel('Time Window')
    axes[1,0].legend()
    axes[1,0].grid(True, alpha=0.3)
    
    # Fingerprint Method 2 comparison (if available)
    if len(fp1_method2) > 0 and len(fp2_method2) > 0:
        # For method 2, we'll plot the first octave or flatten if multi-dimensional
        if fp1_method2.ndim > 1:
            fp1_plot = fp1_method2[:, 0] if fp1_method2.shape[1] > 0 else fp1_method2.flatten()
            fp2_plot = fp2_method2[:, 0] if fp2_method2.shape[1] > 0 else fp2_method2.flatten()
        else:
            fp1_plot = fp1_method2
            fp2_plot = fp2_method2
            
        axes[1,1].plot(fp1_plot, 'b-', label=os.path.basename(file1_path), alpha=0.7)
        axes[1,1].plot(fp2_plot, 'r-', label=os.path.basename(file2_path), alpha=0.7)
        axes[1,1].set_title(f'Method 2 Fingerprints (Similarity: {results["method2"]["similarity"]:.3f})')
        axes[1,1].set_ylabel('Power per Octave')
        axes[1,1].set_xlabel('Time Window')
        axes[1,1].legend()
        axes[1,1].grid(True, alpha=0.3)
    else:
        axes[1,1].text(0.5, 0.5, 'Method 2 fingerprints\nnot available', 
                      ha='center', va='center', transform=axes[1,1].transAxes)
        axes[1,1].set_title('Method 2 Fingerprints')
    
    # Similarity metrics visualization
    methods = ['Method 1', 'Method 2', 'Average']
    similarities = [
        results["method1"]["similarity"],
        results["method2"]["similarity"],
        results["average_similarity"]
    ]
    
    bars = axes[2,0].bar(methods, similarities, color=['skyblue', 'lightcoral', 'lightgreen'])
    axes[2,0].set_title('Similarity Scores')
    axes[2,0].set_ylabel('Similarity (0-1)')
    axes[2,0].set_ylim(0, 1)
    axes[2,0].grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, sim in zip(bars, similarities):
        height = bar.get_height()
        axes[2,0].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                      f'{sim:.3f}', ha='center', va='bottom')
    
    # Detailed metrics table
    axes[2,1].axis('tight')
    axes[2,1].axis('off')
    
    table_data = [
        ['Metric', 'Method 1', 'Method 2'],
        ['Cosine Similarity', f"{results['method1'].get('cosine', 0):.3f}", f"{results['method2'].get('cosine', 0):.3f}"],
        ['Euclidean Similarity', f"{results['method1'].get('euclidean', 0):.3f}", f"{results['method2'].get('euclidean', 0):.3f}"],
        ['Correlation', f"{results['method1'].get('correlation', 0):.3f}", f"{results['method2'].get('correlation', 0):.3f}"],
        ['Fingerprint Length', f"{results['method1'].get('fingerprint_length', 0)}", f"{results['method2'].get('fingerprint_length', 0)}"]
    ]
    
    table = axes[2,1].table(cellText=table_data, cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.5)
    axes[2,1].set_title('Detailed Similarity Metrics')
    
    plt.tight_layout()
    plt.show()
    
    return fig

def enhanced_audio_comparison(file1_path, file2_path, show_visualization=True):
    """Enhanced audio comparison with Type 2 fingerprinting and visual analysis"""
    
    print(f"\n{'='*80}")
    print(f"🎵 ENHANCED AUDIO COMPARISON WITH VISUAL ANALYSIS 🎵")
    print(f"{'='*80}")
    print(f"File 1: {os.path.basename(file1_path)}")
    print(f"File 2: {os.path.basename(file2_path)}")
    print(f"{'='*80}")
    
    try:
        # Generate spectrograms
        print("📊 Generating spectrograms...")
        framerate1, f1, t1, spect1 = a.spectrogram(file1_path)
        framerate2, f2, t2, spect2 = a.spectrogram(file2_path)
        
        print(f"✅ File 1: {framerate1} Hz, {len(t1)} time windows, {len(f1)} freq bins")
        print(f"✅ File 2: {framerate2} Hz, {len(t2)} time windows, {len(f2)} freq bins")
        
        # Generate fingerprints using both methods
        print("\n🔍 Generating fingerprints...")
        
        # Method 1: Peak frequencies (simpler, faster)
        print("   → Method 1: Peak frequency analysis...")
        fp1_method1 = a.fingerprint(f1, spect1)
        fp2_method1 = a.fingerprint(f2, spect2)
        
        # Method 2: Octave-based analysis (more sophisticated)
        print("   → Method 2: Octave-based analysis...")
        fp1_method2 = a.fingerprint2(f1, spect1, framerate1)
        fp2_method2 = a.fingerprint2(f2, spect2, framerate2)
        
        print(f"✅ Method 1 fingerprints: {len(fp1_method1)} vs {len(fp2_method1)} features")
        print(f"✅ Method 2 fingerprints: {fp1_method2.shape} vs {fp2_method2.shape} features")
        
        # Enhanced similarity analysis
        print("\n🔬 Analyzing similarities...")
        
        method1_results = enhanced_fingerprint_comparison(fp1_method1, fp2_method1, "Method 1 (Peak Frequencies)")
        
        # For method 2, flatten if multi-dimensional
        if fp1_method2.ndim > 1:
            fp1_m2_flat = fp1_method2.flatten()
            fp2_m2_flat = fp2_method2.flatten()
        else:
            fp1_m2_flat = fp1_method2
            fp2_m2_flat = fp2_method2
            
        method2_results = enhanced_fingerprint_comparison(fp1_m2_flat, fp2_m2_flat, "Method 2 (Octave-based)")
        
        # Combined results
        average_similarity = (method1_results["similarity"] + method2_results["similarity"]) / 2
        
        results = {
            "method1": method1_results,
            "method2": method2_results,
            "average_similarity": average_similarity
        }
        
        # Display results
        print(f"\n📈 SIMILARITY ANALYSIS RESULTS:")
        print(f"{'─'*50}")
        print(f"Method 1 (Peak Freq): {method1_results['similarity']:.4f}")
        print(f"  ├─ Cosine similarity: {method1_results.get('cosine', 0):.4f}")
        print(f"  ├─ Euclidean similarity: {method1_results.get('euclidean', 0):.4f}")
        print(f"  └─ Correlation: {method1_results.get('correlation', 0):.4f}")
        
        print(f"\nMethod 2 (Octave-based): {method2_results['similarity']:.4f}")
        print(f"  ├─ Cosine similarity: {method2_results.get('cosine', 0):.4f}")
        print(f"  ├─ Euclidean similarity: {method2_results.get('euclidean', 0):.4f}")
        print(f"  └─ Correlation: {method2_results.get('correlation', 0):.4f}")
        
        print(f"\n🎯 OVERALL SIMILARITY: {average_similarity:.4f}")
        
        # Interpretation
        print(f"\n🎪 MATCH ANALYSIS:")
        if average_similarity > 0.85:
            print("🟢 EXCELLENT MATCH - Very likely the same song or very similar content!")
        elif average_similarity > 0.70:
            print("🟡 GOOD MATCH - Strong similarity, possibly same song with different quality/version")
        elif average_similarity > 0.55:
            print("🟠 MODERATE MATCH - Some similarity detected, could be related")
        elif average_similarity > 0.40:
            print("🔴 WEAK MATCH - Limited similarity")
        else:
            print("⚫ NO MATCH - Very different audio content")
        
        # Show visualization if requested
        if show_visualization:
            print(f"\n📊 Generating visual comparison...")
            visualize_comparison(file1_path, file2_path, spect1, spect2, f1, f2, t1, t2,
                               fp1_method1, fp2_method1, fp1_method2, fp2_method2, results)
        
        return results
        
    except Exception as e:
        print(f"❌ Error in comparison: {e}")
        import traceback
        traceback.print_exc()
        return None

def run_test_comparison():
    """Run test comparison with Type 2 fingerprinting"""
    print("🎵 ENHANCED FREEZAM AUDIO COMPARISON TEST 🎵\n")
    
    # Find available files
    wav_dir = "./music/wav"
    snippet_dir = "./music/snippet"
    
    wav_files = []
    snippet_files = []
    
    if os.path.exists(wav_dir):
        wav_files = [os.path.join(wav_dir, f) for f in os.listdir(wav_dir) if f.endswith('.wav')]
    
    if os.path.exists(snippet_dir):
        snippet_files = [os.path.join(snippet_dir, f) for f in os.listdir(snippet_dir) if f.endswith('.wav')]
    
    if not wav_files and not snippet_files:
        print("❌ No audio files found!")
        return
    
    # Test 1: Snippet vs Full Song (if available)
    if snippet_files and wav_files:
        print("🔍 TEST 1: Snippet vs Full Song Comparison")
        enhanced_audio_comparison(snippet_files[0], wav_files[0], show_visualization=True)
    
    # Test 2: Song vs Song comparison
    if len(wav_files) >= 2:
        print("\n🔍 TEST 2: Song vs Song Comparison")
        enhanced_audio_comparison(wav_files[0], wav_files[1], show_visualization=True)

def compare_with_all_tracks(snippet_path, music_directories=["./music/wav", "./music/mp3"]):
    """Compare snippet with all tracks in the music directories"""
    
    print(f"\n{'='*100}")
    print(f"🎵 ENHANCED COMPARISON: SNIPPET vs ALL TRACKS 🎵")
    print(f"{'='*100}")
    print(f"Snippet: {os.path.basename(snippet_path)}")
    print(f"{'='*100}")
    
    # Collect all music files
    all_tracks = []
    for directory in music_directories:
        if os.path.exists(directory):
            files = [os.path.join(directory, f) for f in os.listdir(directory) 
                    if f.endswith(('.wav', '.mp3'))]
            all_tracks.extend(files)
    
    if not all_tracks:
        print("❌ No tracks found in music directories!")
        return None
    
    print(f"Found {len(all_tracks)} tracks to compare against")
    print(f"{'─'*100}")
    
    comparison_results = []
    
    # Compare with each track
    for i, track_path in enumerate(all_tracks):
        track_name = os.path.basename(track_path)
        print(f"\n🎵 [{i+1:2d}/{len(all_tracks)}] Comparing with: {track_name}")
        
        try:
            # Skip if it's the same file as snippet
            if os.path.abspath(track_path) == os.path.abspath(snippet_path):
                print("   ⏭️  Skipping (same file as snippet)")
                continue
            
            # Run enhanced comparison without visualization
            result = enhanced_audio_comparison(snippet_path, track_path, show_visualization=False)
            
            if result:
                comparison_results.append({
                    'track_name': track_name,
                    'track_path': track_path,
                    'similarity': result['average_similarity'],
                    'method1_sim': result['method1']['similarity'],
                    'method2_sim': result['method2']['similarity'],
                    'details': result
                })
                
                print(f"   ✅ Similarity: {result['average_similarity']:.4f}")
            else:
                print(f"   ❌ Comparison failed")
                
        except Exception as e:
            print(f"   ⚠️  Error comparing with {track_name}: {e}")
            continue
    
    # Sort by similarity (highest first)
    comparison_results.sort(key=lambda x: x['similarity'], reverse=True)
    
    # Display results
    print(f"\n{'='*100}")
    print(f"🏆 FINAL RANKING - TOP MATCHES")
    print(f"{'='*100}")
    
    for i, result in enumerate(comparison_results[:10]):  # Show top 10
        similarity = result['similarity']
        track_name = result['track_name']
        
        # Status indicator
        if similarity > 0.85:
            status = "🟢 EXCELLENT"
        elif similarity > 0.70:
            status = "🟡 GOOD"
        elif similarity > 0.55:
            status = "🟠 MODERATE"
        elif similarity > 0.40:
            status = "🔴 WEAK"
        else:
            status = "⚫ NO MATCH"
        
        print(f"{i+1:2d}. {status} {track_name}")
        print(f"    Overall: {similarity:.4f} | Method1: {result['method1_sim']:.4f} | Method2: {result['method2_sim']:.4f}")
    
    # Best match analysis
    if comparison_results:
        best_match = comparison_results[0]
        print(f"\n🎉 BEST MATCH FOUND:")
        print(f"{'─'*60}")
        print(f"Track: {best_match['track_name']}")
        print(f"Overall Similarity: {best_match['similarity']:.4f}")
        print(f"Method 1 (Peak Freq): {best_match['method1_sim']:.4f}")
        print(f"Method 2 (Octave): {best_match['method2_sim']:.4f}")
        
        # Final verdict
        similarity = best_match['similarity']
        print(f"\n🎯 FINAL VERDICT:")
        if similarity > 0.70:
            print(f"✅ MATCH CONFIRMED! The snippet '{os.path.basename(snippet_path)}' matches '{best_match['track_name']}'")
        elif similarity > 0.55:
            print(f"🤔 POSSIBLE MATCH: '{best_match['track_name']}' - needs manual verification")
        else:
            print(f"❌ NO CLEAR MATCH FOUND - highest similarity is only {similarity:.4f}")
        
        # Show detailed visualization for best match
        print(f"\n📊 Generating detailed visualization for best match...")
        enhanced_audio_comparison(snippet_path, best_match['track_path'], show_visualization=True)
        
        return comparison_results
    else:
        print("❌ No successful comparisons!")
        return None

def run_enhanced_comparison():
    """Run enhanced comparison with all tracks"""
    
    # Check for snippet files
    snippet_dir = "./music/snippet"
    if not os.path.exists(snippet_dir):
        print("❌ Snippet directory not found!")
        return
    
    snippets = [f for f in os.listdir(snippet_dir) if f.endswith(('.wav', '.mp3'))]
    if not snippets:
        print("❌ No snippet files found!")
        return
    
    print(f"Available snippets: {snippets}")
    
    # Use first snippet (you can modify this to select specific snippet)
    snippet_path = os.path.join(snippet_dir, snippets[0])
    
    # Run comparison with all tracks
    results = compare_with_all_tracks(snippet_path)
    
    return results

if __name__ == "__main__":
    run_enhanced_comparison()
