#!/usr/bin/env python3
"""
Optimized True Shazam Algorithm Implementation
Implements the core Fourier analysis and hashing as described in the PDFs
"""

import analyze as a
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.io import wavfile
import hashlib
from collections import defaultdict
import logging

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

class OptimizedShazam:
    def __init__(self):
        self.hash_database = defaultdict(list)
        self.song_database = {}
        
        # Optimized parameters
        self.window_size = 2048
        self.hop_size = 512
        self.peak_neighborhood = 10
        self.min_peak_amplitude = 5
        self.max_peaks_per_window = 3  # Reduced for efficiency
        self.target_zone_time = 50     # Reduced for efficiency
        self.target_zone_freq = 25     # Reduced for efficiency
        
    def enhanced_stft_analysis(self, audio_data, fs):
        """Enhanced STFT with proper Fourier analysis as per Shazam papers"""
        print("🔬 Computing STFT with Fourier Analysis...")
        
        # Compute STFT using scipy (which uses FFT internally)
        frequencies, times, stft_matrix = signal.stft(
            audio_data,
            fs=fs,
            window='hann',
            nperseg=self.window_size,
            noverlap=self.window_size - self.hop_size,
            nfft=self.window_size
        )
        
        # Convert complex STFT to magnitude (power spectrum)
        power_spectrum = np.abs(stft_matrix) ** 2
        
        # Apply logarithmic scaling (important for audio perception)
        log_spectrum = np.log(power_spectrum + 1e-10)
        
        print(f"✅ STFT Analysis Complete:")
        print(f"   • Frequency bins: {len(frequencies)}")
        print(f"   • Time frames: {len(times)}")
        print(f"   • Frequency range: 0 - {frequencies[-1]:.0f} Hz")
        print(f"   • Time resolution: {times[1] - times[0]:.3f}s per frame")
        
        return frequencies, times, log_spectrum
    
    def find_spectral_peaks(self, log_spectrum, frequencies, times):
        """Find spectral peaks using proper peak detection algorithm"""
        print("⭐ Finding spectral peaks...")
        
        constellation_points = []
        
        for t_idx in range(len(times)):
            time_frame = log_spectrum[:, t_idx]
            
            # Find local maxima
            peaks = []
            for f_idx in range(self.peak_neighborhood, len(time_frame) - self.peak_neighborhood):
                # Check if this is a local maximum
                local_region = time_frame[f_idx - self.peak_neighborhood:f_idx + self.peak_neighborhood + 1]
                if time_frame[f_idx] == np.max(local_region) and time_frame[f_idx] > self.min_peak_amplitude:
                    peaks.append((f_idx, time_frame[f_idx]))
            
            # Sort by amplitude and take top peaks
            peaks.sort(key=lambda x: x[1], reverse=True)
            top_peaks = peaks[:self.max_peaks_per_window]
            
            # Add to constellation
            for f_idx, amplitude in top_peaks:
                constellation_points.append({
                    'time': times[t_idx],
                    'frequency': frequencies[f_idx],
                    't_idx': t_idx,
                    'f_idx': f_idx,
                    'amplitude': amplitude
                })
        
        print(f"✅ Found {len(constellation_points)} constellation points")
        return constellation_points
    
    def create_shazam_hashes(self, constellation_points):
        """Create Shazam-style combinatorial hashes"""
        print("🎯 Creating combinatorial hashes...")
        
        hashes = []
        total_points = len(constellation_points)
        
        for i, anchor in enumerate(constellation_points):
            if i % 1000 == 0:
                print(f"   Processing anchor {i}/{total_points}...")
            
            # Look for target points in the future
            target_count = 0
            for j in range(i + 1, min(i + 100, total_points)):  # Limit search range
                target = constellation_points[j]
                
                # Check if target is in valid zone
                time_diff = target['t_idx'] - anchor['t_idx']
                freq_diff = abs(target['f_idx'] - anchor['f_idx'])
                
                if (1 <= time_diff <= self.target_zone_time and 
                    freq_diff <= self.target_zone_freq):
                    
                    # Create hash
                    hash_input = f"{anchor['f_idx']},{target['f_idx']},{time_diff}"
                    hash_value = hashlib.md5(hash_input.encode()).hexdigest()[:8]
                    
                    hashes.append({
                        'hash': hash_value,
                        'time_offset': anchor['time'],
                        'anchor_freq': anchor['frequency'],
                        'target_freq': target['frequency'],
                        'time_diff': time_diff
                    })
                    
                    target_count += 1
                    if target_count >= 5:  # Limit targets per anchor
                        break
        
        print(f"✅ Generated {len(hashes)} hashes")
        return hashes
    
    def analyze_song(self, file_path, song_id=None):
        """Analyze a song using true Shazam algorithm"""
        if song_id is None:
            song_id = os.path.basename(file_path)
        
        print(f"\n🎵 Analyzing: {song_id}")
        
        # Load audio
        try:
            fs, audio_data = wavfile.read(file_path)
            if len(audio_data.shape) > 1:
                audio_data = np.mean(audio_data, axis=1)
        except Exception as e:
            print(f"❌ Error: {e}")
            return None
        
        # Step 1: Enhanced STFT (Fourier Analysis)
        frequencies, times, log_spectrum = self.enhanced_stft_analysis(audio_data, fs)
        
        # Step 2: Find constellation points (spectral peaks)
        constellation_points = self.find_spectral_peaks(log_spectrum, frequencies, times)
        
        # Step 3: Create combinatorial hashes
        hashes = self.create_shazam_hashes(constellation_points)
        
        # Store in database
        song_info = {
            'song_id': song_id,
            'file_path': file_path,
            'constellation_points': constellation_points,
            'hashes': hashes,
            'log_spectrum': log_spectrum,
            'frequencies': frequencies,
            'times': times,
            'sample_rate': fs
        }
        
        self.song_database[song_id] = song_info
        
        # Add to hash database
        for hash_data in hashes:
            self.hash_database[hash_data['hash']].append((song_id, hash_data['time_offset']))
        
        print(f"✅ Analysis complete: {len(constellation_points)} peaks, {len(hashes)} hashes")
        return song_info
    
    def identify_snippet(self, snippet_path):
        """Identify audio snippet using Shazam algorithm"""
        print(f"\n🔍 SHAZAM IDENTIFICATION")
        print(f"{'='*60}")
        
        # Analyze snippet
        snippet_info = self.analyze_song(snippet_path, "query_snippet")
        if not snippet_info:
            return None
        
        # Match hashes
        print(f"\n🎯 Matching against database...")
        
        match_counts = defaultdict(list)
        
        for hash_data in snippet_info['hashes']:
            hash_value = hash_data['hash']
            snippet_time = hash_data['time_offset']
            
            if hash_value in self.hash_database:
                for song_id, song_time in self.hash_database[hash_value]:
                    if song_id != "query_snippet":
                        time_offset = song_time - snippet_time
                        match_counts[song_id].append(time_offset)
        
        # Analyze matches
        results = []
        for song_id, offsets in match_counts.items():
            if len(offsets) >= 2:
                # Find most common offset
                offset_hist = defaultdict(int)
                for offset in offsets:
                    rounded = round(offset, 1)
                    offset_hist[rounded] += 1
                
                best_offset = max(offset_hist.keys(), key=lambda k: offset_hist[k])
                match_count = offset_hist[best_offset]
                
                results.append({
                    'song_id': song_id,
                    'match_count': match_count,
                    'best_offset': best_offset,
                    'total_matches': len(offsets),
                    'confidence': match_count / len(snippet_info['hashes'])
                })
        
        results.sort(key=lambda x: x['match_count'], reverse=True)
        
        # Display results
        print(f"\n🏆 IDENTIFICATION RESULTS:")
        print(f"Snippet hashes: {len(snippet_info['hashes'])}")
        print(f"Database songs: {len(self.song_database) - 1}")
        print(f"Matches found: {len(results)}")
        print("-" * 40)
        
        if results:
            for i, result in enumerate(results[:5]):
                confidence_pct = result['confidence'] * 100
                status = "🟢 MATCH" if confidence_pct > 15 else "🟡 WEAK" if confidence_pct > 5 else "🔴 POOR"
                
                print(f"{i+1}. {status} {result['song_id']}")
                print(f"   Hash matches: {result['match_count']}")
                print(f"   Confidence: {confidence_pct:.1f}%")
                print(f"   Time offset: {result['best_offset']:.1f}s")
                print()
            
            best = results[0]
            if best['confidence'] > 0.15:
                print(f"✅ IDENTIFIED: {best['song_id']}")
                print(f"   Position: {best['best_offset']:.1f}s into song")
                print(f"   Confidence: {best['confidence']*100:.1f}%")
            else:
                print("❌ No confident match found")
        else:
            print("❌ No matches found")
        
        return results
    
    def visualize_fourier_analysis(self, song_id):
        """Visualize the Fourier analysis process"""
        if song_id not in self.song_database:
            print(f"Song {song_id} not in database")
            return
        
        song_info = self.song_database[song_id]
        
        fig, axes = plt.subplots(4, 1, figsize=(16, 16))
        fig.suptitle(f'Shazam Fourier Analysis: {song_id}', fontsize=16, fontweight='bold')
        
        # 1. Log-magnitude spectrogram
        ax1 = axes[0]
        im1 = ax1.pcolormesh(song_info['times'], song_info['frequencies'][:1000], 
                            song_info['log_spectrum'][:1000], shading='gouraud', cmap='hot')
        ax1.set_ylabel('Frequency [Hz]')
        ax1.set_title('1. Log-Magnitude Spectrogram (STFT)')
        plt.colorbar(im1, ax=ax1, label='Log Power')
        
        # 2. Constellation points overlay
        ax2 = axes[1]
        ax2.pcolormesh(song_info['times'], song_info['frequencies'][:1000], 
                      song_info['log_spectrum'][:1000], shading='gouraud', alpha=0.5, cmap='gray')
        
        # Plot constellation points
        constellation = song_info['constellation_points']
        times = [p['time'] for p in constellation if p['frequency'] < 4000]
        freqs = [p['frequency'] for p in constellation if p['frequency'] < 4000]
        
        ax2.scatter(times, freqs, c='red', s=8, alpha=0.8)
        ax2.set_ylabel('Frequency [Hz]')
        ax2.set_title(f'2. Constellation Points ({len(constellation)} peaks)')
        ax2.set_ylim(0, 4000)
        
        # 3. Hash connections (sample)
        ax3 = axes[2]
        sample_hashes = song_info['hashes'][:200]  # Show sample
        
        for hash_data in sample_hashes:
            # We don't store anchor/target points in optimized version
            # So we'll show frequency distribution instead
            pass
        
        # Show frequency distribution of hashes
        anchor_freqs = [h['anchor_freq'] for h in sample_hashes if h['anchor_freq'] < 4000]
        target_freqs = [h['target_freq'] for h in sample_hashes if h['target_freq'] < 4000]
        
        ax3.hist(anchor_freqs, bins=50, alpha=0.7, label='Anchor frequencies', color='blue')
        ax3.hist(target_freqs, bins=50, alpha=0.7, label='Target frequencies', color='red')
        ax3.set_xlabel('Frequency [Hz]')
        ax3.set_ylabel('Count')
        ax3.set_title('3. Hash Frequency Distribution')
        ax3.legend()
        ax3.set_xlim(0, 4000)
        
        # 4. Fourier Transform properties
        ax4 = axes[3]
        
        # Show average power spectrum
        avg_spectrum = np.mean(song_info['log_spectrum'], axis=1)
        ax4.plot(song_info['frequencies'][:1000], avg_spectrum[:1000], 'b-', linewidth=1)
        ax4.set_xlabel('Frequency [Hz]')
        ax4.set_ylabel('Average Log Power')
        ax4.set_title('4. Average Power Spectrum (Frequency Domain)')
        ax4.grid(True, alpha=0.3)
        
        # Mark peak frequencies
        peak_freqs = [p['frequency'] for p in constellation if p['frequency'] < 4000]
        if peak_freqs:
            unique_freqs = list(set([round(f, 0) for f in peak_freqs]))[:20]  # Top 20 unique
            for freq in unique_freqs:
                if freq < 1000 * song_info['frequencies'][1]:  # Within range
                    freq_idx = int(freq / song_info['frequencies'][1])
                    if freq_idx < len(avg_spectrum):
                        ax4.axvline(x=freq, color='red', alpha=0.5, linestyle='--')
        
        plt.tight_layout()
        plt.show()
    
    def build_database(self, music_dir="./music/wav"):
        """Build song database"""
        print(f"\n🏗️ Building Shazam Database")
        
        wav_files = [f for f in os.listdir(music_dir) if f.endswith('.wav')][:5]  # Limit for demo
        print(f"Processing {len(wav_files)} files...")
        
        for i, filename in enumerate(wav_files):
            file_path = os.path.join(music_dir, filename)
            self.analyze_song(file_path)
        
        total_hashes = sum(len(song['hashes']) for song in self.song_database.values())
        print(f"\n✅ Database complete:")
        print(f"   Songs: {len(self.song_database)}")
        print(f"   Total hashes: {total_hashes}")
        print(f"   Unique hashes: {len(self.hash_database)}")

def run_optimized_shazam():
    """Run the optimized Shazam implementation"""
    print("🎵 OPTIMIZED SHAZAM WITH TRUE FOURIER ANALYSIS 🎵")
    print("Implementing: STFT, Constellation Maps, Combinatorial Hashing")
    
    shazam = OptimizedShazam()
    
    # Build database
    shazam.build_database()
    
    # Test identification
    snippet_dir = "./music/snippet"
    if os.path.exists(snippet_dir):
        snippets = [f for f in os.listdir(snippet_dir) if f.endswith('.wav')]
        
        for snippet in snippets[:1]:  # Test first snippet
            snippet_path = os.path.join(snippet_dir, snippet)
            results = shazam.identify_snippet(snippet_path)
            
            # Show visualization
            if results and results[0]['confidence'] > 0.1:
                best_match = results[0]['song_id']
                print(f"\n📊 Fourier Analysis Visualization:")
                shazam.visualize_fourier_analysis(best_match)

if __name__ == "__main__":
    run_optimized_shazam()
