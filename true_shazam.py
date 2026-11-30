#!/usr/bin/env python3
"""
True Shazam Algorithm Implementation
Based on the original Shazam papers and PDFs provided
Implements: STFT, Constellation Maps, Combinatorial Hashing, Target Zones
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

class ShazamAnalyzer:
    def __init__(self):
        self.hash_database = defaultdict(list)  # hash -> [(song_id, time_offset)]
        self.song_database = {}  # song_id -> song_info
        
        # Shazam algorithm parameters (from papers)
        self.window_size = 4096  # FFT window size
        self.hop_size = 512      # Hop size for STFT
        self.fs = 44100          # Sample rate
        
        # Peak picking parameters
        self.peak_neighborhood_size = 20  # Local neighborhood for peak detection
        self.min_peak_amplitude = 10     # Minimum amplitude for peaks
        
        # Target zone parameters (from Shazam paper)
        self.target_zone_freq_range = 100  # Frequency bins in target zone
        self.target_zone_time_range = 100  # Time bins in target zone
        self.max_peaks_per_window = 5      # Maximum peaks per time window
        
    def enhanced_stft(self, audio_data, fs):
        """
        Enhanced Short-Time Fourier Transform
        Implements the exact STFT approach used by Shazam
        """
        print("🔬 Computing Enhanced STFT (Shazam approach)...")
        
        # Use scipy's STFT with parameters closer to Shazam
        frequencies, times, stft_matrix = signal.stft(
            audio_data,
            fs=fs,
            window='hann',           # Hann window (similar to Hamming)
            nperseg=self.window_size,
            noverlap=self.window_size - self.hop_size,
            nfft=self.window_size
        )
        
        # Convert to magnitude spectrogram
        magnitude_spectrogram = np.abs(stft_matrix)
        
        print(f"✅ STFT computed: {len(frequencies)} freq bins, {len(times)} time frames")
        return frequencies, times, magnitude_spectrogram
    
    def find_constellation_points(self, spectrogram, frequencies, times):
        """
        Find constellation points (peaks) in the spectrogram
        This is the core of Shazam's fingerprinting approach
        """
        print("⭐ Finding constellation points...")
        
        constellation_points = []
        
        for t_idx, time_frame in enumerate(spectrogram.T):
            # Find local maxima in this time frame
            peaks = self.find_local_maxima(time_frame, self.peak_neighborhood_size)
            
            # Filter peaks by amplitude threshold
            significant_peaks = []
            for peak_idx in peaks:
                if time_frame[peak_idx] > self.min_peak_amplitude:
                    significant_peaks.append((peak_idx, time_frame[peak_idx]))
            
            # Sort by amplitude and take top N peaks
            significant_peaks.sort(key=lambda x: x[1], reverse=True)
            top_peaks = significant_peaks[:self.max_peaks_per_window]
            
            # Add to constellation points
            for freq_idx, amplitude in top_peaks:
                constellation_points.append({
                    'time': times[t_idx],
                    'frequency': frequencies[freq_idx],
                    'time_idx': t_idx,
                    'freq_idx': freq_idx,
                    'amplitude': amplitude
                })
        
        print(f"✅ Found {len(constellation_points)} constellation points")
        return constellation_points
    
    def find_local_maxima(self, signal_frame, neighborhood_size):
        """Find local maxima in a 1D signal"""
        peaks = []
        half_window = neighborhood_size // 2
        
        for i in range(half_window, len(signal_frame) - half_window):
            # Check if this point is a local maximum
            is_peak = True
            current_value = signal_frame[i]
            
            for j in range(i - half_window, i + half_window + 1):
                if j != i and signal_frame[j] >= current_value:
                    is_peak = False
                    break
            
            if is_peak:
                peaks.append(i)
        
        return peaks
    
    def generate_target_zone_hashes(self, constellation_points):
        """
        Generate combinatorial hashes using target zones
        This is the key innovation of Shazam
        """
        print("🎯 Generating target zone hashes...")
        
        hashes = []
        
        for i, anchor_point in enumerate(constellation_points):
            # Define target zone for this anchor point
            target_zone_points = self.get_target_zone_points(
                anchor_point, constellation_points[i+1:]
            )
            
            # Create hashes by pairing anchor with points in target zone
            for target_point in target_zone_points:
                # Create hash from frequency pair and time difference
                hash_input = (
                    anchor_point['freq_idx'],
                    target_point['freq_idx'],
                    target_point['time_idx'] - anchor_point['time_idx']
                )
                
                # Generate hash
                hash_value = self.create_hash(hash_input)
                
                hashes.append({
                    'hash': hash_value,
                    'time_offset': anchor_point['time'],
                    'anchor_point': anchor_point,
                    'target_point': target_point
                })
        
        print(f"✅ Generated {len(hashes)} combinatorial hashes")
        return hashes
    
    def get_target_zone_points(self, anchor_point, future_points):
        """
        Get points in the target zone relative to an anchor point
        Target zone is defined in the Shazam paper
        """
        target_zone_points = []
        
        for point in future_points:
            # Check if point is within target zone
            freq_diff = abs(point['freq_idx'] - anchor_point['freq_idx'])
            time_diff = point['time_idx'] - anchor_point['time_idx']
            
            # Target zone constraints (from Shazam paper)
            if (0 < time_diff <= self.target_zone_time_range and
                freq_diff <= self.target_zone_freq_range):
                target_zone_points.append(point)
        
        return target_zone_points
    
    def create_hash(self, hash_input):
        """Create a hash from the input tuple"""
        # Convert to string and hash
        hash_string = f"{hash_input[0]}_{hash_input[1]}_{hash_input[2]}"
        return hashlib.md5(hash_string.encode()).hexdigest()[:16]  # Use first 16 chars
    
    def analyze_audio_file(self, file_path, song_id=None):
        """
        Analyze an audio file using the true Shazam algorithm
        """
        print(f"\n🎵 Analyzing: {os.path.basename(file_path)}")
        
        if song_id is None:
            song_id = os.path.basename(file_path)
        
        # Load audio
        try:
            if file_path.endswith('.wav'):
                fs, audio_data = wavfile.read(file_path)
                if len(audio_data.shape) > 1:
                    audio_data = np.mean(audio_data, axis=1)  # Convert to mono
            else:
                print("❌ Only WAV files supported")
                return None
        except Exception as e:
            print(f"❌ Error loading audio: {e}")
            return None
        
        # Step 1: Enhanced STFT
        frequencies, times, spectrogram = self.enhanced_stft(audio_data, fs)
        
        # Step 2: Find constellation points
        constellation_points = self.find_constellation_points(spectrogram, frequencies, times)
        
        # Step 3: Generate hashes using target zones
        hashes = self.generate_target_zone_hashes(constellation_points)
        
        # Store in database
        song_info = {
            'song_id': song_id,
            'file_path': file_path,
            'duration': len(audio_data) / fs,
            'constellation_points': constellation_points,
            'hashes': hashes,
            'spectrogram': spectrogram,
            'frequencies': frequencies,
            'times': times
        }
        
        self.song_database[song_id] = song_info
        
        # Add hashes to hash database
        for hash_data in hashes:
            self.hash_database[hash_data['hash']].append((song_id, hash_data['time_offset']))
        
        print(f"✅ Analysis complete: {len(constellation_points)} peaks, {len(hashes)} hashes")
        return song_info
    
    def identify_audio_snippet(self, snippet_path):
        """
        Identify an audio snippet using the true Shazam algorithm
        """
        print(f"\n🔍 SHAZAM IDENTIFICATION")
        print(f"{'='*60}")
        print(f"Snippet: {os.path.basename(snippet_path)}")
        
        # Analyze the snippet
        snippet_info = self.analyze_audio_file(snippet_path, "snippet")
        if not snippet_info:
            return None
        
        # Match against database
        print(f"\n🎯 Matching against {len(self.song_database)-1} songs...")
        
        match_scores = defaultdict(list)  # song_id -> [time_offsets]
        
        # For each hash in the snippet
        for hash_data in snippet_info['hashes']:
            hash_value = hash_data['hash']
            snippet_time = hash_data['time_offset']
            
            # Check if this hash exists in database
            if hash_value in self.hash_database:
                for song_id, song_time in self.hash_database[hash_value]:
                    if song_id != "snippet":  # Don't match against itself
                        # Calculate time offset difference
                        time_offset = song_time - snippet_time
                        match_scores[song_id].append(time_offset)
        
        # Analyze matches
        results = []
        for song_id, time_offsets in match_scores.items():
            if len(time_offsets) >= 3:  # Require minimum matches
                # Find the most common time offset (indicates best match position)
                offset_histogram = defaultdict(int)
                for offset in time_offsets:
                    # Round to nearest 0.1 second for histogram
                    rounded_offset = round(offset, 1)
                    offset_histogram[rounded_offset] += 1
                
                # Get best match
                best_offset = max(offset_histogram.keys(), key=lambda k: offset_histogram[k])
                match_count = offset_histogram[best_offset]
                
                results.append({
                    'song_id': song_id,
                    'match_count': match_count,
                    'best_offset': best_offset,
                    'total_matches': len(time_offsets),
                    'confidence': match_count / len(snippet_info['hashes'])
                })
        
        # Sort by match count
        results.sort(key=lambda x: x['match_count'], reverse=True)
        
        # Display results
        print(f"\n🏆 IDENTIFICATION RESULTS:")
        print(f"{'='*60}")
        
        if not results:
            print("❌ No matches found!")
            return None
        
        for i, result in enumerate(results[:5]):
            confidence_pct = result['confidence'] * 100
            print(f"{i+1}. 🎵 {result['song_id']}")
            print(f"   Match Count: {result['match_count']}")
            print(f"   Total Hashes: {result['total_matches']}")
            print(f"   Confidence: {confidence_pct:.1f}%")
            print(f"   Best Offset: {result['best_offset']:.1f}s")
            print()
        
        best_match = results[0]
        if best_match['confidence'] > 0.1:  # 10% threshold
            print(f"✅ IDENTIFIED: {best_match['song_id']}")
            print(f"   Confidence: {best_match['confidence']*100:.1f}%")
            print(f"   Position: {best_match['best_offset']:.1f}s into the song")
        else:
            print(f"❌ No confident match found")
        
        return results
    
    def visualize_shazam_analysis(self, song_id, show_hashes=True):
        """
        Visualize the Shazam analysis process
        """
        if song_id not in self.song_database:
            print(f"Song {song_id} not found in database")
            return
        
        song_info = self.song_database[song_id]
        
        fig, axes = plt.subplots(3, 1, figsize=(15, 12))
        fig.suptitle(f'Shazam Algorithm Analysis: {song_id}', fontsize=16, fontweight='bold')
        
        # 1. Spectrogram
        ax1 = axes[0]
        im = ax1.pcolormesh(song_info['times'], song_info['frequencies'][:2000], 
                           song_info['spectrogram'][:2000], shading='gouraud')
        ax1.set_ylabel('Frequency [Hz]')
        ax1.set_xlabel('Time [sec]')
        ax1.set_title('1. STFT Spectrogram')
        plt.colorbar(im, ax=ax1)
        
        # 2. Constellation points
        ax2 = axes[1]
        ax2.pcolormesh(song_info['times'], song_info['frequencies'][:2000], 
                      song_info['spectrogram'][:2000], shading='gouraud', alpha=0.3)
        
        # Plot constellation points
        times = [p['time'] for p in song_info['constellation_points']]
        freqs = [p['frequency'] for p in song_info['constellation_points'] if p['frequency'] < 8000]
        times_filtered = [song_info['constellation_points'][i]['time'] 
                         for i, p in enumerate(song_info['constellation_points']) if p['frequency'] < 8000]
        
        ax2.scatter(times_filtered, freqs, c='red', s=10, alpha=0.8)
        ax2.set_ylabel('Frequency [Hz]')
        ax2.set_xlabel('Time [sec]')
        ax2.set_title(f'2. Constellation Points ({len(song_info["constellation_points"])} peaks)')
        ax2.set_ylim(0, 8000)
        
        # 3. Hash visualization (sample)
        ax3 = axes[2]
        if show_hashes and len(song_info['hashes']) > 0:
            # Show first 50 hash connections
            sample_hashes = song_info['hashes'][:50]
            
            for hash_data in sample_hashes:
                anchor = hash_data['anchor_point']
                target = hash_data['target_point']
                
                if anchor['frequency'] < 8000 and target['frequency'] < 8000:
                    ax3.plot([anchor['time'], target['time']], 
                            [anchor['frequency'], target['frequency']], 
                            'b-', alpha=0.3, linewidth=0.5)
                    ax3.scatter([anchor['time']], [anchor['frequency']], 
                              c='red', s=20, alpha=0.8)
                    ax3.scatter([target['time']], [target['frequency']], 
                              c='blue', s=20, alpha=0.8)
            
            ax3.set_ylabel('Frequency [Hz]')
            ax3.set_xlabel('Time [sec]')
            ax3.set_title(f'3. Target Zone Hashing (showing {len(sample_hashes)} connections)')
            ax3.set_ylim(0, 8000)
        else:
            ax3.text(0.5, 0.5, 'Hash visualization\n(sample connections)', 
                    ha='center', va='center', transform=ax3.transAxes)
            ax3.set_title('3. Combinatorial Hashing')
        
        plt.tight_layout()
        plt.show()
    
    def build_song_database(self, music_directory="./music/wav"):
        """Build database of all songs in directory"""
        print(f"\n🏗️ Building Shazam database from {music_directory}")
        
        if not os.path.exists(music_directory):
            print(f"❌ Directory not found: {music_directory}")
            return
        
        wav_files = [f for f in os.listdir(music_directory) if f.endswith('.wav')]
        print(f"Found {len(wav_files)} WAV files")
        
        for i, filename in enumerate(wav_files):
            file_path = os.path.join(music_directory, filename)
            print(f"\n{i+1}/{len(wav_files)}: Processing {filename}...")
            self.analyze_audio_file(file_path, filename)
        
        print(f"\n✅ Database built: {len(self.song_database)} songs, {len(self.hash_database)} unique hashes")

def run_true_shazam_test():
    """Run the true Shazam algorithm test"""
    print("🎵 TRUE SHAZAM ALGORITHM IMPLEMENTATION 🎵")
    print("Based on the original Shazam research papers")
    
    # Initialize analyzer
    shazam = ShazamAnalyzer()
    
    # Build database
    shazam.build_song_database()
    
    # Test identification
    snippet_dir = "./music/snippet"
    if os.path.exists(snippet_dir):
        snippets = [f for f in os.listdir(snippet_dir) if f.endswith('.wav')]
        
        for snippet in snippets:
            snippet_path = os.path.join(snippet_dir, snippet)
            print(f"\n{'='*80}")
            results = shazam.identify_audio_snippet(snippet_path)
            
            # Show visualization for best match if found
            if results and results[0]['confidence'] > 0.1:
                best_match = results[0]['song_id']
                print(f"\n📊 Showing Shazam analysis for: {best_match}")
                shazam.visualize_shazam_analysis(best_match)

if __name__ == "__main__":
    run_true_shazam_test()
