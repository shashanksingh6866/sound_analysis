#!/usr/bin/env python3
"""
Ultimate Audio Analysis System
Combines comprehensive visual analysis with true Shazam algorithm
Supports both MP3 and WAV files with extensive comparison metrics
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.io import wavfile
from scipy.spatial import distance
from scipy.stats import pearsonr
import hashlib
from collections import defaultdict
import logging
import convert as c

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

class UltimateAudioAnalyzer:
    def __init__(self, snippet_path, music_directories=["./music/wav", "./music/mp3"]):
        self.snippet_path = snippet_path
        self.music_directories = music_directories
        self.snippet_data = None
        self.song_data = []
        self.comparison_results = []
        
        # Shazam algorithm parameters (optimized)
        self.window_size = 1024  # Reduced for speed
        self.hop_size = 256
        self.peak_neighborhood = 5  # Reduced
        self.min_peak_amplitude = 5
        self.max_peaks_per_window = 2  # Reduced
        self.target_zone_time = 25  # Reduced
        self.target_zone_freq = 15  # Reduced
        
        # Hash database for Shazam matching
        self.hash_database = defaultdict(list)
        
    def convert_mp3_to_wav(self, mp3_path):
        """Convert MP3 to temporary WAV file"""
        try:
            wav_path = mp3_path.replace('.mp3', '_temp.wav')
            # Use the convert module's convert function
            c.convert(mp3_path)
            # The convert function saves to ./music/wav/ directory
            converted_path = "./music/wav/" + os.path.basename(mp3_path)[:-3] + "wav"
            if os.path.exists(converted_path):
                return converted_path
            else:
                return None
        except Exception as e:
            print(f"⚠️  MP3 conversion failed for {os.path.basename(mp3_path)}: {e}")
            return None
    
    def load_audio_file(self, file_path):
        """Load audio file (MP3 or WAV) and return audio data"""
        try:
            if file_path.endswith('.mp3'):
                # Convert MP3 to temporary WAV
                temp_wav = self.convert_mp3_to_wav(file_path)
                if temp_wav and os.path.exists(temp_wav):
                    fs, audio_data = wavfile.read(temp_wav)
                    # Note: Don't delete converted file as it might be needed later
                else:
                    return None, None
            else:
                fs, audio_data = wavfile.read(file_path)
            
            # Convert to mono if stereo
            if len(audio_data.shape) > 1:
                audio_data = np.mean(audio_data, axis=1)
            
            return fs, audio_data
            
        except Exception as e:
            print(f"⚠️  Error loading {os.path.basename(file_path)}: {e}")
            return None, None
    
    def enhanced_stft_analysis(self, audio_data, fs):
        """Enhanced STFT with proper Fourier analysis"""
        print("🔬 Computing Enhanced STFT (Shazam approach)...")
        
        # Compute STFT using scipy
        frequencies, times, stft_matrix = signal.stft(
            audio_data,
            fs=fs,
            window='hann',
            nperseg=self.window_size,
            noverlap=self.window_size - self.hop_size,
            nfft=self.window_size
        )
        
        # Convert to magnitude and log spectrum
        magnitude_spectrum = np.abs(stft_matrix)
        log_spectrum = np.log(magnitude_spectrum + 1e-10)
        power_spectrum = magnitude_spectrum ** 2
        
        return frequencies, times, magnitude_spectrum, log_spectrum, power_spectrum
    
    def find_constellation_points(self, log_spectrum, frequencies, times):
        """Find constellation points using optimized Shazam algorithm"""
        print("⭐ Finding constellation points...")
        
        constellation_points = []
        total_frames = len(times)
        
        # Process every 4th frame for speed optimization
        step_size = 4
        
        for t_idx in range(0, total_frames, step_size):
            if t_idx % 500 == 0:
                print(f"   Processing frame {t_idx}/{total_frames}...")
            
            time_frame = log_spectrum[:, t_idx]
            
            # Vectorized peak finding for efficiency
            peaks = []
            neighborhood = self.peak_neighborhood
            
            for f_idx in range(neighborhood, len(time_frame) - neighborhood, 2):  # Skip every other frequency
                local_region = time_frame[f_idx - neighborhood:f_idx + neighborhood + 1]
                if (time_frame[f_idx] >= np.max(local_region) and 
                    time_frame[f_idx] > self.min_peak_amplitude):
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
        """Create Shazam-style combinatorial hashes with optimization"""
        print("🎯 Creating combinatorial hashes...")
        
        hashes = []
        total_points = len(constellation_points)
        
        # Limit constellation points for memory efficiency
        max_points = min(total_points, 2000)  # Process max 2000 points
        constellation_points = constellation_points[:max_points]
        
        for i, anchor in enumerate(constellation_points):
            if i % 200 == 0:
                print(f"   Processing anchor {i}/{max_points}...")
            
            # Look for target points in the future (limit search range)
            target_count = 0
            search_limit = min(i + 50, max_points)  # Reduced search range
            
            for j in range(i + 1, search_limit):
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
                    if target_count >= 3:  # Reduced target count
                        break
        
        print(f"✅ Generated {len(hashes)} hashes")
        return hashes
    
    def calculate_comprehensive_features(self, magnitude_spectrum, frequencies, times, fs):
        """Calculate comprehensive audio features"""
        print("📊 Calculating comprehensive features...")
        
        # Spectral centroid
        spectral_centroid = []
        for frame in magnitude_spectrum.T:
            if np.sum(frame) > 0:
                centroid = np.sum(frequencies * frame) / np.sum(frame)
                spectral_centroid.append(centroid)
            else:
                spectral_centroid.append(0)
        
        # Spectral bandwidth
        spectral_bandwidth = []
        for i, frame in enumerate(magnitude_spectrum.T):
            if np.sum(frame) > 0 and i < len(spectral_centroid):
                bandwidth = np.sqrt(np.sum(((frequencies - spectral_centroid[i]) ** 2) * frame) / np.sum(frame))
                spectral_bandwidth.append(bandwidth)
            else:
                spectral_bandwidth.append(0)
        
        # Energy distribution across frequency bands
        n_bands = 8
        band_size = len(magnitude_spectrum) // n_bands
        band_energies = []
        for i in range(n_bands):
            start_idx = i * band_size
            end_idx = min((i + 1) * band_size, len(magnitude_spectrum))
            band_energy = np.mean(magnitude_spectrum[start_idx:end_idx], axis=0)
            band_energies.append(np.mean(band_energy))
        
        # Zero crossing rate estimation
        high_freq_idx = len(frequencies) // 4
        zero_crossing_rate = np.mean(magnitude_spectrum[high_freq_idx:], axis=0)
        zero_crossing_rate = zero_crossing_rate / np.max(zero_crossing_rate) if np.max(zero_crossing_rate) > 0 else np.zeros_like(times)
        
        # Tempo features
        onset_strength = np.diff(np.mean(magnitude_spectrum, axis=0))
        onset_strength = np.maximum(0, onset_strength)
        
        features = {
            'spectral_centroid': np.array(spectral_centroid),
            'spectral_bandwidth': np.array(spectral_bandwidth),
            'energy_distribution': np.array(band_energies),
            'zero_crossing_rate': zero_crossing_rate,
            'onset_strength': onset_strength,
            'tempo_estimate': self.estimate_tempo(onset_strength),
            'rhythmic_regularity': np.std(onset_strength) if len(onset_strength) > 0 else 0
        }
        
        return features
    
    def estimate_tempo(self, onset_strength):
        """Estimate tempo from onset strength"""
        if len(onset_strength) < 3:
            return 0
        
        # Simple peak finding for tempo
        peaks = []
        for i in range(1, len(onset_strength) - 1):
            if onset_strength[i] > onset_strength[i-1] and onset_strength[i] > onset_strength[i+1]:
                if onset_strength[i] > np.mean(onset_strength):
                    peaks.append(i)
        
        if len(peaks) < 2:
            return 0
        
        # Calculate average spacing
        spacings = np.diff(peaks)
        if len(spacings) > 0:
            avg_spacing = np.mean(spacings)
            tempo = 60.0 / (avg_spacing * 0.012)  # Assuming 12ms per frame
            return min(tempo, 200)  # Cap at reasonable tempo
        
        return 0
    
    def analyze_audio_comprehensive(self, file_path, song_id=None):
        """Comprehensive analysis of audio file"""
        if song_id is None:
            song_id = os.path.basename(file_path)
        
        print(f"\n🎵 Analyzing: {song_id}")
        
        # Load audio
        fs, audio_data = self.load_audio_file(file_path)
        if fs is None or audio_data is None:
            return None
        
        # Enhanced STFT analysis
        frequencies, times, magnitude_spectrum, log_spectrum, power_spectrum = self.enhanced_stft_analysis(audio_data, fs)
        
        # Find constellation points (Shazam algorithm)
        constellation_points = self.find_constellation_points(log_spectrum, frequencies, times)
        
        # Create hashes (Shazam algorithm)
        hashes = self.create_shazam_hashes(constellation_points)
        
        # Calculate comprehensive features
        features = self.calculate_comprehensive_features(magnitude_spectrum, frequencies, times, fs)
        
        # Store complete analysis
        analysis_data = {
            'song_id': song_id,
            'file_path': file_path,
            'sample_rate': fs,
            'duration': len(audio_data) / fs,
            'frequencies': frequencies,
            'times': times,
            'magnitude_spectrum': magnitude_spectrum,
            'log_spectrum': log_spectrum,
            'power_spectrum': power_spectrum,
            'constellation_points': constellation_points,
            'hashes': hashes,
            'features': features,
            'frequency_range': (frequencies[0], frequencies[-1])
        }
        
        # Add to hash database
        for hash_data in hashes:
            self.hash_database[hash_data['hash']].append((song_id, hash_data['time_offset']))
        
        print(f"✅ Analysis complete: {len(constellation_points)} peaks, {len(hashes)} hashes")
        return analysis_data
    
    def load_snippet(self):
        """Load and analyze the snippet"""
        print(f"🎵 Loading snippet: {os.path.basename(self.snippet_path)}")
        
        self.snippet_data = self.analyze_audio_comprehensive(self.snippet_path, "snippet")
        if self.snippet_data:
            print(f"✅ Snippet loaded successfully")
            return True
        else:
            print(f"❌ Failed to load snippet")
            return False
    
    def load_songs(self):
        """Load and analyze all songs from music directories"""
        print(f"\n🎶 Loading songs from directories...")
        
        all_files = []
        for directory in self.music_directories:
            if os.path.exists(directory):
                files = [os.path.join(directory, f) for f in os.listdir(directory) 
                        if f.endswith(('.wav', '.mp3'))]
                all_files.extend(files)
        
        if not all_files:
            print("❌ No audio files found!")
            return False
        
        print(f"Found {len(all_files)} audio files")
        
        for i, song_path in enumerate(all_files):
            print(f"   {i+1:2d}/{len(all_files)}: {os.path.basename(song_path)[:40]}...")
            
            # Skip if it's the same file as snippet
            if os.path.abspath(song_path) == os.path.abspath(self.snippet_path):
                continue
            
            song_data = self.analyze_audio_comprehensive(song_path)
            if song_data:
                self.song_data.append(song_data)
        
        print(f"✅ Successfully loaded {len(self.song_data)} songs")
        return len(self.song_data) > 0
    
    def calculate_ultimate_similarity(self, song_data):
        """Calculate comprehensive similarity using all methods"""
        results = {
            'song_name': song_data['song_id'],
            'similarities': {},
            'features': {},
            'match_positions': {},
            'shazam_matches': 0
        }
        
        # 1. Shazam Algorithm Matching
        shazam_matches = 0
        time_offsets = []
        
        for hash_data in self.snippet_data['hashes']:
            hash_value = hash_data['hash']
            snippet_time = hash_data['time_offset']
            
            if hash_value in self.hash_database:
                for song_id, song_time in self.hash_database[hash_value]:
                    if song_id == song_data['song_id']:
                        shazam_matches += 1
                        time_offsets.append(song_time - snippet_time)
        
        results['shazam_matches'] = shazam_matches
        results['similarities']['shazam_confidence'] = shazam_matches / len(self.snippet_data['hashes']) if len(self.snippet_data['hashes']) > 0 else 0
        
        # Find best time offset
        if time_offsets:
            offset_hist = defaultdict(int)
            for offset in time_offsets:
                rounded = round(offset, 1)
                offset_hist[rounded] += 1
            best_offset = max(offset_hist.keys(), key=lambda k: offset_hist[k])
            results['match_positions']['shazam_offset'] = best_offset
        
        # 2. Spectral Feature Similarities
        results['similarities']['spectral_centroid'] = self.compare_feature_sequences(
            self.snippet_data['features']['spectral_centroid'], 
            song_data['features']['spectral_centroid']
        )
        
        results['similarities']['spectral_bandwidth'] = self.compare_feature_sequences(
            self.snippet_data['features']['spectral_bandwidth'], 
            song_data['features']['spectral_bandwidth']
        )
        
        results['similarities']['zero_crossing_rate'] = self.compare_feature_sequences(
            self.snippet_data['features']['zero_crossing_rate'], 
            song_data['features']['zero_crossing_rate']
        )
        
        # 3. Energy distribution similarity
        results['similarities']['energy_distribution'] = 1 - distance.cosine(
            self.snippet_data['features']['energy_distribution'], 
            song_data['features']['energy_distribution']
        ) if len(self.snippet_data['features']['energy_distribution']) == len(song_data['features']['energy_distribution']) else 0
        
        # 4. Tempo similarity
        tempo_diff = abs(self.snippet_data['features']['tempo_estimate'] - 
                        song_data['features']['tempo_estimate'])
        max_tempo = max(self.snippet_data['features']['tempo_estimate'], 
                       song_data['features']['tempo_estimate'], 1)
        results['similarities']['tempo'] = 1 - (tempo_diff / max_tempo)
        
        # 5. Spectrogram similarity (downsampled)
        results['similarities']['spectrogram_overall'] = self.compare_spectrograms(
            self.snippet_data['magnitude_spectrum'], 
            song_data['magnitude_spectrum']
        )
        
        # 6. Harmonic similarity
        results['similarities']['harmonic_content'] = self.compare_harmonic_content(
            self.snippet_data, song_data
        )
        
        # Calculate composite similarity (weighted)
        weights = {
            'shazam_confidence': 0.4,      # Highest weight for Shazam algorithm
            'spectral_centroid': 0.15,
            'energy_distribution': 0.15,
            'spectrogram_overall': 0.1,
            'harmonic_content': 0.1,
            'tempo': 0.05,
            'spectral_bandwidth': 0.05
        }
        
        composite_score = sum(
            results['similarities'].get(key, 0) * weight 
            for key, weight in weights.items()
            if key in results['similarities'] and not np.isnan(results['similarities'].get(key, 0))
        )
        
        results['composite_similarity'] = composite_score
        
        # Additional features
        results['features']['duration_ratio'] = self.snippet_data['duration'] / song_data['duration']
        results['features']['frequency_range_overlap'] = self.calculate_frequency_overlap(
            self.snippet_data['frequency_range'], song_data['frequency_range']
        )
        
        return results
    
    def compare_feature_sequences(self, seq1, seq2):
        """Compare two feature sequences using sliding window"""
        if len(seq1) == 0 or len(seq2) == 0:
            return 0.0
        
        best_sim, _ = self.sliding_window_similarity(seq1, seq2)
        return best_sim
    
    def sliding_window_similarity(self, snippet_seq, song_seq, window_size=None):
        """Find best similarity using sliding window"""
        if window_size is None:
            window_size = len(snippet_seq)
        
        if len(song_seq) < window_size or window_size == 0:
            return 0.0, 0
        
        best_sim = 0.0
        best_pos = 0
        
        for pos in range(len(song_seq) - window_size + 1):
            window = song_seq[pos:pos + window_size]
            try:
                sim = 1 - distance.cosine(snippet_seq, window)
                if not np.isnan(sim) and sim > best_sim:
                    best_sim = sim
                    best_pos = pos
            except:
                continue
        
        return best_sim, best_pos
    
    def compare_spectrograms(self, spect1, spect2):
        """Compare two spectrograms (downsampled for efficiency)"""
        factor = max(1, len(spect1) // 1000)
        spect1_down = spect1[::factor]
        spect2_down = spect2[::factor]
        
        flat1 = spect1_down.flatten()
        flat2 = spect2_down.flatten()
        
        if len(flat1) == 0 or len(flat2) == 0:
            return 0.0
        
        sim, _ = self.sliding_window_similarity(flat1, flat2, min(len(flat1), 1000))
        return sim
    
    def compare_harmonic_content(self, data1, data2):
        """Compare harmonic content based on constellation points"""
        peaks1 = [p['frequency'] for p in data1['constellation_points']]
        peaks2 = [p['frequency'] for p in data2['constellation_points']]
        
        if len(peaks1) == 0 or len(peaks2) == 0:
            return 0.0
        
        # Compare peak frequencies
        similarity = 0.0
        for p1 in peaks1[:50]:  # Limit for efficiency
            closest_distance = min(abs(p1 - p2) for p2 in peaks2[:50])
            similarity += 1.0 / (1.0 + closest_distance / 1000.0)
        
        return similarity / min(len(peaks1), 50)
    
    def calculate_frequency_overlap(self, range1, range2):
        """Calculate frequency range overlap"""
        overlap_start = max(range1[0], range2[0])
        overlap_end = min(range1[1], range2[1])
        
        if overlap_end <= overlap_start:
            return 0.0
        
        overlap_size = overlap_end - overlap_start
        total_range = max(range1[1], range2[1]) - min(range1[0], range2[0])
        
        return overlap_size / total_range if total_range > 0 else 0.0
    
    def run_ultimate_analysis(self):
        """Run complete ultimate analysis"""
        print(f"\n{'='*90}")
        print(f"🚀 ULTIMATE AUDIO ANALYSIS SYSTEM 🚀")
        print(f"Combining Comprehensive Analysis + True Shazam Algorithm")
        print(f"{'='*90}")
        
        # Load snippet
        if not self.load_snippet():
            return False
        
        # Load songs
        if not self.load_songs():
            return False
        
        # Run comparisons
        print(f"\n🔍 Running ultimate comparisons...")
        
        for i, song_data in enumerate(self.song_data):
            print(f"   {i+1:2d}/{len(self.song_data)}: Analyzing {song_data['song_id'][:40]}...")
            results = self.calculate_ultimate_similarity(song_data)
            self.comparison_results.append(results)
        
        # Sort by composite similarity
        self.comparison_results.sort(key=lambda x: x['composite_similarity'], reverse=True)
        
        print(f"✅ Ultimate analysis complete!")
        return True
    
    def display_ultimate_results(self, top_n=10):
        """Display comprehensive results"""
        print(f"\n🏆 ULTIMATE ANALYSIS RESULTS (Top {top_n}):")
        print(f"{'='*90}")
        print(f"Snippet: {os.path.basename(self.snippet_path)}")
        print(f"Total songs analyzed: {len(self.song_data)}")
        print(f"Total hashes in database: {len(self.hash_database)}")
        print(f"{'='*90}")
        
        for i, result in enumerate(self.comparison_results[:top_n]):
            shazam_matches = result['shazam_matches']
            composite_sim = result['composite_similarity']
            
            # Status based on Shazam matches and composite similarity
            if shazam_matches > 100 and composite_sim > 0.6:
                status = "🟢 EXCELLENT MATCH"
            elif shazam_matches > 50 and composite_sim > 0.4:
                status = "🟡 GOOD MATCH"
            elif shazam_matches > 10 and composite_sim > 0.2:
                status = "🟠 POSSIBLE MATCH"
            else:
                status = "🔴 WEAK MATCH"
            
            print(f"\n{i+1:2d}. {status} {result['song_name']}")
            print(f"     🎯 Shazam Matches: {shazam_matches}")
            print(f"     📊 Composite Similarity: {composite_sim:.4f}")
            print(f"     🔍 Shazam Confidence: {result['similarities']['shazam_confidence']:.4f}")
            
            if 'shazam_offset' in result['match_positions']:
                print(f"     📍 Match Position: {result['match_positions']['shazam_offset']:.1f}s")
            
            # Show key similarities
            key_sims = ['spectral_centroid', 'energy_distribution', 'harmonic_content']
            sim_values = [f"{result['similarities'].get(key, 0):.3f}" for key in key_sims]
            print(f"     📈 Key Similarities: {' | '.join(sim_values)}")
        
        # Best match summary
        if self.comparison_results:
            best = self.comparison_results[0]
            print(f"\n🎉 BEST MATCH SUMMARY:")
            print(f"Song: {best['song_name']}")
            print(f"Shazam Hash Matches: {best['shazam_matches']}")
            print(f"Overall Confidence: {best['composite_similarity']:.4f}")
            
            if best['shazam_matches'] > 50:
                print(f"✅ HIGH CONFIDENCE IDENTIFICATION!")
                if 'shazam_offset' in best['match_positions']:
                    print(f"Position in song: {best['match_positions']['shazam_offset']:.1f} seconds")
            else:
                print(f"⚠️  Lower confidence - may need manual verification")
        
        return self.comparison_results
    
    def create_ultimate_visualizations(self, top_n=3):
        """Create comprehensive visualizations combining both approaches"""
        print(f"\n📊 Creating ultimate visualizations...")
        
        # 1. Overview comparison
        self.plot_ultimate_overview()
        
        # 2. Detailed analysis for top matches
        for i in range(min(top_n, len(self.comparison_results))):
            self.plot_ultimate_detailed_analysis(i)
        
        # 3. Shazam algorithm visualization
        self.plot_shazam_analysis()
    
    def plot_ultimate_overview(self):
        """Plot comprehensive overview"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 16))
        fig.suptitle(f'Ultimate Analysis Overview: {os.path.basename(self.snippet_path)}', 
                     fontsize=16, fontweight='bold')
        
        songs = [r['song_name'][:20] + '...' if len(r['song_name']) > 20 else r['song_name'] 
                for r in self.comparison_results[:15]]
        
        # 1. Shazam matches vs Composite similarity
        shazam_matches = [r['shazam_matches'] for r in self.comparison_results[:15]]
        composite_scores = [r['composite_similarity'] for r in self.comparison_results[:15]]
        
        colors = ['green' if m > 50 else 'orange' if m > 10 else 'red' for m in shazam_matches]
        bars = ax1.bar(range(len(songs)), shazam_matches, color=colors, alpha=0.7)
        ax1.set_ylabel('Shazam Hash Matches')
        ax1.set_title('Shazam Algorithm Results')
        ax1.set_xticks(range(len(songs)))
        ax1.set_xticklabels(songs, rotation=45, ha='right', fontsize=8)
        ax1.grid(True, alpha=0.3)
        
        # Add value labels
        for i, (bar, matches) in enumerate(zip(bars, shazam_matches)):
            ax1.text(i, matches + max(shazam_matches) * 0.01, str(matches), 
                    ha='center', va='bottom', fontsize=8)
        
        # 2. Composite similarity scores
        bars2 = ax2.barh(range(len(songs)), composite_scores, color='skyblue', alpha=0.8)
        ax2.set_xlabel('Composite Similarity Score')
        ax2.set_title('Overall Similarity Ranking')
        ax2.set_yticks(range(len(songs)))
        ax2.set_yticklabels(songs, fontsize=8)
        ax2.grid(True, alpha=0.3)
        
        # 3. Scatter plot: Shazam matches vs Composite similarity
        ax3.scatter(shazam_matches, composite_scores, s=80, alpha=0.7, c=colors)
        ax3.set_xlabel('Shazam Hash Matches')
        ax3.set_ylabel('Composite Similarity')
        ax3.set_title('Shazam vs Comprehensive Analysis')
        ax3.grid(True, alpha=0.3)
        
        # Annotate top 3
        for i in range(min(3, len(songs))):
            ax3.annotate(songs[i], (shazam_matches[i], composite_scores[i]), 
                        xytext=(5, 5), textcoords='offset points', fontsize=8)
        
        # 4. Method comparison for top 5
        top_5 = self.comparison_results[:5]
        methods = ['Shazam', 'Spectral\nCentroid', 'Energy\nDistrib', 'Harmonic\nContent']
        
        x = np.arange(len(top_5))
        width = 0.2
        
        shazam_scores = [r['similarities']['shazam_confidence'] for r in top_5]
        spectral_scores = [r['similarities'].get('spectral_centroid', 0) for r in top_5]
        energy_scores = [r['similarities'].get('energy_distribution', 0) for r in top_5]
        harmonic_scores = [r['similarities'].get('harmonic_content', 0) for r in top_5]
        
        ax4.bar(x - 1.5*width, shazam_scores, width, label='Shazam', alpha=0.8, color='red')
        ax4.bar(x - 0.5*width, spectral_scores, width, label='Spectral', alpha=0.8, color='blue')
        ax4.bar(x + 0.5*width, energy_scores, width, label='Energy', alpha=0.8, color='green')
        ax4.bar(x + 1.5*width, harmonic_scores, width, label='Harmonic', alpha=0.8, color='purple')
        
        ax4.set_ylabel('Similarity Score')
        ax4.set_title('Analysis Methods Comparison (Top 5)')
        ax4.set_xticks(x)
        ax4.set_xticklabels([r['song_name'][:10] + '...' if len(r['song_name']) > 10 
                            else r['song_name'] for r in top_5], rotation=45, ha='right')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_ultimate_detailed_analysis(self, rank):
        """Plot detailed analysis for specific match"""
        if rank >= len(self.comparison_results):
            return
        
        result = self.comparison_results[rank]
        song_data = next((s for s in self.song_data if s['song_id'] == result['song_name']), None)
        
        if not song_data:
            return
        
        fig = plt.figure(figsize=(24, 18))
        gs = fig.add_gridspec(4, 3, hspace=0.4, wspace=0.3)
        
        fig.suptitle(f'Ultimate Analysis: Rank #{rank+1} - {result["song_name"]}\n'
                    f'Shazam Matches: {result["shazam_matches"]} | '
                    f'Composite Similarity: {result["composite_similarity"]:.4f}', 
                    fontsize=16, fontweight='bold')
        
        # 1. Spectrograms comparison
        ax1 = fig.add_subplot(gs[0, 0])
        im1 = ax1.pcolormesh(self.snippet_data['times'], 
                            self.snippet_data['frequencies'][:1000], 
                            self.snippet_data['log_spectrum'][:1000], 
                            shading='gouraud', cmap='hot')
        ax1.set_title(f'Snippet: {os.path.basename(self.snippet_path)}')
        ax1.set_ylabel('Frequency [Hz]')
        ax1.set_xlabel('Time [sec]')
        
        ax2 = fig.add_subplot(gs[0, 1])
        im2 = ax2.pcolormesh(song_data['times'], 
                            song_data['frequencies'][:1000], 
                            song_data['log_spectrum'][:1000], 
                            shading='gouraud', cmap='hot')
        ax2.set_title(f'Song: {song_data["song_id"]}')
        ax2.set_ylabel('Frequency [Hz]')
        ax2.set_xlabel('Time [sec]')
        
        # 2. Constellation points overlay
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.pcolormesh(self.snippet_data['times'], 
                      self.snippet_data['frequencies'][:1000], 
                      self.snippet_data['log_spectrum'][:1000], 
                      shading='gouraud', alpha=0.5, cmap='gray')
        
        # Plot constellation points
        snippet_times = [p['time'] for p in self.snippet_data['constellation_points'] if p['frequency'] < 4000]
        snippet_freqs = [p['frequency'] for p in self.snippet_data['constellation_points'] if p['frequency'] < 4000]
        
        ax3.scatter(snippet_times, snippet_freqs, c='red', s=15, alpha=0.8, label='Snippet')
        ax3.set_title(f'Constellation Points\nSnippet: {len(self.snippet_data["constellation_points"])}')
        ax3.set_ylabel('Frequency [Hz]')
        ax3.set_xlabel('Time [sec]')
        ax3.legend()
        ax3.set_ylim(0, 4000)
        
        # 3. Feature comparisons
        ax4 = fig.add_subplot(gs[1, 0])
        ax4.plot(self.snippet_data['features']['spectral_centroid'], 'b-', 
                label='Snippet', linewidth=2, alpha=0.8)
        
        # Show matching section of song (if available)
        song_centroid = song_data['features']['spectral_centroid']
        if len(song_centroid) > len(self.snippet_data['features']['spectral_centroid']):
            # Show first part of song for comparison
            match_len = len(self.snippet_data['features']['spectral_centroid'])
            ax4.plot(song_centroid[:match_len], 'r--', 
                    label='Song (start)', linewidth=2, alpha=0.8)
        
        ax4.set_title(f'Spectral Centroid\nSimilarity: {result["similarities"]["spectral_centroid"]:.4f}')
        ax4.set_ylabel('Frequency [Hz]')
        ax4.set_xlabel('Time Frame')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # 4. Energy distribution
        ax5 = fig.add_subplot(gs[1, 1])
        bands = range(len(self.snippet_data['features']['energy_distribution']))
        width = 0.35
        
        ax5.bar([b - width/2 for b in bands], self.snippet_data['features']['energy_distribution'], 
               width, label='Snippet', alpha=0.8, color='blue')
        ax5.bar([b + width/2 for b in bands], song_data['features']['energy_distribution'], 
               width, label='Song', alpha=0.8, color='red')
        
        ax5.set_title(f'Energy Distribution\nSimilarity: {result["similarities"]["energy_distribution"]:.4f}')
        ax5.set_ylabel('Energy')
        ax5.set_xlabel('Frequency Band')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # 5. Shazam hash matches visualization
        ax6 = fig.add_subplot(gs[1, 2])
        
        # Show hash match statistics
        hash_stats = {
            'Total Hashes': len(self.snippet_data['hashes']),
            'Hash Matches': result['shazam_matches'],
            'Match Rate': result['similarities']['shazam_confidence'],
            'Songs in DB': len(self.song_data)
        }
        
        stats_labels = list(hash_stats.keys())
        stats_values = [hash_stats[key] if key != 'Match Rate' else hash_stats[key] * 100 for key in stats_labels]
        
        # Normalize for visualization
        max_val = max(stats_values)
        normalized_values = [v / max_val for v in stats_values]
        
        bars = ax6.bar(stats_labels, normalized_values, color=['blue', 'green', 'red', 'orange'], alpha=0.7)
        ax6.set_title('Shazam Algorithm Statistics')
        ax6.set_ylabel('Normalized Values')
        
        # Add actual values as text
        for bar, actual_val in zip(bars, stats_values):
            height = bar.get_height()
            ax6.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{actual_val:.1f}', ha='center', va='bottom')
        
        plt.xticks(rotation=45, ha='right')
        ax6.grid(True, alpha=0.3)
        
        # 6. Ultimate similarity radar chart
        ax7 = fig.add_subplot(gs[2, 0], projection='polar')
        
        metrics = ['Shazam', 'Spectral\nCentroid', 'Energy\nDistrib', 
                  'Harmonic', 'Tempo', 'Spectrogram']
        values = [
            result['similarities'].get('shazam_confidence', 0),
            result['similarities'].get('spectral_centroid', 0),
            result['similarities'].get('energy_distribution', 0),
            result['similarities'].get('harmonic_content', 0),
            result['similarities'].get('tempo', 0),
            result['similarities'].get('spectrogram_overall', 0)
        ]
        
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        values += values[:1]
        angles += angles[:1]
        
        ax7.plot(angles, values, 'o-', linewidth=3, color='red', alpha=0.8)
        ax7.fill(angles, values, alpha=0.25, color='red')
        ax7.set_xticks(angles[:-1])
        ax7.set_xticklabels(metrics)
        ax7.set_ylim(0, 1)
        ax7.set_title('Ultimate Similarity Profile', pad=20)
        ax7.grid(True)
        
        # 7. Time offset analysis (if Shazam match found)
        ax8 = fig.add_subplot(gs[2, 1])
        
        if 'shazam_offset' in result['match_positions']:
            # Visualize match position
            song_duration = song_data['duration']
            snippet_duration = self.snippet_data['duration']
            match_offset = result['match_positions']['shazam_offset']
            
            ax8.barh(0, song_duration, height=0.3, color='lightblue', alpha=0.7, label='Full Song')
            ax8.barh(0, snippet_duration, left=match_offset, height=0.3, color='red', alpha=0.8, 
                    label=f'Match at {match_offset:.1f}s')
            
            ax8.set_xlim(0, song_duration)
            ax8.set_ylim(-0.5, 0.5)
            ax8.set_xlabel('Time (seconds)')
            ax8.set_title(f'Match Position in Song\n{match_offset:.1f}s / {song_duration:.1f}s')
            ax8.legend()
            ax8.set_yticks([])
        else:
            ax8.text(0.5, 0.5, 'No Shazam\nMatch Found', ha='center', va='center', 
                    transform=ax8.transAxes, fontsize=14)
            ax8.set_title('Time Offset Analysis')
        
        # 8. Frequency analysis comparison
        ax9 = fig.add_subplot(gs[2, 2])
        
        # Average power spectra
        snippet_avg = np.mean(self.snippet_data['magnitude_spectrum'], axis=1)
        song_avg = np.mean(song_data['magnitude_spectrum'], axis=1)
        
        freq_limit = min(len(snippet_avg), len(song_avg), 1000)
        
        ax9.plot(self.snippet_data['frequencies'][:freq_limit], 
                snippet_avg[:freq_limit], 'b-', label='Snippet', alpha=0.8, linewidth=2)
        ax9.plot(song_data['frequencies'][:freq_limit], 
                song_avg[:freq_limit], 'r-', label='Song', alpha=0.8, linewidth=1)
        
        ax9.set_xlabel('Frequency [Hz]')
        ax9.set_ylabel('Average Power')
        ax9.set_title('Average Power Spectrum Comparison')
        ax9.legend()
        ax9.grid(True, alpha=0.3)
        ax9.set_xlim(0, 8000)
        
        # 9. Summary statistics table
        ax10 = fig.add_subplot(gs[3, :])
        ax10.axis('tight')
        ax10.axis('off')
        
        table_data = [
            ['Metric', 'Snippet', 'Song', 'Similarity'],
            ['Duration (s)', f"{self.snippet_data['duration']:.1f}", f"{song_data['duration']:.1f}", 
             f"{result['features']['duration_ratio']:.3f}"],
            ['Sample Rate', f"{self.snippet_data['sample_rate']}", f"{song_data['sample_rate']}", ""],
            ['Constellation Points', f"{len(self.snippet_data['constellation_points'])}", 
             f"{len(song_data['constellation_points'])}", ""],
            ['Generated Hashes', f"{len(self.snippet_data['hashes'])}", 
             f"{len(song_data['hashes'])}", ""],
            ['Hash Matches', "", "", f"{result['shazam_matches']}"],
            ['Tempo (BPM)', f"{self.snippet_data['features']['tempo_estimate']:.1f}", 
             f"{song_data['features']['tempo_estimate']:.1f}", 
             f"{result['similarities']['tempo']:.3f}"],
            ['Composite Score', "", "", f"{result['composite_similarity']:.4f}"]
        ]
        
        table = ax10.table(cellText=table_data, cellLoc='center', loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 2)
        ax10.set_title('Detailed Comparison Statistics', fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()
        plt.show()
    
    def plot_shazam_analysis(self):
        """Plot Shazam algorithm specific analysis"""
        if not self.snippet_data or not self.song_data:
            return
        
        # Get best match for visualization
        best_match = self.comparison_results[0] if self.comparison_results else None
        if not best_match:
            return
        
        best_song = next((s for s in self.song_data if s['song_id'] == best_match['song_name']), None)
        if not best_song:
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(20, 16))
        fig.suptitle(f'Shazam Algorithm Analysis\nBest Match: {best_match["song_name"]}', 
                     fontsize=16, fontweight='bold')
        
        # 1. Hash distribution analysis
        ax1 = axes[0, 0]
        
        # Analyze hash time differences
        snippet_time_diffs = [h['time_diff'] for h in self.snippet_data['hashes']]
        song_time_diffs = [h['time_diff'] for h in best_song['hashes']]
        
        ax1.hist(snippet_time_diffs, bins=30, alpha=0.7, label='Snippet', color='blue')
        ax1.hist(song_time_diffs, bins=30, alpha=0.7, label='Song', color='red')
        ax1.set_xlabel('Time Difference (frames)')
        ax1.set_ylabel('Hash Count')
        ax1.set_title('Hash Time Difference Distribution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Frequency pairing analysis
        ax2 = axes[0, 1]
        
        snippet_anchor_freqs = [h['anchor_freq'] for h in self.snippet_data['hashes'] if h['anchor_freq'] < 4000]
        snippet_target_freqs = [h['target_freq'] for h in self.snippet_data['hashes'] if h['target_freq'] < 4000]
        
        ax2.scatter(snippet_anchor_freqs, snippet_target_freqs, alpha=0.6, s=20, c='blue', label='Snippet')
        
        # Add diagonal line
        max_freq = max(max(snippet_anchor_freqs) if snippet_anchor_freqs else 0, 
                      max(snippet_target_freqs) if snippet_target_freqs else 0)
        ax2.plot([0, max_freq], [0, max_freq], 'r--', alpha=0.5, label='Diagonal')
        
        ax2.set_xlabel('Anchor Frequency [Hz]')
        ax2.set_ylabel('Target Frequency [Hz]')
        ax2.set_title('Frequency Pairing Patterns')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Match quality over time
        ax3 = axes[1, 0]
        
        # Analyze hash matches by time offset
        if 'shazam_offset' in best_match['match_positions']:
            match_offset = best_match['match_positions']['shazam_offset']
            
            # Create time bins and count matches
            time_bins = np.linspace(0, best_song['duration'], 50)
            match_counts = np.zeros(len(time_bins) - 1)
            
            # Count matches in each time bin
            for hash_data in self.snippet_data['hashes']:
                hash_value = hash_data['hash']
                if hash_value in self.hash_database:
                    for song_id, song_time in self.hash_database[hash_value]:
                        if song_id == best_match['song_name']:
                            bin_idx = np.digitize(song_time, time_bins) - 1
                            if 0 <= bin_idx < len(match_counts):
                                match_counts[bin_idx] += 1
            
            bin_centers = (time_bins[:-1] + time_bins[1:]) / 2
            ax3.bar(bin_centers, match_counts, width=np.diff(time_bins)[0], alpha=0.7, color='green')
            ax3.axvline(x=match_offset, color='red', linestyle='--', linewidth=2, 
                       label=f'Best Match: {match_offset:.1f}s')
            
            ax3.set_xlabel('Time in Song [s]')
            ax3.set_ylabel('Hash Match Count')
            ax3.set_title('Hash Matches Distribution Over Time')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        else:
            ax3.text(0.5, 0.5, 'No Time Offset\nData Available', ha='center', va='center', 
                    transform=ax3.transAxes, fontsize=14)
            ax3.set_title('Match Distribution Over Time')
        
        # 4. Database statistics
        ax4 = axes[1, 1]
        
        # Show database composition
        song_names = [s['song_id'][:15] + '...' if len(s['song_id']) > 15 else s['song_id'] 
                     for s in self.song_data]
        hash_counts = [len(s['hashes']) for s in self.song_data]
        
        bars = ax4.bar(range(len(song_names)), hash_counts, alpha=0.7, 
                      color=['red' if name.startswith(best_match['song_name'][:15]) else 'blue' 
                            for name in song_names])
        
        ax4.set_xlabel('Songs in Database')
        ax4.set_ylabel('Number of Hashes')
        ax4.set_title('Database Hash Distribution')
        ax4.set_xticks(range(len(song_names)))
        ax4.set_xticklabels(song_names, rotation=45, ha='right', fontsize=8)
        ax4.grid(True, alpha=0.3)
        
        # Highlight best match
        best_idx = next((i for i, s in enumerate(self.song_data) if s['song_id'] == best_match['song_name']), -1)
        if best_idx >= 0:
            bars[best_idx].set_color('red')
            bars[best_idx].set_alpha(1.0)
        
        plt.tight_layout()
        plt.show()

def run_ultimate_analysis():
    """Run the ultimate audio analysis system"""
    print("🚀 ULTIMATE AUDIO ANALYSIS SYSTEM 🚀")
    print("Combining: Comprehensive Analysis + True Shazam Algorithm")
    print("Supporting: MP3 and WAV files")
    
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
    
    # Use first snippet (you can modify this)
    snippet_path = os.path.join(snippet_dir, snippets[0])
    
    # Create ultimate analyzer
    analyzer = UltimateAudioAnalyzer(snippet_path)
    
    # Run analysis
    if analyzer.run_ultimate_analysis():
        # Display results
        results = analyzer.display_ultimate_results(top_n=10)
        
        # Create visualizations
        analyzer.create_ultimate_visualizations(top_n=3)
        
        print(f"\n🎉 ULTIMATE ANALYSIS COMPLETE!")
        print(f"Successfully analyzed {len(analyzer.song_data)} songs")
        print(f"Generated {len(analyzer.hash_database)} unique hashes")
        print(f"Best match: {results[0]['song_name'] if results else 'None'}")
        
    else:
        print("❌ Ultimate analysis failed!")

if __name__ == "__main__":
    run_ultimate_analysis()
