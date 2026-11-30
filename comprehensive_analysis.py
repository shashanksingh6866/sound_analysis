#!/usr/bin/env python3
"""
Comprehensive Audio Analysis System
Compares a single snippet with all songs and provides extensive visual analysis
with multiple similarity parameters and comparison methods
"""

import analyze as a
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import distance
from scipy import signal
from scipy.stats import pearsonr, spearmanr
import logging

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

class AudioAnalyzer:
    def __init__(self, snippet_path, music_directories=["./music/wav", "./music/mp3"]):
        self.snippet_path = snippet_path
        self.music_directories = music_directories
        self.snippet_data = None
        self.song_data = []
        self.comparison_results = []
        
    def load_snippet(self):
        """Load and analyze the snippet"""
        print(f"🎵 Loading snippet: {os.path.basename(self.snippet_path)}")
        
        try:
            framerate, f, t, spect = a.spectrogram(self.snippet_path)
            
            # Generate multiple types of fingerprints
            fp_method1 = a.fingerprint(f, spect)  # Peak frequencies
            fp_method2 = a.fingerprint2(f, spect, framerate)  # Octave-based
            
            # Additional features
            spectral_centroid = self.calculate_spectral_centroid(spect, f)
            spectral_bandwidth = self.calculate_spectral_bandwidth(spect, f)
            zero_crossing_rate = self.calculate_zero_crossing_rate(framerate, f, t, spect)
            energy_distribution = self.calculate_energy_distribution(spect)
            tempo_features = self.estimate_tempo_features(spect, t)
            
            self.snippet_data = {
                'name': os.path.basename(self.snippet_path),
                'framerate': framerate,
                'frequencies': f,
                'time': t,
                'spectrogram': spect,
                'fingerprint_method1': fp_method1,
                'fingerprint_method2': fp_method2,
                'spectral_centroid': spectral_centroid,
                'spectral_bandwidth': spectral_bandwidth,
                'zero_crossing_rate': zero_crossing_rate,
                'energy_distribution': energy_distribution,
                'tempo_features': tempo_features,
                'duration': len(t),
                'frequency_range': (f[0], f[-1])
            }
            
            print(f"✅ Snippet loaded: {len(t)} time windows, {len(f)} frequency bins")
            return True
            
        except Exception as e:
            print(f"❌ Error loading snippet: {e}")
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
            
            try:
                # Skip if it's the same file as snippet
                if os.path.abspath(song_path) == os.path.abspath(self.snippet_path):
                    continue
                
                framerate, f, t, spect = a.spectrogram(song_path)
                
                # Generate same features as snippet
                fp_method1 = a.fingerprint(f, spect)
                fp_method2 = a.fingerprint2(f, spect, framerate)
                
                spectral_centroid = self.calculate_spectral_centroid(spect, f)
                spectral_bandwidth = self.calculate_spectral_bandwidth(spect, f)
                zero_crossing_rate = self.calculate_zero_crossing_rate(framerate, f, t, spect)
                energy_distribution = self.calculate_energy_distribution(spect)
                tempo_features = self.estimate_tempo_features(spect, t)
                
                song_data = {
                    'name': os.path.basename(song_path),
                    'path': song_path,
                    'framerate': framerate,
                    'frequencies': f,
                    'time': t,
                    'spectrogram': spect,
                    'fingerprint_method1': fp_method1,
                    'fingerprint_method2': fp_method2,
                    'spectral_centroid': spectral_centroid,
                    'spectral_bandwidth': spectral_bandwidth,
                    'zero_crossing_rate': zero_crossing_rate,
                    'energy_distribution': energy_distribution,
                    'tempo_features': tempo_features,
                    'duration': len(t),
                    'frequency_range': (f[0], f[-1])
                }
                
                self.song_data.append(song_data)
                
            except Exception as e:
                print(f"      ⚠️  Error processing {os.path.basename(song_path)}: {e}")
                continue
        
        print(f"✅ Successfully loaded {len(self.song_data)} songs")
        return len(self.song_data) > 0
    
    def calculate_spectral_centroid(self, spect, f):
        """Calculate spectral centroid (brightness of sound)"""
        centroids = []
        for frame in spect.T:
            if np.sum(frame) > 0:
                centroid = np.sum(f * frame) / np.sum(frame)
                centroids.append(centroid)
            else:
                centroids.append(0)
        return np.array(centroids)
    
    def calculate_spectral_bandwidth(self, spect, f):
        """Calculate spectral bandwidth (spread of frequencies)"""
        bandwidths = []
        centroids = self.calculate_spectral_centroid(spect, f)
        
        for i, frame in enumerate(spect.T):
            if np.sum(frame) > 0 and i < len(centroids):
                bandwidth = np.sqrt(np.sum(((f - centroids[i]) ** 2) * frame) / np.sum(frame))
                bandwidths.append(bandwidth)
            else:
                bandwidths.append(0)
        return np.array(bandwidths)
    
    def calculate_zero_crossing_rate(self, framerate, f, t, spect):
        """Estimate zero crossing rate from spectral data"""
        # Simplified estimation based on high-frequency content
        high_freq_idx = len(f) // 4  # Top 75% of frequencies
        high_freq_energy = np.mean(spect[high_freq_idx:], axis=0)
        return high_freq_energy / np.max(high_freq_energy) if np.max(high_freq_energy) > 0 else np.zeros_like(t)
    
    def calculate_energy_distribution(self, spect):
        """Calculate energy distribution across frequency bands"""
        # Divide spectrum into bands
        n_bands = 8
        band_size = len(spect) // n_bands
        band_energies = []
        
        for i in range(n_bands):
            start_idx = i * band_size
            end_idx = min((i + 1) * band_size, len(spect))
            band_energy = np.mean(spect[start_idx:end_idx], axis=0)
            band_energies.append(np.mean(band_energy))
        
        return np.array(band_energies)
    
    def estimate_tempo_features(self, spect, t):
        """Estimate tempo-related features from spectrogram"""
        # Calculate onset strength (simplified)
        onset_strength = np.diff(np.mean(spect, axis=0))
        onset_strength = np.maximum(0, onset_strength)  # Only positive changes
        
        # Find peaks in onset strength
        if len(onset_strength) > 0:
            peak_spacing = self.find_peak_spacing(onset_strength)
            tempo_estimate = 60.0 / (peak_spacing * 10) if peak_spacing > 0 else 0  # Rough tempo estimate
        else:
            tempo_estimate = 0
        
        return {
            'onset_strength': onset_strength,
            'tempo_estimate': tempo_estimate,
            'rhythmic_regularity': np.std(onset_strength) if len(onset_strength) > 0 else 0
        }
    
    def find_peak_spacing(self, signal):
        """Find average spacing between peaks"""
        if len(signal) < 3:
            return 0
        
        # Simple peak finding
        peaks = []
        for i in range(1, len(signal) - 1):
            if signal[i] > signal[i-1] and signal[i] > signal[i+1] and signal[i] > np.mean(signal):
                peaks.append(i)
        
        if len(peaks) < 2:
            return 0
        
        spacings = np.diff(peaks)
        return np.mean(spacings) if len(spacings) > 0 else 0
    
    def calculate_comprehensive_similarity(self, song_data):
        """Calculate multiple similarity metrics between snippet and song"""
        results = {
            'song_name': song_data['name'],
            'similarities': {},
            'features': {},
            'match_positions': {}
        }
        
        # 1. Fingerprint similarities with sliding window
        fp1_sim, fp1_pos = self.sliding_window_similarity(
            self.snippet_data['fingerprint_method1'], 
            song_data['fingerprint_method1']
        )
        
        fp2_sim, fp2_pos = self.sliding_window_similarity(
            self.snippet_data['fingerprint_method2'].flatten(),
            song_data['fingerprint_method2'].flatten()
        )
        
        results['similarities']['fingerprint_method1'] = fp1_sim
        results['similarities']['fingerprint_method2'] = fp2_sim
        results['match_positions']['fingerprint_method1'] = fp1_pos
        results['match_positions']['fingerprint_method2'] = fp2_pos
        
        # 2. Spectral feature similarities
        results['similarities']['spectral_centroid'] = self.compare_feature_sequences(
            self.snippet_data['spectral_centroid'], song_data['spectral_centroid']
        )
        
        results['similarities']['spectral_bandwidth'] = self.compare_feature_sequences(
            self.snippet_data['spectral_bandwidth'], song_data['spectral_bandwidth']
        )
        
        results['similarities']['zero_crossing_rate'] = self.compare_feature_sequences(
            self.snippet_data['zero_crossing_rate'], song_data['zero_crossing_rate']
        )
        
        # 3. Energy distribution similarity
        results['similarities']['energy_distribution'] = 1 - distance.cosine(
            self.snippet_data['energy_distribution'], song_data['energy_distribution']
        ) if len(self.snippet_data['energy_distribution']) == len(song_data['energy_distribution']) else 0
        
        # 4. Tempo similarity
        tempo_diff = abs(self.snippet_data['tempo_features']['tempo_estimate'] - 
                        song_data['tempo_features']['tempo_estimate'])
        max_tempo = max(self.snippet_data['tempo_features']['tempo_estimate'], 
                       song_data['tempo_features']['tempo_estimate'], 1)
        results['similarities']['tempo'] = 1 - (tempo_diff / max_tempo)
        
        # 5. Overall spectrogram similarity (downsampled for efficiency)
        spect_sim = self.compare_spectrograms(
            self.snippet_data['spectrogram'], song_data['spectrogram']
        )
        results['similarities']['spectrogram_overall'] = spect_sim
        
        # 6. Statistical similarities
        results['similarities']['pearson_correlation'] = self.calculate_correlation_similarity(
            self.snippet_data['fingerprint_method1'], song_data['fingerprint_method1']
        )
        
        # 7. Harmonic similarity (based on frequency peaks)
        results['similarities']['harmonic_content'] = self.compare_harmonic_content(
            self.snippet_data, song_data
        )
        
        # Calculate composite similarity score
        similarity_weights = {
            'fingerprint_method1': 0.25,
            'fingerprint_method2': 0.25,
            'spectral_centroid': 0.15,
            'energy_distribution': 0.15,
            'spectrogram_overall': 0.10,
            'harmonic_content': 0.10
        }
        
        composite_score = sum(
            results['similarities'][key] * weight 
            for key, weight in similarity_weights.items()
            if key in results['similarities'] and not np.isnan(results['similarities'][key])
        )
        
        results['composite_similarity'] = composite_score
        
        # Store additional features for analysis
        results['features']['duration_ratio'] = self.snippet_data['duration'] / song_data['duration']
        results['features']['frequency_range_overlap'] = self.calculate_frequency_overlap(
            self.snippet_data['frequency_range'], song_data['frequency_range']
        )
        
        return results
    
    def sliding_window_similarity(self, snippet_fp, song_fp, window_size=None):
        """Find best similarity using sliding window"""
        if window_size is None:
            window_size = len(snippet_fp)
        
        if len(song_fp) < window_size or window_size == 0:
            return 0.0, 0
        
        best_sim = 0.0
        best_pos = 0
        
        for pos in range(len(song_fp) - window_size + 1):
            window = song_fp[pos:pos + window_size]
            try:
                sim = 1 - distance.cosine(snippet_fp, window)
                if not np.isnan(sim) and sim > best_sim:
                    best_sim = sim
                    best_pos = pos
            except:
                continue
        
        return best_sim, best_pos
    
    def compare_feature_sequences(self, seq1, seq2):
        """Compare two feature sequences using sliding window"""
        if len(seq1) == 0 or len(seq2) == 0:
            return 0.0
        
        best_sim, _ = self.sliding_window_similarity(seq1, seq2)
        return best_sim
    
    def compare_spectrograms(self, spect1, spect2):
        """Compare two spectrograms (downsampled for efficiency)"""
        # Downsample for efficiency
        factor = max(1, len(spect1) // 1000)
        spect1_down = spect1[::factor]
        spect2_down = spect2[::factor]
        
        # Flatten and compare
        flat1 = spect1_down.flatten()
        flat2 = spect2_down.flatten()
        
        if len(flat1) == 0 or len(flat2) == 0:
            return 0.0
        
        sim, _ = self.sliding_window_similarity(flat1, flat2, min(len(flat1), 1000))
        return sim
    
    def calculate_correlation_similarity(self, seq1, seq2):
        """Calculate Pearson correlation similarity"""
        if len(seq1) != len(seq2) or len(seq1) < 2:
            # Use sliding window for different lengths
            sim, _ = self.sliding_window_similarity(seq1, seq2)
            return sim
        
        try:
            corr, _ = pearsonr(seq1, seq2)
            return abs(corr) if not np.isnan(corr) else 0.0
        except:
            return 0.0
    
    def compare_harmonic_content(self, data1, data2):
        """Compare harmonic content based on frequency analysis"""
        # Find peak frequencies in both
        peaks1 = self.find_spectral_peaks(data1['spectrogram'], data1['frequencies'])
        peaks2 = self.find_spectral_peaks(data2['spectrogram'], data2['frequencies'])
        
        if len(peaks1) == 0 or len(peaks2) == 0:
            return 0.0
        
        # Compare peak frequencies
        similarity = 0.0
        for p1 in peaks1:
            closest_distance = min(abs(p1 - p2) for p2 in peaks2)
            similarity += 1.0 / (1.0 + closest_distance / 1000.0)  # Normalize by 1kHz
        
        return similarity / len(peaks1)
    
    def find_spectral_peaks(self, spect, frequencies):
        """Find prominent frequency peaks"""
        # Average across time and find peaks
        avg_spectrum = np.mean(spect, axis=1)
        
        # Find peaks above mean
        threshold = np.mean(avg_spectrum) + np.std(avg_spectrum)
        peaks = []
        
        for i in range(1, len(avg_spectrum) - 1):
            if (avg_spectrum[i] > avg_spectrum[i-1] and 
                avg_spectrum[i] > avg_spectrum[i+1] and 
                avg_spectrum[i] > threshold):
                peaks.append(frequencies[i])
        
        # Return top 10 peaks
        peak_strengths = [(frequencies[i], avg_spectrum[i]) for i, f in enumerate(frequencies) if f in peaks]
        peak_strengths.sort(key=lambda x: x[1], reverse=True)
        
        return [p[0] for p in peak_strengths[:10]]
    
    def calculate_frequency_overlap(self, range1, range2):
        """Calculate frequency range overlap"""
        overlap_start = max(range1[0], range2[0])
        overlap_end = min(range1[1], range2[1])
        
        if overlap_end <= overlap_start:
            return 0.0
        
        overlap_size = overlap_end - overlap_start
        total_range = max(range1[1], range2[1]) - min(range1[0], range2[0])
        
        return overlap_size / total_range if total_range > 0 else 0.0
    
    def run_analysis(self):
        """Run complete analysis"""
        print(f"\n{'='*80}")
        print(f"🎵 COMPREHENSIVE AUDIO ANALYSIS SYSTEM 🎵")
        print(f"{'='*80}")
        
        # Load snippet
        if not self.load_snippet():
            return False
        
        # Load songs
        if not self.load_songs():
            return False
        
        # Compare with each song
        print(f"\n🔍 Running comprehensive comparisons...")
        
        for i, song_data in enumerate(self.song_data):
            print(f"   {i+1:2d}/{len(self.song_data)}: Analyzing {song_data['name'][:40]}...")
            results = self.calculate_comprehensive_similarity(song_data)
            self.comparison_results.append(results)
        
        # Sort by composite similarity
        self.comparison_results.sort(key=lambda x: x['composite_similarity'], reverse=True)
        
        print(f"✅ Analysis complete! Generated {len(self.comparison_results)} comparisons")
        
        return True
    
    def display_results(self, top_n=5):
        """Display analysis results"""
        print(f"\n📊 TOP {top_n} MATCHES:")
        print(f"{'='*80}")
        
        for i, result in enumerate(self.comparison_results[:top_n]):
            print(f"\n{i+1}. 🎵 {result['song_name']}")
            print(f"   Overall Similarity: {result['composite_similarity']:.4f}")
            print(f"   Detailed Similarities:")
            
            for metric, value in result['similarities'].items():
                if not np.isnan(value):
                    print(f"     • {metric.replace('_', ' ').title()}: {value:.4f}")
            
            if result['match_positions']:
                print(f"   Best Match Positions:")
                for method, pos in result['match_positions'].items():
                    print(f"     • {method}: window {pos}")
            
            print(f"   Additional Features:")
            for feature, value in result['features'].items():
                print(f"     • {feature.replace('_', ' ').title()}: {value:.4f}")
    
    def create_comprehensive_visualizations(self, top_n=3):
        """Create extensive visualizations"""
        print(f"\n📊 Creating comprehensive visualizations...")
        
        # 1. Overview comparison plot
        self.plot_similarity_overview()
        
        # 2. Detailed comparison for top matches
        for i in range(min(top_n, len(self.comparison_results))):
            self.plot_detailed_comparison(i)
        
        # 3. Feature distribution plots
        self.plot_feature_distributions()
        
        # 4. Spectral analysis plots
        self.plot_spectral_analysis()
        
        # 5. Similarity matrix heatmap
        self.plot_similarity_heatmap()
    
    def plot_similarity_overview(self):
        """Plot overview of all similarities"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        songs = [r['song_name'][:15] + '...' if len(r['song_name']) > 15 else r['song_name'] 
                for r in self.comparison_results]
        composite_scores = [r['composite_similarity'] for r in self.comparison_results]
        
        # 1. Overall similarity ranking
        bars = ax1.barh(range(len(songs)), composite_scores, color='skyblue')
        ax1.set_yticks(range(len(songs)))
        ax1.set_yticklabels(songs, fontsize=8)
        ax1.set_xlabel('Composite Similarity Score')
        ax1.set_title(f'Overall Similarity Ranking\nSnippet: {self.snippet_data["name"]}')
        ax1.grid(True, alpha=0.3)
        
        # Add value labels
        for i, (bar, score) in enumerate(zip(bars, composite_scores)):
            ax1.text(score + 0.01, i, f'{score:.3f}', va='center', fontsize=8)
        
        # 2. Method comparison for top 5
        top_5 = self.comparison_results[:5]
        methods = ['fingerprint_method1', 'fingerprint_method2', 'spectral_centroid', 
                  'energy_distribution', 'spectrogram_overall']
        
        x = np.arange(len(top_5))
        width = 0.15
        
        for i, method in enumerate(methods):
            scores = [r['similarities'].get(method, 0) for r in top_5]
            ax2.bar(x + i*width, scores, width, label=method.replace('_', ' ').title(), alpha=0.8)
        
        ax2.set_xlabel('Top 5 Songs')
        ax2.set_ylabel('Similarity Score')
        ax2.set_title('Similarity Methods Comparison (Top 5)')
        ax2.set_xticks(x + width * 2)
        ax2.set_xticklabels([r['song_name'][:10] + '...' if len(r['song_name']) > 10 
                            else r['song_name'] for r in top_5], rotation=45)
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax2.grid(True, alpha=0.3)
        
        # 3. Duration vs Similarity scatter
        durations = []
        similarities = []
        names = []
        
        for result in self.comparison_results:
            # Find corresponding song data
            song_data = next((s for s in self.song_data if s['name'] == result['song_name']), None)
            if song_data:
                durations.append(song_data['duration'])
                similarities.append(result['composite_similarity'])
                names.append(result['song_name'])
        
        scatter = ax3.scatter(durations, similarities, alpha=0.7, s=60)
        ax3.set_xlabel('Song Duration (windows)')
        ax3.set_ylabel('Composite Similarity')
        ax3.set_title('Duration vs Similarity')
        ax3.grid(True, alpha=0.3)
        
        # Annotate top 3
        for i in range(min(3, len(durations))):
            ax3.annotate(names[i][:10], (durations[i], similarities[i]), 
                        xytext=(5, 5), textcoords='offset points', fontsize=8)
        
        # 4. Feature importance
        feature_names = ['Method 1', 'Method 2', 'Spectral\nCentroid', 'Energy\nDistrib', 
                        'Spectrogram', 'Harmonic']
        weights = [0.25, 0.25, 0.15, 0.15, 0.10, 0.10]
        
        bars = ax4.bar(feature_names, weights, color='lightcoral', alpha=0.8)
        ax4.set_ylabel('Weight in Composite Score')
        ax4.set_title('Feature Importance in Similarity Calculation')
        ax4.grid(True, alpha=0.3)
        
        # Add value labels
        for bar, weight in zip(bars, weights):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                    f'{weight:.2f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.show()
    
    def plot_detailed_comparison(self, rank):
        """Plot detailed comparison for a specific match"""
        if rank >= len(self.comparison_results):
            return
        
        result = self.comparison_results[rank]
        song_data = next((s for s in self.song_data if s['name'] == result['song_name']), None)
        
        if not song_data:
            return
        
        fig = plt.figure(figsize=(20, 15))
        gs = fig.add_gridspec(4, 3, hspace=0.3, wspace=0.3)
        
        # Title
        fig.suptitle(f'Detailed Analysis: Rank #{rank+1} - {result["song_name"]}\n'
                    f'Composite Similarity: {result["composite_similarity"]:.4f}', 
                    fontsize=16, fontweight='bold')
        
        # 1. Spectrograms comparison
        ax1 = fig.add_subplot(gs[0, 0])
        im1 = ax1.pcolormesh(self.snippet_data['time'], 
                            self.snippet_data['frequencies'][:5000], 
                            self.snippet_data['spectrogram'][:5000], 
                            shading='gouraud')
        ax1.set_title(f'Snippet: {self.snippet_data["name"]}')
        ax1.set_ylabel('Frequency [Hz]')
        ax1.set_xlabel('Time [sec]')
        
        ax2 = fig.add_subplot(gs[0, 1])
        im2 = ax2.pcolormesh(song_data['time'], 
                            song_data['frequencies'][:5000], 
                            song_data['spectrogram'][:5000], 
                            shading='gouraud')
        ax2.set_title(f'Song: {song_data["name"]}')
        ax2.set_ylabel('Frequency [Hz]')
        ax2.set_xlabel('Time [sec]')
        
        # 2. Fingerprint comparison
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.plot(self.snippet_data['fingerprint_method1'], 'b-', 
                label='Snippet', linewidth=2, alpha=0.8)
        
        # Show best match section of song
        best_pos = result['match_positions'].get('fingerprint_method1', 0)
        song_fp = song_data['fingerprint_method1']
        match_section = song_fp[best_pos:best_pos + len(self.snippet_data['fingerprint_method1'])]
        
        ax3.plot(match_section, 'r-', label='Song (best match)', linewidth=2, alpha=0.8)
        ax3.set_title(f'Fingerprint Method 1\nSimilarity: {result["similarities"]["fingerprint_method1"]:.4f}')
        ax3.set_ylabel('Normalized Frequency')
        ax3.set_xlabel('Time Window')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 3. Spectral features comparison
        ax4 = fig.add_subplot(gs[1, 0])
        ax4.plot(self.snippet_data['spectral_centroid'], 'b-', label='Snippet', alpha=0.8)
        
        # Best match section for spectral centroid
        best_pos_sc = min(best_pos, len(song_data['spectral_centroid']) - len(self.snippet_data['spectral_centroid']))
        match_section_sc = song_data['spectral_centroid'][best_pos_sc:best_pos_sc + len(self.snippet_data['spectral_centroid'])]
        
        ax4.plot(match_section_sc, 'r-', label='Song (match section)', alpha=0.8)
        ax4.set_title(f'Spectral Centroid\nSimilarity: {result["similarities"]["spectral_centroid"]:.4f}')
        ax4.set_ylabel('Frequency [Hz]')
        ax4.set_xlabel('Time Window')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # 4. Energy distribution
        ax5 = fig.add_subplot(gs[1, 1])
        bands = range(len(self.snippet_data['energy_distribution']))
        width = 0.35
        
        ax5.bar([b - width/2 for b in bands], self.snippet_data['energy_distribution'], 
               width, label='Snippet', alpha=0.8, color='blue')
        ax5.bar([b + width/2 for b in bands], song_data['energy_distribution'], 
               width, label='Song', alpha=0.8, color='red')
        
        ax5.set_title(f'Energy Distribution\nSimilarity: {result["similarities"]["energy_distribution"]:.4f}')
        ax5.set_ylabel('Energy')
        ax5.set_xlabel('Frequency Band')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # 5. Similarity radar chart
        ax6 = fig.add_subplot(gs[1, 2], projection='polar')
        
        metrics = ['Fingerprint 1', 'Fingerprint 2', 'Spectral\nCentroid', 
                  'Energy\nDistrib', 'Spectrogram', 'Harmonic']
        values = [
            result['similarities'].get('fingerprint_method1', 0),
            result['similarities'].get('fingerprint_method2', 0),
            result['similarities'].get('spectral_centroid', 0),
            result['similarities'].get('energy_distribution', 0),
            result['similarities'].get('spectrogram_overall', 0),
            result['similarities'].get('harmonic_content', 0)
        ]
        
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        values += values[:1]  # Complete the circle
        angles += angles[:1]
        
        ax6.plot(angles, values, 'o-', linewidth=2, color='red', alpha=0.8)
        ax6.fill(angles, values, alpha=0.25, color='red')
        ax6.set_xticks(angles[:-1])
        ax6.set_xticklabels(metrics)
        ax6.set_ylim(0, 1)
        ax6.set_title('Similarity Profile', pad=20)
        ax6.grid(True)
        
        # 6. Tempo comparison
        ax7 = fig.add_subplot(gs[2, 0])
        if len(self.snippet_data['tempo_features']['onset_strength']) > 0:
            ax7.plot(self.snippet_data['tempo_features']['onset_strength'], 
                    'b-', label='Snippet', alpha=0.8)
        
        if len(song_data['tempo_features']['onset_strength']) > 0:
            # Show a section of the song
            song_onset = song_data['tempo_features']['onset_strength']
            section_start = best_pos * 10  # Rough scaling
            section_end = min(section_start + len(self.snippet_data['tempo_features']['onset_strength']), 
                            len(song_onset))
            if section_start < len(song_onset):
                ax7.plot(song_onset[section_start:section_end], 
                        'r-', label='Song (section)', alpha=0.8)
        
        ax7.set_title(f'Onset Strength (Tempo Analysis)\n'
                     f'Snippet BPM: {self.snippet_data["tempo_features"]["tempo_estimate"]:.1f}, '
                     f'Song BPM: {song_data["tempo_features"]["tempo_estimate"]:.1f}')
        ax7.set_ylabel('Onset Strength')
        ax7.set_xlabel('Time')
        ax7.legend()
        ax7.grid(True, alpha=0.3)
        
        # 7. Match position visualization
        ax8 = fig.add_subplot(gs[2, 1])
        song_length = len(song_data['fingerprint_method1'])
        snippet_length = len(self.snippet_data['fingerprint_method1'])
        
        # Show where the match occurs in the song
        ax8.barh(0, song_length, height=0.3, color='lightblue', alpha=0.7, label='Full Song')
        ax8.barh(0, snippet_length, left=best_pos, height=0.3, color='red', alpha=0.8, label='Best Match Position')
        
        ax8.set_xlim(0, song_length)
        ax8.set_ylim(-0.5, 0.5)
        ax8.set_xlabel('Time Windows')
        ax8.set_title(f'Match Position in Song\nPosition: {best_pos}/{song_length} '
                     f'({100*best_pos/song_length:.1f}%)')
        ax8.legend()
        ax8.set_yticks([])
        
        # 8. Statistical comparison
        ax9 = fig.add_subplot(gs[2, 2])
        
        stats_data = {
            'Duration (windows)': [self.snippet_data['duration'], song_data['duration']],
            'Avg Spectral Centroid': [np.mean(self.snippet_data['spectral_centroid']), 
                                     np.mean(song_data['spectral_centroid'])],
            'Avg Bandwidth': [np.mean(self.snippet_data['spectral_bandwidth']), 
                             np.mean(song_data['spectral_bandwidth'])],
            'Total Energy': [np.sum(self.snippet_data['energy_distribution']), 
                           np.sum(song_data['energy_distribution'])]
        }
        
        x = np.arange(len(stats_data))
        width = 0.35
        
        snippet_values = [stats_data[key][0] for key in stats_data.keys()]
        song_values = [stats_data[key][1] for key in stats_data.keys()]
        
        # Normalize values for comparison
        max_vals = [max(snippet_values[i], song_values[i]) for i in range(len(snippet_values))]
        snippet_norm = [snippet_values[i] / max_vals[i] if max_vals[i] > 0 else 0 for i in range(len(snippet_values))]
        song_norm = [song_values[i] / max_vals[i] if max_vals[i] > 0 else 0 for i in range(len(song_values))]
        
        ax9.bar(x - width/2, snippet_norm, width, label='Snippet', alpha=0.8, color='blue')
        ax9.bar(x + width/2, song_norm, width, label='Song', alpha=0.8, color='red')
        
        ax9.set_ylabel('Normalized Values')
        ax9.set_title('Statistical Comparison')
        ax9.set_xticks(x)
        ax9.set_xticklabels(list(stats_data.keys()), rotation=45, ha='right')
        ax9.legend()
        ax9.grid(True, alpha=0.3)
        
        # 9. Similarity evolution (sliding window analysis)
        ax10 = fig.add_subplot(gs[3, :])
        
        # Calculate similarity at each position
        positions = []
        similarities = []
        window_size = len(self.snippet_data['fingerprint_method1'])
        
        for pos in range(0, len(song_data['fingerprint_method1']) - window_size + 1, 5):  # Step by 5 for efficiency
            window = song_data['fingerprint_method1'][pos:pos + window_size]
            try:
                sim = 1 - distance.cosine(self.snippet_data['fingerprint_method1'], window)
                if not np.isnan(sim):
                    positions.append(pos)
                    similarities.append(sim)
            except:
                continue
        
        if positions:
            ax10.plot(positions, similarities, 'b-', alpha=0.7, linewidth=2)
            ax10.axvline(x=best_pos, color='red', linestyle='--', linewidth=2, 
                        label=f'Best Match (pos: {best_pos})')
            ax10.axhline(y=result['similarities']['fingerprint_method1'], 
                        color='red', linestyle=':', alpha=0.7, 
                        label=f'Best Similarity: {result["similarities"]["fingerprint_method1"]:.4f}')
            
            ax10.set_xlabel('Position in Song (windows)')
            ax10.set_ylabel('Similarity Score')
            ax10.set_title('Similarity Across Song (Sliding Window Analysis)')
            ax10.legend()
            ax10.grid(True, alpha=0.3)
        
        plt.show()
    
    def plot_feature_distributions(self):
        """Plot distributions of various features"""
        fig, axes = plt.subplots(3, 3, figsize=(18, 15))
        fig.suptitle('Feature Distributions Across All Songs', fontsize=16, fontweight='bold')
        
        # Collect data for all songs
        all_data = {
            'duration': [],
            'avg_spectral_centroid': [],
            'avg_spectral_bandwidth': [],
            'total_energy': [],
            'tempo_estimate': [],
            'freq_range_low': [],
            'freq_range_high': [],
            'rhythmic_regularity': [],
            'composite_similarity': []
        }
        
        for song_data in self.song_data:
            all_data['duration'].append(song_data['duration'])
            all_data['avg_spectral_centroid'].append(np.mean(song_data['spectral_centroid']))
            all_data['avg_spectral_bandwidth'].append(np.mean(song_data['spectral_bandwidth']))
            all_data['total_energy'].append(np.sum(song_data['energy_distribution']))
            all_data['tempo_estimate'].append(song_data['tempo_features']['tempo_estimate'])
            all_data['freq_range_low'].append(song_data['frequency_range'][0])
            all_data['freq_range_high'].append(song_data['frequency_range'][1])
            all_data['rhythmic_regularity'].append(song_data['tempo_features']['rhythmic_regularity'])
        
        for result in self.comparison_results:
            all_data['composite_similarity'].append(result['composite_similarity'])
        
        # Plot distributions
        features = list(all_data.keys())
        for i, feature in enumerate(features):
            row, col = i // 3, i % 3
            ax = axes[row, col]
            
            # Histogram
            values = all_data[feature]
            if values:  # Check if list is not empty
                ax.hist(values, bins=min(20, len(set(values))), alpha=0.7, color='skyblue', edgecolor='black')
                
                # Mark snippet value if applicable
                snippet_value = None
                if feature == 'duration':
                    snippet_value = self.snippet_data['duration']
                elif feature == 'avg_spectral_centroid':
                    snippet_value = np.mean(self.snippet_data['spectral_centroid'])
                elif feature == 'avg_spectral_bandwidth':
                    snippet_value = np.mean(self.snippet_data['spectral_bandwidth'])
                elif feature == 'total_energy':
                    snippet_value = np.sum(self.snippet_data['energy_distribution'])
                elif feature == 'tempo_estimate':
                    snippet_value = self.snippet_data['tempo_features']['tempo_estimate']
                elif feature == 'rhythmic_regularity':
                    snippet_value = self.snippet_data['tempo_features']['rhythmic_regularity']
                
                if snippet_value is not None:
                    ax.axvline(x=snippet_value, color='red', linestyle='--', linewidth=2, 
                              label=f'Snippet: {snippet_value:.2f}')
                    ax.legend()
                
                ax.set_xlabel(feature.replace('_', ' ').title())
                ax.set_ylabel('Count')
                ax.set_title(f'{feature.replace("_", " ").title()} Distribution')
                ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_spectral_analysis(self):
        """Plot spectral analysis comparisons"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Spectral Analysis Comparison', fontsize=16, fontweight='bold')
        
        # Get top 3 matches for detailed spectral analysis
        top_matches = self.comparison_results[:3]
        
        for i, result in enumerate(top_matches):
            song_data = next((s for s in self.song_data if s['name'] == result['song_name']), None)
            if not song_data:
                continue
            
            # Average spectrogram comparison
            ax1 = axes[0, i]
            
            snippet_avg_spectrum = np.mean(self.snippet_data['spectrogram'], axis=1)
            song_avg_spectrum = np.mean(song_data['spectrogram'], axis=1)
            
            # Limit to reasonable frequency range for visibility
            freq_limit = min(len(snippet_avg_spectrum), len(song_avg_spectrum), 10000)
            
            ax1.plot(self.snippet_data['frequencies'][:freq_limit], 
                    snippet_avg_spectrum[:freq_limit], 
                    'b-', label='Snippet', alpha=0.8, linewidth=2)
            ax1.plot(song_data['frequencies'][:freq_limit], 
                    song_avg_spectrum[:freq_limit], 
                    'r-', label='Song', alpha=0.8, linewidth=1)
            
            ax1.set_xlabel('Frequency [Hz]')
            ax1.set_ylabel('Average Power')
            ax1.set_title(f'#{i+1}: {result["song_name"][:20]}\nSpectral Profile')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            ax1.set_xlim(0, 8000)  # Focus on audible range
            
            # Spectral features over time
            ax2 = axes[1, i]
            
            ax2.plot(self.snippet_data['spectral_centroid'], 'b-', 
                    label='Snippet Centroid', linewidth=2, alpha=0.8)
            ax2.plot(self.snippet_data['spectral_bandwidth'], 'g-', 
                    label='Snippet Bandwidth', linewidth=2, alpha=0.8)
            
            # Show corresponding section from song
            best_pos = result.get('match_positions', {}).get('fingerprint_method1', 0)
            section_end = min(best_pos + len(self.snippet_data['spectral_centroid']), 
                            len(song_data['spectral_centroid']))
            
            if best_pos < len(song_data['spectral_centroid']):
                song_centroid_section = song_data['spectral_centroid'][best_pos:section_end]
                song_bandwidth_section = song_data['spectral_bandwidth'][best_pos:section_end]
                
                ax2.plot(song_centroid_section, 'r--', 
                        label='Song Centroid', linewidth=2, alpha=0.8)
                ax2.plot(song_bandwidth_section, 'm--', 
                        label='Song Bandwidth', linewidth=2, alpha=0.8)
            
            ax2.set_xlabel('Time Window')
            ax2.set_ylabel('Frequency [Hz]')
            ax2.set_title(f'Spectral Features Over Time\nSimilarity: {result["composite_similarity"]:.4f}')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_similarity_heatmap(self):
        """Plot similarity heatmap for all comparison metrics"""
        # Prepare data for heatmap
        songs = [r['song_name'] for r in self.comparison_results]
        metrics = ['fingerprint_method1', 'fingerprint_method2', 'spectral_centroid', 
                  'spectral_bandwidth', 'energy_distribution', 'spectrogram_overall', 
                  'harmonic_content', 'tempo']
        
        # Create similarity matrix
        similarity_matrix = []
        for result in self.comparison_results:
            row = []
            for metric in metrics:
                value = result['similarities'].get(metric, 0)
                if np.isnan(value):
                    value = 0
                row.append(value)
            similarity_matrix.append(row)
        
        similarity_matrix = np.array(similarity_matrix)
        
        # Create heatmap
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 12))
        
        # Full heatmap
        im1 = ax1.imshow(similarity_matrix, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)
        ax1.set_xticks(range(len(metrics)))
        ax1.set_xticklabels([m.replace('_', '\n').title() for m in metrics], rotation=45, ha='right')
        ax1.set_yticks(range(len(songs)))
        ax1.set_yticklabels([s[:20] + '...' if len(s) > 20 else s for s in songs], fontsize=8)
        ax1.set_title('Similarity Heatmap - All Songs vs All Metrics')
        
        # Add colorbar
        cbar1 = plt.colorbar(im1, ax=ax1)
        cbar1.set_label('Similarity Score')
        
        # Add text annotations for values
        for i in range(len(songs)):
            for j in range(len(metrics)):
                text = ax1.text(j, i, f'{similarity_matrix[i, j]:.2f}',
                               ha="center", va="center", color="black" if similarity_matrix[i, j] < 0.5 else "white",
                               fontsize=6)
        
        # Top 10 heatmap (more readable)
        top_10_matrix = similarity_matrix[:10]
        top_10_songs = songs[:10]
        
        im2 = ax2.imshow(top_10_matrix, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)
        ax2.set_xticks(range(len(metrics)))
        ax2.set_xticklabels([m.replace('_', '\n').title() for m in metrics], rotation=45, ha='right')
        ax2.set_yticks(range(len(top_10_songs)))
        ax2.set_yticklabels([s[:25] + '...' if len(s) > 25 else s for s in top_10_songs], fontsize=10)
        ax2.set_title('Similarity Heatmap - Top 10 Matches')
        
        # Add colorbar
        cbar2 = plt.colorbar(im2, ax=ax2)
        cbar2.set_label('Similarity Score')
        
        # Add text annotations for values
        for i in range(len(top_10_songs)):
            for j in range(len(metrics)):
                text = ax2.text(j, i, f'{top_10_matrix[i, j]:.2f}',
                               ha="center", va="center", color="black" if top_10_matrix[i, j] < 0.5 else "white",
                               fontsize=8)
        
        plt.tight_layout()
        plt.show()

def run_comprehensive_analysis():
    """Main function to run comprehensive analysis"""
    # Check for snippet files
    snippet_dir = "./music/snippet"
    if not os.path.exists(snippet_dir):
        print("❌ Snippet directory not found!")
        return
    
    snippets = [f for f in os.listdir(snippet_dir) if f.endswith('.wav')]
    if not snippets:
        print("❌ No snippet files found!")
        return
    
    print(f"Available snippets: {snippets}")
    
    # For now, use the first snippet (you can modify this to select specific ones)
    snippet_path = os.path.join(snippet_dir, snippets[0])
    
    # Create analyzer
    analyzer = AudioAnalyzer(snippet_path)
    
    # Run analysis
    if analyzer.run_analysis():
        # Display results
        analyzer.display_results(top_n=10)
        
        # Create visualizations
        analyzer.create_comprehensive_visualizations(top_n=3)
        
        print(f"\n🎉 Comprehensive analysis complete!")
        print(f"Generated extensive visual comparisons for snippet: {snippets[0]}")
    else:
        print("❌ Analysis failed!")

if __name__ == "__main__":
    run_comprehensive_analysis()
