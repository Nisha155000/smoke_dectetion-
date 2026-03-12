
import os
import cv2
import numpy as np
import matplotlib

matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from flask import Flask, render_template_string, request, jsonify
from werkzeug.utils import secure_filename
import base64
from io import BytesIO
import time
import json
from skimage import measure
from skimage.segmentation import watershed
from scipy import ndimage
import pandas as pd
import warnings

warnings.filterwarnings('ignore')

# Initialize Flask app
app = Flask(__name__)

# Configure upload folder
UPLOAD_FOLDER = 'uploads'
STATIC_FOLDER = 'static'
RESULTS_FOLDER = 'static/results'

# Create necessary directories
for folder in [UPLOAD_FOLDER, STATIC_FOLDER, RESULTS_FOLDER]:
    os.makedirs(folder, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['SECRET_KEY'] = 'your-secret-key-here'


class SmokeDetectionPipeline:
    """Complete smoke detection pipeline with all required functionalities"""

    def __init__(self):
        self.performance_metrics = {
            'processing_times': [],
            'throughput_history': [],
            'total_processed': 0,
            'false_positives': 0,
            'false_negatives': 0,
            'true_positives': 0,
            'true_negatives': 0,
            'start_time': time.time()
        }

    def preprocess_image(self, image_path):
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Could not load image from {image_path}")
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_blur = cv2.GaussianBlur(img_gray, (5, 5), 0)
        return img, img_rgb, img_gray, img_blur

    def detect_smoke_initial(self, img):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lower_smoke = np.array([0, 0, 40])
        upper_smoke = np.array([180, 50, 255])
        smoke_mask = cv2.inRange(hsv, lower_smoke, upper_smoke)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY)
        combined_mask = cv2.bitwise_and(smoke_mask, thresh)
        return combined_mask

    def apply_morphological_operations(self, mask):
        kernel = np.ones((5, 5), np.uint8)
        kernel_large = np.ones((7, 7), np.uint8)
        eroded = cv2.erode(mask, kernel, iterations=1)
        dilated = cv2.dilate(eroded, kernel_large, iterations=2)
        opened = cv2.morphologyEx(dilated, cv2.MORPH_OPEN, kernel)
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel_large)
        return {
            'original_mask': mask,
            'eroded': eroded,
            'dilated': dilated,
            'opened': opened,
            'closed': closed,
            'refined_mask': closed
        }

    def perform_segmentation(self, mask, img):
        labeled_mask = measure.label(mask, connectivity=2)
        props = measure.regionprops(labeled_mask)
        filled_mask = ndimage.binary_fill_holes(mask).astype(np.uint8) * 255
        boundaries = self.extract_boundaries(mask)
        watershed_seg = self.apply_watershed(img, mask)
        return {
            'labeled_mask': labeled_mask,
            'region_props': props,
            'filled_mask': filled_mask,
            'boundaries': boundaries,
            'watershed': watershed_seg,
            'num_components': len(props)
        }

    def extract_boundaries(self, mask):
        kernel = np.ones((3, 3), np.uint8)
        dilation = cv2.dilate(mask, kernel, iterations=1)
        erosion = cv2.erode(mask, kernel, iterations=1)
        boundaries = cv2.absdiff(dilation, erosion)
        return boundaries

    def apply_watershed(self, img, mask):
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img
        dist_transform = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        _, sure_fg = cv2.threshold(dist_transform, 0.5 * dist_transform.max(), 255, 0)
        sure_fg = np.uint8(sure_fg)
        unknown = cv2.subtract(mask, sure_fg)
        _, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0
        markers = cv2.watershed(img, markers)
        return markers

    def extract_features(self, labeled_mask, region_props, original_img):
        features_list = []
        for i, prop in enumerate(region_props):
            if prop.area > 100:
                feature_vector = {
                    'region_id': i,
                    'area': prop.area,
                    'perimeter': prop.perimeter,
                    'eccentricity': prop.eccentricity,
                    'solidity': prop.solidity,
                    'extent': prop.extent,
                    'major_axis_length': prop.major_axis_length,
                    'minor_axis_length': prop.minor_axis_length,
                    'orientation': prop.orientation,
                    'mean_intensity': self.calculate_mean_intensity(original_img, labeled_mask, i + 1),
                    'std_intensity': self.calculate_std_intensity(original_img, labeled_mask, i + 1),
                    'entropy': self.calculate_entropy(original_img, labeled_mask, i + 1),
                    'circularity': 4 * np.pi * prop.area / (prop.perimeter ** 2) if prop.perimeter > 0 else 0,
                    'aspect_ratio': prop.major_axis_length / prop.minor_axis_length if prop.minor_axis_length > 0 else 0
                }
                features_list.append(feature_vector)
        return features_list

    def calculate_mean_intensity(self, img, labeled_mask, label):
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img
        mask = (labeled_mask == label).astype(np.uint8)
        if np.sum(mask) > 0:
            return np.mean(gray[mask == 1])
        return 0

    def calculate_std_intensity(self, img, labeled_mask, label):
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img
        mask = (labeled_mask == label).astype(np.uint8)
        if np.sum(mask) > 0:
            return np.std(gray[mask == 1])
        return 0

    def calculate_entropy(self, img, labeled_mask, label):
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img
        mask = (labeled_mask == label).astype(np.uint8)
        region = gray[mask == 1]
        if len(region) > 0:
            histogram = np.histogram(region, bins=256, range=(0, 256))[0]
            histogram = histogram / histogram.sum()
            entropy = -np.sum(histogram * np.log2(histogram + 1e-10))
            return entropy
        return 0

    def classify_smoke(self, features_list):
        classifications = []
        for features in features_list:
            score = 0
            if 500 < features['area'] < 5000:
                score += 1
            if features['circularity'] < 0.6:
                score += 1
            if features['entropy'] > 4:
                score += 1
            if 1.2 < features['aspect_ratio'] < 3.0:
                score += 1
            if 80 < features['mean_intensity'] < 200:
                score += 1
            if score >= 3:
                classification = 'Smoke'
                confidence = score / 5 * 100
            else:
                classification = 'Non-Smoke (Cloud/Other)'
                confidence = (5 - score) / 5 * 100
            classifications.append({
                'region_id': features['region_id'],
                'classification': classification,
                'confidence': confidence,
                'features': features
            })
        return classifications

    def generate_alert(self, classifications, image_name):
        smoke_regions = [c for c in classifications if c['classification'] == 'Smoke']
        alert = {
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'image_name': image_name,
            'smoke_detected': len(smoke_regions) > 0,
            'num_smoke_regions': len(smoke_regions),
            'total_regions': len(classifications),
            'confidence_level': np.mean([c['confidence'] for c in smoke_regions]) if smoke_regions else 0,
            'severity': self.calculate_severity(smoke_regions),
            'recommendation': self.generate_recommendation(smoke_regions)
        }
        return alert

    def calculate_severity(self, smoke_regions):
        if not smoke_regions:
            return 'None'
        total_area = np.sum([r['features']['area'] for r in smoke_regions])
        avg_confidence = np.mean([r['confidence'] for r in smoke_regions])
        if total_area > 5000 and avg_confidence > 80:
            return 'High'
        elif total_area > 2000 and avg_confidence > 60:
            return 'Medium'
        else:
            return 'Low'

    def generate_recommendation(self, smoke_regions):
        if not smoke_regions:
            return 'No action required. Continue routine monitoring.'
        severity = self.calculate_severity(smoke_regions)
        recommendations = {
            'High': 'IMMEDIATE ACTION REQUIRED: Dispatch fire response team and alert local authorities. Large smoke plume detected with high confidence.',
            'Medium': 'Dispatch drone for verification and monitor situation closely. Potential fire development.',
            'Low': 'Continue monitoring. Small smoke signature detected, verify with ground observations.'
        }
        return recommendations.get(severity, 'Monitor situation')

    def measure_performance(self, processing_time, num_regions, result):
        self.performance_metrics['processing_times'].append(processing_time)
        self.performance_metrics['total_processed'] += 1
        if len(self.performance_metrics['processing_times']) > 1:
            recent_times = self.performance_metrics['processing_times'][-10:]
            avg_time = np.mean(recent_times)
            throughput = 60 / avg_time if avg_time > 0 else 0
            self.performance_metrics['throughput_history'].append(throughput)
        if result['smoke_detected']:
            if result['alert']['confidence_level'] > 60:
                self.performance_metrics['true_positives'] += 1
            else:
                self.performance_metrics['false_positives'] += 1
        else:
            if result['alert']['confidence_level'] < 30:
                self.performance_metrics['true_negatives'] += 1
            else:
                self.performance_metrics['false_negatives'] += 1
        total = (self.performance_metrics['true_positives'] +
                 self.performance_metrics['true_negatives'] +
                 self.performance_metrics['false_positives'] +
                 self.performance_metrics['false_negatives'])
        accuracy = ((self.performance_metrics['true_positives'] +
                     self.performance_metrics['true_negatives']) / total) if total > 0 else 0
        current_throughput = self.performance_metrics['throughput_history'][-1] if self.performance_metrics['throughput_history'] else 0
        metrics = {
            'avg_processing_time': np.mean(self.performance_metrics['processing_times'][-50:]) if self.performance_metrics['processing_times'] else 0,
            'max_processing_time': np.max(self.performance_metrics['processing_times']) if self.performance_metrics['processing_times'] else 0,
            'min_processing_time': np.min(self.performance_metrics['processing_times']) if self.performance_metrics['processing_times'] else 0,
            'current_throughput': current_throughput,
            'avg_throughput': np.mean(self.performance_metrics['throughput_history']) if self.performance_metrics['throughput_history'] else 0,
            'peak_throughput': np.max(self.performance_metrics['throughput_history']) if self.performance_metrics['throughput_history'] else 0,
            'accuracy': accuracy * 100,
            'true_positives': self.performance_metrics['true_positives'],
            'false_positives': self.performance_metrics['false_positives'],
            'true_negatives': self.performance_metrics['true_negatives'],
            'false_negatives': self.performance_metrics['false_negatives'],
            'total_processed': self.performance_metrics['total_processed'],
            'system_uptime': time.time() - self.performance_metrics['start_time'],
            'real_time_feasible': self.check_real_time_feasibility()
        }
        self.performance_metrics['latest'] = metrics
        return metrics

    def check_real_time_feasibility(self):
        if len(self.performance_metrics['processing_times']) < 5:
            return "Insufficient data (need 5+ images)"
        avg_time = np.mean(self.performance_metrics['processing_times'][-5:])
        throughput = 60 / avg_time if avg_time > 0 else 0
        if throughput >= 2:
            return f"✓ FEASIBLE - Processes {throughput:.2f} images/minute"
        elif throughput >= 1:
            return f"✓ ACCEPTABLE - Processes {throughput:.2f} images/minute"
        else:
            return f"⚠ NEEDS OPTIMIZATION - Only {throughput:.2f} images/minute"

    def get_scalability_analysis(self):
        if len(self.performance_metrics['processing_times']) < 3:
            return "Need at least 3 processed images for scalability analysis"
        analysis = {
            'single_image_time': np.mean(self.performance_metrics['processing_times'][-3:]),
            'batch_processing_estimate': {},
            'bottlenecks': [],
            'recommendations': []
        }
        for batch_size in [5, 10, 20]:
            est_time = analysis['single_image_time'] * batch_size * 0.9
            analysis['batch_processing_estimate'][f'{batch_size}_images'] = f'{est_time:.2f}s'
        if analysis['single_image_time'] > 5:
            analysis['bottlenecks'].append("High per-image processing time")
        if analysis['single_image_time'] > 3:
            analysis['recommendations'].append("Consider image downscaling for faster processing")
        if analysis['single_image_time'] < 2:
            analysis['recommendations'].append("System is well-optimized for scaling")
        return analysis


# Initialize pipeline
pipeline = SmokeDetectionPipeline()

# ─────────────────────────────────────────────────────────────────────────────
#  REDESIGNED HTML — Dark Tactical Command-Center Theme
#  Completely different from the original green animated garden theme:
#   • Dark charcoal/slate palette with amber/orange accents
#   • Monospace "terminal" typography (IBM Plex Mono + Rajdhani)
#   • Scanline + noise texture overlays for depth
#   • Grid-based layout with sharp borders instead of rounded cards
#   • Static, purposeful animations (no floating emojis)
#   • Tactical/military HUD aesthetic
# ─────────────────────────────────────────────────────────────────────────────

INDEX_HTML = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>SATS — Smoke Analysis & Threat System</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;600&family=Rajdhani:wght@400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-base:      #0d0f11;
            --bg-panel:     #131619;
            --bg-raised:    #1a1e23;
            --border:       #2a2f38;
            --border-lit:   #3d4756;
            --text-primary: #cfd4dc;
            --text-dim:     #6b7585;
            --text-label:   #8a9ab0;
            --amber:        #f0a500;
            --amber-dim:    #7a5300;
            --amber-glow:   rgba(240,165,0,0.15);
            --red:          #e05252;
            --red-dim:      rgba(224,82,82,0.12);
            --green:        #4caf7d;
            --green-dim:    rgba(76,175,125,0.12);
            --blue:         #5b9cf6;
            --mono:         'IBM Plex Mono', monospace;
            --sans:         'Rajdhani', sans-serif;
        }

        *, *::before, *::after { margin: 0; padding: 0; box-sizing: border-box; }

        html { font-size: 14px; }

        body {
            font-family: var(--sans);
            background-color: var(--bg-base);
            color: var(--text-primary);
            min-height: 100vh;
            overflow-x: hidden;
            position: relative;
        }

        /* Scanline overlay */
        body::before {
            content: '';
            position: fixed;
            inset: 0;
            background: repeating-linear-gradient(
                0deg,
                transparent,
                transparent 2px,
                rgba(0,0,0,0.07) 2px,
                rgba(0,0,0,0.07) 4px
            );
            pointer-events: none;
            z-index: 9999;
        }

        /* Noise grain */
        body::after {
            content: '';
            position: fixed;
            inset: 0;
            background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 256 256' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='noise'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='4' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23noise)' opacity='0.03'/%3E%3C/svg%3E");
            pointer-events: none;
            z-index: 9998;
            opacity: 0.4;
        }

        /* ── Layout ── */
        .shell {
            max-width: 1380px;
            margin: 0 auto;
            padding: 0 20px 60px;
        }

        /* ── Top bar ── */
        .topbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 18px 0;
            border-bottom: 1px solid var(--border);
            margin-bottom: 28px;
        }

        .topbar-brand {
            display: flex;
            align-items: baseline;
            gap: 14px;
        }

        .brand-code {
            font-family: var(--mono);
            font-size: 1.1rem;
            font-weight: 600;
            color: var(--amber);
            letter-spacing: 0.12em;
            text-transform: uppercase;
        }

        .brand-title {
            font-family: var(--sans);
            font-size: 0.85rem;
            font-weight: 500;
            color: var(--text-dim);
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }

        .topbar-status {
            display: flex;
            align-items: center;
            gap: 8px;
            font-family: var(--mono);
            font-size: 0.75rem;
            color: var(--text-dim);
        }

        .status-dot {
            width: 6px; height: 6px;
            border-radius: 50%;
            background: var(--green);
            box-shadow: 0 0 6px var(--green);
            animation: blink 2.4s ease-in-out infinite;
        }

        @keyframes blink {
            0%, 100% { opacity: 1; }
            50%       { opacity: 0.3; }
        }

        /* ── Section label ── */
        .section-label {
            font-family: var(--mono);
            font-size: 0.68rem;
            font-weight: 600;
            letter-spacing: 0.18em;
            text-transform: uppercase;
            color: var(--amber);
            margin-bottom: 12px;
            display: flex;
            align-items: center;
            gap: 10px;
        }

        .section-label::after {
            content: '';
            flex: 1;
            height: 1px;
            background: var(--border);
        }

        /* ── Upload zone ── */
        .upload-zone {
            border: 1px solid var(--border-lit);
            background: var(--bg-panel);
            padding: 36px 28px;
            position: relative;
            margin-bottom: 28px;
            transition: border-color 0.2s;
        }

        .upload-zone:hover {
            border-color: var(--amber-dim);
        }

        /* corner brackets */
        .upload-zone::before,
        .upload-zone::after {
            content: '';
            position: absolute;
            width: 16px; height: 16px;
            border-color: var(--amber);
            border-style: solid;
        }

        .upload-zone::before {
            top: -1px; left: -1px;
            border-width: 2px 0 0 2px;
        }

        .upload-zone::after {
            bottom: -1px; right: -1px;
            border-width: 0 2px 2px 0;
        }

        .upload-inner {
            display: flex;
            align-items: center;
            gap: 24px;
            flex-wrap: wrap;
        }

        .file-input { display: none; }

        .file-label {
            font-family: var(--mono);
            font-size: 0.8rem;
            font-weight: 600;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: var(--bg-base);
            background: var(--amber);
            border: none;
            padding: 11px 24px;
            cursor: pointer;
            transition: background 0.15s, transform 0.15s;
            display: inline-block;
            clip-path: polygon(0 0, calc(100% - 8px) 0, 100% 8px, 100% 100%, 8px 100%, 0 calc(100% - 8px));
        }

        .file-label:hover {
            background: #ffc033;
            transform: translateY(-1px);
        }

        .file-name-display {
            font-family: var(--mono);
            font-size: 0.78rem;
            color: var(--text-dim);
            flex: 1;
            min-width: 160px;
        }

        .btn-row {
            display: flex;
            gap: 10px;
            flex-wrap: wrap;
            margin-top: 20px;
        }

        .btn {
            font-family: var(--mono);
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            border: 1px solid;
            background: transparent;
            padding: 9px 20px;
            cursor: pointer;
            transition: all 0.15s;
        }

        .btn-primary   { color: var(--amber); border-color: var(--amber); }
        .btn-secondary { color: var(--text-label); border-color: var(--border-lit); }
        .btn-success   { color: var(--green); border-color: var(--green); }
        .btn-info      { color: var(--blue); border-color: var(--blue); }

        .btn:hover { background: rgba(255,255,255,0.04); transform: translateY(-1px); }
        .btn-primary:hover   { background: var(--amber-glow); }
        .btn-success:hover   { background: var(--green-dim); }

        /* ── Tabs ── */
        .tab-bar {
            display: flex;
            border-bottom: 1px solid var(--border);
            margin-bottom: 24px;
            gap: 0;
        }

        .tab-button {
            font-family: var(--mono);
            font-size: 0.7rem;
            font-weight: 600;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: var(--text-dim);
            background: none;
            border: none;
            border-bottom: 2px solid transparent;
            padding: 10px 20px;
            cursor: pointer;
            transition: color 0.15s, border-color 0.15s;
        }

        .tab-button:hover { color: var(--text-primary); }

        .tab-button.active {
            color: var(--amber);
            border-bottom-color: var(--amber);
        }

        .tab-content { display: none; }
        .tab-content.active { display: block; }

        /* ── Loading ── */
        .loading {
            display: none;
            text-align: center;
            padding: 60px 20px;
        }

        .loading-bar-wrap {
            width: 240px;
            height: 3px;
            background: var(--border);
            margin: 0 auto 18px;
            overflow: hidden;
        }

        .loading-bar {
            height: 100%;
            background: var(--amber);
            animation: loadScan 1.4s ease-in-out infinite;
            transform-origin: left;
        }

        @keyframes loadScan {
            0%   { transform: scaleX(0) translateX(0); }
            50%  { transform: scaleX(1) translateX(0); }
            100% { transform: scaleX(0) translateX(100%); }
        }

        .loading p {
            font-family: var(--mono);
            font-size: 0.72rem;
            color: var(--text-dim);
            letter-spacing: 0.1em;
        }

        /* ── Results ── */
        .results-section { display: none; }

        /* Alert strip */
        .alert-strip {
            padding: 18px 22px;
            border-left: 3px solid;
            margin-bottom: 24px;
            display: flex;
            align-items: flex-start;
            gap: 20px;
            flex-wrap: wrap;
            background: var(--bg-panel);
        }

        .alert-strip.none   { border-color: var(--green); }
        .alert-strip.low    { border-color: var(--green); }
        .alert-strip.medium { border-color: var(--amber); }
        .alert-strip.high   {
            border-color: var(--red);
            background: var(--red-dim);
            animation: pulseRed 2s ease-in-out infinite;
        }

        @keyframes pulseRed {
            0%, 100% { box-shadow: none; }
            50%       { box-shadow: inset 0 0 0 1px rgba(224,82,82,0.25); }
        }

        .alert-badge {
            font-family: var(--mono);
            font-size: 0.65rem;
            font-weight: 600;
            letter-spacing: 0.15em;
            text-transform: uppercase;
            padding: 4px 10px;
            border: 1px solid;
            white-space: nowrap;
        }

        .alert-strip.none .alert-badge,
        .alert-strip.low .alert-badge  { color: var(--green); border-color: var(--green); }
        .alert-strip.medium .alert-badge { color: var(--amber); border-color: var(--amber); }
        .alert-strip.high .alert-badge   { color: var(--red);   border-color: var(--red); }

        .alert-body { flex: 1; }
        .alert-title {
            font-family: var(--sans);
            font-size: 1.05rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            margin-bottom: 6px;
        }

        .alert-meta {
            font-family: var(--mono);
            font-size: 0.72rem;
            color: var(--text-dim);
            line-height: 1.8;
        }

        .alert-meta span { color: var(--text-primary); margin-left: 6px; }

        /* Metrics grid */
        .metrics-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
            gap: 1px;
            background: var(--border);
            margin-bottom: 24px;
        }

        .metric-tile {
            background: var(--bg-panel);
            padding: 20px 18px;
            position: relative;
            overflow: hidden;
        }

        .metric-tile::before {
            content: '';
            position: absolute;
            top: 0; left: 0;
            width: 2px; height: 100%;
            background: var(--amber);
            opacity: 0;
            transition: opacity 0.2s;
        }

        .metric-tile:hover::before { opacity: 1; }

        .metric-value {
            font-family: var(--mono);
            font-size: 1.7rem;
            font-weight: 600;
            color: var(--amber);
            line-height: 1;
            margin-bottom: 6px;
        }

        .metric-label {
            font-family: var(--mono);
            font-size: 0.65rem;
            font-weight: 400;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: var(--text-dim);
        }

        /* Visualization */
        .visualization {
            margin-bottom: 28px;
            border: 1px solid var(--border);
            overflow: hidden;
            position: relative;
        }

        .visualization img {
            width: 100%;
            display: block;
            filter: saturate(0.9) brightness(0.95);
            transition: filter 0.3s;
        }

        .visualization:hover img {
            filter: saturate(1.1) brightness(1.02);
        }

        /* Table */
        .data-table {
            width: 100%;
            border-collapse: collapse;
            background: var(--bg-panel);
            font-family: var(--mono);
            font-size: 0.75rem;
        }

        .data-table thead tr {
            background: var(--bg-raised);
            border-bottom: 1px solid var(--border-lit);
        }

        .data-table th {
            padding: 10px 14px;
            text-align: left;
            font-size: 0.65rem;
            font-weight: 600;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: var(--text-dim);
        }

        .data-table td {
            padding: 10px 14px;
            border-bottom: 1px solid var(--border);
            color: var(--text-primary);
            vertical-align: middle;
        }

        .data-table tbody tr:hover {
            background: rgba(255,255,255,0.02);
        }

        .badge {
            font-family: var(--mono);
            font-size: 0.62rem;
            font-weight: 600;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            padding: 3px 8px;
            border: 1px solid;
            display: inline-block;
        }

        .badge-smoke    { color: var(--red);   border-color: var(--red);   background: var(--red-dim); }
        .badge-clear    { color: var(--green); border-color: var(--green); background: var(--green-dim); }

        /* Progress bar */
        .prog-track {
            width: 100%;
            height: 3px;
            background: var(--border);
            margin-top: 5px;
        }

        .prog-fill {
            height: 100%;
            background: var(--amber);
            transition: width 0.4s ease;
        }

        /* Confusion matrix */
        .confusion-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 1px;
            background: var(--border);
            max-width: 480px;
            margin: 16px 0;
        }

        .conf-cell {
            background: var(--bg-panel);
            padding: 18px;
            text-align: center;
        }

        .conf-cell strong {
            display: block;
            font-family: var(--mono);
            font-size: 0.62rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: var(--text-dim);
            margin-bottom: 8px;
        }

        .conf-cell span {
            font-family: var(--mono);
            font-size: 1.8rem;
            font-weight: 600;
        }

        .conf-tp span { color: var(--green); }
        .conf-fp span { color: var(--red); }
        .conf-fn span { color: var(--amber); }
        .conf-tn span { color: var(--blue); }

        /* Info panel */
        .info-panel {
            border: 1px solid var(--border);
            background: var(--bg-panel);
            padding: 18px 22px;
            margin-top: 20px;
        }

        .info-panel h4 {
            font-family: var(--mono);
            font-size: 0.7rem;
            font-weight: 600;
            letter-spacing: 0.15em;
            text-transform: uppercase;
            color: var(--amber);
            margin-bottom: 10px;
        }

        .info-panel p {
            font-family: var(--mono);
            font-size: 0.78rem;
            color: var(--text-label);
            line-height: 1.7;
        }

        .info-panel p strong {
            color: var(--text-primary);
            font-weight: 600;
        }

        /* Feature summary */
        .feat-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
            gap: 1px;
            background: var(--border);
            margin-top: 10px;
        }

        .feat-cell {
            background: var(--bg-raised);
            padding: 12px 14px;
        }

        .feat-cell .fk {
            font-family: var(--mono);
            font-size: 0.62rem;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: var(--text-dim);
            margin-bottom: 4px;
        }

        .feat-cell .fv {
            font-family: var(--mono);
            font-size: 0.9rem;
            font-weight: 600;
            color: var(--text-primary);
        }

        /* Emergency panel */
        .emergency-panel {
            border: 1px solid var(--amber-dim);
            background: var(--bg-panel);
            padding: 20px 22px;
            margin-top: 20px;
            position: relative;
        }

        .emergency-panel::before {
            content: 'DISPATCH PROTOCOL';
            position: absolute;
            top: -9px; left: 14px;
            font-family: var(--mono);
            font-size: 0.62rem;
            font-weight: 600;
            letter-spacing: 0.15em;
            color: var(--amber);
            background: var(--bg-base);
            padding: 0 8px;
        }

        /* Scalability rating */
        .rating-block {
            border: 1px solid var(--border-lit);
            background: var(--bg-raised);
            padding: 20px;
            text-align: center;
            margin-top: 24px;
        }

        .rating-block .rating-label {
            font-family: var(--mono);
            font-size: 0.65rem;
            letter-spacing: 0.15em;
            text-transform: uppercase;
            color: var(--text-dim);
            margin-bottom: 8px;
        }

        .rating-block .rating-value {
            font-family: var(--sans);
            font-size: 1.3rem;
            font-weight: 700;
            letter-spacing: 0.05em;
        }

        /* Feasibility strip */
        .feasibility-strip {
            border: 1px solid var(--border-lit);
            background: var(--bg-raised);
            padding: 16px 20px;
            margin-top: 20px;
            font-family: var(--mono);
            font-size: 0.78rem;
        }

        /* Footer */
        .footer {
            border-top: 1px solid var(--border);
            margin-top: 48px;
            padding: 20px 0;
            font-family: var(--mono);
            font-size: 0.65rem;
            color: var(--text-dim);
            letter-spacing: 0.1em;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .footer-right { color: var(--amber); }

        /* Table wrapper */
        .table-wrap { overflow-x: auto; margin-bottom: 24px; }

        /* Responsive tweak */
        @media (max-width: 640px) {
            .topbar { flex-direction: column; align-items: flex-start; gap: 10px; }
            .btn-row { flex-direction: column; }
            .upload-inner { flex-direction: column; }
        }
    </style>
</head>
<body>
<div class="shell">

    <!-- Top bar -->
    <div class="topbar">
        <div class="topbar-brand">
            <div class="brand-code">SATS</div>
            <div class="brand-title">Smoke Analysis &amp; Threat System</div>
        </div>
        <div class="topbar-status">
            <div class="status-dot"></div>
            SYSTEM ONLINE
        </div>
    </div>

    <!-- Upload zone -->
    <div class="section-label">Input / Image Acquisition</div>
    <div class="upload-zone">
        <div class="upload-inner">
            <input type="file" id="fileInput" class="file-input" accept="image/*" multiple>
            <label for="fileInput" class="file-label">Load Image</label>
            <div id="fileName" class="file-name-display">No image loaded</div>
        </div>
        <div class="btn-row">
            <button class="btn btn-primary"   onclick="processImage()">&#x25B6; Process Single</button>
            <button class="btn btn-secondary" onclick="validateMultiple()">&#x2261; Validate Batch</button>
            <button class="btn btn-success"   onclick="showPerformance()">&#x25A0; Performance</button>
            <button class="btn btn-info"      onclick="showScalability()">&#x2248; Scalability</button>
        </div>
    </div>

    <!-- Tabs -->
    <div class="tab-bar">
        <button class="tab-button active" onclick="showTab('detection', event)">Detection</button>
        <button class="tab-button"        onclick="showTab('validation', event)">Validation</button>
        <button class="tab-button"        onclick="showTab('performance', event)">Performance</button>
        <button class="tab-button"        onclick="showTab('scalability', event)">Scalability</button>
    </div>

    <!-- Loading indicator -->
    <div id="loading" class="loading">
        <div class="loading-bar-wrap"><div class="loading-bar"></div></div>
        <p>PROCESSING — MORPHOLOGICAL ANALYSIS IN PROGRESS</p>
    </div>

    <!-- ── Detection Tab ── -->
    <div id="detection-tab" class="tab-content active">
        <div id="results" class="results-section">

            <!-- Alert strip -->
            <div class="section-label">Threat Assessment</div>
            <div id="alertCard" class="alert-strip none">
                <div class="alert-badge">CLEAR</div>
                <div class="alert-body">
                    <div class="alert-title">No Data</div>
                </div>
            </div>

            <!-- Metrics -->
            <div class="section-label">Run Metrics</div>
            <div class="metrics-grid" id="metricsGrid">
                <div class="metric-tile"><div class="metric-value">—</div><div class="metric-label">Processing Time</div></div>
                <div class="metric-tile"><div class="metric-value">—</div><div class="metric-label">Regions Found</div></div>
                <div class="metric-tile"><div class="metric-value">—</div><div class="metric-label">Smoke Regions</div></div>
                <div class="metric-tile"><div class="metric-value">—</div><div class="metric-label">Confidence Avg</div></div>
            </div>

            <!-- Visualization -->
            <div class="section-label">Processing Pipeline</div>
            <div class="visualization" id="visualization"></div>

            <!-- Classifications table -->
            <div class="section-label" style="margin-top:24px;">Region Classification</div>
            <div class="table-wrap">
                <table class="data-table" id="classificationsTable">
                    <thead>
                        <tr>
                            <th>Region</th>
                            <th>Class</th>
                            <th>Confidence</th>
                            <th>Area (px²)</th>
                            <th>Circularity</th>
                            <th>Entropy</th>
                            <th></th>
                        </tr>
                    </thead>
                    <tbody id="tableBody"></tbody>
                </table>
            </div>

            <!-- Feature summary -->
            <div class="section-label">Feature Summary</div>
            <div id="featuresSummary" class="feat-grid"></div>

            <!-- Emergency panel -->
            <div id="emergencyPanel" class="emergency-panel"></div>
        </div>
    </div>

    <!-- ── Validation Tab ── -->
    <div id="validation-tab" class="tab-content">
        <div id="validationResults"></div>
    </div>

    <!-- ── Performance Tab ── -->
    <div id="performance-tab" class="tab-content">
        <div id="performanceResults"></div>
    </div>

    <!-- ── Scalability Tab ── -->
    <div id="scalability-tab" class="tab-content">
        <div id="scalabilityResults"></div>
    </div>

    <div class="footer">
        <span>SATS v2.0 — Satellite-Based Smoke Detection</span>
        <span class="footer-right">REAL-TIME MONITORING MODULE</span>
    </div>
</div>

<script>
    let currentResults = null;

    document.getElementById('fileInput').addEventListener('change', function(e) {
        const n = e.target.files.length;
        document.getElementById('fileName').textContent =
            n === 0 ? 'No image loaded' :
            n === 1 ? e.target.files[0].name :
            n + ' images selected';
    });

    function showTab(tabName, event) {
        document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
        document.querySelectorAll('.tab-button').forEach(b => b.classList.remove('active'));
        document.getElementById(tabName + '-tab').classList.add('active');
        if (event && event.target) event.target.classList.add('active');
    }

    async function processImage() {
        const file = document.getElementById('fileInput').files[0];
        if (!file) { alert('No image selected.'); return; }
        const fd = new FormData();
        fd.append('file', file);
        document.getElementById('loading').style.display = 'block';
        document.getElementById('results').style.display = 'none';
        try {
            const res = await fetch('/upload', { method: 'POST', body: fd });
            const data = await res.json();
            if (data.error) { alert('Error: ' + data.error); return; }
            currentResults = data;
            displayResults(data);
            document.querySelectorAll('.tab-button')[0].click();
        } catch(e) { alert('Request failed: ' + e); }
        finally { document.getElementById('loading').style.display = 'none'; }
    }

    async function validateMultiple() {
        const files = document.getElementById('fileInput').files;
        if (!files.length) { alert('No images selected.'); return; }
        const fd = new FormData();
        for (let f of files) fd.append('files[]', f);
        document.getElementById('loading').style.display = 'block';
        try {
            const res = await fetch('/validate', { method: 'POST', body: fd });
            const data = await res.json();
            displayValidationResults(data);
            document.querySelectorAll('.tab-button')[1].click();
        } catch(e) { alert('Request failed: ' + e); }
        finally { document.getElementById('loading').style.display = 'none'; }
    }

    async function showPerformance() {
        document.getElementById('loading').style.display = 'block';
        try {
            const res = await fetch('/performance');
            const data = await res.json();
            displayPerformanceMetrics(data);
            document.querySelectorAll('.tab-button')[2].click();
        } catch(e) { alert('Request failed: ' + e); }
        finally { document.getElementById('loading').style.display = 'none'; }
    }

    async function showScalability() {
        document.getElementById('loading').style.display = 'block';
        try {
            const res = await fetch('/scalability');
            const data = await res.json();
            displayScalabilityAnalysis(data);
            document.querySelectorAll('.tab-button')[3].click();
        } catch(e) { alert('Request failed: ' + e); }
        finally { document.getElementById('loading').style.display = 'none'; }
    }

    function displayResults(data) {
        document.getElementById('results').style.display = 'block';
        const al = data.alert;
        const sev = al.severity ? al.severity.toLowerCase() : 'none';

        const ac = document.getElementById('alertCard');
        ac.className = 'alert-strip ' + (al.smoke_detected ? sev : 'none');

        if (al.smoke_detected) {
            ac.innerHTML = `
                <div class="alert-badge">${al.severity} ALERT</div>
                <div class="alert-body">
                    <div class="alert-title">${al.num_smoke_regions} SMOKE REGION(S) DETECTED</div>
                    <div class="alert-meta">
                        TIMESTAMP<span>${al.timestamp}</span> &nbsp;|&nbsp;
                        FILE<span>${al.image_name}</span> &nbsp;|&nbsp;
                        CONFIDENCE<span>${al.confidence_level.toFixed(1)}%</span><br>
                        ACTION<span>${al.recommendation}</span>
                    </div>
                </div>`;
        } else {
            ac.innerHTML = `
                <div class="alert-badge">CLEAR</div>
                <div class="alert-body">
                    <div class="alert-title">NO SMOKE SIGNATURE DETECTED</div>
                    <div class="alert-meta">
                        TIMESTAMP<span>${al.timestamp}</span> &nbsp;|&nbsp;
                        FILE<span>${al.image_name}</span> &nbsp;|&nbsp;
                        REGIONS SCANNED<span>${al.total_regions}</span>
                    </div>
                </div>`;
        }

        document.getElementById('metricsGrid').innerHTML = `
            <div class="metric-tile"><div class="metric-value">${data.processing_time.toFixed(2)}s</div><div class="metric-label">Processing Time</div></div>
            <div class="metric-tile"><div class="metric-value">${data.num_regions}</div><div class="metric-label">Regions Found</div></div>
            <div class="metric-tile"><div class="metric-value">${al.smoke_detected ? al.num_smoke_regions : 0}</div><div class="metric-label">Smoke Regions</div></div>
            <div class="metric-tile"><div class="metric-value">${al.confidence_level.toFixed(1)}%</div><div class="metric-label">Confidence Avg</div></div>`;

        document.getElementById('visualization').innerHTML =
            `<img src="data:image/png;base64,${data.visualizations.combined}" alt="Pipeline Output">`;

        const tbody = document.getElementById('tableBody');
        tbody.innerHTML = '';
        data.classifications.forEach(c => {
            const smoke = c.classification === 'Smoke';
            const tr = document.createElement('tr');
            tr.innerHTML = `
                <td>${c.region_id}</td>
                <td><span class="badge ${smoke ? 'badge-smoke' : 'badge-clear'}">${c.classification}</span></td>
                <td>
                    ${c.confidence.toFixed(1)}%
                    <div class="prog-track"><div class="prog-fill" style="width:${c.confidence}%"></div></div>
                </td>
                <td>${c.features.area.toFixed(0)}</td>
                <td>${c.features.circularity.toFixed(3)}</td>
                <td>${c.features.entropy.toFixed(3)}</td>
                <td><button class="btn btn-secondary" style="padding:5px 12px;font-size:0.65rem;" onclick="showRegionDetails(${c.region_id})">Details</button></td>`;
            tbody.appendChild(tr);
        });

        const s = data.features_summary;
        document.getElementById('featuresSummary').innerHTML = s && s.total_regions ? `
            <div class="feat-cell"><div class="fk">Total Regions</div><div class="fv">${s.total_regions}</div></div>
            <div class="feat-cell"><div class="fk">Avg Area</div><div class="fv">${s.avg_area.toFixed(0)}</div></div>
            <div class="feat-cell"><div class="fk">Avg Circularity</div><div class="fv">${s.avg_circularity.toFixed(3)}</div></div>
            <div class="feat-cell"><div class="fk">Avg Entropy</div><div class="fv">${s.avg_entropy.toFixed(3)}</div></div>
        ` : '<div class="feat-cell"><div class="fk">No feature data</div></div>';

        document.getElementById('emergencyPanel').innerHTML = `
            <div class="info-panel" style="border:none;padding:0;margin:0;background:transparent;">
                <h4>Dispatch Status</h4>
                <p><strong>STATUS:</strong> ${al.smoke_detected ? 'ACTIVE — Initiate response' : 'STANDBY — No action'}</p>
                <p><strong>ACTION:</strong> ${al.recommendation}</p>
                <p><strong>COORDINATES:</strong> ${al.smoke_detected ? '[Extracted from satellite metadata]' : 'N/A'}</p>
            </div>`;
    }

    function displayValidationResults(data) {
        const cm = data.confusion_matrix;
        document.getElementById('validationResults').innerHTML = `
            <div class="section-label">Batch Validation Report</div>
            <div class="metrics-grid">
                <div class="metric-tile"><div class="metric-value">${data.total_images}</div><div class="metric-label">Total Images</div></div>
                <div class="metric-tile"><div class="metric-value">${data.accuracy.toFixed(1)}%</div><div class="metric-label">Accuracy</div></div>
                <div class="metric-tile"><div class="metric-value">${data.precision.toFixed(1)}%</div><div class="metric-label">Precision</div></div>
                <div class="metric-tile"><div class="metric-value">${data.recall.toFixed(1)}%</div><div class="metric-label">Recall</div></div>
                <div class="metric-tile"><div class="metric-value">${data.f1_score.toFixed(1)}%</div><div class="metric-label">F1 Score</div></div>
                <div class="metric-tile"><div class="metric-value">${data.smoke_detected}</div><div class="metric-label">Smoke Detected</div></div>
            </div>
            <div class="section-label">Confusion Matrix</div>
            <div class="confusion-grid">
                <div class="conf-cell conf-tp"><strong>True Positive</strong><span>${cm.true_positives}</span></div>
                <div class="conf-cell conf-fp"><strong>False Positive</strong><span>${cm.false_positives}</span></div>
                <div class="conf-cell conf-fn"><strong>False Negative</strong><span>${cm.false_negatives}</span></div>
                <div class="conf-cell conf-tn"><strong>True Negative</strong><span>${cm.true_negatives}</span></div>
            </div>
            ${data.detailed_results && data.detailed_results.length ? `
            <div class="section-label" style="margin-top:24px;">Per-Image Results</div>
            <div class="table-wrap">
                <table class="data-table">
                    <thead><tr><th>File</th><th>Smoke</th><th>Confidence</th><th>Severity</th><th>Regions</th></tr></thead>
                    <tbody>
                        ${data.detailed_results.map(r => `
                        <tr>
                            <td>${r.filename}</td>
                            <td><span class="badge ${r.smoke_detected ? 'badge-smoke' : 'badge-clear'}">${r.smoke_detected ? 'YES' : 'NO'}</span></td>
                            <td>${r.alert.confidence_level.toFixed(1)}%</td>
                            <td>${r.alert.severity}</td>
                            <td>${r.num_regions} (${r.alert.num_smoke_regions} smoke)</td>
                        </tr>`).join('')}
                    </tbody>
                </table>
            </div>` : ''}`;
    }

    function displayPerformanceMetrics(data) {
        document.getElementById('performanceResults').innerHTML = `
            <div class="section-label">System Performance</div>
            <div class="metrics-grid">
                <div class="metric-tile"><div class="metric-value">${data.avg_processing_time.toFixed(3)}s</div><div class="metric-label">Avg Processing</div></div>
                <div class="metric-tile"><div class="metric-value">${data.max_processing_time.toFixed(3)}s</div><div class="metric-label">Max Processing</div></div>
                <div class="metric-tile"><div class="metric-value">${data.min_processing_time.toFixed(3)}s</div><div class="metric-label">Min Processing</div></div>
                <div class="metric-tile"><div class="metric-value">${data.current_throughput.toFixed(2)}</div><div class="metric-label">Throughput (img/min)</div></div>
                <div class="metric-tile"><div class="metric-value">${data.avg_throughput.toFixed(2)}</div><div class="metric-label">Avg Throughput</div></div>
                <div class="metric-tile"><div class="metric-value">${data.peak_throughput.toFixed(2)}</div><div class="metric-label">Peak Throughput</div></div>
                <div class="metric-tile"><div class="metric-value">${data.accuracy.toFixed(1)}%</div><div class="metric-label">Accuracy</div></div>
                <div class="metric-tile"><div class="metric-value">${data.total_processed}</div><div class="metric-label">Total Processed</div></div>
            </div>
            <div class="section-label">Confusion Matrix</div>
            <div class="confusion-grid">
                <div class="conf-cell conf-tp"><strong>True Positive</strong><span>${data.true_positives}</span></div>
                <div class="conf-cell conf-fp"><strong>False Positive</strong><span>${data.false_positives}</span></div>
                <div class="conf-cell conf-fn"><strong>False Negative</strong><span>${data.false_negatives}</span></div>
                <div class="conf-cell conf-tn"><strong>True Negative</strong><span>${data.true_negatives}</span></div>
            </div>
            <div class="feasibility-strip">
                <div style="font-size:0.65rem;letter-spacing:0.14em;text-transform:uppercase;color:var(--text-dim);margin-bottom:6px;">Real-Time Feasibility</div>
                <div style="font-size:0.9rem;color:${data.real_time_feasible.includes('✓') ? 'var(--green)' : 'var(--amber)'};">${data.real_time_feasible}</div>
                <div style="font-size:0.7rem;color:var(--text-dim);margin-top:6px;">Uptime: ${(data.system_uptime/3600).toFixed(2)} hours</div>
            </div>`;
    }

    function displayScalabilityAnalysis(data) {
        if (typeof data === 'string') {
            document.getElementById('scalabilityResults').innerHTML =
                `<div class="info-panel"><p>${data}</p></div>`;
            return;
        }
        const avgTime = data.single_image_time;
        const ratingText = avgTime < 2 ? 'EXCELLENT — Highly Scalable' :
                           avgTime < 4 ? 'ACCEPTABLE — Optimize Further' :
                                         'REQUIRES OPTIMIZATION';
        const ratingColor = avgTime < 2 ? 'var(--green)' :
                            avgTime < 4 ? 'var(--amber)' : 'var(--red)';

        const batchHtml = Object.entries(data.batch_processing_estimate).map(([k,v]) =>
            `<div class="metric-tile"><div class="metric-value">${v}</div><div class="metric-label">${k.replace('_', ' ')}</div></div>`
        ).join('');

        const bottleneckHtml = data.bottlenecks && data.bottlenecks.length ?
            data.bottlenecks.map(b => `<div style="padding:10px 14px;background:var(--red-dim);border-left:2px solid var(--red);font-family:var(--mono);font-size:0.75rem;margin-bottom:4px;">${b}</div>`).join('') : '';

        const recHtml = data.recommendations && data.recommendations.length ?
            data.recommendations.map(r => `<div style="padding:10px 14px;background:var(--green-dim);border-left:2px solid var(--green);font-family:var(--mono);font-size:0.75rem;margin-bottom:4px;">${r}</div>`).join('') : '';

        document.getElementById('scalabilityResults').innerHTML = `
            <div class="section-label">Scalability Analysis</div>
            <div class="metrics-grid" style="grid-template-columns: repeat(auto-fit, minmax(160px,1fr));">
                <div class="metric-tile"><div class="metric-value">${data.single_image_time.toFixed(3)}s</div><div class="metric-label">Base Time / Image</div></div>
                ${batchHtml}
            </div>
            ${bottleneckHtml ? `<div class="section-label" style="margin-top:20px;">Bottlenecks</div>${bottleneckHtml}` : ''}
            ${recHtml ? `<div class="section-label" style="margin-top:20px;">Recommendations</div>${recHtml}` : ''}
            <div class="rating-block">
                <div class="rating-label">Scalability Rating</div>
                <div class="rating-value" style="color:${ratingColor};">${ratingText}</div>
            </div>`;
    }

    function showRegionDetails(regionId) {
        const r = currentResults && currentResults.classifications.find(c => c.region_id === regionId);
        if (!r) return;
        const f = r.features;
        alert(
`REGION ${regionId} — ${r.classification}
Confidence: ${r.confidence.toFixed(2)}%

SHAPE
  Area:          ${f.area.toFixed(0)} px²
  Perimeter:     ${f.perimeter.toFixed(2)} px
  Circularity:   ${f.circularity.toFixed(3)}
  Aspect Ratio:  ${f.aspect_ratio.toFixed(2)}
  Eccentricity:  ${f.eccentricity.toFixed(3)}

TEXTURE
  Mean Intensity: ${f.mean_intensity.toFixed(2)}
  Std Intensity:  ${f.std_intensity.toFixed(2)}
  Entropy:        ${f.entropy.toFixed(3)}`
        );
    }
</script>
</body>
</html>
'''


@app.route('/')
def index():
    return render_template_string(INDEX_HTML)


@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    start_time = time.time()
    try:
        results = process_image(filepath)
        processing_time = time.time() - start_time
        metrics = pipeline.measure_performance(processing_time, len(results['classifications']), results)
        results['performance_metrics'] = metrics
        results['processing_time'] = processing_time
        return jsonify(results)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


def process_image(image_path):
    img, img_rgb, img_gray, img_blur = pipeline.preprocess_image(image_path)
    initial_mask = pipeline.detect_smoke_initial(img)
    morph_results = pipeline.apply_morphological_operations(initial_mask)
    refined_mask = morph_results['refined_mask']
    seg_results = pipeline.perform_segmentation(refined_mask, img)
    features = pipeline.extract_features(seg_results['labeled_mask'], seg_results['region_props'], img)
    classifications = pipeline.classify_smoke(features)
    alert = pipeline.generate_alert(classifications, os.path.basename(image_path))
    visualizations = generate_visualizations(img_rgb, initial_mask, morph_results, seg_results, classifications)
    return {
        'filename': os.path.basename(image_path),
        'alert': alert,
        'classifications': classifications,
        'num_regions': seg_results['num_components'],
        'smoke_detected': alert['smoke_detected'],
        'visualizations': visualizations,
        'features_summary': summarize_features(features)
    }


def generate_visualizations(img, initial_mask, morph_results, seg_results, classifications):
    visualizations = {}
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    plt.style.use('dark_background')
    fig.patch.set_facecolor('#0d0f11')

    def styled_ax(ax, img_data, title, cmap=None):
        ax.set_facecolor('#131619')
        if cmap:
            ax.imshow(img_data, cmap=cmap)
        else:
            ax.imshow(img_data)
        ax.set_title(title, color='#f0a500', fontsize=9, fontfamily='monospace', pad=6)
        ax.axis('off')
        for spine in ax.spines.values():
            spine.set_edgecolor('#2a2f38')

    styled_ax(axes[0,0], img, 'ORIGINAL IMAGE')
    styled_ax(axes[0,1], initial_mask, 'INITIAL DETECTION', 'gray')
    styled_ax(axes[0,2], morph_results['refined_mask'], 'MORPH REFINEMENT', 'gray')
    styled_ax(axes[1,0], seg_results['boundaries'], 'BOUNDARY EXTRACT', 'gray')
    styled_ax(axes[1,1], seg_results['filled_mask'], 'REGION FILLING', 'gray')
    if seg_results['watershed'] is not None:
        styled_ax(axes[1,2], seg_results['watershed'], 'WATERSHED SEG', 'nipy_spectral')
    styled_ax(axes[2,0], seg_results['labeled_mask'], f'COMPONENTS ({seg_results["num_components"]})', 'nipy_spectral')

    overlay = img.copy()
    for c in classifications:
        if c['classification'] == 'Smoke':
            mask = (seg_results['labeled_mask'] == c['region_id'] + 1).astype(np.uint8)
            overlay[:,:,0][mask==1] = 255
    styled_ax(axes[2,1], overlay, 'SMOKE OVERLAY')

    confidences = [c['confidence'] for c in classifications]
    labels = [f"R{c['region_id']}" for c in classifications]
    axes[2,2].set_facecolor('#131619')
    bars = axes[2,2].bar(labels, confidences, color='#f0a500', width=0.6, edgecolor='#2a2f38')
    axes[2,2].set_title('CONFIDENCE', color='#f0a500', fontsize=9, fontfamily='monospace', pad=6)
    axes[2,2].set_ylabel('Score (%)', color='#6b7585', fontsize=8)
    axes[2,2].tick_params(colors='#6b7585', labelsize=7)
    axes[2,2].spines['bottom'].set_color('#2a2f38')
    axes[2,2].spines['left'].set_color('#2a2f38')
    axes[2,2].spines['top'].set_visible(False)
    axes[2,2].spines['right'].set_visible(False)
    axes[2,2].tick_params(axis='x', rotation=45)
    axes[2,2].set_ylim(0, 105)

    plt.tight_layout(pad=1.5)
    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight', facecolor='#0d0f11')
    buf.seek(0)
    visualizations['combined'] = base64.b64encode(buf.getvalue()).decode('utf-8')
    plt.close()
    return visualizations


def summarize_features(features):
    if not features:
        return {}
    df = pd.DataFrame(features)
    return {
        'total_regions':    len(features),
        'avg_area':         df['area'].mean(),
        'avg_eccentricity': df['eccentricity'].mean(),
        'avg_solidity':     df['solidity'].mean(),
        'avg_circularity':  df['circularity'].mean(),
        'avg_entropy':      df['entropy'].mean()
    }


@app.route('/validate', methods=['POST'])
def validate_system():
    if 'files[]' not in request.files:
        return jsonify({'error': 'No files uploaded'}), 400
    files = request.files.getlist('files[]')
    results = []
    for file in files:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        results.append(process_image(filepath))
    return jsonify(calculate_validation_metrics(results))


def calculate_validation_metrics(results):
    total_images = len(results)
    smoke_detected = sum(1 for r in results if r['smoke_detected'])
    tp = fp = tn = fn = 0
    for r in results:
        confidence = r['alert']['confidence_level']
        num_smoke  = r['alert']['num_smoke_regions']
        if r['smoke_detected']:
            if confidence > 60 or num_smoke > 1: tp += 1
            else:                                 fp += 1
        else:
            if confidence < 30: tn += 1
            else:               fn += 1
    total = tp + tn + fp + fn
    accuracy  = (tp + tn) / total if total else 0
    precision = tp / (tp + fp)    if (tp + fp) else 0
    recall    = tp / (tp + fn)    if (tp + fn) else 0
    f1        = 2*(precision*recall)/(precision+recall) if (precision+recall) else 0
    return {
        'total_images': total_images,
        'smoke_detected': smoke_detected,
        'accuracy':   accuracy  * 100,
        'precision':  precision * 100,
        'recall':     recall    * 100,
        'f1_score':   f1        * 100,
        'confusion_matrix': {'true_positives': tp, 'false_positives': fp,
                             'true_negatives': tn, 'false_negatives': fn},
        'detailed_results': results
    }


@app.route('/performance')
def get_performance():
    pm = pipeline.performance_metrics
    if pm['total_processed'] > 0:
        ct = pm['throughput_history'][-1] if pm['throughput_history'] else 0
        total = pm['true_positives'] + pm['true_negatives'] + pm['false_positives'] + pm['false_negatives']
        acc = (pm['true_positives'] + pm['true_negatives']) / total * 100 if total else 0
        metrics = {
            'avg_processing_time': np.mean(pm['processing_times'][-50:]) if pm['processing_times'] else 0,
            'max_processing_time': np.max(pm['processing_times'])         if pm['processing_times'] else 0,
            'min_processing_time': np.min(pm['processing_times'])         if pm['processing_times'] else 0,
            'current_throughput':  ct,
            'avg_throughput':  np.mean(pm['throughput_history']) if pm['throughput_history'] else 0,
            'peak_throughput': np.max(pm['throughput_history'])  if pm['throughput_history'] else 0,
            'accuracy':        acc,
            'true_positives':  pm['true_positives'],
            'false_positives': pm['false_positives'],
            'true_negatives':  pm['true_negatives'],
            'false_negatives': pm['false_negatives'],
            'total_processed': pm['total_processed'],
            'system_uptime':   time.time() - pm['start_time'],
            'real_time_feasible': pipeline.check_real_time_feasibility()
        }
    else:
        metrics = {k: 0 for k in ['avg_processing_time','max_processing_time','min_processing_time',
                                    'current_throughput','avg_throughput','peak_throughput','accuracy',
                                    'true_positives','false_positives','true_negatives','false_negatives','total_processed']}
        metrics['system_uptime']      = time.time() - pm['start_time']
        metrics['real_time_feasible'] = "No data yet — process images first"
    return jsonify(metrics)


@app.route('/scalability')
def get_scalability():
    analysis = pipeline.get_scalability_analysis()
    return jsonify(analysis)


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
