"""
Density-based chicken tracking for temporal consistency.

This tracker maintains temporal consistency of density-based estimates rather than
tracking individual chickens, which is more appropriate for dense poultry environments.
"""
import cv2
import numpy as np
from typing import Dict, Any, List, Optional
from collections import deque


class ChickenDensityTracker:
    """Density-based tracker for temporal consistency in chicken counting."""
    
    def __init__(self, temporal_window: int = 10, smoothing_factor: float = 0.3):
        """
        Initialize density-based tracker with individual object tracking.
        
        Args:
            temporal_window: Number of frames for temporal analysis
            smoothing_factor: Exponential smoothing factor (0-1)
        """
        self.temporal_window = temporal_window
        self.smoothing_factor = smoothing_factor
        
        # Temporal buffers for smoothing
        self.count_history = deque(maxlen=temporal_window)
        self.area_history = deque(maxlen=temporal_window)
        self.density_history = deque(maxlen=temporal_window)
        
        # Exponential moving averages
        self.ema_count = None
        self.ema_area = None
        self.ema_density = None
        
        # Frame-to-frame consistency tracking
        self.previous_mask = None
        self.mask_overlap_history = deque(maxlen=5)
        
        # Individual object tracking for assignment requirements
        self.active_tracks = {}  # track_id -> track_info
        self.next_track_id = 1
        
    def track_individual_chickens(self, detections: List[Dict[str, Any]], frame_idx: int) -> List[Dict[str, Any]]:
        """
        Track individual chicken detections and assign stable tracking IDs.
        
        Args:
            detections: List of individual chicken detections
            frame_idx: Current frame index
            
        Returns:
            List of detections with assigned tracking IDs
        """
        if not detections:
            return []
        
        # Simple IoU-based tracking for assignment requirements
        tracked_detections = []
        
        for detection in detections:
            bbox = detection['bbox']
            
            # Find best matching existing track
            best_track_id = None
            best_iou = 0.0
            
            for track_id, track_info in self.active_tracks.items():
                if frame_idx - track_info['last_seen'] > 10:  # Track expired
                    continue
                
                # Calculate IoU with last known position
                iou = self._calculate_iou(bbox, track_info['last_bbox'])
                if iou > best_iou and iou > 0.3:  # Minimum IoU threshold
                    best_iou = iou
                    best_track_id = track_id
            
            # Assign track ID
            if best_track_id is not None:
                # Update existing track
                track_id = best_track_id
                self.active_tracks[track_id]['last_bbox'] = bbox
                self.active_tracks[track_id]['last_seen'] = frame_idx
                self.active_tracks[track_id]['detections'].append(detection)
            else:
                # Create new track
                track_id = self.next_track_id
                self.next_track_id += 1
                
                self.active_tracks[track_id] = {
                    'last_bbox': bbox,
                    'last_seen': frame_idx,
                    'first_seen': frame_idx,
                    'detections': [detection]
                }
            
            # Add tracking information to detection
            tracked_detection = detection.copy()
            tracked_detection['track_id'] = track_id
            tracked_detection['frame_idx'] = frame_idx
            
            tracked_detections.append(tracked_detection)
        
        # Clean up old tracks
        expired_tracks = [tid for tid, info in self.active_tracks.items() 
                         if frame_idx - info['last_seen'] > 20]
        for tid in expired_tracks:
            del self.active_tracks[tid]
        
        return tracked_detections
    
    def _calculate_iou(self, bbox1: List[int], bbox2: List[int]) -> float:
        """
        Calculate Intersection over Union (IoU) between two bounding boxes.
        
        Args:
            bbox1: First bounding box [x1, y1, x2, y2]
            bbox2: Second bounding box [x1, y1, x2, y2]
            
        Returns:
            IoU score (0-1)
        """
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        # Calculate intersection
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        
        # Calculate union
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        if union <= 0:
            return 0.0
        
        return intersection / union
    
    def track_density(self, density_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Track density-based metrics over time for consistency.
        
        Args:
            density_result: Result from ChickenDensityDetector
            
        Returns:
            Enhanced result with temporal tracking information
        """
        current_count = density_result.get('smoothed_count', 0.0)
        current_area = density_result.get('smoothed_foreground_area', 0)
        current_mask = density_result.get('chicken_mask')
        
        if current_mask is not None:
            # Calculate density (chickens per unit area)
            frame_height, frame_width = current_mask.shape
            total_frame_area = frame_height * frame_width
            density = current_count / total_frame_area if total_frame_area > 0 else 0.0
            
            # Update temporal buffers
            self.count_history.append(current_count)
            self.area_history.append(current_area)
            self.density_history.append(density)
            
            # Calculate exponential moving averages
            if self.ema_count is None:
                self.ema_count = current_count
                self.ema_area = current_area
                self.ema_density = density
            else:
                self.ema_count = (self.smoothing_factor * current_count + 
                                 (1 - self.smoothing_factor) * self.ema_count)
                self.ema_area = (self.smoothing_factor * current_area + 
                                (1 - self.smoothing_factor) * self.ema_area)
                self.ema_density = (self.smoothing_factor * density + 
                                   (1 - self.smoothing_factor) * self.ema_density)
            
            # Calculate mask overlap with previous frame (stability metric)
            mask_stability = self._calculate_mask_stability(current_mask)
            
            # Detect sudden changes (potential counting errors)
            change_detection = self._detect_sudden_changes(current_count)
            
            # Enhanced result with tracking information
            enhanced_result = density_result.copy()
            enhanced_result.update({
                'temporal_tracking': {
                    'ema_count': self.ema_count,
                    'ema_area': self.ema_area,
                    'ema_density': self.ema_density,
                    'count_variance': np.var(self.count_history) if len(self.count_history) > 1 else 0.0,
                    'area_variance': np.var(self.area_history) if len(self.area_history) > 1 else 0.0,
                    'mask_stability': mask_stability,
                    'change_detected': change_detection,
                    'confidence': self._calculate_confidence()
                }
            })
            
            # Update previous mask for next iteration
            self.previous_mask = current_mask.copy()
            
            return enhanced_result
        
        return density_result
    
    def get_flock_statistics(self) -> Dict[str, Any]:
        """Get all active track IDs."""
        return list(self.active_tracks.keys())
    
    def get_track_history(self, track_id: int) -> List[Dict[str, Any]]:
        """Get detection history for a specific track."""
        if track_id in self.active_tracks:
            return self.active_tracks[track_id]['detections']
        return []
    
    def _calculate_mask_stability(self, current_mask: np.ndarray) -> float:
        """
        Calculate stability of the chicken mask between frames.
        
        Args:
            current_mask: Current frame's chicken mask
            
        Returns:
            Stability score (0-1, higher is more stable)
        """
        if self.previous_mask is None:
            return 1.0
        
        # Calculate intersection over union (IoU) between masks
        intersection = cv2.bitwise_and(current_mask, self.previous_mask)
        union = cv2.bitwise_or(current_mask, self.previous_mask)
        
        intersection_area = cv2.countNonZero(intersection)
        union_area = cv2.countNonZero(union)
        
        if union_area == 0:
            stability = 1.0 if intersection_area == 0 else 0.0
        else:
            stability = intersection_area / union_area
        
        # Update stability history
        self.mask_overlap_history.append(stability)
        
        return stability
    
    def _detect_sudden_changes(self, current_count: float) -> bool:
        """
        Detect sudden changes in count that might indicate errors.
        
        Args:
            current_count: Current frame count
            
        Returns:
            True if sudden change detected
        """
        if len(self.count_history) < 3:
            return False
        
        # Calculate recent average
        recent_avg = np.mean(list(self.count_history)[-3:])
        
        # Check if current count deviates significantly
        if recent_avg > 0:
            change_ratio = abs(current_count - recent_avg) / recent_avg
            return change_ratio > 0.5  # 50% change threshold
        
        return False
    
    def _calculate_confidence(self) -> float:
        """
        Calculate confidence in the current density estimate.
        
        Returns:
            Confidence score (0-1)
        """
        if len(self.count_history) < 2:
            return 0.5  # Neutral confidence for insufficient data
        
        # Base confidence on consistency
        count_std = np.std(self.count_history)
        count_mean = np.mean(self.count_history)
        
        # Coefficient of variation (lower is better)
        if count_mean > 0:
            cv = count_std / count_mean
            consistency_score = max(0.0, 1.0 - cv)
        else:
            consistency_score = 0.5
        
        # Mask stability contribution
        if self.mask_overlap_history:
            stability_score = np.mean(self.mask_overlap_history)
        else:
            stability_score = 0.5
        
        # Combined confidence (weighted average)
        confidence = 0.6 * consistency_score + 0.4 * stability_score
        
        return min(1.0, max(0.0, confidence))
    
    def get_temporal_statistics(self) -> Dict[str, Any]:
        """
        Get temporal statistics for analysis.
        
        Returns:
            Dictionary with temporal statistics
        """
        if not self.count_history:
            return {}
        
        return {
            'count_statistics': {
                'mean': np.mean(self.count_history),
                'std': np.std(self.count_history),
                'min': np.min(self.count_history),
                'max': np.max(self.count_history),
                'current_ema': self.ema_count
            },
            'area_statistics': {
                'mean': np.mean(self.area_history),
                'std': np.std(self.area_history),
                'min': np.min(self.area_history),
                'max': np.max(self.area_history),
                'current_ema': self.ema_area
            },
            'stability_metrics': {
                'avg_mask_stability': np.mean(self.mask_overlap_history) if self.mask_overlap_history else 0.0,
                'stability_trend': self._get_stability_trend()
            }
        }
    
    def _get_stability_trend(self) -> str:
        """
        Analyze the trend in mask stability.
        
        Returns:
            Trend description
        """
        if len(self.mask_overlap_history) < 3:
            return "insufficient_data"
        
        recent_stability = np.mean(list(self.mask_overlap_history)[-3:])
        
        if recent_stability > 0.8:
            return "stable"
        elif recent_stability > 0.6:
            return "moderately_stable"
        else:
            return "unstable"