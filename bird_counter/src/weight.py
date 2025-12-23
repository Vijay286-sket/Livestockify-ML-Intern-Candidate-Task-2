"""
Density-based weight estimation for chicken flocks.

This module estimates relative weight indices based on average area per chicken
from density analysis. It provides flock-level weight proxies rather than
individual chicken weights, which is more appropriate for dense environments.
"""
import numpy as np
from typing import Dict, Any, Optional, List
from collections import deque


class ChickenDensityWeightEstimator:
    """Weight estimator for density-based chicken analysis."""
    
    def __init__(self, baseline_area: float = 2500.0, baseline_weight_index: float = 50.0,
                 temporal_window: int = 10):
        """
        Initialize density-based weight estimator.
        
        Args:
            baseline_area: Baseline chicken area in pixels for weight index 50
            baseline_weight_index: Weight index corresponding to baseline area
            temporal_window: Number of frames for temporal smoothing
        """
        self.baseline_area = baseline_area
        self.baseline_weight_index = baseline_weight_index
        self.temporal_window = temporal_window
        
        # Temporal smoothing for weight estimates
        self.weight_history = deque(maxlen=temporal_window)
        self.area_history = deque(maxlen=temporal_window)
        
        # Weight scaling parameters (empirically determined)
        self.area_weight_scaling = 0.02  # How much area affects weight index
        self.min_weight_index = 10.0
        self.max_weight_index = 100.0
        
    def estimate_flock_weight(self, density_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Estimate flock weight indices from density analysis.
        
        Args:
            density_result: Result from density detector/tracker
            
        Returns:
            Dictionary with weight estimates and metrics
        """
        avg_area_per_chicken = density_result.get('avg_area_per_chicken', self.baseline_area)
        chicken_count = density_result.get('smoothed_count', 0.0)
        total_area = density_result.get('smoothed_foreground_area', 0)
        
        # Calculate average weight index per chicken
        avg_weight_index = self._calculate_weight_index(avg_area_per_chicken)
        
        # Calculate total flock weight index
        total_weight_index = avg_weight_index * chicken_count
        
        # Apply temporal smoothing
        smoothed_weight_index = self._apply_temporal_smoothing(avg_weight_index)
        smoothed_total_weight = smoothed_weight_index * chicken_count
        
        # Calculate weight distribution metrics
        weight_metrics = self._calculate_weight_metrics(
            avg_weight_index, total_weight_index, chicken_count, total_area
        )
        
        # Estimate confidence based on area consistency
        confidence = self._calculate_weight_confidence(avg_area_per_chicken)
        
        return {
            'weight_estimates': {
                'avg_weight_index_per_chicken': avg_weight_index,
                'total_flock_weight_index': total_weight_index,
                'smoothed_avg_weight_index': smoothed_weight_index,
                'smoothed_total_weight_index': smoothed_total_weight,
                'confidence': confidence
            },
            'weight_metrics': weight_metrics,
            'calibration_info': self.get_calibration_requirements()
        }
    
    def _calculate_weight_index(self, area_per_chicken: float) -> float:
        """
        Calculate weight index from average area per chicken.
        
        Args:
            area_per_chicken: Average area per chicken in pixels
            
        Returns:
            Weight index (0-100 scale)
        """
        if area_per_chicken <= 0:
            return self.min_weight_index
        
        # Linear relationship between area and weight index
        # Larger chickens (more area) have higher weight indices
        area_ratio = area_per_chicken / self.baseline_area
        weight_index = self.baseline_weight_index * area_ratio
        
        # Apply scaling factor for sensitivity
        weight_index = self.baseline_weight_index + (weight_index - self.baseline_weight_index) * self.area_weight_scaling
        
        # Clamp to reasonable bounds
        weight_index = max(self.min_weight_index, min(self.max_weight_index, weight_index))
        
        return weight_index
    
    def _apply_temporal_smoothing(self, current_weight: float) -> float:
        """
        Apply temporal smoothing to weight estimates.
        
        Args:
            current_weight: Current frame weight index
            
        Returns:
            Smoothed weight index
        """
        self.weight_history.append(current_weight)
        
        if len(self.weight_history) == 1:
            return current_weight
        
        # Exponential moving average with recent bias
        weights = np.exp(np.linspace(0, 1, len(self.weight_history)))
        weights = weights / np.sum(weights)
        
        smoothed_weight = np.average(self.weight_history, weights=weights)
        
        return smoothed_weight
    
    def _calculate_weight_metrics(self, avg_weight: float, total_weight: float, 
                                 count: float, total_area: int) -> Dict[str, Any]:
        """
        Calculate additional weight-related metrics.
        
        Args:
            avg_weight: Average weight index per chicken
            total_weight: Total flock weight index
            count: Number of chickens
            total_area: Total chicken area in pixels
            
        Returns:
            Dictionary with weight metrics
        """
        # Weight density (weight per unit area)
        weight_density = total_weight / total_area if total_area > 0 else 0.0
        
        # Weight distribution uniformity (based on area consistency)
        if len(self.weight_history) > 1:
            weight_variance = np.var(self.weight_history)
            weight_uniformity = max(0.0, 1.0 - (weight_variance / (avg_weight ** 2)))
        else:
            weight_uniformity = 1.0
        
        return {
            'weight_density_per_pixel': weight_density,
            'weight_uniformity': weight_uniformity,
            'weight_variance': np.var(self.weight_history) if len(self.weight_history) > 1 else 0.0,
            'area_to_weight_ratio': avg_weight / (total_area / count) if count > 0 and total_area > 0 else 0.0
        }
    
    def _calculate_weight_confidence(self, area_per_chicken: float) -> float:
        """
        Calculate confidence in weight estimation.
        
        Args:
            area_per_chicken: Average area per chicken
            
        Returns:
            Confidence score (0-1)
        """
        # Base confidence on how close the area is to baseline
        area_deviation = abs(area_per_chicken - self.baseline_area) / self.baseline_area
        area_confidence = max(0.0, 1.0 - area_deviation)
        
        # Temporal consistency confidence
        if len(self.weight_history) > 2:
            weight_std = np.std(self.weight_history)
            weight_mean = np.mean(self.weight_history)
            if weight_mean > 0:
                cv = weight_std / weight_mean
                temporal_confidence = max(0.0, 1.0 - cv)
            else:
                temporal_confidence = 0.5
        else:
            temporal_confidence = 0.5
        
        # Combined confidence
        confidence = 0.6 * area_confidence + 0.4 * temporal_confidence
        
        return min(1.0, max(0.1, confidence))  # Keep minimum confidence of 0.1
    
    def get_calibration_requirements(self) -> Dict[str, Any]:
        """
        Get calibration requirements for converting to actual weights.
        
        Returns:
            Dictionary with calibration information
        """
        return {
            "weight_proxy_explanation": "Weight indices are relative measures (0-100 scale) based on chicken area",
            "baseline_assumptions": {
                "baseline_area_pixels": self.baseline_area,
                "baseline_weight_index": self.baseline_weight_index,
                "area_weight_scaling": self.area_weight_scaling
            },
            "calibration_requirements": {
                "ground_truth_weights": "Actual chicken weights in grams needed for calibration",
                "camera_calibration": "Pixel-to-real-world area conversion required",
                "chicken_size_distribution": "Distribution of chicken sizes in the flock",
                "age_weight_correlation": "Relationship between chicken age and weight",
                "breed_characteristics": "Breed-specific weight characteristics"
            },
            "conversion_formula": {
                "description": "To convert weight indices to grams:",
                "formula": "weight_grams = (weight_index / baseline_index) * calibrated_baseline_weight_grams",
                "required_data": [
                    "Calibrated baseline weight in grams",
                    "Camera calibration parameters",
                    "Flock-specific weight distribution"
                ]
            },
            "limitations": {
                "individual_variation": "Cannot account for individual chicken weight variations",
                "age_effects": "Does not consider age-related weight changes",
                "health_status": "Cannot detect health-related weight issues",
                "feeding_state": "Weight may vary based on feeding time"
            }
        }
    
    def estimate_individual_weight(self, detection: Dict[str, Any]) -> float:
        """
        Estimate weight index for an individual chicken detection.
        
        Args:
            detection: Individual chicken detection with bbox and area
            
        Returns:
            Weight index for the individual chicken
        """
        area = detection.get('area', self.baseline_area)
        aspect_ratio = detection.get('aspect_ratio', 1.0)
        
        # Base weight from area
        weight_index = self._calculate_weight_index(area)
        
        # Adjust for aspect ratio (more square = healthier)
        aspect_adjustment = max(0.8, 1.2 - 0.1 * (aspect_ratio - 1.0))
        weight_index *= aspect_adjustment
        
        # Clamp to bounds
        weight_index = max(self.min_weight_index, min(self.max_weight_index, weight_index))
        
        return weight_index
        """
        Get overall flock weight statistics.
        
        Returns:
            Dictionary with flock statistics
        """
        if not self.weight_history:
            return {}
        
        return {
            'temporal_weight_stats': {
                'mean_weight_index': np.mean(self.weight_history),
                'std_weight_index': np.std(self.weight_history),
                'min_weight_index': np.min(self.weight_history),
                'max_weight_index': np.max(self.weight_history),
                'weight_trend': self._analyze_weight_trend()
            },
            'flock_characteristics': {
                'weight_consistency': 1.0 - (np.std(self.weight_history) / np.mean(self.weight_history)) 
                                     if np.mean(self.weight_history) > 0 else 0.0,
                'estimated_maturity': self._estimate_flock_maturity()
            }
        }
    
    def _analyze_weight_trend(self) -> str:
        """
        Analyze the trend in weight indices over time.
        
        Returns:
            Trend description
        """
        if len(self.weight_history) < 5:
            return "insufficient_data"
        
        # Simple linear trend analysis
        x = np.arange(len(self.weight_history))
        y = np.array(self.weight_history)
        
        # Calculate slope
        slope = np.polyfit(x, y, 1)[0]
        
        if slope > 0.1:
            return "increasing"
        elif slope < -0.1:
            return "decreasing"
        else:
            return "stable"
    
    def _estimate_flock_maturity(self) -> str:
        """
        Estimate flock maturity based on average weight indices.
        
        Returns:
            Maturity estimate
        """
        if not self.weight_history:
            return "unknown"
        
        avg_weight = np.mean(self.weight_history)
        
        if avg_weight < 30:
            return "young"
        elif avg_weight < 60:
            return "growing"
        elif avg_weight < 80:
            return "mature"
        else:
            return "fully_grown"