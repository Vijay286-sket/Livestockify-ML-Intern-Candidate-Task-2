"""
Density-based chicken detection using classical computer vision.

This detector uses foreground segmentation and area-based estimation because
individual object detection fails in dense poultry environments due to occlusion,
scale variations, and low contrast. This approach is standard in real-world
poultry analytics systems.
"""
import cv2
import numpy as np
from typing import Dict, Any, Optional, Tuple, List
from collections import deque


class ChickenDensityDetector:
    """Density-based chicken detector using classical computer vision."""
    
    def __init__(self, avg_chicken_area: float = 2500.0, temporal_window: int = 5):
        """
        Initialize density-based chicken detector.
        
        Args:
            avg_chicken_area: Average area per chicken in pixels (configurable)
            temporal_window: Number of frames for temporal smoothing
        """
        self.avg_chicken_area = avg_chicken_area
        self.temporal_window = temporal_window
        
        # Temporal smoothing buffers
        self.area_history = deque(maxlen=temporal_window)
        self.count_history = deque(maxlen=temporal_window)
        
        # Background subtraction for moving chicken detection (optimized for poultry)
        self.background_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500,           # Longer history for stable background
            varThreshold=16,       # Lower threshold for subtle movements
            detectShadows=False    # Disable shadow detection for better performance
        )
        
        # Morphological kernels
        self.morph_kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.morph_kernel_medium = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self.morph_kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        
        # Color filtering parameters for infrastructure removal
        self.feeder_color_lower = np.array([0, 100, 100])  # Red feeders (HSV)
        self.feeder_color_upper = np.array([10, 255, 255])
        
        # Background subtractor warm-up tracking
        self.frames_processed = 0
        self.warmup_frames = 50  # Number of frames to warm up background model
        
    def detect_chicken_density_with_objects(self, frame: np.ndarray, frame_idx: int) -> Dict[str, Any]:
        """
        Detect chicken density and extract individual chicken objects with bounding boxes.
        
        This hybrid approach uses density-based segmentation to find chicken regions,
        then extracts individual objects with bounding boxes and tracking IDs to meet
        assignment requirements.
        
        Args:
            frame: Input frame
            frame_idx: Frame index for temporal processing
            
        Returns:
            Dictionary with density metrics, individual detections, and estimated count
        """
        # Debug frames for validation
        debug_frames = [2000, 2500, 3000]
        save_debug = frame_idx in debug_frames
        
        # Track frames processed for background subtractor warm-up
        self.frames_processed += 1
        
        if save_debug:
            print(f"DEBUG: Processing debug frame {frame_idx} (processed: {self.frames_processed})")
        
        # Step 1: Foreground segmentation with multiple cues
        chicken_mask = self._segment_chickens(frame)
        
        # Step 2: Remove static infrastructure
        chicken_mask = self._remove_infrastructure(frame, chicken_mask)
        
        # Step 3: Extract individual chicken objects from density mask
        individual_detections = self._extract_individual_chickens(chicken_mask, frame)
        
        # Save debug images for validation
        if save_debug:
            self._save_debug_images(frame, chicken_mask, frame_idx, individual_detections)
        
        # Step 4: Calculate density metrics
        total_chicken_area = cv2.countNonZero(chicken_mask)
        
        # Step 5: Estimate chicken count (use max of density-based and object-based counts)
        density_count = self._estimate_count(total_chicken_area)
        object_count = len(individual_detections)
        estimated_count = max(density_count, object_count)  # Use higher estimate
        
        # Step 6: Temporal smoothing
        smoothed_count, smoothed_area = self._apply_temporal_smoothing(
            estimated_count, total_chicken_area
        )
        
        # Step 7: Calculate average area per chicken
        avg_area_per_chicken = (smoothed_area / smoothed_count 
                               if smoothed_count > 0 else self.avg_chicken_area)
        
        if save_debug:
            print(f"DEBUG Frame {frame_idx}: total_area={total_chicken_area}, "
                  f"density_count={density_count:.2f}, object_count={object_count}, "
                  f"final_count={estimated_count:.2f}")
        
        return {
            'chicken_mask': chicken_mask,
            'individual_detections': individual_detections,
            'total_foreground_area': int(total_chicken_area),
            'smoothed_foreground_area': int(smoothed_area),
            'density_count': density_count,
            'object_count': object_count,
            'estimated_count': estimated_count,
            'smoothed_count': smoothed_count,
            'avg_area_per_chicken': avg_area_per_chicken,
            'frame_idx': frame_idx
        }
    
    def _extract_individual_chickens(self, chicken_mask: np.ndarray, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Extract individual chicken objects from density mask to create bounding boxes.
        
        Args:
            chicken_mask: Binary mask of chicken regions
            frame: Original frame for confidence estimation
            
        Returns:
            List of individual chicken detections with bounding boxes
        """
        # Find contours in the chicken mask
        contours, _ = cv2.findContours(chicken_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        detections = []
        
        for i, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            
            # Filter by reasonable chicken size
            if area < 800 or area > 25000:
                continue
            
            # Get bounding box
            x, y, w, h = cv2.boundingRect(contour)
            
            # Calculate aspect ratio for filtering
            aspect_ratio = max(w, h) / min(w, h)
            if aspect_ratio > 4:  # Skip very elongated objects
                continue
            
            # Estimate confidence based on area and shape
            # Larger, more square objects get higher confidence
            area_confidence = min(1.0, area / 5000.0)  # Normalize by typical chicken area
            shape_confidence = max(0.3, 1.0 - (aspect_ratio - 1.0) * 0.2)
            confidence = (area_confidence + shape_confidence) / 2.0
            confidence = max(0.15, min(0.95, confidence))  # Clamp to reasonable range
            
            detection = {
                'bbox': [x, y, x + w, y + h],
                'confidence': float(confidence),
                'area': float(area),
                'aspect_ratio': float(aspect_ratio),
                'class_name': 'chicken',
                'detection_method': 'density_extraction'
            }
            
            detections.append(detection)
        
        return detections
    
    def _save_debug_images(self, frame: np.ndarray, chicken_mask: np.ndarray, frame_idx: int, 
                          individual_detections: List[Dict[str, Any]] = None):
        """
        Save debug images for segmentation validation.
        
        Args:
            frame: Original frame
            chicken_mask: Final chicken mask
            frame_idx: Frame index
            individual_detections: List of individual chicken detections
        """
        import os
        debug_dir = "outputs/debug"
        os.makedirs(debug_dir, exist_ok=True)
        
        # Save original frame
        cv2.imwrite(f"{debug_dir}/frame_{frame_idx}_original.jpg", frame)
        
        # Save grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        cv2.imwrite(f"{debug_dir}/frame_{frame_idx}_grayscale.jpg", gray)
        
        # Save individual segmentation masks for analysis
        bg_mask = self._background_subtraction(frame)
        lab_mask = self._lab_segmentation(frame)
        edge_mask = self._edge_based_segmentation(frame)
        adaptive_mask = self._adaptive_threshold_segmentation(frame)
        
        cv2.imwrite(f"{debug_dir}/frame_{frame_idx}_bg_mask.jpg", bg_mask)
        cv2.imwrite(f"{debug_dir}/frame_{frame_idx}_lab_mask.jpg", lab_mask)
        cv2.imwrite(f"{debug_dir}/frame_{frame_idx}_edge_mask.jpg", edge_mask)
        cv2.imwrite(f"{debug_dir}/frame_{frame_idx}_adaptive_mask.jpg", adaptive_mask)
        
        # Save final cleaned mask
        cv2.imwrite(f"{debug_dir}/frame_{frame_idx}_final_mask.jpg", chicken_mask)
        
        # Save overlay visualization with bounding boxes
        overlay = frame.copy()
        mask_colored = np.zeros_like(overlay)
        mask_colored[chicken_mask > 0] = [0, 255, 0]  # Green for chicken areas
        overlay = cv2.addWeighted(overlay, 0.7, mask_colored, 0.3, 0)
        
        # Draw individual bounding boxes if available
        if individual_detections:
            for i, detection in enumerate(individual_detections):
                x1, y1, x2, y2 = detection['bbox']
                confidence = detection['confidence']
                
                # Draw bounding box
                color = (0, 255, 255)  # Yellow for individual detections
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 3)
                
                # Draw label
                label = f"ID:{i} C:{confidence:.2f}"
                cv2.putText(overlay, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Add statistics text
        total_area = cv2.countNonZero(chicken_mask)
        estimated_count = total_area / self.avg_chicken_area
        object_count = len(individual_detections) if individual_detections else 0
        
        cv2.putText(overlay, f"Area: {total_area} px", (50, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
        cv2.putText(overlay, f"Density Count: {estimated_count:.1f}", (50, 100), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
        cv2.putText(overlay, f"Object Count: {object_count}", (50, 150), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
        cv2.putText(overlay, f"Frame: {frame_idx}", (50, 200), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        
        cv2.imwrite(f"{debug_dir}/frame_{frame_idx}_overlay.jpg", overlay)
        
        print(f"DEBUG: Saved debug images for frame {frame_idx} to {debug_dir}/")
        print(f"DEBUG: Total foreground area: {total_area} pixels")
        print(f"DEBUG: Density count: {estimated_count:.2f}, Object count: {object_count}")
        if individual_detections:
            print(f"DEBUG: Individual detections: {len(individual_detections)} objects")
    
    def _segment_chickens(self, frame: np.ndarray) -> np.ndarray:
        """
        Segment chicken regions using multiple segmentation cues for low-contrast poultry environments.
        
        Args:
            frame: Input frame
            
        Returns:
            Binary mask of chicken regions
        """
        # Method 1: Background subtraction (primary method for moving chickens)
        bg_mask = self._background_subtraction(frame)
        
        # Method 2: LAB color space segmentation (chickens are darker in L channel)
        lab_mask = self._lab_segmentation(frame)
        
        # Method 3: Edge-based segmentation for chicken boundaries
        edge_mask = self._edge_based_segmentation(frame)
        
        # Method 4: Adaptive thresholding on grayscale
        adaptive_mask = self._adaptive_threshold_segmentation(frame)
        
        # Combine all methods with weighted fusion
        combined_mask = self._combine_segmentation_masks(bg_mask, lab_mask, edge_mask, adaptive_mask)
        
        # Clean up the combined mask
        cleaned_mask = self._clean_segmentation_mask(combined_mask)
        
        return cleaned_mask
    
    def _background_subtraction(self, frame: np.ndarray) -> np.ndarray:
        """
        Use background subtraction to detect moving chickens.
        
        Args:
            frame: Input frame
            
        Returns:
            Foreground mask from background subtraction
        """
        # Apply background subtraction
        fg_mask = self.background_subtractor.apply(frame)
        
        # Remove shadows and noise
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, self.morph_kernel_medium)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self.morph_kernel_small)
        
        return fg_mask
    
    def _lab_segmentation(self, frame: np.ndarray) -> np.ndarray:
        """
        Segment chickens using LAB color space (chickens are darker in L channel).
        
        Args:
            frame: Input frame
            
        Returns:
            Binary mask from LAB segmentation
        """
        # Convert to LAB color space
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        
        # Chickens appear darker in L channel - use lower percentile threshold
        l_mean = np.mean(l_channel)
        l_std = np.std(l_channel)
        
        # Dynamic threshold based on image statistics
        dark_threshold = max(30, int(l_mean - 0.8 * l_std))
        
        # Create mask for dark regions (potential chickens)
        _, dark_mask = cv2.threshold(l_channel, dark_threshold, 255, cv2.THRESH_BINARY_INV)
        
        # Use A and B channels to refine (chickens have specific color characteristics)
        # Chickens typically have brownish colors
        a_mask = cv2.inRange(a_channel, 120, 140)  # Slightly red-shifted
        b_mask = cv2.inRange(b_channel, 120, 140)  # Slightly yellow-shifted
        
        # Combine L channel with color information
        color_mask = cv2.bitwise_or(a_mask, b_mask)
        lab_mask = cv2.bitwise_and(dark_mask, color_mask)
        
        # If color-based approach fails, use just the dark regions
        if cv2.countNonZero(lab_mask) < 1000:
            lab_mask = dark_mask
        
        return lab_mask
    
    def _edge_based_segmentation(self, frame: np.ndarray) -> np.ndarray:
        """
        Segment chickens using edge detection and contour filling.
        
        Args:
            frame: Input frame
            
        Returns:
            Binary mask from edge-based segmentation
        """
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Canny edge detection with adaptive thresholds
        gray_mean = np.mean(blurred)
        lower_thresh = max(30, int(gray_mean * 0.5))
        upper_thresh = min(200, int(gray_mean * 1.5))
        
        edges = cv2.Canny(blurred, lower_thresh, upper_thresh)
        
        # Dilate edges to connect nearby edge pixels
        edges_dilated = cv2.dilate(edges, self.morph_kernel_medium, iterations=2)
        
        # Find contours and fill them
        contours, _ = cv2.findContours(edges_dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Create mask by filling contours of reasonable size
        edge_mask = np.zeros_like(gray)
        for contour in contours:
            area = cv2.contourArea(contour)
            if 500 < area < 20000:  # Reasonable chicken size
                cv2.fillPoly(edge_mask, [contour], 255)
        
        return edge_mask
    
    def _adaptive_threshold_segmentation(self, frame: np.ndarray) -> np.ndarray:
        """
        Segment using adaptive thresholding for local contrast variations.
        
        Args:
            frame: Input frame
            
        Returns:
            Binary mask from adaptive thresholding
        """
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply CLAHE to enhance local contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        # Adaptive thresholding with different block sizes
        adaptive1 = cv2.adaptiveThreshold(
            enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 5
        )
        
        adaptive2 = cv2.adaptiveThreshold(
            enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 8
        )
        
        # Combine different adaptive thresholds
        adaptive_mask = cv2.bitwise_or(adaptive1, adaptive2)
        
        return adaptive_mask
    
    def _combine_segmentation_masks(self, bg_mask: np.ndarray, lab_mask: np.ndarray, 
                                   edge_mask: np.ndarray, adaptive_mask: np.ndarray) -> np.ndarray:
        """
        Combine multiple segmentation masks with weighted fusion.
        
        Args:
            bg_mask: Background subtraction mask
            lab_mask: LAB color space mask
            edge_mask: Edge-based mask
            adaptive_mask: Adaptive threshold mask
            
        Returns:
            Combined binary mask
        """
        # Convert all masks to same type
        masks = [bg_mask, lab_mask, edge_mask, adaptive_mask]
        normalized_masks = []
        
        for mask in masks:
            if mask.dtype != np.uint8:
                mask = mask.astype(np.uint8)
            # Normalize to 0-1 range
            normalized_masks.append(mask / 255.0)
        
        # Adjust weights based on background subtractor warm-up
        if self.frames_processed < self.warmup_frames:
            # During warm-up, rely more on color and edge-based methods
            weights = [0.1, 0.4, 0.3, 0.2]  # bg, lab, edge, adaptive
        else:
            # After warm-up, use background subtraction more heavily
            weights = [0.3, 0.3, 0.2, 0.2]  # bg, lab, edge, adaptive
        
        combined = np.zeros_like(normalized_masks[0], dtype=np.float32)
        for mask, weight in zip(normalized_masks, weights):
            combined += weight * mask
        
        # Threshold the combined result
        _, combined_binary = cv2.threshold((combined * 255).astype(np.uint8), 127, 255, cv2.THRESH_BINARY)
        
        return combined_binary
    
    def _clean_segmentation_mask(self, mask: np.ndarray) -> np.ndarray:
        """
        Clean up the segmentation mask by removing noise and small artifacts.
        
        Args:
            mask: Raw segmentation mask
            
        Returns:
            Cleaned binary mask
        """
        # Remove small noise
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.morph_kernel_small)
        
        # Fill holes in chicken regions
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, self.morph_kernel_large)
        
        # Remove small blobs (< 500 pixels)
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        final_mask = np.zeros_like(cleaned)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area >= 500:  # Minimum chicken area
                cv2.fillPoly(final_mask, [contour], 255)
        
        return final_mask
    
    def _remove_infrastructure(self, frame: np.ndarray, chicken_mask: np.ndarray) -> np.ndarray:
        """
        Remove static infrastructure (feeders, walls) from chicken mask.
        
        Args:
            frame: Original frame
            chicken_mask: Initial chicken mask
            
        Returns:
            Cleaned chicken mask
        """
        # Convert to HSV for color filtering
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Remove red feeders
        red_mask1 = cv2.inRange(hsv, self.feeder_color_lower, self.feeder_color_upper)
        red_mask2 = cv2.inRange(hsv, np.array([170, 100, 100]), np.array([180, 255, 255]))
        feeder_mask = cv2.bitwise_or(red_mask1, red_mask2)
        
        # Dilate feeder mask to ensure complete removal
        feeder_mask = cv2.dilate(feeder_mask, self.morph_kernel_large, iterations=2)
        
        # Remove feeders from chicken mask
        cleaned_mask = cv2.bitwise_and(chicken_mask, cv2.bitwise_not(feeder_mask))
        
        # Remove objects that are too large (likely infrastructure)
        contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter contours by size and aspect ratio
        filtered_mask = np.zeros_like(cleaned_mask)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # Skip very small or very large areas
            if area < 500 or area > 50000:
                continue
            
            # Check aspect ratio (chickens shouldn't be too elongated)
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = max(w, h) / min(w, h)
            
            if aspect_ratio > 5:  # Skip very elongated objects (likely infrastructure)
                continue
            
            # Add valid contour to filtered mask
            cv2.fillPoly(filtered_mask, [contour], 255)
        
        return filtered_mask
    
    def _estimate_count(self, total_area: float) -> float:
        """
        Estimate chicken count from total foreground area.
        
        Args:
            total_area: Total chicken area in pixels
            
        Returns:
            Estimated chicken count
        """
        if total_area <= 0:
            return 0.0
        
        # Simple area-based estimation
        estimated_count = total_area / self.avg_chicken_area
        
        # Apply reasonable bounds
        estimated_count = max(0.0, min(estimated_count, 50.0))  # Max 50 chickens per frame
        
        return estimated_count
    
    def _apply_temporal_smoothing(self, count: float, area: float) -> Tuple[float, float]:
        """
        Apply temporal smoothing to reduce noise in estimates.
        
        Args:
            count: Current frame count estimate
            area: Current frame area
            
        Returns:
            Tuple of (smoothed_count, smoothed_area)
        """
        # Add to history
        self.count_history.append(count)
        self.area_history.append(area)
        
        # Calculate smoothed values
        smoothed_count = np.mean(self.count_history)
        smoothed_area = np.mean(self.area_history)
        
        return smoothed_count, smoothed_area
    
    def get_calibration_info(self) -> Dict[str, Any]:
        """
        Get information about calibration requirements.
        
        Returns:
            Dictionary with calibration information
        """
        return {
            "avg_chicken_area_pixels": self.avg_chicken_area,
            "calibration_requirements": {
                "camera_calibration": "Pixel-to-real-world mapping required",
                "ground_truth_counts": "Manual counts needed for validation",
                "chicken_size_distribution": "Measurements of actual chicken sizes needed",
                "lighting_conditions": "Consistent lighting or adaptive parameters required"
            },
            "assumptions": {
                "uniform_chicken_size": "Assumes chickens have similar sizes",
                "single_layer_flock": "Assumes chickens are not stacked vertically",
                "static_camera": "Assumes fixed camera position and angle",
                "consistent_lighting": "Assumes relatively stable lighting conditions"
            }
        }