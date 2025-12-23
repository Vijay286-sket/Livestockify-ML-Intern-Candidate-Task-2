"""
Video processing utilities for bird counting system.
"""
import cv2
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
import os


class VideoProcessor:
    """Video processing utilities for bird analysis."""
    
    def __init__(self, output_dir: str = "outputs"):
        """
        Initialize video processor.
        
        Args:
            output_dir: Directory to save output files
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
    def read_video_info(self, video_path: str) -> Dict[str, Any]:
        """
        Read basic video information.
        
        Args:
            video_path: Path to input video
            
        Returns:
            Dictionary with video metadata
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        info = {
            'fps': cap.get(cv2.CAP_PROP_FPS),
            'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'duration_seconds': 0
        }
        
        if info['fps'] > 0:
            info['duration_seconds'] = info['frame_count'] / info['fps']
        
        cap.release()
        return info
    
    def sample_frames(self, video_path: str, fps_sample: Optional[float] = None) -> List[Tuple[int, np.ndarray]]:
        """
        Sample frames from video at specified rate.
        
        Args:
            video_path: Path to input video
            fps_sample: Target sampling rate (None = use original fps)
            
        Returns:
            List of (frame_index, frame) tuples
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        
        if fps_sample is None:
            fps_sample = original_fps
        
        # Calculate frame skip interval
        skip_interval = max(1, int(original_fps / fps_sample))
        
        frames = []
        frame_idx = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            if frame_idx % skip_interval == 0:
                frames.append((frame_idx, frame.copy()))
            
            frame_idx += 1
        
        cap.release()
        return frames
    
    def create_density_annotated_video(self, video_path: str, density_results_by_frame: Dict[int, Dict[str, Any]], 
                                      output_filename: str = "density_annotated.mp4") -> str:
        """
        Create annotated video with density masks and counts.
        
        Args:
            video_path: Path to input video
            density_results_by_frame: Frame index -> density analysis results
            output_filename: Name of output video file
            
        Returns:
            Path to created annotated video
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Setup output video writer
        output_path = os.path.join(self.output_dir, output_filename)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_idx = 0
        
        # Get sorted list of processed frames for interpolation
        processed_frames = sorted(density_results_by_frame.keys())
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Get density result for this frame (interpolate if not directly processed)
            density_result = self._get_interpolated_density_result(
                frame_idx, density_results_by_frame, processed_frames
            )
            
            # Annotate frame with density information
            annotated_frame = self._annotate_density_frame(frame, density_result, frame_idx)
            
            out.write(annotated_frame)
            frame_idx += 1
        
        cap.release()
        out.release()
        
    
    def _get_interpolated_density_result(self, frame_idx: int, 
                                        density_results_by_frame: Dict[int, Dict[str, Any]], 
                                        processed_frames: List[int]) -> Dict[str, Any]:
        """
        Get interpolated density result for a frame.
        
        Args:
            frame_idx: Current frame index
            density_results_by_frame: Dictionary of frame -> density results
            processed_frames: Sorted list of processed frame indices
            
        Returns:
            Interpolated density result for the frame
        """
        if frame_idx in density_results_by_frame:
            return density_results_by_frame[frame_idx]
        
        if not processed_frames:
            return self._get_empty_density_result()
        
        # Find nearest processed frame
        if frame_idx < processed_frames[0]:
            return density_results_by_frame[processed_frames[0]]
        elif frame_idx > processed_frames[-1]:
            return density_results_by_frame[processed_frames[-1]]
        else:
            # Find the closest processed frame
            closest_frame = min(processed_frames, key=lambda x: abs(x - frame_idx))
            return density_results_by_frame[closest_frame]
    
    def _get_empty_density_result(self) -> Dict[str, Any]:
        """Get empty density result for frames with no data."""
        return {
            'chicken_mask': None,
            'smoothed_count': 0.0,
            'smoothed_foreground_area': 0,
            'avg_area_per_chicken': 0.0,
            'weight_estimates': {
                'avg_weight_index_per_chicken': 0.0,
                'total_flock_weight_index': 0.0,
                'confidence': 0.0
            }
        }
    
    def _annotate_density_frame(self, frame: np.ndarray, density_result: Dict[str, Any], 
                               frame_idx: int) -> np.ndarray:
        """
        Annotate frame with density information and individual bounding boxes.
        
        Args:
            frame: Input frame
            density_result: Density analysis result
            frame_idx: Frame index
            
        Returns:
            Annotated frame
        """
        annotated = frame.copy()
        
        # Get density information
        chicken_mask = density_result.get('chicken_mask')
        count = density_result.get('smoothed_count', 0.0)
        total_area = density_result.get('smoothed_foreground_area', 0)
        avg_area = density_result.get('avg_area_per_chicken', 0.0)
        
        # Get individual detections with tracking IDs
        tracked_detections = density_result.get('tracked_detections', [])
        
        # Get weight information
        weight_info = density_result.get('weight_estimates', {})
        avg_weight = weight_info.get('avg_weight_index_per_chicken', 0.0)
        total_weight = weight_info.get('total_flock_weight_index', 0.0)
        confidence = weight_info.get('confidence', 0.0)
        
        # Overlay chicken density mask (semi-transparent)
        if chicken_mask is not None and chicken_mask.size > 0:
            # Create colored mask overlay
            mask_colored = np.zeros_like(annotated)
            mask_colored[chicken_mask > 0] = [0, 255, 0]  # Green for chicken areas
            
            # Apply semi-transparent overlay
            alpha = 0.2
            annotated = cv2.addWeighted(annotated, 1 - alpha, mask_colored, alpha, 0)
        
        # Draw individual bounding boxes with tracking IDs (assignment requirement)
        for detection in tracked_detections:
            x1, y1, x2, y2 = detection['bbox']
            track_id = detection.get('track_id', -1)
            conf = detection.get('confidence', 0.0)
            weight_idx = detection.get('weight_index', 0.0)
            
            # Use different colors for different tracks
            colors = [(255, 0, 0), (0, 255, 255), (255, 0, 255), (255, 255, 0), 
                     (0, 128, 255), (255, 128, 0), (128, 255, 0), (128, 0, 255)]
            color = colors[track_id % len(colors)]
            
            # Draw bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
            
            # Draw tracking ID and info
            label = f"ID:{track_id} C:{conf:.2f} W:{weight_idx:.1f}"
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(annotated, (x1, y1 - label_h - 10), (x1 + label_w + 5, y1), color, -1)
            cv2.putText(annotated, label, (x1 + 2, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Add comprehensive information overlay
        annotated = self._add_density_overlay(
            annotated, count, total_area, avg_area, avg_weight, total_weight, confidence, frame_idx, len(tracked_detections)
        )
        
        return annotated
    
    def _add_density_overlay(self, frame: np.ndarray, count: float, total_area: int, 
                            avg_area: float, avg_weight: float, total_weight: float, 
                            confidence: float, frame_idx: int, num_tracked: int = 0) -> np.ndarray:
        """Add comprehensive density information overlay."""
        annotated = frame.copy()
        
        # Prepare text information
        count_text = f"Chicken Count: {count:.1f}"
        tracked_text = f"Tracked Objects: {num_tracked}"
        area_text = f"Total Area: {total_area} px"
        avg_area_text = f"Avg Area/Chicken: {avg_area:.0f} px"
        weight_text = f"Avg Weight Index: {avg_weight:.1f}"
        total_weight_text = f"Total Weight Index: {total_weight:.1f}"
        confidence_text = f"Confidence: {confidence:.2f}"
        frame_text = f"Frame: {frame_idx}"
        method_text = "Method: Hybrid Density + Tracking"
        
        # Create larger background for comprehensive info
        overlay_height = 280
        overlay_width = 650
        cv2.rectangle(annotated, (10, 10), (overlay_width, overlay_height), (0, 0, 0), -1)
        cv2.rectangle(annotated, (10, 10), (overlay_width, overlay_height), (0, 255, 0), 3)
        
        # Add text with different colors and sizes
        y_offset = 35
        line_spacing = 28
        
        # Main count (largest)
        cv2.putText(annotated, count_text, (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        y_offset += line_spacing + 5
        
        # Tracking info (important for assignment)
        cv2.putText(annotated, tracked_text, (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        y_offset += line_spacing
        
        # Weight information (medium)
        cv2.putText(annotated, weight_text, (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        y_offset += line_spacing
        
        cv2.putText(annotated, total_weight_text, (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        y_offset += line_spacing
        
        # Area information (smaller)
        cv2.putText(annotated, area_text, (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        y_offset += line_spacing - 5
        
        cv2.putText(annotated, avg_area_text, (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        y_offset += line_spacing - 5
        
        # Confidence and method
        cv2.putText(annotated, confidence_text, (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        y_offset += line_spacing - 5
        
        cv2.putText(annotated, frame_text, (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        y_offset += line_spacing - 10
        
        cv2.putText(annotated, method_text, (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 200, 255), 1)
        
        return annotated
    
    def _get_interpolated_count(self, frame_idx: int, counts_by_frame: Dict[int, int], 
                               processed_frames: List[int]) -> int:
        """
        Get interpolated count for a frame, using nearest processed frame.
        
        Args:
            frame_idx: Current frame index
            counts_by_frame: Dictionary of frame -> count
            processed_frames: Sorted list of processed frame indices
            
        Returns:
            Interpolated count for the frame
        """
        if frame_idx in counts_by_frame:
            return counts_by_frame[frame_idx]
        
        if not processed_frames:
            return 0
        
        # Find nearest processed frame
        if frame_idx < processed_frames[0]:
            return counts_by_frame[processed_frames[0]]
        elif frame_idx > processed_frames[-1]:
            return counts_by_frame[processed_frames[-1]]
        else:
            # Find the closest processed frame
            closest_frame = min(processed_frames, key=lambda x: abs(x - frame_idx))
            return counts_by_frame[closest_frame]
    
    def _annotate_frame(self, frame: np.ndarray, detections: List[Dict[str, Any]], 
                       bird_count: int, frame_idx: int) -> np.ndarray:
        """
        Annotate single frame with detections and metadata.
        
        Args:
            frame: Input frame
            detections: List of detections for this frame
            bird_count: Total bird count
            frame_idx: Current frame index
            
        Returns:
            Annotated frame
        """
        annotated = frame.copy()
        
        # Draw bounding boxes and labels
        for detection in detections:
            x1, y1, x2, y2 = detection['bbox']
            track_id = detection.get('track_id', -1)
            confidence = detection['confidence']
            weight_index = detection.get('weight_index', 0.0)
            
            # Draw bounding box with thicker lines
            color = self._get_track_color(track_id)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 4)  # Thicker box
            
            # Prepare label text
            label_parts = []
            if track_id >= 0:
                label_parts.append(f"ID:{track_id}")
            label_parts.append(f"Conf:{confidence:.2f}")
            if weight_index > 0:
                label_parts.append(f"W:{weight_index:.1f}")
            
            label = " ".join(label_parts)
            
            # Draw label background with larger font
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(annotated, (x1, y1 - label_h - 15), (x1 + label_w + 10, y1), color, -1)
            
            # Draw label text with larger font
            cv2.putText(annotated, label, (x1 + 5, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Add count and frame info overlay
        annotated = self._add_count_overlay(annotated, bird_count, frame_idx)
        
        return annotated
    
    def _add_count_overlay(self, frame: np.ndarray, bird_count: int, frame_idx: int) -> np.ndarray:
        """Add count and frame information overlay."""
        annotated = frame.copy()
        
        # Count overlay with larger, more visible text
        count_text = f"Chicken Count: {bird_count}"
        frame_text = f"Frame: {frame_idx}"
        strategy_text = "Strategy: Foreground Objects"
        
        # Draw larger background for text
        cv2.rectangle(annotated, (10, 10), (500, 120), (0, 0, 0), -1)
        cv2.rectangle(annotated, (10, 10), (500, 120), (0, 255, 0), 3)  # Green border
        
        # Draw text with larger font
        cv2.putText(annotated, count_text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        cv2.putText(annotated, frame_text, (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(annotated, strategy_text, (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
        
        return annotated
    
    def _get_track_color(self, track_id: int) -> Tuple[int, int, int]:
        """Get consistent color for track ID."""
        if track_id < 0:
            return (128, 128, 128)  # Gray for untracked
        
        # Generate consistent colors based on track ID
        np.random.seed(track_id)
        color = tuple(np.random.randint(0, 255, 3).tolist())
        return color