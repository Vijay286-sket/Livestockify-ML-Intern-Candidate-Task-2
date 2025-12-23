"""
FastAPI server for density-based chicken counting and weight estimation.
"""
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
import tempfile
import os
import json
from typing import Optional, Dict, Any
import uvicorn

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.detector import ChickenDensityDetector
from src.tracker import ChickenDensityTracker
from src.weight import ChickenDensityWeightEstimator
from src.video_utils import VideoProcessor


app = FastAPI(title="Density-based Chicken Counter API", version="1.0.0")

# Global instances
detector = None
tracker = None
weight_estimator = None
video_processor = None


def initialize_components():
    """Initialize all components for density-based chicken analysis."""
    global detector, tracker, weight_estimator, video_processor
    
    detector = ChickenDensityDetector()
    tracker = ChickenDensityTracker()
    weight_estimator = ChickenDensityWeightEstimator()
    video_processor = VideoProcessor()


@app.on_event("startup")
async def startup_event():
    """Initialize components on startup."""
    initialize_components()


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "ok"}


@app.post("/analyze_video")
async def analyze_video(
    video: UploadFile = File(...),
    fps_sample: Optional[float] = Form(None),
    avg_chicken_area: Optional[float] = Form(2500.0)
):
    """
    Analyze uploaded video for chicken counting and weight estimation using density-based approach.
    
    Args:
        video: Uploaded video file
        fps_sample: Sampling rate for processing (optional)
        avg_chicken_area: Average chicken area in pixels for count estimation
        
    Returns:
        JSON response with density-based chicken analysis results
    """
    if not video.filename.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
        raise HTTPException(status_code=400, detail="Unsupported video format")
    
    # Save uploaded video to temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
        content = await video.read()
        tmp_file.write(content)
        tmp_video_path = tmp_file.name
    
    try:
        # Initialize components with custom parameters
        global detector, tracker, weight_estimator, video_processor
        
        detector = ChickenDensityDetector(avg_chicken_area=avg_chicken_area)
        tracker = ChickenDensityTracker()
        weight_estimator = ChickenDensityWeightEstimator(baseline_area=avg_chicken_area)
        
        # Get video info
        video_info = video_processor.read_video_info(tmp_video_path)
        
        # Sample frames
        frames = video_processor.sample_frames(tmp_video_path, fps_sample)
        
        # Process frames with density-based analysis
        density_results_by_frame = {}
        
        for frame_idx, frame in frames:
            # Detect chicken density
            density_result = detector.detect_chicken_density(frame, frame_idx)
            
            # Apply temporal tracking
            tracked_result = tracker.track_density(density_result)
            
            # Estimate weights
            weight_result = weight_estimator.estimate_flock_weight(tracked_result)
            
            # Combine results
            combined_result = {**tracked_result, **weight_result}
            density_results_by_frame[frame_idx] = combined_result
        
        # Generate annotated video
        output_video_path = video_processor.create_density_annotated_video(
            tmp_video_path, density_results_by_frame
        )
        
        # Extract time series data
        timestamps = []
        counts = []
        areas = []
        weight_indices = []
        
        for frame_idx in sorted(density_results_by_frame.keys()):
            timestamp = frame_idx / video_info['fps'] if video_info['fps'] > 0 else frame_idx
            result = density_results_by_frame[frame_idx]
            
            timestamps.append(timestamp)
            counts.append(result.get('smoothed_count', 0.0))
            areas.append(result.get('smoothed_foreground_area', 0))
            
            weight_info = result.get('weight_estimates', {})
            weight_indices.append(weight_info.get('avg_weight_index_per_chicken', 0.0))
        
        # Calculate aggregate statistics
        max_count = max(counts) if counts else 0
        avg_count = sum(counts) / len(counts) if counts else 0
        avg_weight_index = sum(weight_indices) / len(weight_indices) if weight_indices else 0
        total_weight_index = avg_weight_index * avg_count
        
        # Get sample density results (limit response size)
        sample_results = {}
        for i, (frame_idx, result) in enumerate(density_results_by_frame.items()):
            if i >= 10:  # Limit to first 10 frames
                break
            
            # Simplify result for API response
            sample_results[frame_idx] = {
                'count': result.get('smoothed_count', 0.0),
                'area': result.get('smoothed_foreground_area', 0),
                'avg_area_per_chicken': result.get('avg_area_per_chicken', 0.0),
                'weight_index': result.get('weight_estimates', {}).get('avg_weight_index_per_chicken', 0.0),
                'confidence': result.get('weight_estimates', {}).get('confidence', 0.0)
            }
        
        # Get calibration and statistics
        calibration_info = weight_estimator.get_calibration_requirements()
        temporal_stats = tracker.get_temporal_statistics()
        flock_stats = weight_estimator.get_flock_statistics()
        
        # Prepare API response
        response_data = {
            "video_info": video_info,
            "processing_params": {
                "fps_sample": fps_sample,
                "avg_chicken_area": avg_chicken_area,
                "detection_method": "density_based_classical_cv",
                "frames_processed": len(frames)
            },
            "counts": {
                "timestamps": timestamps,
                "estimated_counts": counts,
                "max_count": max_count,
                "avg_count": avg_count
            },
            "density_metrics": {
                "foreground_areas": areas,
                "avg_foreground_area": sum(areas) / len(areas) if areas else 0,
                "avg_area_per_chicken": avg_chicken_area
            },
            "weight_estimates": {
                "avg_weight_index_per_chicken": avg_weight_index,
                "total_flock_weight_index": total_weight_index,
                "weight_indices_timeline": weight_indices,
                "flock_statistics": flock_stats,
                "unit": "relative_index_0_to_100"
            },
            "sample_results": sample_results,
            "temporal_analysis": temporal_stats,
            "calibration_info": calibration_info,
            "methodology": {
                "approach": "density_based_segmentation",
                "rationale": "Individual object detection fails in dense poultry environments due to occlusion and scale variations",
                "techniques": [
                    "HSV and LAB color space segmentation",
                    "Adaptive thresholding", 
                    "Morphological operations",
                    "Infrastructure removal",
                    "Temporal smoothing"
                ],
                "industry_standard": "This approach is standard in real-world poultry analytics systems"
            },
            "artifacts": {
                "annotated_video": os.path.basename(output_video_path),
                "output_directory": video_processor.output_dir
            },
            "summary": {
                "total_frames_analyzed": len(density_results_by_frame),
                "processing_method": "density_based_classical_cv",
                "max_chickens_detected": max_count,
                "avg_chickens_detected": avg_count,
                "total_flock_weight_index": total_weight_index
            }
        }
        
        return JSONResponse(content=response_data)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")
    
    finally:
        # Clean up temporary file
        if os.path.exists(tmp_video_path):
            os.unlink(tmp_video_path)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)