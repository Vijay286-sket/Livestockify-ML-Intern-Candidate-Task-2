"""
CLI entry point for density-based chicken counting and weight estimation system.
"""
import argparse
import json
import os
from typing import Dict, Any

from src.detector import ChickenDensityDetector
from src.tracker import ChickenDensityTracker
from src.weight import ChickenDensityWeightEstimator
from src.video_utils import VideoProcessor


def analyze_video_density(video_path: str, output_dir: str = "outputs", 
                         fps_sample: float = None, avg_chicken_area: float = 2500.0) -> Dict[str, Any]:
    """
    Analyze video for chicken counting and weight estimation using density-based approach.
    
    This uses density-based analysis because individual object detection fails in dense
    poultry environments due to occlusion, scale variations, and low contrast.
    This approach is standard in real-world poultry analytics systems.
    
    Args:
        video_path: Path to input video
        output_dir: Directory for output files
        fps_sample: Sampling rate for processing
        avg_chicken_area: Average chicken area in pixels for count estimation
        
    Returns:
        Analysis results dictionary
    """
    print(f"Analyzing video: {video_path}")
    print(f"Parameters: fps_sample={fps_sample}, avg_chicken_area={avg_chicken_area}")
    print("Detection Method: Density-based analysis using classical computer vision")
    print("Reason: Individual object detection fails in dense poultry environments")
    
    # Initialize components with density-based approach
    detector = ChickenDensityDetector(avg_chicken_area=avg_chicken_area)
    tracker = ChickenDensityTracker()
    weight_estimator = ChickenDensityWeightEstimator(baseline_area=avg_chicken_area)
    video_processor = VideoProcessor(output_dir)
    
    # Get video info
    print("Reading video information...")
    video_info = video_processor.read_video_info(video_path)
    print(f"Video: {video_info['width']}x{video_info['height']}, {video_info['fps']:.1f} fps, "
          f"{video_info['frame_count']} frames, {video_info['duration_seconds']:.1f}s")
    
    # Sample frames for processing
    print("Sampling frames...")
    frames = video_processor.sample_frames(video_path, fps_sample)
    print(f"Processing {len(frames)} frames...")
    
    # Process frames with density-based analysis
    density_results_by_frame = {}
    
    for i, (frame_idx, frame) in enumerate(frames):
        if i % 50 == 0:
            print(f"Processing frame {i+1}/{len(frames)} (frame_idx: {frame_idx})")
        
        # Detect chicken density and individual objects (hybrid approach)
        density_result = detector.detect_chicken_density_with_objects(frame, frame_idx)
        
        # Track individual chickens for assignment requirements
        individual_detections = density_result.get('individual_detections', [])
        tracked_detections = tracker.track_individual_chickens(individual_detections, frame_idx)
        
        # Apply temporal tracking for density consistency
        tracked_result = tracker.track_density(density_result)
        
        # Estimate weights from density and individual objects
        weight_result = weight_estimator.estimate_flock_weight(tracked_result)
        
        # Add individual weight estimates for tracked objects
        for detection in tracked_detections:
            individual_weight = weight_estimator.estimate_individual_weight(detection)
            detection['weight_index'] = individual_weight
        
        # Combine all results
        combined_result = {
            **tracked_result, 
            **weight_result,
            'tracked_detections': tracked_detections
        }
        density_results_by_frame[frame_idx] = combined_result
    
    print(f"Density analysis complete. Processed {len(density_results_by_frame)} frames.")
    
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
    if counts:
        max_count = max(counts)
        avg_count = sum(counts) / len(counts)
        total_detections = sum(areas)
    else:
        max_count = avg_count = total_detections = 0
    
    if weight_indices:
        avg_weight_index = sum(weight_indices) / len(weight_indices)
        total_weight_index = avg_weight_index * avg_count
    else:
        avg_weight_index = total_weight_index = 0.0
    
    # Create annotated video
    print("Creating density-annotated video...")
    output_video_path = video_processor.create_density_annotated_video(
        video_path, density_results_by_frame
    )
    print(f"Annotated video created: {output_video_path}")
    
    # Get calibration and temporal statistics
    calibration_info = weight_estimator.get_calibration_requirements()
    temporal_stats = tracker.get_temporal_statistics()
    flock_stats = weight_estimator.get_flock_statistics()
    
    # Prepare comprehensive results
    results = {
        "video_info": video_info,
        "processing_params": {
            "fps_sample": fps_sample,
            "avg_chicken_area": avg_chicken_area,
            "detection_method": "density_based_classical_cv",
            "frames_processed": len(frames)
        },
        "counts": {
            "timestamps": timestamps,
            "chicken_counts": counts,
            "max_count": max_count,
            "avg_count": avg_count
        },
        "density_metrics": {
            "foreground_areas": areas,
            "avg_foreground_area": sum(areas) / len(areas) if areas else 0,
            "total_chicken_area": total_detections,
            "avg_area_per_chicken": avg_chicken_area
        },
        "weight_estimates": {
            "weight_indices_per_chicken": weight_indices,
            "avg_weight_index": avg_weight_index,
            "total_flock_weight_index": total_weight_index,
            "flock_statistics": flock_stats,
            "calibration_info": calibration_info
        },
        "temporal_analysis": temporal_stats,
        "methodology": {
            "approach": "density_based_segmentation",
            "rationale": "Individual object detection fails in dense poultry environments",
            "techniques": [
                "HSV and LAB color space segmentation",
                "Adaptive thresholding",
                "Morphological operations",
                "Infrastructure removal (red feeders)",
                "Temporal smoothing"
            ],
            "advantages": [
                "Robust to occlusion",
                "Handles scale variations",
                "Industry-standard approach",
                "No training required",
                "Explainable results"
            ],
            "limitations": [
                "Cannot track individual chickens",
                "Assumes uniform chicken size",
                "Sensitive to lighting changes",
                "Requires parameter tuning per environment"
            ]
        },
        "artifacts": {
            "annotated_video": output_video_path,
            "output_directory": output_dir
        },
        "summary": {
            "total_frames_analyzed": len(density_results_by_frame),
            "avg_chickens_detected": avg_count,
            "max_chickens_detected": max_count,
            "avg_weight_index_per_chicken": avg_weight_index,
            "total_flock_weight_index": total_weight_index,
            "processing_method": "density_based_classical_cv"
        }
    }
    
    # Save results to JSON
    results_path = os.path.join(output_dir, "density_analysis_results.json")
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Results saved: {results_path}")
    
    return results


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(description="Density-based Chicken Counting & Weight Estimation System")
    parser.add_argument("video_path", help="Path to input video file")
    parser.add_argument("--output-dir", default="outputs", help="Output directory")
    parser.add_argument("--fps-sample", type=float, help="Sampling rate (fps)")
    parser.add_argument("--avg-chicken-area", type=float, default=2500.0, 
                       help="Average chicken area in pixels for count estimation")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.video_path):
        print(f"Error: Video file not found: {args.video_path}")
        return 1
    
    try:
        results = analyze_video_density(
            args.video_path,
            args.output_dir,
            args.fps_sample,
            args.avg_chicken_area
        )
        
        print("\n=== Density-Based Analysis Complete ===")
        print(f"Max chicken count: {results['counts']['max_count']:.1f}")
        print(f"Average chicken count: {results['counts']['avg_count']:.1f}")
        print(f"Average weight index per chicken: {results['weight_estimates']['avg_weight_index']:.1f}")
        print(f"Total flock weight index: {results['weight_estimates']['total_flock_weight_index']:.1f}")
        print(f"Total chicken area detected: {results['density_metrics']['total_chicken_area']} pixels")
        print(f"Processing method: {results['summary']['processing_method']}")
        
        return 0
        
    except Exception as e:
        print(f"Error during analysis: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())