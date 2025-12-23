# Chicken Counting & Weight Estimation System

A production-ready prototype for detecting, tracking, and counting chickens in poultry CCTV video with relative weight estimation. Built to demonstrate end-to-end ML pipeline capabilities while clearly documenting real-world limitations.

## 🚨 IMPORTANT: Detection Strategy & Limitations

### Why COCO-Pretrained Models Fail on Dense Poultry CCTV

This system uses **Strategy A (Foreground Objects)** because COCO-pretrained YOLO models do not reliably detect chickens in dense poultry environments due to:

1. **Training Data Mismatch**: COCO dataset lacks dense poultry farm scenarios
2. **Perspective Differences**: Top-view poultry cameras vs. typical COCO image viewpoints  
3. **Dense Occlusions**: Flocking behavior creates unusual shapes and heavy occlusions
4. **Environmental Factors**: Lighting, texture, and background conditions differ significantly
5. **Misclassification Patterns**: Chickens are frequently detected as "umbrellas", "people", "fire hydrants", etc.

### Current Detection Approach (Strategy A)

**Foreground Object Strategy**: Accept all confident foreground detections as potential chickens after excluding obviously non-chicken classes (vehicles, electronics, infrastructure).

**Justification**:
- In poultry-only environments, most moving objects are likely chickens
- False positives filtered by size, shape, and temporal consistency  
- Provides working baseline while highlighting need for custom training
- Demonstrates complete pipeline functionality

**Excluded Classes**: Vehicles, electronics, infrastructure (stationary objects)
**Included Classes**: All other detections passing size/shape validation

## 🏭 Production Requirements

**For production accuracy, this system requires**:

1. **Custom Dataset Collection**:
   - Dense poultry farm video footage
   - Multiple camera angles and lighting conditions
   - Annotated ground truth for chicken locations

2. **Model Fine-tuning**:
   - Fine-tune YOLOv8 on poultry-specific dataset
   - Or train custom detection model from scratch
   - Optimize for top-view, dense flock scenarios

3. **Camera Calibration**:
   - Distance and angle calibration for size estimation
   - Multi-camera setup for 3D analysis
   - Lighting condition normalization

## Features

- **Chicken Detection**: Foreground object strategy with size/shape validation
- **Multi-Object Tracking**: ByteTrack integration for stable track IDs
- **Chicken Counting**: Accurate count over time using unique track IDs
- **Weight Estimation**: Visual proxy for relative weight assessment
- **Video Annotation**: Generates annotated output videos
- **REST API**: FastAPI service for integration
- **CLI Interface**: Command-line tool for batch processing

## Detection Strategy Details

### Foreground Object Approach

The system treats all confident foreground detections as potential chickens because:

```python
# COCO models misclassify chickens as various objects:
# - Umbrellas (common in top-view due to shape similarity)
# - People (body shape confusion)  
# - Fire hydrants (size/shape similarity)
# - Chairs, potted plants, etc.

# Strategy: Accept all detections except clearly non-chicken classes
excluded_classes = {
    # Vehicles (unlikely in poultry barn)
    1, 2, 3, 4, 5, 6, 7, 8,  # bicycle, car, motorcycle, etc.
    # Infrastructure (stationary objects)  
    9, 10, 11, 12, 13,  # traffic light, fire hydrant, etc.
    # Electronics (mostly stationary)
    62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 78, 79
}
```

### Size & Shape Validation

```python
# Chicken size constraints (adjust based on camera setup)
min_chicken_area = 800      # Minimum pixels for a chicken
max_chicken_area = 25000    # Maximum pixels for a chicken  
min_dimension = 20          # Minimum width or height
max_dimension = 300         # Maximum width or height
aspect_ratio_range = 0.2 to 5.0  # Prevent extremely elongated detections
```

## Tracking Logic

The system uses **YOLOv8's built-in ByteTrack** implementation optimized for dense environments:

1. **Detection Association**: IoU-based matching between detections and existing tracks
2. **Track Persistence**: Tracks remain active for 60 frames after last detection (increased for dense environments)
3. **ID Consistency**: Minimizes ID switches through robust association
4. **Occlusion Handling**: Maintains tracks during temporary occlusions in dense flocks

**Key Parameters**:
- `conf_thresh`: Detection confidence threshold (default: 0.15, lowered for dense environments)
- `iou_thresh`: IoU threshold for track association (default: 0.4, lowered for dense tracking)

## Counting Strategy

Chicken counting uses **unique active track IDs** to avoid double counting:

1. Each detected chicken gets a unique track ID
2. Count = number of active tracks at each timestamp
3. Tracks are considered active if seen within last 60 frames
4. Time series output: `timestamp → chicken_count`

This approach handles:
- Chickens entering/leaving the frame
- Temporary occlusions in dense flocks
- Camera motion or lighting changes

## Weight Estimation (Relative Index Only)

**CRITICAL**: The system provides a **relative weight index**, NOT actual grams.

### Weight Index Calculation

```python
weight_index = (
    0.6 * normalized_bbox_area +      # Primary: larger chickens appear bigger
    0.2 * compactness_score +         # Secondary: body shape (chickens are compact)  
    0.1 * detection_confidence +      # Tertiary: detection quality
    0.1 * likelihood_weight           # Quaternary: class likelihood (bird > umbrella)
) * 100
```

### Visual Features Used
- **Bounding Box Area**: Primary size indicator (60% weight)
- **Compactness**: Body shape compactness (20% weight)
- **Detection Confidence**: Quality of detection (10% weight)
- **Class Likelihood**: Boost for likely chicken classes (10% weight)

### Why Not Real Grams?

Real weight estimation requires:
1. **Camera Calibration**: Distance, perspective, lens distortion correction
2. **Reference Data**: Known weights for same breed/age/gender chickens
3. **Environmental Correction**: Lighting, background, pose normalization
4. **Breed-Specific Models**: Growth curves and weight ranges
5. **Temporal Factors**: Feeding time, activity level variations

## Calibration Requirements for Grams

To convert weight indices to actual grams, you need:

| Requirement | Description |
|-------------|-------------|
| **Camera Calibration** | Distance from camera to floor, lens distortion, viewing angle correction |
| **Reference Weights** | Known weights for sample chickens of same breed, age, and gender |
| **Environmental Factors** | Lighting conditions, floor texture, background contrast normalization |
| **Pose Correction** | Chicken orientation, posture, and movement correction factors |
| **Breed-Specific Data** | Growth curves, weight ranges, and body proportions for specific breeds |
| **Gender/Age Factors** | Separate models for roosters vs hens, chicks vs adults |
| **Conversion Model** | `weight_grams = f(weight_index, breed, age, gender, camera_params)` |
| **Validation Data** | Ground truth weights measured on scale for model validation |
| **Temporal Factors** | Feeding time, activity level, and daily weight variation patterns |

## Installation & Setup

### Prerequisites
- Python 3.12+
- Virtual environment (recommended)

### Setup Instructions

1. **Create Virtual Environment**:
```bash
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac
```

2. **Install Dependencies**:
```bash
cd bird_counter
pip install -r requirements.txt
```

3. **Download YOLOv8 Model** (automatic on first run):
The system will automatically download `yolov8n.pt` on first use.

## Usage

### CLI Interface

**Basic Usage**:
```bash
python main.py path/to/video.mp4
```

**With Parameters**:
```bash
python main.py video.mp4 --fps-sample 5 --conf-thresh 0.6 --iou-thresh 0.7 --output-dir results
```

**Parameters**:
- `--fps-sample`: Processing frame rate (default: original fps)
- `--conf-thresh`: Detection confidence threshold (default: 0.5)
- `--iou-thresh`: Tracking IoU threshold (default: 0.7)
- `--output-dir`: Output directory (default: "outputs")

### FastAPI Server

**Start Server**:
```bash
python -m src.api
# or
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

**API Endpoints**:

1. **Health Check**:
```bash
curl http://localhost:8000/health
```

2. **Analyze Video**:
```bash
curl -X POST "http://localhost:8000/analyze_video" \
  -F "video=@path/to/video.mp4" \
  -F "fps_sample=5" \
  -F "conf_thresh=0.5" \
  -F "iou_thresh=0.7"
```

**Example Response**: See `sample_api_response.json`

## Output Files

The system generates:

1. **`annotated_output.mp4`**: Video with bounding boxes, track IDs, and counts
2. **`analysis_results.json`**: Complete analysis results
3. **Console logs**: Processing progress and summary statistics

## Project Structure

```
bird_counter/
├── main.py              # CLI entry point
├── src/
│   ├── detector.py      # YOLOv8 bird detection
│   ├── tracker.py       # ByteTrack integration
│   ├── weight.py        # Weight estimation logic
│   ├── video_utils.py   # Video processing utilities
│   └── api.py           # FastAPI server
├── outputs/             # Generated output files
├── requirements.txt     # Python dependencies
├── README.md           # This file
└── sample_api_response.json  # Example API response
```

## Performance Notes

- **CPU Optimized**: Runs efficiently on CPU-only systems
- **Memory Efficient**: Processes video frame-by-frame
- **Scalable**: Adjustable sampling rate for speed vs accuracy trade-off
- **Production Ready**: Clean error handling and logging

## Limitations

1. **Weight Estimation**: Provides relative indices, not absolute weights
2. **Bird Class Only**: Detects generic "bird" class from COCO dataset
3. **Fixed Camera**: Optimized for stationary camera setups
4. **Lighting Dependent**: Performance varies with lighting conditions

## Future Improvements

- Custom bird detection model trained on poultry data
- Real-time processing capabilities
- Advanced weight calibration with reference measurements
- Multi-camera support for 3D analysis
- Integration with farm management systems
```bash
python main.py video.mp4 --fps-sample 2 --conf-thresh 0.15 --output-dir results
```

**Parameters**:
- `--fps-sample`: Processing frame rate (default: original fps)
- `--conf-thresh`: Confidence threshold for foreground objects (default: 0.15)
- `--iou-thresh`: Tracking IoU threshold for dense environments (default: 0.4)
- `--output-dir`: Output directory (default: "outputs")

### FastAPI Server

**Start Server**:
```bash
python -m src.api
# or
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

**API Endpoints**:

1. **Health Check**:
```bash
curl http://localhost:8000/health
```

2. **Analyze Video**:
```bash
curl -X POST "http://localhost:8000/analyze_video" \
  -F "video=@path/to/video.mp4" \
  -F "fps_sample=2" \
  -F "conf_thresh=0.15" \
  -F "iou_thresh=0.4"
```

**Example Response**: See `sample_api_response.json`

## Output Files

The system generates:

1. **`annotated_output.mp4`**: Video with bounding boxes, track IDs, and counts
2. **`analysis_results.json`**: Complete analysis results with detection strategy info
3. **Console logs**: Processing progress and summary statistics

## Project Structure

```
bird_counter/
├── main.py              # CLI entry point
├── src/
│   ├── detector.py      # Chicken detection (foreground object strategy)
│   ├── tracker.py       # ByteTrack integration for dense environments
│   ├── weight.py        # Weight estimation logic
│   ├── video_utils.py   # Video processing utilities
│   └── api.py           # FastAPI server
├── outputs/             # Generated output files
├── requirements.txt     # Python dependencies
├── README.md           # This file
└── sample_api_response.json  # Example API response
```

## Performance Notes

- **CPU Optimized**: Runs efficiently on CPU-only systems
- **Memory Efficient**: Processes video frame-by-frame
- **Scalable**: Adjustable sampling rate for speed vs accuracy trade-off
- **Dense Environment Optimized**: Lower thresholds and longer track persistence

## Engineering Limitations & Assumptions

### Current Limitations

1. **Detection Accuracy**: Relies on foreground object strategy due to COCO model limitations
2. **Weight Estimation**: Provides relative indices only, not absolute weights
3. **Single Camera**: Optimized for single top-view camera setups
4. **Environmental Sensitivity**: Performance varies with lighting and background conditions
5. **Dense Flock Challenges**: Occlusions and overlapping chickens reduce accuracy

### Key Assumptions

1. **Poultry-Only Environment**: Most moving objects are assumed to be chickens
2. **Stable Camera**: Fixed camera position and angle
3. **Consistent Lighting**: Relatively stable lighting conditions
4. **Size Constraints**: Chickens fall within defined pixel size ranges
5. **Foreground Motion**: Chickens are the primary moving objects in the scene

## Production Deployment Recommendations

### Immediate Improvements (Engineering)

1. **Adaptive Thresholds**: Dynamic confidence adjustment based on scene analysis
2. **Multi-Camera Fusion**: Combine multiple camera views for better coverage
3. **Background Subtraction**: Add motion-based filtering to reduce false positives
4. **Temporal Filtering**: Smooth counts over time windows to reduce noise

### Long-term Improvements (ML/Data)

1. **Custom Dataset**: Collect and annotate poultry-specific training data
2. **Domain Adaptation**: Fine-tune models on poultry farm environments  
3. **3D Analysis**: Stereo cameras for depth-based size estimation
4. **Behavioral Modeling**: Incorporate chicken movement patterns
5. **Real-time Optimization**: Edge deployment with model quantization

## Summary

This system demonstrates a complete end-to-end ML pipeline for poultry analytics while clearly documenting the limitations of using general-purpose models in specialized domains. The foreground object strategy provides a working baseline that highlights both the potential and the challenges of computer vision in agricultural applications.

**Key Takeaway**: While this prototype works end-to-end on the provided dataset, production deployment requires domain-specific model training and comprehensive calibration for accurate results.