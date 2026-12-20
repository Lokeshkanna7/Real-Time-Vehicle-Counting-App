# FlowCount — YOLOv5 Video Analytics

**Computer vision · Flask · OpenCV · PyTorch**

A prototype that accepts uploaded video, detects vehicles with pretrained YOLOv5s and reports detection counts grouped into auto and heavy categories. It also exposes a sampled annotated video stream.

## HTTP interface

| Method and path | Input | Output |
|---|---|---|
| GET / | None | Upload page |
| POST / | Multipart file field named file | HTML results with grouped totals |
| GET /video_feed/&lt;filename&gt; | Saved filename | Multipart JPEG stream |

No login guard is implemented. An empty filename redirects. The two missing templates prevent complete HTML responses. Use an isolated environment and review the Torch Hub dependency before import.

For a 20-frame clip with the same car visible throughout, four sampled frames can contribute four detections of that car. A unique-vehicle benchmark needs identities or crossing annotations.

Run `python -m unittest discover -s tests` for an offline label-mapping check. It extracts the pure function without loading model weights.

## Architecture

```mermaid
flowchart TD
 A[MP4 AVI MOV upload] --> B[Flask upload handler]
 B --> C[OpenCV video capture]
 C --> D[Every fifth frame]
 D --> E[YOLOv5s inference]
 E --> F[Class mapping]
 F --> G[Detection totals]
 C --> H[Every tenth frame]
 H --> I[YOLO annotations]
 I --> J[JPEG multipart stream]
```

## Implementation

- Auto labels: car, motorcycle and van; heavy labels: truck and bus.
- The processing function increments a counter for every matching detection on sampled frames.
- The separate streaming function annotates sampled frames and encodes them as JPEG.
- Model loading uses torch.hub with the Ultralytics YOLOv5 repository.

## Files

- [vehicle_counter_app.py](vehicle_counter_app.py): Flask routes, detection and streaming.
- [traffic_analysis.ipynb](traffic_analysis.ipynb): companion analysis.

## Running and prerequisites

Python, Flask, PyTorch, OpenCV and the YOLOv5 runtime dependencies are required. Model weights may need network access. The repository root does not contain the required templates/index.html and templates/results.html files. Restore these templates before attempting a full web application run.

```bash
python vehicle_counter_app.py
```

## Limitations

The counts are sampled frame detections, not unique vehicles: the same vehicle can be counted repeatedly. No tracking, line-crossing logic, accuracy benchmark or measured frame rate is established. The development server uses debug mode; it is not suitable for public deployment. Upload storage, filename collisions and route validation need further review. The application was not executed during this documentation update.

[Lokesh Kanna Rajaram](https://github.com/Lokeshkanna7) · [LinkedIn](https://www.linkedin.com/in/lokeshkannarajaram/) · [Portfolio](https://lokeshkanna7.github.io/Lokesh-kanna-rajaram/)
