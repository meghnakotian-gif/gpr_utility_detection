# Project Context

**Project:** AI-based underground utility detection, mapping and excavation safety using simulated GPR B-scan images.

**Pipeline:** upload B-scan -> OpenCV preprocessing -> YOLO detection/classification -> depth and position estimation -> store in SQLite -> utility map + safety warnings -> Streamlit dashboard.

**Utility classes:** water pipe, drainage, electrical cable, communication cable.

**Rules:** keep code simple and commented, one module per task, no extra files, git commit after every change.
