# ParkSight viva questions

**What does the model predict?** It classifies each user-configured rectangle as empty or occupied. It does not locate parking spaces automatically.

**How are spaces configured?** As pixel-coordinate rectangles in JSON matched to the uploaded camera view.

**Why MobileNetV2?** It is a compact convolutional architecture that can be trained for this classification task. This project initializes it without pretrained weights and trains it on user-supplied data.

**Why OpenCV?** It decodes uploaded media, extracts video frames, crops configured regions, and draws prediction overlays.

**Why Streamlit?** It provides a local Python interface for image/video uploads, model selection, configuration, and results.

**Why SQLite?** It provides portable local storage for detection history without a separate database service.

**How is a zone chosen?** The zone with the highest number of predicted vacant spaces wins; availability percentage breaks ties.

**What accuracy does ParkSight achieve?** This publication makes no accuracy claim. Run the evaluation script on a separate held-out test set to obtain measurements for your model and data.
