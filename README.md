# SAM Lane Segmenter - With Polygon Cut Tool

This project is an **interactive annotation tool** built with [Gradio](https://gradio.app/) and [Segment Anything (SAM)](https://github.com/facebookresearch/segment-anything).  ntersection-marking
It allows you to **create and refine lane segmentation masks** (e.g., mid-lane, side-lane, intersection markings) using point-based prompts, region growing, and polygon cutting.  
Masks can be saved per class and accumulated into a dataset for training semantic segmentation models.

---

##  Features

- 🔹 Load a dataset of images for annotation.
- 🔹 Interactive point-based segmentation using Meta’s **Segment Anything Model (SAM)**.
- 🔹 **Add to existing masks** or overwrite them.
- 🔹 **Remove mode** – mark points as background.
- 🔹 **Polygon cut tool** – cut out unwanted mask regions.
- 🔹 Adjustable **minimum area filter** for mask cleaning.
- 🔹 Automatic **gap filling** with adaptive morphological kernels.
- 🔹 Save masks to class-specific folders (e.g., `masks/mid-lane`, `masks/side-lane`, etc.).
- 🔹 Real-time preview of:
  - Input image  
  - Current mask  
  - Overlay (image + mask)  

---

## Dataset Structure

The tool expects a dataset folder with this structure:

```
dataset/
 ├── images/                     # input RGB images
 │    ├── img1.jpg
 │    ├── img2.png
 │    └── ...
 └── masks/                      # generated automatically
      ├── class1/
      │    ├── img1.jpg_class1.png
      │    └── ...
      ├── class2/
      └── class3/
```

---

##  Usage

Run the Gradio app:

```bash
python3 segmenter.py
```

Gradio will start a local server (default: `http://127.0.0.1:7860/`) where you can interact with the UI.

---

The classes can me modified in the code at this line

```
available_classes =
```


##  UI Overview

### Controls
- **Dataset Folder**: Path to your dataset (containing `images/`).
- **Select Image**: Choose an image to annotate.
- **Select Class**: Choose between `mid-lane`, `side-lane`, or `intersection-marking`.
- **Remove Mode**: Enable to mark background clicks.
- **Polygon Cut Mode**: Draw a polygon and cut it from the mask.
- **Min/Max Kernel Size**: Adjusts mask filling depending on where you click in the image.
- **Min Region Area**: Filters out small noisy regions.

### Actions
- **Save Mask**: Save current mask for the selected class.
- **Add to Existing Mask**: Merge with already saved mask for the class.
- **Reset Clicks**: Clear click history.
- **Clear Mask Output**: Remove current mask visualization.
- **Apply Polygon Cut**: Cut selected polygon area from the mask.

---

## 🖼️ Example Workflow

1. Load dataset folder.  
2. Select an image and a class .  
3. Click on the image:
   - Normal click → foreground point.  
   - With "Remove Mode" enabled → background point.  
4. Adjust sliders (`min area`, `kernel sizes`) if needed.  
5. Save or add to existing mask.  
6. Optionally, cut out unwanted parts with polygon mode.  
7. Repeat for all images.


## 📜 License

This project is for research and educational purposes.  
Segment Anything is licensed under the [Apache 2.0 License](https://github.com/facebookresearch/segment-anything/blob/main/LICENSE).