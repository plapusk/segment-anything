import gradio as gr
import torch
import numpy as np
import cv2
from segment_anything import sam_model_registry, SamPredictor
import os
from PIL import Image

# Load model
sam_checkpoint = "sam_vit_b_01ec64.pth"
model_type = "vit_b"
device = "cuda" if torch.cuda.is_available() else "cpu"

sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
sam.to(device)
predictor = SamPredictor(sam)

# Global state
current_image = None
image_list = []
image_dict = {}
dataset_folder = "/home/plapusk/Documents/Licenta/Trainer_labels/dataset"
selected_class = "mid-lane"
available_classes = ["mid-lane", "side-lane", "intersection-marking"]
click_points = []
click_labels = []
remove_mode = False
polygon_mode = False
min_area = 500
last_selected_filename = None
min_kernel = 5
max_kernel = 250

def create_mask_overlay(image, binary_mask, color=(0, 255, 0), alpha=0.5):
    if binary_mask is None:
        return image

    # Ensure mask is single channel binary mask 0/255
    if len(binary_mask.shape) == 3:
        binary_mask = cv2.cvtColor(binary_mask, cv2.COLOR_RGB2GRAY)
    mask_bool = binary_mask > 127

    overlay = image.copy()
    # Create color mask
    color_mask = np.zeros_like(image, dtype=np.uint8)
    color_mask[mask_bool] = color

    # Blend the original image and the color mask
    cv2.addWeighted(color_mask, alpha, overlay, 1 - alpha, 0, overlay)

    return overlay



def load_dataset_folder(folder_path):
    global dataset_folder, image_list, image_dict
    dataset_folder = folder_path
    image_folder = os.path.join(folder_path, "images")
    image_list = [f for f in os.listdir(image_folder)
              if f.lower().endswith(('.png', '.jpg', '.jpeg'))
              and os.path.isfile(os.path.join(image_folder, f))]

    image_dict = {f: np.array(Image.open(os.path.join(image_folder, f)).convert("RGB")) for f in image_list}
    return gr.update(choices=image_list, value=image_list[0]), f"Dataset loaded from {folder_path}"

def load_image_from_list(filename):
    global current_image, click_points, click_labels, last_selected_filename
    image_rgb = image_dict[filename]
    predictor.set_image(image_rgb)
    current_image = image_rgb
    last_selected_filename = filename
    click_points = []
    click_labels = []

    mask_path = os.path.join(dataset_folder, "masks", selected_class, f"{filename}_{selected_class}.png")
    if os.path.exists(mask_path):
        mask = np.array(Image.open(mask_path).convert("L"))
        overlay = create_mask_overlay(image_rgb, mask, color=(0, 255, 0))
        return image_rgb, mask, overlay, filename
    else:
        return image_rgb, None, image_rgb, filename

def set_class_and_update_mask(class_name):
    global selected_class, last_selected_filename
    selected_class = class_name
    if last_selected_filename is None:
        return gr.update(value=selected_class), None, None, f"Selected class: {selected_class}"

    mask_path = os.path.join(dataset_folder, "masks", selected_class, f"{last_selected_filename}_{selected_class}.png")
    if os.path.exists(mask_path):
        mask = np.array(Image.open(mask_path).convert("L"))
        overlay = create_mask_overlay(current_image, mask, color=(0, 255, 0))
    else:
        mask = None
        overlay = current_image
    return gr.update(value=selected_class), mask, overlay, f"Selected class: {selected_class}"

def toggle_remove_mode(value):
    global remove_mode
    remove_mode = value
    return f"Remove mode: {'ON' if remove_mode else 'OFF'}"

def toggle_polygon_mode(value):
    global polygon_mode
    polygon_mode = value
    return f"Polygon cut mode: {'ON' if polygon_mode else 'OFF'}"

def update_min_area(value):
    global min_area
    min_area = int(value)
    return f"Min area filter: {min_area} px"

def update_min_kernel(value):
    global min_kernel
    min_kernel = int(value)
    return f"Min kernel size set to: {min_kernel}"

def update_max_kernel(value):
    global max_kernel
    max_kernel = int(value)
    return f"Max kernel size set to: {max_kernel}"

def segment_image(evt: gr.SelectData):
    global click_points, click_labels, remove_mode, polygon_mode, min_area, current_image, min_kernel, max_kernel

    if current_image is None:
        return None, current_image

    point = [evt.index[0], evt.index[1]]
    click_points.append(point)

    if polygon_mode:
        overlay = current_image.copy()
        if len(click_points) > 1:
            cv2.polylines(overlay, [np.array(click_points, np.int32)], isClosed=False, color=(0, 0, 255), thickness=2)
        for p in click_points:
            cv2.circle(overlay, tuple(p), radius=4, color=(0, 0, 255), thickness=-1)
        return gr.update(), overlay, f"Polygon point added: {point}"

    label = 0 if remove_mode else 1
    click_labels.append(label)

    input_points = np.array(click_points)
    input_labels = np.array(click_labels)

    if len(input_points) != len(input_labels):
        return gr.update(), current_image, "Mismatch between points and labels"

    masks, scores, _ = predictor.predict(
        point_coords=input_points,
        point_labels=input_labels,
        multimask_output=False
    )

    raw_mask = (masks[0] * 255).astype(np.uint8)
    contours, _ = cv2.findContours(raw_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filtered_mask = np.zeros_like(raw_mask)
    for cnt in contours:
        if cv2.contourArea(cnt) >= min_area:
            cv2.drawContours(filtered_mask, [cnt], -1, 255, thickness=cv2.FILLED)

    ys = [pt[1] for pt in click_points]
    avg_y = sum(ys) / len(ys)
    img_height = current_image.shape[0]

    min_k = max(1, min_kernel)
    max_k = max(min_k, max_kernel)
    kernel_size = int(min_k + (max_k - min_k) * (avg_y / img_height))
    if kernel_size % 2 == 0:
        kernel_size += 1

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    filled_mask = cv2.morphologyEx(filtered_mask, cv2.MORPH_CLOSE, kernel)

    overlay = create_mask_overlay(current_image, filled_mask, color=(0, 0, 255))
    return filled_mask, overlay, "Mask generated"

def cut_polygon_from_mask(mask, polygon_points):
    if mask is None or not polygon_points or len(polygon_points) < 3:
        return mask, "Invalid polygon or mask."

    if len(mask.shape) == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_RGB2GRAY)  # Convert to grayscale if needed

    polygon = np.array(polygon_points, dtype=np.int32)
    polygon_mask = np.zeros_like(mask, dtype=np.uint8)
    cv2.fillPoly(polygon_mask, [polygon], 255)

    new_mask = cv2.bitwise_and(mask, cv2.bitwise_not(polygon_mask))

    # Force to binary mask: either 0 or 255
    new_mask = np.where(new_mask > 127, 255, 0).astype(np.uint8)

    return new_mask, "Polygon cut out of mask."


def apply_polygon_cut(mask):
    global click_points
    new_mask, message = cut_polygon_from_mask(mask, click_points)
    overlay = create_mask_overlay(current_image, new_mask, color=(0, 0, 0))
    click_points.clear()
    click_labels.clear()
    return new_mask, overlay, message

def add_to_existing_mask(mask, filename):
    if filename is None or filename.strip() == "":
        return None, None, "Filename is empty. Cannot add."

    # Ensure current mask is single-channel (grayscale)
    if len(mask.shape) == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_RGB2GRAY)

    class_dir = os.path.join(dataset_folder, "masks", selected_class)
    os.makedirs(class_dir, exist_ok=True)
    path = os.path.join(class_dir, f"{filename}_{selected_class}.png")

    if os.path.exists(path):
        existing_mask = np.array(Image.open(path).convert("L"))
        if existing_mask.shape != mask.shape:
            return None, None, f"Shape mismatch: existing {existing_mask.shape}, new {mask.shape}"
        combined_mask = np.maximum(existing_mask, mask).astype(np.uint8)
    else:
        combined_mask = mask

    Image.fromarray(combined_mask).save(path)
    overlay = create_mask_overlay(current_image, combined_mask, color=(0, 255, 0))
    return combined_mask, overlay, f"Updated and saved mask at: {path}"

def save_mask(mask, filename):
    if filename is None or filename.strip() == "":
        return "Filename is empty. Cannot save."
    
    class_dir = os.path.join(dataset_folder, "masks", selected_class)
    os.makedirs(class_dir, exist_ok=True)
    path = os.path.join(class_dir, f"{filename}_{selected_class}.png")
    Image.fromarray(mask).save(path)
    return f"Saved mask to {path}"

def reset_points():
    global click_points, click_labels
    click_points = []
    click_labels = []
    return "Click history reset."

def clear_mask():
    return None, None, "Mask output cleared."

# --- Gradio UI ---
with gr.Blocks() as demo:
    gr.Markdown("### SAM Lane Segmenter - With Polygon Cut Tool")

    with gr.Row():
        folder_input = gr.Textbox(value=dataset_folder, label="Dataset Folder", placeholder="e.g. /path/to/dataset")
        load_btn = gr.Button("Load Dataset")

    with gr.Row():
        image_selector = gr.Dropdown(choices=[], label="Select Image")

    with gr.Row():
        img_input = gr.Image(type="numpy", label="Input Image")
        mask_output = gr.Image(type="numpy", label="Output Mask")
        mask_overlay = gr.Image(type="numpy", label="Mask Overlay")

    with gr.Row():
        class_dropdown = gr.Dropdown(choices=available_classes, value="mid-lane", label="Select Class")
        remove_toggle = gr.Checkbox(label="Remove Mode (background click)", value=False)
        polygon_toggle = gr.Checkbox(label="Polygon Cut Mode", value=False)
        filename = gr.Textbox(label="Filename (e.g. img1.jpg)")
        save_btn = gr.Button("Save Mask")
        add_mask_btn = gr.Button("Add to Existing Mask")
        reset_btn = gr.Button("Reset Clicks")
        clear_btn = gr.Button("Clear Mask Output")
        apply_polygon_cut_btn = gr.Button("Apply Polygon Cut")

    with gr.Row():
        min_area_slider = gr.Slider(minimum=0, maximum=5000, step=10, value=500, label="Minimum Region Area (px)")

    with gr.Row():
        min_kernel_slider = gr.Slider(minimum=1, maximum=50, step=2, value=min_kernel, label="Min Kernel Size for Gap Filling")
        max_kernel_slider = gr.Slider(minimum=1, maximum=300, step=2, value=max_kernel, label="Max Kernel Size for Gap Filling")

    status = gr.Textbox(label="Status")

    # --- Callbacks ---
    load_btn.click(load_dataset_folder, inputs=folder_input, outputs=[image_selector, status])
    add_mask_btn.click(add_to_existing_mask, inputs=[mask_output, filename], outputs=[mask_output, mask_overlay, status])
    image_selector.change(load_image_from_list, inputs=image_selector, outputs=[img_input, mask_output, mask_overlay, filename])
    class_dropdown.change(set_class_and_update_mask, inputs=class_dropdown, outputs=[class_dropdown, mask_output, mask_overlay, status])
    remove_toggle.change(toggle_remove_mode, inputs=remove_toggle, outputs=status)
    polygon_toggle.change(toggle_polygon_mode, inputs=polygon_toggle, outputs=status)
    min_area_slider.change(update_min_area, inputs=min_area_slider, outputs=status)
    min_kernel_slider.change(update_min_kernel, inputs=min_kernel_slider, outputs=status)
    max_kernel_slider.change(update_max_kernel, inputs=max_kernel_slider, outputs=status)
    img_input.select(segment_image, outputs=[mask_output, mask_overlay, status])
    save_btn.click(save_mask, inputs=[mask_output, filename], outputs=status)
    reset_btn.click(reset_points, outputs=status)
    clear_btn.click(clear_mask, outputs=[mask_output, mask_overlay, status])
    apply_polygon_cut_btn.click(apply_polygon_cut, inputs=mask_output, outputs=[mask_output, mask_overlay, status])

demo.launch()
