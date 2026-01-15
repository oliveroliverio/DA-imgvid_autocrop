import gradio as gr
import cv2
import numpy as np
from PIL import Image
from rembg import remove

def process_image(input_image):
    if input_image is None:
        return None
    
    # Convert to PIL Image if needed
    if isinstance(input_image, np.ndarray):
        input_image = Image.fromarray(input_image)
        
    # Remove background using rembg
    output = remove(input_image)
    return output

# Define the custom CSS
custom_css = """
body {
    background-color: #0b0f19;
    color: #e2e8f0;
    font-family: 'Inter', sans-serif;
}

.gradio-container {
    max-width: 1000px !important;
}

h1 {
    color: #f8fafc;
    font-weight: 800;
    text-align: center;
    margin-bottom: 1.5rem;
    font-size: 2.5rem;
    background: linear-gradient(to right, #6366f1, #a855f7, #ec4899);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.svelte-1g805yl {
    background: #1e293b !important;
    border: 1px solid #334155 !important;
    border-radius: 12px !important;
}

button.primary {
    background: linear-gradient(to right, #4f46e5, #7c3aed) !important;
    border: none !important;
    color: white !important;
    font-weight: 600;
    transition: all 0.3s ease;
}

button.primary:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 15px -3px rgba(124, 58, 237, 0.3);
}
"""

with gr.Blocks(css=custom_css, theme=gr.themes.Base()) as demo:
    gr.HTML("<h1>AutoCrop & Segmentation Studio</h1>")
    
    with gr.Row():
        with gr.Column():
            input_img = gr.Image(label="Input Image", type="pil", elem_classes="glass-panel")
            process_btn = gr.Button("Remove Background", variant="primary", size="lg")
            
        with gr.Column():
            output_img = gr.Image(label="Result", type="pil", elem_classes="glass-panel")
    
    process_btn.click(
        fn=process_image,
        inputs=input_img,
        outputs=output_img
    )

if __name__ == "__main__":
    demo.launch()
