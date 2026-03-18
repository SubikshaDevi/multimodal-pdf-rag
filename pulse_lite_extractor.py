import os
import pdfplumber
import numpy as np
from ultralytics import YOLO
from pdf2image import convert_from_path
from huggingface_hub import hf_hub_download
from groq import Groq
import base64
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

# --- CONFIG ---
PDF_PATH = "sample_pdfs/newsletter2.pdf"  # CHECK THIS FILENAME
OUTPUT_DIR = "extraction_output"
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

# --- MODEL SETUP ---
print("⬇️ Loading Router Model...")
model_path = hf_hub_download(repo_id="hantian/yolo-doclaynet", filename="yolov8n-doclaynet.pt")
router_model = YOLO(model_path)
groq_client = Groq(api_key=GROQ_API_KEY)

def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def ask_groq_vision(image_path):
    print(f"   ⚡ Sending {os.path.basename(image_path)} to Groq...")
    base64_img = encode_image(image_path)
    try:
        resp = groq_client.chat.completions.create(
            model="meta-llama/llama-4-scout-17b-16e-instruct", # Or "llama-3.2-90b-vision-preview"
            messages=[{
                "role": "user", 
                "content": [
                    {"type": "text", "text": "Extract this table to Markdown. Output ONLY the markdown."},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_img}"}}
                ]
            }]
        )
        return resp.choices[0].message.content
    except Exception as e:
        return f"Error: {e}"
    
def ask_groq_caption(image_path):
    """Specific prompt for captioning images (different from Tables)"""
    print(f"   🎨 Generating caption for {os.path.basename(image_path)}...")
    base64_img = encode_image(image_path)
    try:
        resp = groq_client.chat.completions.create(
            model="meta-llama/llama-4-scout-17b-16e-instruct", 
            messages=[{
                "role": "user", 
                "content": [
                    {"type": "text", "text": "Describe this image in detail. Be concise and factual. Do not say 'This image shows'. Just describe the content."},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_img}"}}
                ]
            }]
        )
        return resp.choices[0].message.content
    except Exception as e:
        return "Error generating caption."

def clamp(value, min_val, max_val):
    """Forces a value to be between min and max"""
    return max(min_val, min(value, max_val))

def extract_content(pdf_path):
    print(f"\n🚀 Processing: {pdf_path}")
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)
    
    with pdfplumber.open(pdf_path) as pdf:
        images = convert_from_path(pdf_path, dpi=300)
        full_markdown = ""

        for i, page in enumerate(pdf.pages):
            print(f"   ... Analyzing Page {i+1}")
            page_image = images[i]
            
            # Dimensions
            pdf_w, pdf_h = page.width, page.height
            img_w, img_h = page_image.width, page_image.height
            
            scale_x = pdf_w / img_w
            scale_y = pdf_h / img_h

            results = router_model.predict(page_image, conf=0.1, verbose=False)
            
            page_elements = []
            for r in results:
                for box, cls in zip(r.boxes.xyxy, r.boxes.cls):
                    label = r.names[int(cls)]
                    coords = box.tolist() # [x1, y1, x2, y2] in PIXELS
                    
                    # --- THE FIX: CLAMPING COORDINATES ---
                    # 1. Scale
                    x1 = coords[0] * scale_x
                    y1 = coords[1] * scale_y
                    x2 = coords[2] * scale_x
                    y2 = coords[3] * scale_y

                    # 2. Clamp (Ensure we never go < 0 or > page_size)
                    # We subtract a tiny epsilon (0.1) from max to be safe
                    safe_x1 = clamp(x1, 0, pdf_w)
                    safe_y1 = clamp(y1, 0, pdf_h)
                    safe_x2 = clamp(x2, 0, pdf_w)
                    safe_y2 = clamp(y2, 0, pdf_h)
                    
                    pdf_bbox = (safe_x1, safe_y1, safe_x2, safe_y2)
                    
                    page_elements.append({
                        "type": label,
                        "bbox": pdf_bbox,
                        "pixel_coords": coords
                    })

            page_elements.sort(key=lambda x: x['bbox'][1])

            for elem in page_elements:
                label = elem['type']
                bbox = elem['bbox']
                
                # SKIP INVALID BOXES (If width or height is near zero)
                if (bbox[2] - bbox[0] < 1) or (bbox[3] - bbox[1] < 1):
                    continue

                if label in ['Text', 'Section-header', 'Caption', 'List-item']:
                    try:
                        crop = page.within_bbox(bbox)
                        text = crop.extract_text()
                        if text: full_markdown += text + "\n\n"
                    except ValueError:
                        pass 

                elif label == 'Table':
                    crop_fn = f"table_p{i+1}_{int(bbox[1])}.jpg"
                    crop_path = os.path.join(OUTPUT_DIR, crop_fn)
                    page_image.crop(elem['pixel_coords']).save(crop_path)
                    
                    markdown_table = ask_groq_vision(crop_path)
                    full_markdown += f"\n[TABLE DETECTED: {crop_fn}]\n{markdown_table}\n\n"

                # CASE C: Picture (Includes the Text Recovery Fix)
                elif label == 'Picture':
                    # Dimensions check (Optional: Skip tiny dots < 50px)
                    width = bbox[2] - bbox[0]
                    height = bbox[3] - bbox[1]
                    
                    if width > 50 and height > 50:
                        # 1. Save the Image (Visual Evidence)
                        crop_fn = f"figure_p{i+1}_{int(bbox[1])}.jpg"
                        crop_path = os.path.join(OUTPUT_DIR, crop_fn)
                        
                        try:
                            # Save the crop so the Chat UI can display it later
                            page_image.crop(elem['pixel_coords']).save(crop_path)
                            
                            # 2. Write the Tag (Critical for linking)
                            full_markdown += f"\n[IMAGE DETECTED: {crop_fn}]\n"
                        except Exception as e:
                            print(f"   ⚠️ Failed to save image: {e}")

                        # 3. OCR / Text Recovery (The "Searchable" part)
                        # We use pdfplumber to read any text *inside* the box (e.g., "House of Givers")
                        try:
                            crop = page.within_bbox(bbox)
                            hidden_text = crop.extract_text()
                            if hidden_text:
                                full_markdown += f"**Content:** {hidden_text}\n"
                            else:
                                full_markdown += "(Visual content)\n"
                        except:
                            pass
                        
                        full_markdown += "\n"
                
                #  elif label == 'Picture':
                #     # Dimensions check
                #     width = bbox[2] - bbox[0]
                #     height = bbox[3] - bbox[1]
                    
                #     # --- CONFIG: THRESHOLD ---
                #     # If image is smaller than 200x200 pixels, assume it's a logo/icon
                #     MIN_SIZE = 200 
                #     is_significant = width > MIN_SIZE and height > MIN_SIZE

                #     crop_fn = f"figure_p{i+1}_{int(bbox[1])}.jpg"
                #     full_markdown += f"\n[IMAGE DETECTED: {crop_fn}]\n"

                #     # 1. OPTIMIZATION: Only ask AI if the image is big enough
                #     if is_significant:
                #         try:
                #             # Save crop
                #             crop_path = os.path.join(OUTPUT_DIR, crop_fn)
                #             page_image.crop(elem['pixel_coords']).save(crop_path)
                            
                #             # Ask Groq (Costly)
                #             caption = ask_groq_caption(crop_path)
                #             full_markdown += f"**AI Caption:** {caption}\n"
                #         except:
                #             pass
                #     else:
                #         full_markdown += "(Small image/icon - No caption generated)\n"

                #     # 2. SAFETY NET: ALWAYS do the free OCR check
                #     # (This is free and catches text inside logos/badges regardless of size)
                #     try:
                #         crop = page.within_bbox(bbox)
                #         hidden_text = crop.extract_text()
                #         if hidden_text:
                #             full_markdown += f"**Text Found in Image:** {hidden_text}\n"
                #     except:
                #         pass
                    
                #     full_markdown += "\n"

    with open(os.path.join(OUTPUT_DIR, "final_output.md"), "w", encoding="utf-8") as f:
        f.write(full_markdown)
    print("✅ Extraction Complete!")

if __name__ == "__main__":
    if not GROQ_API_KEY:
        print("❌ Please set GROQ_API_KEY environment variable.")
    else:
        extract_content(PDF_PATH)