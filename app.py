from flask import Flask, request, jsonify, send_file
from ultralytics import YOLO
import os
import base64
from PIL import Image
import io
import fitz  # PyMuPDF para procesar PDFs
from datetime import datetime
import uuid

app = Flask(__name__)

# Configuración
OUTPUT_DIR = "processed_images"  # Carpeta donde se guardan las imágenes procesadas
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Configuración de modelos disponibles
MODELS = {
    "text": "runs/detect/text_detection/weights/best.pt"
}

MODEL_NAME = os.environ.get("MODEL_NAME", "text") 

# Cargar el modelo entrenado
if MODEL_NAME in MODELS:
    model_path = MODELS[MODEL_NAME]
    if os.path.exists(model_path):
        print(f"✅ Modelo '{MODEL_NAME}' cargado desde: {model_path}")
    else:
        print(f"⚠️  Modelo '{MODEL_NAME}' no encontrado en {model_path}")
        # Intentar con el otro modelo
        other_model = "text" if MODEL_NAME == "merge" else "merge"
        if os.path.exists(MODELS[other_model]):
            model_path = MODELS[other_model]
            print(f"✅ Usando modelo alternativo '{other_model}': {model_path}")
        else:
            model_path = "yolov8m.pt"
            print(f"⚠️  Usando modelo base: {model_path}")
else:
    # Si se especifica una ruta personalizada
    model_path = MODEL_NAME if os.path.exists(MODEL_NAME) else "yolov8m.pt"
    print(f"✅ Modelo cargado desde: {model_path}")

model = YOLO(model_path)

def pdf_to_image(pdf_bytes, page_number=0, dpi=300):
    """
    Convierte un PDF a imagen PIL
    
    Args:
        pdf_bytes: Bytes del archivo PDF
        page_number: Número de página a convertir (0 = primera página)
        dpi: Resolución de la imagen (300 por defecto)
    
    Returns:
        PIL Image
    """
    try:
        # Abrir el PDF desde bytes
        pdf_document = fitz.open(stream=pdf_bytes, filetype="pdf")
        
        # Verificar que la página existe
        if page_number >= len(pdf_document):
            page_number = 0
        
        # Obtener la página
        page = pdf_document[page_number]
        
        # Convertir a imagen con el DPI especificado
        mat = fitz.Matrix(dpi/72, dpi/72)  # Matriz de escala (72 es el DPI estándar)
        pix = page.get_pixmap(matrix=mat)
        
        # Convertir a PIL Image
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        
        pdf_document.close()
        return img
    
    except Exception as e:
        raise Exception(f"Error al procesar PDF: {str(e)}")

def process_file(file_bytes, filename):
    """
    Procesa un archivo (imagen o PDF) y retorna una PIL Image
    
    Args:
        file_bytes: Bytes del archivo
        filename: Nombre del archivo para detectar el tipo
    
    Returns:
        PIL Image
    """
    file_ext = filename.lower().split('.')[-1] if '.' in filename else ''
    
    if file_ext == 'pdf':
        # Procesar PDF - por defecto solo la primera página
        return pdf_to_image(file_bytes, page_number=0, dpi=300)
    else:
        # Procesar como imagen normal
        return Image.open(io.BytesIO(file_bytes))

def crop_detections(image, detections, original_filename, save_crops=True):
    """
    Recorta las regiones detectadas de la imagen y las guarda
    
    Args:
        image: PIL Image original
        detections: Lista de detecciones con bboxes
        original_filename: Nombre del archivo original
        save_crops: Si True, guarda los recortes en disco
    
    Returns:
        Lista de diccionarios con información de cada recorte guardado
    """
    cropped_images = []
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    unique_id = str(uuid.uuid4())[:8]
    base_name = os.path.splitext(original_filename)[0]
    
    for idx, detection in enumerate(detections):
        bbox = detection["bbox"]
        
        # Obtener coordenadas (convertir a enteros)
        x1 = int(bbox["x1"])
        y1 = int(bbox["y1"])
        x2 = int(bbox["x2"])
        y2 = int(bbox["y2"])
        
        # Asegurar que las coordenadas estén dentro de los límites de la imagen
        width, height = image.size
        x1 = max(0, min(x1, width))
        y1 = max(0, min(y1, height))
        x2 = max(0, min(x2, width))
        y2 = max(0, min(y2, height))
        
        # Verificar que el recorte sea válido
        if x2 > x1 and y2 > y1:
            # Recortar la imagen
            cropped = image.crop((x1, y1, x2, y2))
            
            # Generar nombre único para el recorte
            crop_filename = f"{timestamp}_{unique_id}_crop_{idx+1}_{detection['class_name']}.jpg"
            crop_path = os.path.join(OUTPUT_DIR, crop_filename)
            
            if save_crops:
                # Guardar el recorte
                cropped.save(crop_path, "JPEG", quality=95)
            
            # Agregar información del recorte
            crop_info = {
                "detection_index": idx + 1,
                "crop_filename": crop_filename,
                "crop_path": crop_path,
                "download_url": f"/download_image/{crop_filename}",
                "bbox": bbox,
                "class": detection["class"],
                "class_name": detection["class_name"],
                "confidence": detection["confidence"],
                "crop_size": {
                    "width": x2 - x1,
                    "height": y2 - y1
                }
            }
            
            cropped_images.append(crop_info)
    
    return cropped_images

def process_predictions(results):
    """
    Procesa los resultados de YOLO y retorna una lista de detecciones
    """
    detections = []
    for result in results:
        boxes = result.boxes
        for box in boxes:
            detection = {
                "class": int(box.cls[0]),
                "class_name": model.names[int(box.cls[0])],
                "confidence": float(box.conf[0]),
                "bbox": {
                    "x1": float(box.xyxy[0][0]),
                    "y1": float(box.xyxy[0][1]),
                    "x2": float(box.xyxy[0][2]),
                    "y2": float(box.xyxy[0][3])
                }
            }
            detections.append(detection)
    return detections

def save_processed_image(result, original_filename, save_image=True):
    """
    Guarda la imagen procesada con las detecciones dibujadas
    
    Args:
        result: Resultado de YOLO (con la imagen procesada)
        original_filename: Nombre del archivo original
        save_image: Si True, guarda la imagen en disco
    
    Returns:
        tuple: (ruta_archivo, imagen_base64)
    """
    # Generar nombre único para el archivo
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    unique_id = str(uuid.uuid4())[:8]
    file_ext = original_filename.split('.')[-1] if '.' in original_filename else 'jpg'
    output_filename = f"{timestamp}_{unique_id}_processed.{file_ext}"
    output_path = os.path.join(OUTPUT_DIR, output_filename)
    
    # Obtener la imagen procesada (con las cajas dibujadas)
    processed_img = result.plot()  # Esto devuelve un numpy array
    processed_pil = Image.fromarray(processed_img)
    
    # Guardar en disco si se solicita
    if save_image:
        processed_pil.save(output_path)
    
    # Convertir a base64 para enviar en la respuesta
    img_buffer = io.BytesIO()
    processed_pil.save(img_buffer, format='JPEG')
    img_base64 = base64.b64encode(img_buffer.getvalue()).decode('utf-8')
    
    return output_path, img_base64

@app.route("/")
def hello_world():
    return jsonify({
        "status": "running",
        "message": "Servicio de reconocimiento de imágenes YOLO",
        "model_path": model_path,
        "output_directory": OUTPUT_DIR,
        "endpoints": {
            "predict": "/predict (POST) - Enviar imagen o PDF para reconocimiento",
            "predict_base64": "/predict_base64 (POST) - Enviar imagen o PDF en base64",
            "predict_pdf_all_pages": "/predict_pdf_all_pages (POST) - Procesar todas las páginas de un PDF",
            "download_image": "/download_image/<filename> (GET) - Descargar imagen procesada o recorte",
            "health": "/health (GET) - Estado del servicio"
        }
    })

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy", 
        "model_loaded": model is not None,
        "model_path": model_path,
        "output_directory": OUTPUT_DIR
    })

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Verificar si se envió un archivo
        if 'image' not in request.files and 'file' not in request.files:
            return jsonify({"error": "No se encontró archivo en la petición"}), 400
        
        # Aceptar tanto 'image' como 'file' como nombre del campo
        file = request.files.get('image') or request.files.get('file')
        
        if file.filename == '':
            return jsonify({"error": "No se seleccionó ningún archivo"}), 400
        
        # Parámetros opcionales
        save_image = request.form.get('save_image', 'true').lower() == 'true'
        return_image = request.form.get('return_image', 'true').lower() == 'true'
        save_crops = request.form.get('save_crops', 'true').lower() == 'true'
        
        # Leer el archivo
        file_bytes = file.read()
        filename = file.filename
        
        # Procesar el archivo (imagen o PDF)
        image = process_file(file_bytes, filename)
        
        # Realizar la predicción
        results = model(image)
        result = results[0]  # Obtener el primer resultado
        
        # Procesar resultados
        detections = process_predictions(results)
        
        # Recortar y guardar las detecciones
        cropped_images = []
        if save_crops and len(detections) > 0:
            cropped_images = crop_detections(image, detections, filename, save_crops=save_crops)
        
        # Guardar y procesar imagen completa
        response_data = {
            "success": True,
            "file_type": "pdf" if filename.lower().endswith('.pdf') else "image",
            "filename": filename,
            "detections": detections,
            "count": len(detections),
            "cropped_images": cropped_images,
            "cropped_count": len(cropped_images)
        }
        
        if save_image or return_image:
            output_path, img_base64 = save_processed_image(result, filename, save_image=save_image)
            response_data["processed_image_filename"] = os.path.basename(output_path)
            response_data["download_url"] = f"/download_image/{os.path.basename(output_path)}"
            
            if return_image:
                response_data["processed_image_base64"] = img_base64
        
        return jsonify(response_data)
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/download_image/<path:filename>", methods=["GET"])
def download_image(filename):
    """
    Endpoint para descargar una imagen procesada
    Solo acepta el nombre del archivo, no rutas completas
    """
    try:
        # Prevenir path traversal attacks - solo permitir el nombre del archivo
        filename = os.path.basename(filename)  # Elimina cualquier ruta
        
        # Verificar que el archivo existe en el directorio de salida
        file_path = os.path.join(OUTPUT_DIR, filename)
        
        # Verificación adicional de seguridad
        if not os.path.abspath(file_path).startswith(os.path.abspath(OUTPUT_DIR)):
            return jsonify({"error": "Acceso denegado"}), 403
        
        if not os.path.exists(file_path):
            return jsonify({"error": f"Imagen no encontrada: {filename}"}), 404
        
        return send_file(file_path, as_attachment=True, download_name=filename)
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/predict_pdf_all_pages", methods=["POST"])
def predict_pdf_all_pages():
    """
    Procesa todas las páginas de un PDF y retorna detecciones para cada página
    """
    try:
        if 'pdf' not in request.files and 'file' not in request.files:
            return jsonify({"error": "No se encontró archivo PDF en la petición"}), 400
        
        file = request.files.get('pdf') or request.files.get('file')
        
        if file.filename == '':
            return jsonify({"error": "No se seleccionó ningún archivo"}), 400
        
        if not file.filename.lower().endswith('.pdf'):
            return jsonify({"error": "El archivo debe ser un PDF"}), 400
        
        save_image = request.form.get('save_image', 'true').lower() == 'true'
        return_image = request.form.get('return_image', 'true').lower() == 'true'
        save_crops = request.form.get('save_crops', 'true').lower() == 'true'
        
        file_bytes = file.read()
        
        # Abrir PDF para obtener número de páginas
        pdf_document = fitz.open(stream=file_bytes, filetype="pdf")
        num_pages = len(pdf_document)
        pdf_document.close()
        
        all_detections = []
        all_cropped_images = []
        
        # Procesar cada página
        for page_num in range(num_pages):
            image = pdf_to_image(file_bytes, page_number=page_num, dpi=300)
            results = model(image)
            result = results[0]
            detections = process_predictions(results)
            
            # Recortar y guardar las detecciones de esta página
            cropped_images = []
            if save_crops and len(detections) > 0:
                page_filename = f"{file.filename}_page_{page_num + 1}"
                cropped_images = crop_detections(image, detections, page_filename, save_crops=save_crops)
                all_cropped_images.extend(cropped_images)
            
            page_data = {
                "page": page_num + 1,
                "detections": detections,
                "count": len(detections),
                "cropped_images": cropped_images,
                "cropped_count": len(cropped_images)
            }
            
            if save_image or return_image:
                output_path, img_base64 = save_processed_image(
                    result, 
                    f"{file.filename}_page_{page_num + 1}", 
                    save_image=save_image
                )
                page_data["processed_image_filename"] = os.path.basename(output_path)
                page_data["download_url"] = f"/download_image/{os.path.basename(output_path)}"
                
                if return_image:
                    page_data["processed_image_base64"] = img_base64
            
            all_detections.append(page_data)
        
        total_detections = sum(page["count"] for page in all_detections)
        
        return jsonify({
            "success": True,
            "filename": file.filename,
            "total_pages": num_pages,
            "pages": all_detections,
            "total_detections": total_detections,
            "all_cropped_images": all_cropped_images,
            "total_cropped_count": len(all_cropped_images)
        })
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/predict_base64", methods=["POST"])
def predict_base64():
    """Endpoint alternativo para recibir imágenes o PDFs en base64"""
    try:
        data = request.json
        if 'image' not in data and 'file' not in data:
            return jsonify({"error": "No se encontró archivo en base64"}), 400
        
        # Aceptar tanto 'image' como 'file'
        base64_data = data.get('image') or data.get('file')
        filename = data.get('filename', 'unknown')
        file_type = data.get('file_type', '')  # 'pdf' o 'image'
        save_image = data.get('save_image', True)
        return_image = data.get('return_image', True)
        save_crops = data.get('save_crops', True)
        
        # Decodificar base64
        file_bytes = base64.b64decode(base64_data)
        
        # Si no se especifica el tipo, intentar detectarlo por extensión
        if not file_type:
            if filename.lower().endswith('.pdf'):
                file_type = 'pdf'
            else:
                file_type = 'image'
        
        # Procesar el archivo
        if file_type == 'pdf':
            image = pdf_to_image(file_bytes, page_number=0, dpi=300)
        else:
            image = Image.open(io.BytesIO(file_bytes))
        
        # Realizar la predicción
        results = model(image)
        result = results[0]
        
        # Procesar resultados
        detections = process_predictions(results)
        
        # Recortar y guardar las detecciones
        cropped_images = []
        if save_crops and len(detections) > 0:
            cropped_images = crop_detections(image, detections, filename, save_crops=save_crops)
        
        response_data = {
            "success": True,
            "file_type": file_type,
            "filename": filename,
            "detections": detections,
            "count": len(detections),
            "cropped_images": cropped_images,
            "cropped_count": len(cropped_images)
        }
        
        if save_image or return_image:
            output_path, img_base64 = save_processed_image(result, filename, save_image=save_image)
            response_data["processed_image_filename"] = os.path.basename(output_path)
            response_data["download_url"] = f"/download_image/{os.path.basename(output_path)}"
            
            if return_image:
                response_data["processed_image_base64"] = img_base64
        
        return jsonify(response_data)
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    print(f"\n🚀 Iniciando servidor en http://0.0.0.0:1312")
    print(f"Modelo: {model_path}")
    print(f"Imágenes procesadas se guardan en: {OUTPUT_DIR}\n")
    app.run(host='0.0.0.0', port=1312, debug=True)