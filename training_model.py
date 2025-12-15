from ultralytics import YOLO
import os
import shutil
from pathlib import Path
import random
import sys

# Permitir especificar el dataset como argumento
# Uso: python training_model.py text  o  python training_model.py merge
dataset_name = sys.argv[1] if len(sys.argv) > 1 else "text"

DATASETS = {
    "text": {
        "base": "datasets/Text.v1i.yolov8",
        "name": "text_detection",
        "has_train": True 
    }
}

if dataset_name not in DATASETS:
    print(f"❌ Dataset '{dataset_name}' no encontrado.")
    print(f"📋 Datasets disponibles: {', '.join(DATASETS.keys())}")
    sys.exit(1)

dataset_config = DATASETS[dataset_name]
dataset_base = dataset_config["base"]
data_yaml_path = os.path.join(dataset_base, "data.yaml")
training_name = dataset_config["name"]

print(f"Dataset seleccionado: {dataset_name}")
print(f"Ruta: {dataset_base}")
print(f"Nombre del entrenamiento: {training_name}\n")

if not os.path.exists(dataset_base):
    print(f"Error: No se encontró el dataset en {dataset_base}")
    sys.exit(1)

if not dataset_config["has_train"]:
    valid_images = os.path.join(dataset_base, "valid/images")
    valid_labels = os.path.join(dataset_base, "valid/labels")
    train_images = os.path.join(dataset_base, "train/images")
    train_labels = os.path.join(dataset_base, "train/labels")
    val_images = os.path.join(dataset_base, "val/images")
    val_labels = os.path.join(dataset_base, "val/labels")
    
    if not os.path.exists(train_images):
        print("No se encontró carpeta 'train'. Dividiendo 'valid' en 'train' y 'val'...")
        
        os.makedirs(train_images, exist_ok=True)
        os.makedirs(train_labels, exist_ok=True)
        os.makedirs(val_images, exist_ok=True)
        os.makedirs(val_labels, exist_ok=True)

        image_files = list(Path(valid_images).glob("*.jpg"))
        random.seed(42) 
        random.shuffle(image_files)
        
        # Dividir 80% train, 20% val
        split_idx = int(len(image_files) * 0.8)
        train_files = image_files[:split_idx]
        val_files = image_files[split_idx:]
        
        print(f"Dividiendo {len(image_files)} imágenes:")
        print(f"  - Train: {len(train_files)} imágenes")
        print(f"  - Val: {len(val_files)} imágenes")
        
        # Copiar archivos a train
        for img_path in train_files:
            img_name = img_path.name
            label_name = img_name.replace('.jpg', '.txt')
            
            # Copiar imagen
            shutil.copy2(img_path, os.path.join(train_images, img_name))
            
            # Copiar label si existe
            label_path = Path(valid_labels) / label_name
            if label_path.exists():
                shutil.copy2(label_path, os.path.join(train_labels, label_name))
        
        # Copiar archivos a val
        for img_path in val_files:
            img_name = img_path.name
            label_name = img_name.replace('.jpg', '.txt')
            
            # Copiar imagen
            shutil.copy2(img_path, os.path.join(val_images, img_name))
            
            # Copiar label si existe
            label_path = Path(valid_labels) / label_name
            if label_path.exists():
                shutil.copy2(label_path, os.path.join(val_labels, label_name))
        
        print("División completada!")

# Leer el data.yaml original para obtener las clases
import yaml
with open(data_yaml_path, 'r') as f:
    yaml_data = yaml.safe_load(f)

# Actualizar data.yaml con rutas absolutas
abs_dataset_path = os.path.abspath(dataset_base)

# Determinar rutas según si tiene train o no
if dataset_config["has_train"]:
    train_path = os.path.join(abs_dataset_path, 'train/images')
    val_path = os.path.join(abs_dataset_path, 'valid/images')
    test_path = os.path.join(abs_dataset_path, 'test/images')
else:
    train_path = os.path.join(abs_dataset_path, 'train/images')
    val_path = os.path.join(abs_dataset_path, 'val/images')
    test_path = os.path.join(abs_dataset_path, 'val/images')

# Crear contenido del yaml
yaml_content = f"""train: {train_path}
val: {val_path}
test: {test_path}

nc: {yaml_data['nc']}
names: {yaml_data['names']}
"""

# Guardar data.yaml actualizado
with open(data_yaml_path, 'w') as f:
    f.write(yaml_content)

print(f"\n✅ Configuración del dataset guardada en: {data_yaml_path}")
print(f"📊 Clases: {yaml_data['nc']} ({', '.join(yaml_data['names'][:5])}...)")
print(f"📁 Rutas configuradas:")
print(f"  - Train: {train_path}")
print(f"  - Val: {val_path}")
print(f"  - Test: {test_path}")

# Cargar modelo base
print(f"\n🔄 Cargando modelo base yolov8m.pt...")
model = YOLO("yolov8m.pt")

# Entrenar el modelo
print(f"\n🚀 Iniciando entrenamiento del modelo '{training_name}'...")
print("=" * 60)

results = model.train(
    data=data_yaml_path,
    epochs=100,           # Número de épocas (ajusta según necesites)
    imgsz=640,            # Tamaño de imagen
    batch=16,             # Tamaño del batch (ajusta según tu GPU/RAM)
    name=training_name,   # Nombre del entrenamiento
    project='runs/detect', # Carpeta donde se guardarán los resultados
    save=True,            # Guardar checkpoints
    plots=True,           # Generar gráficos
    device=0,             # 0 para GPU, 'cpu' para CPU
    patience=50,          # Early stopping patience
    save_period=10,       # Guardar checkpoint cada N épocas
    val=True              # Validar durante el entrenamiento
)

print("=" * 60)
print(f"\n✅ Entrenamiento completado!")
print(f"📁 Modelo guardado en: {results.save_dir}")
print(f"🎯 Mejor modelo: {os.path.join(results.save_dir, 'weights', 'best.pt')}")
print(f"💾 Último modelo: {os.path.join(results.save_dir, 'weights', 'last.pt')}")
print(f"\n💡 Para usar este modelo, actualiza app.py con:")
print(f"   model_path = '{os.path.join(results.save_dir, 'weights', 'best.pt')}'")