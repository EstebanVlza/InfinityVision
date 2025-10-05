"""
APLICACIÓN WEB PARA VISUALIZACIÓN SAR COMO MAPAS RGB
====================================================
Genera imágenes a color tipo mapa satelital usando composiciones RGB
"""

from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import os
import zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import rasterio
import base64
from io import BytesIO
from datetime import datetime
import shutil
import tempfile
from PIL import Image

# Configuración de la aplicación Flask
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['RESULTS_FOLDER'] = 'results'
app.config['MAX_CONTENT_LENGTH'] = 2048 * 1024 * 1024  # 2GB máximo
app.config['ALLOWED_EXTENSIONS'] = {'zip'}

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULTS_FOLDER'], exist_ok=True)


def archivo_permitido(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


def extraer_metadatos_nombre(nombre_archivo):
    try:
        partes = os.path.basename(nombre_archivo).split('_')
        metadatos = {
            'satelite': partes[0],
            'modo': partes[1],
            'producto': partes[2],
            'fecha_inicio': partes[4],
            'orbita': partes[6] if len(partes) > 6 else 'N/A'
        }
        try:
            fecha_obj = datetime.strptime(metadatos['fecha_inicio'], '%Y%m%dT%H%M%S')
            metadatos['fecha_legible'] = fecha_obj.strftime('%d/%m/%Y %H:%M')
        except:
            metadatos['fecha_legible'] = 'No disponible'
        return metadatos
    except:
        return {
            'satelite': 'Desconocido',
            'modo': 'N/A',
            'producto': 'N/A',
            'fecha_inicio': 'N/A',
            'fecha_legible': 'No disponible',
            'orbita': 'N/A'
        }


def extraer_y_leer_tiff(archivo_zip, polarizacion='vv'):
    try:
        temp_dir = tempfile.mkdtemp()
        
        with zipfile.ZipFile(archivo_zip, 'r') as zf:
            archivos = zf.namelist()
            
            tiff_correcto = None
            for archivo in archivos:
                if 'measurement' in archivo and f'-{polarizacion}-' in archivo.lower() and archivo.endswith('.tiff'):
                    tiff_correcto = archivo
                    break
            
            if not tiff_correcto:
                shutil.rmtree(temp_dir)
                return None, f"No se encontró banda {polarizacion.upper()}"
            
            print(f"Extrayendo: {tiff_correcto}")
            zf.extract(tiff_correcto, temp_dir)
            tiff_path = os.path.join(temp_dir, tiff_correcto)
        
        with rasterio.open(tiff_path) as src:
            datos = src.read(1).astype(np.float32)
            print(f"Shape: {datos.shape}, Min: {datos.min():.2f}, Max: {datos.max():.2f}")
        
        shutil.rmtree(temp_dir)
        return datos, None
        
    except Exception as e:
        if 'temp_dir' in locals():
            shutil.rmtree(temp_dir, ignore_errors=True)
        return None, str(e)


def normalizar_a_uint8(datos, percentil_min=2, percentil_max=98):
    """
    Normaliza datos a rango 0-255 para crear imágenes RGB.
    """
    # Maneja valores inválidos
    datos_validos = datos[np.isfinite(datos) & (datos > 0)]
    
    if len(datos_validos) == 0:
        return np.zeros_like(datos, dtype=np.uint8)
    
    # Usa percentiles para mejor contraste
    vmin = np.percentile(datos_validos, percentil_min)
    vmax = np.percentile(datos_validos, percentil_max)
    
    # Normaliza a 0-255
    datos_norm = np.clip((datos - vmin) / (vmax - vmin) * 255, 0, 255)
    datos_norm = np.where(np.isfinite(datos_norm), datos_norm, 0)
    
    return datos_norm.astype(np.uint8)


def crear_imagen_rgb_falso_color(vv, vh):
    """
    Crea una composición RGB de falso color usando VV y VH.
    
    Esquema común:
    - R: VV/VH (ratio)
    - G: VV
    - B: VH
    
    Esto resalta diferentes tipos de terreno con colores distintos.
    """
    print("\n=== CREANDO IMAGEN RGB FALSO COLOR ===")
    
    # Calcula el ratio VV/VH (evita división por cero)
    ratio = np.where(vh > 0, vv / vh, 0)
    
    # Normaliza cada canal a 0-255
    r_channel = normalizar_a_uint8(ratio, percentil_min=5, percentil_max=95)
    g_channel = normalizar_a_uint8(vv, percentil_min=2, percentil_max=98)
    b_channel = normalizar_a_uint8(vh, percentil_min=2, percentil_max=98)
    
    # Combina en imagen RGB
    rgb = np.stack([r_channel, g_channel, b_channel], axis=-1)
    
    print(f"Imagen RGB creada: {rgb.shape}")
    return rgb


def crear_imagen_rgb_natural(vv, vh):
    """
    Crea una composición RGB más 'natural' parecida a imágenes ópticas.
    
    Esquema:
    - R: VV (tierra y urbano)
    - G: VV + VH (vegetación)
    - B: VH (agua)
    """
    print("\n=== CREANDO IMAGEN RGB NATURAL ===")
    
    # Normaliza VV y VH
    vv_norm = normalizar_a_uint8(vv, percentil_min=2, percentil_max=98)
    vh_norm = normalizar_a_uint8(vh, percentil_min=2, percentil_max=98)
    
    # Crea canales combinados
    r_channel = vv_norm
    g_channel = np.clip((vv_norm.astype(np.float32) * 0.7 + vh_norm.astype(np.float32) * 0.3), 0, 255).astype(np.uint8)
    b_channel = vh_norm
    
    # Combina en imagen RGB
    rgb = np.stack([r_channel, g_channel, b_channel], axis=-1)
    
    print(f"Imagen RGB creada: {rgb.shape}")
    return rgb


def submuestrear_imagen(img, max_size=2000):
    """
    Submuestrea imagen si es muy grande para web.
    """
    if img.shape[0] > max_size or img.shape[1] > max_size:
        factor = max(img.shape[0] // max_size, img.shape[1] // max_size, 1) + 1
        img = img[::factor, ::factor]
        print(f"Imagen submuestreada x{factor} → {img.shape}")
    return img


def rgb_a_base64(rgb_array):
    """
    Convierte array RGB numpy a imagen base64.
    """
    # Submuestrea si es muy grande
    rgb_array = submuestrear_imagen(rgb_array)
    
    # Convierte a PIL Image
    img = Image.fromarray(rgb_array, mode='RGB')
    
    # Guarda en buffer
    buffer = BytesIO()
    img.save(buffer, format='PNG', optimize=True)
    buffer.seek(0)
    
    # Convierte a base64
    img_base64 = base64.b64encode(buffer.getvalue()).decode()
    return img_base64


def crear_mapa_visual(datos, titulo, cmap='terrain'):
    """
    Crea visualización individual de una polarización con mapa de colores.
    """
    datos_sub = submuestrear_imagen(datos)
    datos_norm = normalizar_a_uint8(datos_sub)
    
    # Crea figura
    fig, ax = plt.subplots(figsize=(14, 10))
    
    # Visualiza con mapa de color
    im = ax.imshow(datos_norm, cmap=cmap)
    
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Intensidad', rotation=270, labelpad=20)
    
    ax.set_title(titulo, fontsize=14, fontweight='bold', pad=15)
    ax.axis('off')  # Sin ejes para look más limpio
    
    plt.tight_layout()
    
    # Convierte a base64
    buffer = BytesIO()
    plt.savefig(buffer, format='png', dpi=120, bbox_inches='tight', facecolor='white')
    buffer.seek(0)
    img_base64 = base64.b64encode(buffer.getvalue()).decode()
    plt.close(fig)
    
    return img_base64


def analizar_cobertura_terreno(vv, vh):
    """
    Analiza y clasifica los tipos de cobertura del terreno.
    """
    print("\n=== ANALIZANDO COBERTURA DEL TERRENO ===")
    
    # Normaliza datos
    vv_norm = normalizar_a_uint8(vv).astype(np.float32) / 255.0
    vh_norm = normalizar_a_uint8(vh).astype(np.float32) / 255.0
    
    # Calcula ratio VV/VH
    ratio = np.where(vh_norm > 0.01, vv_norm / vh_norm, 0)
    
    # Clasificación simple basada en umbrales
    agua = (vv_norm < 0.2) & (vh_norm < 0.15)  # Baja retrodispersión en ambas
    vegetacion = (vh_norm > 0.3) & (ratio < 3)  # Alto VH, ratio bajo
    urbano = (vv_norm > 0.5) & (ratio > 4)  # Alto VV, ratio alto
    suelo_desnudo = (vv_norm > 0.3) & (vv_norm < 0.6) & (ratio > 2) & (ratio < 5)
    
    # Calcula porcentajes
    total_pixeles = vv.size
    porcentajes = {
        'agua': float(np.sum(agua) / total_pixeles * 100),
        'vegetacion': float(np.sum(vegetacion) / total_pixeles * 100),
        'urbano': float(np.sum(urbano) / total_pixeles * 100),
        'suelo_desnudo': float(np.sum(suelo_desnudo) / total_pixeles * 100)
    }
    
    # Otros (no clasificados)
    clasificado = np.sum(agua) + np.sum(vegetacion) + np.sum(urbano) + np.sum(suelo_desnudo)
    porcentajes['otros'] = float((total_pixeles - clasificado) / total_pixeles * 100)
    
    print(f"Agua: {porcentajes['agua']:.1f}%")
    print(f"Vegetación: {porcentajes['vegetacion']:.1f}%")
    print(f"Urbano: {porcentajes['urbano']:.1f}%")
    print(f"Suelo: {porcentajes['suelo_desnudo']:.1f}%")
    
    return porcentajes


def calcular_indices_radar(vv, vh):
    """
    Calcula índices derivados del radar.
    """
    print("\n=== CALCULANDO ÍNDICES RADAR ===")
    
    indices = {}
    
    # RVI (Radar Vegetation Index) - Sensible a biomasa
    rvi = np.where(vv > 0, (4 * vh) / (vv + vh), 0)
    indices['rvi_promedio'] = float(np.nanmean(rvi[np.isfinite(rvi)]))
    indices['rvi_max'] = float(np.nanmax(rvi[np.isfinite(rvi)]))
    
    # Ratio VV/VH - Útil para clasificación
    ratio = np.where(vh > 0, vv / vh, 0)
    indices['ratio_promedio'] = float(np.nanmean(ratio[np.isfinite(ratio)]))
    
    # NDPI (Normalized Difference Polarization Index)
    ndpi = np.where((vv + vh) > 0, (vv - vh) / (vv + vh), 0)
    indices['ndpi_promedio'] = float(np.nanmean(ndpi[np.isfinite(ndpi)]))
    
    print(f"RVI promedio: {indices['rvi_promedio']:.3f}")
    print(f"Ratio VV/VH: {indices['ratio_promedio']:.2f}")
    print(f"NDPI: {indices['ndpi_promedio']:.3f}")
    
    return indices


def detectar_caracteristicas(vv, vh):
    """
    Detecta características específicas en la imagen.
    """
    print("\n=== DETECTANDO CARACTERÍSTICAS ===")
    
    caracteristicas = {}
    
    # Normaliza
    vv_norm = normalizar_a_uint8(vv).astype(np.float32) / 255.0
    vh_norm = normalizar_a_uint8(vh).astype(np.float32) / 255.0
    
    # Detecta cuerpos de agua grandes
    agua_mask = (vv_norm < 0.15) & (vh_norm < 0.1)
    agua_pixeles = np.sum(agua_mask)
    caracteristicas['tiene_agua_significativa'] = bool(agua_pixeles > vv.size * 0.05)  # >5%
    caracteristicas['porcentaje_agua'] = float(agua_pixeles / vv.size * 100)
    
    # Detecta áreas urbanas densas
    urbano_mask = (vv_norm > 0.6)
    urbano_pixeles = np.sum(urbano_mask)
    caracteristicas['tiene_zonas_urbanas'] = bool(urbano_pixeles > vv.size * 0.02)  # >2%
    caracteristicas['porcentaje_urbano'] = float(urbano_pixeles / vv.size * 100)
    
    # Detecta vegetación densa
    veg_mask = (vh_norm > 0.4)
    veg_pixeles = np.sum(veg_mask)
    caracteristicas['tiene_vegetacion_densa'] = bool(veg_pixeles > vv.size * 0.1)  # >10%
    caracteristicas['porcentaje_vegetacion'] = float(veg_pixeles / vv.size * 100)
    
    # Rugosidad del terreno (variabilidad espacial)
    from scipy.ndimage import uniform_filter
    vv_sub = vv_norm[::10, ::10]  # Submuestrea para velocidad
    varianza_local = uniform_filter(vv_sub**2, size=5) - uniform_filter(vv_sub, size=5)**2
    rugosidad = np.mean(varianza_local)
    caracteristicas['rugosidad_terreno'] = float(rugosidad)
    
    if rugosidad > 0.05:
        caracteristicas['tipo_terreno'] = 'Montañoso/Irregular'
    elif rugosidad > 0.02:
        caracteristicas['tipo_terreno'] = 'Moderadamente irregular'
    else:
        caracteristicas['tipo_terreno'] = 'Relativamente plano'
    
    print(f"Agua: {caracteristicas['porcentaje_agua']:.1f}%")
    print(f"Urbano: {caracteristicas['porcentaje_urbano']:.1f}%")
    print(f"Vegetación: {caracteristicas['porcentaje_vegetacion']:.1f}%")
    print(f"Terreno: {caracteristicas['tipo_terreno']}")
    
    return caracteristicas


def procesar_imagen_completo(archivo_zip):
    """
    Procesa imagen y crea visualizaciones tipo mapa CON ANÁLISIS.
    """
    print("\n" + "="*70)
    print("PROCESANDO IMAGEN SENTINEL-1 COMO MAPA RGB + ANÁLISIS")
    print("="*70)
    
    resultado = {
        'exito': False,
        'mensaje': '',
        'metadatos': {},
        'imagen_rgb_falso_color': None,
        'imagen_rgb_natural': None,
        'imagen_vv': None,
        'imagen_vh': None,
        'estadisticas': {},
        'cobertura': {},
        'indices': {},
        'caracteristicas': {}
    }
    
    resultado['metadatos'] = extraer_metadatos_nombre(archivo_zip)
    print(f"Archivo: {resultado['metadatos']['satelite']} - {resultado['metadatos']['fecha_legible']}")
    
    # Lee ambas polarizaciones
    print("\n--- Leyendo polarización VV ---")
    datos_vv, error_vv = extraer_y_leer_tiff(archivo_zip, 'vv')
    
    print("\n--- Leyendo polarización VH ---")
    datos_vh, error_vh = extraer_y_leer_tiff(archivo_zip, 'vh')
    
    # Si tenemos ambas polarizaciones, crea composiciones RGB
    if datos_vv is not None and datos_vh is not None:
        print("\n✓ Ambas polarizaciones disponibles")
        
        # Asegura que tengan el mismo tamaño
        min_h = min(datos_vv.shape[0], datos_vh.shape[0])
        min_w = min(datos_vv.shape[1], datos_vh.shape[1])
        datos_vv = datos_vv[:min_h, :min_w]
        datos_vh = datos_vh[:min_h, :min_w]
        
        # IMAGEN 1: Falso Color (más colorida)
        try:
            rgb_falso = crear_imagen_rgb_falso_color(datos_vv, datos_vh)
            resultado['imagen_rgb_falso_color'] = rgb_a_base64(rgb_falso)
            print("✓ Imagen RGB Falso Color creada")
        except Exception as e:
            print(f"✗ Error en falso color: {e}")
        
        # IMAGEN 2: Natural (más realista)
        try:
            rgb_natural = crear_imagen_rgb_natural(datos_vv, datos_vh)
            resultado['imagen_rgb_natural'] = rgb_a_base64(rgb_natural)
            print("✓ Imagen RGB Natural creada")
        except Exception as e:
            print(f"✗ Error en natural: {e}")
    
    # Visualizaciones individuales con colores
    if datos_vv is not None:
        titulo = f"VV - {resultado['metadatos']['fecha_legible']}"
        resultado['imagen_vv'] = crear_mapa_visual(datos_vv, titulo, cmap='terrain')
        print("✓ Mapa VV creado")
    
    if datos_vh is not None:
        titulo = f"VH - {resultado['metadatos']['fecha_legible']}"
        resultado['imagen_vh'] = crear_mapa_visual(datos_vh, titulo, cmap='viridis')
        print("✓ Mapa VH creado")
    
    # Verifica éxito
    if resultado['imagen_rgb_falso_color'] or resultado['imagen_rgb_natural']:
        resultado['exito'] = True
        resultado['mensaje'] = 'Mapas RGB creados exitosamente'
        print("\n" + "="*70)
        print("✓✓✓ MAPAS RGB GENERADOS EXITOSAMENTE ✓✓✓")
        print("="*70)
    elif resultado['imagen_vv'] or resultado['imagen_vh']:
        resultado['exito'] = True
        resultado['mensaje'] = 'Mapas individuales creados'
        print("\n✓ Mapas individuales generados")
    
    return resultado


@app.route('/')
def index():
    template_path = os.path.join('templates', 'index.html')
    if os.path.exists(template_path):
        return render_template('index.html')
    else:
        return get_basic_template()


@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No se envió ningún archivo'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No se seleccionó ningún archivo'}), 400
    
    if file and archivo_permitido(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        print(f"\nArchivo recibido: {filename}")
        file.save(filepath)
        
        try:
            resultado = procesar_imagen_completo(filepath)
            os.remove(filepath)
            return jsonify(resultado)
        
        except Exception as e:
            print(f"\n✗ ERROR: {str(e)}")
            import traceback
            traceback.print_exc()
            
            if os.path.exists(filepath):
                os.remove(filepath)
            return jsonify({'error': f'Error: {str(e)}'}), 500
    
    return jsonify({'error': 'Tipo de archivo no permitido'}), 400


def get_basic_template():
    return '''<!DOCTYPE html>
<html><body>
<h1>Procesador SAR RGB</h1>
<p>Coloca index.html en templates/</p>
</body></html>'''


if __name__ == '__main__':
    print("\n" + "="*70)
    print("🗺️  GENERADOR DE MAPAS RGB SENTINEL-1")
    print("="*70)
    print("Servidor: http://localhost:5000")
    print("="*70 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)