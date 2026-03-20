import streamlit as st
import cv2
import numpy as np
from main import YoloTrafficLightDetector, SpatialStateClassifier, TrafficLightAnalyzerService

st.set_page_config(
    page_title="Traffic Light AI Vision",
    page_icon="🚦",
    layout="centered"
)

@st.cache_resource
def load_ai_service():
    """Carrega os modelos apenas uma vez na inicialização do servidor."""
    detector = YoloTrafficLightDetector("yolov8n.pt")
    classifier = SpatialStateClassifier()
    return TrafficLightAnalyzerService(detector, classifier)

service = load_ai_service()

st.title("🚦 Traffic Light AI Vision")
st.markdown("""
Esta é uma Prova de Conceito (PoC) de um pipeline de Visão Computacional de **dois estágios**:
1. **Object Detection:** Localiza o semáforo usando YOLOv8.
2. **State Classification:** Determina a cor (Verde, Amarelo, Vermelho) usando Heurística Espacial e Processamento de Imagem (OpenCV).
""")

uploaded_file = st.file_uploader("Anexe uma imagem da rua com semáforos (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    st.subheader("Imagem Original")
    st.image(image_rgb, use_column_width=True)

    with st.spinner('A IA está analisando a imagem...'):
        try:
            temp_path = "temp_upload.jpg"
            cv2.imwrite(temp_path, image)
            
            results = service.analyze(temp_path)
            
            if not results:
                st.warning("Nenhum semáforo foi detectado na imagem pelo YOLO.")
            else:
                st.success(f"{len(results)} semáforo(s) detectado(s)!")
                
                st.subheader("Resultados da Análise")
                
                cols = st.columns(len(results))
                
                for idx, result in enumerate(results):
                    box = result['bounding_box']
                    state = result['state'].value
                    
                    crop_rgb = image_rgb[box.y1:box.y2, box.x1:box.x2]
                    
                    state_emoji = "🔴" if state == "RED" else "🟡" if state == "YELLOW" else "🟢" if state == "GREEN" else "⚪"
                    
                    with cols[idx]:
                        st.image(crop_rgb, caption=f"ID: {idx+1}")
                        st.markdown(f"**Estado:** {state_emoji} `{state}`")

        except Exception as e:
            st.error(f"Erro ao processar a imagem: {e}")
