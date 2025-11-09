import cv2
from ultralytics import YOLO
import numpy as np

# --- CONFIGURAÇÃO ---
# Caminho para o modelo treinado do DeepArUco (ajuste isso!)
# Você precisa achar o arquivo .pt correto dentro do repo clonado.
MODEL_PATH = 'models\\det_luma_bnc_s.pt' 
#det_luma_bn_s.pt
try:
    model = YOLO(MODEL_PATH)
except Exception as e:
    print(f"ERRO: Não foi possível carregar o modelo em '{MODEL_PATH}'.")
    print("Verifique se você baixou os pesos do DeepArUco++ corretamente.")
    exit()

cap = cv2.VideoCapture(0) # 0 para webcam padrão

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # --- PARTE 1: DETECÇÃO (DeepArUco++) ---
    # O modelo YOLO geralmente retorna uma lista de resultados.
    results = model.predict(frame, verbose=False)

    # Processar resultados para desenhar
    for result in results:
        boxes = result.boxes.cpu().numpy()
        for box in boxes:
            # DeepArUco deve retornar a bounding box e talvez keypoints para os cantos.
            # Esta é uma visualização BÁSICA apenas para ver se o YOLO está rodando.
            r = box.xyxy[0].astype(int)
            cv2.rectangle(frame, (r[0], r[1]), (r[2], r[3]), (0, 255, 0), 2)
            
            # NOTA CRÍTICA: Para AR real, precisaremos dos 4 cantos exatos,
            # não apenas da bounding box. O DeepArUco++ real deve fornecer
            # keypoints ou uma máscara de segmentação para extrair isso.
            # Vamos verificar a saída exata do modelo deles na próxima etapa.

    cv2.imshow('DeepArUco Teste 2D', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()