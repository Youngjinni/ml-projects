# ML Projects

딥러닝으로 진행한 프로젝트 두 개를 모아 둔 저장소입니다.

| 프로젝트 | 내용 | 기술 | 결과 |
|---|---|---|---|
| [소고기 마블링 등급 분류](cowmarbling-deeplearning) | 소고기 단면 이미지로 마블링 등급(1++ / 1 / 3)을 분류하고, 카메라로 실시간 추론 (4인 팀 프로젝트) | TensorFlow, ResNet50 전이학습, OpenCV | 정확도 약 70% (팀 발표 당시 검증값, AI Hub 이미지 약 20,000장 + 데이터 증강) |
| [삼성전자 종가 예측](stock_price_prediction) | 최근 10일 종가로 다음 날 종가 예측 | TensorFlow/Keras LSTM, yfinance | MAE 919.5원, MAPE 1.52% ("내일 = 오늘 종가" 기준선은 862.6원) |
