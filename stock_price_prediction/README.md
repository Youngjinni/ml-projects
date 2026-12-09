# 삼성전자 종가 예측 (LSTM)

LSTM(Long Short-Term Memory) 신경망으로 삼성전자(`005930.KS`)의 다음 날 종가를 예측합니다. TensorFlow/Keras로 구현했습니다.

## 데이터
- 출처: Yahoo Finance (`yfinance`)
- 기간: 2024-01-01부터 실행 시점까지 (아래 결과는 2025-09-01까지의 데이터 기준)
- 입력: 최근 10일 종가 → 출력: 다음 날 종가

## 모델
| 항목 | 설정 |
|---|---|
| LSTM | 128 units, ReLU |
| 출력층 | Dense 1 |
| 손실 함수 | MAE |
| 옵티마이저 | Adam |
| 학습 | Epoch 200, batch 1 |
| 분할 | 학습 70% / 검증 30% (시간 순서 유지) |

## 진행 순서
1. 데이터 다운로드 및 종가 전처리
2. 학습 70% / 검증 30% 분할
3. LSTM 학습 (MAE 최소화)
4. 검증 데이터로 MAE, MAPE 계산

## 결과 (2024-01-01 ~ 2025-09-01)
| 지표 | 값 |
|---|---|
| MAE | 919.5원 |
| MAPE | 1.52% |

![예측 결과](result/prediction.png)
![구간 확대](result/expansion.png)
