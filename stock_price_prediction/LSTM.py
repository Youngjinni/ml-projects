import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import yfinance as yf
import tensorflow as tf

tf.keras.utils.set_random_seed(42) # 난수 초기화 고정(실행 환경에 따라 학습값은 조금 달라질 수 있음)
RESULT=os.path.join(os.path.dirname(os.path.abspath(__file__)),'result') # 어느 폴더에서 실행해도 같은 곳에 저장
os.makedirs(RESULT,exist_ok=True)


samsung = yf.download('005930.KS',start = '2024-01-01',end = '2025-09-01',auto_adjust=True) #삼성전자 주식 ticker, README 결과와 같은 기간·수정주가로 고정
if samsung.empty: raise SystemExit('주가 데이터를 받지 못했습니다')
ss_close = samsung[['Close']]
close=ss_close.ffill()

close.plot()
plt.title('Historical price')
plt.xlabel('Date')
plt.ylabel('close price')
plt.savefig(os.path.join(RESULT,'price.png'))
plt.close() # 닫지 않으면 아래 학습 곡선이 이 그래프 위에 겹쳐 그려짐

seq=close.to_numpy()
def seq2dataset(seq,window,horizon):
    X=[]; Y=[]
    for i in range(len(seq)-(window+horizon)+1):
        x=seq[i:(i+window)]
        y=(seq[i+window+horizon-1])
        X.append(x); Y.append(y)
    return np.array(X), np.array(Y)

w=10
h=1
X,Y=seq2dataset(seq,w,h)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout

split=int(len(X)*0.7)
x_train=X[0:split]; y_train=Y[0:split]
x_test=X[split:]; y_test=Y[split:]

model=Sequential()
model.add(LSTM(units=128,activation='relu',input_shape=x_train[0].shape))
model.add(Dense(1))
model.compile(loss='mae',optimizer='adam',metrics=['mae'])
hist=model.fit(x_train,y_train,epochs=200,batch_size=1,validation_data=(x_test,y_test),verbose=2)

ev=model.evaluate(x_test,y_test,verbose=0)
print('손실함수 : ',ev[0],'MAE : ',ev[1])

pred=model.predict(x_test)
print('평균절댓값백분율오차(MAPE) : ',100*np.mean(np.abs(y_test-pred)/np.abs(y_test)),'%')

# 기준선: 내일 종가 = 오늘 종가(입력 창의 마지막 값). LSTM이 이보다 나아야 의미가 있음
naive=x_test[:,-1]
print('기준선 MAE : ',np.mean(np.abs(y_test-naive)),'기준선 MAPE : ',100*np.mean(np.abs(y_test-naive)/np.abs(y_test)),'%')

plt.plot(hist.history['mae'])
plt.plot(hist.history['val_mae'])
plt.title('Model mae')
plt.ylabel('mae')
plt.xlabel('Epoch')
plt.ylim([120,800])
plt.legend(['train','validation'], loc='best')
plt.grid()
plt.savefig(os.path.join(RESULT,'history.png'))
plt.close()

x_range=range(len(y_test))
plt.plot(x_range,y_test[x_range],color='red')
plt.plot(x_range,pred[x_range], color='blue')
plt.legend(['True price','predicted price'], loc='best')
plt.grid()
plt.savefig(os.path.join(RESULT,'prediction.png'))
plt.close()

x_range=range(50,64)
plt.plot(x_range,y_test[x_range],color='red')
plt.plot(x_range,pred[x_range],color='blue')
plt.grid()
plt.savefig(os.path.join(RESULT,'expansion.png'))
plt.close()
