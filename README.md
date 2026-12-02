# 주제: RRAM 기반 Reservoir Computing(RC)을 이용한 Free Spoken Digit Dataset(FSDD) 음성 숫자 인식 시스템

RRAM의 비선형 컨덕턴스 응답과 단기 기억 특성을 소프트웨어로 모델링하고, 이를 활용한 Reservoir Computing(RC) 기반 음성 숫자 인식 시스템을 구현한다.
FSDD 음성 데이터를 Mel Spectrogram과 이진 펄스로 변환한 뒤, RRAM Reservoir State를 생성하고 MLP Readout을 학습하여 숫자 0~9를 분류한다. 또한 모델 파라미터 최적화와 RRAM 소자 간 편차, 입력 음성 잡음에 대한 강건성을 분석한다.

## 1. 강의 연계

1-2 Wave File: data_loader.py에서 44 Byte WAV header를 직접 parsing하고 음성 샘플 추출
4-1 Matrix: preprocessing.py의 Mel filter matrix 연산과 readout.py의 MLP 가중치 연산
5 Random Processing: d2d_variation.py에서 소자별 conductance 편차를 생성하고 반복 실험의 평균 및 표준편차 분석
6 QPSK Channel: noise_variation.py에서 음성에 AWGN(Additive White Gaussian Noise)를 추가하고 SNR별 인식 정확도 비교
7 Machine Learning: readout.py에서 MLP Readout을 학습하고 validation loss로 최적 모델 선정

강의에서 개별적으로 다룬 WAV 데이터 처리, 행렬 연산, 신경망 학습 및 확률적 잡음 분석을 하나의 음성 분류 시스템으로 통합하였다. 특히 RRAM의 시간 의존적 응답을 고정된 Reservoir로 활용하고 Readout만 학습하는 구조를 구현하였다.

## 2. 개발 환경

- OS: Windows
- 언어: Python 3.14.3
- 개발 도구: Visual Studio Code, Git/GitHub
- 주요 라이브러리: NumPy, PyTorch, Matplotlib
- 상세 라이브러리 버전: requirements.txt 참조
- Dataset: [Free Spoken Digit Dataset (FSDD)](https://github.com/Jakobovski/free-spoken-digit-dataset)

## 3. 프로그램 구성

data_loader.py (F1): WAV 헤더 파싱, label추출 및 FSDD 데이터 분할
preprocessing.py (F2): FFT/Mel 특징 추출, 정규화 및 RRAM 입력 4 bit pulse 생성
rram_model.py (F3, F4): non-linear conductance 응답, 시간에 따른 감쇠(retention) 및 576차원 Reservoir state 생성
readout.py (F5): MLP-128학습, Loss/accuracy 측정 및 최적 가중치 저장
evaluation.py (F6): Validation/Test 평가, 숫자별 정확도 및 Confusion matrix로 시각화
main.py: FSDD 데이터 입력부터 RRAM Reservoir State 생성, Readout 학습 및 성능 평가까지 전체 프로그램 통합 실행
d2d_variation.py (S1): RRAM 소자별 Gmin/Gmax 편차 및 인식 정확도 분석
noise_variation.py (S2): AWGN noise에 따른 정확도 및 binary pulse 변화율 분석

## 4. 설치 및 실행

Python과 필요한 라이브러리를 설치한 후 프로젝트 최상위 폴더에서 실행한다.
- Python 3.14.3
- Libraries: NumPy, Matplotlib, PyTorch
- Visual Studio Code (개발 환경)
- 프로젝트 실행에 필요한 라이브러리는 다음 명령어로 설치한다: python -m pip install numpy matplotlib torch

### 기능별 개별 실행

data_loader.py (F1): python src/data_loader.py
preprocessing.py (F2): python src/preprocessing.py
rram_model (F3, F4): python src/rram_model.py
readout.py (F5): python src/readout.py
evaluation.py (F6): python src/evaluation.py --split val

각 파일의 개별 실행은 해당 기능의 동작과 중간 결과를 확인하기 위한 것이며, 전체 학습·평가는 main.py를 통해 수행한다.

### 전체 학습 및 평가 실행

전체 학습 및 Validation 평가: python src/main.py
Readout 학습: python src/main.py --mode train
Validation 평가: python src/main.py --mode evaluate --split val
Test 평가: python src/main.py --mode evaluate --split test

평가 모드에서는 저장된 Readout 가중치를 불러오므로, 모델이 저장되어 있지 않은 경우 먼저 학습을 수행해야 한다. 또한 data/recordings/ 폴더에 FSDD 음성 파일이 있어야 한다.

### S1. D2D Variation 실험

python src/d2d_variation.py --mode retrain --epochs 300 --repeats 3 --seed 42
D2D Variation 0%, 5%, 10%, 20% 조건을 비교하며, 각 조건에서 편차가 적용된 Reservoir State를 생성한 뒤 Readout을 학습한다.

### S2. AWGN 잡음 실험

python src/S2_noise_variation.py
Clean 음성으로 학습한 Readout을 고정하고, SNR 30, 20, 10, 5, 0 dB 조건에서 Validation Accuracy와 이진 펄스 변화율을 측정한다.

## 5. 실험 결과

- Final Optimized Model Parameters
FFT Size / Hop Length: 256 / 128
Mel Channels / Time Frames: 48 / 48
Binarization Threshold: 0.05
Bits per Pulse: 4
RRAM 소자 수: 576개
RRAM 시정수 τ: 10.0
Readout: MLP-128, ReLU, Dropout 0.1
Optimizer: Adam
Learning Rate: 0.001, Weight Decay: 0.001
Maximum Epoch: 300
모델 선정 기준: Minimum Validation Loss

- 최종 분류 성능
초기 모델 Validation Accuracy: 75.33%
초기 모델 Validation Loss: 0.7955
-------------------------------------
최종 모델 Validation Accuracy: 94.00%
최종 모델 Validation Loss: 0.3181
-------------------------------------
최종 Test Accuracy 93.67%
Test Loss 0.1801
Test 정답 개수 281/300

모델 파라미터를 단계적으로 최적화하여 초기 모델 대비 Validation Accuracy를 개선하였다. 최종 Test Set에서도 약 90%의 정확도를 기록하였으며, 숫자 1, 2, 4, 7은 100%의 정확도를 보인 반면 숫자 8은 70.00%로 가장 낮았다.

### S1 D2D Variation 결과

D2D Variation  |  Validation Accuracy (Standard deviation)
     0%                     92.22% ± 1.17%p
     5%                     92.00% ± 0.58%p
    10%                    	91.78% ± 0.19%p
    20%                     92.00% ± 0.67%p

3개 시드(42, 43, 44)의 평균을 기준으로 D2D Variation 20%에서도 정확도 감소가 0.22%p에 그쳤다. 이는 정적 컨덕턴스 범위 편차가 적용된 상태에서 Readout을 학습하면 분류 성능을 비교적 안정적으로 유지할 수 있음을 보여준다.

### S2 AWGN 실험 결과

     SNR        |  Validation Accuracy (Standard deviation)
    clean                      94.00%
    30 dB                      92.89% ± 0.51%p
    20 dB                      92.89% ± 0.69%p
    10 dB                      55.89% ± 1.02%p
     5 dB                      16.11% ± 1.50%p 
     0 dB                      10.00% ± 0.00%p
    
20 dB 이상에서는 비교적 높은 분류 정확도를 유지했지만, 10 dB 이하에서는 성능이 크게 감소하였다. 잡음이 강해질수록 이진 펄스 변화율이 증가하였으며, 특히 5 dB 이하에서 입력 특징의 상당 부분이 변경되었다.
상세한 파라미터별 비교, 학습 곡선, Confusion Matrix 및 강건성 그래프는 results/와 최종 보고서에 제시한다.

## 6. AI 활용 내역

활용 도구: ChatGPT

### F1~F2. 데이터 처리 및 전처리

- 용도: 강의의 WAV 헤더 구조를 활용한 데이터 파싱과 FFT·Mel 기반 음성 특징 추출 코드 작성 보조
- 요청 내용: WAV 헤더를 직접 읽고 FSDD 데이터를 분할하는 기능, Mel 특징을 4비트 이진 펄스로 변환하는 기능 구현
- 검증: WAV 헤더와 샘플 개수 확인, Train/Validation/Test 분할 개수 확인, Mel 및 펄스 배열 크기 검증

### F3~F4. RRAM Reservoir 모델

- 용도: 비선형 컨덕턴스 업데이트와 상태 감쇠 모델 구현 보조
- 요청 내용: 입력 펄스 순서에 따른 컨덕턴스 변화를 계산하고 이를 Reservoir State로 변환하는 기능 구현
- 검증: 펄스 패턴별 컨덕턴스 응답 시각화 및 576차원 Reservoir State 생성 확인

### F5~F6. Readout 학습 및 평가

- 용도: PyTorch 기반 분류기 구현, 학습 과정 분석, 평가 코드 작성 보조
- 요청 내용: SLP와 MLP 구조 비교, 최적 모델 저장, Confusion Matrix 및 숫자별 정확도 계산
- 검증: Train/Validation Loss와 Accuracy 확인, 저장된 모델의 재사용 및 Test Set 평가

### S1. D2D Variation

- 용도: 소자별 컨덕턴스 편차 모델과 반복 실험 코드 구현 보조
- 요청 내용: 소자별 Gmin/Gmax 편차 생성, Variation 조건별 Readout 재학습 및 평균·표준편차 계산
- 검증: 0% 편차 조건의 기준 모델 비교, 576개 소자의 응답 시각화, 3개 시드 반복 결과 분석

### S2. AWGN 잡음 강건성

- 용도: SNR 기반 AWGN 생성과 잡음 강건성 실험 코드 작성 보조
- 요청 내용: Clean Readout을 고정하고 잡음이 추가된 WAV에서 Accuracy와 이진 펄스 변화율 계산
- 검증: SNR별 정확도와 펄스 변화율 비교 및 CSV·그래프 출력 확인

개발 과정 및 코드 검토

ChatGPT를 코드 작성 보조, 오류 해결, 실험 설계 및 결과 해석에 활용하였다. 기존 소스 파일의 구조와 주석 형식을 유지하도록 요청하였으며, 생성된 코드의 실행 결과를 확인하고 파라미터 및 모델 구성을 수정하였다. 기능별 변경 사항은 Git 커밋으로 관리하였으며, AI에 요청한 주요 내용과 검증 과정은 본 README 및 별도 기록에 정리하였다.

## 7. 참고자료

- Software Lab 강의자료 (1-1강, 1-2강, 4-1강, 5강, 6강, 7강, 8강)
- 머신러닝개론 강의자료:
    Ch.6 Linear Two-Class Classification: 분류 정확도 및 Confusion Matrix를 이용한 성능 평가 
    Ch.7 Linear Multi-Class Classification: 선형 다중 클래스 분류 및 Cross-Entropy Loss
    Ch.9 Feature Engineering and Selection: 음성 특징 추출 및 정규화 개념
    Ch.13 Neural Networks: 신경망의 역전파 및 가중치 최적화 과정
- [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset)
- Du et al., *Reservoir computing using dynamic memristors for temporal information processing*, Nature Communications (2017)
- Ielmini, D., & Pedretti, G. (2025). *Resistive Switching Random-Access Memory (RRAM): Applications and Requirements for Memory and Computing.* Chemical Reviews, 125(12), 5584–5625. https://doi.org/10.1021/acs.chemrev.4c00845 (Section 5.3, Figure 26 및 식 (11)~(15): 상태 의존적 비선형 컨덕턴스 업데이트 특성 참고)
- GitHub 저장소:https://github.com/eowhrdid777-stack/RRAM_Reservoir_Computing